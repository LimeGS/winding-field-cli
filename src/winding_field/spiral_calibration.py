"""``calibrate-spiral``: measure what ``extract-spiral`` needs from a field, fibres and CT.

``extract-spiral`` takes the umbilicus, the handedness ``h``, the field units per turn
``sheet_step`` and the level ``phase`` as given. This module measures the umbilicus from
the field and estimates ``h`` (from fibres) and ``sheet_step`` (from CT and fibres),
writing ``recipe.json`` (an ``extract-spiral --config``) and ``SPIRAL-CALIBRATION.json``.
By default only the umbilicus and explicitly supplied ``h`` / ``sheet_step`` enter
``recipe.json`` (pass ``--apply-estimates`` / ``apply_estimates=True`` to promote usable
estimates directly into ``recipe.json``). Nothing in it depends on a particular scroll.

Umbilicus (field only). In each horizontal plane, one every ``slab_um``, the nodes within
``inner_w`` of the extreme W of the plane are the core of the scroll; their centroid is a
point of the axis. Only a core enclosed by valid scroll tissue counts: a low or high W
region that touches the edge of the field box or the exterior masked void outside the
scroll is not the scroll's core. Which extreme is the core (low or high W) is decided once
for the whole field: the one whose nodes are more compact in most planes. The centroids
are smoothed along Z with a Gaussian of ``smooth_um`` (FWHM) and written as the polyline.
The report gives how far the centroids sit from it and from a straight line.

Handedness and W per turn (fibres, optional). A fibre lies in one sheet, and along a sheet
of the spiral W changes by ``h * sheet_step`` per turn about the axis. Fibre chains are
resampled, W is sampled on them (``field_correction.gather``), and on every piece that
goes at least ``min_turn`` of a turn around the axis the slope of W against turns is
fitted. ``h`` is the sign of the weighted median slope over chains; the report gives the
weighted share of chains that agree, and a bootstrap interval of the median.

Field units per sheet (CT, optional). Along radial CT rays the sheets repeat with the CT
pitch; with the slope of W along the same ray, ``|dW/dr| * pitch`` is the field change
per sheet, which is ``sheet_step`` for a spiral with one sheet per turn. The pitch of
each window of a ray is the fundamental autocorrelation period of its detrended CT profile
between ``min_pitch_um`` and ``max_pitch_um``.

Unless ``apply_estimates=True`` is requested, ``recipe.json`` keeps the request's or the
geometry's ``sheet_step`` and writes ``h`` only from ``--handedness``; both estimates are
reported as candidates in ``SPIRAL-CALIBRATION.json`` so consecutive turns can be checked
on CT. The phase is not measured either: extract a few turns at several ``--phase`` values
and choose with ink.

Units: positions are field world units (``geometry.voxel_um`` micrometres each); lengths
given in ``*_um`` are micrometres.
"""

import json
import math
from pathlib import Path

import numpy as np

from .util import atomic_json

SCHEMA = "winding-spiral-calibration-v1"
DEFAULTS = dict(
    slab_um=2000.0,
    smooth_um=10000.0,
    inner_w=None,  # default: 3 * geometry sheet_step
    plane_stride=2,
    min_core_nodes=50,
    max_jump_um=3000.0,
    fibre_step_um=100.0,
    fibre_r_min_um=1000.0,
    min_turn=0.25,
    max_fibres=60000,
    bootstrap=200,
    seed=0,
    ct_planes=8,
    ct_window_um=2000.0,
    min_pitch_um=60.0,
    max_pitch_um=400.0,
    hv_pair_radius_um=200.0,
    min_hv_pairs=12,
)
MIN_PROMINENCE = 0.1
FUNDAMENTAL_CORR_SHARE = 0.75
MIN_H_SUPPORT = 0.6
FLAT_SLOPE_FRACTION = 0.25
MAX_EMPTY_CT_SHARE = 0.05
MIN_PHASE_COHERENCE = 0.35
MAX_PHASE_CI_WIDTH = 0.25
MIN_PHASE_WINDOWS = 4


def _pct(values, q):
    values = np.asarray(values, float)
    if not len(values):
        return None
    return [round(float(v), 4) for v in np.atleast_1d(np.percentile(values, q))]


def _weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


# --- umbilicus ---------------------------------------------------------------------------


def _basins(values, ok, inner_w, sign):
    """Candidate cores of one plane on one side (sign +1: low W, -1: high W), deepest first.

    A candidate is the region within ``inner_w`` of the extreme W of one enclosed basin:
    regions that touch the edge of the field box or the exterior invalid padding connected
    to the box border are left out, while an interior central cavity remains allowed.
    """
    from scipy import ndimage

    v = np.where(ok, sign * values, np.inf)
    eight = np.ones((3, 3), bool)
    inv_labels, inv_count = ndimage.label(~ok, structure=eight)
    exterior_touch = np.zeros(ok.shape, bool)
    exterior_touch[0, :] = exterior_touch[-1, :] = True
    exterior_touch[:, 0] = exterior_touch[:, -1] = True
    if inv_count:
        outside_ids = np.unique(
            np.r_[inv_labels[0], inv_labels[-1], inv_labels[:, 0], inv_labels[:, -1]]
        )
        outside_ids = outside_ids[outside_ids > 0]
        if len(outside_ids):
            outside_void = np.isin(inv_labels, outside_ids)
            exterior_touch |= ndimage.binary_dilation(outside_void, structure=eight)

    def enclosed(mask):
        labels, count = ndimage.label(mask, structure=eight)
        edge = np.unique(labels[exterior_touch])
        keep = np.ones(count + 1, bool)
        keep[edge] = False
        keep[0] = False
        return labels, keep

    finite = v[ok]
    for percent in (20, 10, 5, 2, 1):
        labels, keep = enclosed(ok & (v <= np.percentile(finite, percent)))
        if keep.any():
            break
    else:
        return []
    seeds = []
    for label in np.flatnonzero(keep):
        inside = labels == label
        seeds.append(np.unravel_index(np.argmin(np.where(inside, v, np.inf)), v.shape))
    seeds.sort(key=lambda seed: v[seed])
    candidates, taken = [], np.zeros(v.shape, bool)
    for seed in seeds[:8]:
        if taken[seed]:
            continue
        grown, open_ = enclosed(ok & (v <= v[seed] + inner_w))
        if not open_[grown[seed]]:
            continue  # this core reaches the box edge or exterior scroll boundary
        mask = grown == grown[seed]
        taken |= mask
        candidates.append(mask)
    return candidates


def _core(values, ok, inner_w):
    """Candidate low-W and high-W cores of one plane (two lists), or None."""
    if ok.sum() < 16:
        return None
    cores = tuple(_basins(values, ok, inner_w, sign) for sign in (1, -1))
    return None if not any(cores) else cores


def _spread(candidates, xy):
    if not candidates or candidates[0].sum() < 2:
        return math.inf
    mask = candidates[0]
    if mask.sum() < 2:
        return math.inf
    points = xy[mask]
    return float(np.sqrt(((points - points.mean(0)) ** 2).sum(1).mean()))


def umbilicus_from_field(source, settings):
    """Smoothed core centroids per plane; returns (polyline, report)."""
    origin = np.asarray(source.origin, float)
    spacing = np.asarray(source.spacing, float)
    nz, ny, nx = (int(n) for n in source.shape)
    um = float(source.voxel_um)
    inner_w = settings["inner_w"] or 3.0 * float(source.sheet_step)
    stride = settings["plane_stride"]
    every = max(1, round(settings["slab_um"] / (spacing[2] * um)))
    yy, xx = np.mgrid[0:ny:stride, 0:nx:stride]
    xy = np.stack([origin[0] + xx * spacing[0], origin[1] + yy * spacing[1]], -1)
    planes = []
    for z in range(every // 2, nz, every):
        values, ok = source.read([z, 0, 0], [z + 1, ny, nx])
        values = np.asarray(values)[0, ::stride, ::stride]
        ok = np.asarray(ok, bool)[0, ::stride, ::stride] & np.isfinite(values)
        cores = _core(values, ok, inner_w)
        if cores is None:
            continue
        planes.append((z, cores, [_spread(c, xy) for c in cores]))
    if not planes:
        raise ValueError("no field plane has enough valid nodes for the umbilicus")
    votes = sum(1 if a < b else -1 for _, _, (a, b) in planes)
    side = 0 if votes >= 0 else 1  # 0: low W is the core
    # The deepest enclosed core of every plane (no global reference: a fitted axis let a
    # wrong cluster at one end pull the other planes, 525a72b on PHerc 175A and 483A).
    z_world, centres, counts = [], [], []
    for z, cores, _ in planes:
        options = cores[side]
        if not options or options[0].sum() < settings["min_core_nodes"]:
            continue
        z_world.append(origin[2] + z * spacing[2])
        centres.append(xy[options[0]].mean(0))
        counts.append(int(options[0].sum()))
    if len(z_world) < 2:
        raise ValueError("fewer than two planes have a core of min_core_nodes nodes")
    z_world, centres, counts = np.asarray(z_world), np.asarray(centres), np.asarray(counts)
    # A plane whose core lies more than max_jump_um from the median of its neighbours
    # (+-3 planes) found another basin (PHerc 175A: 10 mm off in the lowest planes); drop
    # it. One pass: iterating, or a wider window, dropped most planes of the bent 483A axis.
    delta = settings["max_jump_um"] / um
    keep = np.ones(len(z_world), bool)
    if len(z_world) >= 5:
        for i in range(len(z_world)):
            near = np.r_[max(0, i - 3) : i, i + 1 : min(len(z_world), i + 4)]
            keep[i] = np.linalg.norm(centres[i] - np.median(centres[near], 0)) <= delta
        if keep.sum() < 2:
            keep[:] = True
    dropped = int((~keep).sum())
    per_plane = [
        dict(z_um=round(float(z * um), 1), core_nodes=int(n), kept=bool(k))
        for z, n, k in zip(z_world, counts, keep)
    ]
    z_world, centres, counts = z_world[keep], centres[keep], counts[keep]
    sigma = settings["smooth_um"] / um / 2.3548  # FWHM -> sigma, world units
    gap = z_world[:, None] - z_world[None, :]
    kernel = np.exp(-0.5 * (gap / sigma) ** 2) * counts[None, :]
    smooth = kernel @ centres / kernel.sum(1, keepdims=True)
    # Not extended beyond the measured planes: extract-spiral holds the end points, and a
    # linear extension from wrong end planes was worse (175A bottom 11 -> 12 mm).
    polyline = np.column_stack([smooth, z_world])
    z_lo, z_hi = origin[2], origin[2] + (nz - 1) * spacing[2]
    residual = np.linalg.norm(centres - smooth, axis=1) * um
    design = np.column_stack([np.ones_like(z_world), z_world])
    line = design @ np.linalg.lstsq(design, smooth, rcond=None)[0]
    ii, jj = np.triu_indices(len(z_world), k=1)
    dz_pairs = z_world[jj] - z_world[ii]
    ts_slope = [
        round(float(np.median((centres[jj, axis] - centres[ii, axis]) / dz_pairs)), 6)
        for axis in (0, 1)
    ]
    measured = [round(float(z_world[0] * um), 1), round(float(z_world[-1] * um), 1)]
    field_z = [round(float(z_lo * um), 1), round(float(z_hi * um), 1)]
    unmeasured = (measured[0] - field_z[0]) + (field_z[1] - measured[1])
    note = None
    if unmeasured > 0.1 * (field_z[1] - field_z[0]) or dropped > 0.2 * len(per_plane):
        note = (
            f"the core was measured only over Z {measured[0]:.0f}-{measured[1]:.0f} um of "
            f"{field_z[0]:.0f}-{field_z[1]:.0f} um ({dropped} planes dropped); beyond it the "
            "end points are held. Check the umbilicus on CT, or pass a measured polyline "
            "with --umbilicus-point."
        )
    report = dict(
        method="enclosed-core-centroid-per-plane-v2",
        core="low W" if side == 0 else "high W",
        core_votes=dict(low=sum(a < b for _, _, (a, b) in planes), planes=len(planes)),
        inner_w=inner_w,
        planes_used=len(z_world),
        planes_dropped_jump=dropped,
        measured_z_um=measured,
        field_z_um=field_z,
        plane_every_nodes=every,
        core_nodes_p50=int(np.median(counts)),
        theil_sen_slope_xy=ts_slope,
        centroid_to_polyline_um=dict(
            p50=_pct(residual, 50)[0], max=round(float(residual.max()), 1)
        ),
        polyline_to_straight_line_um_max=round(
            float(np.linalg.norm(smooth - line, axis=1).max() * um), 1
        ),
        planes=per_plane,
        note=note,
    )
    return polyline, report


# --- fibres ------------------------------------------------------------------------------


def afv_tagged_chains(path, geometry_path, voxel_um, settings, family="H"):
    """``(id, family, world XYZ)`` of up to ``max_fibres`` AFV fibres."""
    from contextlib import closing

    from .afv import _header, _open

    with closing(_open(path)) as db:
        header = _header(db)
        frame = header.get("frame", {})
        if geometry_path:
            geometry = json.loads(Path(geometry_path).read_text())
        elif isinstance(frame, dict) and "spacing_xyz_um" in frame:
            geometry = frame
        else:
            raise ValueError("ambiguous AFV geometry; supply --fibres-geometry")
        origin = np.asarray(geometry["origin_xyz_um"], float)
        spacing = np.asarray(geometry["spacing_xyz_um"], float)
        columns = {r[1] for r in db.execute("PRAGMA table_info(fibers)")}
        rows = db.execute(
            f"SELECT id,{'family' if 'family' in columns else 'NULL'},annotation FROM fibers"
        ).fetchall()
        ids = []
        families = {}
        for fid, fam, annotation in rows:
            if fam is None:
                note = json.loads(annotation) if annotation else {}
                tag = (note.get("hv_classification") or {}) if isinstance(note, dict) else {}
                fam = tag.get("manual_tag") if isinstance(tag, dict) else None
            if family in (None, "all"):
                keep = True
            elif family == "HV":
                keep = fam in ("H", "V")
            else:
                keep = fam in (family, None)
            if keep:
                ids.append(fid)
                families[fid] = fam
        rng = np.random.default_rng(settings["seed"])
        if len(ids) > settings["max_fibres"]:
            ids = sorted(rng.choice(ids, settings["max_fibres"], replace=False).tolist())
        for fid in ids:
            parts = [
                np.frombuffer(raw, "<f8").reshape(-1, 3)
                for (raw,) in db.execute(
                    "SELECT points FROM blocks WHERE fiber_id=? ORDER BY first_segment", (fid,)
                )
            ]
            if not parts:
                continue
            points = np.concatenate([parts[0], *[p[1:] for p in parts[1:]]])
            yield int(fid), families[fid], (points * spacing + origin) / voxel_um


def afv_chains(path, geometry_path, voxel_um, settings, family="H"):
    """``(id, world XYZ)`` of up to ``max_fibres`` AFV fibres of ``family`` (all if unknown)."""
    for fid, _, pts in afv_tagged_chains(path, geometry_path, voxel_um, settings, family=family):
        yield fid, pts


def turns_from_fibres(source, chains, umbilicus, settings):
    """Weighted median W per turn over chains, ``h`` and its support; report dict."""
    from .field_correction import gather, sample_field, theta_radius, unwrap

    um = float(source.voxel_um)
    origin = np.asarray(source.origin, float)
    high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing)
    samples = gather(
        chains,
        umbilicus=umbilicus,
        h=1,
        sheet_step=1.0,
        sample=lambda p: sample_field(source, p)[:2],
        step=settings["fibre_step_um"] / um,
        r_min=settings["fibre_r_min_um"] / um,
        box=(origin, high),
    )
    theta, _, _ = theta_radius(samples.points, umbilicus)
    starts = np.flatnonzero(np.r_[True, samples.piece[1:] != samples.piece[:-1], True])
    chain_slope, chain_span = {}, {}
    for a, b in zip(starts[:-1], starts[1:]):
        turns = unwrap(theta[a:b]) / (2 * math.pi)
        span = float(turns.max() - turns.min())
        if span < settings["min_turn"]:
            continue
        w = samples.s[a:b] + turns  # reuse gather's single trilinear field sample
        slope = float(np.polyfit(turns, w, 1)[0])
        c = int(samples.chain[a])
        chain_slope[c] = chain_slope.get(c, 0.0) + slope * span
        chain_span[c] = chain_span.get(c, 0.0) + span
    report = dict(method="fibre-w-per-turn-v1", counts=samples.counts, chains_used=len(chain_span))
    if not chain_span:
        return None, None, dict(report, reason="no fibre piece goes min_turn around the axis")
    span = np.asarray(list(chain_span.values()))
    slope = np.asarray([chain_slope[c] for c in chain_span]) / span
    median = _weighted_median(slope, span)
    sign = 1 if median > 0 else -1
    rng = np.random.default_rng(settings["seed"])
    boot = [
        _weighted_median(slope[pick], span[pick])
        for pick in (rng.integers(0, len(slope), len(slope)) for _ in range(settings["bootstrap"]))
    ]
    ci = _pct(boot, [2.5, 97.5])
    support = float(span[np.sign(slope) == sign].sum() / span.sum())
    # Unusable when the interval crosses zero (PHerc 175A: -0.03, CI -0.31..0.46); h needs
    # a clear majority of fibres as well (175A gave a coin toss, 0.50).
    usable = ci[0] * ci[1] > 0
    h = sign if usable and support >= MIN_H_SUPPORT else None
    report.update(
        w_per_turn=round(median, 4),
        w_per_turn_ci95=ci,
        w_per_turn_chain_p25_p75=_pct(slope, [25, 75]),
        h=h,
        h_majority=sign,
        h_support=round(support, 4),
        usable=usable,
        turns_covered=round(float(span.sum()), 1),
    )
    if h is None:
        report["note"] = (
            "h undetermined: the fibre slopes' interval crosses zero or fewer than "
            f"{MIN_H_SUPPORT:.0%} of the fibres agree; pass --handedness to extract-spiral"
        )
    return h, abs(median) if usable else None, report


# --- CT ----------------------------------------------------------------------------------


def _pitch(profile, step_um, settings):
    """Fundamental autocorrelation period of a detrended profile within pitch bounds, or None."""
    n = len(profile)
    width = max(3, int(round(settings["max_pitch_um"] / step_um)))
    kernel = np.ones(width) / width
    trend = np.convolve(np.pad(profile, width, mode="edge"), kernel, "same")[width:-width]
    x = profile - trend
    x = x - x.mean()
    if not np.any(x):
        return None
    lo = max(1, int(math.ceil(settings["min_pitch_um"] / step_um)))
    hi = min(n // 2, int(settings["max_pitch_um"] / step_um) + 1)
    if hi <= lo + 1:
        return None
    full = np.correlate(x, x, "full")[n - 1 :]
    corr = full / full[0]
    lags = np.arange(lo, hi)
    peaks = lags[(corr[lags] > corr[lags - 1]) & (corr[lags] >= corr[lags + 1])]
    # Prominence over the lowest correlation before the peak, then earliest peak within
    # FUNDAMENTAL_CORR_SHARE of the strongest positive peak so double-wall intra-sheet
    # sub-peaks (low correlation) are skipped while 2nd harmonics do not beat fundamentals.
    prominence = np.array([corr[k] - corr[1:k].min() for k in peaks]) if len(peaks) else []
    peaks = peaks[np.asarray(prominence) >= MIN_PROMINENCE]
    if not len(peaks):
        return None
    best_c = float(corr[peaks].max())
    if best_c > 0:
        strong = peaks[corr[peaks] >= FUNDAMENTAL_CORR_SHARE * best_c]
        k = int(strong[0]) if len(strong) else int(peaks[0])
    else:
        k = int(peaks[0])
    a, b, c = corr[k - 1], corr[k], corr[k + 1]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) else 0.0
    return (k + shift) * step_um


def _ct_plane_zs(cp, origin, high, n_planes):
    """Distribute ``n_planes`` Z levels across the overlap of ``umbilicus`` and field Z bounds."""
    z_lo = max(float(cp[0, 2]), float(origin[2]))
    z_hi = min(float(cp[-1, 2]), float(high[2]))
    if z_lo > z_hi:
        z_lo, z_hi = float(origin[2]), float(high[2])
    return z_lo + (np.arange(n_planes) + 0.5) / n_planes * (z_hi - z_lo)


def sheet_step_from_ct(source, umbilicus, ct_line, ct_step_um, settings):
    """Median ``|dW/dr| * CT pitch`` over ray windows; report dict.

    ``ct_line(xyz_world)`` returns CT values at world points along one ray (the CLI reads a
    small block around the ray and averages it). Rays go along +-X and +-Y from the axis.
    """
    from .field_correction import sample_field

    um = float(source.voxel_um)
    cp = np.asarray(umbilicus, float)
    origin = np.asarray(source.origin, float)
    high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing)
    zs = _ct_plane_zs(cp, origin, high, settings["ct_planes"])
    step = ct_step_um / um
    window = max(8, int(round(settings["ct_window_um"] / ct_step_um)))
    slopes, radii, pitches = [], [], []
    for z in zs:
        cx, cy = np.interp(z, cp[:, 2], cp[:, 0]), np.interp(z, cp[:, 2], cp[:, 1])
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            reach = min(
                (high[0] - cx) if dx > 0 else (cx - origin[0]) if dx < 0 else math.inf,
                (high[1] - cy) if dy > 0 else (cy - origin[1]) if dy < 0 else math.inf,
            )
            r = np.arange(settings["fibre_r_min_um"] / um, reach, step)
            if len(r) < window:
                continue
            xyz = np.column_stack([cx + dx * r, cy + dy * r, np.full(len(r), z)])
            w, ok, _ = sample_field(source, xyz)
            ct = np.asarray(ct_line(xyz), float)
            for a in range(0, len(r) - window + 1, window // 2):
                part = slice(a, a + window)
                if not ok[part].all() or r[part].min() * um < 2 * settings["fibre_r_min_um"]:
                    continue
                if np.mean(ct[part] == 0) > MAX_EMPTY_CT_SHARE:
                    continue  # outside the scanned or masked volume
                pitch = _pitch(ct[part], ct_step_um, settings)
                if pitch is None:
                    continue
                slopes.append(abs(np.polyfit(r[part] * um, w[part], 1)[0]))  # W per um
                radii.append(float(r[part].mean() * um))
                pitches.append(pitch)
    report = dict(method="ct-pitch-times-field-slope-v2", windows=len(slopes))
    if not slopes:
        return None, dict(report, reason="no ray window had valid W and a CT pitch")
    slopes, radii, pitches = np.asarray(slopes), np.asarray(radii), np.asarray(pitches)
    # Near-flat field (core, edge of the papyrus, gaps) says nothing about the sheet step.
    steep = slopes >= FLAT_SLOPE_FRACTION * np.median(slopes)
    report["flat_windows_dropped"] = int((~steep).sum())
    slopes, radii, pitches = slopes[steep], radii[steep], pitches[steep]
    if not len(slopes):
        return None, dict(report, reason="all ray windows were near-flat")
    values = slopes * pitches
    edges = np.percentile(radii, [0, 25, 50, 75, 100])
    bins = [
        dict(
            radius_um=[round(float(lo)), round(float(hi))],
            w_per_sheet_p50=_pct(values[(radii >= lo) & (radii <= hi)], 50)[0],
        )
        for lo, hi in zip(edges[:-1], edges[1:])
    ]
    report.update(
        w_per_sheet_p25_p50_p75=_pct(values, [25, 50, 75]),
        pitch_um_p25_p50_p75=_pct(pitches, [25, 50, 75]),
        by_radius=bins,
    )
    return float(np.median(values)), report


def ct_line_from_volume(volume, field_voxel_um):
    """``(ct_line, step_um, identity)`` for :func:`sheet_step_from_ct` on a CT ``Volume``.

    A ray point takes the mean of the 3 x 3 x 3 CT voxels around its nearest voxel, which
    damps the fibre texture; rays are sampled one CT voxel apart.
    """
    origin = np.asarray(volume.origin_xyz, float)
    spacing = np.asarray(volume.spacing_xyz, float)
    shape = np.asarray(volume.shape, np.int64)  # ZYX

    def ct_line(xyz):
        index = np.rint((np.asarray(xyz, float) * field_voxel_um - origin) / spacing)
        index = np.clip(index[:, ::-1].astype(np.int64), 1, shape - 2)  # ZYX, room for +-1
        lo, hi = index.min(0) - 1, index.max(0) + 2
        block = np.asarray(volume.read(lo, hi), float)
        local = index - lo
        total = np.zeros(len(local))
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    total += block[local[:, 0] + dz, local[:, 1] + dy, local[:, 2] + dx]
        return total / 27

    identity = dict(
        source=str(getattr(volume, "source", "")),
        origin_xyz_um=origin.tolist(),
        spacing_xyz_um=spacing.tolist(),
        shape_zyx=shape.tolist(),
    )
    return ct_line, float(spacing.min()), identity


def phase_from_ct(source, umbilicus, h, sheet_step, ct_line, ct_step_um, settings):
    """Estimate sheet phase in ``[0, 1)`` by 1st-harmonic CT phasor against spiral ``s``."""
    from .field_correction import sample_field

    settings = dict(DEFAULTS, **(settings or {}))
    um = float(source.voxel_um)
    cp = np.asarray(umbilicus, float)
    origin = np.asarray(source.origin, float)
    high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing)
    zs = _ct_plane_zs(cp, origin, high, settings["ct_planes"])
    step = ct_step_um / um
    window = max(8, int(round(settings["ct_window_um"] / ct_step_um)))
    windows = []
    slopes = []
    for z in zs:
        cx, cy = np.interp(z, cp[:, 2], cp[:, 0]), np.interp(z, cp[:, 2], cp[:, 1])
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            reach = min(
                (high[0] - cx) if dx > 0 else (cx - origin[0]) if dx < 0 else math.inf,
                (high[1] - cy) if dy > 0 else (cy - origin[1]) if dy < 0 else math.inf,
            )
            r = np.arange(settings["fibre_r_min_um"] / um, reach, step)
            if len(r) < window:
                continue
            xyz = np.column_stack([cx + dx * r, cy + dy * r, np.full(len(r), z)])
            w, ok, _ = sample_field(source, xyz)
            ct = np.asarray(ct_line(xyz), float)
            theta = np.arctan2(xyz[:, 1] - cy, xyz[:, 0] - cx) % (2 * math.pi)
            for a in range(0, len(r) - window + 1, window // 2):
                part = slice(a, a + window)
                if not ok[part].all() or r[part].min() * um < 2 * settings["fibre_r_min_um"]:
                    continue
                if np.mean(ct[part] == 0) > MAX_EMPTY_CT_SHARE:
                    continue
                s_w = w[part] / sheet_step - h * theta[part] / (2 * math.pi)
                if float(abs(s_w.max() - s_w.min())) < 2.0:
                    continue
                ds_dr = abs(float(np.polyfit(r[part] * um, s_w, 1)[0]))
                slopes.append(ds_dr)
                windows.append((s_w, ct[part]))
    total_windows = len(windows)
    base_report = dict(method="ct-phasor-v1", windows_total=total_windows)
    if not windows:
        return None, dict(base_report, windows_used=0, usable=False, reason="no valid CT windows")
    slopes_arr = np.asarray(slopes)
    steep = slopes_arr >= FLAT_SLOPE_FRACTION * float(np.median(slopes_arr))
    width = max(3, int(round(settings["max_pitch_um"] / ct_step_um)))
    kernel = np.ones(width) / width
    z1_list, z2_list = [], []
    for idx, keep in enumerate(steep):
        if not keep:
            continue
        s_w, ct_w = windows[idx]
        n_cycles = int(math.floor(abs(float(s_w[-1] - s_w[0]))))
        if n_cycles < 2:
            continue
        deltas = np.abs(s_w - s_w[0])
        if np.all(np.diff(s_w) > 0) or np.all(np.diff(s_w) < 0):
            stop = int(np.searchsorted(deltas, float(n_cycles), side="right"))
            s_w, ct_w = s_w[:stop], ct_w[:stop]
        else:
            sel = deltas <= float(n_cycles)
            s_w, ct_w = s_w[sel], ct_w[sel]
        if len(s_w) < 8:
            continue
        trend = np.convolve(np.pad(ct_w, width, mode="edge"), kernel, "same")[width:-width]
        x = ct_w - trend
        x = x - x.mean()
        std = float(x.std())
        if std <= 1e-12:
            continue
        x_norm = x / std
        ds_step = np.abs(np.gradient(s_w))
        ds_sum = float(ds_step.sum())
        if ds_sum <= 0:
            continue
        w_ds = ds_step / ds_sum
        z1 = complex(np.sum(w_ds * x_norm * np.exp(1j * 2 * math.pi * s_w)))
        if abs(z1) <= 1e-12:
            continue
        z2 = complex(np.sum(w_ds * x_norm * np.exp(1j * 4 * math.pi * s_w)))
        z1_list.append(z1)
        z2_list.append(z2)
    if not z1_list:
        return None, dict(
            base_report,
            windows_used=0,
            usable=False,
            reason="all CT windows flat or unmodulated",
        )
    z1_arr = np.asarray(z1_list, dtype=np.complex128)
    z2_arr = np.asarray(z2_list, dtype=np.complex128)
    a1 = np.abs(z1_arr)
    u1 = z1_arr / a1
    coherence = float(np.abs(u1.mean()))
    mean_z = complex(np.sum(a1 * u1) / np.sum(a1))
    if abs(mean_z) <= 1e-12:
        return None, dict(
            base_report,
            windows_used=len(u1),
            coherence=round(coherence, 4),
            usable=False,
            reason="mean phasor collapsed to zero",
        )
    phase = float((math.atan2(mean_z.imag, mean_z.real) / (2 * math.pi)) % 1.0)
    phase_r = round(phase, 6)
    if phase_r >= 1.0:
        phase_r = 0.0
    rng = np.random.default_rng(settings["seed"])
    picks = rng.integers(0, len(u1), size=(settings["bootstrap"], len(u1)))
    weighted_u = (a1 * u1)[picks].sum(axis=1)
    good_b = np.abs(weighted_u) > 1e-12
    if good_b.any():
        angles = np.angle(weighted_u[good_b] * np.conj(mean_z)) / (2 * math.pi)
        lo_b, hi_b = (float(v) for v in np.percentile(angles, [2.5, 97.5]))
    else:
        lo_b, hi_b = -0.5, 0.5
    ci_width = hi_b - lo_b
    ci_lo = round(float((phase_r + lo_b) % 1.0), 6)
    ci_hi = round(float((phase_r + hi_b) % 1.0), 6)
    usable = (
        len(u1) >= MIN_PHASE_WINDOWS
        and coherence >= MIN_PHASE_COHERENCE
        and ci_width <= MAX_PHASE_CI_WIDTH
    )
    report = dict(
        base_report,
        windows_used=int(len(u1)),
        coherence=round(coherence, 4),
        phase=phase_r,
        ci_width=round(ci_width, 4),
        phase_ci95=[ci_lo if ci_lo < 1.0 else 0.0, ci_hi if ci_hi < 1.0 else 0.0],
        second_harmonic_ratio_p50=round(float(np.median(np.abs(z2_arr) / a1)), 4),
        usable=bool(usable),
    )
    if not usable:
        report["reason"] = (
            f"need windows>={MIN_PHASE_WINDOWS}, coherence>={MIN_PHASE_COHERENCE}, "
            f"ci_width<={MAX_PHASE_CI_WIDTH}"
        )
    return (phase_r if usable else None), report


def measure_hv_offset(source, tagged_chains, umbilicus, h, sheet_step, settings):
    """Estimate signed physical offset from H to V fibres in um and sheets."""
    from scipy.spatial import cKDTree

    from .field_correction import gather, sample_field, sample_field_gradient
    from .spiral_orientation import radial_w_sign

    settings = dict(DEFAULTS, **(settings or {}))
    h_chains, v_chains = [], []
    for fid, fam, pts in tagged_chains:
        if fam == "H":
            h_chains.append((fid, pts))
        elif fam == "V":
            v_chains.append((fid, pts))
    report = dict(
        method="hv-spatial-offset-v1",
        h_chains=len(h_chains),
        v_chains=len(v_chains),
        usable=False,
    )
    if not h_chains or not v_chains:
        report["reason"] = "requires both H and V labelled fibre chains"
        return None, None, report
    um = float(source.voxel_um)
    origin = np.asarray(source.origin, float)
    high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing)

    def sample_w(pts):
        return sample_field(source, pts)[:2]

    step_w = settings["fibre_step_um"] / um
    r_min_w = settings["fibre_r_min_um"] / um
    h_samples = gather(
        h_chains,
        umbilicus=umbilicus,
        h=h,
        sheet_step=sheet_step,
        sample=sample_w,
        step=step_w,
        r_min=r_min_w,
        box=(origin, high),
    )
    v_samples = gather(
        v_chains,
        umbilicus=umbilicus,
        h=h,
        sheet_step=sheet_step,
        sample=sample_w,
        step=step_w,
        r_min=r_min_w,
        box=(origin, high),
    )
    report["h_samples"] = int(len(h_samples.s))
    report["v_samples"] = int(len(v_samples.s))
    if not len(h_samples.s) or not len(v_samples.s):
        report["reason"] = "no H or V sample inside valid field support"
        return None, None, report

    _, ok_h, slope_h, grad_h = sample_field_gradient(source, h_samples.points)
    _, ok_v, slope_v, grad_v = sample_field_gradient(source, v_samples.points)
    h_valid = ok_h & (slope_h > 0)
    v_valid = ok_v & (slope_v > 0)
    if not h_valid.any() or not v_valid.any():
        report["reason"] = "no H or V sample with positive field gradient"
        return None, None, report

    h_pts = h_samples.points[h_valid]
    v_pts = v_samples.points[v_valid]
    tree = cKDTree(h_pts)
    r_max = settings["hv_pair_radius_um"] / um
    dists, nn = tree.query(v_pts, distance_upper_bound=r_max)
    matched = np.isfinite(dists) & (nn < len(h_pts))
    if not matched.any():
        report.update(pairs=0, v_chains_paired=0, reason="no H/V pair within hv_pair_radius_um")
        return None, None, report

    gh_m = grad_h[h_valid][nn[matched]]
    gv_m = grad_v[v_valid][matched]
    aligned = np.einsum("ij,ij->i", gh_m, gv_m) > 0
    ds_m = v_samples.s[v_valid][matched] - h_samples.s[h_valid][nn[matched]]
    keep = aligned & (np.abs(ds_m) < 0.45)
    if not keep.any():
        report.update(pairs=0, v_chains_paired=0, reason="no aligned H/V pair within half a sheet")
        return None, None, report

    ds_k = ds_m[keep]
    sh_m = slope_h[h_valid][nn[matched]][keep]
    sv_m = slope_v[v_valid][matched][keep]
    sheets_per_um = 0.5 * (sv_m + sh_m) / (sheet_step * um)
    pair_um = ds_k / sheets_per_um
    v_chain_k = v_samples.chain[v_valid][matched][keep]
    uniq_chains, inv = np.unique(v_chain_k, return_inverse=True)
    chain_um = np.array([float(np.median(pair_um[inv == i])) for i in range(len(uniq_chains))])
    chain_sh = np.array([float(np.median(ds_k[inv == i])) for i in range(len(uniq_chains))])
    offset_um = float(np.median(chain_um))
    offset_sheets = float(np.median(chain_sh))
    rng = np.random.default_rng(settings["seed"])
    boot = [
        float(np.median(chain_um[pick]))
        for pick in (
            rng.integers(0, len(chain_um), len(chain_um)) for _ in range(settings["bootstrap"])
        )
    ]
    w_sign = radial_w_sign(source, umbilicus)
    usable = len(pair_um) >= settings["min_hv_pairs"] and len(uniq_chains) >= 4
    report.update(
        pairs=int(len(pair_um)),
        v_chains_paired=int(len(uniq_chains)),
        offset_um=round(offset_um, 2),
        offset_outward_um=round(w_sign * offset_um, 2),
        offset_sheets=round(offset_sheets, 6),
        offset_um_ci95=_pct(boot, [2.5, 97.5]),
        radial_w_sign=w_sign,
        usable=bool(usable),
    )
    if not usable:
        report["reason"] = f"need pairs>={settings['min_hv_pairs']} and v_chains_paired>=4"
        return None, None, report
    return offset_um, offset_sheets, report


# --- command -----------------------------------------------------------------------------


def calibrate_spiral(
    request,
    output,
    *,
    fibres=None,
    ct=None,
    orientation=None,
    correction=None,
    settings=None,
    apply_estimates=False,
):
    """Measure umbilicus, estimate ``h`` and ``sheet_step``; write recipe and report.

    ``request`` has ``field`` and ``geometry`` (``extract-spiral --config`` format; other
    keys are kept in the recipe). ``fibres`` is ``(afv_path, geometry_path or None,
    family)``; ``ct`` is ``(ct_line, step_um, identity)``; ``orientation`` is an optional
    dict of ``z_direction_is_top_to_bottom``, ``left_handed_coordinates``, and/or
    ``spiral_outward_sense``; ``correction`` is an optional loaded drift correction. When
    ``apply_estimates=True``, usable CT/catalog/fibre estimates populate ``sheet_step``,
    ``h``, ``phase`` and ``hv_offset_sheets`` in ``recipe.json`` unless explicitly
    overridden in ``request``.
    """
    from .spiral_grid import _CorrectedView
    from .spiral_orientation import (
        handedness_from_sense,
        outward_sense_from_handedness,
        radial_w_sign,
        resolve_orientation,
        spiral_outward_sense_for,
    )
    from .surface_sources import FieldSource

    settings = dict(DEFAULTS, **(settings or {}))
    raw_explicit_sense = (
        orientation.get("spiral_outward_sense") if orientation is not None else None
    )
    orient = resolve_orientation(**(orientation or {})) if orientation is not None else None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with FieldSource(request["field"], request["geometry"]) as raw_source:
        geometry_step = float(raw_source.sheet_step)
        effective_step = float(request.get("sheet_step", geometry_step))
        source = (
            _CorrectedView(raw_source, correction, effective_step)
            if correction is not None
            else raw_source
        )
        if request.get("umbilicus"):
            umbilicus = np.asarray(request["umbilicus"], float)
            axis = dict(method="given", points=len(umbilicus))
        else:
            umbilicus, axis = umbilicus_from_field(raw_source, settings)
        report = dict(
            schema=SCHEMA,
            settings=settings,
            apply_estimates=bool(apply_estimates),
            umbilicus=axis,
        )
        h_catalog = None
        h_explicit_sense = None
        w_sign = None
        z_top = lh = catalog_default_sense = None
        if orient is not None:
            w_sign = radial_w_sign(source, umbilicus)
            z_top = orient["z_direction_is_top_to_bottom"]
            lh = orient["left_handed_coordinates"]
            catalog_default_sense = (
                spiral_outward_sense_for(z_top, lh)
                if (z_top is not None and lh is not None)
                else None
            )
            h_catalog = (
                handedness_from_sense(catalog_default_sense, w_sign)
                if catalog_default_sense is not None
                else None
            )
            if raw_explicit_sense is not None:
                h_explicit_sense = handedness_from_sense(orient["spiral_outward_sense"], w_sign)
                if request.get("h") is not None and request["h"] != h_explicit_sense:
                    raise ValueError(
                        f"explicit h={request['h']} contradicts explicit spiral_outward_sense="
                        f"{orient['spiral_outward_sense']!r} (w_sign={w_sign:+d} -> "
                        f"h={h_explicit_sense:+d})"
                    )
                if h_catalog is None:
                    h_catalog = h_explicit_sense

        h = step_fibres = None
        tagged_fibres = None
        if fibres is not None:
            path, geometry_path, family = fibres
            tagged_fibres = list(
                afv_tagged_chains(path, geometry_path, float(source.voxel_um), settings, family)
            )
            h_only = [(fid, pts) for fid, fam, pts in tagged_fibres if fam != "V"]
            h_chains_in = h_only if h_only else [(fid, pts) for fid, _, pts in tagged_fibres]
            h, step_fibres, report["fibres"] = turns_from_fibres(
                source, h_chains_in, umbilicus, settings
            )

        step_ct = None
        if ct is not None:
            ct_line, step_um, identity = ct
            step_ct, report["ct"] = sheet_step_from_ct(
                source, umbilicus, ct_line, step_um, settings
            )
            report["ct"]["source"] = identity

        if "sheet_step" in request:
            chosen = float(request["sheet_step"])
            step_source = "request"
        elif apply_estimates and step_ct is not None:
            chosen = float(step_ct)
            step_source = "ct_estimate"
        elif apply_estimates and step_fibres is not None:
            chosen = float(step_fibres)
            step_source = "fibres_estimate"
        else:
            chosen = geometry_step
            step_source = "geometry"

        given = request.get("h")
        if given is not None:
            chosen_h, h_source = given, "request"
        elif raw_explicit_sense is not None:
            chosen_h, h_source = h_explicit_sense, "spiral_outward_sense"
        elif apply_estimates and h_catalog is not None:
            chosen_h, h_source = h_catalog, "catalog"
        elif apply_estimates and h is not None:
            chosen_h, h_source = h, "fibres_estimate"
        else:
            chosen_h, h_source = None, None

        effective_sense = None
        if orient is not None:
            effective_sense = (
                outward_sense_from_handedness(chosen_h, w_sign)
                if chosen_h is not None
                else orient["spiral_outward_sense"]
            )
            orient_rep = dict(
                z_direction_is_top_to_bottom=z_top,
                left_handed_coordinates=lh,
                spiral_outward_sense=effective_sense,
                radial_w_sign=w_sign,
                catalog_h=h_catalog,
            )
            if catalog_default_sense is not None:
                orient_rep["catalog_spiral_outward_sense"] = catalog_default_sense
                if effective_sense is not None and effective_sense != catalog_default_sense:
                    orient_rep["sense_override"] = True
            report["orientation"] = orient_rep

        phase_est = None
        if ct is not None and chosen_h is not None:
            phase_est, phase_report = phase_from_ct(
                source, umbilicus, chosen_h, chosen, ct[0], ct[1], settings
            )
            report["phase"] = dict(
                value=request.get("phase") if request.get("phase") is not None else phase_est,
                source="request"
                if request.get("phase") is not None
                else ("ct_phasor" if phase_est is not None else None),
                **phase_report,
            )
        else:
            report["phase"] = dict(
                value=None,
                note="not measured: extract a few turns at several --phase values and choose with ink",
            )

        hv_sheets = None
        if tagged_fibres is not None and chosen_h is not None and fibres[2] in ("HV", "all", None):
            has_h = any(fam == "H" for _, fam, _ in tagged_fibres)
            has_v = any(fam == "V" for _, fam, _ in tagged_fibres)
            if has_h and has_v:
                _, hv_sheets, hv_report = measure_hv_offset(
                    source, tagged_fibres, umbilicus, chosen_h, chosen, settings
                )
                if phase_est is not None and hv_sheets is not None:
                    hv_report["recto_phase_estimate"] = round(
                        float((phase_est - 0.5 * hv_sheets) % 1.0), 6
                    )
                    hv_report["verso_phase_estimate"] = round(
                        float((phase_est + 0.5 * hv_sheets) % 1.0), 6
                    )
                report["hv_offset"] = hv_report

    report["sheet_step"] = dict(
        chosen=round(chosen, 4),
        source=step_source,
        ct_estimate=None if step_ct is None else round(step_ct, 4),
        ct_estimate_p25_p75=None
        if step_ct is None
        else [report["ct"]["w_per_sheet_p25_p50_p75"][i] for i in (0, 2)],
        fibres_estimate=None if step_fibres is None else round(step_fibres, 4),
        note="estimates: extract a few turns with each candidate and check on CT that "
        "consecutive turns are one sheet apart, then pass --calibrated-sheet-step",
    )
    report["h"] = dict(
        value=chosen_h,
        source=h_source,
        catalog_estimate=h_catalog,
        fibres_estimate=h,
        note="estimate: extract a few turns with each sign and check on CT that "
        "consecutive turns are one sheet apart, then pass --handedness",
    )
    recipe = {k: v for k, v in request.items() if k not in ("umbilicus", "h", "sheet_step")}
    recipe["umbilicus"] = [[round(float(v), 4) for v in p] for p in umbilicus]
    recipe["sheet_step"] = chosen
    if chosen_h is not None:
        recipe["h"] = chosen_h
    if apply_estimates and phase_est is not None and request.get("phase") is None:
        recipe["phase"] = phase_est
    if apply_estimates and hv_sheets is not None and "hv_offset_sheets" not in request:
        recipe["hv_offset_sheets"] = round(float(hv_sheets), 6)
    if orient is not None and any(v is not None for v in orient.values()):
        recipe["grid_layout"] = "catalog"
        for k in ("z_direction_is_top_to_bottom", "left_handed_coordinates"):
            if orient[k] is not None:
                recipe[k] = orient[k]
        need_recipe_sense = raw_explicit_sense is not None or (
            catalog_default_sense is not None
            and effective_sense is not None
            and effective_sense != catalog_default_sense
        )
        if need_recipe_sense and effective_sense is not None:
            recipe["spiral_outward_sense"] = effective_sense
    atomic_json(output / "recipe.json", recipe)
    report["recipe"] = "recipe.json"
    atomic_json(output / "SPIRAL-CALIBRATION.json", report)
    return report
