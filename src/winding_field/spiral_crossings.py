"""Relative-winding ray crossings of a saved field, for villa's spiral fit.

The output is a ``winding_inference_crossings`` v1 store, the compact format that
``spiral-fitting/winding_supervision.py`` (ScrollPrize/villa) reads with
``dense_spacing_mode = winding_model``; see docs/SPIRAL-CROSSINGS.md. Each ray is a
straight line through a seed node along the field gradient; its crossings are the
points where the normalized field ``W = value / sheet_step`` passes an integer, so two
crossings ``k`` apart on one ray state "these points are ``k`` windings apart". Only
the trusted middle of each ray is kept: a ray ends at the first unsupported sample, at
a retreat of W, at a skipped integer, or at a gap between crossings that departs from
the ray's median gap. An optional scroll mask in fit voxels is extra support, for fields
that are defined beyond the papyrus. Nothing here asserts absolute winding numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ARTIFACT_TYPE = "winding_inference_crossings"
FORMAT_VERSION = 1
PRODUCER = "winding-field-cli export-spiral-crossings"
SCHEMA = "winding-field-spiral-crossings-request-v1"
VILLA_READER = "ScrollPrize/villa spiral-fitting/winding_supervision.py @ fef8429"

# Why a ray ended on the side that limited it (``cut_reason`` sidecar values).
CUT = {
    "length": 0,
    "support": 1,
    "retreat": 2,
    "skip": 3,
    "gap": 4,
    "max_crossings": 5,
}

DEFAULTS = dict(
    seed_spacing=60.0,
    max_ray_um=4000.0,
    max_crossings=32,
    edge_trim=2,
    min_crossings=3,
    gap_tolerance=0.25,
    retreat_tolerance=0.05,
    edge_margin=2,
    block_nodes=48,
    fit_origin_um=(0.0, 0.0, 0.0),
    z_range=None,
    w_range=None,
)


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_fingerprint(manifest: dict) -> str:
    """The reader's identity rule: canonical digest without timing/scheduling fields."""
    view = json.loads(json.dumps(manifest))
    for key in ("fingerprint", "elapsed_seconds", "export_workers", "rays_per_task"):
        view.pop(key, None)
    for shard in view.get("shards", []):
        shard.pop("elapsed_seconds", None)
    return _digest(view)


# --------------------------------------------------------------------------- source


def _open(source: dict):
    from .surface_sources import FieldSource

    if "run" in source:
        from .field import open_field

        return open_field(source["run"])
    return FieldSource(source["field"], source["geometry"], cache_bytes=256 << 20)


_OPEN: dict = {}


def _cached_field(source: dict):
    """The field for ``source``, opened once per process and reused across blocks."""
    key = json.dumps(source, sort_keys=True)
    if key not in _OPEN:
        _close_cached()
        field = _open(source)
        _OPEN[key] = (field, field.__enter__())
    return _OPEN[key][1]


def _close_cached():
    while _OPEN:
        _, (field, _) = _OPEN.popitem()
        field.__exit__(None, None, None)
    _MASKS.clear()


_MASKS: dict = {}


def _cached_mask(path):
    """The scroll mask at ``path``, memory-mapped once per process and export."""
    if path is None:
        return None
    if path not in _MASKS:
        _MASKS[path] = np.load(path, mmap_mode="r", allow_pickle=False)
    return _MASKS[path]


def _in_mask(mask, voxels, fit_zyx):
    """Whether the mask voxel that contains each fit-voxel point is nonzero; mask voxel
    ``i`` covers fit voxels ``[i * voxels, (i + 1) * voxels)``, outside the array is False."""
    index = np.floor(np.asarray(fit_zyx, float) / voxels)
    inside = np.all((index >= 0) & (index < np.asarray(mask.shape)), axis=-1)
    index = np.where(inside[..., None], index, 0).astype(np.int64)
    return inside & (mask[index[..., 0], index[..., 1], index[..., 2]] != 0)


def _in_bands(level, bands):
    keep = np.zeros(len(level), bool)
    for w0, w1 in bands:
        keep |= (level >= w0) & (level <= w1)
    return keep


def _geometry(source: dict) -> dict:
    if "run" in source:
        meta = json.loads((Path(source["run"]) / "FIELD.json").read_bytes())
        return meta["geometry"]
    return source["geometry"]


class _Frame:
    """Field nodes <-> micrometres <-> spiral fit voxels (ZYX)."""

    def __init__(self, geometry: dict, fit_voxel_um: float, fit_origin_um):
        self.voxel_um = float(geometry["voxel_um"])
        self.origin_um = np.asarray(geometry["origin_xyz"], float) * self.voxel_um
        self.spacing_um = np.asarray(geometry["spacing_xyz"], float) * self.voxel_um
        self.shape_zyx = tuple(int(n) for n in geometry["shape_zyx"])
        self.sheet_step = float(geometry["sheet_step"])
        if not self.sheet_step:
            raise ValueError("sheet_step must be nonzero")
        self.fit_voxel_um = float(fit_voxel_um)
        if not self.fit_voxel_um > 0:
            raise ValueError("--fit-voxel-um must be positive")
        self.fit_origin_um = np.asarray(fit_origin_um, float)

    def node_to_um(self, node_zyx):
        return self.origin_um + np.asarray(node_zyx, float)[..., ::-1] * self.spacing_um

    def um_to_node(self, um_xyz):
        return ((np.asarray(um_xyz, float) - self.origin_um) / self.spacing_um)[..., ::-1]

    def um_to_fit(self, um_xyz):
        return ((np.asarray(um_xyz, float) - self.fit_origin_um) / self.fit_voxel_um)[..., ::-1]

    def fit_to_um(self, fit_zyx):
        return np.asarray(fit_zyx, float)[..., ::-1] * self.fit_voxel_um + self.fit_origin_um


# --------------------------------------------------------------------------- sampling


def _trilinear(values, valid, nodes):
    """W and support at fractional ZYX crop nodes; a sample needs all 8 corners."""
    shape = np.asarray(values.shape)
    base = np.floor(nodes).astype(np.int64)
    inside = np.all((base >= 0) & (base + 1 < shape), axis=-1)
    base = np.where(inside[..., None], base, 0)
    frac = nodes - base
    out = np.zeros(nodes.shape[:-1])
    ok = inside.copy()
    for dz in (0, 1):
        wz = frac[..., 0] if dz else 1 - frac[..., 0]
        for dy in (0, 1):
            wy = frac[..., 1] if dy else 1 - frac[..., 1]
            for dx in (0, 1):
                wx = frac[..., 2] if dx else 1 - frac[..., 2]
                z, y, x = base[..., 0] + dz, base[..., 1] + dy, base[..., 2] + dx
                out += wz * wy * wx * values[z, y, x]
                ok &= valid[z, y, x]
    return out, ok


def _trilinear_torch(values, valid, nodes, device):
    """_trilinear with torch on ``device``: the same float64 operations per sample, so the same
    values (each elementwise op is its own kernel; nothing is fused or reordered)."""
    import torch

    dev = torch.device(device)
    v = torch.from_numpy(np.ascontiguousarray(values, np.float64)).to(dev)
    ok_grid = torch.from_numpy(np.ascontiguousarray(valid, bool)).to(dev)
    shape = torch.tensor(values.shape, device=dev)
    flat = nodes.reshape(-1, 3)
    out_all = np.zeros(len(flat))
    ok_all = np.zeros(len(flat), bool)
    part = 1 << 22
    for lo in range(0, len(flat), part):
        q = torch.from_numpy(np.ascontiguousarray(flat[lo : lo + part], np.float64)).to(dev)
        base = torch.floor(q).to(torch.int64)
        inside = ((base >= 0) & (base + 1 < shape)).all(dim=-1)
        base = torch.where(inside[:, None], base, 0)
        frac = q - base
        out = torch.zeros(len(q), dtype=torch.float64, device=dev)
        ok = inside.clone()
        for dz in (0, 1):
            wz = frac[:, 0] if dz else 1 - frac[:, 0]
            for dy in (0, 1):
                wy = frac[:, 1] if dy else 1 - frac[:, 1]
                for dx in (0, 1):
                    wx = frac[:, 2] if dx else 1 - frac[:, 2]
                    z, y, x = base[:, 0] + dz, base[:, 1] + dy, base[:, 2] + dx
                    out += wz * wy * wx * v[z, y, x]
                    ok &= ok_grid[z, y, x]
        out_all[lo : lo + part] = out.cpu().numpy()
        ok_all[lo : lo + part] = ok.cpu().numpy()
    return out_all.reshape(nodes.shape[:-1]), ok_all.reshape(nodes.shape[:-1])


def _first_true(mask, axis_len):
    """Index of the first True per row, ``axis_len`` when none."""
    any_ = mask.any(axis=1)
    return np.where(any_, mask.argmax(axis=1), axis_len)


def _subnode_gradient(frame, w, valid, trusted, local):
    """Support and gradient (XYZ, per micrometre) at fractional crop nodes, for seeds between
    nodes: trusted at all 8 corners, then trilinear central differences one node apart."""
    _, keep = _trilinear(trusted.astype(np.float32), trusted, local)
    grad = np.zeros((len(local), 3))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = 1.0
        w_hi, ok_hi = _trilinear(w, valid, local + step)
        w_lo, ok_lo = _trilinear(w, valid, local - step)
        keep &= ok_hi & ok_lo
        grad[:, 2 - axis] = np.where(keep, w_hi - w_lo, 0.0) / (2 * frame.spacing_um[2 - axis])
    return keep, grad


def _node_gradient(frame, w, valid, trusted, local):
    """Support and central-difference gradient (XYZ, per micrometre) at whole crop nodes;
    needs both neighbours per axis."""
    keep = trusted[tuple(local.T)]
    grad = np.zeros((len(local), 3))
    for axis in range(3):
        step = np.zeros(3, np.int64)
        step[axis] = 1
        hi, lo = local + step, local - step
        inside = np.all((lo >= 0) & (hi < np.asarray(w.shape)), axis=1)
        keep &= inside
        hi, lo = np.where(inside[:, None], hi, local), np.where(inside[:, None], lo, local)
        keep &= valid[tuple(hi.T)] & valid[tuple(lo.T)]
        grad[:, 2 - axis] = (w[tuple(hi.T)] - w[tuple(lo.T)]) / (2 * frame.spacing_um[2 - axis])
    return keep, grad


def _rays_in_block(frame, values, valid, crop_lo, seeds, settings, device=None, mask=None):
    """Crossings of every ray seeded at ``seeds`` (global ZYX nodes) in one crop."""
    from scipy import ndimage

    w = values / frame.sheet_step
    margin = int(settings["edge_margin"])
    if margin > 0:
        trusted = ndimage.binary_erosion(valid, iterations=margin, border_value=0)
    else:
        trusted = valid
    local = seeds - crop_lo
    gradient = _subnode_gradient if settings.get("subnode_seeds") else _node_gradient
    keep, grad = gradient(frame, w, valid, trusted, local)
    norm = np.linalg.norm(grad, axis=1)
    keep &= np.isfinite(norm) & (norm > 0)
    seeds, local, grad, norm = seeds[keep], local[keep], grad[keep], norm[keep]
    if not len(seeds):
        return [], 0
    direction_um = grad / norm[:, None]  # XYZ unit vectors toward W + 1
    # half a field node by default; --step-um samples finer on coarse fields, where two
    # sheets can fall inside one half-node step (cut as `skip`)
    h = float(settings.get("step_um") or 0.5 * float(frame.spacing_um.min()))
    half = int(math.ceil(0.5 * settings["max_ray_um"] / h))
    steps = np.arange(-half, half + 1) * h  # micrometres along the ray
    centre = half
    seed_um = frame.node_to_um(seeds)
    points_um = seed_um[:, None, :] + steps[None, :, None] * direction_um[:, None, :]
    nodes = frame.um_to_node(points_um) - crop_lo
    if device is None:
        wv, ok = _trilinear(w, valid, nodes)
    else:
        wv, ok = _trilinear_torch(w, valid, nodes, device)
    if mask is not None:
        # the scroll mask is support too: a ray ends where it leaves the papyrus
        ok &= _in_mask(mask, settings["support_mask"]["voxels"], frame.um_to_fit(points_um))
    n_t = len(steps)
    tol = float(settings["retreat_tolerance"])
    level = np.floor(wv)
    dw = np.diff(wv, axis=1)
    dl = np.diff(level, axis=1)
    bad_step = (dw < -tol) | (dl < 0) | (dl > 1)
    reason_step = np.where(dl > 1, CUT["skip"], CUT["retreat"])
    bad_point = ~ok
    # walk outward from the centre on both sides, all rays at once
    rows = np.flatnonzero(ok[:, centre])
    results = []
    if len(rows):
        f_bad_pt = bad_point[rows, centre + 1 :]
        f_bad_st = bad_step[rows, centre:]
        f_pt = _first_true(f_bad_pt, f_bad_pt.shape[1])
        f_st = _first_true(f_bad_st, f_bad_st.shape[1])
        f_support = (f_pt <= f_st) & (f_pt < f_bad_pt.shape[1])
        f_step = ~f_support & (f_st < f_bad_st.shape[1])
        hi_idx = np.where(f_support, centre + f_pt, np.where(f_step, centre + f_st, n_t - 1))
        f_st_c = np.minimum(f_st, f_bad_st.shape[1] - 1)
        hi_reason = np.where(
            f_support,
            CUT["support"],
            np.where(f_step, reason_step[rows, centre + f_st_c], CUT["length"]),
        )
        b_bad_pt = bad_point[rows, :centre][:, ::-1]
        b_bad_st = bad_step[rows, :centre][:, ::-1]
        b_pt = _first_true(b_bad_pt, b_bad_pt.shape[1])
        b_st = _first_true(b_bad_st, b_bad_st.shape[1])
        b_support = (b_pt <= b_st) & (b_pt < b_bad_pt.shape[1])
        b_step = ~b_support & (b_st < b_bad_st.shape[1])
        lo_idx = np.where(b_support, centre - b_pt, np.where(b_step, centre - b_st, 0))
        b_st_c = np.minimum(b_st, b_bad_st.shape[1] - 1)
        lo_reason = np.where(
            b_support,
            CUT["support"],
            np.where(b_step, reason_step[rows, centre - 1 - b_st_c], CUT["length"]),
        )
        # crossings: level steps by one between samples j and j + 1, both inside [lo, hi]
        j = np.arange(n_t - 1)
        jump = (dl[rows] == 1) & (j[None] >= lo_idx[:, None]) & (j[None] < hi_idx[:, None])
        r, c = np.nonzero(jump)
        k_all = level[rows[r], c + 1]
        w0, w1 = wv[rows[r], c], wv[rows[r], c + 1]
        t_all = steps[c] + (k_all - w0) / (w1 - w0) * h
        counts = np.bincount(r, minlength=len(rows))
        ends = np.cumsum(counts)
        for q in np.flatnonzero(counts >= 2):
            a, b = ends[q] - counts[q], ends[q]
            crossings = t_all[a:b], k_all[a:b].astype(np.int64)
            results.append((int(rows[q]), crossings, int(lo_reason[q]), int(hi_reason[q])))
    out = []
    for i, (t_um, k), lo_reason, hi_reason in results:
        kept = _trusted_run(t_um, k, settings)
        if kept is None:
            continue
        a, b, lo_reason2, hi_reason2 = kept
        t_um, k = t_um[a:b], k[a:b]
        trim = int(settings["edge_trim"])
        if trim:
            t_um, k = t_um[trim:-trim], k[trim:-trim]
        lo_cut = lo_reason if lo_reason2 is None else lo_reason2
        hi_cut = hi_reason if hi_reason2 is None else hi_reason2
        pieces = [(0, len(k))]
        if settings.get("w_range"):
            # bands select crossings after the trim, so a band edge is not a support edge;
            # a ray that leaves and re-enters the band set gives one ray per in-band run
            inside = _in_bands(k, settings["w_range"]).astype(np.int8)
            edges = np.flatnonzero(np.diff(np.r_[0, inside, 0]))
            pieces = list(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for a, b in pieces:
            piece = _finish_ray(
                frame,
                settings,
                seeds[i],
                seed_um[i],
                direction_um[i],
                steps,
                wv[i],
                t_um[a:b],
                k[a:b],
                lo_cut if a == 0 else CUT["length"],
                hi_cut if b == len(k) else CUT["length"],
            )
            if piece is not None:
                out.append(piece)
    return out, int(keep.sum())


def _median(x):
    """np.median of a short 1-D array, as a Python float (same value, without numpy overhead)."""
    v = sorted(x.tolist())
    n = len(v)
    return float(v[n // 2]) if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _finish_ray(frame, settings, seed, seed_um, direction, steps, wv, t_um, k, lo_cut, hi_cut):
    """One store ray from a run of crossings, or None when it is too short."""
    if len(k) < int(settings["min_crossings"]):
        return None
    maxc = int(settings["max_crossings"])
    if len(k) > maxc:
        mid = int(np.argmin(np.abs(t_um)))
        a = max(0, min(len(k) - maxc, mid - maxc // 2))
        t_um, k = t_um[a : a + maxc], k[a : a + maxc]
        lo_cut = hi_cut = CUT["max_crossings"]
    gaps = np.diff(t_um)
    med = _median(gaps)
    if med < float(settings.get("min_gap_um") or 0.0):
        # crossings closer than a plausible sheet pitch: the field counts more levels than there
        # are sheets (PHercParis4 coarse field: two crossings per CT sheet in tight rays)
        return None
    confidence = float(
        np.clip(1 - np.max(np.abs(gaps / med - 1)) / settings["gap_tolerance"], 0, 1)
    )
    t0 = float(t_um[0])
    origin_um = seed_um + t0 * direction
    return dict(
        seed=seed,
        origin_fit=frame.um_to_fit(origin_um),
        step_fit=direction[::-1].copy(),
        t_fit=(t_um - t0) / frame.fit_voxel_um,
        level=k,
        seed_winding=int(np.round(np.interp(0.0, steps, wv))),
        confidence=confidence,
        cut=lo_cut,
        cut_hi=hi_cut,
        median_gap_um=med,
    )


def _trusted_run(t_um, k, settings):
    """The run of crossings around the seed whose gaps stay near the ray's median."""
    gaps = np.diff(t_um)
    if not len(gaps):
        return None
    med = _median(gaps)
    if not med > 0:
        return None
    good = np.abs(gaps / med - 1) <= float(settings["gap_tolerance"])
    # gap nearest the seed (t = 0)
    centre = int(np.argmin(np.abs(0.5 * (t_um[:-1] + t_um[1:]))))
    if not good[centre]:
        return None
    a = centre
    while a > 0 and good[a - 1]:
        a -= 1
    b = centre
    while b + 1 < len(good) and good[b + 1]:
        b += 1
    lo_reason = CUT["gap"] if a > 0 else None
    hi_reason = CUT["gap"] if b + 1 < len(good) else None
    return a, b + 2, lo_reason, hi_reason


# --------------------------------------------------------------------------- blocks


def _seed_lattice(frame, settings):
    """Global seed nodes per axis: a lattice anchored at node 0, ``seed_spacing`` fit voxels."""
    seed_um = float(settings["seed_spacing"]) * frame.fit_voxel_um
    axes = []
    for axis, n in enumerate(frame.shape_zyx):
        if settings.get("subnode_seeds"):
            # fractional nodes, so seeds can be closer than one field node (coarse fields)
            axes.append(np.arange(0, n - 1, seed_um / frame.spacing_um[2 - axis]))
            continue
        stride = max(1, int(round(seed_um / frame.spacing_um[2 - axis])))
        axes.append(np.arange(0, n, stride, dtype=np.int64))
    z = axes[0]
    if settings.get("z_range"):
        z0, z1 = settings["z_range"]
        # z_range is in fit voxels (half-open), like fit_spiral's z window
        z_um = frame.origin_um[2] + z * frame.spacing_um[2]
        z_fit = (z_um - frame.fit_origin_um[2]) / frame.fit_voxel_um
        z = z[(z_fit >= z0) & (z_fit < z1)]
    axes[0] = z
    return axes


def plan_blocks(frame, settings):
    """Deterministic list of (block index, seed nodes) in Z, Y, X block order."""
    axes = _seed_lattice(frame, settings)
    size = int(settings["block_nodes"])
    blocks = []
    edges = [np.arange(0, n, size) for n in frame.shape_zyx]
    for bz in edges[0]:
        zs = axes[0][(axes[0] >= bz) & (axes[0] < bz + size)]
        if not len(zs):
            continue
        for by in edges[1]:
            ys = axes[1][(axes[1] >= by) & (axes[1] < by + size)]
            if not len(ys):
                continue
            for bx in edges[2]:
                xs = axes[2][(axes[2] >= bx) & (axes[2] < bx + size)]
                if not len(xs):
                    continue
                blocks.append(((int(bz), int(by), int(bx)), (zs, ys, xs)))
    return blocks


def _halo_nodes(frame, settings):
    return int(math.ceil(0.5 * settings["max_ray_um"] / frame.spacing_um.min())) + 2


def _process_block(job):
    source, frame_args, settings, corner, seed_axes, part_path, device, mask_path = job
    part_path = Path(part_path)
    if part_path.exists():
        return part_path.name
    frame = _Frame(*frame_args)
    size = int(settings["block_nodes"])
    halo = _halo_nodes(frame, settings)
    shape = np.asarray(frame.shape_zyx)
    corner = np.asarray(corner)
    lo = np.maximum(corner - halo, 0)
    hi = np.minimum(corner + size + halo, shape)
    zs, ys, xs = (np.asarray(a) for a in seed_axes)
    seeds = np.stack(np.meshgrid(zs, ys, xs, indexing="ij"), -1).reshape(-1, 3)
    values, valid = _cached_field(source).read(lo.tolist(), hi.tolist())
    valid = valid & np.isfinite(values)
    # --w-range selects crossings after trimming (_rays_in_block), never the support
    seeds = seeds[valid[tuple(np.floor(seeds - lo).astype(np.int64).T)]]
    mask = _cached_mask(mask_path)
    if mask is not None:
        seed_fit = frame.um_to_fit(frame.node_to_um(seeds))
        seeds = seeds[_in_mask(mask, settings["support_mask"]["voxels"], seed_fit)]
    rays, seeded = (
        ([], 0)
        if not len(seeds)
        else _rays_in_block(frame, values, valid, lo, seeds, settings, device, mask)
    )
    arrays = _pack(rays, np.float32 if settings.get("subnode_seeds") else np.int64)
    arrays["seeded"] = np.asarray(seeded, np.int64)
    tmp = part_path.with_suffix(".tmp.npz")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(tmp, part_path)
    return part_path.name


def _pack(rays, seed_dtype=np.int64):
    n = len(rays)
    lengths = np.asarray([len(r["level"]) for r in rays], np.int64)
    return dict(
        ray_origin_zyx=np.asarray([r["origin_fit"] for r in rays], np.float32).reshape(n, 3),
        ray_step_zyx=np.asarray([r["step_fit"] for r in rays], np.float32).reshape(n, 3),
        crossing_offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
        crossing_t=(np.concatenate([r["t_fit"] for r in rays]) if n else np.empty(0)).astype(
            np.float32
        ),
        crossing_level=(np.concatenate([r["level"] for r in rays]) if n else np.empty(0)).astype(
            np.int16
        ),
        seed_winding=np.asarray([r["seed_winding"] for r in rays], np.int16),
        seed_node_zyx=np.asarray([r["seed"] for r in rays], seed_dtype).reshape(n, 3),
        ray_confidence=np.asarray([r["confidence"] for r in rays], np.float32),
        cut_reason=np.asarray([[r["cut"], r["cut_hi"]] for r in rays], np.uint8).reshape(n, 2),
        median_gap_um=np.asarray([r["median_gap_um"] for r in rays], np.float32),
    )


def _save(directory: Path, name: str, value: np.ndarray) -> dict:
    path = directory / f"{name}.npy"
    np.save(path, np.ascontiguousarray(value), allow_pickle=False)
    return dict(
        file=path.name,
        shape=list(value.shape),
        dtype=np.dtype(value.dtype).str,
        bytes=path.stat().st_size,
        sha256=_file_sha(path),
    )


def _source_identity(source: dict) -> dict:
    if "run" in source:
        run = Path(source["run"])
        return dict(run=str(run), field_json_sha256=_file_sha(run / "FIELD.json"))
    return dict(field=source["field"])


def export(
    source: dict,
    output,
    *,
    fit_voxel_um: float,
    workers: int = 1,
    device: str | None = None,
    **options,
):
    """Write the crossing store to ``output``; resumable through ``output.partial``.

    ``device`` (a torch device such as "cuda") samples the field along the rays with torch; the
    store is the same as without it, so it is not part of the request.

    ``support_mask`` (a ZYX .npy in fit voxels, nonzero inside the scroll, one mask voxel
    ``support_mask_voxels`` fit voxels wide) is extra support for seeds and ray samples; the
    request records its sha256, shape and voxel size, not its path."""
    settings = dict(DEFAULTS)
    mask_path = options.pop("support_mask", None)
    mask_voxels = options.pop("support_mask_voxels", None)
    if mask_path is None:
        if mask_voxels is not None:
            raise ValueError("--support-mask-voxels needs --support-mask")
    else:
        mask_path = str(Path(mask_path).expanduser().resolve())
        mask_voxels = 1.0 if mask_voxels is None else float(mask_voxels)
        if not mask_voxels > 0:
            raise ValueError("--support-mask-voxels must be positive")
        mask_shape = np.load(mask_path, mmap_mode="r", allow_pickle=False).shape
        if len(mask_shape) != 3:
            raise ValueError("--support-mask must be a 3-D ZYX array")
        # only stored when set, like step_um
        settings["support_mask"] = dict(
            sha256=_file_sha(Path(mask_path)),
            shape=[int(n) for n in mask_shape],
            voxels=mask_voxels,
        )
    step_um = options.pop("step_um", None)
    if step_um is not None:
        if not float(step_um) > 0:
            raise ValueError("--step-um must be positive")
        # only stored when set, so earlier partial outputs still resume
        settings["step_um"] = float(step_um)
    if options.pop("subnode_seeds", None):
        # only stored when set, like step_um
        settings["subnode_seeds"] = True
    min_gap_um = options.pop("min_gap_um", None)
    if min_gap_um is not None:
        if not float(min_gap_um) > 0:
            raise ValueError("--min-gap-um must be positive")
        # only stored when set, like step_um
        settings["min_gap_um"] = float(min_gap_um)
    unknown = set(options) - set(settings)
    if unknown:
        raise ValueError(f"unknown options: {sorted(unknown)}")
    settings.update({k: v for k, v in options.items() if v is not None})
    settings["fit_origin_um"] = [float(v) for v in settings["fit_origin_um"]]
    if settings["w_range"] is not None:
        ranges = np.asarray(settings["w_range"], float).reshape(-1, 2)
        if not np.all(ranges[:, 0] < ranges[:, 1]):
            raise ValueError("--w-range needs W0 < W1")
        settings["w_range"] = ranges.tolist()
    for key in ("edge_trim", "max_crossings", "min_crossings", "block_nodes", "edge_margin"):
        settings[key] = int(settings[key])
    if settings["min_crossings"] < 2:
        raise ValueError("--min-crossings must be at least 2")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    geometry = _geometry(source)
    frame_args = (geometry, float(fit_voxel_um), settings["fit_origin_um"])
    frame = _Frame(*frame_args)
    request = dict(
        schema=SCHEMA,
        source=_source_identity(source),
        geometry=geometry,
        fit_voxel_um=float(fit_voxel_um),
        settings=settings,
    )
    partial = output.with_name(output.name + ".partial")
    parts = partial / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    request_path = partial / "REQUEST.json"
    if request_path.exists():
        if json.loads(request_path.read_text()) != json.loads(json.dumps(request)):
            raise ValueError(
                f"{partial} belongs to a different request; remove it or change --output"
            )
    else:
        request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    blocks = plan_blocks(frame, settings)
    jobs = [
        (
            source,
            frame_args,
            settings,
            corner,
            axes,
            str(parts / f"{i:06d}.npz"),
            device,
            mask_path,
        )
        for i, (corner, axes) in enumerate(blocks)
    ]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_process_block, jobs, chunksize=1))
    else:
        try:
            for job in jobs:
                _process_block(job)
        finally:
            _close_cached()
    merged: dict[str, list] = {}
    seeded = 0
    base = 0
    offsets = [np.zeros(1, np.int64)]
    for job in jobs:
        path = job[5]
        with np.load(path) as part:
            seeded += int(part["seeded"])
            for key in part.files:
                if key in ("seeded", "crossing_offsets"):
                    continue
                merged.setdefault(key, []).append(part[key])
            local = part["crossing_offsets"]
            offsets.append(local[1:] + base)
            base += int(local[-1])

    def cat(key, shape, dtype):
        items = merged.get(key, [])
        return np.concatenate(items).astype(dtype) if items else np.empty(shape, dtype)

    store = dict(
        ray_origin_zyx=cat("ray_origin_zyx", (0, 3), np.float32),
        ray_step_zyx=cat("ray_step_zyx", (0, 3), np.float32),
        crossing_offsets=np.concatenate(offsets).astype(np.int64),
        crossing_t=cat("crossing_t", (0,), np.float32),
        crossing_level=cat("crossing_level", (0,), np.int16),
        seed_winding=cat("seed_winding", (0,), np.int16),
    )
    sidecar = dict(
        ray_confidence=cat("ray_confidence", (0,), np.float32),
        cut_reason=cat("cut_reason", (0, 2), np.uint8),
        seed_node_zyx=cat(
            "seed_node_zyx", (0, 3), np.float32 if settings.get("subnode_seeds") else np.int64
        ),
        median_gap_um=cat("median_gap_um", (0,), np.float32),
    )
    staging = partial / "store"
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "shard_0").mkdir(parents=True)
    (staging / "confidence").mkdir()
    arrays = {k: _save(staging / "shard_0", k, v) for k, v in store.items()}
    side = {k: _save(staging / "confidence", k, v) for k, v in sidecar.items()}
    lengths = np.diff(store["crossing_offsets"])
    from . import __version__ as cli_version

    manifest = dict(
        artifact_type=ARTIFACT_TYPE,
        format_version=FORMAT_VERSION,
        coordinate_order="zyx",
        coordinate_units="spiral fit-volume voxels",
        export_mode="winding-field",
        producer=dict(name=PRODUCER, version=cli_version, reader=VILLA_READER),
        source_cache=None,
        source_attributes=dict(
            request_sha256=_digest(request),
            source=request["source"],
            geometry=geometry,
            fit_voxel_um=float(fit_voxel_um),
            settings=settings,
        ),
        num_rays=int(len(store["ray_origin_zyx"])),
        num_crossings=int(len(store["crossing_t"])),
        crossings_per_ray=dict(
            min=int(lengths.min()) if len(lengths) else 0,
            max=int(lengths.max()) if len(lengths) else 0,
        ),
        shards=[dict(name="shard_0", arrays=arrays)],
    )
    manifest["fingerprint"] = manifest_fingerprint(manifest)
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    cuts = sidecar["cut_reason"]
    names = {v: k for k, v in CUT.items()}
    report = dict(
        schema="winding-field-spiral-crossings-report-v1",
        fingerprint=manifest["fingerprint"],
        seeds_considered=seeded,
        rays=manifest["num_rays"],
        crossings=manifest["num_crossings"],
        crossings_per_ray_median=float(np.median(lengths)) if len(lengths) else 0.0,
        median_gap_um=float(np.median(sidecar["median_gap_um"])) if len(lengths) else None,
        cut_reasons={
            names[int(v)]: int(c) for v, c in zip(*np.unique(cuts.ravel(), return_counts=True))
        }
        if len(cuts)
        else {},
        ray_confidence_quantiles=(
            dict(
                zip(
                    ("p05", "p50", "p95"),
                    map(float, np.quantile(sidecar["ray_confidence"], [0.05, 0.5, 0.95])),
                )
            )
            if len(lengths)
            else {}
        ),
        confidence=side,
    )
    (staging / "REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(staging, output)
    shutil.rmtree(partial)
    return dict(
        output=str(output),
        **{k: report[k] for k in ("fingerprint", "rays", "crossings", "seeds_considered")},
    )


def load(path) -> dict:
    """Read and check a store like villa's reader does (no torch); for tests and audits."""
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise ValueError("not a winding-inference crossing store")
    if int(manifest.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError("unsupported format version")
    if manifest.get("coordinate_order") != "zyx":
        raise ValueError("coordinates must use zyx order")
    if manifest.get("fingerprint") != manifest_fingerprint(manifest):
        raise ValueError("manifest fingerprint mismatch")
    out: dict[str, list] = {}
    for shard in manifest["shards"]:
        for key, desc in shard["arrays"].items():
            file = root / shard["name"] / desc["file"]
            if _file_sha(file) != desc["sha256"]:
                raise ValueError(f"checksum mismatch: {file}")
            value = np.load(file, allow_pickle=False)
            if list(value.shape) != desc["shape"] or value.dtype.str != desc["dtype"]:
                raise ValueError(f"shape/dtype mismatch: {file}")
            out.setdefault(key, []).append(value)
    # every shard, as villa's reader concatenates them: offsets are rebased per shard
    arrays = {k: np.concatenate(v) for k, v in out.items() if k != "crossing_offsets"}
    base = np.cumsum([0] + [len(t) for t in out["crossing_t"]])
    arrays["crossing_offsets"] = np.concatenate(
        [o[(1 if s else 0) :] + base[s] for s, o in enumerate(out["crossing_offsets"])]
    )
    if len(arrays["ray_origin_zyx"]) != int(manifest.get("num_rays", -1)) or len(
        arrays["crossing_t"]
    ) != int(manifest.get("num_crossings", -1)):
        raise ValueError("manifest ray/crossing counts disagree with the arrays")
    offsets = arrays["crossing_offsets"]
    if len(offsets) != len(arrays["ray_origin_zyx"]) + 1 or offsets[-1] != len(
        arrays["crossing_t"]
    ):
        raise ValueError("ray/offset counts disagree")
    if len(arrays["seed_winding"]) != len(arrays["ray_origin_zyx"]):
        raise ValueError("seed/ray counts disagree")
    return dict(manifest=manifest, **arrays)
