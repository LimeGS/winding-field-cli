"""``correct-field``: fit a slow drift correction of a field from fibres; load it to extract.

A fibre lies in one sheet, so along it the spiral statistic
``S = W / sheet_step - h * theta / (2 pi)`` should stay constant. On a real field it
drifts slowly (the field gains or loses sheets along Z or the radius), and a level set
``s = k + phase`` of ``extract-spiral`` then slides from one sheet to the next. This
module runs ``field_correction`` end to end on a saved field:

1. sample W on resampled fibre chains (``field_correction.gather``) with the umbilicus,
   ``h`` and ``sheet_step`` of the extraction recipe;
2. fit ``c(x)`` on even chain ids (``affine`` or ``lattice``, Huber IRLS, gradient cap);
3. score it on odd chain ids (median ``|dS|`` at fixed arclength lags, bootstrap over
   chains) and write the sidecar ``CORRECTION.json`` (``c.npy``, ``support.npy`` for a
   lattice) with status ``GAIN`` or ``NO_GAIN``;
4. write ``SATISFACTION.json``: the held-out chains before and after the correction (lag
   statistics and the share of chain pieces whose S stays within ``CONSISTENT_SPAN``).

The sidecar is bound to the field (hash), its geometry, the umbilicus, ``h`` and the
effective ``sheet_step``. ``load_correction`` checks all of them against an extraction
request and refuses a ``NO_GAIN`` sidecar unless asked; extraction then reads
``W + sheet_step * c``. Neither output holds a path or a time.

Units: settings in ``*_um`` are micrometres; the field's world unit is
``geometry.voxel_um`` micrometres.
"""

import math
from pathlib import Path

import numpy as np

from . import field_correction as fc
from .util import atomic_json, file_sha

SATISFACTION = "SATISFACTION.json"
SATISFACTION_SCHEMA = "winding-field-correction-satisfaction-v1"
DEFAULTS = dict(
    model="lattice",
    lattice_spacing_um=2000.0,
    smoothness=fc.SMOOTHNESS,
    support_weight=fc.SUPPORT_WEIGHT,
    gradient_cap=fc.GRADIENT_CAP,
    delta=fc.HUBER_DELTA,
    fibre_step_um=100.0,
    fibre_r_min_um=1000.0,
    max_fibres=60000,
    seed=0,
    lags_um=(1000.0, 2000.0, 4000.0),
    decision_lag_um=2000.0,
    max_lattice_nodes=20000,
    bootstrap=fc.BOOTSTRAP_REPLICATES,
    patch_step_um=200.0,
    patch_erosion_cells=2,
    patch_weight=4.0,
    hv_offset_um=None,
    hv_pair_radius_um=200.0,
    min_hv_pairs=12,
)
# A chain piece is consistent when its S stays within this many sheets end to end
# (within +-0.25 of one level), so a level set cannot leave the fibre's sheet on it.
CONSISTENT_SPAN = 0.5
SMALL_STEP = 0.25


def _settings(settings):
    settings = dict(DEFAULTS, **(settings or {}))
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown correction settings: {sorted(unknown)}")
    if settings["model"] not in fc.MODELS:
        raise ValueError("correction model must be 'affine' or 'lattice'")
    for name in (
        "lattice_spacing_um",
        "smoothness",
        "support_weight",
        "gradient_cap",
        "delta",
        "fibre_step_um",
        "fibre_r_min_um",
        "decision_lag_um",
        "patch_step_um",
        "patch_weight",
        "hv_pair_radius_um",
    ):
        settings[name] = fc._positive(settings[name], name)
    for name in ("max_fibres", "max_lattice_nodes", "bootstrap", "min_hv_pairs"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(settings["patch_erosion_cells"]) is not int or settings["patch_erosion_cells"] < 0:
        raise ValueError("patch_erosion_cells must be a non-negative integer")
    if type(settings["seed"]) is not int:
        raise ValueError("seed must be an integer")
    hv_off = settings["hv_offset_um"]
    if hv_off is not None:
        if type(hv_off) is bool:
            raise ValueError("hv_offset_um must be None, 'auto', or a finite number")
        if hv_off != "auto":
            if type(hv_off) not in (int, float) or not math.isfinite(hv_off):
                raise ValueError("hv_offset_um must be None, 'auto', or a finite number")
            settings["hv_offset_um"] = float(hv_off)
    lags = [fc._positive(v, "lag") for v in settings["lags_um"]]
    if settings["decision_lag_um"] not in lags:
        lags.append(settings["decision_lag_um"])
    settings["lags_um"] = sorted(set(lags))
    return settings


def spiral_binding(request, source):
    """The binding entries an extraction of ``request`` on ``source`` must match.

    ``sheet_step`` is the effective one (the request key, else the source's), the one
    ``extract-spiral`` and ``extract-range`` divide W by.
    """
    h = request.get("h")
    if type(h) is not int or h not in (-1, 1):
        raise ValueError("explicit handedness h (--handedness) is required for a correction")
    if request.get("umbilicus") is None:
        raise ValueError("an umbilicus (--umbilicus-point or the recipe) is required")
    umbilicus = fc._umbilicus(request["umbilicus"])
    step = fc._positive(request.get("sheet_step", source.sheet_step), "sheet_step")
    return dict(
        field=request["field"],
        geometry=source.identity["geometry"],
        umbilicus=umbilicus.tolist(),
        h=h,
        sheet_step=step,
    )


def load_correction(directory, request, *, allow_no_gain=False):
    """The sidecar in ``directory`` as ``c`` of global node indices of the request's field.

    Every binding entry is checked against ``request`` (field hash, geometry, umbilicus,
    ``h``, effective ``sheet_step``); a ``NO_GAIN`` sidecar is refused unless
    ``allow_no_gain``.
    """
    from .surface_sources import FieldSource

    with FieldSource(request["field"], request["geometry"]) as source:
        expect = spiral_binding(request, source)
        correction = fc.load(directory, expect=expect, require_gain=not allow_no_gain)
        return correction.on_grid(source.origin, source.spacing)


def _consistency(samples, values, lags):
    """Lag statistics and per-piece spans of ``values`` (S per sample) on ``samples``."""
    out = dict(lags=[])
    for lag in lags:
        diffs, chain, k = fc.lag_differences(samples, values, lag)
        entry = dict(lag_samples=k, pairs=int(len(diffs)), chains=int(len(np.unique(chain))))
        if len(diffs):
            entry.update(
                median=float(np.median(diffs)),
                p90=float(np.percentile(diffs, 90)),
                share_below_quarter_sheet=float(np.mean(diffs <= SMALL_STEP)),
            )
        out["lags"].append(entry)
    if len(samples.piece):
        starts = np.flatnonzero(np.r_[True, samples.piece[1:] != samples.piece[:-1]])
        span = np.maximum.reduceat(values, starts) - np.minimum.reduceat(values, starts)
        out.update(
            pieces=int(len(starts)),
            span_median=float(np.median(span)),
            span_p90=float(np.percentile(span, 90)),
            consistent_piece_share=float(np.mean(span <= CONSISTENT_SPAN)),
        )
    else:
        out.update(pieces=0)
    return out


def _lattice_nodes(points, spacing):
    low, high = points.min(axis=0), points.max(axis=0)
    shape = np.maximum(np.ceil(high / spacing) - np.floor(low / spacing) + 1, 2)
    return int(np.prod(shape))


def correct_field(
    request,
    output,
    *,
    fibres=None,
    chains=None,
    chains_identity=None,
    verified_patches=None,
    patch_frame=None,
    settings=None,
):
    """Fit, score and write a correction sidecar for ``request``'s field; return a summary.

    ``request`` is an extraction recipe (``field``, ``geometry``, ``umbilicus``, ``h``,
    optional ``sheet_step``; other keys are ignored). Chains come from ``fibres``
    = ``(afv_path, geometry_path or None, family)`` or ``chains`` = ``(id, world XYZ)``
    (or ``(id, family, world XYZ)``) tuples with ``chains_identity``. Optional
    ``verified_patches`` supplies verified ``tifxyz`` patch directories (with weight
    ``patch_weight``) alongside or instead of fibres/chains. ``output`` must not exist;
    it is created only once the fit has succeeded.
    """
    from .spiral_calibration import afv_tagged_chains, measure_hv_offset
    from .surface_sources import FieldSource

    settings = _settings(settings)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"correction output exists: {output}")
    if fibres is not None and chains is not None:
        raise ValueError("give exactly one of fibres (AFV) or chains")
    if fibres is None and chains is None and not verified_patches:
        raise ValueError("give exactly one of fibres (AFV) or chains (or verified_patches)")
    with FieldSource(request["field"], request["geometry"]) as source:
        source.validate(hashes=True)
        spiral = spiral_binding(request, source)
        um = float(source.voxel_um)
        origin = np.asarray(source.origin, float)
        high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing)
        has_chains = fibres is not None or chains is not None
        hv_info = None
        h_fids: set[int] = set()
        v_fids: set[int] = set()
        raw_samples = None
        if has_chains:
            if fibres is not None:
                path, geometry_path, family = fibres
                identity = dict(
                    source="afv",
                    afv_sha256=file_sha(path),
                    afv_geometry_sha256=file_sha(geometry_path) if geometry_path else None,
                    family=family,
                    max_fibres=settings["max_fibres"],
                    selection_seed=settings["seed"],
                    id="AFV fibers.id",
                )
                tagged = list(afv_tagged_chains(path, geometry_path, um, settings, family))
            else:
                if not isinstance(chains_identity, dict) or not chains_identity:
                    raise ValueError("chains need a chains_identity saying where they came from")
                identity = dict(chains_identity)
                tagged = []
                for item in chains:
                    if len(item) == 3:
                        tagged.append((int(item[0]), item[1], item[2]))
                    elif len(item) == 2:
                        tagged.append((int(item[0]), None, item[1]))
                    else:
                        raise ValueError("chains must contain (id, points) or (id, family, points)")
            identity.update(step_um=settings["fibre_step_um"], r_min_um=settings["fibre_r_min_um"])
            h_fids = {fid for fid, fam, _ in tagged if fam == "H"}
            v_fids = {fid for fid, fam, _ in tagged if fam == "V"}

            resolved_offset_um = None
            if settings["hv_offset_um"] is not None:
                if not v_fids:
                    raise ValueError(
                        "hv_offset_um requires V-labelled chains (for example --fibre-family HV)"
                    )
                if settings["hv_offset_um"] == "auto":
                    if not h_fids:
                        raise ValueError(
                            "hv_offset_um='auto' requires both H and V labelled chains"
                        )
                    # Measure H/V offset on training (even) chain ids ONLY — never leak held-out chains.
                    even_mask = fc.split(np.array([fid for fid, _, _ in tagged], dtype=np.int64))
                    train_tagged = [item for item, keep in zip(tagged, even_mask) if keep]
                    measured_um, _, hv_report = measure_hv_offset(
                        source,
                        train_tagged,
                        spiral["umbilicus"],
                        spiral["h"],
                        spiral["sheet_step"],
                        dict(
                            fibre_step_um=settings["fibre_step_um"],
                            fibre_r_min_um=settings["fibre_r_min_um"],
                            bootstrap=settings["bootstrap"],
                            seed=settings["seed"],
                            hv_pair_radius_um=settings["hv_pair_radius_um"],
                            min_hv_pairs=settings["min_hv_pairs"],
                        ),
                    )
                    if measured_um is None:
                        raise ValueError(
                            "automatic H/V offset on training chains was unusable: "
                            + str(hv_report.get("reason", "insufficient pairs"))
                        )
                    resolved_offset_um = float(measured_um)
                    hv_info = dict(
                        mode="auto_train_only",
                        offset_um=round(resolved_offset_um, 2),
                        estimate=hv_report,
                    )
                else:
                    resolved_offset_um = float(settings["hv_offset_um"])
                    hv_info = dict(
                        mode="explicit",
                        offset_um=round(resolved_offset_um, 2),
                    )
                identity["hv_offset_um"] = float(resolved_offset_um)
                identity["hv_offset_mode"] = hv_info["mode"]
                if settings["hv_offset_um"] == "auto":
                    identity["hv_pair_radius_um"] = settings["hv_pair_radius_um"]
                    identity["min_hv_pairs"] = settings["min_hv_pairs"]

            def sample_w(pts):
                return fc.sample_field(source, pts)[:2]

            samples = fc.gather(
                [(fid, pts) for fid, _, pts in tagged],
                umbilicus=spiral["umbilicus"],
                h=spiral["h"],
                sheet_step=spiral["sheet_step"],
                sample=sample_w,
                step=settings["fibre_step_um"] / um,
                r_min=settings["fibre_r_min_um"] / um,
                box=(origin, high),
            )
            if resolved_offset_um is not None and len(samples.s):
                raw_samples = samples
                v_mask = np.isin(samples.chain, sorted(v_fids))
                if v_mask.any():
                    s_adj = samples.s.copy()
                    _, _, slope_v = fc.sample_field(source, samples.points[v_mask])
                    s_adj[v_mask] -= (resolved_offset_um / um) * (slope_v / spiral["sheet_step"])
                    samples = fc.Samples(
                        samples.points,
                        s_adj,
                        samples.piece,
                        samples.chain,
                        samples.step,
                        samples.counts,
                    )
            even = fc.split(samples.chain)
            train, test = samples.subset(even), samples.subset(~even)
        else:
            empty_i = np.empty(0, dtype=np.int64)
            samples = fc.Samples(
                np.empty((0, 3), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                empty_i,
                empty_i,
                settings["fibre_step_um"] / um,
                dict(chains=0, samples=0),
            )
            train, test = samples, samples
            identity = dict(source="verified_patches")

        patch_samples = None
        patch_counts = None
        if verified_patches:
            from . import spiral_patches as sp

            frame = patch_frame or {}
            loaded_patches = sp.load_patches(
                verified_patches,
                um,
                patch_voxel_um=frame.get("voxel_um"),
                patch_origin_xyz_um=frame.get("origin_xyz_um"),
                erosion_cells=settings["patch_erosion_cells"],
            )
            piece_start = int(train.piece.max()) + 1 if len(train.piece) else 0
            patch_samples, patch_counts = sp.patch_samples_for_correction(
                loaded_patches,
                source=source,
                umbilicus=spiral["umbilicus"],
                h=spiral["h"],
                sheet_step=spiral["sheet_step"],
                step_um=settings["patch_step_um"],
                r_min_um=settings["fibre_r_min_um"],
                piece_start=piece_start,
            )
            identity["verified_patches"] = sp.patches_identity(loaded_patches)
            identity["patch_step_um"] = settings["patch_step_um"]
            identity["patch_erosion_cells"] = settings["patch_erosion_cells"]
            identity["patch_weight"] = settings["patch_weight"]

        if patch_samples is not None and len(patch_samples.s):
            if len(train.s):
                fit_samples = fc.Samples(
                    np.concatenate([train.points, patch_samples.points], axis=0),
                    np.concatenate([train.s, patch_samples.s]),
                    np.concatenate([train.piece, patch_samples.piece]),
                    np.concatenate([train.chain, patch_samples.chain]),
                    train.step,
                )
                sample_weights = np.r_[
                    np.ones(len(train.s), dtype=np.float64),
                    np.full(len(patch_samples.s), settings["patch_weight"], dtype=np.float64),
                ]
            else:
                fit_samples = patch_samples
                sample_weights = np.full(
                    len(patch_samples.s), settings["patch_weight"], dtype=np.float64
                )
        else:
            fit_samples = train
            sample_weights = None

        if not len(fit_samples.s):
            if verified_patches and not has_chains:
                raise ValueError(
                    f"no verified-patch sample on valid field support (counts: {patch_counts})"
                )
            if not len(samples.s):
                raise ValueError(
                    f"no fibre sample on valid field support (gather counts: {samples.counts})"
                )
            raise ValueError(f"no training samples on even chain ids (counts: {samples.counts})")
        _, ok, slope = fc.sample_field(source, fit_samples.points)
    if not ok.any():
        raise ValueError(
            f"no training sample on valid field support (gather counts: {samples.counts})"
        )
    sheets_per_unit = float(np.median(slope[ok])) / spiral["sheet_step"]
    spacing = None
    if settings["model"] == "lattice":
        spacing = settings["lattice_spacing_um"] / um
        nodes = _lattice_nodes(fit_samples.points, spacing)
        if nodes > settings["max_lattice_nodes"]:
            raise ValueError(
                f"lattice of {nodes} nodes exceeds max_lattice_nodes "
                f"{settings['max_lattice_nodes']}; raise --lattice-spacing-um"
            )
    result = fc.fit(
        fit_samples,
        model=settings["model"],
        sheets_per_unit=sheets_per_unit,
        spacing=spacing,
        delta=settings["delta"],
        smoothness=settings["smoothness"],
        support_weight=settings["support_weight"],
        gradient_cap=settings["gradient_cap"],
        sample_weights=sample_weights,
    )
    lags = [lag / um for lag in settings["lags_um"]]
    decision = settings["decision_lag_um"] / um
    c_test = result.model(test.points) if len(test.s) else np.empty(0, dtype=np.float64)
    scores = fc.score(
        test,
        c_test,
        lags,
        np.random.default_rng(settings["seed"]),
        replicates=settings["bootstrap"],
    )
    bound = fc.binding(**spiral, chains=identity)
    manifest = fc.write(output, result, bound, scores=scores, decision_lag=decision)
    before = _consistency(test, test.s, lags)
    after = _consistency(test, test.s + c_test, lags)
    for entry, lag_um in zip(before["lags"], settings["lags_um"]):
        entry["lag_um"] = lag_um
    for entry, lag_um in zip(after["lags"], settings["lags_um"]):
        entry["lag_um"] = lag_um
    decisive = next(e for e in scores if e["lag"] == float(decision))
    report = dict(
        schema=SATISFACTION_SCHEMA,
        correction_sha256=manifest["sha256"],
        status=manifest["status"],
        settings=dict(settings, lags_um=list(settings["lags_um"])),
        voxel_um=um,
        sheets_per_mm=round(sheets_per_unit * 1000.0 / um, 6),
        gather=samples.counts,
        train=dict(samples=int(len(train.s)), chains=int(len(np.unique(train.chain)))),
        held_out=dict(
            samples=int(len(test.s)),
            chains=int(len(np.unique(test.chain))),
            min_chains_for_gain=fc.MIN_SCORE_CHAINS,
            before=before,
            after=after,
        ),
        decision=dict(
            lag_um=settings["decision_lag_um"],
            **{k: decisive.get(k) for k in ("median_before", "median_after", "ci95", "chains")},
        ),
        fit=result.diagnostics,
        consistent_span_sheets=CONSISTENT_SPAN,
        physical_acceptance=False,
    )
    if hv_info is not None:
        by_family = {}
        for fam_label, fam_fids in (("H", h_fids), ("V", v_fids)):
            if not fam_fids:
                continue
            fam_mask = np.isin(test.chain, sorted(fam_fids))
            if fam_mask.any():
                sub_test = test.subset(fam_mask)
                fam_before = _consistency(sub_test, sub_test.s, lags)
                fam_after = _consistency(sub_test, sub_test.s + c_test[fam_mask], lags)
                for entry, lag_um in zip(fam_before["lags"], settings["lags_um"]):
                    entry["lag_um"] = lag_um
                for entry, lag_um in zip(fam_after["lags"], settings["lags_um"]):
                    entry["lag_um"] = lag_um
                fam_entry = dict(
                    samples=int(len(sub_test.s)),
                    chains=int(len(np.unique(sub_test.chain))),
                    before=fam_before,
                    after=fam_after,
                )
                if fam_label == "V" and raw_samples is not None:
                    raw_test = raw_samples.subset(~even)
                    raw_v_mask = np.isin(raw_test.chain, sorted(fam_fids))
                    if raw_v_mask.any():
                        raw_v = raw_test.subset(raw_v_mask)
                        fam_raw = _consistency(raw_v, raw_v.s, lags)
                        for entry, lag_um in zip(fam_raw["lags"], settings["lags_um"]):
                            entry["lag_um"] = lag_um
                        fam_entry["raw_before"] = fam_raw
                by_family[fam_label] = fam_entry
        hv_info["held_out_by_family"] = by_family
        report["hv_offset"] = hv_info
    if patch_samples is not None:
        from . import spiral_patches as sp

        c_patch = (
            result.model(patch_samples.points)
            if len(patch_samples.s)
            else np.empty(0, dtype=np.float64)
        )
        report["verified_patches"] = dict(
            gather=patch_counts,
            before=sp.patch_satisfaction(
                patch_samples, patch_samples.s, consistent_span=CONSISTENT_SPAN
            ),
            after=sp.patch_satisfaction(
                patch_samples, patch_samples.s + c_patch, consistent_span=CONSISTENT_SPAN
            ),
        )
    atomic_json(output / SATISFACTION, report)
    gradient = result.diagnostics["max_gradient"]
    return dict(
        status=manifest["status"],
        output=str(output),
        sha256=manifest["sha256"],
        model=settings["model"],
        decision_lag_um=settings["decision_lag_um"],
        held_out_median_before=decisive.get("median_before"),
        held_out_median_after=decisive.get("median_after"),
        held_out_chains=decisive.get("chains"),
        consistent_piece_share_before=before.get("consistent_piece_share"),
        consistent_piece_share_after=after.get("consistent_piece_share"),
        max_gradient_sheets_per_mm=None
        if not math.isfinite(gradient)
        else round(gradient * 1000.0 / um, 6),
    )
