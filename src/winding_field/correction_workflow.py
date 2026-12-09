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
    ):
        settings[name] = fc._positive(settings[name], name)
    for name in ("max_fibres", "max_lattice_nodes", "bootstrap"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(settings["seed"]) is not int:
        raise ValueError("seed must be an integer")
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
    request, output, *, fibres=None, chains=None, chains_identity=None, settings=None
):
    """Fit, score and write a correction sidecar for ``request``'s field; return a summary.

    ``request`` is an extraction recipe (``field``, ``geometry``, ``umbilicus``, ``h``,
    optional ``sheet_step``; other keys are ignored). Chains come either from ``fibres``
    = ``(afv_path, geometry_path or None, family)`` or from ``chains`` = ``(id, world
    XYZ)`` pairs with ``chains_identity``, a JSON object (no path) saying where they came
    from. ``output`` must not exist; it is created only once the fit has succeeded.
    """
    from .spiral_calibration import afv_chains
    from .surface_sources import FieldSource

    settings = _settings(settings)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"correction output exists: {output}")
    if (fibres is None) == (chains is None):
        raise ValueError("give exactly one of fibres (AFV) or chains")
    with FieldSource(request["field"], request["geometry"]) as source:
        source.validate(hashes=True)
        spiral = spiral_binding(request, source)
        um = float(source.voxel_um)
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
            chains = afv_chains(path, geometry_path, um, settings, family)
        else:
            if not isinstance(chains_identity, dict) or not chains_identity:
                raise ValueError("chains need a chains_identity saying where they came from")
            identity = dict(chains_identity)
        identity.update(step_um=settings["fibre_step_um"], r_min_um=settings["fibre_r_min_um"])
        origin = np.asarray(source.origin, float)
        high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing)
        samples = fc.gather(
            chains,
            umbilicus=spiral["umbilicus"],
            h=spiral["h"],
            sheet_step=spiral["sheet_step"],
            sample=lambda p: fc.sample_field(source, p)[:2],
            step=settings["fibre_step_um"] / um,
            r_min=settings["fibre_r_min_um"] / um,
            box=(origin, high),
        )
        _, ok, slope = fc.sample_field(source, samples.points)
    if not ok.any():
        raise ValueError(
            f"no fibre sample on valid field support (gather counts: {samples.counts})"
        )
    sheets_per_unit = float(np.median(slope[ok])) / spiral["sheet_step"]
    even = fc.split(samples.chain)
    train, test = samples.subset(even), samples.subset(~even)
    if not len(train.s):
        raise ValueError(f"no training samples on even chain ids (counts: {samples.counts})")
    spacing = None
    if settings["model"] == "lattice":
        spacing = settings["lattice_spacing_um"] / um
        nodes = _lattice_nodes(train.points, spacing)
        if nodes > settings["max_lattice_nodes"]:
            raise ValueError(
                f"lattice of {nodes} nodes exceeds max_lattice_nodes "
                f"{settings['max_lattice_nodes']}; raise --lattice-spacing-um"
            )
    result = fc.fit(
        train,
        model=settings["model"],
        sheets_per_unit=sheets_per_unit,
        spacing=spacing,
        delta=settings["delta"],
        smoothness=settings["smoothness"],
        support_weight=settings["support_weight"],
        gradient_cap=settings["gradient_cap"],
    )
    lags = [lag / um for lag in settings["lags_um"]]
    decision = settings["decision_lag_um"] / um
    c_test = result.model(test.points)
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
