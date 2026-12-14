"""Shared preflight contracts; no source or model I/O."""

import math
from pathlib import Path

import numpy as np
from .flattening.selection import RUN_METHODS


def tifxyz_settings(out, request=None, *, resume=False):
    """Reuse the worker's frozen effective settings; never resolve geometry here."""
    from .tifxyz_contract import Settings, validate_request
    from .tifxyz_field import read_metadata
    from .util import digest

    if not resume:
        if request is None:
            raise ValueError("--config is required for a new tifxyz export")
        return validate_request(request)
    out = Path(out)
    if any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError("symlink in export path")
    saved = read_metadata(out / "EXPORT.json")[0]
    try:
        settings = Settings(**saved["effective_settings"])
    except (KeyError, TypeError) as error:
        raise ValueError("invalid saved tifxyz settings") from error
    if request is not None and digest(validate_request(request)) != settings.request_sha256:
        raise ValueError("tifxyz request changed; use a new output")
    return settings


SURFACE_MODELS = ("lasagna", "winding-surface")


def effective_surface_model(config):
    explicit = config.get("surface_model")
    if explicit is not None:
        return explicit
    if (
        config.get("prediction") == "winding-surface"
        or config.get("winding_tiles")
        or config.get("winding_model_path")
    ):
        return "winding-surface"
    if (
        config.get("fibres")
        or config.get("lasagna_input")
        or config.get("prediction", "classical") != "classical"
    ):
        return "lasagna"
    return "classical"


def validate_observations(config, volume, shape):
    surface = effective_surface_model(config)
    if (
        surface == "lasagna"
        and not config.get("lasagna_input")
        and (config.get("fibres") or config.get("prediction", "classical") != "classical")
        and volume.dtype not in (np.dtype("uint8"), np.dtype("uint16"))
    ):
        raise ValueError("Lasagna requires uint8 or uint16 CT")
    if (
        surface == "winding-surface"
        and not config.get("winding_tiles")
        and volume.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32"))
    ):
        raise ValueError("winding-surface requires uint8, uint16 or float32 CT")
    if surface == "winding-surface" and config.get("stride", 1) > 8:
        sampled = np.asarray(volume.spacing_xyz) * config["stride"]
        if (sampled > config["field_spacing_um"] * (1.0 + 1e-9)).any():
            raise ValueError("The coarse observation stride exceeds the field spacing.")
    if config.get("prediction") == "qual-v2" and not config.get("fibres"):
        spacing = np.asarray(volume.spacing_xyz) * config.get("stride", 1)
        if (
            volume.dtype != np.uint8
            or not np.allclose(spacing, spacing[0], rtol=1e-6, atol=0)
            or spacing.min() < 8.64 - 1e-6
            or spacing.max() > 9.6 + 1e-6
        ):
            raise ValueError(
                "Qual V2 requires uint8 CT and isotropic 8.64–9.6 µm observations; "
                "select --level/--stride to match, independently of --field-spacing-um"
            )
        if min(shape) < 8:
            raise ValueError("Qual V2 splines need at least 8 observation samples per axis")


def field_geometry(meta, spacing_um=None):
    geometry = {k: meta[k] for k in ("shape_zyx", "origin_xyz", "spacing_xyz", "frame")}
    if spacing_um is not None:
        if not math.isfinite(spacing_um) or spacing_um <= 0:
            raise ValueError("field spacing must be positive finite micrometres")
        extent = (np.asarray(meta["shape_zyx"])[::-1] - 1) * meta["spacing_xyz"]
        shape = []
        for length in extent:
            ratio = float(length) / spacing_um
            if not math.isfinite(ratio) or ratio >= np.iinfo(np.int64).max - 2:
                raise ValueError("field grid is too large; increase --field-spacing-um")
            last = math.floor(ratio)
            # Division can round below an integer; coordinates decide ownership.
            last += int((last + 1) * spacing_um <= length)
            last -= int(last * spacing_um > length)
            shape.append(last + 1)
        geometry.update(spacing_xyz=[float(spacing_um)] * 3, shape_zyx=shape[::-1])
    if min(geometry["shape_zyx"]) < 2:
        raise ValueError(
            "field grid needs at least two nodes per axis; enlarge ROI or reduce --field-spacing-um"
        )
    return geometry


def fibre_long_pairs(config):
    """``(lags_um, weight)`` of the experimental long same-fibre pairs, or None when off.

    Refuses every combination that would drop or misread a long pair, here (before any
    stage runs) and again in ``field.solve``. Values are floats so that 2000 and 2000.0
    name the same pairs.
    """
    lags = config.get("fibre_long_lags_um")
    weight = config.get("fibre_long_weight")
    if lags is None:
        if weight is not None:
            raise ValueError("fibre_long_weight requires fibre_long_lags_um")
        return None
    if (
        not isinstance(lags, (list, tuple))
        or not lags
        or not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in lags)
        or any(b <= a for a, b in zip(lags, lags[1:]))
    ):
        raise ValueError(
            "fibre_long_lags_um must be a nonempty strictly increasing list of positive "
            "finite micrometres"
        )
    if weight is None:
        weight = config.get("fibre_weight", 1.0)
        if weight == 0:
            raise ValueError("fibre_long_weight is required when fibre_weight is 0")
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("fibre_long_weight must be a positive finite number")
    scope = config.get(
        "field_pair_scope", "global" if config.get("field_coarse_factor") else "block"
    )
    if scope != "global":
        raise ValueError(
            "fibre_long_lags_um requires field_pair_scope global: block-sampled pairs are "
            "clipped to each block crop and cannot hold a pair that spans blocks"
        )
    if config.get("field_scope", "all") == "supported":
        raise ValueError(
            "fibre_long_lags_um cannot be combined with field_scope supported: an endpoint "
            "in an unsolved chunk would be read as a fixed value"
        )
    if config.get("bounded_preparation"):
        raise ValueError(
            "fibre_long_lags_um is not supported with bounded preparation or field-converge"
        )
    return [float(v) for v in lags], float(weight)


LASAGNA_DOWNSAMPLE = {"cos": 2, "grad_mag": 4, "nx": 4, "ny": 4}


def lasagna_downsamples(config):
    factors = {
        name: config.get("lasagna_" + name + "_downsample", default)
        for name, default in LASAGNA_DOWNSAMPLE.items()
    }
    if any(type(v) is not int or v not in (1, 2, 4, 8) for v in factors.values()):
        raise ValueError("Lasagna downsample factors must be1,2,4 or8")
    if factors["nx"] != factors["ny"]:
        raise ValueError("Lasagna nx and ny must share the same downsample factor")
    return factors


def validate_field_cpu(config, *, convergence=False):
    workers = config.get("field_cpu_workers", 0)
    budget = config.get("field_cpu_buffer_bytes", 0)
    if (
        type(workers) is not int
        or workers < 0
        or type(budget) is not int
        or budget < 0
        or bool(workers) != bool(budget)
    ):
        raise ValueError(
            "CPU workers require an explicit positive CPU buffer budget; both default to zero"
        )
    if workers and (convergence or config.get("bounded_preparation")):
        raise ValueError("CPU preparation pool supports only ordinary static providers")


# Two-level Schwarz as measured on the 175A 384 box (RTX 5090, 2026-11-26): blocks of 128
# with halo 8 reach the one-block solution in about 5 sweeps, and Jacobi local solves with
# the fused kernels make a steady sweep 2.7x faster than AMG with the eager loop.
SCHWARZ_FIELD_DEFAULTS = dict(field_chunk=128, field_halo=8, field_kernel="fused")


def field_defaults(config):
    """Fill the field solver settings a new run's command line left unset.

    Resolved once, when the run is created, so the saved configuration names them and a
    resume never depends on the defaults of the version that resumes it.
    """
    if config.get("field_coarse_factor", 0):
        for key, value in SCHWARZ_FIELD_DEFAULTS.items():
            config.setdefault(key, value)
    config.setdefault("field_chunk", 64)
    return config


def validate_config(config):
    validate_field_cpu(config)
    if type(config.get("field_advice", False)) is not bool:
        raise ValueError("field_advice must be boolean")
    if config.get("field_coarse_factor", 0) == 1:
        raise ValueError("field_coarse_factor must be 0 (off) or at least 2")
    if (
        config.get("field_colours", 0) not in (0, 8)
        or type(config.get("field_colours", 0)) is not int
    ):
        raise ValueError("field_colours must be 0 or 8")
    if config.get("field_colours", 0) and not config.get("field_coarse_factor", 0):
        raise ValueError("field_colours requires field_coarse_factor")
    if ("field_local_workers" in config or "field_local_devices" in config) and not config.get(
        "field_colours", 0
    ):
        raise ValueError("field_local_workers/field_local_devices require field_colours 8")
    devices = config.get("field_local_devices")
    if devices is not None and (
        not isinstance(devices, list)
        or not devices
        or not all(isinstance(d, str) and d for d in devices)
    ):
        raise ValueError("field_local_devices must be a nonempty list of device names")
    fraction = config.get("disk_estimate_fraction", 1.0)
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("disk_estimate_fraction must be a number in (0, 1]")
    if config.get("field_pair_scope", "block") not in ("block", "global"):
        raise ValueError("field_pair_scope must be block or global")
    fibre_long_pairs(config)
    if config.get("field_memory", "auto") not in ("auto", "disk", "field", "all"):
        raise ValueError("field_memory must be auto, disk, field or all")
    if config.get("field_observation_disk", "auto") not in ("auto", "off"):
        raise ValueError("field_observation_disk must be auto or off")
    if config.get("preconditioner", "jacobi") not in ("jacobi", "amg"):
        raise ValueError("block workflows require preconditioner='jacobi' or 'amg'")
    if config.get("field_kernel", "eager") not in ("eager", "fused"):
        raise ValueError("field_kernel must be eager or fused")
    if config.get("field_status_policy", "all") not in ("all", "checkpoints"):
        raise ValueError("field_status_policy must be all or checkpoints")
    prior = config.get("field_prior")
    if prior is not None and (not isinstance(prior, str) or not prior):
        raise ValueError("field_prior must be a completed field run directory")
    if config.get("field_prior_calibration", "own") not in ("own", "inherit"):
        raise ValueError("field_prior_calibration must be own or inherit")
    if config.get("field_prior_calibration") == "inherit" and not prior:
        raise ValueError("field_prior_calibration inherit requires field_prior")
    if "surface_model" in config and config["surface_model"] not in SURFACE_MODELS:
        raise ValueError("invalid surface_model")
    surface = effective_surface_model(config)
    winding_only_keys = (
        "winding_model_path",
        "winding_tiles",
        "winding_tile_size",
        "winding_tile_stride",
        "phase_pair_weight",
        "max_phase_span_turns",
        "embedding_pair_weight",
        "embedding_min_cosine",
        "afv_cut_phase_turns",
        "afv_cut_min_cosine",
    )
    if config.get("surface_model") == "lasagna" and (
        config.get("prediction") == "winding-surface"
        or any(k in config and config[k] is not None for k in winding_only_keys)
    ):
        raise ValueError("--surface-model lasagna conflicts with winding-surface options")
    if surface == "winding-surface":
        if config.get("lasagna_input") or config.get("lasagna_geometry"):
            raise ValueError("winding-surface conflicts with --lasagna-input/--lasagna-geometry")
        if config.get("lasagna_model_path") or config.get("lasagna_python"):
            raise ValueError("winding-surface conflicts with --lasagna-model-path/--lasagna-python")
        if any("lasagna_" + n + "_downsample" in config for n in LASAGNA_DOWNSAMPLE):
            raise ValueError("winding-surface conflicts with Lasagna downsample options")
        if config.get("winding_tiles") and (
            config.get("winding_model_path")
            or "winding_tile_size" in config
            or "winding_tile_stride" in config
        ):
            raise ValueError(
                "--winding-tiles conflicts with --winding-model-path, --winding-tile-size and --winding-tile-stride"
            )
    elif any(k in config and config[k] is not None for k in winding_only_keys):
        raise ValueError(
            "winding-surface constraint/tiling options require --prediction winding-surface or --surface-model winding-surface"
        )
    if config.get("field_orientation", "radial") not in ("radial", "prior-gradient", "tile-sync"):
        raise ValueError("field_orientation must be radial, prior-gradient or tile-sync")
    if config.get("field_orientation") == "tile-sync" and surface != "winding-surface":
        raise ValueError("field_orientation tile-sync requires winding-surface observations")
    if config.get("field_orientation") == "prior-gradient" and not prior:
        raise ValueError("field_orientation prior-gradient requires field_prior")
    share = config.get("field_orientation_max_disagreement")
    least = config.get("field_orientation_min_probes")
    if share is not None and (type(share) not in (int, float) or not 0 <= share <= 1):
        raise ValueError("field_orientation_max_disagreement must be from 0 to 1")
    # 16 probes per node: field.SHEET_CHECK_RADII x SHEET_CHECK_DIRECTIONS.
    if least is not None and (type(least) is not int or not 0 <= least <= 16):
        raise ValueError("field_orientation_min_probes must be an integer from 0 to 16")
    if (share is not None or least is not None) and config.get("field_orientation") != (
        "prior-gradient"
    ):
        raise ValueError("the orientation sheet check requires field_orientation prior-gradient")
    if least is not None and (share is None or share >= 1):
        raise ValueError(
            "field_orientation_min_probes requires field_orientation_max_disagreement below 1"
        )
    if config.get("field_scope", "all") not in ("all", "supported"):
        raise ValueError("field_scope must be all or supported")
    if config.get("field_scope") == "supported" and not prior:
        raise ValueError("field_scope supported requires field_prior")
    if config.get("field_scope") == "supported" and config.get("field_coarse_factor", 0):
        # The coarse correction needs every chunk; refuse before any stage runs.
        raise ValueError("field_scope supported cannot be combined with field_coarse_factor")
    if config.get("afv_clip_backend", "auto") not in ("auto", "native", "numpy", "reference"):
        raise ValueError("afv_clip_backend must be auto, native, numpy or reference")
    if config.get("nonconvergence_policy", "fail") not in ("fail", "continue"):
        raise ValueError("invalid nonconvergence_policy")
    lasagna_downsamples(config)
    if config.get("lasagna_input") and any(
        "lasagna_" + n + "_downsample" in config for n in LASAGNA_DOWNSAMPLE
    ):
        raise ValueError("--lasagna-input conflicts with Lasagna generation downsample flags")
    factor = config.get("fibre_downsample", 2)
    if type(factor) is not int or factor not in (2, 4):
        raise ValueError("fibre_downsample must be2 or4")
    if factor != 2 and not config.get("bounded_preparation"):
        raise ValueError("4x fibre downsampling requires --bounded-preparation")
    if type(config.get("bounded_preparation", False)) is not bool:
        raise ValueError("bounded_preparation must be boolean")
    if config.get("bounded_preparation"):
        if surface == "winding-surface":
            raise ValueError("--bounded-preparation is not supported with winding-surface")
        if config.get("lasagna_geometry"):
            raise ValueError(
                "--bounded-preparation requires base-grid imports without --lasagna-geometry"
            )
        if (not config.get("fibres") and config.get("prediction") != "qual-v2") or config.get(
            "stride", 1
        ) != 1:
            raise ValueError("bounded preparation requires Qual V2 or imported AFV with stride1")
        if config.get("fibres") and not config.get("lasagna_input"):
            raise ValueError("bounded imported AFV requires imported Lasagna")
        if config.get("field_spacing_um") is None:
            raise ValueError("bounded preparation requires --field-spacing-um")
        if not config.get("fibres") and any(
            v % (2 * factor) for v in config.get("roi_lo", [0, 0, 0])
        ):
            raise ValueError(
                f"bounded ROI origin must be a multiple of{2 * factor} to preserve global seed parity"
            )
        budget = config.get("bounded_bytes", 12 << 30)
        if type(budget) is not int or budget < 16 << 20:
            raise ValueError("bounded allowance must be at least16MiB")
    if config.get("lasagna_geometry") and not config.get("lasagna_input"):
        raise ValueError("--lasagna-geometry requires --lasagna-input")
    if config.get("lasagna_input") and (
        config.get("lasagna_model_path") or config.get("lasagna_python")
    ):
        raise ValueError("--lasagna-input conflicts with --lasagna-model-path and --lasagna-python")
    if config.get("fibres_geometry") and not config.get("fibres"):
        raise ValueError("--fibres-geometry requires --fibres")
    if config.get("fibres") and config.get("model_path"):
        raise ValueError("external AFV --fibres conflicts with a fibre --model-path")
    stride = config.get("stride", 1)
    if type(stride) is not int or not (
        1 <= stride <= 8
        or (
            stride in (16, 32)
            and config.get("fibres")
            and (
                config.get("lasagna_input")
                or (
                    surface == "winding-surface"
                    and config.get("prediction") == "winding-surface"
                    and config.get("field_spacing_um")
                    and not config.get("field_prior")
                )
            )
        )
    ):
        raise ValueError(
            "stride must be 1..8; 16 or 32 require --fibres with imported Lasagna or a coarse winding-surface field"
        )
    integers = {
        "import_workers": (0, None),
        "chunk": (4, 128),
        # A block edge at least the largest grid dimension solves the whole field as one
        # block (a global solve); its memory, not this check, bounds the size.
        "field_chunk": (4, None),
        "field_halo": (1, None),
        "field_coarse_factor": (0, None),
        "field_local_workers": (1, 64),
        "level": (0, None),
        "sweeps": (1, None),
        "maxiter": (1, None),
        "seed_stride": (1, None),
        "mesh_tile": (1, 256),
        "chart_faces": (1, 8192),
        "level_workers": (1, 64),
        "threads": (1, None),
        "cache_bytes": (0, None),
        "reserve_bytes": (0, None),
        "bounded_bytes": (16 << 20, None),
        "prepared_cache_bytes": (0, None),
        "constraint_cache_bytes": (0, None),
        "observation_cache_bytes": (0, None),
        "field_cache_bytes": (0, None),
        "afv_support_snapshot_bytes": (0, None),
        "winding_tile_size": (16, 512),
        "winding_tile_stride": (8, 512),
    }
    for name, (low, high) in integers.items():
        if name in config:
            value = config[name]
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"{name} must be an integer in {low}..{high or 'unbounded'}")
    if "winding_tile_stride" in config and config["winding_tile_stride"] >= config.get(
        "winding_tile_size", 192
    ):
        raise ValueError("winding_tile_stride must be smaller than winding_tile_size")
    for name in (
        "voxel_um",
        "field_spacing_um",
        "rtol",
        "fibre_weight",
        "threshold",
        "invalid_value",
        "phase_pair_weight",
        "max_phase_span_turns",
        "embedding_pair_weight",
        "embedding_min_cosine",
        "afv_cut_phase_turns",
        "afv_cut_min_cosine",
    ):
        value = config.get(name)
        if value is not None and (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or (
                name in ("voxel_um", "field_spacing_um", "rtol", "afv_cut_phase_turns")
                and value <= 0
            )
            or (
                name in ("fibre_weight", "phase_pair_weight", "embedding_pair_weight") and value < 0
            )
            or (name == "max_phase_span_turns" and not 0 < value <= 6.0)
            or (name in ("embedding_min_cosine", "afv_cut_min_cosine") and not -1.0 <= value <= 1.0)
        ):
            raise ValueError("invalid " + name)
    if config.get("levels") is not None:
        if not config["levels"] or not all(math.isfinite(v) for v in config["levels"]):
            raise ValueError("levels must be nonempty finite numbers")
        if len(set(config["levels"])) != len(config["levels"]):
            raise ValueError("duplicate levels")
    for name, choices in [
        ("prediction", ("classical", "sd2", "qual-v2", "winding-surface")),
        ("ct_mode", ("auto", "download", "stream")),
        ("surface_output", ("atlas", "tifxyz", "native")),
        ("flattening_method", RUN_METHODS),
    ]:
        if name in config and config[name] not in choices:
            raise ValueError("invalid " + name)
    if config.get("flattening_method") == "original" and config.get("surface_output") == "tifxyz":
        raise ValueError(
            "original flattening uses --export-tifxyz, not the direct-field surface-output branch"
        )
    if (
        config.get("flattening_method") == "slim"
        and config.get("surface_output", "atlas") != "native"
    ):
        raise ValueError("SLIM flattening requires --surface-output native")
    if config.get("flattening_scope") is not None and (
        config["flattening_scope"] != "sheet"
        or config.get("flattening_method") != "slim"
        or config.get("surface_output", "atlas") != "native"
    ):
        raise ValueError("flattening_scope sheet requires native SLIM flattening")
    if config.get("surface_output", "atlas") == "native":
        coverage = config.get("coverage_target", 1.0)
        seconds = config.get("surface_time_limit_s", 1800.0)
        if (
            type(coverage) not in (int, float)
            or not math.isfinite(coverage)
            or not 0 < coverage <= 1
        ):
            raise ValueError("coverage_target must be finite in(0,1]")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("surface time limit must be positive finite seconds")
        if type(config.get("export_tifxyz", False)) is not bool:
            raise ValueError("export_tifxyz must be boolean")
    if "ct_texture" in config:
        if type(config["ct_texture"]) is not bool:
            raise ValueError("ct_texture must be boolean")
        if not config["ct_texture"]:
            if config.get("surface_output", "atlas") != "native":
                raise ValueError("--no-ct-texture requires --surface-output native")
            if config.get("export_tifxyz") is not True:
                raise ValueError("--no-ct-texture requires --export-tifxyz")
    if config.get("surface_output", "atlas") == "tifxyz":
        from .tifxyz_contract import validate_request
        from .util import digest

        request = validate_request(config.get("tifxyz_request"))
        if config.get("tifxyz_request_sha256") != digest(request):
            raise ValueError("tifxyz request digest differs")
        if config.get("levels") is not None and config["levels"] != request["levels"]:
            raise ValueError("--levels must exactly agree with tifxyz JSON levels")
    elif config.get("tifxyz_request") is not None:
        raise ValueError("--tifxyz-config requires --surface-output tifxyz")
