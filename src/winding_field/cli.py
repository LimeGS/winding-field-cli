"""Installed command entry point."""

import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import sys

# OpenMP threads (PyTorch on CPU) that wait for work sleep instead of spinning, so several
# runs on one host do not starve each other: five concurrent field stages with 4 threads
# took 133-205 s with the default spin and 9 s with PASSIVE. Must be set before torch loads;
# an explicit user setting wins. Worker processes inherit it.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from . import __version__
from .io import Volume, resolve_source
from .flattening.selection import EXPORT_METHODS, RUN_METHODS, SCOPES, SOLVERS

TOOLS = {
    "field-advice": (
        "field_advice",
        "read-only consultative field progress; never triggers scientific work",
    ),
    "field-converge": (
        "field_convergence",
        "opt-in global field convergence; legacy routes remain unchanged",
    ),
    "constant-sheet": (
        "flattening.constant_sheet",
        "prepare, flatten, validate and render exact constant-W sheets",
    ),
    "sheet-atlas": (
        "flattening.sheet_atlas",
        "package and query side-by-side constant-W CT sheets",
    ),
    "surface-export": ("surface_export", "export a level set, flatten and sample CT"),
    "surface-atlas": ("surface_atlas", "build bounded surface charts and previews"),
    "surface-probe": ("surface_probe", "freeze a prior seed and inspect its surface"),
    "surface-geometry-check": (
        "surface_geometry_check",
        "export TIFXYZ and invoke a pinned geometry gate",
    ),
    "ct-visuals": ("ct_visuals", "render frozen CT planes and field contours"),
    "patch-visuals": ("flattening.patch_visuals", "evaluate and plot human-patch residuals"),
    "run-watch": ("run_watch", "supervise a job with timeout and storage limits"),
    "scroll": ("scroll", "whole-scroll fields from overlapping tiles; full-resolution CT renders"),
}


def resolve_device(device: str) -> str:
    """Freeze automatic selection before starting; explicit and saved devices are never replaced."""
    if device != "auto":
        return device
    import torch

    for name, available in (
        ("cuda", torch.cuda.is_available),
        ("mps", torch.backends.mps.is_available),
    ):
        if not available():
            continue
        try:
            # The core's norm reduces in FP64 even for float32 fields (unsupported by current MPS).
            float(torch.linalg.vector_norm(torch.ones(1, device=name), dtype=torch.float64))
        except (RuntimeError, TypeError):
            continue
        return name
    return "cpu"


def tifxyz_exit_code(result):
    status = result.get("status")
    if status in ("READY", "TIFXYZ_VERIFIED", "COMPLETE", "PAUSED"):
        return 0
    if status in ("PARTIAL", "TIFXYZ_PARTIAL_VERIFIED"):
        return 2
    if status == "BLOCKED":
        reasons = result.get("tifxyz_result", result).get("reasons", [])
        if not reasons:
            return 1
        resource = {
            "RUNTIME_UNSUPPORTED",
            "RSS_OBSERVATION",
            "CPU_AFFINITY",
            "RTREE_UNAVAILABLE",
            "BUDGET_ENVELOPE",
            "WORKER_RESOURCE_EXIT",
            "ACCELERATOR_UNAVAILABLE",
        }
        return (
            75
            if any(
                r.get("code", "") in resource
                or r.get("code", "").endswith(("_LIMIT", "_BUDGET", "_HEADROOM"))
                for r in reasons
            )
            else 2
        )
    return 1


def dependency_preflight(config):
    """Inspect selected inference dependencies without installation or model execution."""
    from . import lasagna, models
    from .config import effective_surface_model, validate_config

    config = dict(config, prediction=config.get("prediction") or "qual-v2")
    validate_config(config)
    checks = {
        name: dict(status="NOT_REQUIRED")
        for name in ("lasagna_runtime", "lasagna_checkpoint", "fibre_checkpoint")
    }
    surface = effective_surface_model(config)
    weights = []
    if (
        surface == "lasagna"
        and not config.get("lasagna_input")
        and (config.get("fibres") or config["prediction"] != "classical")
    ):
        python = str(
            Path(config.get("lasagna_python") or lasagna.DEFAULT_PYTHON).expanduser().absolute()
        )
        runtime = dict(executable=python)
        try:
            lasagna.runtime_identity(python)
            runtime["status"] = "READY"
        except FileNotFoundError as error:
            runtime.update(status="MISSING", error=str(error))
        except (ValueError, OSError, RuntimeError) as error:
            runtime.update(status="INCOMPATIBLE", error=str(error))
        checks["lasagna_runtime"] = runtime
        weights.append(("lasagna_checkpoint", "lasagna", config.get("lasagna_model_path")))
    if surface == "winding-surface":
        if config.get("winding_tiles"):
            checks["winding_surface_checkpoint"] = dict(status="NOT_REQUIRED")
        else:
            weights.append(
                ("winding_surface_checkpoint", "winding-surface", config.get("winding_model_path"))
            )
    if not config.get("fibres") and config["prediction"] in ("sd2", "qual-v2"):
        weights.append(("fibre_checkpoint", config["prediction"], config.get("model_path")))
    for name, prediction, path in weights:
        check = dict(prediction=prediction)
        try:
            checkpoint = models.checkpoint(path, offline=True, prediction=prediction)
            check.update(status="READY", path=str(checkpoint))
        except FileNotFoundError as error:
            check.update(status="MISSING", error=str(error))
        except (ValueError, OSError) as error:
            check.update(status="INVALID", error=str(error))
        checks[name] = check
    return dict(
        ready=all(check["status"] in ("READY", "NOT_REQUIRED") for check in checks.values()),
        checks=checks,
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "prepared":
        from .field_workflow import main as prepared_main

        return prepared_main(argv[1:])
    if argv and argv[0] in TOOLS:
        module = importlib.import_module("." + TOOLS[argv[0]][0], __package__)
        try:
            return module.main(argv[1:])
        except (ValueError, OSError, RuntimeError) as error:
            print(f"winding-field {argv[0]}: {error}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(prog="winding-field")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "prepared", help="build/resume prepared fields, mesh and render (prepared --help)"
    )
    for command, (_, help_text) in TOOLS.items():
        sub.add_parser(command, help=help_text)
    info = sub.add_parser("inspect", help="inspect exact original CT geometry")
    info.add_argument("source", help="CT Zarr path or URL")
    info.add_argument(
        "--voxel-um",
        type=float,
        help="micrometre scale for CT geometry lacking units; not field/output spacing",
    )
    info.add_argument(
        "--level",
        type=int,
        default=0,
        help="CT Zarr pyramid level (default: 0); not a winding W value",
    )
    for command in ("run", "plan"):
        p = sub.add_parser(
            command,
            help="run the whole pipeline"
            if command == "run"
            else "inspect source and space estimates",
            description="Start a new CT run and build the selected field/surface products. Use a fresh output directory; continue existing work with resume."
            if command == "run"
            else "Estimate source geometry and disk use without creating the output or running model inference. Use the same options with run after checking the plan.",
        )
        p.add_argument("--source", help="CT Zarr path or URL; alternatively select --scroll/--scan")
        p.add_argument("--scroll", help="public catalog scroll identifier")
        p.add_argument("--scan", help="public catalog scan identifier")
        p.add_argument(
            "--output",
            required=True,
            help="run directory for configuration, checkpoints and products",
        )
        p.add_argument(
            "--reuse-from",
            help="completed imported preparation/fibres from a prior run; new output required",
        )
        p.add_argument(
            "--reuse-from-sha256",
            help="SHA256 of the selected reuse source RUN.json; required with --reuse-from",
        )
        p.add_argument("--local", help="local mirror of source CT chunks")
        p.add_argument("--cache", help="CT chunk cache directory")
        p.add_argument(
            "--cache-gib",
            type=float,
            default=2.0,
            help="CT chunk cache budget in GiB (default: 2); not total RAM",
        )
        p.add_argument(
            "--reserve-gib",
            type=float,
            default=1.0,
            help="free disk reserve in GiB (default: 1); not RAM",
        )
        p.add_argument(
            "--disk-estimate-fraction",
            type=float,
            default=argparse.SUPPRESS,
            metavar="F",
            help="share of the uncompressed product estimate that the disk check before the run "
            "requires free, in (0, 1] (default: 1). Products are stored compressed, so measured "
            "runs use far less than the estimate; set it only from a measured ratio. The reserve "
            "(--reserve-gib) and the checks made while writing stay in force",
        )
        p.add_argument(
            "--ct-mode",
            choices=["auto", "download", "stream"],
            default="auto",
            help="CT access: auto chooses by disk estimate, download prefetches, stream reads on demand",
        )
        p.add_argument(
            "--offline",
            action="store_true",
            help="disable CT network access; provision model weights and runtime separately",
        )
        p.add_argument(
            "--voxel-um",
            type=float,
            help="micrometre scale for CT geometry lacking units; not field/output spacing",
        )
        p.add_argument(
            "--level",
            type=int,
            default=0,
            help="CT Zarr pyramid level (default: 0); not a winding W value",
        )
        p.add_argument(
            "--roi",
            nargs=6,
            type=int,
            metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
            help="half-open CT voxel bounds at the selected pyramid level; default: whole volume",
        )
        p.add_argument(
            "--stride",
            type=int,
            default=1,
            help="CT observation sampling step: 1..8; 16 or 32 require --fibres with imported Lasagna or a coarse winding-surface field; keep 1 for fine inference",
        )
        p.add_argument(
            "--field-spacing-um",
            type=float,
            help="solve-grid pitch in micrometres: exact normally, maximum in bounded preparation; default: observation pitch",
        )
        p.add_argument(
            "--bounded-preparation",
            action="store_true",
            help="recompute Lasagna/Qual windows; requires Qual V2, stride 1, --field-spacing-um and no imported inputs",
        )
        p.add_argument(
            "--bounded-gib",
            type=float,
            default=12.0,
            help="bounded producer retained/scratch allowance, excluding CT cache and disk reserve (default: 12 GiB)",
        )
        p.add_argument(
            "--fibre-downsample",
            type=int,
            choices=[2, 4],
            default=2,
            help="post-prediction fibre grid reduction per axis (default: 2); 4 requires bounded preparation; model input and CT resolution unchanged",
        )
        p.add_argument(
            "--chunk",
            type=int,
            default=64,
            help="observation tile edge in sampled voxels (default: 64)",
        )
        p.add_argument(
            "--prediction",
            choices=["classical", "sd2", "qual-v2", "winding-surface"],
            default="qual-v2",
            help="fibre/surface predictor (default: qual-v2); winding-surface predicts sheet surfaces, normals, phase and embeddings directly; learned fibre predictors use Lasagna surfaces, classical uses CT intensity",
        )
        p.add_argument("--model-path", help="local checkpoint for the selected fibre predictor")
        p.add_argument(
            "--device",
            default="auto",
            help="PyTorch prediction/field device: auto (default) selects usable CUDA, then MPS, then CPU; or an explicit device such as cuda:0 or cpu",
        )
        p.add_argument("--fibres", help="external AFV; replaces fibre inference/tracing")
        p.add_argument("--fibres-geometry", help="explicit AFV XYZ-to-world geometry JSON")
        p.add_argument(
            "--import-workers",
            type=int,
            default=1,
            help="local AFV/Lasagna compute workers: 1 serial (default), 0 resource-admitted auto; parent writes in order",
        )
        p.add_argument(
            "--afv-clip-backend",
            choices=["auto", "native", "numpy", "reference"],
            default=argparse.SUPPRESS,
            help="AFV support clipping: auto (native when buildable, default), native (required), "
            "numpy, or reference (per-tile cache, no snapshot); all keep exact fragments",
        )
        p.add_argument("--lasagna-python", help="isolated official Python 3.14 runtime")
        p.add_argument("--lasagna-model-path", help="local pinned Lasagna surface checkpoint")
        from .config import LASAGNA_DOWNSAMPLE

        for name, default in LASAGNA_DOWNSAMPLE.items():
            p.add_argument(
                "--lasagna-" + name.replace("_", "-") + "-downsample",
                type=int,
                choices=[1, 2, 4, 8],
                default=argparse.SUPPRESS,
                help=f"{name} prediction output reduction per axis (default: {default}); nx/ny must match; model input and CT unchanged",
            )
        p.add_argument(
            "--lasagna-input",
            help="local/HTTP/S3 Lasagna v2 manifest; skips surface inference; explicit physical geometry uses calibrated interpolation, otherwise binds to the selected CT base grid",
        )
        p.add_argument(
            "--lasagna-geometry", help="explicit Lasagna base-grid XYZ-to-world geometry JSON"
        )
        p.add_argument(
            "--surface-model",
            choices=["lasagna", "winding-surface"],
            default=argparse.SUPPRESS,
            help="override surface model backend (lasagna or winding-surface)",
        )
        p.add_argument(
            "--winding-model-path",
            default=argparse.SUPPRESS,
            help="local pinned winding-surface checkpoint",
        )
        p.add_argument(
            "--winding-tiles",
            default=argparse.SUPPRESS,
            help="external precomputed winding-surface tile manifest JSON; skips model inference",
        )
        p.add_argument(
            "--winding-tile-size",
            type=int,
            default=argparse.SUPPRESS,
            help="winding-surface inference cube size in voxels, 16..512 (default: 192)",
        )
        p.add_argument(
            "--winding-tile-stride",
            type=int,
            default=argparse.SUPPRESS,
            help="winding-surface inference stride in voxels, 8..tile-size-1 (default: 128)",
        )
        p.add_argument(
            "--phase-pair-weight",
            type=float,
            default=argparse.SUPPRESS,
            help="weight on short-range Δφ phase constraints in the field solve (default: 1.0)",
        )
        p.add_argument(
            "--max-phase-span-turns",
            type=float,
            default=argparse.SUPPRESS,
            help="maximum reliable phase span in turns, in (0, 6] (default: 5.5)",
        )
        p.add_argument(
            "--embedding-pair-weight",
            type=float,
            default=argparse.SUPPRESS,
            help="weight on intra-sheet embedding similarity constraints (default: 0.5)",
        )
        p.add_argument(
            "--embedding-min-cosine",
            type=float,
            default=argparse.SUPPRESS,
            help="minimum embedding cosine similarity for intra-sheet pairs, in [-1, 1] (default: 0.85)",
        )
        p.add_argument(
            "--afv-cut-phase-turns",
            type=float,
            default=argparse.SUPPRESS,
            help="cut AFV polylines where Δφ jump exceeds this many turns (default: 0.45)",
        )
        p.add_argument(
            "--afv-cut-min-cosine",
            type=float,
            default=argparse.SUPPRESS,
            help="cut AFV polylines where embedding cosine falls below this threshold (default: 0.25)",
        )
        from .input_settings import import_arguments

        import_arguments(p)
        p.add_argument(
            "--threshold",
            type=float,
            help="classical predictor CT intensity threshold; default: calibrated Otsu; unused by learned predictors",
        )
        p.add_argument(
            "--invalid-value",
            type=float,
            help="acquisition fill value to exclude; zero remains valid unless declared",
        )
        p.add_argument(
            "--field-chunk",
            type=int,
            default=argparse.SUPPRESS,
            help="field solver block edge in field-grid samples (default: 64, or 128 with "
            "--field-coarse-factor); at least the largest grid dimension solves the whole "
            "field as one block",
        )
        p.add_argument(
            "--sweeps",
            type=int,
            default=4,
            help="field solver sweep budget (default: 4); not global convergence",
        )
        p.add_argument(
            "--field-advice",
            action="store_true",
            default=argparse.SUPPRESS,
            help="opt-in consultative diagnostics only; requires observer-capable development core",
        )
        p.add_argument(
            "--prepared-cache-bytes",
            type=int,
            default=0,
            help="retained field CPU/device workspaces; 0 disables (not a peak-memory cap)",
        )
        p.add_argument(
            "--constraint-cache-bytes",
            type=int,
            default=0,
            help="retained static fibre restrictions; 0 disables; retained bytes are not a total RSS cap",
        )
        p.add_argument(
            "--observation-cache-bytes",
            type=int,
            default=argparse.SUPPRESS,
            help="retained static per-block field observations across sweeps (default: 0, disabled); not a total RSS cap",
        )
        p.add_argument(
            "--field-cache-bytes",
            type=int,
            default=argparse.SUPPRESS,
            help="decoded field-checkpoint chunk cache for block solves (default: 64 MiB); not a total RSS cap",
        )
        p.add_argument(
            "--field-pair-scope",
            choices=("block", "global"),
            default=argparse.SUPPRESS,
            help="experimental, ordinary fields with several blocks: block samples fibre pairs "
            "inside each block crop; global samples them once over the whole grid and restricts "
            "them per crop with exterior terms, so the blocks solve the global problem "
            "(default: global with --field-coarse-factor, else block)",
        )
        p.add_argument(
            "--field-memory",
            choices=("auto", "disk", "field", "all"),
            default=argparse.SUPPRESS,
            help="host RAM use of the field solve (default auto: measured at start). disk: read and "
            "write every block on disk; field: keep the whole field in RAM and checkpoint once per "
            "sweep in the background, spending what is left on observations; all: field and every "
            "block's observations in RAM. Explicit --field-cache-bytes/--observation-cache-bytes win",
        )
        p.add_argument(
            "--field-observation-disk",
            choices=("auto", "off"),
            default=argparse.SUPPRESS,
            help="keep the field's observations on disk too (default auto): RAM first, then RAM "
            "and disk, then disk, while the disk keeps two field copies and the reserve free; a "
            "resume or a later sweep reads them instead of sampling again. off: RAM only",
        )
        p.add_argument(
            "--field-cpu-workers",
            type=int,
            default=0,
            help="ordinary-field CPU preparation processes; solves/writes stay ordered and serial. "
            "0 (default) builds the first sweep's observations on one thread, which takes hours "
            "on a scroll-size field: set it on large hosts (needs --field-cpu-buffer-bytes)",
        )
        p.add_argument(
            "--field-cpu-buffer-bytes",
            type=int,
            default=0,
            help="explicit CPU preparation/IPC buffer budget; requires --field-cpu-workers; not a total RAM or RSS cap",
        )
        p.add_argument(
            "--maxiter",
            type=int,
            default=2000,
            help="iteration limit per local field solve (default: 2000)",
        )
        p.add_argument(
            "--rtol",
            type=float,
            default=1e-6,
            help="relative tolerance of local field solves (default: 1e-6)",
        )
        p.add_argument(
            "--preconditioner",
            choices=["jacobi", "spectral", "amg"],
            default=argparse.SUPPRESS,
            help=(
                "default: jacobi; amg (algebraic multigrid) needs far fewer iterations on large "
                "blocks; spectral is rejected for block workflows"
            ),
        )
        p.add_argument(
            "--field-kernel",
            choices=["eager", "fused"],
            default=argparse.SUPPRESS,
            help=(
                "default: eager (fused with --field-coarse-factor); fused runs the Jacobi/AMG field iterations with Triton GPU "
                "kernels (CUDA only, ~2x faster Jacobi solves on a GTX 1660, same system and stopping "
                "rules; falls back to eager elsewhere and records the kernel in the receipt)"
            ),
        )
        p.add_argument(
            "--nonconvergence-policy",
            choices=("fail", "continue"),
            default="fail",
            help="fail at the first nonconverged block or continue the full field budget; numerical breakdowns always fail",
        )
        p.add_argument(
            "--seed-stride",
            type=int,
            default=8,
            help="fibre seed grid spacing in observation samples (default: 8)",
        )
        p.add_argument(
            "--fibre-weight",
            type=float,
            default=1.0,
            help="field solver fibre constraint weight (default: 1)",
        )
        p.add_argument(
            "--fibre-long-lags-um",
            nargs="+",
            type=float,
            default=argparse.SUPPRESS,
            help="experimental: arclength lags in micrometres (e.g. 2000 5000) of extra pairs "
            "between two points of the same fitted fibre, started every half lag; needs "
            "--field-pair-scope global (the default with --field-coarse-factor); changes the "
            "field (default: none)",
        )
        p.add_argument(
            "--fibre-long-weight",
            type=float,
            default=argparse.SUPPRESS,
            help="experimental: weight of the --fibre-long-lags-um pairs (default: --fibre-weight)",
        )
        p.add_argument(
            "--levels",
            nargs="+",
            type=float,
            help="raw field isovalues (W * sheet_step), e.g. --levels -31; not CT pyramid levels",
        )
        p.add_argument(
            "--mesh-tile",
            type=int,
            default=64,
            help="mesh extraction tile edge in field-grid cells (default: 64)",
        )
        p.add_argument(
            "--chart-faces",
            type=int,
            default=1024,
            help="native/atlas local chart face budget (default: 1024); not original global flattening",
        )
        p.add_argument(
            "--field-prior",
            default=argparse.SUPPRESS,
            help="completed field run whose W seeds and gauges this field (e.g. a coarse run "
            "for a fine --roi tile); same frame required",
        )
        p.add_argument(
            "--field-halo",
            type=int,
            default=argparse.SUPPRESS,
            help="field nodes each solver block shares with its neighbours (default: 2, or 8 "
            "with --field-coarse-factor); a wider overlap reaches the global solution in "
            "fewer sweeps",
        )
        p.add_argument(
            "--field-coarse-factor",
            type=int,
            default=argparse.SUPPRESS,
            help="experimental, 0 (default) or >= 2: open every field sweep with a global coarse correction on "
            "every F-th node (two-level Schwarz); large-scale structure then crosses all blocks "
            "in each sweep instead of one overlap per sweep. Sets the measured production "
            "defaults for what is not given: --field-chunk 128, --field-halo 8, --field-kernel "
            "fused (Jacobi stays the preconditioner)",
        )
        p.add_argument(
            "--field-colours",
            type=int,
            choices=(0, 8),
            default=argparse.SUPPRESS,
            help="experimental, with --field-coarse-factor: 8 solves the blocks of a sweep in eight "
            "colour batches (2 x 2 x 2 by chunk parity); the blocks of one batch read the field as "
            "it was before the batch, so they can be solved at once (--field-local-workers). May "
            "need more sweeps than the default sequential order (0). Needs the whole field in RAM "
            "(sweep checkpoints)",
        )
        p.add_argument(
            "--field-local-workers",
            type=int,
            default=argparse.SUPPRESS,
            help="with --field-colours 8: local block solves running at once (default: 1), each on "
            "its own CUDA stream; the field is the same for any count",
        )
        p.add_argument(
            "--field-local-devices",
            type=lambda text: [d.strip() for d in text.split(",") if d.strip()],
            default=argparse.SUPPRESS,
            metavar="DEV[,DEV...]",
            help="with --field-colours 8: comma-separated devices the local solve workers use in "
            "turn, e.g. cuda:0,cuda:1 (default: --device)",
        )
        p.add_argument(
            "--field-prior-calibration",
            choices=["own", "inherit"],
            default=argparse.SUPPRESS,
            help="sheet orientation and spacing calibration with --field-prior: own (default) "
            "estimates it from this run's ROI; inherit uses the prior's, so a tile orients "
            "normals from the scroll centre like its coarse",
        )
        p.add_argument(
            "--field-orientation",
            choices=["radial", "prior-gradient", "tile-sync"],
            default=argparse.SUPPRESS,
            help="how sheet normals are signed outward: radial (default for Lasagna/classical) "
            "from the calibration centre; tile-sync (default for winding-surface) keeps "
            "synchronized tile normal signs; prior-gradient from --field-prior's gradient "
            "where supported (radial elsewhere)",
        )
        p.add_argument(
            "--field-orientation-max-disagreement",
            type=float,
            default=argparse.SUPPRESS,
            metavar="SHARE",
            help="(experimental) with --field-orientation prior-gradient: also drop a node whose "
            "sign the prior gradient contradicts at more than this share of its usable probes "
            "along its own sheet (8 directions in its tangent plane at 3 and 6 nodes); "
            "default 1, which leaves the check off",
        )
        p.add_argument(
            "--field-orientation-min-probes",
            type=int,
            default=argparse.SUPPRESS,
            metavar="N",
            help="with --field-orientation-max-disagreement below 1: drop a node by that check "
            "only when at least N of its 16 probes are usable (default: 0)",
        )
        p.add_argument(
            "--field-scope",
            choices=["all", "supported"],
            default=argparse.SUPPRESS,
            help="field chunks to solve and store: all (default) or supported, which skips "
            "chunks without observations and holds them at --field-prior",
        )
        p.add_argument(
            "--level-workers",
            type=int,
            default=argparse.SUPPRESS,
            help="native: compute this many W levels in parallel processes (default: 1); "
            "each needs its own memory; outputs equal a serial run",
        )
        p.add_argument(
            "--threads",
            type=int,
            default=4,
            help="PyTorch CPU thread count (default: 4); not a global worker limit",
        )
        p.add_argument(
            "--previews",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="legacy atlas chart previews; final CT renders are retained",
        )
        p.add_argument(
            "--surface-output",
            choices=["native", "atlas", "tifxyz"],
            default="native",
            help="pipeline branch: native surfaces (default), legacy atlas, or experimental direct-field tifxyz; not an output file format",
        )
        p.add_argument(
            "--flattening-method",
            choices=list(RUN_METHODS),
            help="slim: Flatboi SLIM (default for new native runs on Linux x86_64), default: tangent projection/LSCM charts, original: global LSCM; independent of field resolution",
        )
        p.add_argument(
            "--flattening-scope",
            choices=["charts", "sheet"],
            help="native only: sheet = one global LSCM+SLIM map per connected piece (default "
            "with SLIM); charts = welded ~1,000-face charts (default otherwise)",
        )
        p.add_argument(
            "--flattening-config",
            help="original-mapping JSON: output_frame, optional pitch and memory_gib; requires --flattening-method original",
        )
        p.add_argument(
            "--coverage-target",
            type=float,
            default=1.0,
            help="native mapped mesh-area fraction in (0,1] (default: 1); not observed CT coverage",
        )
        p.add_argument(
            "--surface-time-limit",
            dest="surface_time_limit_s",
            type=float,
            default=1800.0,
            help="cumulative active seconds per native W (default: 1800)",
        )
        # 2.0: mesh-derived TIFXYZ is always written; --export-tifxyz/--no-export-tifxyz
        # were removed. The config key stays so 1.x run identities and resumes are unchanged.
        p.set_defaults(export_tifxyz=True)
        p.add_argument(
            "--no-ct-texture",
            dest="ct_texture",
            action="store_false",
            default=argparse.SUPPRESS,
            help="native only: flatten and write mesh-derived TIFXYZ without sampling CT for the "
            "flattened texture",
        )
        p.add_argument(
            "--tifxyz-config",
            help="Linux-only direct-export JSON; requires --surface-output tifxyz; frozen by content",
        )
        from .export_settings import tifxyz_arguments, auto_float

        tifxyz_arguments(p, prefix="tifxyz-", include_levels=False)
        p.add_argument(
            "--pitch",
            type=auto_float,
            default=argparse.SUPPRESS,
            help="original mapping WORLD pitch, or auto",
        )
        p.add_argument("--original-memory-gib", type=float, default=argparse.SUPPRESS)
        p.add_argument(
            "--until",
            choices=[
                "prepare",
                "fibres",
                "field",
                "mesh",
                "flatten",
                "assemble",
                "render",
                "tifxyz",
                "original",
            ],
            help="default: terminal stage of the selected branch",
        )
    for command in (
        "resume",
        "status",
        "prepare",
        "fibres",
        "field",
        "mesh",
        "flatten",
        "assemble",
        "render",
    ):
        p = sub.add_parser(
            command,
            help="continue or inspect an existing run",
            description="Resume an existing run with its saved inputs, settings and runtime. Remove RUN/STOP first; published levels are unchanged."
            if command == "resume"
            else None,
        )
        p.add_argument("run", help="existing run directory containing RUN.json")
        if command != "status":
            p.add_argument(
                "--offline",
                action="store_true",
                help="disable network for this continuation without changing saved identities",
            )
        if command == "resume":
            p.add_argument(
                "--device",
                help="PyTorch device for the stages still to run, such as cuda:0; only before "
                "the field starts (a run prepared on a CPU host, solved on a GPU host)",
            )
            p.add_argument(
                "--set",
                action="append",
                default=[],
                metavar="KEY=VALUE",
                help="change an execution setting (memory, caches, CPU workers, disk reserve) "
                "for the rest of the run; recorded in RUN.json execution_changes. Settings "
                "that define the numerical problem are refused (see winding_field/execution.py)",
            )
            p.add_argument(
                "--field-sweeps",
                type=int,
                help="absolute total sweep budget: continue a field (also a finished ordinary one) from its checkpoint; retries do not add sweeps",
            )
            p.add_argument(
                "--extra-surface-seconds",
                type=float,
                default=0.0,
                help="explicit extra native budget; original elapsed/target retained",
            )
    p = sub.add_parser(
        "tifxyz",
        help="experimental direct export of an existing field; Linux runtime",
        description="Export XYZ directly from a saved field in an admitted Linux worker. This experimental route does not sample CT; it is separate from mesh-derived TIFFs. Supply typed request flags or optional --config.",
    )
    p.add_argument("field_run", help="existing run directory containing the field")
    p.add_argument("--output", required=True, help="direct-field TIFXYZ export directory")
    p.add_argument(
        "--config",
        help="optional direct-field export request JSON; explicit request flags override",
    )
    p.add_argument(
        "--resume", action="store_true", help="continue the saved export request in --output"
    )
    from .export_settings import tifxyz_arguments

    tifxyz_arguments(p)
    p = sub.add_parser(
        "verify-tifxyz",
        help="read-only verification in an admitted Linux worker",
        description="Verify a direct-field READY or PARTIAL publication in an admitted Linux worker. Rechecks geometry, coverage and file integrity; does not modify the export or establish physical sheet correctness.",
    )
    p.add_argument(
        "output", help="direct-field export directory, not a native/original/UVW TIFF directory"
    )
    p = sub.add_parser("extract-range", help="extract a calibrated continuous W range")
    p.add_argument("--config", help="optional immutable field/geometry/umbilicus recipe JSON")
    from .cli_settings import correction_arguments, field_arguments
    from .export_settings import flattening_arguments, auto_float, auto_or_float

    field_arguments(p)
    group = p.add_argument_group("range overrides", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--umbilicus-point", nargs=3, type=float, action="append", help="WORLD XYZ in increasing Z"
    )
    group.add_argument("--handedness", type=int, choices=(-1, 1))
    group.add_argument("--w-ref", type=float)
    group.add_argument("--theta-ref", type=float)
    group.add_argument("--samples-per-w", type=int)
    group.add_argument("--max-edge-world", type=auto_float)
    group.add_argument(
        "--ray-support",
        choices=("all", "root"),
        help="all (default): any unsupported cell on the ray rejects the node; "
        "root: unsupported cells are skipped, for a scroll mask",
    )
    group.add_argument(
        "--calibrated-sheet-step",
        type=float,
        help="recipe key sheet_step: raw field units per sheet used for the range target "
        "when the source embeds an uncalibrated value; geometry (--sheet-step) must still "
        "equal the embedded one. Part of the range identity",
    )
    p.add_argument(
        "--cache-bytes",
        type=int,
        help="source-plane cache in bytes, 0..1073741824 (default: one plane, "
        "ny*nx*9+512, or 32 MiB if that is larger; 32 MiB when one plane exceeds the "
        "limit). Never changes results",
    )
    p.add_argument(
        "--w-range",
        nargs=2,
        required=True,
        metavar=("A", "B"),
        help="exact decimal bounds on the global W lattice",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    correction_arguments(p)
    p = sub.add_parser(
        "export-spiral-crossings",
        help="relative-winding ray crossings for villa's spiral fit (winding_model mode)",
        description="Write a winding_inference_crossings v1 store from a saved field: straight "
        "rays along the field gradient, one crossing where W = value / sheet_step passes each "
        "integer, cut where support ends, W retreats or the crossing gap departs from the "
        "ray's median. fit_spiral.py reads it as the input manifest's winding_inference. "
        "Coordinates are spiral fit-volume voxels, ZYX. See docs/SPIRAL-CROSSINGS.md.",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--run", help="completed field run (reads FIELD.json and its checkpoint)")
    inputs.add_argument("--field-config", help="field path/hash and geometry JSON")
    field_arguments(p)
    p.add_argument(
        "--fit-voxel-um",
        type=float,
        required=True,
        help="voxel size of the spiral fit volume in micrometres (PHercParis4: 9.6)",
    )
    p.add_argument(
        "--fit-origin-um",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="micrometre XYZ of fit voxel (0, 0, 0); default 0 0 0",
    )
    p.add_argument("--seed-spacing", type=float, help="seed lattice in fit voxels (default 60)")
    p.add_argument("--max-ray-um", type=float, help="full ray length in micrometres (4000)")
    p.add_argument("--max-crossings", type=int, help="crossings kept per ray (32)")
    p.add_argument("--min-crossings", type=int, help="drop shorter rays (3)")
    p.add_argument("--edge-trim", type=int, help="crossings dropped at each ray end (2)")
    p.add_argument("--gap-tolerance", type=float, help="allowed |gap / median gap - 1| (0.25)")
    p.add_argument("--retreat-tolerance", type=float, help="allowed W decrease along a ray (0.05)")
    p.add_argument(
        "--step-um",
        type=float,
        help="ray sample step in micrometres (default half a field node; finer for coarse fields)",
    )
    p.add_argument(
        "--subnode-seeds",
        action="store_true",
        default=None,
        help="seed lattice at fractional nodes, so --seed-spacing can be finer than the field",
    )
    p.add_argument(
        "--min-gap-um",
        type=float,
        help="drop rays whose median crossing gap is below this, micrometres (off)",
    )
    p.add_argument(
        "--edge-margin", type=int, help="seed must be this many nodes inside support (2)"
    )
    p.add_argument("--block-nodes", type=int, help="seed block edge in field nodes (48)")
    p.add_argument(
        "--support-mask",
        metavar="FILE.npy",
        help="ZYX scroll mask in the fit frame, nonzero = papyrus; rays end where they leave it",
    )
    p.add_argument(
        "--support-mask-voxels",
        type=float,
        metavar="S",
        help="edge of one --support-mask voxel in fit voxels (1); mask origin is fit voxel 0",
    )
    p.add_argument(
        "--z-range", type=float, nargs=2, metavar=("Z0", "Z1"), help="half-open, fit voxels"
    )
    p.add_argument(
        "--w-range",
        type=float,
        nargs=2,
        action="append",
        metavar=("W0", "W1"),
        help="normalized W band kept, inclusive; repeat for several bands",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--device",
        default=None,
        help="torch device for sampling the field along rays (cpu, cuda, cuda:1); "
        "the store is the same as without it",
    )
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "extract-spiral",
        help="extract whole spiral turns as one tifxyz per turn (isosurface, theta x z grid)",
        description="Extract the level sets s = W/sheet_step - h*theta/2pi = k + phase for turns "
        "K0..K1, theta about the umbilicus. Each turn is written as tifxyz on a cylindrical grid "
        "(columns = theta, rows = field Z nodes); it is an unwrap, not a flattening. This "
        "imposes an angular hypothesis and does not establish that a turn follows one sheet.",
    )
    p.add_argument("--config", help="field/geometry/umbilicus recipe JSON (extract-range format)")
    field_arguments(p)
    group = p.add_argument_group("spiral settings", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--umbilicus-point", nargs=3, type=float, action="append", help="WORLD XYZ in increasing Z"
    )
    group.add_argument("--handedness", type=int, choices=(-1, 1))
    group.add_argument(
        "--calibrated-sheet-step",
        type=float,
        help="raw field units per turn of the spiral (default: geometry sheet_step)",
    )
    group.add_argument(
        "--phase",
        type=auto_or_float,
        help="level offset in [0,1): s = k + phase (0.5), or 'auto' from CT (--source/--scroll)",
    )
    group.add_argument("--nth", type=int, help="theta columns per turn (6400)")
    group.add_argument(
        "--min-area-mm2", type=float, help="drop isosurface components smaller than this (1.0)"
    )
    group.add_argument("--slab", type=int, help="field Z nodes per job (128)")
    group.add_argument("--turns-per-job", type=int, help="turns extracted together (12)")
    group.add_argument(
        "--output-voxel-um",
        type=float,
        help="voxel size of the written XYZ in micrometres, e.g. the CT voxel "
        "(default: geometry voxel_um, i.e. world units)",
    )
    group.add_argument(
        "--output-origin-xyz-um",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="origin in micrometres subtracted before dividing by --output-voxel-um (0 0 0)",
    )
    group.add_argument(
        "--splice-erosion-cells",
        type=int,
        help="boundary cells eroded from verified splice patches (1)",
    )
    group.add_argument(
        "--splice-max-distance-um",
        type=float,
        help="maximum 3D distance in um between a patch quad and a turn (150)",
    )
    group.add_argument(
        "--splice-min-quad-fraction",
        type=float,
        help="minimum satisfied quad share for a patch component to splice (0.90)",
    )
    group.add_argument(
        "--splice-blend-cells",
        type=int,
        help="grid cells of cosine feathering collar outside spliced patches (16)",
    )
    group.add_argument(
        "--turns-per-sheet",
        type=int,
        help="consecutive turns combined into each sheet across theta=0 seams (1)",
    )
    group.add_argument(
        "--grid-layout",
        choices=("spiral", "catalog"),
        help="tifxyz axis convention: spiral (increasing theta, Z) or catalog "
        "(row 0 = scroll top, col 0 = outermost)",
    )
    group.add_argument(
        "--z-direction-is-top-to-bottom",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether field Z increases from scroll top to bottom",
    )
    group.add_argument(
        "--left-handed-coordinates",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether the scroll volume uses left-handed coordinates",
    )
    group.add_argument(
        "--spiral-outward-sense",
        choices=("CW", "ACW"),
        help="outward spiral sense viewed from scroll top (CW or ACW)",
    )
    group.add_argument(
        "--surface-side",
        choices=("mid", "recto", "verso"),
        help="target physical surface: mid (default), recto (-0.5*hv_offset_sheets), or verso (+0.5*hv_offset_sheets)",
    )
    group.add_argument(
        "--hv-offset-sheets",
        type=float,
        help="signed H-to-V sheet offset in sheets for --surface-side recto/verso",
    )
    p.add_argument(
        "--splice-patches",
        nargs="+",
        metavar="DIR",
        help="verified tifxyz patch directory (or parent of patches) written onto turns_spliced/",
    )
    p.add_argument(
        "--splice-patches-voxel-um",
        type=float,
        help="voxel size in um of --splice-patches XYZ (default: patch meta or geometry)",
    )
    p.add_argument(
        "--splice-patches-origin-xyz-um",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="origin in um added before scaling --splice-patches (default: patch meta or 0 0 0)",
    )
    p.add_argument("--source", help="CT Zarr path or URL for --phase auto")
    p.add_argument("--level", type=int, default=0, help="CT pyramid level")
    p.add_argument("--voxel-um", type=float, help="CT voxel size when the Zarr has no units")
    p.add_argument("--scroll", help="public catalog scroll identifier")
    p.add_argument("--scan", help="public catalog scan identifier")
    p.add_argument("--offline", action="store_true", help="disable network catalog access")
    p.add_argument("--cache", help="catalog or CT cache directory")
    p.add_argument("--turns", nargs=2, type=int, required=True, metavar=("K0", "K1"))
    p.add_argument("--workers", type=int, default=1, help="parallel jobs (processes)")
    p.add_argument(
        "--turn-workers",
        type=int,
        default=None,
        help="parallel workers for full-turn weld/rasterise/stitch stages (defaults to --workers)",
    )
    p.add_argument(
        "--no-validate-all-hashes",
        action="store_true",
        help="skip upfront SHA-256 scan of all chunks before extraction (manifest and every read chunk are still verified)",
    )
    p.add_argument("--keep-pieces", action="store_true", help="keep per-slab pieces")
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    correction_arguments(p)
    p = sub.add_parser(
        "correct-field",
        help="fit and score a slow drift correction of the field from AFV fibres",
        description="Fit c(x) in sheets so that S + c stays constant along fibres "
        "(S = W/sheet_step - h*theta/2pi): train on even fibre ids, score on odd ids (median "
        "|dS| at arclength lags, bootstrap over fibres), optionally anchored with "
        "--verified-patches. Writes OUTPUT/CORRECTION.json (+ c.npy, support.npy) with status "
        "GAIN or NO_GAIN and OUTPUT/SATISFACTION.json. Bound to the field, geometry, umbilicus, "
        "handedness and sheet_step; pass it to extract-spiral or extract-range with --correction.",
    )
    p.add_argument("--config", help="field/geometry/umbilicus recipe JSON (extract-spiral format)")
    field_arguments(p)
    group = p.add_argument_group("spiral settings", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--umbilicus-point", nargs=3, type=float, action="append", help="WORLD XYZ in increasing Z"
    )
    group.add_argument("--handedness", type=int, choices=(-1, 1))
    group.add_argument(
        "--calibrated-sheet-step",
        type=float,
        help="raw field units per sheet; must equal the one extraction will use",
    )
    p.add_argument("--fibres-afv", help="AFV fibres (one chain per fibre id)")
    p.add_argument(
        "--fibres-afv-geometry",
        help="JSON with origin_xyz_um and spacing_xyz_um of the AFV points (default: its frame)",
    )
    p.add_argument(
        "--fibre-family",
        default="H",
        help="AFV family to use (H: along the sheet; HV: H and V together; 'all' for every fibre)",
    )
    p.add_argument(
        "--verified-patches",
        nargs="+",
        metavar="DIR",
        help="verified tifxyz patch directory (or parent of patches) anchoring c(x)",
    )
    p.add_argument(
        "--verified-patches-voxel-um",
        type=float,
        help="voxel size in um of --verified-patches XYZ (default: patch meta or geometry)",
    )
    p.add_argument(
        "--verified-patches-origin-xyz-um",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="origin in um added before scaling --verified-patches (default: patch meta or 0 0 0)",
    )
    fit = p.add_argument_group("correction settings", argument_default=argparse.SUPPRESS)
    fit.add_argument("--model", choices=("affine", "lattice"), help="c(x) model (lattice)")
    for name, kind, text in (
        ("lattice_spacing_um", float, "lattice node spacing (2000)"),
        ("smoothness", float, "lattice neighbour-difference weight (1.0)"),
        ("support_weight", float, "lattice: trilinear sample weight a node needs (18)"),
        ("gradient_cap", float, "refuse |grad c| above this share of the sheet density (0.2)"),
        ("delta", float, "Huber threshold in sheets (0.3)"),
        ("fibre_step_um", float, "fibre resampling step (100)"),
        ("fibre_r_min_um", float, "drop fibre samples closer to the umbilicus (1000)"),
        ("max_fibres", int, "fibres sampled from the AFV (60000)"),
        ("seed", int, "fibre selection and bootstrap seed (0)"),
        ("decision_lag_um", float, "arclength lag of the GAIN decision (2000)"),
        ("max_lattice_nodes", int, "refuse a larger lattice (20000)"),
        ("bootstrap", int, "bootstrap replicates (1000)"),
        ("patch_step_um", float, "verified-patch subsampling spacing (200)"),
        ("patch_erosion_cells", int, "boundary cells eroded from verified patches (2)"),
        ("patch_weight", float, "IRLS prior weight per verified-patch sample (4.0)"),
        ("hv_pair_radius_um", float, "search radius in um for pairing H and V fibres (200)"),
        ("min_hv_pairs", int, "minimum H/V pairs for --hv-offset-um auto (12)"),
    ):
        fit.add_argument("--" + name.replace("_", "-"), type=kind, help=text)
    fit.add_argument(
        "--hv-offset-um",
        type=auto_or_float,
        help="physical H-to-V sheet offset in um, or 'auto' from training fibres",
    )
    fit.add_argument(
        "--lags-um", nargs="+", type=float, help="arclength lags scored (1000 2000 4000)"
    )
    p.add_argument("--output", required=True, help="new directory for the sidecar")
    p = sub.add_parser(
        "calibrate-spiral",
        help="measure the umbilicus; estimate handedness and field units per sheet for extract-spiral",
        description="Measure what extract-spiral needs: the umbilicus from the field (core "
        "centroid per plane, smoothed in Z), the handedness and field units per turn from "
        "fibres (optional), and field units per sheet, phase and H/V offset from CT and "
        "fibres (optional). Writes OUTPUT/recipe.json (an extract-spiral --config) and "
        "OUTPUT/SPIRAL-CALIBRATION.json.",
    )
    p.add_argument("--config", help="field/geometry JSON (extract-spiral --config format)")
    field_arguments(p)
    given = p.add_argument_group("known values", argument_default=argparse.SUPPRESS)
    given.add_argument(
        "--umbilicus-point",
        nargs=3,
        type=float,
        action="append",
        help="WORLD XYZ in increasing Z; a measured axis is used instead of the field estimate",
    )
    given.add_argument(
        "--handedness",
        type=int,
        choices=(-1, 1),
        help="explicit spiral handedness (-1 or +1) written to recipe.json",
    )
    given.add_argument(
        "--calibrated-sheet-step", type=float, help="field units per sheet for the recipe"
    )
    given.add_argument(
        "--z-direction-is-top-to-bottom",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether field Z increases from scroll top to bottom",
    )
    given.add_argument(
        "--left-handed-coordinates",
        action=argparse.BooleanOptionalAction,
        help="catalog orientation: whether the scroll volume uses left-handed coordinates",
    )
    given.add_argument(
        "--spiral-outward-sense",
        choices=("CW", "ACW"),
        help="outward spiral sense viewed from scroll top (CW or ACW)",
    )
    p.add_argument(
        "--apply-estimates",
        action="store_true",
        help="write usable CT/fibre estimates of sheet_step, handedness, phase and hv_offset_sheets into recipe.json",
    )
    p.add_argument("--fibres-afv", help="AFV fibres: handedness and field units per turn")
    p.add_argument(
        "--fibres-afv-geometry",
        help="JSON with origin_xyz_um and spacing_xyz_um of the AFV points (default: its frame)",
    )
    p.add_argument(
        "--fibre-family",
        default="H",
        help="AFV family to use (H: along the sheet; HV: H and V together; 'all' for every fibre)",
    )
    p.add_argument("--source", help="CT Zarr: field units per sheet from the CT sheet pitch")
    p.add_argument("--scroll", help="public catalog scroll identifier for CT and orientation")
    p.add_argument("--scan", help="public catalog scan identifier")
    p.add_argument("--offline", action="store_true", help="disable network catalog/CT access")
    p.add_argument(
        "--no-ct",
        action="store_true",
        help="skip CT measurement (use --scroll only for catalog orientation)",
    )
    p.add_argument("--level", type=int, default=0, help="CT pyramid level")
    p.add_argument("--voxel-um", type=float, help="CT voxel size when the Zarr has no units")
    p.add_argument("--cache", help="CT cache directory")
    calibration = p.add_argument_group("calibration settings", argument_default=argparse.SUPPRESS)
    for name, kind, text in (
        ("slab_um", float, "one field plane every this many um (2000)"),
        ("smooth_um", float, "Gaussian FWHM along Z of the umbilicus (10000)"),
        ("inner_w", float, "core: nodes within this W of the plane's extreme (3 sheet_step)"),
        ("plane_stride", int, "XY node stride of the planes (2)"),
        ("max_fibres", int, "fibres sampled from the AFV (60000)"),
        ("min_turn", float, "fibre pieces must go this fraction of a turn around (0.25)"),
        ("ct_planes", int, "Z planes of CT rays (8)"),
        ("ct_window_um", float, "ray window for one pitch and slope (2000)"),
        ("min_pitch_um", float, "smallest sheet pitch searched (60)"),
        ("max_pitch_um", float, "largest sheet pitch searched (400)"),
        ("hv_pair_radius_um", float, "search radius in um for pairing H and V fibres (200)"),
        ("min_hv_pairs", int, "minimum H/V fibre pairs for automatic offset (12)"),
    ):
        calibration.add_argument("--" + name.replace("_", "-"), type=kind, help=text)
    p.add_argument("--output", required=True, help="directory for recipe.json and the report")
    correction_arguments(p)
    p = sub.add_parser("join-ranges", help="join compatible contiguous continuous ranges exactly")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--output", required=True)
    p = sub.add_parser(
        "cut-range",
        help="cut a complete continuous range into flattenable piece bundles",
        description="Cut a complete RANGE wrapper into lattice windows (W ticks x Z samples), "
        "each a single-level mesh bundle the default export-sheets route takes, and write "
        "PIECES.json. Every accepted face is owned by exactly one piece; vertices and faces "
        "are the range's own. Three turns is the only piece size measured on the default "
        "flattening route.",
    )
    p.add_argument("range", help="complete RANGE wrapper (extract-range or join-ranges output)")
    p.add_argument("--output", required=True, help="new directory for PIECES.json and piece-NNNN")
    p.add_argument(
        "--max-turns",
        type=str,
        default="3",
        help="largest W extent of a piece, overlap included, in turns (default: 3, the "
        "measured size); must be a whole number of lattice ticks",
    )
    p.add_argument(
        "--z-samples",
        type=int,
        help="largest Z extent of a piece in field Z samples (default: the full height)",
    )
    p.add_argument(
        "--overlap-ticks",
        type=int,
        default=0,
        help="cells of the neighbouring pieces each piece also carries on both W sides, "
        "in lattice ticks (default: 0); they are not owned by it",
    )
    p.add_argument(
        "--columns",
        help="JSON file: list of [w_min, w_max] decimal W intervals inside the range, in "
        "increasing order; pieces then follow these intervals instead of the whole range",
    )
    p.add_argument("--resume", action="store_true", help="continue an interrupted identical cut")
    p = sub.add_parser(
        "export-sheets",
        help="flatten and render sheets (default: the scroll render-ct sheet route); "
        "experimental matrix and historical lanes by flag",
        description="Export flattened CT and TIFXYZ from a field, a mesh or a saved run. "
        "Default (Linux x86_64): every level goes through the scroll render-ct sheet route "
        "(handles set aside, holes kept, wrap ends seamed, LSCM or unrolled seed, Flatboi SLIM, "
        "stretch gate, chart fallback), one level-NNNN render-ct output per level. "
        "Experimental lanes, selected explicitly: --flattening-solver/--scope (matrix: "
        "cut_component with its own seed; also the default where Flatboi cannot run) and "
        "--flattening-method original|patches (historical recipes). Outputs remain diagnostic.",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument(
        "--run",
        help="completed field run; infer saved inputs without manual JSON (render-ct sheet "
        "route, or --flattening-method original)",
    )
    inputs.add_argument(
        "--field-config",
        help="field path/hash and geometry JSON; requires --levels; not supported by historical patches",
    )
    inputs.add_argument(
        "--mesh-bundle",
        help="immutable mesh bundle, verified RANGE wrapper, or extract-spiral output (or one "
        "of its turns/turn_<k> folders); original mapping rejects continuous ranges",
    )
    field_arguments(p)
    flattening_arguments(p)
    p.add_argument(
        "--levels",
        nargs="+",
        type=float,
        help="raw field isovalues (W * sheet_step); required with --field-config, forbidden with --mesh-bundle",
    )
    p.add_argument("--source", help="original CT Zarr; required except with --run")
    p.add_argument(
        "--level",
        type=int,
        help="CT Zarr pyramid level (default: 0, or saved run level); not a winding W value",
    )
    p.add_argument(
        "--voxel-um",
        type=float,
        help="micrometre scale for CT geometry lacking units; not field/output spacing",
    )
    p.add_argument("--output", required=True, help="sheet export directory")
    p.add_argument(
        "--flattening-config",
        help="optional JSON: output_frame and render settings; explicit flags override; slim requires app_run",
    )
    p.add_argument(
        "--flattening-method",
        choices=list(EXPORT_METHODS),
        help="experimental historical recipe; cannot combine with --flattening-solver/--scope "
        "(default without it: the render-ct sheet route)",
    )
    p.add_argument(
        "--flattening-solver",
        choices=list(SOLVERS),
        help="experimental matrix lane: lscm-slim (global LSCM seed, then Flatboi SLIM), "
        "lscm, or slim (Flatboi from a mean-value seed); without it and --scope the "
        "render-ct sheet route runs (lscm matrix where Flatboi cannot run)",
    )
    p.add_argument(
        "--scope",
        choices=list(SCOPES),
        help="experimental matrix lane: independent patches or whole connected sheets "
        "(sheet when only --flattening-solver is given)",
    )
    p.add_argument(
        "--turn-pipeline",
        action="store_true",
        help="overlap qslim, sheet flattening and CT across independent spiral turns",
    )
    p.add_argument(
        "--turn-prep-workers",
        type=int,
        help="concurrent turn preparations (default: calibrate for 1 or 2)",
    )
    p.add_argument(
        "--turn-timings",
        action="store_true",
        help="write per-turn stage wall times for a native spiral export",
    )
    p.add_argument(
        "--spiral-decimate",
        type=int,
        help="extract-spiral input only: collapse each turn's grid triangles to 1/N before "
        "import (default 9, ~2.5 um p99 on PHerc0175A; 1 keeps the grid)",
    )
    p.add_argument(
        "--spiral-all-pieces",
        action="store_true",
        help="extract-spiral input only: flatten every piece of a turn (default: only the "
        "largest; the others are left unflattened and counted in LEVEL.json)",
    )
    p.add_argument(
        "--fill-holes-max-nodes",
        type=int,
        help="extract-spiral input only: also write <tifxyz>-filled, a copy with enclosed "
        "holes of at most N nodes filled (default 10; 0: no copy)",
    )
    # 2.0: mesh-derived float32 XYZ TIFFs and mask are always written alongside CT renders.
    p.set_defaults(export_tifxyz=True)
    p.add_argument(
        "--surface-time-limit",
        type=float,
        help="default route only: render-ct's cumulative active seconds per level (default: "
        "render-ct's, 12 h); part of the export identity",
    )
    p.add_argument(
        "--extra-surface-seconds",
        type=float,
        help="default route only: with --resume, add this many seconds to each level that "
        "paused at TIME_LIMIT and continue it (render-ct --extra-surface-seconds)",
    )
    p.add_argument(
        "--stages",
        choices=("all", "uv", "ct"),
        default="all",
        help="all: solve and render; uv: publish validated UV without opening the CT; ct: render a published UV without solving",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="repeat identical inputs/settings; unavailable for historical patches",
    )
    p = sub.add_parser(
        "export-uvw", help="aligned diagnostic W band from one original global UV map"
    )
    p.add_argument("--field-config", help="optional SHA-bound field descriptor JSON")
    field_arguments(p)
    p.add_argument(
        "--reference-sheet",
        required=True,
        help="original/level-NNNN with independent publication ledger",
    )
    p.add_argument(
        "--levels",
        nargs="+",
        type=float,
        required=True,
        help="finite W targets; band must contain reference W",
    )
    p.add_argument("--source", required=True, help="same physical CT source as reference")
    p.add_argument("--voxel-um", type=float, help="CT units when metadata lacks them")
    p.add_argument("--level", type=int, default=0, help="CT pyramid level, not winding W")
    p.add_argument(
        "--canvas-samples",
        type=int,
        default=512,
        help="shared square UV grid edge, 2..1024 (default: 512)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="read-only geometry processes, 1..8; CT/publication stay in coordinator",
    )
    p.add_argument(
        "--cache-mib",
        type=int,
        default=256,
        help="total decoded CT + field-region RAM cache budget, 0..8192 MiB (default: 256)",
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--resume",
        action="store_true",
        help="resume identical source/settings; remove output/STOP to continue",
    )
    p = sub.add_parser("demo", help="offline synthetic original-CT demonstration")
    p.add_argument("--output", required=True, help="synthetic demo run directory")
    p.add_argument(
        "--prediction",
        choices=["classical", "sd2"],
        default="classical",
        help="demo observation predictor (default: classical)",
    )
    p.add_argument("--model-path", help="local SD2 checkpoint path")
    p.add_argument("--device", help="PyTorch device (default: CUDA when available, otherwise CPU)")
    p = sub.add_parser("doctor", help="report CLI runtime; selected inference checks are read-only")
    p.add_argument(
        "--prediction",
        choices=["classical", "sd2", "qual-v2", "winding-surface"],
        help="check dependencies for this predictor without downloads/inference",
    )
    p.add_argument(
        "--surface-model",
        choices=["lasagna", "winding-surface"],
        default=argparse.SUPPRESS,
        help="override surface model backend to check",
    )
    p.add_argument(
        "--winding-model-path",
        default=argparse.SUPPRESS,
        help="local pinned winding-surface checkpoint to verify",
    )
    p.add_argument(
        "--winding-tiles",
        default=argparse.SUPPRESS,
        help="imported winding-surface tile manifest; no model checkpoint required",
    )
    p.add_argument(
        "--lasagna-python",
        help="explicit isolated Lasagna Python; preserve the venv executable path",
    )
    p.add_argument("--lasagna-model-path", help="local pinned Lasagna checkpoint to verify")
    p.add_argument("--model-path", help="local pinned fibre checkpoint to verify")
    p.add_argument(
        "--lasagna-input",
        help="imported surfaces; no Lasagna inference runtime/checkpoint required",
    )
    p.add_argument("--fibres", help="imported AFV; no fibre inference checkpoint required")
    p = sub.add_parser("models", help="download and verify a pinned checkpoint")
    p.add_argument("--path", help="checkpoint destination; default: model cache")
    p.add_argument(
        "--prediction",
        choices=["qual-v2", "sd2", "lasagna", "winding-surface"],
        default="qual-v2",
        help="checkpoint to download (default: qual-v2)",
    )
    from .cli_settings import parse_options

    args = parse_options(
        parser,
        argv,
        paths=(
            "source",
            "output",
            "run",
            "local",
            "cache",
            "model_path",
            "fibres",
            "fibres_geometry",
            "fibres_afv",
            "fibres_afv_geometry",
            "correction",
            "verified_patches",
            "splice_patches",
            "support_mask",
            "lasagna_model_path",
            "lasagna_geometry",
            "lasagna_input",
            "lasagna_python",
            "winding_model_path",
            "winding_tiles",
            "path",
            "field_config",
            "flattening_config",
            "tifxyz_config",
            "reference_sheet",
            "mesh_bundle",
            "config",
            "field_run",
            "inputs",
            "fibres_source",
            "lasagna_source",
            "lasagna_ct_source",
            ("lasagna_channel", 2),
            ("lasagna_metadata_pin", 0),
        ),
        lexical_paths=("lasagna_python",),
    )
    direct = False
    native = False
    try:
        if args.command == "inspect":
            volume = Volume(args.source, voxel_um=args.voxel_um, level=args.level)
            try:
                result = volume.identity
            finally:
                volume.close()
        elif args.command == "doctor":
            import platform
            import torch

            result = dict(
                version=__version__,
                python=platform.python_version(),
                platform=platform.platform(),
                torch=torch.__version__,
                cuda=torch.cuda.is_available(),
                reader="vc_reader-zarr-v2-checked-v1",
            )
            if any(value is not None for name, value in vars(args).items() if name != "command"):
                result["preflight"] = dependency_preflight(vars(args))
        elif args.command == "models":
            from .models import checkpoint, model_sha

            result = dict(
                path=str(checkpoint(args.path, prediction=args.prediction)),
                prediction=args.prediction,
                sha256=model_sha(args.prediction),
            )
        elif args.command in ("run", "plan"):
            from .workflow import run, plan, stage_path
            from .config import field_defaults, validate_config
            from .export_settings import tifxyz_request, pop_tifxyz_options, output_frame_overrides
            from .cli_settings import merge_explicit, read_settings
            from .util import digest

            config = field_defaults(vars(args).copy())
            command = config.pop("command")
            until = config.pop("until")
            from .input_settings import import_requests, IMPORT_OPTIONS

            declarations = import_requests(args)
            for key in IMPORT_OPTIONS:
                config.pop(key, None)
            config.update(declarations)
            config["device"] = resolve_device(config["device"])
            if config["flattening_method"] is None:
                from .flattening.flatboi import supported_platform

                # SLIM is Flatboi (Linux x86_64 only); elsewhere native runs default to LSCM.
                config["flattening_method"] = (
                    "slim"
                    if config["surface_output"] == "native" and supported_platform()
                    else "default"
                )
            scope = config.pop("flattening_scope", None)
            native_slim = (
                config["surface_output"] == "native" and config["flattening_method"] == "slim"
            )
            if scope == "sheet" and not native_slim:
                raise ValueError(
                    "--flattening-scope sheet requires --surface-output native and "
                    "--flattening-method slim"
                )
            if scope is None and native_slim:
                scope = "sheet"
            if scope == "sheet":
                # Recorded only for sheet, so chart-scope identities and resumes are unchanged.
                config["flattening_scope"] = "sheet"
            original = config.pop("flattening_config")
            original_flags = {
                key: config.pop(flag)
                for flag, key in (("pitch", "pitch"), ("original_memory_gib", "memory_gib"))
                if flag in config
            }
            if config["flattening_method"] == "original":
                from .flattening.original_pipeline import settings

                if any(
                    name in config
                    for name in (
                        "output_frame",
                        "output_shape_zyx",
                        "output_source_identity_sha256",
                    )
                ):
                    raise ValueError(
                        "direct TIFXYZ frame selection/shape/source pin is not an original-mapping setting"
                    )
                frame = output_frame_overrides(args)
                if frame:
                    original_flags["output_frame"] = frame
                config["original_request"] = settings(
                    merge_explicit(read_settings(original) if original else {}, original_flags)
                )
            elif original or original_flags:
                raise ValueError("--flattening-config requires --flattening-method original")
            if config.get("ct_texture") is False:
                # The mesh-only output is the TIFXYZ, so the flag implies it.
                config["export_tifxyz"] = True
            request = config.pop("tifxyz_config")
            has_tifxyz = any(name.startswith("tifxyz_") for name in config) or request is not None
            if config["surface_output"] == "tifxyz":
                config["tifxyz_request"] = tifxyz_request(args, path=request, prefix="tifxyz-")
                config["tifxyz_request_sha256"] = digest(config["tifxyz_request"])
            elif has_tifxyz:
                raise ValueError("--tifxyz settings require --surface-output tifxyz")
            elif config["flattening_method"] != "original" and any(
                name.startswith("output_") for name in config
            ):
                raise ValueError("output frame flags require original mapping or direct TIFXYZ")
            pop_tifxyz_options(config, prefix="tifxyz-")
            direct = config["surface_output"] == "tifxyz" and command == "run"
            native = (
                config["surface_output"] == "native"
                and config["flattening_method"] != "original"
                and command == "run"
            )
            validate_config(config)
            stages = stage_path(config)
            until = until or stages[-1][0]
            if until not in dict(stages) and not (
                config["surface_output"] == "native"
                and until in ("mesh", "flatten", "assemble", "render")
            ):
                raise ValueError(
                    "--until " + until + " is incompatible with the selected surface output"
                )
            config["output"] = str(Path(config["output"]).expanduser().absolute())
            if config.get("reuse_from"):
                config["reuse_from"] = str(Path(config["reuse_from"]).expanduser().absolute())
            for key in (
                "local",
                "cache",
                "model_path",
                "fibres",
                "fibres_geometry",
                "lasagna_model_path",
                "lasagna_geometry",
                "winding_model_path",
                "winding_tiles",
            ):
                if config.get(key) and not isinstance(config[key], dict):
                    config[key] = str(Path(config[key]).expanduser().resolve())
            if config.get("lasagna_input") and not isinstance(config["lasagna_input"], dict):
                from .lasagna_stream import location

                config["lasagna_input"] = location(config["lasagna_input"])
            if config.get("reuse_from"):
                config["reuse_from"] = str(Path(config["reuse_from"]).expanduser().absolute())
            if config.get("lasagna_python"):
                # Resolving the venv executable symlink would select the base interpreter.
                config["lasagna_python"] = str(
                    Path(config["lasagna_python"]).expanduser().absolute()
                )
            for key in ("cache", "reserve", "bounded"):
                value = config.pop(key + "_gib")
                if not 0 <= value <= 1e6:
                    raise ValueError("invalid storage budget")
                config[key + "_bytes"] = int(value * 2**30)
            roi = config.pop("roi")
            if roi:
                config.update(roi_lo=roi[::2], roi_hi=roi[1::2])
            validate_config(config)
            selected = resolve_source(
                config.pop("scroll"),
                config.get("source"),
                config.pop("scan"),
                cache=config.get("cache"),
                offline=config["offline"],
            )
            config["source"] = selected["source"]
            if config.get("voxel_um") is None:
                config["voxel_um"] = selected.get("voxel_um")
            if not config["source"].startswith(("http://", "https://", "s3://")):
                config["source"] = str(Path(config["source"]).expanduser().resolve())
            result = plan(config) if command == "plan" else run(config, until=until)
        elif args.command == "export-uvw":
            from .uvw_pipeline import export_existing
            from .export_settings import field_request
            from .cli_settings import field_overrides

            if field_overrides(args):
                args.resolved_field = field_request(args)
            interrupted = False

            def handle_uvw(signum, frame):
                nonlocal interrupted
                interrupted = True

            previous = {
                sig: signal.signal(sig, handle_uvw) for sig in (signal.SIGINT, signal.SIGTERM)
            }
            try:
                result = export_existing(args, stop=lambda: interrupted)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        elif args.command == "extract-range":
            from .range_surface import extract_range
            from .export_settings import range_request

            request = range_request(args)
            correction = None
            if args.correction:
                from .correction_workflow import load_correction

                correction = load_correction(
                    args.correction, request, allow_no_gain=args.allow_no_gain
                )
            result = extract_range(
                request,
                args.w_range,
                args.output,
                resume=args.resume,
                cache_bytes=args.cache_bytes,
                correction=correction,
            )
        elif args.command == "export-spiral-crossings":
            from .spiral_crossings import export as export_crossings
            from .export_settings import field_request

            if args.run:
                source = dict(run=str(Path(args.run).expanduser().resolve()))
            else:
                source = field_request(args)
                if not source:
                    raise ValueError("--run or a field descriptor is required")
            result = export_crossings(
                source,
                args.output,
                fit_voxel_um=args.fit_voxel_um,
                workers=args.workers,
                device=args.device,
                **{
                    key: getattr(args, key)
                    for key in (
                        "fit_origin_um",
                        "seed_spacing",
                        "max_ray_um",
                        "max_crossings",
                        "min_crossings",
                        "edge_trim",
                        "gap_tolerance",
                        "step_um",
                        "min_gap_um",
                        "subnode_seeds",
                        "support_mask",
                        "support_mask_voxels",
                        "retreat_tolerance",
                        "edge_margin",
                        "block_nodes",
                        "z_range",
                        "w_range",
                    )
                },
            )
        elif args.command == "extract-spiral":
            from .spiral_grid import extract_spiral
            from .export_settings import range_request

            request = range_request(args)
            for key in (
                "phase",
                "nth",
                "min_area_mm2",
                "slab",
                "turns_per_job",
                "output_voxel_um",
                "output_origin_xyz_um",
                "turns_per_sheet",
                "grid_layout",
                "z_direction_is_top_to_bottom",
                "left_handed_coordinates",
                "spiral_outward_sense",
                "surface_side",
                "hv_offset_sheets",
            ):
                if key in vars(args):
                    request[key] = vars(args)[key]
            selected = None
            if args.scroll:
                selected = resolve_source(
                    args.scroll,
                    None,
                    args.scan,
                    cache=args.cache,
                    offline=args.offline,
                )
                has_orient_or_catalog = request.get("grid_layout") == "catalog" or any(
                    k in request
                    for k in (
                        "z_direction_is_top_to_bottom",
                        "left_handed_coordinates",
                        "spiral_outward_sense",
                    )
                )
                if has_orient_or_catalog:
                    for key in ("z_direction_is_top_to_bottom", "left_handed_coordinates"):
                        if key not in request and key in selected:
                            request[key] = selected[key]
                elif (
                    request.get("h") is None
                    and "z_direction_is_top_to_bottom" in selected
                    and "left_handed_coordinates" in selected
                ):
                    from .spiral_orientation import (
                        handedness_from_sense,
                        radial_w_sign,
                        spiral_outward_sense_for,
                    )
                    from .surface_sources import FieldSource

                    sense = spiral_outward_sense_for(
                        selected["z_direction_is_top_to_bottom"],
                        selected["left_handed_coordinates"],
                    )
                    with FieldSource(request["field"], request["geometry"]) as src:
                        w_sign = radial_w_sign(src, request["umbilicus"])
                    request["h"] = handedness_from_sense(sense, w_sign)
            correction = None
            if args.correction:
                from .correction_workflow import load_correction

                correction = load_correction(
                    args.correction, request, allow_no_gain=args.allow_no_gain
                )
            splice_settings = {}
            for flag, key in (
                ("splice_erosion_cells", "erosion_cells"),
                ("splice_max_distance_um", "max_distance_um"),
                ("splice_min_quad_fraction", "min_quad_fraction"),
                ("splice_blend_cells", "blend_cells"),
            ):
                if flag in vars(args):
                    splice_settings[key] = vars(args)[flag]
            splice_frame = dict(
                voxel_um=args.splice_patches_voxel_um,
                origin_xyz_um=args.splice_patches_origin_xyz_um,
            )
            ct = None
            volume = None
            if request.get("phase") == "auto":
                from .spiral_calibration import ct_line_from_volume

                ct_source = args.source or (selected["source"] if selected is not None else None)
                if not ct_source:
                    raise ValueError("--phase auto requires --source or --scroll")
                ct_voxel_um = (
                    args.voxel_um
                    if args.voxel_um is not None
                    else (selected.get("voxel_um") if selected is not None else None)
                )
                volume = Volume(ct_source, voxel_um=ct_voxel_um, level=args.level, cache=args.cache)
                ct = ct_line_from_volume(volume, float(request["geometry"]["voxel_um"]))
            try:
                result = extract_spiral(
                    request,
                    args.turns,
                    args.output,
                    workers=args.workers,
                    turn_workers=args.turn_workers,
                    validate_hashes=not args.no_validate_all_hashes,
                    resume=args.resume,
                    keep_pieces=args.keep_pieces,
                    correction=correction,
                    splice_patches=args.splice_patches,
                    splice_settings=splice_settings or None,
                    splice_frame=splice_frame,
                    ct=ct,
                )
            finally:
                if volume is not None:
                    volume.close()
            # Per-turn details are in SPIRAL.json.
            result = {
                k: v
                for k, v in result.items()
                if k not in ("per_turn", "per_sheet", "pairs", "spliced")
            }
        elif args.command == "correct-field":
            from .export_settings import range_request
            from .correction_workflow import DEFAULTS as CORRECTION_DEFAULTS, correct_field

            if not args.fibres_afv and not args.verified_patches:
                raise ValueError("give --fibres-afv, --verified-patches, or both")
            settings = {k: vars(args)[k] for k in CORRECTION_DEFAULTS if k in vars(args)}
            fibres = (
                (args.fibres_afv, args.fibres_afv_geometry, args.fibre_family)
                if args.fibres_afv
                else None
            )
            patch_frame = dict(
                voxel_um=args.verified_patches_voxel_um,
                origin_xyz_um=args.verified_patches_origin_xyz_um,
            )
            result = correct_field(
                range_request(args),
                args.output,
                fibres=fibres,
                verified_patches=args.verified_patches,
                patch_frame=patch_frame,
                settings=settings,
            )
        elif args.command == "calibrate-spiral":
            from .export_settings import range_request
            from .spiral_calibration import DEFAULTS, calibrate_spiral, ct_line_from_volume

            request = range_request(args)
            settings = {k: vars(args)[k] for k in DEFAULTS if k in vars(args)}
            fibres = None
            if args.fibres_afv:
                fibres = (args.fibres_afv, args.fibres_afv_geometry, args.fibre_family)
            correction = None
            if args.correction:
                from .correction_workflow import load_correction

                correction = load_correction(
                    args.correction, request, allow_no_gain=args.allow_no_gain
                )
            selected = None
            if args.scroll:
                selected = resolve_source(
                    args.scroll,
                    None,
                    args.scan,
                    cache=args.cache,
                    offline=args.offline,
                )
            orient_keys = (
                "z_direction_is_top_to_bottom",
                "left_handed_coordinates",
                "spiral_outward_sense",
            )
            orientation = {}
            if selected is not None:
                for key in ("z_direction_is_top_to_bottom", "left_handed_coordinates"):
                    if key in selected:
                        orientation[key] = selected[key]
            for key in orient_keys:
                if key in request:
                    orientation[key] = request[key]
            for key in orient_keys:
                if key in vars(args):
                    orientation[key] = vars(args)[key]
            ct_source = args.source or (selected["source"] if selected is not None else None)
            ct_voxel_um = (
                args.voxel_um
                if args.voxel_um is not None
                else (selected.get("voxel_um") if selected is not None else None)
            )
            ct = None
            volume = None
            if ct_source and not args.no_ct:
                volume = Volume(ct_source, voxel_um=ct_voxel_um, level=args.level, cache=args.cache)
                ct = ct_line_from_volume(volume, float(request["geometry"]["voxel_um"]))
            try:
                result = calibrate_spiral(
                    request,
                    args.output,
                    fibres=fibres,
                    ct=ct,
                    orientation=orientation or None,
                    correction=correction,
                    settings=settings,
                    apply_estimates=args.apply_estimates,
                )
            finally:
                if volume is not None:
                    volume.close()
            result = dict(
                status="CALIBRATED",
                output=str(args.output),
                sheet_step=result["sheet_step"],
                h=result["h"]["value"],
            )
        elif args.command == "join-ranges":
            from .range_surface import join_ranges

            result = join_ranges(args.inputs, args.output)
        elif args.command == "cut-range":
            from .range_pieces import cut_range, read_columns

            result = cut_range(
                args.range,
                args.output,
                max_turns=args.max_turns,
                z_samples=args.z_samples,
                overlap_ticks=args.overlap_ticks,
                columns=read_columns(args.columns) if args.columns else None,
                resume=args.resume,
            )
            # The piece list can be long; the file has it.
            result = dict(
                {k: v for k, v in result.items() if k != "pieces"},
                pieces=len(result["pieces"]),
                pieces_with_geometry=sum(p["bundle"] is not None for p in result["pieces"]),
                pieces_file=str(Path(args.output).expanduser().absolute() / "PIECES.json"),
            )
        elif args.command == "export-sheets":
            stages = getattr(args, "stages", "all")
            if stages != "all" and args.run:
                raise ValueError("--stages requires an explicit mesh bundle or field source")
            if stages != "all" and args.flattening_method:
                raise ValueError("--stages requires --flattening-solver and --scope")
            if not args.run:
                if stages == "uv":
                    if (
                        args.source is not None
                        or args.level is not None
                        or args.voxel_um is not None
                    ):
                        raise ValueError(
                            "UV-only publication must not depend on the CT: omit --source, --level and --voxel-um"
                        )
                else:
                    if not args.source:
                        raise ValueError("--source is required without --run")
                    if args.level is None:
                        args.level = 0
            from .flattening.native_export import available as native_route

            if args.run:
                from .flattening.run_sheet_export import export_run as export_existing
            elif args.flattening_method:
                if args.flattening_solver is not None or args.scope is not None:
                    raise ValueError(
                        "--flattening-method cannot combine with --flattening-solver/--scope"
                    )
                if args.flattening_method == "patches":
                    from .flattening.patches import export_existing
                else:
                    from .flattening.original_pipeline import export_existing
            elif (
                stages == "all"
                and args.flattening_solver is None
                and args.scope is None
                and native_route()
            ):
                # Default: every level through the scroll render-ct sheet route.
                from .flattening.native_export import export_existing
            else:
                # Experimental matrix lane (also the default where Flatboi cannot run).
                from .flattening.selection import DEFAULT_SCOPE, default_solver

                args.flattening_solver = args.flattening_solver or default_solver()
                args.scope = args.scope or DEFAULT_SCOPE
                from .flattening.matrix_pipeline import export_existing
            from .flattening import native_export as _native

            if args.turn_prep_workers is not None and (
                not args.turn_pipeline or args.turn_prep_workers < 1
            ):
                raise ValueError(
                    "--turn-prep-workers needs --turn-pipeline and a positive worker count"
                )
            if args.turn_pipeline or args.turn_timings:
                from .spiral_sheets import spiral_root

                if (
                    export_existing is not _native.export_existing
                    or not args.mesh_bundle
                    or spiral_root(Path(args.mesh_bundle).expanduser()) is None
                ):
                    raise ValueError(
                        "--turn-pipeline/--turn-timings require a native extract-spiral export"
                    )
            if (
                export_existing is not _native.export_existing
                and not args.run
                and (args.surface_time_limit is not None or args.extra_surface_seconds is not None)
            ):
                raise ValueError(
                    "--surface-time-limit/--extra-surface-seconds belong to the default "
                    "render-ct route; omit --flattening-solver/--scope/--flattening-method"
                )
            from .export_settings import field_request, flattening_request
            from .cli_settings import field_overrides

            if (args.run or args.mesh_bundle) and field_overrides(args):
                raise ValueError("saved run/mesh sources cannot combine with field overrides")
            args.resolved_field = field_request(args)
            if not args.run:
                args.resolved_flattening = flattening_request(args)
                if (args.resolved_field is None) == (args.mesh_bundle is None):
                    raise ValueError("exactly one field or mesh source required")
                if args.resolved_field is not None:
                    from .surface_sources import FieldSource

                    with FieldSource(
                        args.resolved_field["field"], args.resolved_field["geometry"]
                    ) as source:
                        source.validate(hashes=True)
            result = export_existing(args)
        elif args.command in ("tifxyz", "verify-tifxyz"):
            from .tifxyz import _path, export_field, verify_export
            from .config import tifxyz_settings
            from .export_settings import tifxyz_request

            direct = True
            out = _path(Path(args.output).expanduser())
            interrupted = False

            def handle(signum, frame):
                nonlocal interrupted
                interrupted = True

            previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
            stop = lambda: interrupted or (out / "STOP").exists()
            try:
                if args.command == "verify-tifxyz":
                    result = verify_export(out, stop=stop)
                    if result.get("status") not in (
                        "TIFXYZ_VERIFIED",
                        "TIFXYZ_PARTIAL_VERIFIED",
                        "PAUSED",
                        "BLOCKED",
                        "FAILED",
                    ):
                        raise ValueError("unexpected tifxyz verification result")
                else:
                    source = _path(Path(args.field_run).expanduser())
                    if out == source or source in out.parents:
                        raise ValueError(
                            "standalone output must be outside the read-only field run"
                        )
                    request = tifxyz_request(args)
                    settings = tifxyz_settings(out, request, resume=args.resume)
                    result = export_field(source, out, settings, resume=args.resume, stop=stop)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
            result = dict(
                result,
                experimental=True,
                comparison_status="UNMEASURED",
                comparison_reason="reference OOM",
            )
        elif args.command == "demo":
            from .demo import synthetic
            from .workflow import run

            output = Path(args.output).expanduser().resolve()
            if output.exists():
                raise FileExistsError("demo output already exists; use resume")
            if args.device is None:
                import torch

                args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            source = synthetic(output.with_name(output.name + "-ct.zarr"))
            config = dict(
                source=source,
                output=str(output),
                prediction=args.prediction,
                model_path=args.model_path,
                device=args.device,
                chunk=64,
                field_chunk=64,
                sweeps=1,
                seed_stride=4,
                chart_faces=1024,
                cache=str(output.with_name(output.name + "-cache")),
                reserve_bytes=0,
            )
            result = run(config)
        else:
            from .execution import parse_assignments
            from .workflow import run

            root = Path(args.run).expanduser().resolve()
            state = json.loads((root / "RUN.json").read_bytes())
            direct = (
                state["config"].get("surface_output", "atlas") == "tifxyz"
                and args.command != "status"
            )
            native = (
                state["config"].get("surface_output", "atlas") == "native"
                and state["config"].get("flattening_method") != "original"
                and args.command != "status"
            )
            if args.command == "status":
                result = state
                progress = root / "surfaces/STATUS.json"
                if progress.is_file():
                    result = dict(state, native_progress=json.loads(progress.read_bytes()))
                afv_progress = root / "fibres/STATUS.json"
                try:
                    detail = json.loads(afv_progress.read_bytes())
                    if (
                        isinstance(detail, dict)
                        and detail.get("schema") == "afv-import-progress-v1"
                    ):
                        json.dumps(detail, allow_nan=False)
                        result = dict(result, afv_progress=detail)
                except (OSError, ValueError):
                    pass  # Advisory progress must not hide the authoritative run state.
            else:
                result = run(
                    state["config"],
                    resume=True,
                    until=("fibres" if state.get("preparation_only") else None)
                    if args.command == "resume"
                    else args.command,
                    extra_surface_seconds=getattr(args, "extra_surface_seconds", 0.0),
                    field_sweeps=getattr(args, "field_sweeps", None),
                    offline=args.offline,
                    device=resolve_device(args.device) if getattr(args, "device", None) else None,
                    execution=parse_assignments(getattr(args, "set", None)) or None,
                )
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command == "doctor" and not result.get("preflight", {}).get("ready", True):
            return 1
        if args.command == "export-sheets" and result.get("route") == "native-sheet":
            from .flattening.native_export import short

            if short(result):
                # Same contract as scroll render-ct: a level paused or under its target.
                print("winding-field: WARNING " + short(result), file=sys.stderr)
                return 4
        if native:
            native_result = result.get("native_result", result)
            if result.get("status") == "PAUSED" and native_result.get("reason") in (
                "TIME_LIMIT",
                "RSS_LIMIT",
                "RSS_OBSERVATION",
                "DISK_HEADROOM",
                "SCRATCH_LIMIT",
            ):
                return 75
            return (
                2
                if result.get("status") == "PARTIAL"
                else 1
                if result.get("status") == "FAILED"
                else 0
            )
        return tifxyz_exit_code(result) if direct else 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"winding-field: {error}", file=sys.stderr)
        return 1
