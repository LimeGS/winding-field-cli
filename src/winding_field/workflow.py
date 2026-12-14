"""Single-writer, resumable end-to-end orchestration."""

import fcntl
import itertools
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import sys
import time

import numpy as np

from . import __version__
from .config import validate_config, validate_observations, field_geometry, tifxyz_settings
from .io import Volume, bounds
from .util import atomic_json, digest, file_sha

STAGES = ["prepare", "fibres", "field", "mesh", "flatten"]
RECEIPTS = ["PREPARED.json", "FIBRES.json", "FIELD.json", "MESHES.json", "FLAT.json"]


def stage_path(config):
    legacy = tuple(zip(STAGES, RECEIPTS))
    if config.get("flattening_method") == "original":
        return legacy[:4] + (("original", "ORIGINAL.json"),)
    if config.get("surface_output") == "native":
        return legacy[:3] + (("surfaces", "SURFACES.json"),)
    return (
        legacy[:3] + (("tifxyz", "tifxyz/TIFXYZ.json"),)
        if config.get("surface_output", "atlas") == "tifxyz"
        else legacy
    )


def implementation_sha():
    package = Path(__file__).parent
    files = {
        str(p.relative_to(package)): file_sha(p)
        for p in sorted(package.rglob("*"))
        if p.suffix in (".py", ".json")
    }
    dependencies = {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "numpy",
            "scipy",
            "numba",
            "dynamic-network-architectures",
            "avf-spline-generator",
            "winding-field",
        )
    }
    core = importlib.metadata.distribution("winding-field")
    files["winding-field"] = {
        name: file_sha(importlib.util.find_spec(name).origin)
        for name in sorted(core.read_text("top_level.txt").splitlines())
    }
    for name in ("avf_spline_generator", "dynamic_network_architectures"):
        root = Path(next(iter(importlib.util.find_spec(name).submodule_search_locations)))
        files[name] = {str(p.relative_to(root)): file_sha(p) for p in sorted(root.rglob("*.py"))}
    return digest(dict(files=files, dependencies=dependencies))


def snapshot_exports(root, stage):
    patterns = {
        "prepare": [
            "lasagna/**/*",
            "LASAGNA.json",
            "lasagna-source/IDENTITY.json",
            "lasagna-source/WORK.json",
            "lasagna-source/input.sqlite",
            # Streamed manifests import into lasagna-import; reuse requires its provenance.
            "lasagna-import/IDENTITY.json",
            "lasagna-import/document-*.json",
            "WINDING_SURFACE.json",
            "winding-surface-source/IDENTITY.json",
            "winding-surface-source/WORK.json",
            "winding-surface-source/winding_tiles.json",
            "winding-surface-import/IDENTITY.json",
            "coarse/IDENTITY.json",
            "coarse/COARSE.json",
            "coarse/CALIBRATION.json",
        ],
        "fibres": ["fibres/*.afv", "fibres/AFV_CUTS.json"],
        "field": [],
        "mesh": ["meshes/*.obj"],
        "flatten": ["flat/*.obj", "flat/*.png", "flat/atlas.sqlite"],
        "surfaces": [
            "surfaces/NATIVE.json",
            "surfaces/LEVELS.json",
            "surfaces/level-*/LEVEL.json",
            "surfaces/level-*/IDENTITY.json",
            "surfaces/level-*/work.sqlite",
        ],
        "tifxyz": ["tifxyz/**/*"],
        "original": [
            "original/IDENTITY.json",
            "original/ORIGINAL.json",
            "original/publications.sqlite",
            "original/level-*/**/*",
        ],
    }
    with sqlite3.connect(root / "products.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS exports (path TEXT PRIMARY KEY,stage TEXT,sha TEXT)")
        for pattern in patterns[stage]:
            for path in root.glob(pattern):
                if stage == "tifxyz" and path.name in (".lock", "STOP"):
                    continue
                if path.is_file():
                    db.execute(
                        "INSERT OR REPLACE INTO exports VALUES (?,?,?)",
                        (str(path.relative_to(root)), stage, file_sha(path)),
                    )


def open_volume(config):
    local = config.get("local")
    if not local and str(config["source"]).startswith(("http", "s3://")):
        name = str(config["source"]).rstrip("/").rsplit("/", 1)[-1]
        for base in os.environ.get("WINDING_CT_ROOTS", "./data:~/data:/data:/workspace/ct").split(
            os.pathsep
        ):
            path = Path(base).expanduser() / name
            if path.is_dir():
                local = str(path)
                break
    return Volume(
        config["source"],
        local=local,
        cache=config.get("cache"),
        cache_bytes=config.get("cache_bytes", 2 << 30),
        offline=config.get("offline", False),
        # Resume and reuse re-check every ledger-pinned chunk; cached bytes that match the
        # ledger need no S3 round trip (4,368 sequential requests took 20-35 min on 175A).
        trust_ledger=True,
        voxel_um=config.get("voxel_um"),
        level=config.get("level", 0),
        decoded_cache_bytes=(
            config.get("_import_cache_bytes", 256 << 20) // 6
            if config.get("lasagna_input")
            and not str(config["source"]).startswith(("http", "s3://"))
            else 0
        ),
        reserve_bytes=config.get("reserve_bytes", 1 << 30),
    )


def _input_chunk_axes(config, lo, hi, chunks):
    stride = config.get("stride", 1) if config.get("fibres") and config.get("lasagna_input") else 1
    return [
        range(a // c, (a + (b - a - 1) // stride * stride) // c + 1)
        if stride <= c
        else tuple(i // c for i in range(a, b, stride))
        for a, b, c in zip(lo, hi, chunks)
    ]


def plan(config, volume=None, stages=()):
    validate_config(config)
    if config.get("reuse_from") or config.get("reuse_from_sha256"):
        from .reuse import validate_reuse_request

        if not config.get("reuse_from"):
            raise ValueError("reuse requires --reuse-from")
        validate_reuse_request(Path(config["reuse_from"]), config, config.get("reuse_from_sha256"))
    from .input_settings import check_recipe_sources

    check_recipe_sources(config)
    own = volume is None
    volume = open_volume(config) if own else volume
    try:
        lo, hi = bounds(
            config.get("roi_lo", [0, 0, 0]), config.get("roi_hi", list(volume.shape)), volume.shape
        )
        stride = config.get("stride", 1)
        shape = (hi - lo - 1) // stride + 1
        if min(shape) < 2:
            raise ValueError("ROI needs at least two observation samples per axis")
        validate_observations(config, volume, shape)
        method = "external-afv" if config.get("fibres") else config.get("prediction", "classical")
        from .config import effective_surface_model

        surface_kind = effective_surface_model(config)
        halo = (
            0
            if (
                (
                    surface_kind == "winding-surface"
                    and method in ("external-afv", "winding-surface")
                )
                or (method == "external-afv" and config.get("lasagna_input"))
            )
            else 40 * stride
        )
        input_lo = np.maximum(0, lo - halo)
        input_hi = np.minimum(volume.shape, hi + halo)
        if method in ("sd2", "qual-v2"):
            core = 48 if method == "qual-v2" else 32
            start = (lo // stride) // core * core
            end = ((lo // stride + shape - 1) // core + 1) * core
            input_lo = np.maximum(0, lo % stride + start * stride - halo)
            input_hi = np.minimum(volume.shape, lo % stride + (end + 40 - 1) * stride + 1)
        chunk_count = math.prod(
            len(a) for a in _input_chunk_axes(config, input_lo, input_hi, volume.chunks)
        )
        ct_bytes = int(chunk_count) * math.prod(volume.chunks) * volume.dtype.itemsize
        observations = dict(
            shape_zyx=shape.tolist(),
            spacing_xyz=(np.asarray(volume.spacing_xyz) * stride).tolist(),
            origin_xyz=(np.asarray(volume.origin_xyz) + lo[::-1] * volume.spacing_xyz).tolist(),
            frame=digest(volume.identity),
        )
        lasagna_staging = lasagna_workspace = lasagna_import = lasagna_products = 0
        lasagna_input = None
        lasagna_grids = {}
        winding_tiles_input = None
        winding_tiles_bytes = 0
        if surface_kind == "winding-surface":
            from . import winding_surface

            if config.get("winding_tiles"):
                winding_tiles_input = winding_surface.source_identity(
                    config["winding_tiles"], volume.identity, observations
                )
                winding_tiles_bytes = math.prod(shape.tolist()) * 16
            else:
                from .surface_pipeline import local_batch

                tile_info = winding_surface.tile_plan(shape, config)
                voxel_total = sum(math.prod(t["shape_zyx"]) for t in tile_info["tiles"])
                # Stored NPZ has six float32 channels and 32 float16 embedding channels.
                winding_tiles_bytes = voxel_total * (88 if local_batch() else 24)
        elif config.get("lasagna_input"):
            from .lasagna_input import source_identity, streamed

            if streamed(config):
                from contextlib import ExitStack
                from tempfile import TemporaryDirectory
                from .lasagna_stream import LasagnaInput

                with ExitStack() as stack:
                    output = Path(config.get("output", "."))
                    root = (
                        output
                        if (output / "lasagna-import/IDENTITY.json").exists()
                        else stack.enter_context(TemporaryDirectory())
                    )
                    with LasagnaInput(volume, root, config) as reader:
                        lasagna_input = reader.identity
            else:
                if config.get("bounded_preparation") and not config.get("fibres"):
                    raise ValueError(
                        "bounded preparation cannot use calibrated physical-frame imports"
                    )
                lasagna_input = source_identity(
                    config["lasagna_input"],
                    config.get("lasagna_geometry"),
                    volume.identity,
                    observations,
                    volume.cache,
                )
            lasagna_import = math.prod(shape.tolist()) * (21 + volume.dtype.itemsize)
        elif method != "classical":
            from .lasagna import input_geometry, CHUNK

            staged = input_geometry(
                volume, dict(observations, stride=stride, roi_lo_zyx=lo.tolist())
            )
            stage_shape = np.asarray(staged["shape_zyx"])
            from .config import lasagna_downsamples

            product_shape = (
                np.asarray(volume.shape) if config.get("bounded_preparation") else stage_shape
            )
            product_origin = (
                np.asarray(volume.origin_xyz)
                if config.get("bounded_preparation")
                else np.asarray(volume.origin_xyz)
                + np.asarray(staged["source_start_zyx"])[::-1] * volume.spacing_xyz
            )
            for name, factor in lasagna_downsamples(config).items():
                reduced = (product_shape + factor - 1) // factor
                size = math.prod(((reduced + CHUNK - 1) // CHUNK * CHUNK).tolist())
                lasagna_grids[name] = dict(
                    downsample=factor,
                    shape_zyx=reduced.tolist(),
                    spacing_xyz=(np.asarray(observations["spacing_xyz"]) * factor).tolist(),
                    origin_xyz=product_origin.tolist(),
                    estimated_array_bytes=size,
                )
                lasagna_products += size
            lasagna_staging = (
                math.prod(((stage_shape + CHUNK - 1) // CHUNK * CHUNK).tolist())
                * volume.dtype.itemsize
            )
            # Upstream predict3d keeps float32 accumulators and weights on the reduced output
            # grids (cos /2, vectors /4) while it runs, then encodes them as uint8; it never
            # holds the staged volume at full resolution in float32. Measured on a 256^3
            # PHerc Paris 4 crop: peak lasagna-source 44 MB for 24 MB staged, versus 1.24 GB
            # under the former whole-volume 32 B/voxel term. Two bytes per staged voxel
            # bounds those accumulators uncompressed.
            lasagna_workspace = lasagna_staging * 2
            stage_lo = np.asarray(staged["source_start_zyx"])
            stage_hi = stage_lo + (stage_shape - 1) * stride + 1
            input_lo = np.minimum(input_lo, stage_lo)
            input_hi = np.maximum(input_hi, stage_hi)
            chunk_count = np.prod(
                (input_hi - 1) // volume.chunks - input_lo // volume.chunks + 1, dtype=np.int64
            )
            ct_bytes = int(chunk_count) * math.prod(volume.chunks) * volume.dtype.itemsize
        field = field_geometry(observations, config.get("field_spacing_um"))
        if config.get("bounded_preparation"):
            from .bounded_coarse import endpoint_grid

            field = endpoint_grid(observations, config["field_spacing_um"])
        observation_nodes = math.prod(shape.tolist())
        field_nodes = math.prod(field["shape_zyx"])
        prepare_bytes = (
            observation_nodes * 48
            + lasagna_staging
            + lasagna_workspace
            + lasagna_import
            + lasagna_products
            + winding_tiles_bytes
        )
        fibre_bytes = observation_nodes * 12
        if config.get("fibres"):
            fibre_bytes += Path(config["fibres"]).stat().st_size * 4
        spline_bytes = 0
        if method == "qual-v2":
            spline_bytes = observation_nodes * 8 + math.prod((shape // 2).tolist()) * 18
            fibre_bytes += observation_nodes * 8 + spline_bytes
        output_bytes = prepare_bytes + fibre_bytes + field_nodes * 40
        path = stage_path(config)
        terminal = path[-1][0]
        extra = {}
        if config.get("bounded_preparation"):
            output_bytes = config.get("bounded_bytes", 12 << 30)
            prepare_bytes = output_bytes // 4
            fibre_bytes = output_bytes // 2
            spline_bytes = lasagna_staging = lasagna_workspace = 0
            extra.update(
                bounded_preparation=True,
                solver_device=config.get("device", "cpu"),
                field_chunk=config.get("field_chunk", 64),
                field_halo=config.get("field_halo", 2),
                solver_dtype="float64",
                canonical_windows=dict(qual=128, qual_core=48, lasagna=64, lasagna_core=32),
                output_budget_is_cap=True,
                geometry_bytes_are_data_dependent=True,
            )
            factor = config.get("fibre_downsample", 2)
            extra["fibre_tracing"] = dict(
                downsample=factor,
                shape_zyx=(shape // factor).tolist(),
                spacing_xyz=(np.asarray(observations["spacing_xyz"]) * factor).tolist(),
                origin_xyz=(
                    np.asarray(observations["origin_xyz"])
                    + np.asarray(observations["spacing_xyz"]) * (factor - 1) / 2
                ).tolist(),
            )
        folders = (
            "maps",
            "lasagna",
            "lasagna-source",
            "winding-surface-source",
            "winding-surface-import",
            "fibres",
            "field",
            "meshes",
            "flat",
            "surfaces",
            "original",
        )
        if config.get("bounded_preparation"):
            folders = (*folders, "coarse", "pairs")
        product_reserve = config.get("reserve_bytes", 1 << 30)
        if terminal == "tifxyz":
            request = config["tifxyz_request"]
            scratch = int(request["scratch_gib"] * (1 << 30))
            reserve = int(request["reserve_disk_gib"] * (1 << 30))
            # Bounded retained work + TIFF allowance, independent of native face count.
            direct_bytes = min(
                scratch,
                36_000_000 + (256 << 20) + 256 * request["max_pixels"] * len(request["levels"]),
            )
            products = dict(
                prepare=prepare_bytes,
                fibres=fibre_bytes,
                field=field_nodes * 40,
                tifxyz=direct_bytes,
            )
            if config.get("bounded_preparation"):
                products["field"] = output_bytes - prepare_bytes - fibre_bytes
            output_bytes = sum(products.values())
            folders = (
                "maps",
                "lasagna",
                "lasagna-source",
                "winding-surface-source",
                "winding-surface-import",
                "fibres",
                "field",
                "tifxyz",
            )
            product_reserve = max(product_reserve, reserve)
            extra.update(
                stages=[name for name, _ in path],
                estimated_products_by_stage=products,
                tifxyz_scratch_bytes=scratch,
                tifxyz_reserve_disk_bytes=reserve,
                reserve_ram_bytes=2 << 30,
                experimental=True,
                comparison_status="UNMEASURED",
                comparison_reason="reference OOM",
            )
        elif terminal == "surfaces":
            extra.update(
                stages=[name for name, _ in path],
                surface_time_limit_s=config.get("surface_time_limit_s", 1800.0),
                coverage_target=config.get("coverage_target", 1.0),
                performance_target="UNMEASURED",
                optional_mesh_derived_tifxyz=config.get("export_tifxyz", False),
            )
        if config.get("bounded_preparation") and terminal == "tifxyz":
            folders = (*folders, "coarse", "pairs")
        if surface_kind == "winding-surface":
            extra["winding_tiles_input"] = winding_tiles_input
        output = Path(config["output"])
        parent = output if output.exists() else output.parent
        written = sum(
            p.stat().st_size for name in folders for p in (output / name).rglob("*") if p.is_file()
        )
        remaining = 0 if terminal in stages else max(0, output_bytes - written)
        while not parent.exists():
            parent = parent.parent
        free = shutil.disk_usage(parent).free
        reserve = config.get("reserve_bytes", 1 << 30)
        if surface_kind == "winding-surface" and free < remaining + reserve:
            # The previous tile may still occupy this disk during publication.
            from .surface_pipeline import ACTIVE

            session = ACTIVE.get()
            if session and session.upload is not None:
                session.upload.result()
                free = shutil.disk_usage(parent).free
        cache_free = shutil.disk_usage(volume.cache).free
        shared = os.stat(parent).st_dev == os.stat(volume.cache).st_dev
        fits = (
            ct_bytes <= volume.limit
            and ct_bytes + reserve < cache_free
            and remaining + product_reserve + (ct_bytes if shared else 0) < free
        )
        mode = config.get("ct_mode", "auto")
        if mode == "auto":
            mode = "download" if volume.remote and fits else "stream" if volume.remote else "local"
        if mode == "download" and not fits and volume.remote and not stages:
            raise ValueError(
                "requested CT download exceeds cache or available-space budget; increase budget or use stream"
            )
        return dict(
            source=volume.identity,
            prediction=method,
            roi_lo_zyx=lo.tolist(),
            roi_hi_zyx=hi.tolist(),
            shape_zyx=shape.tolist(),
            surface_method="winding-surface"
            if surface_kind == "winding-surface"
            else "external-lasagna"
            if lasagna_input
            else "classical"
            if method == "classical"
            else "lasagna",
            lasagna_input=lasagna_input,
            estimated_lasagna_import_bytes=lasagna_import,
            lasagna_output_grids=lasagna_grids,
            estimated_lasagna_output_bytes=0
            if config.get("bounded_preparation")
            else lasagna_products,
            observations=observations,
            field=field,
            input_lo_zyx=input_lo.tolist(),
            input_hi_zyx=input_hi.tolist(),
            ct_policy=mode,
            estimated_ct_bytes=ct_bytes,
            estimated_products_bytes=output_bytes,
            estimated_spline_dense_bytes=spline_bytes,
            estimated_lasagna_staging_bytes=lasagna_staging,
            estimated_lasagna_workspace_bytes=lasagna_workspace,
            existing_products_bytes=written,
            estimated_remaining_bytes=remaining,
            free_bytes=free,
            reserve_bytes=reserve,
            cache_free_bytes=cache_free,
            shared_filesystem=shared,
            physical_accuracy="UNVALIDATED",
            **extra,
        )
    finally:
        if own:
            volume.close()


def _validate_products(root, state, stop=None, volume=None, *, verified_fibres=None):
    from .artifacts import Tiles
    from .lasagna import validate_retained as validate_lasagna
    from .winding_surface import validate_retained as validate_winding
    from .afv import validate_retained as validate_afv

    validate_lasagna(root, state.get("config", {}), volume=volume)
    validate_winding(root, state.get("config", {}), volume=volume)
    bounded = state.get("config", {}).get("bounded_preparation", False)
    if (
        bounded
        and not state.get("config", {}).get("lasagna_input")
        and (root / "PREPARED.json").exists()
    ):
        from .bounded_pipeline import runtime_identity, checkpoint

        meta = json.loads((root / "PREPARED.json").read_bytes())
        if meta["producer_identity"]["runtime"] != runtime_identity(
            state["config"].get("lasagna_python")
        ):
            raise ValueError("bounded Lasagna runtime changed")
        checkpoint(
            state["config"].get("lasagna_model_path"),
            state["config"].get("offline", False),
            prediction="lasagna",
        )
    if state.get("config", {}).get("fibres"):
        validate_afv(root, state["config"], verified_source=verified_fibres)
    if state["stages"]:
        with sqlite3.connect(
            (root / "products.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        ) as db:
            for name, sha in db.execute("SELECT path,sha FROM exports"):
                path = root / name
                if not path.is_file() or file_sha(path) != sha:
                    raise ValueError("export product changed or missing: " + name)
    for stage, record in state["stages"].items():
        if file_sha(root / record["receipt"]) != record["sha256"]:
            raise ValueError("stage receipt changed: " + stage)
    if "prepare" in state["stages"]:
        maps = Tiles(root / ("coarse/maps" if bounded else "maps"))
        expected = json.loads((root / "PREPARED.json").read_bytes())["tiles_sha256"]
        actual = maps.identity()
        maps.close()
        if expected != actual:
            raise ValueError("prepared maps changed")
    if "fibres" in state["stages"]:
        expected = json.loads((root / "FIBRES.json").read_bytes())
        if file_sha(root / "fibres/fibres.sqlite") != expected["sha256"]:
            raise ValueError("fibres changed")
        if bounded and expected.get("method") != "external-afv":
            for name in ("raw", "candidates"):
                if file_sha(root / "fibres" / f"{name}.sqlite") != expected[f"{name}_sha256"]:
                    raise ValueError("bounded fibre inventory changed: " + name)
        if (
            "probabilities_sha256" in expected
            and file_sha(root / "fibres/probabilities.npy") != expected["probabilities_sha256"]
        ):
            raise ValueError("spline probabilities changed")
    if "field" in state["stages"]:
        from .field import open_field

        with open_field(root) as source:
            source.validate(hashes=True)
    if "mesh" in state["stages"]:
        from .surface_mesh import MeshReader

        reader = MeshReader(root / "meshes")
        reader.close()
    if "original" in state["stages"] and volume is not None:
        from .flattening.original_pipeline import verify_missing_ct

        for record in json.loads((root / "ORIGINAL.json").read_bytes())["levels"]:
            verify_missing_ct(volume, record)
    if "flatten" in state["stages"]:
        # Immutable chart payload hashes are checked by the normal stage resume.
        db = sqlite3.connect((root / "flat/atlas.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for name, sha in db.execute("SELECT name,sha FROM charts"):
                if file_sha(root / "flat" / (name + ".npz")) != sha:
                    raise ValueError("flat chart changed")
        finally:
            db.close()
    if "surfaces" in state["stages"]:
        from .native_pipeline import run_native

        native = json.loads((root / "surfaces/NATIVE.json").read_bytes())
        receipt = json.loads((root / "SURFACES.json").read_bytes())
        if digest(native) != receipt["identity_sha256"] or native["field_sha256"] != file_sha(
            root / "FIELD.json"
        ):
            raise ValueError("native publication identity changed")
        return run_native(root, state["config"], stop=stop)
    if "tifxyz" in state["stages"]:
        from .tifxyz import verify_export

        result = verify_export(root / "tifxyz", stop=stop)
        if result["status"] not in (
            "TIFXYZ_VERIFIED",
            "TIFXYZ_PARTIAL_VERIFIED",
            "PAUSED",
            "BLOCKED",
            "FAILED",
        ):
            raise ValueError("unexpected tifxyz verification result")
        if result["status"] in ("TIFXYZ_VERIFIED", "TIFXYZ_PARTIAL_VERIFIED"):
            config = state["config"]
            record = state["stages"]["tifxyz"]
            marker_sha = _tifxyz_ready(
                root / "tifxyz",
                result,
                config["tifxyz_request_sha256"],
                config["tifxyz_request"].get("coverage_policy", "strict"),
            )
            status = "READY" if result["status"] == "TIFXYZ_VERIFIED" else "PARTIAL"
            if (
                record.get(status.lower() + "_sha256") != marker_sha
                or record.get("status") != status
                or record.get("coverage_complete") is not (status == "READY")
            ):
                raise ValueError("tifxyz stage publication differs")
        return result


def _tifxyz_ready(out, result, request_sha, coverage_policy="strict"):
    """Bind child publication and quality before registering or resuming its stage."""
    from .tifxyz import FLAGS, READER, _audit_status
    from .tifxyz_field import read_metadata

    markers = [
        out / name
        for name in ("READY.json", "PARTIAL.json")
        if (out / name).exists() or (out / name).is_symlink()
    ]
    if len(markers) != 1:
        raise ValueError("tifxyz requires exactly one READY/PARTIAL publication marker")
    marker, marker_record = read_metadata(markers[0])
    status = markers[0].stem
    complete = status == "READY"
    receipt, receipt_record = read_metadata(out / "TIFXYZ.json")
    identity, _ = read_metadata(out / "EXPORT.json")
    for value in (result, marker, receipt, identity):
        if any(type(value.get(k)) is not type(v) or value.get(k) != v for k, v in FLAGS.items()):
            raise ValueError("tifxyz acceptance flags differ")
    expected_verify = "TIFXYZ_VERIFIED" if complete else "TIFXYZ_PARTIAL_VERIFIED"
    if (
        result.get("status") not in (status, expected_verify)
        or any(
            value.get("coverage_complete") is not complete for value in (result, marker, receipt)
        )
        or marker.get("status") != status
        or receipt.get("status") != status
        or marker.get("tifxyz_sha256") != receipt_record["sha256"]
        or marker.get("identity_sha256") != digest(identity)
        or receipt.get("identity_sha256") != digest(identity)
        or receipt.get("reader") != READER
        or identity.get("reader") != READER
        or identity.get("effective_settings", {}).get("request_sha256") != request_sha
    ):
        raise ValueError("tifxyz publication binding/quality differs")
    settings = identity["effective_settings"]
    policy = settings.get("coverage_policy", "strict")
    if (
        policy not in ("strict", "allow_partial")
        or policy != coverage_policy
        or (not complete and policy != "allow_partial")
    ):
        raise ValueError("tifxyz partial publication requires explicit allow_partial policy")
    levels = receipt.get("levels")
    requested = settings.get("levels")
    if (
        not isinstance(levels, list)
        or not levels
        or not isinstance(requested, list)
        or len(levels) != len(requested)
    ):
        raise ValueError("tifxyz level count differs")
    all_complete = True
    for index, item in enumerate(levels):
        if (
            not isinstance(item, dict)
            or item.get("status") not in ("READY", "PARTIAL")
            or item.get("coverage_complete") is not (item["status"] == "READY")
            or item.get("segment") != f"level-{index:04d}"
            or item.get("level") != requested[index]
        ):
            raise ValueError("tifxyz level quality/selection differs")
        verified, verified_record = read_metadata(out / item["segment"] / "VERIFIED.json")
        if (
            any(
                verified.get(k) != item[k] or type(verified.get(k)) is not type(item[k])
                for k in ("status", "coverage_complete")
            )
            or any(
                type(verified.get(k)) is not type(v) or verified.get(k) != v
                for k, v in FLAGS.items()
            )
            or item.get("manifest", {}).get("files", {}).get("VERIFIED.json", {}).get("sha256")
            != verified_record["sha256"]
        ):
            raise ValueError("tifxyz VERIFIED quality/binding differs")
        if _audit_status(verified.get("audit", {}), policy) != item["status"]:
            raise ValueError("tifxyz audit/publication quality differs")
        all_complete = all_complete and item["coverage_complete"]
    if complete != all_complete:
        raise ValueError("tifxyz aggregate coverage differs")
    return marker_record["sha256"]


def _move_device(root, state, config, device):
    """Change the saved device of a run whose field has not started (CPU prepare, GPU field).

    The device enters the field checkpoint identity, so it can change only while no field
    exists; the completed stages before the field are device independent and stay verified
    by their hashes. Bounded preparation runs inference in its stages and is refused.
    """
    import torch

    if config.get("bounded_preparation"):
        raise ValueError("device override is not available for bounded preparation runs")
    missing = [s for s in ("prepare", "fibres") if s not in state["stages"]]
    if missing:
        raise ValueError(
            "device override requires completed prepare and fibres stages; missing "
            + ", ".join(missing)
        )
    if "field" in state["stages"] or (root / "field").exists():
        raise ValueError(
            "device override is refused once the field has started: the device is part of "
            "the field checkpoint identity; use a new output with --reuse-from"
        )
    try:
        torch.empty(0, device=device)  # Fail here, before RUN.json changes, if it is unusable.
    except Exception as error:  # CPU-only torch raises AssertionError for CUDA devices.
        raise ValueError(f"device {device} is not usable on this host: {error}") from None
    state.setdefault("device_changes", []).append(
        {"from": config.get("device"), "to": device, "at": time.time()}
    )
    config = dict(config, device=device)
    state["config"] = config
    atomic_json(root / "RUN.json", state)
    print(f"[resume] device {state['device_changes'][-1]['from']} -> {device}", file=sys.stderr)
    return config


def run(
    config,
    resume=False,
    until=None,
    extra_surface_seconds=0,
    field_sweeps=None,
    offline=False,
    device=None,
    execution=None,
):
    validate_config(config)
    from .input_settings import check_recipe_sources

    check_recipe_sources(config)
    if type(offline) is not bool or offline and not resume:
        raise ValueError("offline transport override requires a resumed run")
    if device is not None and (type(device) is not str or not device or not resume):
        raise ValueError("device override requires a resumed run and a device name")
    if execution and (not isinstance(execution, dict) or not resume):
        raise ValueError("execution settings change only on a resumed run (resume --set)")
    if field_sweeps is not None and (
        type(field_sweeps) is not int or field_sweeps < 1 or not resume
    ):
        raise ValueError("field sweep target requires a resume and a positive integer")
    if config.get("flattening_method") == "original":
        from .flattening.original_pipeline import settings

        settings(config.get("original_request"))
    elif config.get("surface_output") == "native":
        from .native_pipeline import _settings

        _settings(config)
    path = stage_path(config)
    terminal = path[-1][0]
    until = until or terminal
    native_until = "render"
    if terminal == "surfaces" and until in ("mesh", "flatten", "assemble", "render"):
        native_until = until
        until = terminal
    if (
        type(extra_surface_seconds) not in (int, float)
        or not math.isfinite(extra_surface_seconds)
        or extra_surface_seconds < 0
        or extra_surface_seconds
        and (not resume or terminal != "surfaces")
    ):
        raise ValueError(
            "extra surface seconds require a native resume and a finite nonnegative allowance"
        )
    if until not in dict(path):
        raise ValueError("invalid final stage for selected surface output")
    config = dict(config)
    output = Path(config["output"]).expanduser()
    if not resume and output.is_symlink():
        raise FileExistsError("output is a symlink; use a new directory")
    root = output.resolve()
    config["output"] = str(root)
    if root.exists() and not resume:
        raise FileExistsError("output exists; use resume or a new directory")
    if resume and not (root / "RUN.json").is_file():
        raise FileNotFoundError("resume requires an existing output with RUN.json")
    root.mkdir(parents=True, exist_ok=resume)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state = json.loads((root / "RUN.json").read_bytes())
            if state["config"] != config:
                raise ValueError("run configuration changed; use a new output")
            if config.get("reuse_from") and not state.get("reuse"):
                raise ValueError("reuse admission incomplete; use a new output")
            if execution:
                from . import execution as settings

                pending = [name for name, _ in path if name not in state["stages"]]
                before = config
                config = settings.apply(state, config, execution, pending)
                if config is not before:
                    atomic_json(root / "RUN.json", state)
                    for key, change in state["execution_changes"][-1]["changes"].items():
                        print(
                            f"[resume] {key} {change['from']!r} -> {change['to']!r}",
                            file=sys.stderr,
                        )
            if device is not None and device != config.get("device"):
                config = _move_device(root, state, config, device)
            if state.get("implementation_sha256") != implementation_sha():
                if "compat" not in state:
                    raise ValueError(
                        "implementation changed; resume with the original package (v1.5.0 for pre-cutover runs) or use a new output"
                    )
                # Newer code continues the stages it computes identically (compat.py);
                # completed stages are verified by their output hashes below.
                from . import compat

                pending = [name for name, _ in path if name not in state["stages"]]
                if field_sweeps is not None and "field" not in pending:
                    pending.append("field")
                problems = compat.incompatibilities(state["compat"], pending)
                if problems:
                    raise ValueError(
                        "this version cannot continue the run ("
                        + "; ".join(problems)
                        + "); resume with the original package or use a new output"
                    )
                state.setdefault("continued_with", []).append(
                    dict(
                        version=__version__,
                        implementation_sha256=implementation_sha(),
                        stages=pending,
                        at=time.time(),
                    )
                )
            from .ct_reader import runtime_identity

            if "source" in state and state["source"].get("native_runtime") != runtime_identity():
                raise ValueError("CT native runtime changed; resume with the original runtime")
            if field_sweeps is not None:
                from .field_budget import effective_budget

                if not (root / "field/CHECKPOINT.json").is_file():
                    raise ValueError("field sweep extension requires an existing checkpoint")
                budget = effective_budget(root / "field", config.get("sweeps", 4))
                if field_sweeps < budget:
                    raise ValueError("field sweep target cannot decrease")
                published = "field" in state["stages"] or (root / "FIELD.json").exists()
                if published and config.get("bounded_preparation"):
                    # Bounded publication is gated on global verification.
                    raise ValueError("cannot extend a published bounded field")
                if published and field_sweeps > budget:
                    stages = [name for name, _ in path]
                    later = [
                        name
                        for name in stages[stages.index("field") + 1 :]
                        if name in state["stages"]
                    ]
                    if later:
                        raise ValueError(
                            "field has later stages (" + ", ".join(later) + "); use a new output"
                        )
                    # Reopen the ordinary field stage; field.solve archives the published
                    # FIELD.json and continues the checkpoint from its last sweep.
                    state["stages"].pop("field", None)
                    state.setdefault("field_extensions", []).append(
                        dict(from_sweeps=budget, to_sweeps=field_sweeps, at=time.time())
                    )
                    atomic_json(root / "RUN.json", state)
            (root / "STOP").unlink(missing_ok=True)
        else:
            state = dict(
                schema="winding-field-run-v1",
                version=__version__,
                config=config,
                stages={},
                preparation_only=bool(
                    config.get("bounded_preparation") and config.get("fibres") and until == "fibres"
                ),
                status="STARTING",
                physical_acceptance=False,
                created=time.time(),
            )
            if terminal == "tifxyz":
                state.update(
                    experimental=True,
                    comparison_status="UNMEASURED",
                    comparison_reason="reference OOM",
                    native_face_identity=False,
                    native_topology_equivalence="UNMEASURED",
                )
            atomic_json(root / "RUN.json", state)
        if offline:
            config = dict(config, offline=True)
        interrupted = False

        def handle(signum, frame):
            nonlocal interrupted
            interrupted = True

        previous = {sig: signal.signal(sig, handle) for sig in (signal.SIGINT, signal.SIGTERM)}
        stop = lambda: interrupted or (root / "STOP").exists()

        def unfinished(result):
            if result.get("status") not in ("PAUSED", "BLOCKED", "FAILED"):
                raise ValueError("unexpected tifxyz worker result")
            state.update(status=result["status"], tifxyz_result=result, updated=time.time())
            atomic_json(root / "RUN.json", state)
            return state

        volume = None
        fibres_input = None
        try:
            if not resume:
                from . import compat

                state["implementation_sha256"] = implementation_sha()
                state["compat"] = compat.record()
            import torch
            from .predict import prepare
            from .fibres import trace
            from .field import solve
            from .meshes import mesh
            from .flattening.legacy_charts import flatten
            from .exports import export_lasagna, export_afv

            torch.set_num_threads(config.get("threads", min(4, os.cpu_count() or 1)))
            volume = open_volume(config)
            if "source" in state and state["source"] != volume.identity:
                raise ValueError("source metadata changed")
            state["source"] = volume.identity
            if config.get("fibres"):
                from .afv import source_identity

                fibres_input = source_identity(
                    config["fibres"], config.get("fibres_geometry"), volume.identity
                )
                if "fibres_input" in state and state["fibres_input"] != fibres_input:
                    raise ValueError("external AFV input identity changed")
                state["fibres_input"] = fibres_input
            if not resume and config.get("reuse_from"):
                from .reuse import reuse_stages

                try:
                    reused = reuse_stages(
                        Path(config["reuse_from"]),
                        root,
                        config,
                        volume,
                        config.get("reuse_from_sha256"),
                        stop,
                    )
                except InterruptedError:
                    state["status"] = "PAUSED"
                    atomic_json(root / "RUN.json", state)
                    return state
                state.update(reused)
                atomic_json(root / "RUN.json", state)
                print("[prepare/fibres] reused verified stages", file=sys.stderr, flush=True)
            else:
                volume.bind_ledger(
                    root / "source.sqlite",
                    quota_bytes=config.get("bounded_bytes", 12 << 30) // 64
                    if config.get("bounded_preparation") and config.get("fibres")
                    else None,
                )
            if resume:
                volume.validate_used()
                result = _validate_products(
                    root, dict(state, config=config), stop, volume, verified_fibres=fibres_input
                )
                if result is not None:
                    if terminal == "surfaces":
                        state["native_result"] = result
                        if result["status"] not in ("COMPLETE", "PARTIAL"):
                            state.update(status=result["status"], updated=time.time())
                            atomic_json(root / "RUN.json", state)
                            return state
                    else:
                        if result["status"] not in ("TIFXYZ_VERIFIED", "TIFXYZ_PARTIAL_VERIFIED"):
                            return unfinished(result)
                        state["tifxyz_result"] = result
            estimate = plan(config, volume, state["stages"])
            state["plan"] = estimate
            from .config import effective_surface_model

            surface_kind = effective_surface_model(config)
            if (
                not resume
                and surface_kind == "lasagna"
                and not config.get("lasagna_input")
                and (config.get("fibres") or config.get("prediction", "classical") != "classical")
            ):
                from . import lasagna

                lasagna.runtime_identity(config.get("lasagna_python"))
                lasagna.checkpoint(
                    config.get("lasagna_model_path"),
                    config.get("offline", False),
                    prediction="lasagna",
                )
            if not resume and surface_kind == "winding-surface" and not config.get("winding_tiles"):
                from . import models

                models.checkpoint(
                    config.get("winding_model_path"),
                    config.get("offline", False),
                    prediction="winding-surface",
                )
            if estimate["lasagna_input"]:
                if "lasagna_input" in state and state["lasagna_input"] != estimate["lasagna_input"]:
                    raise ValueError("external Lasagna input identity changed")
                state["lasagna_input"] = estimate["lasagna_input"]
            if estimate.get("winding_tiles_input"):
                if (
                    "winding_tiles_input" in state
                    and state["winding_tiles_input"] != estimate["winding_tiles_input"]
                ):
                    raise ValueError("external winding tiles input identity changed")
                state["winding_tiles_input"] = estimate["winding_tiles_input"]
            reserve = max(estimate["reserve_bytes"], estimate.get("tifxyz_reserve_disk_bytes", 0))
            # The estimate assumes uncompressed products; a measured ratio may scale it.
            required = int(
                estimate["estimated_remaining_bytes"] * config.get("disk_estimate_fraction", 1.0)
            )
            if terminal not in state["stages"] and estimate["free_bytes"] < required + reserve:
                if terminal == "tifxyz":
                    return unfinished(
                        dict(
                            status="BLOCKED",
                            reasons=[
                                dict(code="DISK_HEADROOM", detail="planned products and reserve")
                            ],
                        )
                    )
                raise OSError(
                    "insufficient disk space for products and reserve; choose explicit stride/ROI or another disk"
                )
            if estimate["ct_policy"] == "download" and not state["stages"]:
                low = np.array(estimate["input_lo_zyx"])
                high = np.array(estimate["input_hi_zyx"])
                chunks = np.array(volume.chunks)
                for key in itertools.product(*_input_chunk_axes(config, low, high, chunks)):
                    a = np.array(key) * chunks
                    b = np.minimum(a + chunks, volume.shape)
                    volume.read(a, b)
                    if stop():
                        state["status"] = "PAUSED"
                        atomic_json(root / "RUN.json", state)
                        return state
            for stage, receipt in path:
                if stage not in state["stages"]:
                    state.update(status="RUNNING", active_stage=stage, updated=time.time())
                    atomic_json(root / "RUN.json", state)
                    print(f"[{stage}] started", file=sys.stderr, flush=True)
                    started = time.monotonic()
                    if stage == "prepare":
                        if config.get("bounded_preparation"):
                            from .bounded_pipeline import prepare as bounded_prepare

                            result = bounded_prepare(volume, root, config, stop)
                        else:
                            imported = estimate["lasagna_input"]
                            verified = imported if imported and "path" in imported else None
                            imported_winding = estimate.get("winding_tiles_input")
                            verified_winding = (
                                imported_winding
                                if imported_winding and "manifest_path" in imported_winding
                                else None
                            )
                            result = prepare(
                                volume,
                                root,
                                config,
                                stop,
                                verified_lasagna=verified,
                                verified_winding=verified_winding,
                            )
                        if result["status"] == "PREPARED" and not config.get("bounded_preparation"):
                            if (
                                export_lasagna(
                                    root,
                                    stop,
                                    workers=config.get("import_workers", 1),
                                    reserve_bytes=config.get("reserve_bytes", 0),
                                )
                                is None
                            ):
                                result = dict(status="PAUSED")
                    elif stage == "fibres":
                        if config.get("bounded_preparation"):
                            from .bounded_pipeline import fibres as bounded_fibres

                            result = bounded_fibres(volume, root, config, stop)
                        else:
                            result = trace(root, config, stop, verified_source=fibres_input)
                        if result["status"] == "FIBRES_READY":
                            sha = export_afv(
                                root,
                                stop,
                                quota_bytes=config.get("bounded_bytes", 12 << 30) // 8
                                if config.get("bounded_preparation")
                                else None,
                            )
                            if sha is None:
                                result = dict(status="PAUSED")
                            else:
                                result["afv_sha256"] = sha
                                atomic_json(root / receipt, result)
                    elif stage == "field":
                        result = solve(
                            root,
                            config,
                            stop,
                            **({"sweep_target": field_sweeps} if field_sweeps is not None else {}),
                        )
                    elif stage == "mesh":
                        result = mesh(root, config, stop)
                    elif stage == "original":
                        from .flattening.original_pipeline import run_original

                        result = run_original(root, config, volume, stop)
                    elif stage == "tifxyz":
                        from .tifxyz import export_field

                        out = root / "tifxyz"
                        continuing = out.exists()
                        settings = tifxyz_settings(out, config["tifxyz_request"], resume=continuing)
                        result = export_field(root, out, settings, resume=continuing, stop=stop)
                        if result.get("status") not in ("READY", "PARTIAL"):
                            return unfinished(result)
                        marker_sha = _tifxyz_ready(
                            out,
                            result,
                            config["tifxyz_request_sha256"],
                            config["tifxyz_request"].get("coverage_policy", "strict"),
                        )
                        state["tifxyz_result"] = result
                    elif stage == "surfaces":
                        from .native_pipeline import run_native

                        result = run_native(
                            root, config, stop, native_until, extra_seconds=extra_surface_seconds
                        )
                        state["native_result"] = result
                        if result.get("status") not in ("COMPLETE", "PARTIAL"):
                            state.update(status=result.get("status", "FAILED"), updated=time.time())
                            atomic_json(root / "RUN.json", state)
                            return state
                    else:
                        result = flatten(
                            root, config, volume if config.get("previews", True) else None, stop
                        )
                    if result["status"] == "PAUSED":
                        state["status"] = "PAUSED"
                        atomic_json(root / "RUN.json", state)
                        return state
                    snapshot_exports(root, stage)
                    state["stages"][stage] = dict(
                        receipt=receipt,
                        sha256=file_sha(root / receipt),
                        seconds=time.monotonic() - started,
                    )
                    if stage == "tifxyz":
                        state["stages"][stage].update(
                            status=result["status"],
                            coverage_complete=result["coverage_complete"],
                            **{result["status"].lower() + "_sha256": marker_sha},
                        )
                    state["io"] = volume.stats()
                    atomic_json(root / "RUN.json", state)
                    print(
                        f"[{stage}] ready ({state['stages'][stage]['seconds']:.2f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
                if stage == until:
                    break
            check_recipe_sources(config)
            if config.get("fibres") and fibres_input != source_identity(
                config["fibres"], config.get("fibres_geometry"), volume.identity
            ):
                raise ValueError("external AFV input changed during run")
            if config.get("winding_tiles"):
                from . import winding_surface

                if winding_surface.source_identity(
                    config["winding_tiles"], volume.identity, estimate["observations"]
                ) != estimate.get("winding_tiles_input"):
                    raise ValueError("external winding tiles changed during run")
            state.update(
                status="COMPLETE" if terminal in state["stages"] else "PAUSED",
                updated=time.time(),
                io=volume.stats(),
            )
            if terminal == "tifxyz" and terminal in state["stages"]:
                state["coverage_complete"] = state["stages"][terminal]["coverage_complete"]
                if not state["coverage_complete"]:
                    state["status"] = "PARTIAL"
            if terminal == "surfaces" and terminal in state["stages"]:
                state["status"] = json.loads((root / "SURFACES.json").read_bytes())["status"]
            atomic_json(root / "RUN.json", state)
            if state["status"] == "COMPLETE" and terminal == "flatten":
                from .demo import gallery

                gallery(root)
            return state
        except Exception as error:
            state.update(status="FAILED", error=str(error), updated=time.time())
            atomic_json(root / "RUN.json", state)
            raise
        finally:
            if volume is not None:
                volume.close()
            if (
                config.get("bounded_preparation")
                and config.get("fibres")
                and not state.get("reuse")
                and state.get("status") in ("PAUSED", "COMPLETE")
                and set(state.get("stages", {})) == {"prepare", "fibres"}
            ):
                from .reuse import seal_prepared_asset

                state["prepared_asset_sha256"] = seal_prepared_asset(root)
                atomic_json(root / "RUN.json", state)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
