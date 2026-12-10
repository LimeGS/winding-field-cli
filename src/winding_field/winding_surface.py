"""In-process winding_surface_model inference, external tile import, Z2 sync and observations."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import shutil
import threading

import numpy as np

from winding_surface_observations import (
    WindingTile,
    _assemble_blended_fields,
    annotate_fibre_breaks,
    compile_winding_model_constraints,
    compute_overlap_coupling,
    load_tile_arrays,
    load_winding_tiles_manifest,
    orient_tile_normals_to_phase,
    synchronize_tile_signs,
    tile_feather_weights,
)
from .models import WINDING_SURFACE_MODEL_SHA, WindingSurfaceEncoder, checkpoint
from .util import atomic_json, file_sha

DEFAULT_TILE_SIZE = 192
DEFAULT_TILE_STRIDE = 128
SURFACE_THRESHOLD = 0.2
RECIPE_VERSION = "atlas-winding-192-z2-sync-v1"

_TILE_CACHE: OrderedDict[tuple[str, str], tuple[list[WindingTile], np.ndarray, dict]] = (
    OrderedDict()
)
_SYNCED_CACHE: OrderedDict[tuple[str, str], list[WindingTile]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


def tile_settings(config):
    size = int(config.get("winding_tile_size", DEFAULT_TILE_SIZE))
    if size < 16 or size > 512:
        raise ValueError("winding_tile_size must be an integer in 16..512")
    default_stride = min(DEFAULT_TILE_STRIDE, max(8, size - max(8, size // 3)))
    stride = int(config.get("winding_tile_stride", default_stride))
    if stride < 8 or stride >= size:
        raise ValueError("winding_tile_stride must be an integer in 8..(winding_tile_size - 1)")
    return size, stride


def _axis_windows(length, size, stride):
    if length <= size:
        return [(0, int(length))]
    starts = list(range(0, length - size + 1, stride))
    last = length - size
    if starts[-1] != last:
        starts.append(last)
    return [(int(s), int(s + size)) for s in starts]


def tile_plan(shape_zyx, config):
    size, stride = tile_settings(config)
    axes = [_axis_windows(int(n), size, stride) for n in shape_zyx]
    tiles = []
    for iz, (z0, z1) in enumerate(axes[0]):
        for iy, (y0, y1) in enumerate(axes[1]):
            for ix, (x0, x1) in enumerate(axes[2]):
                tiles.append(
                    dict(
                        id=f"z{iz:03d}_y{iy:03d}_x{ix:03d}",
                        lo_zyx=[z0, y0, x0],
                        hi_zyx=[z1, y1, x1],
                        shape_zyx=[z1 - z0, y1 - y0, x1 - x0],
                    )
                )
    return dict(tile_size=size, tile_stride=stride, tiles=tiles)


def source_identity(manifest_path, volume_identity, observations):
    manifest = load_winding_tiles_manifest(
        {"path": str(Path(manifest_path).expanduser().resolve())}
    )
    lo = np.asarray(observations["origin_xyz"], dtype=np.float64)
    spacing = np.asarray(observations["spacing_xyz"], dtype=np.float64)
    shape = np.asarray(observations["shape_zyx"], dtype=np.int64)
    hi = lo + (shape[::-1].astype(np.float64) - 1.0) * spacing
    cov_lo = np.full(3, np.inf, dtype=np.float64)
    cov_hi = np.full(3, -np.inf, dtype=np.float64)
    for entry in manifest["tiles"]:
        t_lo = np.asarray(entry["origin_xyz"], dtype=np.float64)
        t_hi = t_lo + (np.asarray(entry["shape_zyx"][::-1], dtype=np.float64) - 1.0) * np.asarray(
            entry["spacing_xyz"], dtype=np.float64
        )
        cov_lo = np.minimum(cov_lo, t_lo)
        cov_hi = np.maximum(cov_hi, t_hi)
    if (cov_lo > lo + 1e-6).any() or (cov_hi < hi - 1e-6).any():
        raise ValueError("winding tiles do not cover requested ROI bounding box")
    return dict(
        manifest_path=manifest["manifest_path"],
        manifest_sha256=manifest["manifest_sha256"],
        frame=manifest["frame"],
        spacing_xyz=manifest["spacing_xyz"],
        voxel_um=manifest["voxel_um"],
        tile_hashes={t["id"]: t["sha256"] for t in manifest["tiles"]},
        ct_frame=observations["frame"],
        ct_source=volume_identity,
    )


def _write_npz_tile(path: Path, arrays: dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return file_sha(path)


def _anchor_component_signs(tiles: list[WindingTile], signs: np.ndarray, couplings: dict):
    m = len(tiles)
    neighbors = [[] for _ in range(m)]
    for i, j in couplings:
        neighbors[i].append(j)
        neighbors[j].append(i)
    visited = [False] * m
    components = []
    for root in range(m):
        if visited[root]:
            continue
        comp = []
        queue = [root]
        visited[root] = True
        while queue:
            u = queue.pop(0)
            comp.append(u)
            for v in sorted(neighbors[u]):
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        components.append(sorted(comp))

    matrix = np.zeros((3, 3), dtype=np.float64)
    centre = np.zeros(3, dtype=np.float64)
    weight_sum = 0.0
    for tile in tiles:
        mask = tile.surface_prob >= SURFACE_THRESHOLD
        if not mask.any():
            continue
        w = (tile.feather * tile.surface_prob)[mask].astype(np.float64)
        n = tile.normal_xyz[mask].astype(np.float64)
        matrix += (n * w[:, None]).T @ n
        coords_zyx = np.argwhere(mask)
        pts = tile.origin_xyz + coords_zyx[:, ::-1].astype(np.float64) * tile.spacing_xyz
        centre += np.sum(pts * w[:, None], axis=0)
        weight_sum += float(np.sum(w))

    if weight_sum <= 0.0:
        return signs.copy(), "component_first_tile"

    eigenvalues, vectors = np.linalg.eigh(matrix)
    trace = max(float(eigenvalues.sum()), 1e-12)
    concentration = float(eigenvalues[-1] / trace)
    centre_xyz = centre / weight_sum
    out = signs.copy()
    if concentration > 0.65:
        axis = vectors[:, -1].copy()
        if axis[int(np.argmax(np.abs(axis)))] < 0.0:
            axis = -axis
        for comp in components:
            flux = 0.0
            for idx in comp:
                t = tiles[idx]
                w = t.feather.astype(np.float64) * t.surface_prob.astype(np.float64)
                dot = np.sum(t.normal_xyz.astype(np.float64) * axis, axis=-1)
                flux += float(out[idx]) * float(np.sum(w * dot))
            if flux < 0.0:
                out[comp] = -out[comp]
        return out, "planar_axis_majority_flux"

    for comp in components:
        flux = 0.0
        for idx in comp:
            t = tiles[idx]
            y, x = (
                t.origin_xyz[1] + np.arange(t.shape_zyx[1], dtype=np.float64) * t.spacing_xyz[1],
                t.origin_xyz[0] + np.arange(t.shape_zyx[2], dtype=np.float64) * t.spacing_xyz[0],
            )
            dx = x[None, None, :] - centre_xyz[0]
            dy = y[None, :, None] - centre_xyz[1]
            r_xy = np.hypot(dx, dy)
            ux = np.divide(dx, np.maximum(r_xy, 1e-12), out=np.zeros_like(r_xy), where=r_xy > 1e-8)
            uy = np.divide(dy, np.maximum(r_xy, 1e-12), out=np.zeros_like(r_xy), where=r_xy > 1e-8)
            n = t.normal_xyz.astype(np.float64)
            w = t.feather.astype(np.float64) * t.surface_prob.astype(np.float64)
            flux += float(out[idx]) * float(np.sum(w * (n[..., 0] * ux + n[..., 1] * uy)))
        if flux < 0.0:
            out[comp] = -out[comp]
    return out, "centroid_majority_radial_flux"


def _synchronize_tiles(tiles: list[WindingTile]):
    couplings = {
        (i, j): val
        for i in range(len(tiles))
        for j in range(i + 1, len(tiles))
        if (val := compute_overlap_coupling(tiles[i], tiles[j])) != 0.0
    }
    signs, audit = synchronize_tile_signs(tiles, mode="tile_sync", pairwise_couplings=couplings)
    anchored, authority = _anchor_component_signs(tiles, signs, couplings)
    audit = dict(
        audit,
        global_gauge_authority=authority,
        tile_signs={tiles[idx].tile_id: int(anchored[idx]) for idx in range(len(tiles))},
    )
    return anchored, audit


def _prepare_inferred(volume, run: Path, config: dict, geometry: dict, stop=None):
    root = run / "winding-surface-source"
    root.mkdir(parents=True, exist_ok=True)
    plan_info = tile_plan(geometry["shape_zyx"], config)
    ckpt_path = checkpoint(
        config.get("winding_model_path"),
        config.get("offline", False),
        prediction="winding-surface",
    )
    identity = dict(
        mode="inferred",
        source=volume.identity,
        geometry=geometry,
        model_sha256=WINDING_SURFACE_MODEL_SHA,
        tile_size=plan_info["tile_size"],
        tile_stride=plan_info["tile_stride"],
        recipe=RECIPE_VERSION,
        invalid_value=config.get("invalid_value"),
    )
    id_path = root / "IDENTITY.json"
    if id_path.exists():
        if json.loads(id_path.read_bytes()) != identity:
            raise ValueError("winding-surface inference identity changed; use a new output")
    else:
        atomic_json(id_path, identity)

    work_path = root / "WORK.json"
    work = json.loads(work_path.read_bytes()) if work_path.exists() else {}
    tiles_dir = root / "tiles"
    tiles_dir.mkdir(exist_ok=True)

    lo_roi = np.asarray(geometry["roi_lo_zyx"], dtype=np.int64)
    stride = int(geometry["stride"])
    spacing = np.asarray(geometry["spacing_xyz"], dtype=np.float64)
    origin = np.asarray(geometry["origin_xyz"], dtype=np.float64)
    invalid = config.get("invalid_value")
    reserve = int(config.get("reserve_bytes", 0))

    encoder = None
    manifest_tiles = []
    for entry in plan_info["tiles"]:
        tid = entry["id"]
        tile_file = tiles_dir / f"{tid}.npz"
        rel = f"tiles/{tid}.npz"
        t_lo = np.asarray(entry["lo_zyx"], dtype=np.int64)
        t_hi = np.asarray(entry["hi_zyx"], dtype=np.int64)
        indices = [lo_roi[i] + np.arange(t_lo[i], t_hi[i]) * stride for i in range(3)]
        ct = volume.sample(indices)
        ct_sha = hashlib.sha256(np.ascontiguousarray(ct).tobytes()).hexdigest()
        t_origin = (origin + t_lo[::-1].astype(np.float64) * spacing).tolist()
        t_shape = list(entry["shape_zyx"])
        recorded = work.get(tid)
        if recorded is not None:
            if (
                not tile_file.is_file()
                or file_sha(tile_file) != recorded["sha256"]
                or recorded.get("ct_sha256") != ct_sha
                or recorded.get("lo_zyx") != entry["lo_zyx"]
                or recorded.get("hi_zyx") != entry["hi_zyx"]
            ):
                raise ValueError(f"retained winding-surface tile changed or corrupt: {tid}")
            sha = recorded["sha256"]
        else:
            if stop and stop():
                return None
            if shutil.disk_usage(root).free < reserve + (64 << 20):
                raise OSError("insufficient free space for winding-surface tiles and reserve")
            if encoder is None:
                encoder = WindingSurfaceEncoder(
                    path=ckpt_path,
                    device=config.get("device", "cpu"),
                    offline=config.get("offline", False),
                )
            pred = encoder.predict(ct)
            prob = np.clip(pred["surface_prob"], 0.0, 1.0).astype(np.float32)
            if invalid is not None:
                prob = np.where(ct != invalid, prob, 0.0).astype(np.float32)
            aligned_n, _ = orient_tile_normals_to_phase(
                pred["normal_xyz"], pred["phase"], prob, spacing
            )
            feather = tile_feather_weights(ct.shape)
            sha = _write_npz_tile(
                tile_file,
                dict(
                    surface_prob=prob.astype(np.float32),
                    normal_xyz=aligned_n.astype(np.float32),
                    phase=pred["phase"].astype(np.float32),
                    embedding=pred["embedding"].astype(np.float32),
                    feather=feather.astype(np.float32),
                ),
            )
            work[tid] = dict(
                sha256=sha,
                ct_sha256=ct_sha,
                lo_zyx=entry["lo_zyx"],
                hi_zyx=entry["hi_zyx"],
            )
            atomic_json(work_path, work)
            if stop and stop():
                return None
        manifest_tiles.append(
            dict(
                id=tid,
                path=rel,
                sha256=sha,
                origin_xyz=t_origin,
                spacing_xyz=spacing.tolist(),
                shape_zyx=t_shape,
            )
        )

    manifest = dict(
        schema="winding-tiles-v1",
        frame=geometry["frame"],
        voxel_um=float(np.mean(spacing)),
        spacing_xyz=spacing.tolist(),
        checkpoint_sha256=WINDING_SURFACE_MODEL_SHA,
        model=RECIPE_VERSION,
        tiles=manifest_tiles,
    )
    manifest_path = root / "winding_tiles.json"
    atomic_json(manifest_path, manifest)
    loaded_manifest = load_winding_tiles_manifest(
        {"path": str(manifest_path)}, expected_frame=geometry["frame"]
    )
    return dict(
        mode="inferred",
        identity=identity,
        manifest_path=str(manifest_path.resolve()),
        manifest_sha256=loaded_manifest["manifest_sha256"],
        tile_hashes={t["id"]: t["sha256"] for t in loaded_manifest["tiles"]},
        tiles=[load_tile_arrays(entry) for entry in loaded_manifest["tiles"]],
        model_sha256=WINDING_SURFACE_MODEL_SHA,
    )


def _prepare_imported(volume, run: Path, config: dict, geometry: dict, verified_source=None):
    src_info = verified_source or source_identity(
        config["winding_tiles"], volume.identity, geometry
    )
    root = run / "winding-surface-import"
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(
        mode="imported",
        source=volume.identity,
        geometry=geometry,
        manifest_path=src_info["manifest_path"],
        manifest_sha256=src_info["manifest_sha256"],
        manifest_frame=src_info["frame"],
        tile_hashes=src_info["tile_hashes"],
    )
    id_path = root / "IDENTITY.json"
    if id_path.exists():
        if json.loads(id_path.read_bytes()) != identity:
            raise ValueError("imported winding tiles identity changed; use a new output")
    else:
        atomic_json(id_path, identity)
    manifest = load_winding_tiles_manifest(
        {"path": src_info["manifest_path"], "sha256": src_info["manifest_sha256"]}
    )
    return dict(
        mode="imported",
        identity=identity,
        manifest_path=manifest["manifest_path"],
        manifest_sha256=manifest["manifest_sha256"],
        tile_hashes={t["id"]: t["sha256"] for t in manifest["tiles"]},
        tiles=[load_tile_arrays(entry) for entry in manifest["tiles"]],
        model_sha256=manifest.get("checkpoint_sha256"),
    )


def prepare(volume, run, config, geometry, stop=None, *, verified_source=None):
    run = Path(run)
    receipt_path = run / "WINDING_SURFACE.json"
    if config.get("winding_tiles"):
        staged = _prepare_imported(volume, run, config, geometry, verified_source=verified_source)
    else:
        staged = _prepare_inferred(volume, run, config, geometry, stop=stop)
        if staged is None:
            return dict(status="PAUSED")

    tiles = staged["tiles"]
    signs, sync_audit = _synchronize_tiles(tiles)
    receipt = dict(
        status="READY",
        mode=staged["mode"],
        recipe=RECIPE_VERSION,
        geometry=geometry,
        manifest_path=staged["manifest_path"],
        manifest_sha256=staged["manifest_sha256"],
        model_sha256=staged["model_sha256"],
        tile_hashes=staged["tile_hashes"],
        signs=signs.astype(int).tolist(),
        sync=sync_audit,
        identity=staged["identity"],
    )
    if receipt_path.exists():
        existing = json.loads(receipt_path.read_bytes())
        if existing != receipt:
            raise ValueError("winding-surface synchronization receipt changed; use a new output")
    else:
        atomic_json(receipt_path, receipt)
    return receipt


def load_synced_tiles(run):
    run = Path(run).resolve()
    receipt_path = run / "WINDING_SURFACE.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"missing WINDING_SURFACE.json in {run}")
    receipt_sha = file_sha(receipt_path)
    key = (str(run), receipt_sha)
    with _CACHE_LOCK:
        cached = _TILE_CACHE.get(key)
        if cached is not None:
            _TILE_CACHE.move_to_end(key)
            return cached
    receipt = json.loads(receipt_path.read_bytes())
    manifest = load_winding_tiles_manifest(
        {"path": receipt["manifest_path"], "sha256": receipt["manifest_sha256"]}
    )
    if {t["id"]: t["sha256"] for t in manifest["tiles"]} != receipt["tile_hashes"]:
        raise ValueError("winding-surface tile inventory changed")
    tiles = [load_tile_arrays(entry) for entry in manifest["tiles"]]
    signs = np.asarray(receipt["signs"], dtype=np.int8)
    if signs.shape != (len(tiles),) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("invalid tile signs in WINDING_SURFACE.json")
    result = (tiles, signs, receipt)
    with _CACHE_LOCK:
        _TILE_CACHE[key] = result
        while len(_TILE_CACHE) > 4:
            _TILE_CACHE.popitem(last=False)
    return result


def synced_tile_views(run):
    run = Path(run).resolve()
    receipt_sha = file_sha(run / "WINDING_SURFACE.json")
    key = (str(run), receipt_sha)
    with _CACHE_LOCK:
        cached = _SYNCED_CACHE.get(key)
        if cached is not None:
            _SYNCED_CACHE.move_to_end(key)
            return cached
    tiles, signs, _ = load_synced_tiles(run)
    views = []
    for tile, sigma in zip(tiles, signs):
        s = float(sigma)
        views.append(
            WindingTile(
                tile_id=tile.tile_id,
                origin_xyz=tile.origin_xyz,
                spacing_xyz=tile.spacing_xyz,
                shape_zyx=tile.shape_zyx,
                surface_prob=tile.surface_prob,
                normal_xyz=(s * tile.normal_xyz).astype(np.float32),
                phase=s * tile.phase,
                embedding=tile.embedding,
                feather=tile.feather,
                grad_phi_xyz=s * tile.grad_phi_xyz,
                sha256=tile.sha256,
            )
        )
    with _CACHE_LOCK:
        _SYNCED_CACHE[key] = views
        while len(_SYNCED_CACHE) > 4:
            _SYNCED_CACHE.popitem(last=False)
    return views


def read_observations(run, geometry, start, end):
    tiles, signs, _ = load_synced_tiles(run)
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    spacing = np.asarray(geometry["spacing_xyz"], dtype=np.float64)
    box_origin = np.asarray(geometry["origin_xyz"], dtype=np.float64) + start[::-1] * spacing
    box_shape = tuple(int(v) for v in (end - start))
    target, prob, _, _ = _assemble_blended_fields(
        tiles,
        signs,
        box_origin,
        spacing,
        box_shape,
        sheet_step=1.0,
        density_scale=1.0,
    )
    magnitude = np.linalg.norm(target.astype(np.float64), axis=-1)
    support = (prob >= SURFACE_THRESHOLD) & (magnitude > 1e-7)
    normals = np.divide(
        target.astype(np.float64),
        np.maximum(magnitude[..., None], 1e-12),
        out=np.zeros(target.shape, dtype=np.float64),
        where=support[..., None],
    ).astype(np.float32)
    density = np.where(support, magnitude, 0.0).astype(np.float32)
    normals[~support] = 0.0
    return dict(
        density=density,
        normals=normals,
        support=support,
        surface_prob=prob.astype(np.float32),
        surface_phase=np.where(support, prob, 0.0).astype(np.float32),
    )


def split_polyline_on_winding_jumps(
    points_xyz,
    synced_tiles,
    *,
    afv_cut_phase_turns=0.45,
    afv_cut_min_cosine=0.25,
):
    pts = np.asarray(points_xyz, dtype=np.float64)
    if len(pts) < 2:
        return [], 0
    annotated, audit = annotate_fibre_breaks(
        [dict(fibre_id=0, points_xyz=pts)],
        synced_tiles,
        afv_cut_phase_turns=float(afv_cut_phase_turns),
        afv_cut_min_cosine=float(afv_cut_min_cosine),
    )
    breaks = np.asarray(annotated[0]["break_before"], dtype=bool)
    splits = np.flatnonzero(breaks[1:]) + 1
    bounds = [0, *map(int, splits), len(pts)]
    pieces = [np.ascontiguousarray(pts[a:b]) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 2]
    return pieces, int(audit["cuts_inserted"])


def model_constraints(run, geometry, config):
    tiles, signs, receipt = load_synced_tiles(run)
    stencil, _, audit = compile_winding_model_constraints(
        tiles,
        signs,
        geometry["origin_xyz"],
        geometry["spacing_xyz"],
        geometry["shape_zyx"],
        sheet_step=1.0,
        phase_pair_weight=float(config.get("phase_pair_weight", 1.0)),
        max_phase_span_turns=float(config.get("max_phase_span_turns", 5.5)),
        embedding_pair_weight=float(config.get("embedding_pair_weight", 0.5)),
        embedding_min_cosine=float(config.get("embedding_min_cosine", 0.85)),
    )
    audit = dict(
        audit,
        phase_pair_weight=float(config.get("phase_pair_weight", 1.0)),
        embedding_pair_weight=float(config.get("embedding_pair_weight", 0.5)),
        winding_surface_sha256=file_sha(Path(run) / "WINDING_SURFACE.json"),
        tile_count=len(tiles),
        sync_authority=receipt["sync"]["global_gauge_authority"],
    )
    return stencil, audit


def validate_retained(run, config, *, volume=None):
    run = Path(run)
    receipt_path = run / "WINDING_SURFACE.json"
    source_root = run / "winding-surface-source"
    import_root = run / "winding-surface-import"
    if not (receipt_path.exists() or source_root.exists() or import_root.exists()):
        return
    if config.get("winding_tiles"):
        if not import_root.exists():
            raise ValueError("winding-surface-import missing for configured --winding-tiles")
        identity = json.loads((import_root / "IDENTITY.json").read_bytes())
        manifest = load_winding_tiles_manifest(
            {"path": identity["manifest_path"], "sha256": identity["manifest_sha256"]}
        )
        if {t["id"]: t["sha256"] for t in manifest["tiles"]} != identity["tile_hashes"]:
            raise ValueError("imported winding tile hashes changed")
        if volume is not None and identity.get("source") != volume.identity:
            raise ValueError("winding-surface CT source changed")
    else:
        if source_root.exists():
            identity = json.loads((source_root / "IDENTITY.json").read_bytes())
            if volume is not None and identity.get("source") != volume.identity:
                raise ValueError("winding-surface CT source changed")
            if identity.get("model_sha256") != WINDING_SURFACE_MODEL_SHA:
                raise ValueError("pinned winding-surface model SHA-256 changed")
            checkpoint(
                config.get("winding_model_path"),
                config.get("offline", False),
                prediction="winding-surface",
            )
            work_path = source_root / "WORK.json"
            if work_path.exists():
                work = json.loads(work_path.read_bytes())
                for tid, rec in work.items():
                    tile_path = source_root / f"tiles/{tid}.npz"
                    if not tile_path.is_file() or file_sha(tile_path) != rec["sha256"]:
                        raise ValueError(f"retained winding-surface tile changed: {tid}")
            if receipt_path.exists():
                manifest = load_winding_tiles_manifest(
                    {
                        "path": str(source_root / "winding_tiles.json"),
                        "sha256": json.loads(receipt_path.read_bytes())["manifest_sha256"],
                    }
                )
                if {t["id"]: t["sha256"] for t in manifest["tiles"]} != json.loads(
                    receipt_path.read_bytes()
                )["tile_hashes"]:
                    raise ValueError("winding-surface tile inventory changed")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_bytes())
        load_winding_tiles_manifest(
            {"path": receipt["manifest_path"], "sha256": receipt["manifest_sha256"]}
        )
