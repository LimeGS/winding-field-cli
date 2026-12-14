"""In-process winding_surface_model inference, bounded-RAM tile store, Z2 sync and observations."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import threading

import numpy as np

from winding_surface_observations import (
    WindingTile,
    _assemble_blended_fields,
    annotate_fibre_breaks,
    compile_winding_model_constraints,
    concat_stencil_constraints,
    load_tile_arrays,
    load_winding_tiles_manifest,
    orient_tile_normals_to_phase,
    synchronize_tile_signs,
    tile_feather_weights,
)
from .models import WINDING_SURFACE_MODEL_SHA, WindingSurfaceEncoder, checkpoint
from .util import atomic_json, file_sha

from .surface_overlap import coupling
from .surface_pipeline import ACTIVE


def _windows():
    session = ACTIVE.get()
    return session.windows if session else None


def _manifest(source, **kwargs):
    cache = _windows()
    if cache:
        return cache.validate_manifest(source, **kwargs)
    return load_winding_tiles_manifest(source, **kwargs)


DEFAULT_TILE_SIZE = 192
DEFAULT_TILE_STRIDE = 128
SURFACE_THRESHOLD = 0.2
RECIPE_VERSION = "atlas-winding-192-z2-sync-v1"
DEFAULT_TILE_CACHE_BYTES = 2 << 30
_LARGE_Z2_THRESHOLD = 2048

_STORE_CACHE: OrderedDict[tuple[str, str, int], WindingTileStore] = OrderedDict()
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class _TileIdStub:
    tile_id: str


def _tile_cache_budget() -> int:
    raw = os.environ.get("WINDING_SURFACE_TILE_CACHE_BYTES")
    if raw is None:
        return DEFAULT_TILE_CACHE_BYTES
    budget = int(raw)
    if budget <= 0:
        raise ValueError("WINDING_SURFACE_TILE_CACHE_BYTES must be positive")
    return budget


def _tile_nbytes(tile: WindingTile) -> int:
    return sum(
        arr.nbytes
        for arr in (
            tile.surface_prob,
            tile.normal_xyz,
            tile.phase,
            tile.embedding,
            tile.feather,
            tile.grad_phi_xyz,
        )
        if arr is not None
    )


def _canonical_normals_last(array: np.ndarray, shape_zyx: tuple[int, int, int]) -> np.ndarray:
    if array.ndim != 4:
        raise ValueError("normal_xyz must be a 4D array")
    if array.shape[:3] == shape_zyx:
        out = array
    elif array.shape[1:] == shape_zyx:
        out = np.moveaxis(array, 0, -1)
    else:
        raise ValueError(
            f"normal_xyz shape {array.shape} does not match tile ZYX shape {shape_zyx}"
        )
    if out.shape[-1] != 3:
        raise ValueError(f"normal_xyz must have 3 channels, got {out.shape[-1]}")
    return out


def _load_tile_arrays(entry: dict, *, include_embedding: bool = True) -> WindingTile:
    if include_embedding:
        return load_tile_arrays(entry)
    path = Path(entry["path"])
    if entry.get("sha256") is not None and file_sha(path) != entry["sha256"]:
        raise ValueError(f"tile hash mismatch: {entry.get('id', path)}")
    raw_shape = list(entry["shape_zyx"])
    if len(raw_shape) != 3 or any(type(v) is not int or v < 2 for v in raw_shape):
        raise ValueError("tile shape_zyx must contain three integer dimensions >= 2")
    shape = (int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2]))
    spacing = np.asarray(entry["spacing_xyz"], dtype=np.float64)
    origin = np.asarray(entry["origin_xyz"], dtype=np.float64)
    if (
        spacing.shape != (3,)
        or not np.isfinite(spacing).all()
        or (spacing <= 0.0).any()
        or origin.shape != (3,)
        or not np.isfinite(origin).all()
    ):
        raise ValueError("invalid tile origin_xyz or spacing_xyz")
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        prob_key = (
            "surface_prob" if "surface_prob" in files else ("band_p" if "band_p" in files else None)
        )
        norm_key = (
            "normal_xyz" if "normal_xyz" in files else ("normal" if "normal" in files else None)
        )
        if prob_key is None or norm_key is None or "phase" not in files:
            raise ValueError(
                f"tile {entry.get('id', path)} missing surface_prob, normal_xyz, or phase"
            )
        prob = np.asarray(data[prob_key], dtype=np.float32)
        if prob.ndim == 4 and prob.shape[0] == 1:
            prob = prob[0]
        if prob.shape != shape:
            raise ValueError(f"tile {entry.get('id', path)} surface_prob shape mismatch")
        phase = np.asarray(data["phase"], dtype=np.float64)
        if phase.ndim == 4 and phase.shape[0] == 1:
            phase = phase[0]
        if phase.shape != shape:
            raise ValueError(f"tile {entry.get('id', path)} phase shape mismatch")
        raw_normals = _canonical_normals_last(np.asarray(data[norm_key], dtype=np.float64), shape)
    prob = np.clip(prob, 0.0, 1.0)
    aligned_n, grad_phi = orient_tile_normals_to_phase(raw_normals, phase, prob, spacing)
    return WindingTile(
        tile_id=str(entry["id"]),
        origin_xyz=origin,
        spacing_xyz=spacing,
        shape_zyx=shape,
        surface_prob=prob,
        normal_xyz=aligned_n,
        phase=phase,
        embedding=None,
        feather=tile_feather_weights(shape),
        grad_phi_xyz=grad_phi,
        sha256=entry.get("sha256"),
    )


def _orient_tile(tile: WindingTile, sigma: int) -> WindingTile:
    if int(sigma) >= 0:
        return tile
    return WindingTile(
        tile_id=tile.tile_id,
        origin_xyz=tile.origin_xyz,
        spacing_xyz=tile.spacing_xyz,
        shape_zyx=tile.shape_zyx,
        surface_prob=tile.surface_prob,
        normal_xyz=(-tile.normal_xyz).astype(np.float32),
        phase=-tile.phase,
        embedding=tile.embedding,
        feather=tile.feather,
        grad_phi_xyz=-tile.grad_phi_xyz,
        sha256=tile.sha256,
    )


class WindingTileStore:
    """Spatially-indexed, byte-budgeted LRU store over SHA-pinned winding tiles."""

    def __init__(
        self,
        entries: list[dict],
        signs: np.ndarray,
        receipt: dict,
        *,
        max_bytes: int | None = None,
    ):
        self.local = _windows()
        self.entries = list(entries)
        self.signs = np.asarray(signs, dtype=np.int8)
        self.receipt = receipt
        self.max_bytes = int(_tile_cache_budget() if max_bytes is None else max_bytes)
        if self.local:
            # Charge the decoded arrays once. Leave room for an embedding LRU.
            base = sum(math.prod(t["shape_zyx"]) * 52 for t in entries)
            self.max_bytes = max(1, self.local.budget - min(base, self.local.base_budget))
        if self.max_bytes <= 0:
            raise ValueError("tile cache max_bytes must be positive")
        if self.signs.shape != (len(self.entries),) or not np.isin(self.signs, (-1, 1)).all():
            raise ValueError("invalid tile signs array")

        n = len(self.entries)
        self.lo_xyz = np.empty((n, 3), dtype=np.float64)
        self.hi_xyz = np.empty((n, 3), dtype=np.float64)
        for idx, entry in enumerate(self.entries):
            lo = np.asarray(entry["origin_xyz"], dtype=np.float64)
            sp = np.asarray(entry["spacing_xyz"], dtype=np.float64)
            sh = np.asarray(entry["shape_zyx"][::-1], dtype=np.float64)
            self.lo_xyz[idx] = lo
            self.hi_xyz[idx] = lo + (sh - 1.0) * sp
        self.cell_size = (
            np.maximum(np.max(self.hi_xyz - self.lo_xyz, axis=0), 1e-6)
            if n
            else np.ones(3, dtype=np.float64)
        )
        self._eps = 1e-6 * float(np.min(self.cell_size))
        self._grid: dict[tuple[int, int, int], list[int]] = {}
        for idx in range(n):
            c_lo = np.floor((self.lo_xyz[idx] - self._eps) / self.cell_size).astype(np.int64)
            c_hi = np.floor((self.hi_xyz[idx] + self._eps) / self.cell_size).astype(np.int64)
            for iz in range(int(c_lo[2]), int(c_hi[2]) + 1):
                for iy in range(int(c_lo[1]), int(c_hi[1]) + 1):
                    for ix in range(int(c_lo[0]), int(c_hi[0]) + 1):
                        self._grid.setdefault((ix, iy, iz), []).append(idx)

        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[int, bool, bool], tuple[WindingTile, int]] = OrderedDict()
        self._cached_bytes = 0
        self._stats = dict(loads=0, hits=0, evictions=0, cached_bytes=0, peak_bytes=0)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats, entries=len(self._cache), max_bytes=self.max_bytes)

    def query_box(self, box_lo_xyz, box_hi_xyz) -> list[int]:
        if not len(self.entries):
            return []
        lo = np.asarray(box_lo_xyz, dtype=np.float64)
        hi = np.asarray(box_hi_xyz, dtype=np.float64)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return []
        c_lo = np.floor((lo - self._eps) / self.cell_size).astype(np.int64)
        c_hi = np.floor((hi + self._eps) / self.cell_size).astype(np.int64)
        cell_counts = np.maximum(c_hi - c_lo + 1, 0)
        if int(cell_counts[0]) * int(cell_counts[1]) * int(cell_counts[2]) > len(self.entries):
            keep = (self.hi_xyz >= lo - 1e-9).all(axis=1) & (self.lo_xyz <= hi + 1e-9).all(axis=1)
            return np.flatnonzero(keep).tolist()
        cand: set[int] = set()
        for iz in range(int(c_lo[2]), int(c_hi[2]) + 1):
            for iy in range(int(c_lo[1]), int(c_hi[1]) + 1):
                for ix in range(int(c_lo[0]), int(c_hi[0]) + 1):
                    bucket = self._grid.get((ix, iy, iz))
                    if bucket:
                        cand.update(bucket)
        if not cand:
            return []
        ordered = np.array(sorted(cand), dtype=np.intp)
        keep = (self.hi_xyz[ordered] >= lo - 1e-9).all(axis=1) & (
            self.lo_xyz[ordered] <= hi + 1e-9
        ).all(axis=1)
        return ordered[keep].tolist()

    def get_tile(
        self, idx: int, *, include_embedding: bool = True, oriented: bool = False
    ) -> WindingTile:
        idx = int(idx)
        sigma = int(self.signs[idx])
        oriented_flag = bool(oriented)
        include_emb = bool(include_embedding)
        key = (idx, include_emb, oriented_flag)
        alt_keys = [key]
        if not include_emb:
            alt_keys.append((idx, True, oriented_flag))
        if oriented_flag and sigma >= 0:
            alt_keys.append((idx, include_emb, False))
            if not include_emb:
                alt_keys.append((idx, True, False))
        elif not oriented_flag and sigma >= 0:
            alt_keys.append((idx, include_emb, True))
            if not include_emb:
                alt_keys.append((idx, True, True))

        if self.local:
            entry = self.entries[idx]
            self.local.check(entry["path"], entry["sha256"])
            if not include_emb and (not oriented_flag or sigma >= 0):
                return self.local.decoded(entry, _load_tile_arrays)
        with self._lock:
            for candidate_key in alt_keys:
                hit = self._cache.get(candidate_key)
                if hit is not None:
                    self._cache.move_to_end(candidate_key)
                    self._stats["hits"] += 1
                    return hit[0]

        if self.local:
            from .surface_cache import attach_embedding

            tile = self.local.decoded(entry, _load_tile_arrays)
            if include_emb:
                tile = attach_embedding(tile, entry["path"])
                self.local.check(entry["path"], entry["sha256"])
        else:
            tile = _load_tile_arrays(self.entries[idx], include_embedding=include_emb)
        if oriented_flag:
            tile = _orient_tile(tile, sigma)
        nbytes = _tile_nbytes(tile)

        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                self._stats["hits"] += 1
                return hit[0]
            self._stats["loads"] += 1
            while self._cache and self._cached_bytes + nbytes > self.max_bytes:
                _, (_, evicted_bytes) = self._cache.popitem(last=False)
                self._cached_bytes -= evicted_bytes
                self._stats["evictions"] += 1
            if nbytes <= self.max_bytes:
                self._cache[key] = (tile, nbytes)
                self._cached_bytes += nbytes
            self._stats["cached_bytes"] = self._cached_bytes
            self._stats["peak_bytes"] = max(self._stats["peak_bytes"], self._cached_bytes)
        return tile

    @classmethod
    def open(cls, run) -> WindingTileStore:
        return load_tile_store(run)


class SyncedTileIndex(Sequence[WindingTile]):
    """Sequence-compatible, spatially-indexed lazy view of signed winding tiles."""

    def __init__(self, store: WindingTileStore):
        self.store = store

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, index: int) -> WindingTile:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError("winding tile index out of range")
        return self.store.get_tile(index, include_embedding=True, oriented=True)

    def query_points(self, points_xyz: np.ndarray) -> list[WindingTile]:
        pts = np.asarray(points_xyz, dtype=np.float64)
        finite = np.isfinite(pts).all(axis=-1)
        if not finite.any():
            return []
        valid = pts[finite]
        idxs = self.store.query_box(valid.min(axis=0), valid.max(axis=0))
        return [self.store.get_tile(idx, include_embedding=True, oriented=True) for idx in idxs]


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


def _connected_components(n: int, couplings: dict[tuple[int, int], float]) -> list[list[int]]:
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for i, j in couplings:
        neighbors[i].append(j)
        neighbors[j].append(i)
    visited = [False] * n
    components: list[list[int]] = []
    for root in range(n):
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
    return components


def _solve_large_component_z2(
    couplings: dict[tuple[int, int], float], nodes: list[int]
) -> np.ndarray:
    """O(T + E) sparse Z2 synchronization matching synchronize_tile_signs for large components."""
    from scipy.sparse import coo_matrix

    idx_map = {node: pos for pos, node in enumerate(nodes)}
    k = len(nodes)
    if k == 1:
        return np.ones(1, dtype=np.int8)

    edges = sorted(
        (
            (i, j, j_val)
            for (i, j), j_val in couplings.items()
            if i in idx_map and j in idx_map and j_val != 0.0
        ),
        key=lambda item: (-abs(item[2]), item[0], item[1]),
    )
    parent = list(range(k))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    tree_adj: list[list[tuple[int, int]]] = [[] for _ in range(k)]
    rows, cols, vals = [], [], []
    for i, j, j_val in edges:
        a, b = idx_map[i], idx_map[j]
        rows.extend((a, b))
        cols.extend((b, a))
        vals.extend((j_val, j_val))
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            rel = 1 if j_val >= 0.0 else -1
            tree_adj[a].append((b, rel))
            tree_adj[b].append((a, rel))

    sigma_mst = np.zeros(k, dtype=np.int8)
    sigma_mst[0] = 1
    stack = [0]
    while stack:
        u = stack.pop()
        for v, rel in tree_adj[u]:
            if sigma_mst[v] == 0:
                sigma_mst[v] = np.int8(sigma_mst[u] * rel)
                stack.append(v)

    mat = coo_matrix((vals, (rows, cols)), shape=(k, k), dtype=np.float64).tocsr()
    deg = np.asarray(np.abs(mat).sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    vec = sigma_mst.astype(np.float64) / math.sqrt(k)
    for _ in range(64):
        vec = inv_sqrt * (mat @ (inv_sqrt * vec)) + vec
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-15:
            break
        vec /= norm
    sigma_spec = np.where(vec >= 0.0, 1, -1).astype(np.int8)

    def energy(sig: np.ndarray) -> float:
        s = sig.astype(np.float64)
        return float(0.5 * np.dot(s, mat @ s))

    best = sigma_mst if energy(sigma_mst) >= energy(sigma_spec) else sigma_spec
    fields = mat @ best.astype(np.float64)
    indptr, indices, data = mat.indptr, mat.indices, mat.data
    while True:
        gains = -2.0 * best.astype(np.float64) * fields
        best_pos = int(np.argmax(gains))
        if gains[best_pos] <= 1e-12:
            break
        old_val = float(best[best_pos])
        best[best_pos] = np.int8(-best[best_pos])
        delta = -2.0 * old_val
        for ptr in range(int(indptr[best_pos]), int(indptr[best_pos + 1])):
            fields[int(indices[ptr])] += float(data[ptr]) * delta
    if best[0] < 0:
        best = -best
    return best


def _anchor_component_signs_stream(
    store: WindingTileStore, signs: np.ndarray, couplings: dict[tuple[int, int], float], stop=None
) -> tuple[np.ndarray, str]:
    m = len(store)
    components = _connected_components(m, couplings)
    matrix = np.zeros((3, 3), dtype=np.float64)
    centre = np.zeros(3, dtype=np.float64)
    weight_sum = 0.0
    normal_sums = np.zeros((m, 3), dtype=np.float64)

    for idx in range(m):
        if stop and stop():
            return None
        if store.local:
            store.local.report("Anchor normals", idx, m)
        tile = store.get_tile(idx, include_embedding=False, oriented=False)
        all_w = tile.feather.astype(np.float64) * tile.surface_prob.astype(np.float64)
        normal_sums[idx] = np.einsum("zyx,zyxc->c", all_w, tile.normal_xyz.astype(np.float64))
        mask = tile.surface_prob >= SURFACE_THRESHOLD
        if not mask.any():
            continue
        w = all_w[mask]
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
            flux = sum(float(out[idx]) * float(normal_sums[idx] @ axis) for idx in comp)
            if flux < 0.0:
                out[comp] = -out[comp]
        return out, "planar_axis_majority_flux"

    anchored_count = 0
    for comp in components:
        flux = 0.0
        for idx in comp:
            if stop and stop():
                return None
            if store.local:
                store.local.report("Radial orientation", anchored_count, m)
            anchored_count += 1
            t = store.get_tile(idx, include_embedding=False, oriented=False)
            y = t.origin_xyz[1] + np.arange(t.shape_zyx[1], dtype=np.float64) * t.spacing_xyz[1]
            x = t.origin_xyz[0] + np.arange(t.shape_zyx[2], dtype=np.float64) * t.spacing_xyz[0]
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


def _synchronize_store(
    entries: list[dict], *, large_threshold: int = _LARGE_Z2_THRESHOLD, stop=None
):
    m = len(entries)
    if m == 0:
        raise ValueError("at least one winding tile is required for sign synchronization")
    store = WindingTileStore(entries, np.ones(m, dtype=np.int8), {})
    couplings: dict[tuple[int, int], float] = {}
    pairs = (
        [j for j in store.query_box(store.lo_xyz[i], store.hi_xyz[i]) if j > i] for i in range(m)
    )
    if store.local:
        pairs = list(pairs)
        total = sum(map(len, pairs))
    done = 0
    for i, neighbors in enumerate(pairs):
        if not neighbors:
            continue
        t_i = store.get_tile(i, include_embedding=False, oriented=False)
        for j in neighbors:
            if stop and stop():
                return None
            if store.local:
                store.local.report("Synchronize overlaps", done, total)
            t_j = store.get_tile(j, include_embedding=False, oriented=False)
            val = coupling(t_i, t_j)
            if val != 0.0:
                couplings[(i, j)] = float(val)
            done += 1
    if store.local:
        store.local.report("Synchronize overlaps", done, total)

    components = _connected_components(m, couplings)
    max_comp = max((len(c) for c in components), default=1)
    if max_comp <= large_threshold:
        stubs = [_TileIdStub(entry["id"]) for entry in entries]
        signs, audit = synchronize_tile_signs(stubs, mode="tile_sync", pairwise_couplings=couplings)
    else:
        signs = np.ones(m, dtype=np.int8)
        for comp in components:
            comp_signs = _solve_large_component_z2(couplings, comp)
            for node, sigma in zip(comp, comp_signs):
                signs[node] = sigma
        total_w = float(sum(abs(v) for v in couplings.values()))
        frustrated_edges = 0
        satisfied_w = 0.0
        for (i, j), val in couplings.items():
            if val * float(signs[i]) * float(signs[j]) >= 0.0:
                satisfied_w += abs(val)
            else:
                frustrated_edges += 1
        audit = dict(
            tile_count=m,
            overlap_edges=len(couplings),
            connected_components=len(components),
            total_affinity_weight=total_w,
            satisfied_affinity_weight=satisfied_w,
            frustrated_edges=int(frustrated_edges),
            frustrated_edge_fraction=float(frustrated_edges / len(couplings)) if couplings else 0.0,
            frustrated_weight_fraction=float((total_w - satisfied_w) / total_w)
            if total_w > 0.0
            else 0.0,
            global_gauge_authority="component_first_tile",
            tile_signs={entries[idx]["id"]: int(signs[idx]) for idx in range(m)},
        )

    result = _anchor_component_signs_stream(store, signs, couplings, stop)
    if result is None:
        return None
    anchored, authority = result
    audit = dict(
        audit,
        global_gauge_authority=authority,
        tile_signs={entries[idx]["id"]: int(anchored[idx]) for idx in range(m)},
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
    from .surface_pipeline import local_batch

    session = ACTIVE.get()
    batch = local_batch()
    if session:
        session.prepare(
            (
                volume.identity,
                identity["model_sha256"],
                identity["recipe"],
                identity["invalid_value"],
                config.get("device", "cpu"),
                tuple(geometry["spacing_xyz"]),
                geometry["stride"],
                batch,
            )
        )
    if batch:
        identity["local_batch_limit"] = batch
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

    cache = _windows()
    if cache:
        cache.configure(geometry["shape_zyx"], reserve)
        cache.remaining = sum(
            88 * math.prod(e["shape_zyx"]) + 65536
            for e in plan_info["tiles"]
            if e["id"] not in work
        )
        cache.report("Check windows" if work else "Inference", 0, len(plan_info["tiles"]))

    def sample(entry):
        indices = [
            lo_roi[i] + np.arange(a, b) * stride
            for i, (a, b) in enumerate(zip(entry["lo_zyx"], entry["hi_zyx"]))
        ]
        return volume.sample(indices)

    def make_encoder():
        return WindingSurfaceEncoder(
            path=ckpt_path, device=config.get("device", "cpu"), offline=config.get("offline", False)
        )

    def encode(ct, pred, spacing, feather):
        prob = np.clip(pred["surface_prob"], 0.0, 1.0).astype(np.float32)
        if invalid is not None:
            prob = np.where(ct != invalid, prob, 0.0).astype(np.float32)
        decoded = None
        if cache and pred["phase"].dtype == np.float32:
            from .surface_cache import align_prediction

            aligned_n, normals, grad = align_prediction(
                pred["normal_xyz"], pred["phase"], prob, spacing
            )
            decoded = (prob, normals, pred["phase"].astype(np.float64), feather, grad)
        else:
            aligned_n, _ = orient_tile_normals_to_phase(
                pred["normal_xyz"], pred["phase"], prob, spacing
            )
        arrays = dict(
            surface_prob=prob,
            normal_xyz=aligned_n.astype(np.float32),
            phase=pred["phase"].astype(np.float32),
            embedding=pred["embedding"].astype(np.float16),
            feather=feather,
        )
        if decoded is not None:
            arrays["_decoded"] = decoded
        return arrays

    if batch:
        from .surface_pipeline import pipeline

        if not pipeline(
            plan_info["tiles"],
            root,
            work,
            sample,
            encode,
            make_encoder,
            spacing,
            reserve,
            batch,
            stop,
            origin=lo_roi if stride == 1 else None,
        ):
            return None
    else:
        encoder = session.model if session else None
        for entry in plan_info["tiles"]:
            tid = entry["id"]
            tile_file = tiles_dir / f"{tid}.npz"
            ct = sample(entry)
            ct_sha = hashlib.sha256(np.ascontiguousarray(ct).tobytes()).hexdigest()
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
            else:
                if stop and stop():
                    return None
                if shutil.disk_usage(root).free < reserve + (64 << 20):
                    raise OSError("insufficient free space for winding-surface tiles and reserve")
                if encoder is None:
                    encoder = make_encoder()
                    if session:
                        session.model = encoder
                sha = _write_npz_tile(
                    tile_file,
                    encode(
                        ct,
                        encoder.predict(ct),
                        spacing,
                        tile_feather_weights(ct.shape).astype(np.float32),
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

    if session and session.prefetch:
        session.prefetch()
    manifest_tiles = []
    for entry in plan_info["tiles"]:
        tid = entry["id"]
        t_lo = np.asarray(entry["lo_zyx"], dtype=np.int64)
        t_origin = (origin + t_lo[::-1].astype(np.float64) * spacing).tolist()
        manifest_tiles.append(
            dict(
                id=tid,
                path=f"tiles/{tid}.npz",
                sha256=work[tid]["sha256"],
                origin_xyz=t_origin,
                spacing_xyz=spacing.tolist(),
                shape_zyx=list(entry["shape_zyx"]),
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
    if cache:
        cache.report("Verify archives", 0, len(manifest_tiles))
    loaded_manifest = _manifest({"path": str(manifest_path)}, expected_frame=geometry["frame"])
    return dict(
        mode="inferred",
        identity=identity,
        manifest_path=str(manifest_path.resolve()),
        manifest_sha256=loaded_manifest["manifest_sha256"],
        tile_hashes={t["id"]: t["sha256"] for t in loaded_manifest["tiles"]},
        manifest_tiles=loaded_manifest["tiles"],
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
        manifest_tiles=manifest["tiles"],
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

    synchronized = _synchronize_store(staged["manifest_tiles"], stop=stop)
    if synchronized is None:
        return dict(status="PAUSED")
    signs, sync_audit = synchronized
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


def load_tile_store(run) -> WindingTileStore:
    run = Path(run).resolve()
    receipt_path = run / "WINDING_SURFACE.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"missing WINDING_SURFACE.json in {run}")
    receipt_sha = file_sha(receipt_path)
    budget = _tile_cache_budget()
    key = (str(run), receipt_sha, budget)
    with _CACHE_LOCK:
        cached = _STORE_CACHE.get(key)
        if cached is not None:
            _STORE_CACHE.move_to_end(key)
            return cached
    receipt = json.loads(receipt_path.read_bytes())
    manifest = _manifest({"path": receipt["manifest_path"], "sha256": receipt["manifest_sha256"]})
    if {t["id"]: t["sha256"] for t in manifest["tiles"]} != receipt["tile_hashes"]:
        raise ValueError("winding-surface tile inventory changed")
    signs = np.asarray(receipt["signs"], dtype=np.int8)
    if signs.shape != (len(manifest["tiles"]),) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("invalid tile signs in WINDING_SURFACE.json")
    store = WindingTileStore(manifest["tiles"], signs, receipt, max_bytes=budget)
    with _CACHE_LOCK:
        _STORE_CACHE[key] = store
        while len(_STORE_CACHE) > 4:
            _STORE_CACHE.popitem(last=False)
    return store


def load_synced_tiles(run):
    store = load_tile_store(run)
    tiles = [store.get_tile(i, include_embedding=True, oriented=False) for i in range(len(store))]
    return tiles, store.signs, store.receipt


def synced_tile_views(run):
    return SyncedTileIndex(load_tile_store(run))


def _tile_is_grid_aligned(tile: WindingTile, box_origin: np.ndarray, spacing: np.ndarray) -> bool:
    if not np.allclose(tile.spacing_xyz, spacing, rtol=1e-9, atol=0.0):
        return False
    offset = (tile.origin_xyz - box_origin) / spacing
    return bool(np.all(np.abs(offset - np.rint(offset)) < 1e-6))


def _assemble_aligned_tiles(
    tiles: Sequence[WindingTile],
    signs: np.ndarray,
    box_origin: np.ndarray,
    spacing: np.ndarray,
    box_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    sum_wg = np.zeros((*box_shape, 3), dtype=np.float64)
    sum_wp = np.zeros(box_shape, dtype=np.float64)
    sum_w = np.zeros(box_shape, dtype=np.float64)
    for tile, sigma in zip(tiles, signs, strict=True):
        off_xyz = np.rint((tile.origin_xyz - box_origin) / spacing).astype(np.int64)
        off_zyx = off_xyz[::-1]
        dst_slices = []
        src_slices = []
        empty = False
        for ax in range(3):
            d_lo = max(0, int(off_zyx[ax]))
            d_hi = min(int(box_shape[ax]), int(off_zyx[ax]) + int(tile.shape_zyx[ax]))
            if d_lo >= d_hi:
                empty = True
                break
            s_lo = d_lo - int(off_zyx[ax])
            s_hi = d_hi - int(off_zyx[ax])
            dst_slices.append(slice(d_lo, d_hi))
            src_slices.append(slice(s_lo, s_hi))
        if empty:
            continue
        dst = tuple(dst_slices)
        src = tuple(src_slices)
        s = float(sigma)
        g_phi = s * tile.grad_phi_xyz[src]
        aligned_n = s * tile.normal_xyz[src].astype(np.float64)
        eta = np.clip(tile.surface_prob[src].astype(np.float64), 0.0, 1.0)
        proj = np.maximum(np.sum(g_phi * aligned_n, axis=-1), 0.0)
        g_tile = (1.0 - eta)[..., None] * g_phi + (eta * proj)[..., None] * aligned_n
        w_tile = np.maximum(tile.feather[src].astype(np.float64), 0.0)
        sum_w[dst] += w_tile
        sum_wp[dst] += w_tile * eta
        sum_wg[dst] += w_tile[..., None] * g_tile
    if (sum_w <= 1e-12).any():
        raise ValueError("winding tiles do not cover every node of the requested physical grid")
    target = (sum_wg / sum_w[..., None]).astype(np.float32)
    prob = np.clip(sum_wp / sum_w, 0.0, 1.0).astype(np.float32)
    return target, prob


def _ulp_tolerant_tile(tile: WindingTile) -> WindingTile:
    span = np.maximum(np.asarray(tile.shape_zyx[::-1], dtype=np.float64) - 1.0, 1.0)
    eps = 1e-10 * tile.spacing_xyz
    return WindingTile(
        tile_id=tile.tile_id,
        origin_xyz=tile.origin_xyz - eps,
        spacing_xyz=tile.spacing_xyz + (2.0 * eps) / span,
        shape_zyx=tile.shape_zyx,
        surface_prob=tile.surface_prob,
        normal_xyz=tile.normal_xyz,
        phase=tile.phase,
        embedding=tile.embedding,
        feather=tile.feather,
        grad_phi_xyz=tile.grad_phi_xyz,
        sha256=tile.sha256,
    )


def read_observations(run, geometry, start, end):
    store = load_tile_store(run)
    start = np.asarray(start, dtype=np.int64)
    end = np.asarray(end, dtype=np.int64)
    spacing = np.asarray(geometry["spacing_xyz"], dtype=np.float64)
    box_origin = np.asarray(geometry["origin_xyz"], dtype=np.float64) + start[::-1] * spacing
    box_shape = tuple(int(v) for v in (end - start))
    box_hi = box_origin + (np.asarray(box_shape[::-1], dtype=np.float64) - 1.0) * spacing
    idxs = store.query_box(box_origin, box_hi)
    sub_tiles = [store.get_tile(i, include_embedding=False, oriented=False) for i in idxs]
    sub_signs = store.signs[idxs] if idxs else np.zeros(0, dtype=np.int8)
    if sub_tiles and all(_tile_is_grid_aligned(t, box_origin, spacing) for t in sub_tiles):
        target, prob = _assemble_aligned_tiles(sub_tiles, sub_signs, box_origin, spacing, box_shape)
    else:
        safe_tiles = [_ulp_tolerant_tile(t) for t in sub_tiles]
        target, prob, _, _ = _assemble_blended_fields(
            safe_tiles,
            sub_signs,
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
    if isinstance(synced_tiles, SyncedTileIndex):
        sub_tiles = synced_tiles.query_points(pts)
        if not sub_tiles:
            if not (np.isfinite(afv_cut_phase_turns) and float(afv_cut_phase_turns) > 0.0) or not (
                np.isfinite(afv_cut_min_cosine) and -1.0 <= float(afv_cut_min_cosine) <= 1.0
            ):
                annotate_fibre_breaks(
                    [],
                    [],
                    afv_cut_phase_turns=float(afv_cut_phase_turns),
                    afv_cut_min_cosine=float(afv_cut_min_cosine),
                )
            return [np.ascontiguousarray(pts)], 0
        tiles_for_fibre = sub_tiles
    else:
        tiles_for_fibre = synced_tiles
    annotated, audit = annotate_fibre_breaks(
        [dict(fibre_id=0, points_xyz=pts)],
        tiles_for_fibre,
        afv_cut_phase_turns=float(afv_cut_phase_turns),
        afv_cut_min_cosine=float(afv_cut_min_cosine),
    )
    breaks = np.asarray(annotated[0]["break_before"], dtype=bool)
    splits = np.flatnonzero(breaks[1:]) + 1
    bounds = [0, *map(int, splits), len(pts)]
    pieces = [np.ascontiguousarray(pts[a:b]) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 2]
    return pieces, int(audit["cuts_inserted"])


def model_constraints(run, geometry, config):
    store = load_tile_store(run)
    phase_pair_weight = float(config.get("phase_pair_weight", 1.0))
    max_phase_span_turns = float(config.get("max_phase_span_turns", 5.5))
    embedding_pair_weight = float(config.get("embedding_pair_weight", 0.5))
    embedding_min_cosine = float(config.get("embedding_min_cosine", 0.85))
    ws_sha = file_sha(Path(run) / "WINDING_SURFACE.json")
    sync_authority = store.receipt["sync"]["global_gauge_authority"]

    if phase_pair_weight == 0.0 and embedding_pair_weight == 0.0:
        if not math.isfinite(max_phase_span_turns) or not 0.0 < max_phase_span_turns <= 6.0:
            raise ValueError("max_phase_span_turns must lie in (0, 6.0]")
        return None, dict(
            phase_pairs=0,
            embedding_pairs=0,
            total_pairs=0,
            tiles_contributing=0,
            max_phase_span_turns=max_phase_span_turns,
            embedding_min_cosine=embedding_min_cosine,
            phase_pair_weight=phase_pair_weight,
            embedding_pair_weight=embedding_pair_weight,
            winding_surface_sha256=ws_sha,
            tile_count=len(store),
            sync_authority=sync_authority,
        )

    origin = np.asarray(geometry["origin_xyz"], dtype=np.float64)
    spacing = np.asarray(geometry["spacing_xyz"], dtype=np.float64)
    shape = tuple(int(v) for v in geometry["shape_zyx"])
    grid_hi = origin + (np.asarray(shape[::-1], dtype=np.float64) - 1.0) * spacing
    idxs = store.query_box(origin, grid_hi)

    tile_stencils = []
    phase_pairs = 0
    embedding_pairs = 0
    tiles_contributing = 0
    for pos, idx in enumerate(idxs):
        if store.local:
            store.local.report("Field constraints", pos, len(idxs))
        tile = store.get_tile(idx, include_embedding=True, oriented=False)
        sigma = int(store.signs[idx])
        sub_stencil, _, sub_audit = compile_winding_model_constraints(
            [tile],
            [sigma],
            origin,
            spacing,
            shape,
            sheet_step=1.0,
            phase_pair_weight=phase_pair_weight,
            max_phase_span_turns=max_phase_span_turns,
            embedding_pair_weight=embedding_pair_weight,
            embedding_min_cosine=embedding_min_cosine,
        )
        phase_pairs += int(sub_audit.get("phase_pairs", 0))
        embedding_pairs += int(sub_audit.get("embedding_pairs", 0))
        if sub_stencil is not None:
            tile_stencils.append(sub_stencil)
            tiles_contributing += 1

    if store.local:
        store.local.report("Field constraints", len(idxs), len(idxs))
    stencil = concat_stencil_constraints(tile_stencils)
    total_pairs = int(len(stencil._weights)) if stencil is not None else 0
    audit = dict(
        phase_pairs=phase_pairs,
        embedding_pairs=embedding_pairs,
        total_pairs=total_pairs,
        tiles_contributing=tiles_contributing,
        max_phase_span_turns=max_phase_span_turns,
        embedding_min_cosine=embedding_min_cosine,
        phase_pair_weight=phase_pair_weight,
        embedding_pair_weight=embedding_pair_weight,
        winding_surface_sha256=ws_sha,
        tile_count=len(store),
        sync_authority=sync_authority,
    )
    if stencil is not None:
        audit["stencil_digest"] = stencil.digest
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
        manifest = _manifest(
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
                cache = _windows()
                if cache and (source_root / "winding_tiles.json").is_file():
                    cache.report("Verify archives", 0, len(work))
                    _manifest({"path": str(source_root / "winding_tiles.json")})
                for tid, rec in work.items():
                    tile_path = source_root / f"tiles/{tid}.npz"
                    if not tile_path.is_file() or (
                        not (cache and cache.check(tile_path, rec["sha256"]))
                        and file_sha(tile_path) != rec["sha256"]
                    ):
                        raise ValueError(f"retained winding-surface tile changed: {tid}")
            if receipt_path.exists():
                manifest = _manifest(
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
        _manifest({"path": receipt["manifest_path"], "sha256": receipt["manifest_sha256"]})
