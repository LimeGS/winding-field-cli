"""Ephemeral, single-solver cache for locally inferred winding windows."""

from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from scipy.ndimage import gaussian_filter
from winding_surface_observations import WindingTile, load_winding_tiles_manifest

from .util import atomic_json, file_sha


def available_memory():
    """Honor both the host and the remaining container memory."""
    limits = []
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        limits.append(
            1024 * int(next(v for v in lines if v.startswith("MemAvailable:")).split()[1])
        )
    except (OSError, ValueError, StopIteration):
        pass
    for folder, cap, usage in (
        ("/sys/fs/cgroup", "memory.max", "memory.current"),
        ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes"),
    ):
        try:
            limit = int((Path(folder) / cap).read_text())
            used = int((Path(folder) / usage).read_text())
            limits.append(max(0, limit - used))
        except (OSError, ValueError):
            pass
    return min(limits, default=4 << 30)


def cache_budget():
    override = os.environ.get("WINDING_SURFACE_TILE_CACHE_BYTES")
    if override is not None:
        if int(override) <= 0:
            raise ValueError("WINDING_SURFACE_TILE_CACHE_BYTES must be positive")
        return int(override)
    return min(80 << 30, available_memory() // 2)


def stamp(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def align_prediction(normals, phase, prob, spacing):
    """Match both core alignments (encode and decode) with one gradient and filter."""
    phase = np.asarray(phase, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    if not all(np.isfinite(a).all() for a in (phase, normals, prob)):
        raise ValueError("Nonfinite winding prediction")
    grad = np.stack(np.gradient(phase, *spacing[::-1])[::-1], axis=-1)
    smooth = gaussian_filter(grad, sigma=(1.0, 1.0, 1.0, 0.0), mode="nearest")
    weights = np.maximum(np.asarray(prob, dtype=np.float64), 1e-3)

    def align(n):
        lengths = np.linalg.norm(n, axis=-1, keepdims=True)
        unit = np.divide(n, np.maximum(lengths, 1e-12), out=np.zeros_like(n), where=lengths > 1e-8)
        dot = np.sum(unit * smooth, axis=-1)
        fallback = 1.0 if np.sum(weights * dot) >= 0 else -1.0
        signs = np.where(np.abs(dot) > 1e-6, np.where(dot >= 0.0, 1.0, -1.0), fallback)
        return (unit * signs[..., None]).astype(np.float32)

    encoded = align(normals)
    return encoded, align(encoded.astype(np.float64)), grad


def attach_embedding(tile, path):
    """Read the remaining channel only. Match the core float64 normalization in slabs."""
    with np.load(path, allow_pickle=False) as archive:
        emb = np.asarray(archive["embedding"], dtype=np.float32)
    if (
        emb.ndim != 4
        or emb.shape[:3] != tile.shape_zyx
        or emb.shape[3] < 2
        or not np.isfinite(emb).all()
    ):
        raise ValueError("Invalid local winding embedding")
    for z in range(0, len(emb), 4):
        part = emb[z : z + 4].astype(np.float64)
        norm = np.linalg.norm(part, axis=-1, keepdims=True)
        emb[z : z + 4] = np.divide(
            part, np.maximum(norm, 1e-12), out=np.zeros_like(part), where=norm > 1e-6
        )
    return replace(tile, embedding=emb)


class LocalWindows:
    """Keep decoded data across synchronization, maps, fiber cuts and field assembly."""

    def __init__(self, run):
        self.run = Path(run).resolve()
        self.root = self.run / "winding-surface-source"
        self.budget = cache_budget()
        self.base_budget = self.budget * 4 // 5
        self.remaining = 0
        self.used = 0
        self.spilled = 0
        self.reserve = None
        self.tiles = {}
        self.verified = {}
        self.manifest = None
        self.last = None
        self.loads = 0

    def report(self, phase, done, total):
        now = time.monotonic()
        if self.last and self.last[0] == phase and now - self.last[1] < 2 and done != total:
            return
        self.last = (phase, now)
        try:
            atomic_json(
                self.root / "PROGRESS.json",
                dict(
                    phase=phase,
                    done=done,
                    total=total,
                    decoded=self.loads,
                    ram_bytes=self.used,
                    budget_bytes=self.budget,
                    spill_bytes=self.spilled,
                ),
            )
        except OSError:
            pass  # Telemetry cannot invalidate a checkpoint.

    def check(self, path, sha):
        path = Path(path)
        previous = self.verified.get(path)
        if previous is None:
            return False
        if previous != (sha, stamp(path)):
            raise ValueError(f"Local winding window changed: {path.name}")
        return True

    def validate_manifest(self, source, expected_frame=None):
        path = self.root / "winding_tiles.json"
        if Path(source["path"]).resolve() != path or path.is_symlink():
            raise ValueError("Unexpected local winding manifest path")
        if self.manifest is None:
            # Only the core can admit the manifest. Remember the file identities
            # across its full SHA pass so subsequent loads need only a stat.
            before = {
                p: stamp(p) for p in (self.root / "tiles").glob("*.npz") if not p.is_symlink()
            }
            data = load_winding_tiles_manifest(source, expected_frame=expected_frame)
            for t in data["tiles"]:
                p = Path(t["path"])
                if p not in before or stamp(p) != before[p]:
                    raise ValueError("Local window changed during validation")
                self.verified[p] = (t["sha256"], before[p])
            self.manifest = data
        data = self.manifest
        if (
            source.get("sha256", data["manifest_sha256"]) != data["manifest_sha256"]
            or file_sha(path) != data["manifest_sha256"]
            or expected_frame is not None
            and data["frame"] != expected_frame
        ):
            raise ValueError("Local winding manifest changed")
        for t in data["tiles"]:
            self.check(t["path"], t["sha256"])
        return data

    def configure(self, shape, reserve):
        self.reserve = reserve + 60 * math.prod(shape) + (2 << 30)

    def keep(self, path, sha, arrays):
        """Spill beyond the RAM budget only when scratch has room for the solver."""
        size = sum(v.nbytes for v in arrays)
        if self.used + size <= self.base_budget:
            self.used += size
        elif (
            self.reserve is not None
            and shutil.disk_usage(self.root).free > self.reserve + self.remaining + size
        ):
            # An unlinked local file cannot survive a crash as a stale checkpoint.
            try:
                with tempfile.TemporaryFile(dir=self.root) as tmp:
                    for v in arrays:
                        tmp.write(memoryview(np.ascontiguousarray(v)).cast("B"))
                    tmp.flush()
                    blob = np.memmap(tmp, mode="r", dtype=np.uint8, shape=(size,))
                    offset = 0
                    backed = []
                    for v in arrays:
                        backed.append(
                            np.ndarray(v.shape, dtype=v.dtype, buffer=blob, offset=offset)
                        )
                        offset += v.nbytes
                arrays = tuple(backed)
                self.spilled += size
            except OSError:
                return
        else:
            return
        self.tiles[Path(path)] = (sha, arrays)

    def decoded(self, entry, loader):
        path = Path(entry["path"])
        sha = entry["sha256"]
        if not self.check(path, sha):
            raise ValueError("Unverified local winding window")
        if path in self.tiles:
            old, arrays = self.tiles[path]
            if sha != old:
                raise ValueError("Cached window hash mismatch")
            else:
                return WindingTile(
                    str(entry["id"]),
                    np.asarray(entry["origin_xyz"], float),
                    np.asarray(entry["spacing_xyz"], float),
                    tuple(entry["shape_zyx"]),
                    arrays[0],
                    arrays[1],
                    arrays[2],
                    None,
                    arrays[3],
                    arrays[4],
                    sha,
                )
        tile = loader(dict(entry, sha256=None), include_embedding=False)
        self.check(path, sha)
        self.loads += 1
        self.keep(
            path,
            sha,
            (tile.surface_prob, tile.normal_xyz, tile.phase, tile.feather, tile.grad_phi_xyz),
        )
        return replace(tile, sha256=sha)
