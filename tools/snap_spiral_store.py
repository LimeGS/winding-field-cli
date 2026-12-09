#!/usr/bin/env python3
"""Move the crossings of a spiral-crossing store onto CT sheets (bright papyrus).

A crossing of `export-spiral-crossings` is a level set of W, not a detected sheet: on PHercParis4
its position along the ray is unrelated to the CT sheet phase (human clicks sit on a CT intensity
peak, crossings do not). This tool keeps every level and every ray, and moves each crossing along
its ray to the highest point of the CT profile within +-WINDOW x (the ray's median crossing gap),
when that point is a local maximum inside the window; otherwise the crossing stays. The CT profile
is the mean over a 7-point cross section (radius 1.5 CT voxels) sampled every 0.25 voxel and
Gaussian-smoothed (--sigma-vx). Rays are dropped only with --min-gap-um.

With --phase the crossings of a ray move together instead: one rigid shift per ray, within
+-WINDOW x its median gap, that maximises the mean smoothed CT at its crossings. Spacing, order and
levels are kept; a ray whose best shift lies at the edge of the window stays where it is. On
PHercParis4 (coarse field, sub-node seeds 144 um, floor 150 um) --phase --window 0.3 raised the
held-out adjacent coverage with CT normals from 8.2% to 11.7% (dev split) at an unchanged exact
rate, where per-crossing snapping lost exact rate.

The CT is an uncompressed u8 zarr v2 level with 128^3 chunks (the public PHercParis4 2.4 um scan,
level 2 = 9.6 um, by default), read over HTTPS into --cache; with --offline only cached chunks are
read and a missing chunk is an error. Store coordinates must be CT voxels of that level
(--fit-voxel-um equal to the level's voxel size), or --ct-scale S gives the CT voxel size as S
store voxels (a store in level-0 voxels read against level 1: --ct-scale 2). The search window,
smoothing and sampling are then in CT voxels of that level; crossings are written back in store
voxels.

With --no-cache no CT is written to disk: chunks are fetched into RAM per spatial block (rays
grouped by the 128^3 chunk block, --block-chunks per side, that holds their midpoint) and dropped
after it; chunks already in --cache are read from there. --workers N runs N blocks at a time in
separate processes; each holds one block's chunks (~2 MiB per chunk). The output is the same as the
serial run's: every ray goes through the same per-ray code with the same CT values. Workers read the
store from the forked parent and receive only ray indices, and at most 2 x N blocks are queued, so
the parent holds no per-block copies. --checkpoint DIR writes each finished block to DIR; a rerun
with the same store and options skips those blocks, so a stopped run resumes instead of starting
over (a DIR from another store or other options is refused).

    python tools/snap_spiral_store.py STORE --cache CT_CACHE --output SNAPPED [--window 0.3]
"""

from __future__ import annotations

import argparse
import http.client
import itertools
import json
import multiprocessing
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from winding_field import spiral_crossings as sc  # noqa: E402

PARIS4_L2 = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/volumes/"
    "20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
)
CH = 128
DT = 0.25


class U8Zarr:
    """Uncompressed u8 zarr v2 with 128^3 chunks over HTTPS, cached on disk; absent chunks are 0."""

    def __init__(self, url, cache, offline=False, threads=16, write=True):
        self.url, self.cache, self.offline, self.threads = (
            url.rstrip("/"),
            Path(cache),
            offline,
            threads,
        )
        self.write = write  # False: never write the cache; fetched chunks live in self.ram
        self.ram = {}
        meta = self.cache / ".zarray"
        if meta.exists():
            text = meta.read_text()
        elif offline:
            raise SystemExit(f"--offline: {meta} missing")
        else:
            with urllib.request.urlopen(self.url + "/.zarray", timeout=60) as r:
                text = r.read().decode()
            if write:
                meta.parent.mkdir(parents=True, exist_ok=True)
                meta.write_text(text)
        m = json.loads(text)
        if (
            m.get("dtype") != "|u1"
            or m.get("compressor") is not None
            or m.get("chunks") != [CH] * 3
        ):
            raise SystemExit(f"unsupported zarr layout: {m}")
        self.shape = np.asarray(m["shape"])
        self.mem = {}

    def _file(self, k):
        return self.cache / "/".join(map(str, k))

    def fetch(self, k):
        f = self._file(k)
        if f.exists() or f.with_suffix(".absent").exists() or k in self.ram:
            return
        if self.offline:
            raise SystemExit(f"--offline: chunk {k} not cached")
        if not self.write:
            self.ram[k] = self._download(k)
            return
        f.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(12):
            try:
                with urllib.request.urlopen(
                    self.url + "/" + "/".join(map(str, k)), timeout=60
                ) as r:
                    b = r.read()
                if len(b) != CH**3:
                    raise OSError(f"chunk {k}: {len(b)} bytes")
                tmp = f.with_suffix(".part")
                tmp.write_bytes(b)
                os.replace(tmp, f)
                return
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    f.with_suffix(".absent").touch()
                    return
            except (OSError, http.client.HTTPException):  # e.g. IncompleteRead mid-body
                pass
            time.sleep(min(30, 2**attempt))
        raise SystemExit(f"fetch failed: {k}")

    def _download(self, k):
        """Chunk bytes, or None when the chunk is absent (403/404 = zeros)."""
        for attempt in range(12):
            try:
                with urllib.request.urlopen(
                    self.url + "/" + "/".join(map(str, k)), timeout=60
                ) as r:
                    b = r.read()
                if len(b) != CH**3:
                    raise OSError(f"chunk {k}: {len(b)} bytes")
                return b
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
            except (OSError, http.client.HTTPException):  # e.g. IncompleteRead mid-body
                pass
            time.sleep(min(30, 2**attempt))
        raise SystemExit(f"fetch failed: {k}")

    def prefetch(self, keys):
        n = (self.shape + CH - 1) // CH
        keys = [k for k in keys if all(0 <= a < b for a, b in zip(k, n))]  # outside reads as 0
        with ThreadPoolExecutor(self.threads) as ex:
            list(ex.map(self.fetch, keys))

    def chunk(self, k):
        if k in self.ram:
            b = self.ram[k]
            return (
                np.zeros((CH, CH, CH), np.uint8)
                if b is None
                else np.frombuffer(b, np.uint8).reshape(CH, CH, CH)
            )
        if k not in self.mem:
            if len(self.mem) > 2048:
                self.mem.clear()
            f = self._file(k)
            self.mem[k] = (
                np.fromfile(f, np.uint8).reshape(CH, CH, CH)
                if f.exists()
                else np.zeros((CH, CH, CH), np.uint8)
            )
        return self.mem[k]

    device = None  # a torch device ("cpu", "cuda", ...) samples with torch; None = numpy

    def sample(self, p):
        """Trilinear values at zyx points (N, 3); 0 outside the volume."""
        out = np.zeros(len(p))
        part = 1 << (22 if self.device is not None else 20)  # bounded memory per call
        run = self._sample_torch if self.device is not None else self._sample
        for lo in range(0, len(p), part):
            out[lo : lo + part] = run(p[lo : lo + part])
        return out

    def _pool(self, keys, grid):
        """The chunks named by linear ids ``keys`` (sorted), stacked: (len(keys), CH, CH, CH)."""
        if not len(keys):
            return np.zeros((1, CH, CH, CH), np.uint8)
        g12 = int(grid[1] * grid[2])
        return np.stack(
            [
                self.chunk((int(k // g12), int(k // grid[2] % grid[1]), int(k % grid[2])))
                for k in keys
            ]
        )

    def _sample_torch(self, p):
        """Same arithmetic as _sample, element by element in float64 (same values), with torch."""
        import torch

        dev = torch.device(self.device)
        pt = torch.from_numpy(np.ascontiguousarray(p, np.float64)).to(dev)
        shape = torch.from_numpy(self.shape.astype(np.int64)).to(dev)
        grid = (self.shape + CH - 1) // CH
        f = torch.floor(pt).to(torch.int64)
        w = pt - f
        corners = []
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    v = f + torch.tensor([dz, dy, dx], device=dev)
                    inside = ((v >= 0) & (v < shape)).all(dim=1)
                    kk = torch.where(inside[:, None], torch.div(v, CH, rounding_mode="floor"), 0)
                    lin = (kk[:, 0] * int(grid[1]) + kk[:, 1]) * int(grid[2]) + kk[:, 2]
                    loc = torch.where(inside[:, None], v - kk * CH, 0)
                    corners.append((dz, dy, dx, loc, inside, lin))
        keys = torch.unique(torch.cat([c[5][c[4]] for c in corners]))
        pool = torch.from_numpy(self._pool(keys.cpu().numpy(), grid)).to(dev)
        out = torch.zeros(len(p), dtype=torch.float64, device=dev)
        for dz, dy, dx, loc, inside, lin in corners:
            if len(keys):
                pi = torch.clamp(torch.searchsorted(keys, lin), max=len(pool) - 1)
            else:
                pi = torch.zeros_like(lin)
            pi = torch.where(inside, pi, 0)
            vals = pool[pi, loc[:, 0], loc[:, 1], loc[:, 2]]
            vals = torch.where(inside, vals, torch.zeros_like(vals)).to(torch.float64)
            wt = (w[:, 0] if dz else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1])
            out += wt * (w[:, 2] if dx else 1 - w[:, 2]) * vals
        return out.cpu().numpy()

    def _sample(self, p):
        f = np.floor(p).astype(np.int64)
        w = p - f
        grid = (self.shape + CH - 1) // CH
        corners = []
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    v = f + np.array([dz, dy, dx])
                    inside = np.all((v >= 0) & (v < self.shape), axis=1)
                    kk = np.where(inside[:, None], v // CH, 0)
                    lin = (kk[:, 0] * grid[1] + kk[:, 1]) * grid[2] + kk[:, 2]
                    corners.append(
                        (dz, dy, dx, np.where(inside[:, None], v - kk * CH, 0), inside, lin)
                    )
        # every chunk these points touch, stacked once; one gather per corner
        keys = np.unique(np.concatenate([c[5][c[4]] for c in corners]))
        pool = self._pool(keys, grid)
        out = np.zeros(len(p))
        for dz, dy, dx, loc, inside, lin in corners:
            pi = np.searchsorted(keys, lin) if len(keys) else np.zeros(len(p), np.int64)
            pi = np.where(inside, np.minimum(pi, len(pool) - 1), 0)
            vals = np.where(inside, pool[pi, loc[:, 0], loc[:, 1], loc[:, 2]], 0).astype(np.float64)
            wt = (w[:, 0] if dz else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1])
            out += wt * (w[:, 2] if dx else 1 - w[:, 2]) * vals
        return out


def _box(ct, lo, hi):
    """Integer zyx box [lo, hi) of the CT (0 outside / in absent chunks)."""
    out = np.zeros(tuple(hi - lo), np.uint8)
    k0, k1 = np.maximum(lo, 0) // CH, (np.minimum(hi, ct.shape) - 1) // CH + 1
    for a in range(k0[0], k1[0]):
        for b in range(k0[1], k1[1]):
            for c in range(k0[2], k1[2]):
                o = np.array([a, b, c]) * CH
                s0, s1 = np.maximum(lo, o), np.minimum(hi, o + CH)
                if np.any(s1 <= s0):
                    continue
                out[tuple(slice(x - y, z - y) for x, y, z in zip(s0, lo, s1))] = ct.chunk(
                    (a, b, c)
                )[tuple(slice(x - y, z - y) for x, y, z in zip(s0, o, s1))]
    return out


def sheet_normal(ct, p, half=18, sig_g=1.0, sig_i=3.0):
    """CT structure-tensor sheet normal (zyx unit) at zyx point p, or None outside the scroll
    (windingcheck's recipe: gradient sigma 1, tensor sigma 3, box +-18 voxels, >20% zeros = none)."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    c = np.floor(p).astype(np.int64)
    lo, hi = c - half, c + half + 1
    raw = _box(ct, lo, hi)
    if np.mean(raw == 0) > 0.2:
        return None
    b = raw.astype(np.float32)
    g = [gaussian_filter(b, sig_g, order=tuple(int(i == ax) for i in range(3))) for ax in range(3)]
    q = (np.asarray(p, float) - lo).reshape(3, 1)
    J = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            J[i, j] = J[j, i] = map_coordinates(gaussian_filter(g[i] * g[j], sig_i), q, order=1)[0]
    return np.linalg.eigh(J)[1][:, 2]


def _ring(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    return np.asarray(
        [np.zeros(3)] + [1.5 * (np.cos(t) * u + np.sin(t) * v) for t in np.arange(6) * np.pi / 3]
    )


def _ray_points(origin, d, t, gap_vx):
    tt = np.arange(t[0] - gap_vx, t[-1] + gap_vx + 1e-9, DT)
    pts = origin[None, None] + tt[None, :, None] * d[None, None] + _ring(d)[:, None]
    return tt, pts


def _profile(ct, origin, d, t, gap_vx):
    """Positions along the ray and the CT profile there (mean over the 7-point cross section)."""
    tt, pts = _ray_points(origin, d, t, gap_vx)
    return tt, ct.sample(pts.reshape(-1, 3)).reshape(pts.shape[:2]).mean(0)


def snap_ray(ct, origin, d, t, gap_vx, window, sigma_vx, profile=None):
    """New t (same order and count) for one ray, and how many crossings moved."""
    tt, prof = profile if profile is not None else _profile(ct, origin, d, t, gap_vx)
    if (prof == 0).mean() > 0.2:  # outside the scanned/masked volume: leave the ray as it is
        return t, 0
    sm = gaussian_filter1d(prof, sigma_vx / DT)
    new = t.copy()
    moved = 0
    for k, tk in enumerate(t):
        idx = np.flatnonzero((tt >= tk - window * gap_vx) & (tt <= tk + window * gap_vx))
        m = idx[np.argmax(sm[idx])]
        if m in (idx[0], idx[-1]):
            continue
        new[k] = tt[m]
        moved += 1
    if np.any(np.diff(new) <= 0):  # snapping must not reorder a ray; keep it unsnapped
        return t, 0
    return new, moved


def phase_ray(ct, origin, d, t, gap_vx, window, sigma_vx, profile=None):
    """New t for one ray shifted rigidly onto the CT sheets, and how many crossings moved."""
    tt, prof = profile if profile is not None else _profile(ct, origin, d, t, gap_vx)
    if (prof == 0).mean() > 0.2:  # outside the scanned/masked volume: leave the ray as it is
        return t, 0
    sm = gaussian_filter1d(prof, sigma_vx / DT)
    shifts = np.arange(-window * gap_vx, window * gap_vx + 1e-9, DT)
    # one interpolation call for every shift (same values as one call per shift)
    score = np.interp((t[None, :] + shifts[:, None]).ravel(), tt, sm).reshape(len(shifts), -1)
    score = score.mean(axis=1)
    best = shifts[int(np.argmax(score))]
    if abs(best) >= window * gap_vx - DT:  # no interior optimum in the window
        return t, 0
    return t + best, len(t)


def _chunk_keys(ct, points):
    """Sorted chunk keys holding the trilinear corners of zyx ``points`` (may lie outside)."""
    f = np.floor(points).astype(np.int64)
    grid = (ct.shape + CH - 1) // CH + 2  # one extra chunk on each side for points just outside
    lin = set()
    for corner in itertools.product((0, 1), repeat=3):  # all 8: a point may straddle one axis
        k = np.clip((f + corner) // CH + 1, 0, grid - 1)
        lin.update(np.unique((k[:, 0] * grid[1] + k[:, 1]) * grid[2] + k[:, 2]).tolist())
    keys = []
    for v in sorted(lin):
        key = (v // (grid[1] * grid[2]) - 1, v // grid[2] % grid[1] - 1, v % grid[2] - 1)
        keys.append(tuple(int(a) for a in key))
    return keys


def _move_rays(ct, rays, phase, window, sigma_vx, max_angle_deg):
    """rays: [(i, origin, d, t, gap_vx)] -> [(i, new t or None if dropped, crossings moved)]."""
    move = phase_ray if phase else snap_ray
    # sample the CT for many rays at once: per-point trilinear values do not depend on the batch
    snapped = []
    for lo in range(0, len(rays), 4096):
        batch = rays[lo : lo + 4096]
        pts = [_ray_points(o, d, t, g) for _, o, d, t, g in batch]
        flat = np.concatenate([p.reshape(-1, 3) for _, p in pts]) if pts else np.zeros((0, 3))
        ct.prefetch(_chunk_keys(ct, flat))
        vals = ct.sample(flat)
        at = 0
        for (i, o, d, t, g), (tt, p) in zip(batch, pts):
            n = p.shape[0] * p.shape[1]
            prof = vals[at : at + n].reshape(p.shape[:2]).mean(0)
            at += n
            nt, mv = move(ct, o, d, t, g, window, sigma_vx, profile=(tt, prof))
            snapped.append((i, d, o, nt, mv))
    if max_angle_deg is not None:  # CT boxes around every (snapped) crossing
        boxes = set()
        for i, d, o, nt, _ in snapped:
            for q in o + nt[:, None] * d:
                c = np.floor(q).astype(np.int64)
                k0, k1 = np.maximum(c - 18, 0) // CH, np.maximum(c + 18, 0) // CH + 1
                boxes.update(
                    (a, b, e)
                    for a in range(k0[0], k1[0])
                    for b in range(k0[1], k1[1])
                    for e in range(k0[2], k1[2])
                )
        ct.prefetch(sorted(boxes))
    out = []
    for i, d, o, nt, mv in snapped:
        if max_angle_deg is not None:
            angles = [
                np.degrees(np.arccos(min(1.0, abs(float(nrm @ d)))))
                for nrm in (sheet_normal(ct, q) for q in o + nt[:, None] * d)
                if nrm is not None
            ]
            if angles and np.median(angles) > max_angle_deg:
                out.append((i, None, 0))
                continue
        out.append((i, nt, mv))
    return out


_SHARED: dict = {}  # set in-process (workers=1) or by _init_worker in spawned workers


def _init_worker(src_path, vox, cs, url, cache, threads, opts, device):
    src = Path(src_path)
    store = sc.load(src)
    off = store["crossing_offsets"].astype(np.int64)
    t_all = store["crossing_t"].astype(np.float64)
    step = store["ray_step_zyx"].astype(np.float64)
    sn = np.linalg.norm(step, axis=1)
    gap_file = src / "confidence" / "median_gap_um.npy"
    if gap_file.exists():
        gap_um = np.load(gap_file).astype(np.float64)
    else:
        gap_um = np.array(
            [np.median(np.diff(t_all[a:b])) * s * vox for a, b, s in zip(off[:-1], off[1:], sn)]
        )
    _SHARED.update(
        t=t_all,
        off=off,
        step=step,
        sn=sn,
        origin=store["ray_origin_zyx"],
        gap=gap_um,
        vox=vox,
        cs=cs,
        url=url,
        cache=cache,
        threads=threads,
        opts=opts,
        device=device,
    )


def _block_rays(idx):
    """The (index, origin, direction, t, gap) tuples of `idx` in CT voxels, from _SHARED."""
    g = _SHARED
    rays = []
    for i in idx:
        i = int(i)
        d = g["step"][i] / g["sn"][i]
        t = g["t"][g["off"][i] : g["off"][i + 1]] * g["sn"][i] / g["cs"]
        o = g["origin"][i].astype(np.float64) / g["cs"]
        rays.append((i, o, d, t, g["gap"][i] / (g["vox"] * g["cs"])))
    return rays


def _block_job(idx):
    """One spatial block: its own RAM-only CT reader, dropped afterwards."""
    g = _SHARED
    ct = U8Zarr(g["url"], g["cache"], False, g["threads"], write=False)
    ct.device = g["device"]
    return _move_rays(ct, _block_rays(idx), *g["opts"])


def _save_block(path, res):
    """Write one finished block (ray ids, moved t in CT voxels, crossings moved) atomically."""
    ids = np.array([i for i, _, _ in res], np.int64)
    ok = np.array([nt is not None for _, nt, _ in res], bool)
    lens = np.array([0 if nt is None else len(nt) for _, nt, _ in res], np.int64)
    nts = [nt for _, nt, _ in res if nt is not None]
    t = np.concatenate(nts).astype(np.float64) if nts else np.zeros(0)
    mv = np.array([m for _, _, m in res], np.int64)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, ids=ids, ok=ok, lens=lens, t=t, mv=mv)
    os.replace(tmp, path)


def _load_block(path):
    with np.load(path) as z:  # read each array once: NpzFile[...] reloads it on every access
        ids, ok, lens, t, mv = (z[k] for k in ("ids", "ok", "lens", "t", "mv"))
    ends = np.cumsum(lens)
    return [
        (int(i), t[a:b] if good else None, int(m))
        for i, good, a, b, m in zip(ids, ok, ends - lens, ends, mv)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("store")
    p.add_argument("--output", required=True)
    p.add_argument("--cache", required=True, help="CT chunk cache directory")
    p.add_argument("--ct-url", default=PARIS4_L2, help="u8 zarr v2 level (default PHercParis4 L2)")
    p.add_argument("--offline", action="store_true", help="read only cached CT chunks")
    p.add_argument(
        "--ct-scale",
        type=float,
        default=1.0,
        help="CT voxel size in store voxels (1; 2 = store in level 0, CT level 1)",
    )
    p.add_argument(
        "--fit-voxel-um",
        type=float,
        default=None,
        help="store voxel size in micrometres, for stores whose manifest does not record it",
    )
    p.add_argument("--window", type=float, default=0.3, help="search +- this x median gap (0.3)")
    p.add_argument(
        "--phase",
        action="store_true",
        help="one rigid shift per ray (keeps spacing) instead of moving each crossing",
    )
    p.add_argument("--sigma-vx", type=float, default=1.0, help="profile smoothing, CT voxels (1)")
    p.add_argument("--min-gap-um", type=float, default=None, help="also drop rays below this gap")
    p.add_argument(
        "--max-angle-deg",
        type=float,
        default=None,
        help="also drop rays whose median angle to the CT sheet normal at the crossings exceeds this",
    )
    p.add_argument("--rays", help="optional .npy of ray indices to snap (others are copied)")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument(
        "--device",
        default=None,
        help="sample the CT with torch on this device (cpu, cuda, cuda:1); default numpy. "
        "Same values: every point is computed with the same float64 operations",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="write no CT to disk: chunks go to RAM per spatial block (--cache is still read)",
    )
    p.add_argument("--workers", type=int, default=1, help="blocks processed in parallel (1)")
    p.add_argument(
        "--block-chunks", type=int, default=8, help="spatial block side, 128^3 chunks (8)"
    )
    p.add_argument(
        "--checkpoint",
        help="with --no-cache: write each finished block here and, on a rerun with the same "
        "store and options, skip the blocks already written (resume after a stop)",
    )
    args = p.parse_args(argv)
    if args.no_cache and args.offline:
        raise SystemExit("--no-cache and --offline exclude each other")
    if args.ct_scale <= 0:
        raise SystemExit("--ct-scale must be positive")
    if args.workers > 1 and not args.no_cache:
        raise SystemExit("--workers needs --no-cache (workers must not write one cache together)")
    if args.checkpoint and not args.no_cache:
        raise SystemExit("--checkpoint needs --no-cache (it saves --no-cache blocks)")
    src = Path(args.store)
    store = sc.load(src)
    man = store["manifest"]
    gap_file = src / "confidence" / "median_gap_um.npy"
    vox = args.fit_voxel_um or man.get("source_attributes", {}).get("fit_voxel_um")
    if vox is None:
        # without micrometre inputs the voxel size cancels out; with them it must be known
        if gap_file.exists() or args.min_gap_um is not None:
            raise SystemExit(
                "the store's manifest has no fit_voxel_um: pass --fit-voxel-um "
                "(needed for --min-gap-um and confidence/median_gap_um.npy)"
            )
        vox = 1.0
    vox = float(vox)
    off = store["crossing_offsets"].astype(np.int64)
    t_all = store["crossing_t"].astype(np.float64)
    step = store["ray_step_zyx"].astype(np.float64)
    sn = np.linalg.norm(step, axis=1)
    cs = args.ct_scale
    if gap_file.exists():
        gap_um = np.load(gap_file).astype(np.float64)
    else:
        gap_um = np.array(
            [np.median(np.diff(t_all[a:b])) * s * vox for a, b, s in zip(off[:-1], off[1:], sn)]
        )
    n = len(off) - 1
    keep = np.ones(n, bool) if args.min_gap_um is None else gap_um >= args.min_gap_um
    todo = np.flatnonzero(keep)
    if args.rays:
        todo = np.intersect1d(todo, np.load(args.rays))
    new_t = t_all.copy()
    moved = 0
    opts = (args.phase, args.window, args.sigma_vx, args.max_angle_deg)
    if args.no_cache:
        origin = store["ray_origin_zyx"]
        mid = np.empty((len(todo), 3))
        for j, i in enumerate(todo):
            t = t_all[off[i] : off[i + 1]]
            mid[j] = (origin[i] + 0.5 * (t[0] + t[-1]) * step[i]) / cs
        block = np.floor(mid / (CH * args.block_chunks)).astype(np.int64)
        _, which = np.unique(block, axis=0, return_inverse=True)
        which = which.ravel()
        order = np.argsort(which, kind="stable")
        bounds = np.searchsorted(which[order], np.arange(int(which.max()) + 2 if len(todo) else 1))
        blocks = [todo[order[bounds[k] : bounds[k + 1]]] for k in range(len(bounds) - 1)]
        _SHARED.update(
            t=t_all, off=off, step=step, sn=sn, origin=origin, gap=gap_um, vox=vox, cs=cs,
            url=args.ct_url, cache=args.cache, threads=args.threads, opts=opts,
            device=args.device,
        )  # fmt: skip
        ckpt = Path(args.checkpoint) if args.checkpoint else None
        if ckpt is not None:
            key = dict(
                store_fingerprint=man["fingerprint"],
                ct_url=args.ct_url,
                ct_scale=cs,
                phase=args.phase,
                window=args.window,
                sigma_vx=args.sigma_vx,
                min_gap_um=args.min_gap_um,
                max_angle_deg=args.max_angle_deg,
                rays=args.rays,
                block_chunks=args.block_chunks,
                blocks=len(blocks),
                rays_todo=int(len(todo)),
            )
            ckpt.mkdir(parents=True, exist_ok=True)
            kf = ckpt / "checkpoint.json"
            if kf.exists():
                if json.loads(kf.read_text()) != key:
                    raise SystemExit(f"{kf} belongs to another store or other options")
            else:
                kf.write_text(json.dumps(key, indent=2, sort_keys=True) + "\n")
        done = 0

        def apply(res):
            nonlocal moved, done
            for i, nt, mv in res:
                if nt is None:
                    keep[i] = False
                    continue
                new_t[off[i] : off[i + 1]] = nt * cs / sn[i]
                moved += mv
            done += len(res)
            print(f"snapped {done}/{len(todo)} rays", file=sys.stderr, flush=True)

        pending = []
        for k in range(len(blocks)):
            f = ckpt / f"block_{k:07d}.npz" if ckpt is not None else None
            if f is not None and f.exists():
                apply(_load_block(f))
            else:
                pending.append(k)
        nw = max(1, args.workers)
        if nw == 1:
            for k in pending:
                res = _block_job(blocks[k])
                if ckpt is not None:
                    _save_block(ckpt / f"block_{k:07d}.npz", res)
                apply(res)
        else:
            tools_dir = str(Path(__file__).resolve().parent)
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            spawn = multiprocessing.get_context("spawn")
            initargs = (
                str(src.resolve()),
                vox,
                cs,
                args.ct_url,
                args.cache,
                args.threads,
                opts,
                args.device,
            )
            with ProcessPoolExecutor(
                nw, mp_context=spawn, initializer=_init_worker, initargs=initargs
            ) as ex:
                running = {}
                it = iter(pending)
                while True:
                    while len(running) < 2 * nw:  # bounded: the parent queues no block data
                        k = next(it, None)
                        if k is None:
                            break
                        running[ex.submit(_block_job, blocks[k])] = k
                    if not running:
                        break
                    fut = next(as_completed(running))
                    k = running.pop(fut)
                    res = fut.result()
                    if ckpt is not None:
                        _save_block(ckpt / f"block_{k:07d}.npz", res)
                    apply(res)
        _SHARED.clear()
    ct = None if args.no_cache else U8Zarr(args.ct_url, args.cache, args.offline, args.threads)
    if ct is not None:
        ct.device = args.device
    for lo in range(0, 0 if args.no_cache else len(todo), 20000):
        part = todo[lo : lo + 20000]
        rays = []
        for i in part:
            d = step[i] / sn[i]
            t = t_all[off[i] : off[i + 1]] * sn[i] / cs
            o = store["ray_origin_zyx"][i].astype(np.float64) / cs
            rays.append((i, o, d, t, gap_um[i] / (vox * cs)))
        for i, nt, mv in _move_rays(ct, rays, *opts):
            if nt is None:
                keep[i] = False
                continue
            new_t[off[i] : off[i + 1]] = nt * cs / sn[i]
            moved += mv
        print(f"snapped {min(lo + 20000, len(todo))}/{len(todo)} rays", file=sys.stderr, flush=True)
    # write the kept rays (origins unchanged, crossings moved along their own ray)
    lengths = np.diff(off)[keep]
    sel = np.repeat(keep, np.diff(off))
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    tmp = out.with_name(out.name + ".partial")
    (tmp / "shard_0").mkdir(parents=True)
    arrays = dict(
        ray_origin_zyx=store["ray_origin_zyx"][keep],
        ray_step_zyx=store["ray_step_zyx"][keep],
        crossing_offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64),
        crossing_t=new_t[sel].astype(np.float32),
        crossing_level=store["crossing_level"][sel],
        seed_winding=store["seed_winding"][keep],
    )
    desc = {k: sc._save(tmp / "shard_0", k, v) for k, v in arrays.items()}
    if (src / "confidence").is_dir():
        (tmp / "confidence").mkdir()
        for f in (src / "confidence").glob("*.npy"):
            np.save(tmp / "confidence" / f.name, np.load(f)[keep])
    manifest = dict(
        {k: v for k, v in man.items() if k not in ("shards", "fingerprint")},
        export_mode="ct-snapped",
        num_rays=int(keep.sum()),
        num_crossings=int(lengths.sum()),
        crossings_per_ray=dict(
            min=int(lengths.min()) if len(lengths) else 0,
            max=int(lengths.max()) if len(lengths) else 0,
        ),
        shards=[dict(name="shard_0", arrays=desc)],
    )
    manifest["source_attributes"] = dict(
        man.get("source_attributes", {}),
        snapped_from=str(src),
        snapped_from_fingerprint=man["fingerprint"],
        ct_snap=dict(
            ct_url=args.ct_url,
            mode="phase" if args.phase else "crossing",
            window=args.window,
            sigma_vx=args.sigma_vx,
            min_gap_um=args.min_gap_um,
            max_angle_deg=args.max_angle_deg,
            rays=args.rays,
        ),
    )
    if args.fit_voxel_um is not None:  # recorded only when given, so later tools keep the unit
        manifest["source_attributes"]["fit_voxel_um"] = vox
    if args.ct_scale != 1.0:  # recorded only when set, so earlier stores keep their fingerprint
        manifest["source_attributes"]["ct_snap"]["ct_scale"] = args.ct_scale
    manifest["fingerprint"] = sc.manifest_fingerprint(manifest)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(
        json.dumps(
            dict(
                output=str(out),
                rays_in=n,
                rays=int(keep.sum()),
                crossings=int(lengths.sum()),
                rays_snapped=int(len(todo)),
                crossings_moved=int(moved),
            )
        )
    )


if __name__ == "__main__":
    main()
