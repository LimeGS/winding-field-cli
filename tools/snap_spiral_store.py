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
(--fit-voxel-um equal to the level's voxel size).

    python tools/snap_spiral_store.py STORE --cache CT_CACHE --output SNAPPED [--window 0.3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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

    def __init__(self, url, cache, offline=False, threads=16):
        self.url, self.cache, self.offline, self.threads = (
            url.rstrip("/"),
            Path(cache),
            offline,
            threads,
        )
        meta = self.cache / ".zarray"
        if not meta.exists():
            if offline:
                raise SystemExit(f"--offline: {meta} missing")
            meta.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(self.url + "/.zarray", timeout=60) as r:
                meta.write_bytes(r.read())
        m = json.loads(meta.read_text())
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
        if f.exists() or f.with_suffix(".absent").exists():
            return
        if self.offline:
            raise SystemExit(f"--offline: chunk {k} not cached")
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
            except OSError:
                pass
            time.sleep(min(30, 2**attempt))
        raise SystemExit(f"fetch failed: {k}")

    def prefetch(self, keys):
        n = (self.shape + CH - 1) // CH
        keys = [k for k in keys if all(0 <= a < b for a, b in zip(k, n))]  # outside reads as 0
        with ThreadPoolExecutor(self.threads) as ex:
            list(ex.map(self.fetch, keys))

    def chunk(self, k):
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

    def sample(self, p):
        """Trilinear values at zyx points (N, 3); 0 outside the volume."""
        f = np.floor(p).astype(np.int64)
        w = p - f
        out = np.zeros(len(p))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    v = f + np.array([dz, dy, dx])
                    inside = np.all((v >= 0) & (v < self.shape), axis=1)
                    kk = v // CH
                    loc = v - kk * CH
                    vals = np.zeros(len(p))
                    for k in np.unique(kk[inside], axis=0):
                        m = inside & np.all(kk == k, axis=1)
                        vals[m] = self.chunk(tuple(int(x) for x in k))[
                            loc[m, 0], loc[m, 1], loc[m, 2]
                        ]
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


def snap_ray(ct, origin, d, t, gap_vx, window, sigma_vx):
    """New t (same order and count) for one ray, and how many crossings moved."""
    tt, pts = _ray_points(origin, d, t, gap_vx)
    prof = ct.sample(pts.reshape(-1, 3)).reshape(pts.shape[:2]).mean(0)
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


def phase_ray(ct, origin, d, t, gap_vx, window, sigma_vx):
    """New t for one ray shifted rigidly onto the CT sheets, and how many crossings moved."""
    tt, pts = _ray_points(origin, d, t, gap_vx)
    prof = ct.sample(pts.reshape(-1, 3)).reshape(pts.shape[:2]).mean(0)
    if (prof == 0).mean() > 0.2:  # outside the scanned/masked volume: leave the ray as it is
        return t, 0
    sm = gaussian_filter1d(prof, sigma_vx / DT)
    shifts = np.arange(-window * gap_vx, window * gap_vx + 1e-9, DT)
    score = [np.interp(t + s, tt, sm).mean() for s in shifts]
    best = shifts[int(np.argmax(score))]
    if abs(best) >= window * gap_vx - DT:  # no interior optimum in the window
        return t, 0
    return t + best, len(t)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("store")
    p.add_argument("--output", required=True)
    p.add_argument("--cache", required=True, help="CT chunk cache directory")
    p.add_argument("--ct-url", default=PARIS4_L2, help="u8 zarr v2 level (default PHercParis4 L2)")
    p.add_argument("--offline", action="store_true", help="read only cached CT chunks")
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
    args = p.parse_args(argv)
    src = Path(args.store)
    store = sc.load(src)
    man = store["manifest"]
    vox = float(man.get("source_attributes", {}).get("fit_voxel_um") or 9.6)
    gap_file = src / "confidence" / "median_gap_um.npy"
    off = store["crossing_offsets"].astype(np.int64)
    t_all = store["crossing_t"].astype(np.float64)
    step = store["ray_step_zyx"].astype(np.float64)
    sn = np.linalg.norm(step, axis=1)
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
    ct = U8Zarr(args.ct_url, args.cache, args.offline, args.threads)
    new_t = t_all.copy()
    moved = 0
    for lo in range(0, len(todo), 20000):
        part = todo[lo : lo + 20000]
        keys = set()
        geo = []
        for i in part:
            d = step[i] / sn[i]
            t = t_all[off[i] : off[i + 1]] * sn[i]
            _, pts = _ray_points(
                store["ray_origin_zyx"][i].astype(np.float64), d, t, gap_um[i] / vox
            )
            f = np.floor(pts.reshape(-1, 3)).astype(np.int64)
            keys.update(map(tuple, np.unique(np.r_[f, f + 1] // CH, axis=0).tolist()))
            geo.append((i, d, t))
        ct.prefetch(sorted(keys))
        snapped = []
        for i, d, t in geo:
            o = store["ray_origin_zyx"][i].astype(np.float64)
            move = phase_ray if args.phase else snap_ray
            nt, mv = move(ct, o, d, t, gap_um[i] / vox, args.window, args.sigma_vx)
            snapped.append((i, d, o, nt, mv))
        if args.max_angle_deg is not None:  # CT boxes around every (snapped) crossing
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
        for i, d, o, nt, mv in snapped:
            if args.max_angle_deg is not None:
                angles = [
                    np.degrees(np.arccos(min(1.0, abs(float(nrm @ d)))))
                    for nrm in (sheet_normal(ct, q) for q in o + nt[:, None] * d)
                    if nrm is not None
                ]
                if angles and np.median(angles) > args.max_angle_deg:
                    keep[i] = False
                    continue
            new_t[off[i] : off[i + 1]] = nt / sn[i]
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
