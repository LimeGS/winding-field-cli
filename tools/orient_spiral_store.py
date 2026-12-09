#!/usr/bin/env python3
"""Turn every ray of a crossing store outward from the umbilicus.

    python tools/orient_spiral_store.py STORE --umbilicus umbilicus.json --output ORIENTED \
        [--drop-ambiguous 0.5]

`export-spiral-crossings` points each ray toward W + 1. Where W grows toward the umbilicus (a
scroll whose W runs that way, or a region where the field is folded) the ray runs inward, and its
levels count up while the winding the spiral fit uses counts down. villa's reader flips such a ray
only when an umbilicus is configured for the fit and the ray's radius falls by more than half its
crossing span (trend < -0.5); rays that run inward more obliquely keep the wrong sign.

This tool measures the same trend, (radius at the last crossing - radius at the first) / span,
with the umbilicus given here, and reverses every ray whose trend is negative: the step is negated,
the crossings are listed from the other end with t negated, and the levels are negated, so the
ray describes the same crossing points with levels that rise outward. Nothing else moves. With
--drop-ambiguous X, rays with |trend| < X are dropped (they run along the sheets' tangent as seen
from the umbilicus, so "outward" is not defined for them).

The umbilicus is a JSON list of points (or {"points": [...]}) with x, y, z in the store's voxels,
interpolated linearly in z and held constant beyond its ends. The output is a single-shard store;
`confidence/` side files are carried, with `cut_reason` left as written for the original direction.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from winding_field import spiral_crossings as sc  # noqa: E402


def umbilicus_lookup(path):
    points = json.loads(Path(path).read_text())
    if isinstance(points, dict):
        points = points.get("points", points.get("control_points", []))
    xyz = np.asarray(
        [[p["x"], p["y"], p["z"]] if isinstance(p, dict) else p for p in points], float
    )
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise SystemExit(f"no umbilicus points in {path}")
    xyz = xyz[np.argsort(xyz[:, 2])]

    def z_to_yx(z):
        z = np.asarray(z, float)
        return np.stack(
            [np.interp(z, xyz[:, 2], xyz[:, 1]), np.interp(z, xyz[:, 2], xyz[:, 0])], -1
        )

    return z_to_yx


def radius_trend(origin, step, t, off, z_to_yx):
    """Per ray: change of radius from the first to the last crossing, per unit of path."""
    first, last = off[:-1], off[1:] - 1

    def radius(tt):
        p = origin + tt[:, None] * step
        return np.linalg.norm(p[:, 1:] - z_to_yx(p[:, 0]), axis=-1)

    span = (t[last] - t[first]) * np.linalg.norm(step, axis=-1)
    return (radius(t[last]) - radius(t[first])) / np.maximum(span, 1e-9)


def orient(store, z_to_yx, drop_ambiguous=None):
    """Arrays of the oriented store, the kept-ray mask and the rays that were reversed."""
    off = store["crossing_offsets"].astype(np.int64)
    origin = store["ray_origin_zyx"].astype(np.float64)
    step = store["ray_step_zyx"].astype(np.float64)
    t = store["crossing_t"].astype(np.float64)
    trend = radius_trend(origin, step, t, off, z_to_yx)
    flip = trend < 0
    keep = np.ones(len(flip), bool) if drop_ambiguous is None else np.abs(trend) >= drop_ambiguous
    lengths = np.diff(off)
    # index of every crossing in its output position: a reversed ray lists its own from the end
    ray = np.repeat(np.arange(len(lengths)), lengths)
    k = np.arange(off[-1]) - off[ray]
    src = np.where(flip[ray], off[ray] + lengths[ray] - 1 - k, off[ray] + k)
    sign = np.where(flip[ray], -1, 1)
    sel = keep[ray]
    arrays = dict(
        ray_origin_zyx=store["ray_origin_zyx"][keep],
        ray_step_zyx=(store["ray_step_zyx"] * np.where(flip, -1, 1)[:, None])[keep].astype(
            store["ray_step_zyx"].dtype
        ),
        crossing_offsets=np.r_[0, np.cumsum(lengths[keep])].astype(np.int64),
        crossing_t=(store["crossing_t"][src] * sign)[sel].astype(store["crossing_t"].dtype),
        crossing_level=(store["crossing_level"][src] * sign)[sel].astype(
            store["crossing_level"].dtype
        ),
        seed_winding=(store["seed_winding"] * np.where(flip, -1, 1))[keep].astype(
            store["seed_winding"].dtype
        ),
    )
    return arrays, keep, flip, trend


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("store")
    p.add_argument("--umbilicus", required=True, help="umbilicus JSON in the store's voxels")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--drop-ambiguous",
        type=float,
        default=None,
        help="also drop rays with |trend| below this (villa's own threshold is 0.5)",
    )
    args = p.parse_args(argv)
    if args.drop_ambiguous is not None and not 0 < args.drop_ambiguous <= 1:
        raise SystemExit("--drop-ambiguous must be in (0, 1]")
    src = Path(args.store)
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    store = sc.load(src)
    man = store["manifest"]
    arrays, keep, flip, trend = orient(store, umbilicus_lookup(args.umbilicus), args.drop_ambiguous)
    tmp = out.with_name(out.name + ".partial")
    (tmp / "shard_0").mkdir(parents=True)
    desc = {k: sc._save(tmp / "shard_0", k, v) for k, v in arrays.items()}
    if (src / "confidence").is_dir():
        (tmp / "confidence").mkdir()
        for f in (src / "confidence").glob("*.npy"):
            np.save(tmp / "confidence" / f.name, np.load(f)[keep])
    lengths = np.diff(arrays["crossing_offsets"])
    umb = Path(args.umbilicus)
    manifest = dict(
        {k: v for k, v in man.items() if k not in ("shards", "fingerprint")},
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
        oriented_from_fingerprint=man["fingerprint"],
        orientation=dict(
            rule="outward: radius trend from the first to the last crossing is >= 0",
            umbilicus_sha256=sc._file_sha(umb),
            drop_ambiguous=args.drop_ambiguous,
            rays_reversed=int((flip & keep).sum()),
            rays_dropped=int((~keep).sum()),
        ),
    )
    manifest["fingerprint"] = sc.manifest_fingerprint(manifest)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    print(
        json.dumps(
            dict(
                output=str(out),
                rays_in=int(len(keep)),
                rays=int(keep.sum()),
                rays_reversed=int((flip & keep).sum()),
                rays_dropped=int((~keep).sum()),
                rays_villa_would_flip=int((trend < -0.5).sum()),
                rays_inward_villa_keeps=int(((trend < 0) & (trend >= -0.5)).sum()),
                fingerprint=manifest["fingerprint"],
            )
        )
    )


if __name__ == "__main__":
    main()
