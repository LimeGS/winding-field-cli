#!/usr/bin/env python3
"""Crop any crossing store to where a field is supported (and inside W bands).

    python tools/crop_spiral_store.py STORE (--run RUN | --field-config JSON) \
        --fit-voxel-um 9.6 [--w-range W0 W1 ...] --output CROPPED

Used to compare stores on equal ground: e.g. the winding model's PHercParis4 crossings
cropped to the region and W bands a winding-field export covers. A ray is split where
a crossing falls outside; pieces with fewer than ``--min-crossings`` are dropped. The
output is a ``winding_inference_crossings`` v1 store like the input.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from winding_field import spiral_crossings as sc  # noqa: E402


def read_raw(root):
    """Arrays of a store as written (all shards), checked like villa's reader."""
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("fingerprint") != sc.manifest_fingerprint(manifest):
        raise ValueError("manifest fingerprint mismatch")
    parts: dict = {}
    base = 0
    for shard in manifest["shards"]:
        arrays = {
            k: np.load(root / shard["name"] / d["file"], allow_pickle=False)
            for k, d in shard["arrays"].items()
        }
        off = arrays.pop("crossing_offsets")
        first = "crossing_offsets" not in parts
        parts.setdefault("crossing_offsets", []).append((off if first else off[1:]) + base)
        base += int(off[-1])
        for k, v in arrays.items():
            parts.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    return manifest, out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("store", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run")
    g.add_argument("--field-config")
    p.add_argument("--fit-voxel-um", type=float, required=True)
    p.add_argument("--fit-origin-um", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    p.add_argument("--w-range", type=float, nargs=2, action="append")
    p.add_argument("--min-crossings", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.run:
        source = dict(run=str(Path(args.run).resolve()))
    else:
        from winding_field.export_settings import field_request

        source = field_request(argparse.Namespace(field_config=args.field_config))
    geometry = sc._geometry(source)
    frame = sc._Frame(geometry, args.fit_voxel_um, args.fit_origin_um)
    manifest, a = read_raw(args.store)
    off = a["crossing_offsets"]
    ray = np.repeat(np.arange(len(a["ray_origin_zyx"])), np.diff(off))
    points = a["ray_origin_zyx"][ray] + a["crossing_t"][:, None] * a["ray_step_zyx"][ray]
    nodes = frame.um_to_node(frame.fit_to_um(points.astype(float)))
    keep = np.zeros(len(points), bool)
    base = np.floor(nodes).astype(np.int64)
    shape = np.asarray(frame.shape_zyx)
    inside = np.all((base >= 0) & (base + 1 < shape), axis=1)
    # read the field once per occupied 64^3 chunk of nodes
    with sc._open(source) as field:
        chunk = 64
        idx = np.flatnonzero(inside)
        keys = base[idx] // chunk
        # group points by chunk with one sort (a mask per chunk is quadratic)
        order = np.lexsort(keys.T[::-1])
        idx, keys = idx[order], keys[order]
        starts = np.flatnonzero(np.r_[True, np.any(np.diff(keys, axis=0) != 0, axis=1)])
        for s, e in zip(starts, np.r_[starts[1:], len(idx)]):
            sel, key = idx[s:e], keys[s]
            lo = key * chunk
            hi = np.minimum(lo + chunk + 1, shape)
            values, valid = field.read(lo.tolist(), hi.tolist())
            w, ok = sc._trilinear(
                values / frame.sheet_step, valid & np.isfinite(values), nodes[sel] - lo
            )
            if args.w_range:
                band = np.zeros(len(sel), bool)
                for w0, w1 in args.w_range:
                    band |= (w >= w0) & (w <= w1)
                ok &= band
            keep[sel] = ok
    rays_o, rays_s, t_out, lev_out, seed_out, offsets = [], [], [], [], [], [0]
    for r in range(len(off) - 1):
        k = keep[off[r] : off[r + 1]]
        t = a["crossing_t"][off[r] : off[r + 1]]
        lev = a["crossing_level"][off[r] : off[r + 1]]
        edges = np.flatnonzero(np.diff(np.r_[0, k.astype(np.int8), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s < args.min_crossings:
                continue
            rays_o.append(a["ray_origin_zyx"][r])
            rays_s.append(a["ray_step_zyx"][r])
            t_out.append(t[s:e])
            lev_out.append(lev[s:e])
            seed_out.append(a["seed_winding"][r])
            offsets.append(offsets[-1] + e - s)
    store = dict(
        ray_origin_zyx=np.asarray(rays_o, np.float32).reshape(-1, 3),
        ray_step_zyx=np.asarray(rays_s, np.float32).reshape(-1, 3),
        crossing_offsets=np.asarray(offsets, np.int64),
        crossing_t=np.concatenate(t_out).astype(np.float32) if t_out else np.empty(0, np.float32),
        crossing_level=np.concatenate(lev_out).astype(np.int16)
        if lev_out
        else np.empty(0, np.int16),
        seed_winding=np.asarray(seed_out, np.int16),
    )
    out = args.output
    out.mkdir(parents=True)
    (out / "shard_0").mkdir()
    arrays = {k: sc._save(out / "shard_0", k, v) for k, v in store.items()}
    cropped = dict(
        artifact_type=sc.ARTIFACT_TYPE,
        format_version=sc.FORMAT_VERSION,
        coordinate_order="zyx",
        export_mode="cropped",
        source_cache=None,
        source_attributes=dict(
            cropped_from=str(args.store.resolve()),
            cropped_from_fingerprint=manifest["fingerprint"],
            field=sc._source_identity(source),
            w_range=args.w_range,
            min_crossings=args.min_crossings,
        ),
        num_rays=len(rays_o),
        num_crossings=int(offsets[-1]),
        shards=[dict(name="shard_0", arrays=arrays)],
    )
    cropped["fingerprint"] = sc.manifest_fingerprint(cropped)
    (out / "manifest.json").write_text(json.dumps(cropped, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            dict(
                output=str(out),
                rays_in=int(len(off) - 1),
                crossings_in=int(off[-1]),
                rays=len(rays_o),
                crossings=int(offsets[-1]),
            )
        )
    )


if __name__ == "__main__":
    main()
