"""Benchmark synthetic box assignment, or compare SQLite planning with --compare-split."""

import argparse
import json
from time import perf_counter

import numpy as np

from winding_field.afv_index import membership
from winding_field.scroll import tile_ranges


def compare_split():
    import itertools
    import sqlite3
    import tempfile
    from pathlib import Path

    from avf_spline_generator.afv import export_afv
    from winding_field import afv_index, scroll
    from winding_field.util import atomic_json

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        afv = root / "a.afv"
        shape = (512, 512, 512)
        geom = root / "g.json"
        geom.write_text(
            json.dumps(dict(source="ct", origin_xyz_um=[0] * 3, spacing_xyz_um=[1] * 3))
        )
        rng = np.random.default_rng(42)
        n = 25000
        pts = rng.uniform(1, 491, size=(n, 3))
        export_afv(
            ((2, (np.stack((p, p + 16)) - 0.5) / 2) for p in pts),
            afv,
            voxel_um=9.0,
            origin_xyz=[0] * 3,
            volume_shape=shape,
        )
        axes = [scroll.tile_ranges(i, 128, 32) for i in shape]
        boxes = {
            str(i): np.array([r["nodes"] for r in box]).T[:, ::-1]
            for i, box in enumerate(itertools.product(*axes))
        }
        start = perf_counter()
        scroll.split_afv(afv, boxes, root / "legacy", 2, geometry_path=geom)
        old = perf_counter() - start
        start = perf_counter()
        data = afv_index.inventory(afv)
        doc = dict(
            ct=dict(identity_sha256="test"),
            grid=dict(origin_zyx_um=[0] * 3, spacing_um=1),
            tiles=[dict(id=tid) for tid in boxes],
            run_args=["--fibres", str(afv), "--fibres-geometry", str(geom)],
        )
        info = scroll._afv_geometry_and_bounds(afv, geom, inventory=data)
        afv_index.write_index(root, doc, data, axes, info, geom)
        atomic_json(root / "TILES.json", doc)
        new = perf_counter() - start
        index = afv_index.Index(root, doc)
        for t in doc["tiles"]:
            with index.select(t), sqlite3.connect(root / "legacy" / (t["id"] + ".afv")) as db:
                assert index.selected.tolist() == [
                    i for (i,) in db.execute("SELECT id FROM fibers ORDER BY id")
                ]
        print(
            json.dumps(
                dict(
                    fibres=n,
                    tiles=len(boxes),
                    old=old,
                    new=new,
                    factor=old / new,
                    old_bytes=sum(p.stat().st_size for p in (root / "legacy").glob("*.afv")),
                    new_bytes=(root / "FIBRES.i64").stat().st_size
                    + (root / "TILES.json").stat().st_size,
                )
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fibres", type=int, default=1_296_218)
    parser.add_argument("--checks", type=int, default=32)
    parser.add_argument(
        "--compare-split",
        action="store_true",
        help="Compare 25,000 synthetic fibers on 64 tiles, including file writes",
    )
    args = parser.parse_args()
    if args.compare_split:
        return compare_split()
    rng = np.random.default_rng(42)
    shape = [2670, 1578, 1727]
    grid = dict(origin_zyx_um=[0] * 3, spacing_um=34.56)
    axes = [tile_ranges(n, 128, 32) for n in shape]
    tiles = tuple(map(len, axes))
    lo = rng.uniform(0, 4 * (np.array(shape[::-1]) - 1), (args.fibres, 3))
    hi = lo + rng.uniform(0, 48, lo.shape)
    ids = rng.permutation(len(lo))
    start = perf_counter()
    parts, blocks = membership(
        dict(ids=ids, lo=lo, hi=hi), axes, grid, np.zeros(3), np.full(3, 8.64)
    )
    elapsed = perf_counter() - start
    sample = rng.choice(len(parts), min(args.checks, len(parts)), replace=False)
    for k in sample:
        corners = np.array(
            [axis[i]["nodes"] for axis, i in zip(axes, np.unravel_index(k, tiles))]
        ).T[:, ::-1]
        lower, upper = corners * 4
        mask = np.all((lo <= upper + 8) & (hi >= lower - 8), axis=1)
        actual = np.concatenate(parts[k]) if parts[k] else []
        np.testing.assert_array_equal(actual, np.sort(ids[mask]))
    print(
        json.dumps(
            dict(
                fibres=len(lo),
                tiles=len(parts),
                assignments=int(blocks.sum()),
                index_bytes=int(blocks.sum()) * 8,
                assignment_seconds=round(elapsed, 3),
                verified_tiles=len(sample),
            )
        )
    )


if __name__ == "__main__":
    main()
