#!/usr/bin/env python3
"""Load a crossing store with villa's own reader and sample pairs from it.

    python tools/check_spiral_store.py STORE --villa /path/to/villa [--umbilicus umbilicus.json]

Needs a villa checkout (spiral-fitting/winding_supervision.py, pinned at fef8429 by
docs/SPIRAL-CROSSINGS.md) and torch. Prints one JSON line: ray/crossing counts, inward
rays when an umbilicus is given, and the target distribution of 1000 sampled pairs.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def umbilicus_lookup(path):
    points = json.loads(Path(path).read_text())
    if isinstance(points, dict):
        points = points.get("points", points.get("control_points", []))
    xyz = np.asarray(
        [[p["x"], p["y"], p["z"]] if isinstance(p, dict) else p for p in points], float
    )
    xyz = xyz[np.argsort(xyz[:, 2])]

    def z_to_yx(z):
        z = np.asarray(z, float)
        return np.stack(
            [np.interp(z, xyz[:, 2], xyz[:, 1]), np.interp(z, xyz[:, 2], xyz[:, 0])], -1
        )

    return z_to_yx


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("store")
    parser.add_argument("--villa", required=True, help="villa checkout root")
    parser.add_argument("--umbilicus", help="umbilicus.json in fit voxels (x, y, z keys)")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.villa) / "spiral-fitting"))
    import torch
    import winding_supervision as ws

    lookup = umbilicus_lookup(args.umbilicus) if args.umbilicus else None
    store = ws.load_winding_inference_store(args.store, "cpu", z_to_umbilicus_yx=lookup)
    gen = torch.Generator().manual_seed(0)
    relative = store.sample_relative(1000, 1, 8, generator=gen)
    adjacent = store.sample_adjacent(1000, generator=gen)
    print(
        json.dumps(
            dict(
                reader="villa winding_supervision.WindingInferenceStore",
                fingerprint=store.fingerprint,
                inward_rays=store.num_inward_rays,
                relative_targets=np.unique(relative["target"].abs().numpy(), return_counts=True)[
                    0
                ].tolist(),
                adjacent_targets=sorted(set(adjacent["target"].abs().numpy().tolist())),
            )
        )
    )


if __name__ == "__main__":
    main()
