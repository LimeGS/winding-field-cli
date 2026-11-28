"""Write the 98 level requests (W -127..-30) of the converged 175A fine field (run2, sweep 10).

The HF copy of the field has no FIELD.json, so the request is fixed here: it is the published
one (surfaces/W<w>/config.json in LimeGS/175A-fine-winding-field: same geometry, calibration
text and execution block), with only field.path changed. With it, a re-extraction of W -66 on
another machine gave an OBJ byte-identical to the published one (2026-11-28). Refuses any
other checkpoint.

Usage: python -I configs_175a.py FIELD/CHECKPOINT.json OUT
Writes OUT/LEVELS.json and OUT/configs/W<w>.json.
"""

import hashlib
import json
import sys
from pathlib import Path

CHECKPOINT_SHA256 = "28ba38d31b2acd114d3df4ae26a7db4b97e0c565adbb219a250240862f0cfab7"
W_MIN, W_MAX = -127, -30
SHEET_STEP = 1.0
GEOMETRY = {
    "calibration": "run2 sweep-10 field W (sheet_step 1)",
    "frame": "55bd9f9ee7fe3a6e01b8bcccf9f7e9c8d9cc3b69ac05319a84c6643016dcad65",
    "origin_xyz": [8570.880000000001, 18524.16, 12856.320000000002],
    "shape_zyx": [2500, 1616, 1928],
    "sheet_step": SHEET_STEP,
    "spacing_xyz": [34.56, 34.56, 34.56],
    "voxel_um": 1.0,
}
EXECUTION = {"tile": 128, "level_batch": 1, "mesh_bytes": 8589934592}


def main(checkpoint, out):
    checkpoint, out = Path(checkpoint).resolve(), Path(out)
    got = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if got != CHECKPOINT_SHA256:
        raise SystemExit(
            f"{checkpoint}: sha256 {got} is not the converged field {CHECKPOINT_SHA256}"
        )
    levels = list(range(W_MIN, W_MAX + 1))
    (out / "configs").mkdir(parents=True, exist_ok=True)
    field = dict(kind="chunks", path=str(checkpoint), sha256=got, support_policy="observed")
    for w in levels:
        request = dict(
            schema="winding-surfaces-v1",
            field=field,
            geometry=GEOMETRY,
            levels=[w * SHEET_STEP],
            execution=EXECUTION,
        )
        (out / "configs" / f"W{w}.json").write_text(json.dumps(request, indent=1))
    (out / "LEVELS.json").write_text(
        json.dumps(
            dict(sheet_step=SHEET_STEP, W=levels, count=len(levels), checkpoint_sha256=got),
            indent=1,
        )
    )
    print(json.dumps(dict(levels=len(levels), W_min=levels[0], W_max=levels[-1])))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
