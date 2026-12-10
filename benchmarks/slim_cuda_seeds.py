from pathlib import Path
import json
import time
import numpy as np
from winding_field.flattening.native_global import _prepare, _unchecked
from winding_field.flattening.obj import write_obj
import argparse

parser = argparse.ArgumentParser(description="Prepare native whole-sheet SLIM seeds")
parser.add_argument("--seeds", type=Path, required=True)
args = parser.parse_args()
root = args.seeds
for tag in ("1447", "0306B"):
    v = []
    f = []
    for line in (root / f"{tag}.obj").read_text().splitlines():
        t = line.split()
        if t[0] == "v":
            v.append(list(map(float, t[1:4])))
        elif t[0] == "f":
            f.append([int(s.split("/")[0]) - 1 for s in t[1:]])
    t = time.perf_counter()
    result = _prepare(np.asarray(v), np.asarray(f), True, _unchecked)
    elapsed = time.perf_counter() - t
    assert "error" not in result, result.get("error")
    cut = result.pop("cut")
    seed = result.pop("seed")
    path = root / f"{tag}-native.obj"
    with path.open("x") as out:
        write_obj(out, cut["vertices"], cut["faces"], seed)
    summary = dict(
        initialization=result["initialization"],
        seconds=elapsed,
        vertices=len(cut["vertices"]),
        faces=len(cut["faces"]),
    )
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(tag, summary, flush=True)
