"""Make a reproducible seeded OBJ from a public papyrus tifxyz crop for native A/B."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import tifffile

from winding_field.flattening.obj import write_obj


PREFIX = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SURFACES = {
    "1447": "PHerc1447/segments/20260928183144-w060/mesh/20260928183144-on-20250521151220-8.64um.tifxyz",
    "0306B": "PHerc0306B/segments/20261028110559-w074own_touchup_V5Rc/mesh/20261028110559-on-20250521133212-8.64um.tifxyz",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surface", choices=SURFACES)
    p.add_argument("output", type=Path)
    p.add_argument("--side", type=int, default=97)
    a = p.parse_args()
    url = PREFIX + SURFACES[a.surface]
    names = ["meta.json", "x.tif", "y.tif", "z.tif"]

    def read(name):
        with urlopen(url + "/" + name, timeout=60) as stream:
            return stream.read()

    with ThreadPoolExecutor(4) as pool:
        meta, *planes = list(pool.map(read, names))
    scale = np.asarray(json.loads(meta)["scale"], dtype=float)
    xyz = np.stack([tifffile.imread(BytesIO(b)) for b in planes], axis=-1).astype(float)
    n = a.side
    if not 2 <= n <= min(xyz.shape[:2]):
        p.error("side outside the source grid")
    if scale.shape != (2,) or not np.isfinite(scale).all() or min(scale) <= 0:
        raise ValueError("invalid source scale")
    valid = np.isfinite(xyz).all(axis=2) & (xyz >= 0).all(axis=2)
    quads = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    # Most complete window, lexicographic first on ties. No UV or ink result is used.
    integral = np.pad(quads.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    k = n - 1
    counts = integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]
    r, c = map(int, np.unravel_index(np.argmax(counts), counts.shape))
    rr, cc = np.where(quads[r : r + k, c : c + k])
    if not len(rr):
        raise ValueError("crop contains no valid quads")
    tl = rr * n + cc
    faces = np.stack(
        [np.column_stack((tl + n, tl, tl + 1)), np.column_stack((tl + n, tl + 1, tl + n + 1))],
        axis=1,
    ).reshape(-1, 3)
    indices, remap = np.unique(faces, return_inverse=True)
    faces = remap.reshape(-1, 3)
    # Native 8.64 µm CT voxels. The UV seed is the crop's original grid in µm.
    vertices = xyz[r : r + n, c : c + n].reshape(-1, 3)[indices] * 8.64
    uv = np.column_stack((indices % n, indices // n)) * 8.64 / scale
    with a.output.open("x") as stream:
        write_obj(stream, vertices, faces, uv)
    print(
        json.dumps(
            dict(
                source=url,
                source_sha256={
                    name: sha256(b).hexdigest() for name, b in zip(names, [meta, *planes])
                },
                scale=scale.tolist(),
                origin_rc=[r, c],
                side=n,
                vertices=len(vertices),
                faces=len(faces),
                input_sha256=sha256(a.output.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
