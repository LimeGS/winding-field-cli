"""Benchmark fresh solves through the native CLI adapter and whole-sheet phase."""

from pathlib import Path
import argparse
import hashlib
import json
import os
import statistics
import time
import numpy as np
from winding_field.flattening.flatboi import solve_batch
from winding_field.flattening.slim_cuda import Backend, identity
from winding_field.flattening.native_charts import solver_identity
from winding_field.flattening.native_global import flatten_sheet
from winding_field.native_store import Journal
from winding_field.surface_mesh import import_mesh, MeshReader
from winding_field.util import file_sha

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--seeds", required=True, type=Path)
parser.add_argument("--reference-app", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--repeats", default=3, type=int)
args = parser.parse_args()
if args.repeats < 1:
    parser.error("--repeats must be positive")
seeds = args.seeds.resolve()
out = args.output.resolve()
out.mkdir(exist_ok=False)
os.environ.update(
    PASTIX_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    WANDB_DISABLED="true",
)
os.environ.pop("WINDING_FLATBOI_PREVIEW64", None)
reference = args.reference_app.resolve()
os.environ["WINDING_FLATBOI_APP_RUN"] = str(reference)


def mesh(path):
    v = []
    uv = []
    faces = []
    corner = []
    for line in path.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            v.append(list(map(float, t[1:4])))
        elif t[0] == "vt":
            uv.append(list(map(float, t[1:3])))
        elif t[0] == "f":
            faces.append([int(s.split("/")[0]) - 1 for s in t[1:]])
            corner.append([int(s.split("/")[1]) - 1 for s in t[1:]])
    v = np.array(v)
    f = np.array(faces, dtype=np.int64)
    seed = np.zeros((len(v), 2))
    tex = np.array(uv)
    seed[f.ravel()] = tex[np.array(corner).ravel()]
    return v, f, seed


def quality(v, f, uv):
    tri = v[f]
    edge = tri[:, 1] - tri[:, 0]
    other = tri[:, 2] - tri[:, 0]
    length = np.linalg.norm(edge, axis=1)
    area = np.linalg.norm(np.cross(edge, other), axis=1)
    height = area / length
    along = np.einsum("ij,ij->i", edge, other) / length
    du = uv[f[:, 1]] - uv[f[:, 0]]
    dv = uv[f[:, 2]] - uv[f[:, 0]]
    j = np.stack(
        (du / length[:, None], (dv - du * (along / length)[:, None]) / height[:, None]),
        axis=2,
    )
    determinant = np.linalg.det(j)
    singular = np.linalg.svd(j, compute_uv=False)
    return dict(
        energy=float(np.sum(area * np.sum(singular**2 + singular**-2, axis=1)) / (area.sum() / 2)),
        inverted=int((determinant <= 0).sum()),
        min_det=float(determinant.min()),
        max_stretch=float(singular.max()),
        min_stretch=float(singular.min()),
    )


results = {"native_solve": {}, "whole_sheet": {}}
# First GPU call includes CuPy import, runtime setup, and first analysis.
v, f, seed = mesh(seeds / "1447.obj")
t = time.perf_counter()
cold, receipt = solve_batch([(v, f, seed)], Backend())
results["cold_gpu_solve_s"] = time.perf_counter() - t
results["identity"] = identity()
print("Cold first solve", results["cold_gpu_solve_s"], flush=True)
for tag in ("1447", "0306B", "1447-native", "0306B-native"):
    v, f, seed = mesh(seeds / (tag + ".obj"))
    rows = []
    gpu_hashes = []
    baseline = None
    for rep in range(args.repeats):
        order = ["historical", "cuda"] if rep % 2 == 0 else ["cuda", "historical"]
        for name in order:
            t = time.perf_counter()
            uvs, receipt = solve_batch(
                [(v, f, seed)], reference if name == "historical" else Backend()
            )
            seconds = time.perf_counter() - t
            uv = uvs[0]
            if name == "historical":
                baseline = uv
            if name == "cuda":
                gpu_hashes.append(hashlib.sha256(uv.tobytes()).hexdigest())
            np.save(out / f"{tag}-{name}-{rep}.npy", uv)
            rows.append(
                dict(
                    rep=rep,
                    backend=name,
                    seconds=seconds,
                    receipt=receipt,
                    quality=quality(v, f, uv),
                )
            )
    gpu = np.load(out / f"{tag}-cuda-{args.repeats - 1}.npy")
    delta = abs(gpu - baseline)
    med = {
        name: statistics.median(r["seconds"] for r in rows if r["backend"] == name)
        for name in ("historical", "cuda")
    }
    results["native_solve"][tag] = dict(
        vertices=len(v),
        faces=len(f),
        rows=rows,
        median_s=med,
        speedup=med["historical"] / med["cuda"],
        max_abs_uv=float(delta.max()),
        rms_uv=float(np.sqrt(np.mean(delta**2))),
        gpu_repeatable=len(set(gpu_hashes)) == 1,
        relative_final_energy=abs(rows[-1]["quality"]["energy"] - rows[-2]["quality"]["energy"])
        / rows[-1]["quality"]["energy"],
    )
    (out / "measurements.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    print("Native", tag, med, results["native_solve"][tag]["max_abs_uv"], flush=True)

for tag in ("1447", "0306B"):
    v, f, _ = mesh(seeds / (tag + ".obj"))
    original = out / (tag + "-source.npz")
    np.savez(original, vertices_xyz=v, faces=f)
    mroot = out / (tag + "-mesh")
    imported = import_mesh(
        {"path": str(original), "sha256": file_sha(original)},
        mroot,
        dict(
            frame="physical-um",
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[int(v[:, i].max()) + 3 for i in (2, 1, 0)],
            voxel_um=1.0,
            sheet_step=1.0,
        ),
    )
    assert imported["status"] == "MESH_READY"
    runs = []
    for rep in range(args.repeats):
        order = ["historical", "cuda"] if rep % 2 == 0 else ["cuda", "historical"]
        for name in order:
            os.environ["WINDING_SLIM_BACKEND"] = "flatboi" if name == "historical" else "cuda"
            t = time.perf_counter()
            ident = solver_identity("slim")
            folder = out / f"sheet-{tag}-{name}-{rep}"
            with (
                MeshReader(mroot) as reader,
                Journal(folder, ident, seconds=1200) as store,
            ):
                report = flatten_sheet(reader, store, 512, native_recipe=ident["recipe"])
                count = store.db.execute(
                    "SELECT count(*) FROM charts WHERE status='MAPPED'"
                ).fetchone()[0]
                mapped = sum(
                    row[0]
                    for row in store.db.execute("SELECT faces FROM charts WHERE status='MAPPED'")
                )
            seconds = time.perf_counter() - t
            (out / f"sheet-report-{tag}-{name}-{rep}.json").write_text(json.dumps(report, indent=2))
            runs.append(
                dict(
                    rep=rep,
                    backend=name,
                    seconds=seconds,
                    phase_seconds=report.get("seconds"),
                    mapped_charts=count,
                    mapped_faces=mapped,
                    report=report,
                )
            )
            print("Sheet", tag, name, rep, seconds, mapped, flush=True)
    med = {
        name: statistics.median(r["seconds"] for r in runs if r["backend"] == name)
        for name in ("historical", "cuda")
    }
    results["whole_sheet"][tag] = dict(
        rows=runs, median_s=med, speedup=med["historical"] / med["cuda"]
    )
    (out / "measurements.json").write_text(json.dumps(results, indent=2, allow_nan=False))
print("QUALIFICATION_COMPLETE", flush=True)
