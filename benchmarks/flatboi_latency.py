"""Compare fresh native Flatboi solves on the same seeded OBJ, including native I/O.

Run with PYTHONPATH=src. An executable named AppRun dispatches its flatboi subcommand.
The JSON contains every observation, including exact-output mismatches.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import threading
import time

import numpy as np

from winding_field.flattening.obj import write_obj


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_sheet(path, size):
    r, c = np.mgrid[:size, :size]
    u, v = c.ravel() / (size - 1), r.ravel() / (size - 1)
    # A strip bent out of plane with a smooth, locally anisotropic UV seed.
    xyz = np.column_stack((u, v, 0.12 * np.sin(5 * u) * np.cos(3 * v))) * (size - 1)
    uv = np.column_stack((u + 0.05 * np.sin(4 * v), v * (1 + 0.08 * u))) * (size - 1)
    corners = (r[:-1, :-1] * size + c[:-1, :-1]).ravel()
    faces = np.concatenate(
        (
            np.column_stack((corners, corners + 1, corners + size)),
            np.column_stack((corners + size, corners + 1, corners + size + 1)),
        )
    )
    with path.open("w") as stream:
        write_obj(stream, xyz, faces, uv)


def run(executable, mesh, iterations, tolerance, extra_args, timeout):
    dispatch = ["flatboi"] if executable.name == "AppRun" else []
    env = dict(
        os.environ,
        PASTIX_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        WANDB_DISABLED="true",
    )
    with tempfile.TemporaryDirectory(prefix="wf-slim-") as folder:
        work = Path(folder)
        # Staging is outside the native timer for every backend.
        shutil.copyfile(mesh, work / "mesh.obj")
        command = [
            str(executable),
            *dispatch,
            "mesh.obj",
            str(iterations),
            "symmetric_dirichlet",
            f"--tol={tolerance:g}",
            *extra_args,
        ]
        start = time.perf_counter()
        proc = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        marks, lines = {}, []

        def read():
            for line in proc.stdout:
                elapsed = time.perf_counter() - start
                lines.append(line.rstrip())
                if line.startswith("PROGRESS 0/"):
                    marks["start_iterations"] = elapsed
                if line.startswith("Final stretch --"):
                    marks["finish_iterations_and_metrics"] = elapsed
                if line.startswith("Wrote:") and "mesh_flatboi.obj" in line:
                    marks["wrote_obj"] = elapsed

        reader = threading.Thread(target=read)
        reader.start()
        watchdog = threading.Timer(timeout, proc.kill)
        watchdog.start()
        try:
            proc.wait()
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            reader.join()
            proc.stdout.close()
        # Use the final emitted record time only for phase boundaries, wall clock for latency.
        elapsed = time.perf_counter() - start
        log = "\n".join(lines)
        if proc.returncode or "Negative diagonal term" in log or "No per-corner UVs" in log:
            raise RuntimeError(f"{executable} native failure ({proc.returncode}): {log[-2500:]}")
        energies = work / "mesh_energies_flatboi.txt"
        history = np.atleast_1d(np.loadtxt(energies))
        if (
            len(history) < 2
            or not np.isfinite(history).all()
            or (np.diff(history) > 1e-7 * np.maximum(1.0, history[:-1])).any()
        ):
            raise ValueError("invalid energy history")
        return dict(
            wall_s=elapsed,
            marks_s=marks,
            steps=len(history) - 1,
            converged="Converged:" in log,
            obj_sha256=sha(work / "mesh_flatboi.obj"),
            energy_sha256=sha(energies),
            energy_last=float(history[-1]),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--candidate-arg", action="append", default=[])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--mesh", type=Path, help="seeded, triangulated OBJ; same units as Flatboi")
    source.add_argument("--grid", type=int)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (
        a.repeats < 1
        or a.iterations < 1
        or a.timeout <= 0
        or a.tol < 0
        or (a.grid is not None and a.grid < 2)
        or (a.candidate_arg and not a.candidate)
    ):
        p.error("invalid benchmark settings")
    runners = {"reference": a.reference.resolve()}
    if a.candidate:
        runners["candidate"] = a.candidate.resolve()
    meta = {}
    for name, exe in runners.items():
        binary = exe.parent / "usr/bin/flatboi" if exe.name == "AppRun" else exe
        meta[name] = dict(path=str(exe), executable_sha256=sha(exe), binary_sha256=sha(binary))
    with tempfile.TemporaryDirectory() as temp:
        mesh = a.mesh or Path(temp) / "sheet.obj"
        if a.grid:
            make_sheet(mesh, a.grid)
        results = []
        for rep in range(a.repeats):
            order = list(runners) if rep % 2 == 0 else list(reversed(runners))
            for name in order:
                record = run(
                    runners[name],
                    mesh,
                    a.iterations,
                    a.tol,
                    a.candidate_arg if name == "candidate" else [],
                    a.timeout,
                )
                results.append(dict(backend=name, rep=rep, **record))
        med = {
            name: statistics.median(row["wall_s"] for row in results if row["backend"] == name)
            for name in runners
        }
        signatures = {
            (r["obj_sha256"], r["energy_sha256"], r["steps"], r["converged"]) for r in results
        }
        report = dict(
            host=platform.platform(),
            machine=platform.machine(),
            effective_threads=1,
            executables=meta,
            mesh_sha256=sha(mesh),
            synthetic_grid=a.grid,
            iterations=a.iterations,
            tolerance=a.tol,
            candidate_args=a.candidate_arg,
            records=results,
            median_wall_s=med,
            all_exact=len(signatures) == 1,
        )
        if a.candidate:
            report["speedup_medians"] = med["reference"] / med["candidate"]
        with a.output.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in ("median_wall_s", "all_exact", "speedup_medians")
                    if k in report
                }
            )
        )
        if len(signatures) != 1:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
