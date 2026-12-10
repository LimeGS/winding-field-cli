"""Symmetric-Dirichlet SLIM with resident FP64 GPU state and cuDSS factorization."""

from pathlib import Path
import time
import numpy as np
from ._cudss import Factor, library

_MODULE = None


def kernels():
    import cupy as cp

    global _MODULE
    if _MODULE is None:
        _MODULE = cp.RawModule(
            code=Path(__file__).with_name("slim_cuda.cu").read_text(),
            options=("--std=c++11", "--fmad=false"),
        )
    return {
        name: _MODULE.get_function(name)
        for name in (
            "local_step",
            "assemble_matrix",
            "assemble_rhs",
            "flip_step",
            "energy_faces",
            "trial_uv",
        )
    }


def prepare(vertices, faces):
    n = len(vertices)
    nf = len(faces)
    tri = vertices[faces]
    first = tri[:, 1] - tri[:, 0]
    second = tri[:, 2] - tri[:, 0]
    length = np.linalg.norm(first, axis=1)
    area = np.linalg.norm(np.cross(first, second), axis=1)
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("SLIM requires finite nondegenerate triangles")
    height = area / length
    projection = np.einsum("ij,ij->i", first, second) / length
    grad = np.stack(
        (
            -1 / length,
            (projection - length) / (length * height),
            1 / length,
            -projection / (length * height),
            np.zeros(nf),
            1 / height,
        ),
        axis=1,
    )
    dofs = (2 * faces[:, :, None] + np.arange(2)).reshape(nf, 6)
    row = []
    col = []
    refs = []
    face_ids = np.arange(nf, dtype=np.int64)
    for i in range(6):
        for j in range(6):
            select = dofs[:, i] <= dofs[:, j]
            row.append(dofs[select, i])
            col.append(dofs[select, j])
            refs.append((face_ids[select] * 9 + (i // 2) * 3 + j // 2).astype(np.int32))
    # Isolated vertices still receive the proximal diagonal.
    row.append(np.arange(2 * n))
    col.append(np.arange(2 * n))
    refs.append(np.full(2 * n, -1, dtype=np.int32))
    row = np.concatenate(row)
    col = np.concatenate(col)
    refs = np.concatenate(refs)
    key = row.astype(np.int64) * (2 * n) + col
    order = np.argsort(key, kind="stable")
    key = key[order]
    refs = refs[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1].astype(np.int32)
    row = (key[starts] // (2 * n)).astype(np.int32)
    col = (key[starts] % (2 * n)).astype(np.int32)
    offsets = np.r_[starts, len(refs)].astype(np.int32)
    csr = np.r_[0, np.bincount(row, minlength=2 * n).cumsum()].astype(np.int32)
    rhs_order = np.argsort(faces.ravel(), kind="stable").astype(np.int32)
    rhs_offsets = np.r_[0, np.bincount(faces.ravel(), minlength=n).cumsum()].astype(np.int32)
    return grad, area, offsets, refs, row, col, csr, rhs_offsets, rhs_order


def solve(
    vertices, faces, seed, iterations=200, tolerance=1e-6, profile=False, check=None, timeout=1800.0
):
    library()
    import cupy as cp

    start = time.perf_counter()
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if faces.dtype.kind not in "iu" or (faces.size and faces.max() >= np.iinfo(np.int32).max):
        raise ValueError("CUDA SLIM requires 32-bit vertex indices")
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    seed = np.ascontiguousarray(seed, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Expected XYZ vertices and indexed triangles")
    n = len(vertices)
    nf = len(faces)
    if 21 * nf + 2 * n >= np.iinfo(np.int32).max:
        raise ValueError("Mesh exceeds the CUDA SLIM 32-bit sparse-index capacity")
    if not nf or seed.shape != (n, 2) or not np.isfinite(seed).all():
        raise ValueError("Invalid seed")
    if np.any(faces < 0) or np.any(faces >= n):
        raise ValueError("Face index outside vertex array")
    if not np.isfinite(vertices).all():
        raise ValueError("Nonfinite source coordinates")
    if type(iterations) is not int or iterations < 1 or tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("Invalid SLIM iteration limit or tolerance")
    if timeout <= 0 or not np.isfinite(timeout):
        raise ValueError("Invalid SLIM time limit")
    seed_triangles = seed[faces]
    edges = seed_triangles[:, 1:] - seed_triangles[:, :1]
    seed_det = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
    if np.any(seed_det <= 0):
        raise ValueError("CUDA SLIM requires an orientation-preserving seed")
    if check is not None:
        check()
    geometry = prepare(vertices, faces)
    host_setup = time.perf_counter() - start
    functions = kernels()
    g, area, offsets, refs, rows, cols, csr, rhs_offsets, rhs_refs = map(cp.asarray, geometry)
    f = cp.asarray(faces)
    uv = cp.asarray(seed.ravel())
    trial = cp.empty_like(uv)
    solution = cp.empty_like(uv)
    rhs = cp.empty_like(uv)
    terms = cp.empty(7 * nf, dtype=cp.float64)
    values = cp.empty(len(cols), dtype=cp.float64)
    energies = cp.empty(nf, dtype=cp.float64)
    steps = cp.empty(nf, dtype=cp.float64)
    total_area = float(geometry[1].sum() / 2)
    stream = cp.cuda.get_current_stream()

    def call(name, size, *args):
        threads = size * 2 if name in {"assemble_rhs", "trial_uv"} else size
        functions[name](((threads + 255) // 256,), (256,), (np.int32(size), *args))

    def energy(current):
        call("energy_faces", nf, f, g, area, current, energies)
        return float(cp.sum(energies)) / total_area

    def assemble():
        call("local_step", nf, f, g, uv, terms)
        call("assemble_matrix", len(cols), offsets, refs, rows, cols, g, area, terms, values)
        call("assemble_rhs", n, rhs_offsets, rhs_refs, g, area, terms, uv, rhs)

    history = [energy(uv)]
    if not np.isfinite(history[0]):
        raise ValueError("Initial UV has nonfinite energy")
    assemble()
    factor = Factor(csr, cols, values, rhs, solution, stream)
    setup = time.perf_counter() - start
    events = []
    backtracks = 0
    converged = False
    try:
        loop_start = time.perf_counter()
        last_check = -float("inf")
        for iteration in range(iterations):
            now = time.perf_counter()
            # Match the native process poll interval. Journal checks include
            # filesystem scans; doing one per millisecond-scale step dominates them.
            if check is not None and now - last_check >= 0.2:
                check()
                last_check = now
            if time.perf_counter() - start > timeout:
                raise RuntimeError(f"CUDA SLIM exceeded {timeout:g} s")
            tick = []
            if profile:
                tick.append(cp.cuda.Event())
                tick[-1].record()
            if iteration:
                assemble()
            if profile:
                tick.append(cp.cuda.Event())
                tick[-1].record()
            factor.execute(4 | 1008)
            if profile:
                tick.append(cp.cuda.Event())
                tick[-1].record()
            call("flip_step", nf, f, uv, solution, steps)
            step = float(cp.min(steps))
            accepted = False
            for attempt in range(12):
                call("trial_uv", n, uv, solution, np.float64(step), trial)
                candidate = energy(trial)
                if np.isfinite(candidate) and candidate < history[-1]:
                    uv[:] = trial
                    accepted = True
                    break
                step *= 0.5
                backtracks += 1
            if not accepted:
                candidate = history[-1]
            history.append(candidate)
            if profile:
                tick.append(cp.cuda.Event())
                tick[-1].record()
                events.append(tick)
            relative = (history[-2] - history[-1]) / history[-2]
            if iteration >= 1 and 0 <= relative < tolerance:
                converged = True
                break
        factor.check_info()
        if check is not None:
            check()
        output = cp.asnumpy(uv).reshape(n, 2)
        iteration_seconds = time.perf_counter() - loop_start
        if not np.isfinite(output).all():
            raise RuntimeError("CUDA SLIM returned nonfinite UV coordinates")
        output -= output.min(axis=0)
        final_triangles = output[faces]
        edges = final_triangles[:, 1:] - final_triangles[:, :1]
        final_det = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
        if np.any(final_det <= 0):
            raise RuntimeError("CUDA SLIM returned an inverted or collapsed triangle")
        durations = {}
        if profile:
            for i, name in enumerate(("local_and_assembly", "factor_and_solve", "line_search")):
                durations[name] = (
                    sum(cp.cuda.get_elapsed_time(row[i], row[i + 1]) for row in events) / 1000
                )
        return dict(
            uv=output,
            energies=np.asarray(history),
            iterations=len(history) - 1,
            converged=converged,
            backtracks=backtracks,
            phases_s=durations,
            host_setup_s=host_setup,
            setup_s=setup,
            iteration_s=iteration_seconds,
            seconds=time.perf_counter() - start,
            nnz=len(cols),
        )
    finally:
        factor.close()


RECIPE = "cuda-resident-fp64-v1"


def identity():
    from hashlib import sha256
    from importlib.metadata import version
    import cupy as cp
    from ._cudss import library

    library()
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    source = sha256()
    for name in ("slim_cuda.py", "slim_cuda.cu", "_cudss.py"):
        source.update(Path(__file__).with_name(name).read_bytes())
    return dict(
        backend="cuda-resident",
        recipe=RECIPE,
        source_sha256=source.hexdigest(),
        cupy=version("cupy-cuda12x"),
        cudss=version("nvidia-cudss-cu12"),
        cuda_libraries={
            name: version(name)
            for name in (
                "nvidia-cublas-cu12",
                "nvidia-cuda-nvrtc-cu12",
                "nvidia-cuda-runtime-cu12",
                "nvidia-cuda-nvcc-cu12",
            )
        },
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        cuda_driver=cp.cuda.runtime.driverGetVersion(),
        gpu=device["name"].decode(),
        compute_capability=[int(device["major"]), int(device["minor"])],
        precision="float64",
        deterministic=True,
    )


class Backend:
    """Marker for the in-process native chart and whole-sheet solver."""
