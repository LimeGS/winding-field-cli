# Resident CUDA SLIM for the native Winding Field exporter

This experimental backend implements the historical Flatboi symmetric-Dirichlet
SLIM iteration in FP64 on CUDA. It accepts small numerical differences; it does
not promise bitwise CPU equivalence. The default remains the historical CPU
backend. Integration covers the native sheet and chart exporters, including the
default `export-sheets` route through `scroll render-ct`. The separate experimental
matrix/checkpoint binaries retain their existing backend selection.

## Installation and selection

Use a Linux x86_64 NVIDIA CUDA 12-compatible host. The measured environment is Colab L4,
Python 3.12, driver 580.82.07. From this checkout:

```bash
uv pip install '.[cuda-slim]'
export WINDING_SLIM_BACKEND=cuda
# Run your existing native export command with a fresh output directory.
winding-field export-sheets --mesh-bundle /data/mesh-bundle \
  --source /data/ct.zarr --voxel-um 8.64 --level 0 \
  --pitch-um 17.28 --output /data/export-cuda
```

Use the frame, spacing, pitch and level appropriate to the actual bundle. The
example paths are placeholders. `WINDING_SLIM_BACKEND=flatboi` selects CPU again.
Optional CUDA packages are pinned in `pyproject.toml`; installing the extra does
not change the default. The kernel source ships in the Python wheel. No custom
modification of the system driver or `LD_LIBRARY_PATH` is required. Missing CUDA
or dependencies are errors when explicitly selecting this backend.

The export identity contains recipe `cuda-resident-fp64-v1`, the source SHA-256,
GPU model/architecture, driver/runtime and CuPy/cuDSS versions. A CPU export cannot
be resumed using GPU identity. Resume with the original environment or create a
new output. GPU runs were bitwise repeatable on the tested L4; this is evidence
for that environment, not a guarantee across GPUs, libraries or compilers.

## Algorithm and implementation

For triangle f, let G be its 3-by-2 intrinsic gradient, J = U_f^T G the 2-by-2
Jacobian, and R its proper polar factor. The local proxy has Q = W^T W. Its
eigenvectors are those of JJ^T and its eigenvalues are

    w(sigma)^2 = 1 + 1/sigma + 1/sigma^2 + 1/sigma^3.

The code preserves the historical overlay's special branch w=1 when
abs(sigma-1)<1e-8, and caps w to [1e-8,1e8]. This special branch differs from the
continuous mathematical limit; it is retained for compatibility. Analytic 2-by-2
operations replace the per-face general SVD. sigma_min is abs(det(J))/sigma_max
to avoid subtracting close eigenvalues.

The weighted ARAP normal equations are assembled directly:

    L[(i,c),(j,d)] += double_area[f] * Q[c,d] * dot(G[i],G[j])
    rhs[(i,c)]    += double_area[f] * dot((Q R)[c],G[i]).

Add 1e-4 to each diagonal and 1e-4 times the current UV to the RHS, preserving the
historical proximal term. The host prepares topology, fixed sparse indices and
intrinsic gradients once per solve. One vertex has two interleaved unknowns.
The upper CSR, face data, proxy coefficients, RHS, solution and line-search arrays
remain on the device across iterations. The implementation never constructs the
large rectangular proxy A or multiplies A^T A each iteration.

`slim_cuda.cu` uses deterministic gathers for each CSR coefficient and RHS entry,
without atomic accumulation. `_cudss.py` runs one symbolic analysis per fresh
mesh, then FP64 numeric factorization and solve on each iteration, with cuDSS's
deterministic mode enabled. There is no cached solution, previous-mesh factor or
previous-mesh symbolic analysis in the timings. cuDSS may perform host-side work
internally; GPU residency refers to the application's iterative arrays.

The line search evaluates the first positive triangle-area root, caps the step
at 0.8 of that root, and performs up to 12 halvings. Nonpositive trial Jacobians
have infinite energy. The returned map is independently checked finite and
orientation-preserving. Defaults remain 200 iterations and relative improvement
1e-6. Journal/cancellation callbacks run at the native process's 0.2-second poll
interval and before return; the local timeout is checked on every iteration. Reaching the iteration cap remains `converged=false`. A non-decreasing step
keeps the old iterate as in Flatboi's backtracking recipe.

The native adapter passes NumPy arrays directly and returns UV arrays; it avoids
OBJ serialization, external processes and diagnostic heatmap rasterization.
Consequently speedup over the historical executable includes removal of those
costs and is not solely the acceleration of Cholesky. Both backends still receive
identical geometry, seeds, energy objective and iteration limits.

The sheet exporter reuses the chart payload for its final UV instead of writing
the same array twice. It also groups registrations for up to 32 already-written
array files into one SQLite transaction. Each file still uses the original atomic
write/fsync path; SQLite stays synchronous FULL. Staged files count against the
scratch budget, are not readable as committed products and are recoverable after
interruption. An injected failure on the second database insertion verifies that
the first insertion rolls back too. This storage improvement applies to CPU and
GPU, so a second CPU comparison includes it as well.

## Reproduction

Generate the two fixed public crops with `benchmarks/flatboi_public_roi.py` (see
its `--help`) or use the supplied OBJ inputs and their provenance hashes. Then:

```bash
python benchmarks/slim_cuda_seeds.py --seeds /data/slim-seeds
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/slim_cuda_latency.py \
  --seeds /data/slim-seeds --reference-app /data/squashfs-root/AppRun \
  --output /data/slim-measurements --repeats 3
WINDING_REQUIRE_CUDA=1 WINDING_FLATBOI_APP_RUN=/data/squashfs-root/AppRun \
  python -m pytest tests/test_slim_cuda.py tests/test_native_store.py -q
```

The seed helper refuses to overwrite its `*-native.obj` outputs. Skip that step
when using the supplied seeds. The benchmark refuses an existing output folder.
Historical Flatboi is pinned to SHA-256
`d724cf0cc6940d7c959e36c73ed1a9a977d3b90bab60fc97d519fe370cc63f38`;
`provenance/flatboi.json` records its origin. CPU uses one PaStiX thread, as the
native CLI normally does. The benchmark alternates order and measures three fresh
solves per backend, reporting ratios of medians. It saves actual UV arrays and
recomputes energy through independent NumPy SVDs, outside the timing window.

The native timer surrounds `solve_batch`, including geometry preparation, device
transfers, sparse analysis, iterations and teardown. The first CUDA call is
reported separately. Subsequent solves reuse imported libraries and compiled
kernels, not previous numerical results. Whole-sheet wall time additionally
covers backend identity, journal open/close, the normal smoke test, topology and
seed preparation, validation, chart partitioning and durable writes. It excludes
Python interpreter startup, the preceding mesh import, CT sampling and TIFXYZ.

## Scope and limits

Measurements are two public 97-by-97 scroll crops, each 9,409 vertices and 18,432
faces, with both grid seeds and actual CLI seeds. They establish performance on
these cases, not every full scroll or every GPU. PHerc 0306B's native mean-value
seed reaches the same 200-step cap on both backends. Its output is a matched
iteration result, not a claimed converged optimum.

The GPU backend requires a positive, nondegenerate initial map. Very ill-conditioned
meshes can still fail FP64 factorization; selecting cuDSS does not resolve the
historical near-degenerate W-41 family documented in this directory. Standard
sheet fallback and geometric acceptance gates remain in use. GPU memory must
hold the sparse factors and workspaces as well as the mesh. cuDSS fill depends
on topology; the host topology admission estimate is not a proof of VRAM fit.
The fixed sparse gather layout rejects inputs exceeding signed 32-bit capacity.

A measured ratio on one GPU cannot prove a universal scientific maximum. For a
fixed implementation and workload, if time B remains outside the solver and T is
the reference total, replacing only the solver by zero work has the conditional
ceiling T/B. Changing preparation, persistence, hardware, batching or iteration
count changes B and the ceiling. The measured results must not be advertised as
100x, nor as a speedup of CT rendering, nor as bitwise CPU equality.

## Primary references

- [SLIM, Rabinovich et al., 2017](https://igl.ethz.ch/projects/slim/): original local/global proxy algorithm. The historical overlay supplies the exact compatibility recipe used here.
- [NVIDIA cuDSS documentation](https://docs.nvidia.com/cuda/cudss/latest/index.html): direct sparse GPU solver and deterministic execution support.
- [Pinned Flatboi source tree](https://github.com/ScrollPrize/villa/tree/fc25b4d1f160b494eee5e5f69726df2c1008bf26/volume-cartographer/libs/flatboi). See this directory's recovery notes for the libigl overlay and binary provenance.

Performance and numerical comparisons in the accompanying observations are our
measurements, not results claimed by these references.

## Measured results (2026-12-10, Colab L4)

Three alternating fresh solves per backend, with the GPU process initialized.
Both public crops have 18,432 faces. The CPU uses one PaStiX thread, as in the CLI.

| Input | Original CPU whole-sheet (s) | Final CUDA whole-sheet (s) | Total speedup | CPU with improved storage (s) | CUDA vs improved CPU |
|---|---:|---:|---:|---:|---:|
| PHerc 1447 | 12.935 | 1.124 | 11.51× | 12.185 | 10.84× |
| PHerc 0306B | 24.051 | 2.334 | 10.31× | 23.389 | 10.02× |

| Native solve / seed | Steps | CPU (s) | CUDA (s) | Speedup | Maximum UV error (µm) |
|---|---:|---:|---:|---:|---:|
| 1447 | 17 | 7.460 | 0.184 | 40.63× | 5.193e-09 |
| 0306B | 162 | 17.762 | 0.745 | 23.84× | 2.311e-06 |
| 1447-native | 31 | 9.666 | 0.231 | 41.92× | 7.636e-09 |
| 0306B-native | 200 | 20.393 | 0.886 | 23.01× | 1.518e-05 |

The first CUDA call took 0.893 s on the 1447 grid seed. Cold CLI startup
and CT rendering are excluded from the speedup claims. 0306B's native seed
reaches the same 200-step cap on CPU and GPU. Whole-sheet corner UV errors are
at most 2.41029084e-05 µm, all source faces/coordinates match and no triangles invert.
The ratio near 10x against the improved CPU is a measured median, not a per-run
guarantee. Raw timings, backend identity and numerical checks are in
[slim-cuda-observations.json](slim-cuda-observations.json).
