# Flatboi latency experiment

The target is latency of a new flatten on the same vertices, triangle order, cuts, seed, batch, precision and stopping rule. The default Winding Field sheet path calls the July 2026 OBJ Flatboi from `flatten_sheet → solve_batch`, with up to 200 iterations, relative tolerance 1e-6 and one PaStiX thread. The CLI consumes the output OBJ and the energy history. Building the latest VC3D tifxyz frontend would change the reference problem.

The measured L4 results, strict-parity tests against the shipped binary and opt-in CPU installation are in [the preview64 report](../preview64.md).

## Build and compare

The optional `flatboi-no-heatmaps.patch` adds a switch to the July frontend. It skips the four diagnostic images and their range file after writing the OBJ. The exit status and the existing divergence checks run in both modes. The CPU A/B is the same executable with and without the switch. The historical AppImage must also be tested separately, since compiler and numerical libraries affect the exported doubles.

The experimental GPU executable uses the same historical mesh reader, local step, Jacobians, assembly, proximal term, flip search, output and stopping logic. It replaces the factorization and triangular solve with single-GPU FP64 cuDSS. The first analysis is reused across iterations; values and RHS cross the bus each iteration. The host checks the full sparse pattern and the original-system residual. Numerical failures exit before the OBJ is emitted. The research executable is isolated from production receipts and solver selection.

On a CUDA 12 Linux host with a compatible driver, provide a C++17 compiler, pkg-config, Eigen3, OpenCV development files and the following Python packages. Pin the historical upstream inputs.

```bash
python -m pip install nvidia-cudss-cu12==1.0.0.35 nvidia-cuda-runtime-cu12==12.9.79 nvidia-cuda-nvcc-cu12==12.9.86 nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cublas-cu12==12.9.2.10
git clone --filter=blob:none https://github.com/libigl/libigl.git
git -C libigl checkout ae8f959ea26d7059abad4c698aba8d6b7c3205e8
git clone --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa.git
git -C villa sparse-checkout set volume-cartographer/libs
git -C villa checkout fc25b4d1f160b494eee5e5f69726df2c1008bf26
bash tools/flatboi-recovery/cudss/build.sh build-flatboi-gpu libigl villa
PYTHONPATH=src python benchmarks/flatboi_latency.py \
  --reference /path/to/pinned/AppRun --candidate build-flatboi-gpu/flatboi-cudss \
  --candidate-arg=--no-heatmaps --grid 182 --repeats 5 --output gpu-grid182.json
```

Use `--mesh PATH` in place of `--grid` for an actual Winding Field seed OBJ. The benchmark alternates execution order, starts a fresh native process each time, fixes thread counts and excludes input staging and output hashing from timings. A mismatch in the exported OBJ bytes, serialized energy history, step count or convergence flag fails qualification with exit code 2 after writing the observations. The OBJ contains per-corner texture coordinates at 17 significant digits; energies are written by Flatboi at its original precision. The harness does not qualify CT output or measure Python pre/post-processing. The explicit time limit applies per native run.

## CPU measurements and conditional bound

The attached JSON observations are synthetic bent sheets on one Linux x86-64 AMD EPYC 9V74 environment. Values are medians in seconds for a fresh native process, including its I/O, after the input is staged. Underlying CPU build flags were GCC 14, `-O2 -DNDEBUG -fopenmp`, historical libigl overlay, Eigen 3.4, PaStiX 6.4 from conda-forge and OpenCV 4.10. Multiple launches use ordinary OS file caches. A synthetic sheet is not a production scroll benchmark.

| Faces | Paired repetitions | CPU maps on | CPU maps off | Ratio | OBJ + energy history within this build |
|---:|---:|---:|---:|---:|---|
| 2,048 | 5 | 2.923 | 0.193 | 15.17× | byte-identical |
| 18,432 | 5 | 4.958 | 1.289 | 3.85× | byte-identical |
| 65,522 | 3 | 12.223 | 5.828 | 2.10× | byte-identical |

On 2,048 faces the shipped CPU binary ran in 2.791 s, the rebuilt headless candidate in 0.229 s. Both took 21 iterations with identical serialized energy histories. The OBJ differed, with maximum absolute UV component difference 5.4e-13. At 18,432 faces that difference reached 5.39e-12. On 65,522 faces the shipped-to-candidate comparison was 11.119 s to 6.321 s and failed strict identity. The within-build speedup and the shipped-binary qualification answer different questions.

For each of the three 65,522-face A/B pairs, remove the entire observed interval from first progress to final stretch from the no-maps run. The remaining native costs were 0.448, 0.439 and 0.491 s. Dividing each same-build baseline by its paired remainder gives 28.4×, 26.0× and 24.9×. These are conditional timing estimates for an infinitely fast iteration loop with the other measured stages held fixed. They rely on stdout phase observations and wall clock and are not universal mathematical bounds. Reaching 100× on this example would require the whole native call to take about 0.12 s, including all stages. The full user-visible latency also includes cuts, seeding, binding and validation. Independent-job throughput and cache hits need separate measurements.

## Two public scroll crops

The two 97×97 crops come from public 8.64 µm tifxyz surfaces. The ROI selection maximizes valid quad count and takes the first tied window. It uses XYZ in µm and a grid-derived metric seed. These are real geometries with a controlled seed; neither crop is a replay of a saved Winding Field LSCM seed. The receipt records URLs, input hashes and crop positions.

| Surface | Faces | CPU steps | Maps on | Maps off | Ratio | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| PHerc1447 W060 | 18,432 | 17 | 5.001 s | 1.107 s | 4.52× | 3 paired |
| PHerc0306B W074 touchup | 18,432 | 162 | 12.033 s | 9.401 s | 1.28× | 3 paired |

OBJ, energy-file bytes and stop decision matched in all within-build pairs. The two cases have the same size and very different costs. For PHerc0306B the solver remains the main target after removing diagnostics. With those diagnostics removed, an instantaneous iteration loop and fixed outer stages would give about 35–54× for this crop relative to the matched full build. This is an empirical conditional estimate from three pairs.

A second three-pair comparison used the shipped AppImage as the reference and the rebuilt candidate without heatmaps. It took 5.571 → 1.271 s on PHerc1447 and 10.783 → 8.293 s on PHerc0306B. Both failed byte-for-byte output qualification against the historical binary. The checked `observations.json` contains each per-run fingerprint, phase marker and stop decision.

Reproduce each input with `PYTHONPATH=src python benchmarks/flatboi_public_roi.py 1447 seed1447.obj` or use `0306B` in place of `1447`. Use `--mesh` with the resulting file in the latency experiment.

## Qualification for the default CLI

1. Capture the exact OBJ, source-frame metadata, CLI version, pinned launcher/binary hashes and single-thread baseline for representative small and large pieces, including a poorly conditioned or retrying component. Keep the batch layout, level and retry path.
2. Run FP64 factorization A/B in Colab on the same host as the CPU reference. Measure model, driver, CU versions, memory, wall and device times. For a proposed deeper port, add timings for local SVD, assembly, analyze/factor/solve, line search, transfers and output. Benchmark fresh meshes separately from topology reuse.
3. Compare success and failure, every exported UV, source face/corner binding, iteration and fallback decisions. On the actual CLI also compare source-face and valid masks, XYZ and sampled CT arrays. Exact parity qualifies only the inputs tested. A separately named numerical-equivalence backend requires an explicit error budget. CUDA determinism within one GPU configuration does not imply a match to PaStiX.
4. Once qualified, dispatch inside `solve_batch` using an explicit backend recipe. Pin binary and solver versions and bind them into checkpoints/receipts before allowing resume. Preserve the reference path for data previously produced by it.
