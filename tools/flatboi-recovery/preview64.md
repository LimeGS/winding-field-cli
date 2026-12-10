# Historical Flatboi with 64-pixel diagnostic maps

The native Winding Field chart and sheet exporters use Flatboi's OBJ and energy history. Flatboi also rasterizes four heatmaps after writing both outputs. The sidecar changes the maximum dimension of these diagnostics from 2048 to 64 pixels. Use the historical install whenever those full-resolution PNGs are an output of interest.

## Install next to an extracted historical AppImage

From a checkout containing this change, point the helper at the pinned extraction and a fresh destination directory. Keep the original extraction available because the sidecar uses its libraries.

```bash
python tools/flatboi-recovery/make_preview64.py /path/to/squashfs-root/AppRun /path/to/preview64
export WINDING_FLATBOI_PREVIEW64=/path/to/preview64/AppRun
```

Run the existing native SLIM command in this environment. Both sheet and chart scope record `historical-preview64` and its binary hash in the export identity. Use a fresh output directory the first time this recipe is selected. Unsetting the variable selects the standard recipe for future exports. The original hybrid CUDA prototype remains a separate benchmark executable. The newer [resident CUDA backend](slim-cuda.md) is available separately and accepts numerical differences.

## Pin and audit

The generator verifies SHA-256 for the July 2026 launcher and historical ELF, copies the launcher, writes a new ELF, and checks its full SHA-256 against `8314a0a2c50de54a20255d408e67e71fb76e3b87e9a514647860f4f4767f17ad`. The two changed bytes belong to a 32-bit value in read-only data at file offset `0x17f80`. The x86-64 binary references this constant once at `0x241490`, when constructing `HeatCfg` immediately before the call to `Flatboi::save_uv_heatmaps` at `0x2414bc`. The surrounding fields remain margin 8, supersampling 1 and compression level 9. The executable code, loader, solver and numerical libraries are byte-identical to the reference. The map size is first consumed after Flatboi closes the OBJ and energy files. For the same numerical path this isolates their bytes from the diagnostic change. The PNGs themselves differ. Resource exhaustion during diagnostics and pipeline time limits can change completion or coverage, so compare fully completed runs with adequate budgets. The implementation is deliberately pinned to a single release. For upstream maintenance, expose the heatmap size as a native option.

## Validation

The latency benchmark hashes the complete output OBJ and energy history and records convergence and iteration count. Three alternating pairs per public crop and per 65,522-face synthetic sheet matched the historical install on the local machine. Independent Colab reference and sidecar runs also matched on the same three inputs. Input staging and validation hashes lie outside the native timer. Both public inputs are physical scroll geometry with grid seeds. Synthetic or cached jobs should be reported separately.

| Input | Faces | Iterations | Historical CPU (s) | Preview64 CPU (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| PHerc 1447 W060 | 18,432 | 17 | 5.047 | 1.049 | 4.81× |
| PHerc 0306B W074 | 18,432 | 162 | 10.683 | 7.714 | 1.38× |
| Synthetic bent sheet | 65,522 | 21 | 10.500 | 5.241 | 2.00× |

For each pair, subtract the candidate's observed interval from first progress to final stretch from its total time. Divide the paired historical time by this remainder. If every other stage keeps precisely its observed duration and the entire iteration interval takes zero time, the resulting ratios span 27.6–32.7×, 63.8–66.7× and 23.5–27.1× respectively. The interval includes more than the sparse solve. These are conditional timing estimates, subject to measurement noise. Changing I/O, the process boundary or the workload changes the bound.

A separate 0306B local test set both PaStiX and OpenMP to four threads. In three alternating pairs the median changed from 7.999 s to 7.446 s (1.07×). Both OBJ and energy hashes differed from the one-thread reference. In the raw thread experiments the executable wrapper overrides the benchmark harness environment for the candidate process.

## GPU comparison

A Google Colab NVIDIA L4 with 23,034 MiB and driver 580.82.07 ran both binaries on each input. Each comparison alternated three CPU/GPU pairs. The GPU pipeline retains FP64 local weights, host sparse assembly and flip-aware line search, and delegates sparse analysis, factorization and solve to cuDSS 1.0.0.35. The table gives medians from the two measured pairs of backends. Each row contains fresh processes.

| Input | Historical CPU vs GPU (s) | Speedup | Preview64 CPU vs GPU (s) | Speedup |
|---|---:|---:|---:|---:|
| PHerc 1447 W060 | 7.261 / 1.454 | 4.99× | 1.745 / 1.452 | 1.20× |
| PHerc 0306B W074 | 17.399 / 6.302 | 2.76× | 12.940 / 6.278 | 2.06× |
| Synthetic bent sheet | 15.149 / 4.299 | 3.52× | 8.201 / 4.304 | 1.91× |

The GPU's six timed outputs per input repeated exactly on this device. Across CPU and GPU, both public meshes retained their geometry, indexed faces, UV triangle signs, iteration counts and convergence decisions. Maximum componentwise errors in the saved corner UVs were 1.9954e-9 (1447) and 5.2719e-6 (0306B). The latter also changed the serialized final energy. The GPU failed strict equivalence on all three benchmark inputs. These end-to-end native timings include the candidate's own compiler and diagnostics changes. They do not isolate time inside the sparse solve.

To pursue 100× on fresh meshes, profile the real bundle by component and compare the entire CLI. On the local 1447, 0306B and synthetic inputs, 100× requires the whole native call to fit in about 50, 107 and 105 ms respectively. An in-process binary interface for the same arrays, reuse of the sparse topology and a port of the assembly and local steps are hypotheses requiring new measurements. Bitwise equality further requires reproducing the CPU's operation order, ordering of the factorization, floating-point contraction and line-search decisions. The 100× target and a universal speed limit are unverified.

## Winding Field sheet render

Geometries are the same public 97 × 97 crops. The actual CLI render function computed its own seed and also sampled an analytic CT phantom at 128 µm pitch. Three historical/candidate run pairs on the Colab host CPU used alternate ordering and fresh output directories. Timings are ratios of medians and cover flattening and the whole render function respectively. External Python startup and input preparation are excluded.

| PHerc | Iterations | Sheet flatten old / new (s) | Speedup | Full render old / new (s) | Speedup |
|---|---:|---:|---:|---:|---:|
| 1447 | 31 | 10.488 / 3.807 | 2.75× | 13.285 / 5.050 | 2.63× |
| 0306B | 200 | 21.415 / 17.365 | 1.23× | 24.288 / 18.664 | 1.30× |

For 1447, all 161 compared data files and arrays matched. The render sampled 17028 CT pixels. TIFXYZ flagged 1 unsafe cells and kept 16724 of 16728 originally active cells. Both backends reported `PARTIAL`. For 0306B, all 161 compared data files and arrays matched. The render sampled 19725 CT pixels. TIFXYZ flagged 131 unsafe cells and kept 18761 of 19385 originally active cells. Both backends reported `PARTIAL`. Both crops had full source-mesh coverage. The 1447 LSCM seed converged. On 0306B the native mean-value initialization reached the 200-iteration cap without triggering the convergence test in either backend. The per-cell exclusion is a TIFXYZ safeguard; the run status, masks, CT intensities, raster/source associations and numerical arrays agreed across the six runs per crop. The texture is synthetic. Two chart/sheet equivalence and resume tests and 75 targeted regression tests passed in the Colab environment.
