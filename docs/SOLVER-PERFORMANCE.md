# Solver work reuse

Use this guide to decide whether optional solver caches help your workload.
They are off by default and do not change field precision or convergence gates.
The timing tables are dated **2026-11-07**; they are measurements of the pinned
versions below, not benchmarks rerun for the current checkout.

The numerical core reuses PCG residual norms and scratch buffers without changing
the configured precision, tolerances, recurrence order or final true-residual check.
Output fields own their storage independently of prepared workspaces.

## Optional caches

For a new CT run, add `--prepared-cache-bytes 67108864` and
`--constraint-cache-bytes 67108864` to the existing `winding-field run` command.
Both defaults are **zero**. Prepared workflows use the same names in `execution`.

- Prepared cache: static gradient/constraint operators and solver buffers, counted
  conservatively across CPU and device allocations.
- Constraint cache: static pair selection, indices and coefficients. The bounded
  pair catalog refreshes exterior targets on every visit. The legacy local-pair
  route retains only rows whose targets are independent of exterior field values.
- Observation cache (`--observation-cache-bytes`, default zero): immutable
  per-block prior observations (target, weights, support) across sweeps.
- Field-store cache (`--field-cache-bytes`, default 64 MiB): decoded checkpoint
  chunks read for halos. See [CPU field preparation](FIELD_CPU_PERFORMANCE.md).
- First-fit retention avoids repeated eviction when only a subset fits. Caches
  are process-local, excluded from checkpoint products and released on exit.
- These are additional retained-storage budgets, **not peak-memory limits**. Keep
  room for input arrays, checkpoint reads and transient assembly. Small problems
  can be slower with caching; choose budgets from measurements.

The existing prepared `--prefetch` option remains compatible. It overlaps immutable
observation loading in a CPU subprocess; GPU transfers and live boundary reads are
not double-buffered.

## Host memory tiers and multi-block solves

`--field-memory auto|disk|field|all` (default `auto`) measures free RAM when the
field step starts (MemAvailable, lowered by a cgroup limit) and keeps a reserve of
`max(4 GiB, 15 %)`:

- `disk`: the field does not fit. Every block reads and commits on disk, and the CLI
  prints a WARNING.
- `field`: the decoded field stays in RAM, commits are published once per sweep in
  the background, and what is left caches observation crops.
- `all`: the field and every block's observation crop stay in RAM.

The chosen tier is written to `STATUS.json` (`memory`, `checkpoint_policy`). Explicit
`--field-cache-bytes`/`--observation-cache-bytes` win; bounded fields, convergence runs
and field advice keep per-block checkpoints. The field is bit-identical in every tier.

`--field-observation-disk auto|off` (default `auto`) adds a disk tier under the RAM
cache: every observation crop the solve samples is also written to
`RUN/field-observations/` (one `.npz` per crop with its SHA-256), and a crop that is not
in RAM is read from there instead of being sampled again. So observations stay in RAM
when they fit, part in RAM and part on disk when they do not, and on disk only when RAM
holds none; a resume, a `--field-sweeps` extension or a crashed sweep reads them back
instead of rebuilding them (PHerc0175A at 34.56 um: about 187 GB, about an hour of
sweep 1). Writes stop for the process when they would leave less free disk than the
reserve plus two field copies (16 bytes per node) plus 1 GiB; the receipt's
`observation_disk_stats` says what happened. The store is keyed by the field identity,
chunk, halo, field stage epoch and numerical core (`KEY.json`); a store with another key
is emptied, a damaged crop is dropped and sampled again, and deleting the directory is
always safe. With `--field-cpu-workers` and block-sampled pairs the pool still builds each
crop's rows, so it samples the crop too; with global pairs (two-level Schwarz) it skips
the crops on disk. `off` keeps the RAM-only behaviour. The field is bit-identical either
way (`tests/test_perf_equivalence.py`, `tests/test_observation_store.py`).

**Experimental:** `--field-coarse-factor F` (two-level Schwarz coarse correction) and
`--field-pair-scope global` (fibre pairs sampled over the whole grid). They change the
field and its identity. With a coarse factor the pair scope defaults to `global`: with
block-sampled pairs the blocks do not solve the global problem and the sweeps plateau.
A coarse factor also sets the production defaults for the flags that are not given:
`--field-chunk 128`, `--field-halo 8` and `--field-kernel fused` (Jacobi stays the
preconditioner; the fused kernels fall back to the eager loop where they cannot run, and
the receipt says so). They are resolved when the run is created and saved with it. On the
PHerc0175A 384 box (RTX 5090, one field of 27 blocks) this configuration reached the
one-block solution in about 5 sweeps, and a steady sweep took 51 s against 137 s with AMG
local solves and the eager loop. `--field-scope supported` cannot be combined with a
coarse factor and is refused at validation. `--fibre-long-lags-um` (experimental long
same-fibre pairs, see [FIELD-CONVERGENCE.md](FIELD-CONVERGENCE.md)) needs the global pair
scope and is refused with block-sampled pairs.

**Experimental, with a coarse factor:** `--field-colours 8` solves each sweep in eight
colour batches (2 x 2 x 2 by chunk parity). Blocks of one colour do not share crops, so
every block of a batch reads the field as it was before the batch (fibre pairs and the
coarse correction included) and the batch commits in block order. That lets
`--field-local-workers N` run N local solves at once, each on its own CUDA stream, while
the main thread prepares the next blocks; `--field-local-devices cuda:0,cuda:1` spreads the
workers over GPUs. The colouring changes the iteration and the run identity, and may need
more sweeps than the default sequential order; the worker count and devices do not change
the field. It needs sweep checkpoints (the whole field in RAM): a run whose memory tier
falls back to block checkpoints is refused, and a stop takes effect between batches. The
open batch also holds one owned core per block (about 1/4 of the float32 field at most).
On a PHerc0175A plan-192 region (fibre weight 1000, chunk 64, halo 8, factor 8) global
pairs cut the field error by about 0.41 per sweep (0.0145 turns max after 8 sweeps),
while block pairs stopped at a coarse residual of 1.0. A sweep costs about 1.5 times a
block-scope sweep, and the whole solve several times one tile pass, so whole-scroll
fields still use the tile workflow in [SCROLL.md](SCROLL.md).

Global pairs of AFV and qual-v2 fibres are kept on disk, not in memory, in
`<run>/field-pairs/`: shards of consecutive curves, sorted by the 32-node bucket of each
pair's first endpoint (48 bytes per pair, built once per run in worker processes and
resumable). A block reads the buckets near its crop and gets the same rows as the in-memory
set, so the field is unchanged (the checkpoint names the rows by the fibres hash instead of
a hash of every row). Worker processes build the next blocks' rows ahead of the solve, and
the initial values of every chunk are computed in worker processes too. So are the
observations of a multi-block solve that are not in the observation cache: the pool keeps
the next blocks' boxes in flight, in visiting order, and each sweep's two passes read them
from it (a scroll's observations do not fit in RAM, so every sweep recomputes them). All
three use three quarters of the CPUs. A run started with in-memory global pairs does not resume on this
version.

## Reproducible measurements

`tools/bench_solver.py` takes explicit core/CLI checkouts, writes hashes
of loaded sources, environment details, timings, solver receipts and complete field
arrays, and rejects existing output directories. Use the **same Python environment**
for baseline and candidate. For example:

```sh
python tools/bench_solver.py --core /path/to/baseline-core \
  --cli /path/to/baseline-cli --case blocks --size 16 --repeats 3 \
  --output /path/to/new-baseline
python tools/bench_solver.py --core /path/to/candidate-core \
  --cli /path/to/candidate-cli --case blocks --size 16 --repeats 3 \
  --cache-bytes 67108864 --output /path/to/new-candidate
```

Alternate baseline/candidate order, include a candidate with caches disabled, and
compare `fields.npz`, iteration counts, failure reasons and true residuals before
interpreting speed. `--case solve` measures repeated local solves with cold/warm
prepared state; `--case blocks` measures three sweeps, checkpoint writing and live
cross-block constraints. Every block repetition starts with a fresh output/cache;
its warm label refers to the process/runtime, not to a reused previous run's field.
Imports/device discovery occur before timing. Block global verification is outside
the measured interval; a small fixed sweep budget is not global convergence.

Use `--device cuda:0` only in an explicitly allocated GPU environment. For diagnostic
phase costs, run separately with `--profile`: this synchronizes phase boundaries,
records exclusive host wall times and exports a PyTorch CPU/CUDA Chrome trace.
Phases cover constraint preparation, input validation/transfers, gradient and sparse
operators, reductions, output transfers and checkpoints. GPU copies/kernels appear
in the trace. Synchronizing profile timings must not be mixed with throughput runs.
The profile also adds NVTX ranges for `nsys profile --trace=cuda,nvtx`; use Nsight
Compute on kernels selected from that trace, separately from timed measurements.

All benchmark data is synthetic FP64. It measures implementation throughput, not
production CT scale, physical reconstruction accuracy or general hardware speedups.

## CPU measurement (2026-11-07)

Apple M2 Pro, macOS arm64, PyTorch 2.10.0, one Torch/BLAS thread. Baseline core `aa3e0d24` /
CLI `46f6910`; candidate core `59f81f4c` with the CLI integration described above.
Two fresh processes per variant, reversed order in round two, three executions
per process. Cold medians use the first execution; warm medians use the other four.
The cached variant allows 64 MiB for each cache. Times below exclude profiling.

| Workload | Base cold → cached cold | Base warm → cached warm | Warm time reduction |
|---|---:|---:|---:|
| Local solve, 24³ | 44.799 → 46.193 ms | 42.955 → 42.501 ms | 1.1% |
| Local solve, 48³ | 414.299 → 394.491 ms | 405.859 → 398.763 ms | 1.7% |
| Block run, 16³, three sweeps | 268.078 → 254.667 ms | 243.794 → 220.610 ms | 9.5% |

These few repetitions are descriptive, not confidence intervals. The local-solve
gains are small. With caches disabled, the candidate block warm median was
247.595 ms (**1.6% slower**); the 48³ local median improved to 395.861 ms (2.5%).
Cold setup can regress, which is why cache budgets remain opt-in.

All 36 candidate field arrays matched their corresponding baseline arrays exactly;
iteration counts, reasons, true local residuals and stored-field global verification
also matched, as did all 96 compared stored chunk payload hashes (field and support).
The synthetic three-sweep block workload is not globally converged.
Its verification result is compared, not promoted to physical acceptance.

## CUDA measurement (2026-11-07, no observed competing GPU clients)

The alternating campaign ran on GPU 1, GTX 1660, PyTorch 2.10.0+cu128, after
stopping competing services for that experiment. This is not a claim about the
server's current state. Solver CPU affinity was 6, monitor affinity 7, sampling
interval 200 ms; each cache budget was 64 MiB.

| Workload | Base cold → cached cold | Base warm → cached warm | Warm time reduction |
|---|---:|---:|---:|
| Local solve, 24³ | 276.938 → 273.442 ms | 117.594 → 99.639 ms | 15.3% |
| Local solve, 48³ | 490.612 → 446.788 ms | 304.982 → 292.224 ms | 4.2% |
| Block run, 16³, three sweeps | 1663.656 → 1579.520 ms | 1492.868 → 1385.172 ms | 7.2% |

Without caches, candidate warm medians were 102.003, 278.112 and 1483.145 ms,
respectively. In particular, caching was slower than buffers alone for the 48³
local solve. These are descriptive medians from two reversed-order rounds, not
confidence intervals or a universal CUDA speedup; the 48³ cached samples ranged
from 255.976 to 316.084 ms. Profile runs are excluded from these timings.

All 36 candidate arrays, local residuals/iterations/reasons, global verification
results and 96 checkpoint payload hashes matched baseline exactly. No competing
GPU clients were observed. Terminal `[No data]` records initially failed the
name-only check, then were separately matched to already-sampled benchmark PIDs;
raw evidence was retained. Sampling cannot exclude clients whose whole lifetime
falls between samples.

### Earlier, excluded CUDA campaigns

Earlier campaigns passed numerical comparisons but shared the GPU with other
clients or did not establish exclusive use. **Their timings are excluded.** Use
a reserved GPU window; checking availability only at launch is insufficient.

## Profiling and qualification

The separate 24³ CPU profile reduced norm/dot calls from 828 to 623, with unchanged
210 gradient and constraint operator calls. Timings from these synchronized,
instrumented runs are diagnostic only.

Nsight Systems captured the CUDA candidate: `cusparse::csrmv_v3_kernel` was the
largest individual kernel category (29.2% of kernel time in that trace). This
diagnostic capture had foreign GPU clients at launch and is not speedup evidence.
Nsight Compute could attach but returned `ERR_NVGPUCTRPERM`; hardware-counter
metrics were unavailable under the existing host permissions.

The current core pin is recorded in [provenance/core.json](../provenance/core.json).
The rename from `winding-field-experiments` to `winding-field` did not change the
measured numerical modules. It is not a new performance measurement. Current
tests cover benchmark output, cache/prefetch behavior and resume independently
of the timing tables; historical suite counts are not a current CI result.

Historical raw reports are development artifacts, not installed inputs. To
measure your current version, run `tools/bench_solver.py` into a fresh directory
and retain its `report.json`, `fields.npz` and optional `trace.json`.
## Mesh preparation integration

The core v2 multi-level mesh optimization now lives in the CLI mesh engine:
support masks and field ranges are prepared once per tile and reused across W
levels. Recursive precision-recovery crops prepare their own masks. Existing
geometry, topology, level ordering and source-integrity checks are unchanged;
the transferred regression tests cover exact single-/multi-level parity.
