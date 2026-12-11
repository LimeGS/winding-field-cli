# Whole spiral turns (`extract-spiral`)

`extract-spiral` turns a winding field into one surface per turn of the scroll's
spiral, written as tifxyz on a cylindrical grid. It is the fast route for a whole
scroll; [`extract-range`](RANGES.md) solves one radial ray per node and is meant for
small, audited intervals.

A turn is a level set of the derived scalar

```
s = W / sheet_step - h * theta / (2*pi),        s = k + phase,  k = K0..K1
```

`theta` is measured in XY about the umbilicus (from +X toward +Y, the polyline
interpolated in Z), `h` is the handedness, and `sheet_step` is the number of raw
field units per turn. `s` jumps by exactly `h` across the half-plane theta = 0, so
field nodes within 1.5 Y spacings of it are marked inadmissible and the surface
never closes across the jump. Each turn is an open sheet from theta = 0 to 2*pi;
turn `k` continues into turn `k + h` at the seam. When both turns are requested,
`extract-spiral` can recover the missing native columns at this cut.

This imposes an angular hypothesis on the field. It does **not** show that a turn
follows one physical sheet; check that on the CT before using a turn.

## Calibration (`calibrate-spiral`)

`calibrate-spiral` measures the umbilicus and estimates `h` and `sheet_step`; it writes
`OUTPUT/recipe.json`, a `--config` for `extract-spiral`, with every estimate and
its spread in `OUTPUT/SPIRAL-CALIBRATION.json`:

```sh
winding-field calibrate-spiral --config field.json --fibres-afv fibres.afv \
  --source CT_ZARR --voxel-um 8.64 --output calib
# Inspect calib/SPIRAL-CALIBRATION.json, then pass --handedness (or --apply-estimates):
winding-field extract-spiral --config calib/recipe.json --handedness 1 --turns K0 K1 --phase 0.625 ...
```

- **Umbilicus** (field only): in one plane every `--slab-um` (2 mm), the nodes within
  `--inner-w` (3 sheet steps) of the plane's extreme W are the core; their centroid is a
  point of the axis. Low or high W is chosen once, by which core is more compact in most
  planes. Only enclosed cores count (one touching the edge of the field box or the
  exterior masked void outside the scroll is left out). A plane whose centroid lies more
  than 3 mm from the median of its neighbours (+-3 planes) is dropped. The centroids are
  smoothed along Z (`--smooth-um`, 10 mm FWHM). The report lists every plane (Z, core
  size, kept) and the measured Z range; beyond it `extract-spiral` holds the end points.
  When much of the field's height was not measured, the report says so.
  The estimate is only as good as the core: where the innermost turns are missing (the
  bottom of 175A) it can be 5-10 mm off. A measured axis passed with
  `--umbilicus-point` (or `umbilicus` in `--config`) is used instead and goes into the
  recipe unchanged; so do `--handedness` and `--calibrated-sheet-step` (or pass
  `--apply-estimates` to write usable estimates into `recipe.json`).
- **Catalog volume orientation** (`--scroll`, `--scan`, `--no-ct`,
  `--z-direction-is-top-to-bottom`, `--left-handed-coordinates`, `--spiral-outward-sense`):
  derives the default outward spiral sense (`CW`/`ACW`) and handedness `h` from the volume
  metadata and the radial sign of `W`. An explicit `--spiral-outward-sense` or `--handedness`
  overrides the catalog-boolean default when a scroll winds in the opposite sense (recording
  `sense_override`), while direct contradictions between `--spiral-outward-sense` and
  `--handedness` are refused. When `--apply-estimates` or explicit catalog flags are supplied,
  `recipe.json` records `grid_layout="catalog"` and the resolved orientation flags.
- **h and field units per turn** (`--fibres-afv`, H fibres by default; `HV` pairs H and V): on every fibre
  piece that goes at least `--min-turn` (a quarter) of a turn around the axis, the slope
  of W against turns. `h` is the sign of the weighted median over fibres; the report gives
  the weighted share of fibres that agree and a bootstrap interval.
- **Field units per sheet** (`--source`, CT): along radial rays (+-X, +-Y from the axis,
  `--ct-planes` planes), each 2 mm window gives the CT pitch (fundamental autocorrelation
  period with prominence 0.1 between `--min-pitch-um` and `--max-pitch-um`) times the
  slope of W. Windows with a near-flat field, CT zeros or near the axis are dropped.
- **Automatic sheet phase** (`--source` + known or estimated `h`, optionally with `--correction`):
  integrates the normalized CT intensity over integer sheet periods against the 1st-harmonic phasor
  $\exp(i 2\pi s)$ per window, recording the circular mean phase in `[0, 1)`, Rayleigh coherence,
  and seeded circular bootstrap interval in `SPIRAL-CALIBRATION.json` (`phase`). Works for both
  single-peak and double-wall sheet profiles and enters `recipe.json` when `--apply-estimates` is set.
- **H/V physical recto-verso offset** (`--fibre-family HV`): pairs V fibre samples with nearest
  H neighbours within `--hv-pair-radius-um` (200 µm) sharing positive gradient alignment within
  0.45 sheets, converting $\Delta s$ through the local sheet density `(0.5 * (|∇W_V| + |∇W_H|)) / (sheet_step * voxel_um)`
  into a physical signed distance along $+\nabla W$ (`--min-hv-pairs` 12 across ≥4 V chains). With
  `--apply-estimates`, `hv_offset_sheets` enters `recipe.json`.

Measured on PHerc 175A and 483A (reference: the turns we extracted and checked on CT):

| | 175A | 483A |
|---|---|---|
| Umbilicus vs reference axis | 0.3-1.2 mm over Z 56-99 mm; 3.7 mm at 35 mm, 10-12 mm below (no core there) | 1.0-1.8 mm over Z 35-102 mm; 3-4 mm at the ends |
| h from fibres | wrong sign with the measured axis (-0.52 units per turn, 55 % support; reference +1.0) | +1, 58 % of fibres |
| Field units per turn, fibres | not usable (interval crosses 0) | 2.3 (wrong: 3.3 sheets) |
| Field units per sheet, CT | 0.70-0.93 (reference 1.0) | 0.59-0.67 (reference ~0.75) |

Treat `h` and the CT value as estimates to check, not as calibration: in the CT a
sheet can show more than one bright layer (on 175A, ~1.6 bright peaks per sheet), so
the CT pitch is ambiguous by that factor. Before a whole-scroll run, extract a few
turns and check on CT that consecutive turns are one sheet apart.

By default `recipe.json` keeps the given (or geometry) `sheet_step` and writes `h` only
from `--handedness` (unless `--apply-estimates` is passed); the CT, catalogue orientation,
phase and H/V offset values are in `SPIRAL-CALIBRATION.json`. When phase calibration is skipped or
not usable, extract a few turns for candidate steps/phases and choose the phase with ink.

## Drift correction (`correct-field`, `--correction`)

A fibre lies in one sheet, so along it `S = W/sheet_step - h*theta/2pi` should stay
constant. On a real field it drifts slowly (the field gains or loses sheets along Z or
the radius), and a level set `s = k + phase` then slides from one sheet to the next.
`correct-field` fits a smooth `c(x)` in sheets so that `S + c` stays constant along
AFV fibres (optionally anchored by human-verified `tifxyz` patches), and `extract-spiral` /
`extract-range --correction DIR` then read `W + sheet_step * c`:

```sh
winding-field correct-field --config calib/recipe.json --handedness 1 \
  --fibres-afv fibres.afv --output corr
# With H/V physical offset compensation and verified patches:
winding-field correct-field --config calib/recipe.json --handedness 1 \
  --fibres-afv fibres.afv --fibre-family HV --hv-offset-um auto \
  --verified-patches patch_dir --output corr_hv
# Inspect corr/SATISFACTION.json; extraction refuses a NO_GAIN correction.
winding-field extract-spiral --config calib/recipe.json --handedness 1 \
  --correction corr --turns K0 K1 --phase auto --source CT_ZARR --output spiral
```

- **Chains**: every fibre of `--fibre-family` (`H` by default, `HV` for H and V together, `all`
  for every fibre; at most `--max-fibres`, seeded) is resampled every `--fibre-step-um` (100 µm);
  samples closer than `--fibre-r-min-um` (1 mm) to the umbilicus, outside the field box or off
  the field support are cut, and `theta` is unwrapped along each piece.
- **H/V physical offset** (`--hv-offset-um auto` or µm): when `V` fibres are included,
  `--hv-offset-um auto` estimates the physical H-to-V separation strictly on **even (training)
  chain ids** (`--hv-pair-radius-um`, `--min-hv-pairs`) so odd held-out chains never leak into the
  fit. Each V sample is shifted onto the H datum via `-(offset_um / voxel_um) * |grad W| / sheet_step`,
  preserving accuracy under spatially varying sheet compression. `SATISFACTION.json` records
  per-family H and V held-out metrics (`hv_offset.held_out_by_family`).
- **Verified patches** (`--verified-patches DIR...`): unwraps verified human `tifxyz` patch grids
  onto the umbilicus coordinate frame, erodes border cells (`--patch-erosion-cells`, default 2),
  subsamples every `--patch-step-um` (200 µm), and weights samples with `--patch-weight` (default 4.0)
  inside IRLS (`--verified-patches-voxel-um` / `--verified-patches-origin-xyz-um` override frame). Can
  anchor `c(x)` alongside fibres or on patches alone (`SATISFACTION.json` `verified_patches`).
- **Fit** on even fibre ids: `--model lattice` (default; trilinear on a lattice of
  `--lattice-spacing-um`, 2 mm, neighbour differences weighted by `--smoothness`,
  nodes without `--support-weight` of samples hold the nearest supported value) or
  `affine`. Huber loss (`--delta`, 0.3 sheets), so fibres that jump a sheet do not pull
  the fit. A fit whose `|grad c|` exceeds `--gradient-cap` (0.2) of the field's sheet
  density is refused: a correction must stay slow next to the sheets it moves.
- **Score** on odd fibre ids (never seen by the fit): median `|dS|` between samples
  `--lags-um` apart (1, 2, 4 mm) before and after, with a bootstrap over fibres. The
  status is `GAIN` when at least 30 held-out fibres have a pair at `--decision-lag-um`
  (2 mm), their median went down and the 95 % interval of the difference is below 0;
  otherwise `NO_GAIN`.
- **Outputs** (`--output` must not exist): `CORRECTION.json` (model, binding, fit
  diagnostics, scores; `c.npy` and `support.npy` for a lattice) and `SATISFACTION.json`
  (held-out fibres before/after: per lag median, p90 and share below a quarter sheet;
  per fibre piece the span of `S` and the share of pieces within half a sheet end to
  end, i.e. pieces a level set cannot leave). Neither holds a path or a time; the same
  inputs give the same bytes.
- **Binding**: the correction is valid for one field (its hash), geometry, umbilicus,
  `h` and effective `sheet_step` (`--calibrated-sheet-step`, else the geometry one).
  `--correction` checks all of them against the extraction request and fails on any
  difference. `NO_GAIN` is refused unless `--allow-no-gain` (for diagnostics).
- **Identity**: the correction sha256 and the hashes of the code that evaluates it
  enter the spiral recipe, so `--resume` refuses an output written with another
  correction or without one; `SPIRAL.json` records `correction.sha256` and `status`.

Limits: fibres stay in a sheet, so a drift that depends only on the sheet number is
invisible to them (a uniformly wrong `sheet_step` is not corrected; calibrate it). The
correction is measured where fibres are; outside, the lattice holds its nearest
supported value and the affine model its value at the box of the training samples.
`GAIN` says the field became more self-consistent along held-out fibres, not that a
turn follows one physical sheet; check that on the CT.

## Recipe and command

The recipe is the `extract-range` one: `field`, `geometry`, `umbilicus` (world XYZ,
strictly increasing Z) and `h`. Range-only keys (`W_ref`, `theta_ref`,
`samples_per_w`, `max_edge_world`, `ray_support`) are accepted and ignored, and the
receipt lists them. Optional keys, also available as flags:

| Key / flag | Default | Meaning |
|---|---|---|
| `sheet_step` / `--calibrated-sheet-step` | geometry `sheet_step` | raw field units per turn |
| `phase` / `--phase` | `0.5` | level offset in `[0, 1)`, or `auto` from CT (`--source` / `--scroll`) |
| `nth` / `--nth` | `6400` | theta columns per turn |
| `min_area_mm2` / `--min-area-mm2` | `1.0` | isosurface components smaller than this are dropped |
| `output_voxel_um` / `--output-voxel-um` | geometry `voxel_um` | voxel size of the written XYZ (for example the CT voxel) |
| `output_origin_xyz_um` / `--output-origin-xyz-um` | `[0, 0, 0]` | origin in micrometres subtracted before dividing by `output_voxel_um` |
| `slab` / `--slab` | `128` | field Z nodes per job |
| `turns_per_job` / `--turns-per-job` | `12` | turns extracted together in one job |
| `turns_per_sheet` / `--turns-per-sheet` | `1` | combine `N` contiguous turns across `theta = 0` seams into `sheets/` |
| `grid_layout` / `--grid-layout` | `spiral` | `spiral` (increasing `theta`, `Z`) or `catalog` (`row 0` = scroll top, `col 0` = outermost) |
| `--z-direction-is-top-to-bottom`, `--left-handed-coordinates`, `--spiral-outward-sense` | unset / catalog | catalog orientation flags checked against `h` and radial W sign |
| `surface_side` / `--surface-side`, `hv_offset_sheets` / `--hv-offset-sheets` | `mid` / unset | extract `mid`, `recto` (`-0.5 * hv_offset_sheets`) or `verso` (`+0.5 * hv_offset_sheets`) |
| `--splice-patches` (`--splice-max-distance-um`, `--splice-min-quad-fraction`, `--splice-erosion-cells`, `--splice-blend-cells`) | unset | snap verified `tifxyz` patches onto `turns_spliced/` (and `sheets_spliced/` when `turns_per_sheet > 1`) |

```sh
winding-field extract-spiral --config recipe.json --turns -134 9 \
  --calibrated-sheet-step 1.0 --phase 0.625 --output-voxel-um 8.64 \
  --workers 60 --output spiral
# After a crash, the same command with --resume continues from the finished jobs.
```

The settings above are the ones of the 2026-12-07 PHerc 175A run (sheet step and
phase calibrated for that field, world units in micrometres). They are an example,
not a calibration for another scroll: measure `h`, the umbilicus, `sheet_step` and
`phase` for each field.

## How it runs

- A job is one Z slab (`slab` nodes plus one overlap row) times a group of
  `turns_per_job` turns. It runs the native isosurface kernel
  (`native_mesh.extract_mesh`, tile 128) on the derived `s` into a scratch store,
  saves the 3D slab mesh with rebased global boundary keys and deletes the store.
- Each turn's per-slab 3D meshes are welded across all Z slabs into one seamless
  full-scroll 3D manifold mesh (`surface.npz`), filtered by `min_area_mm2` on the
  full scroll (so tips crossing slab boundaries are never chopped per slab), and
  rasterised once onto the global cylindrical `theta x Z` grid.
- Grid: column `c` is at theta = (c + 0.5) * 2*pi / `nth`; row `r` is field Z node
  `r` (Z = origin_z + r * spacing_z). Each grid node inside a triangle (in theta and
  row) gets XYZ by barycentric interpolation, so every written node lies on the
  isosurface. Rows and columns that fall exactly on a slab boundary are kept (1e-4
  tolerance).
- Folds: on the 2D cylindrical unwrap, when several triangles cover one node, the hit
  closest to a smooth reference radius (Gaussian, 1 mm, built from unambiguous nodes
  without wrapping across theta = 0) wins; ties go to the larger component. Meanwhile
  the 3D mesh `surface.npz` preserves every fold, S-fold overhang and horizontal cap
  intact without single-valued heightfield projection. `SPIRAL.json` counts multi-hit
  nodes per turn by radial spread (`sep_gt80um_share`).
- An isolated empty row between two filled rows on the 2D grid is filled by the 3D
  average of its neighbours (provided they do not jump across separate fold branches)
  and recorded in `seam_rows_interpolated` and `interp_mask.tif`.
- Cut recovery reads the original field on the native Z plane using signed theta about
  +X. The tail of `k` and the head of `k+h` now have the **same** level `k+h+phase`.
  Only one continuous contour may cross the gap. It must match the four consecutive
  original XYZ on **each** flank within one output voxel (set `--output-voxel-um` to
  the CT voxel size for that tolerance). Competing crossings, including a possible
  crossing in the cell containing the axis, and ambiguous exact-level contacts leave
  the cut open. On verified single-sheet Z cells, the missing seam-band cubes are
  also extracted in 3D and split along `theta = 0` so `surface.npz` reaches the seam
  cleanly.
- Each new triangle or quad between rows needs a fully observed field-grid box. On
  both Z planes the level must be bracketed in X, with a strictly rising or strictly
  falling field across the box in the same direction. This ensures one connected
  sheet between the rows; two valid endpoints alone do not. If this test fails, the
  affected rows are not repaired. Interpolated rows never supply anchors. Single-turn
  exports, the outer ends of a range, and `stored`-policy exports receive no cut additions.
  For NPY fields, support means finite values inside the supplied mask; supply a
  mask if extrapolated values are also finite.
- `--workers N` runs N jobs at once (separate spawned processes, each with its own
  field reader). Results do not depend on N.
- Resume: a job is skipped when its marker in `jobs/` exists and its pieces are
  still there. The recipe (code hashes included) must be identical.

## Output

```
spiral/
  SPIRAL_RECIPE.json      run identity (no paths)
  SPIRAL.json             receipt, written last: per-turn / per-sheet files and QC, pair gaps
  jobs/<job>.json         job markers
  turns/turn_<k>/x.tif y.tif z.tif mask.tif surface.npz meta.json cut_recovered.tif [interp_mask.tif]
  turns_spliced/turn_<k>/... splice_mask.tif             # when --splice-patches is passed
  sheets/sheet_<idx>_turns_<first>_<last>/...            # when --turns-per-sheet > 1
  sheets_spliced/sheet_<idx>_turns_<first>_<last>/...    # when both --turns-per-sheet > 1 and --splice-patches
```

TIFF channels are 256x256 tiled deflate images; XYZ are float32 in output voxels
(`(world * voxel_um - output_origin_xyz_um) / output_voxel_um`), `-1` for empty nodes,
with `mask.tif` (`255` valid, `0` empty) and `bbox` / `shape_yx` in `meta.json`.
`surface.npz` holds the welded 3D Marching Cubes manifold mesh (`vertices_xyz`, `faces`)
in field world units (for `--turns-per-sheet > 1`, constituent turn meshes are welded back
onto the `theta = 0` cut plane across consecutive turns). `meta.json` also gives `turn`,
`level_s`, the grid, `scale` (cells per output voxel; columns at the pre-recovery median radius),
and geometric QC (`grid_orientation`, `component_winding_ids`, `turn_column_ranges`, `surface_side`,
and `hv_offset_sheets` when active). `SPIRAL.json` adds, for consecutive turns, the radial gap
on shared nodes (computed in canonical spiral order regardless of `grid_layout`) and the share
of nodes where the order is reversed. None of these is an on-sheet test.

`cut_recovered.tif` is uint8 on the same grid: `1` only at newly extracted XYZ,
`0` elsewhere. `cut_recovered_nodes` counts these in the turn metadata and receipt.
`splice_mask.tif` marks snapped verified patch regions (`255` patch interior, `1..254` cosine
feathering collar, `0` native turn).

## Flattening the turns

The cylindrical `theta x Z` grid is an unwrap, good for quick inspection but stretched
and single-valued across S-folds. `export-sheets` flattens every turn or combined sheet's
true 3D manifold mesh (`surface.npz`) directly on the default route (native sheet, Flatboi
SLIM, with umbilicus-guided unroll seeding) when given an `extract-spiral` output directory,
a `turns/` / `turns_spliced/` / `sheets/` / `sheets_spliced/` variant folder, or an
individual turn/sheet folder:

```sh
winding-field export-sheets --mesh-bundle spiral --source CT_ZARR --voxel-um 8.64 \
  --output sheets
winding-field export-sheets --mesh-bundle spiral/turns/turn_-107 --source CT_ZARR \
  --voxel-um 8.64 --output sheets-107   # one turn; run several of these in parallel
```

- Each turn's 3D manifold surface (`surface.npz`, or a jump-filtered `grid_mesh` fallback
  on legacy outputs without `surface.npz`) is collapsed to 1/`--spiral-decimate` of its
  triangles (default 9, libigl qslim) and imported via vectorized batch import as a
  single-level bundle in `<output>/turns/turn_<k>/mesh`. The deviation from the full 3D
  surface is measured and recorded per turn.
- Only the largest piece of each turn is flattened (`--main-sheet-only`); the other
  pieces are left unflattened and counted in `LEVEL.json` (`sheet_flatten.skipped`).
  `--spiral-all-pieces` flattens every piece.
- Each turn is one `render-ct` output, `<output>/turn_<k>`, like a level. The default
  render pitch is the field spacing in micrometres; `--pitch-um` overrides it.
- Next to each written tifxyz, `tifxyz-filled` is a 256x256 tiled copy whose enclosed
  smooth holes of at most `--fill-holes-max-nodes` nodes (default 10, 0: no copy) are
  filled by local harmonic interpolation (skipping tears across multi-sheet 3D jumps).
  `filled_mask.tif` marks the filled nodes. The tifxyz itself is unchanged.

### Processing several turns together

Pass the **batch directory** that contains `SPIRAL.json`, or its `turns/` directory, to one
native export. A watcher that invokes the CLI separately for every `turn_<k>` uses the
single-turn path. Combined sheets and individual turns keep their sequential route.

```bash
WINDING_SLIM_BACKEND=cuda winding-field export-sheets \
  --mesh-bundle "$SPIRAL/turns" --source "$CT" --level 2 \
  --spiral-decimate 9 --turn-pipeline --output "$OUT"
```

Preparation runs libigl qslim and imports the mesh. One persistent worker cuts, seeds and
flattens full sheets using the configured backend. A separate CPU process prefetches CT
and renders assembled UVs. Mesh bundles and UV checkpoints live on disk. Only their paths,
receipts and configuration travel between processes. Reissue the same command with
`--resume` after an interruption. Queue time does not consume the per-turn surface budget.
The saved identity and product checks also apply when switching between sequential and
pipelined scheduling within the same version.

The automatic setting measures the first preparation's peak resident memory. It admits
up to two preparation processes, allowing an additional footprint of that size for each
downstream stage. A missing memory observation, empty first turn or reused first bundle
keeps preparation at one process. This is a sizing estimate. Different turns and CT
renders can require different amounts of RAM. Use `--turn-prep-workers 1` or `2` to test
an explicit width. At most the preparation width plus two turns can be in flight.
On multi-core hosts, set BLAS/OpenMP thread counts in the launch environment to fit the
CPU allocation. Use separate output directories for independent CLI processes.

A pipeline run writes `TURN-TIMINGS.json`. Add `--turn-timings` to the sequential command
to collect the reference trace. Each interval uses seconds from the start of the export.
Preparation includes decimation and import timings. The UV and CT intervals include I/O
and checkpoint validation. See `LEVEL.json` for solver and renderer phase times.
The per-worker peak RSS in the trace is a process-lifetime high-water mark.

To measure a representative lot, use six or more full turns, identical CT cache conditions
and a fresh output directory for every run. The benchmark needs `psutil`, samples aggregate
RSS (shared pages can be counted more than once) and records per-process GPU memory when
`nvidia-smi` exposes it. It retains all exports for pixel and mesh comparisons.

```bash
WINDING_SLIM_BACKEND=cuda python benchmarks/spiral_turn_pipeline.py \
  --spiral "$SPIRAL/turns" --ct "$CT" --output "$BENCH" --pairs 3 -- --level 2
```

## Limits

- The grid is a cylindrical unwrap, not a flattening; see above.
- The local search uses 24 columns per flank at `nth=6400` (at least 24 at coarser
  resolutions where the positive-X quadrant permits; proportionally more at finer
  ones). A gap too wide to anchor, a fold with ambiguous crossings or missing
  support leaves the cut open.
- Turns very close to the umbilicus lose nodes near the seam, where the masked
  half-plane is wide in theta.
- A whole scroll is large: PHerc 175A (147 turns, 2500 Z rows, 6400 columns) wrote
  9.5 GB of tifxyz; jobs need scratch space for one mesh store each.
