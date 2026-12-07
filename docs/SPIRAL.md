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
turn `k` continues into turn `k + h` at the seam.

This imposes an angular hypothesis on the field. It does **not** show that a turn
follows one physical sheet; check that on the CT before using a turn.

## Calibration (`calibrate-spiral`)

`calibrate-spiral` measures the umbilicus and estimates `h` and `sheet_step`; it writes
`OUTPUT/recipe.json`, a `--config` for `extract-spiral`, with every estimate and
its spread in `OUTPUT/SPIRAL-CALIBRATION.json`:

```sh
winding-field calibrate-spiral --config field.json --fibres-afv fibres.afv \
  --source CT_ZARR --voxel-um 8.64 --output calib
winding-field extract-spiral --config calib/recipe.json --turns K0 K1 --phase 0.625 ...
```

- **Umbilicus** (field only): in one plane every `--slab-um` (2 mm), the nodes within
  `--inner-w` (3 sheet steps) of the plane's extreme W are the core; their centroid is a
  point of the axis. Low or high W is chosen once, by which core is more compact in most
  planes. Only enclosed cores count (one touching the edge of the field box is left
  out). A plane whose centroid lies more than 3 mm from the median of its neighbours
  (+-3 planes) is dropped. The centroids are smoothed along Z (`--smooth-um`, 10 mm
  FWHM). The report lists every plane (Z, core size, kept) and the measured Z range;
  beyond it `extract-spiral` holds the end points. When much of the field's height was
  not measured, the report says so.
  The estimate is only as good as the core: where the innermost turns are missing (the
  bottom of 175A) it can be 5-10 mm off. A measured axis passed with
  `--umbilicus-point` (or `umbilicus` in `--config`) is used instead and goes into the
  recipe unchanged; so do `--handedness` and `--calibrated-sheet-step`.
- **h and field units per turn** (`--fibres-afv`, H fibres by default): on every fibre
  piece that goes at least `--min-turn` (a quarter) of a turn around the axis, the slope
  of W against turns. `h` is the sign of the weighted median over fibres; the report gives
  the weighted share of fibres that agree and a bootstrap interval.
- **Field units per sheet** (`--source`, CT): along radial rays (+-X, +-Y from the axis,
  `--ct-planes` planes), each 2 mm window gives the CT pitch (first autocorrelation peak
  with prominence 0.1 between `--min-pitch-um` and `--max-pitch-um`) times the slope of
  W. Windows with a near-flat field, CT zeros or near the axis are dropped.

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

So `recipe.json` keeps the given (or geometry) `sheet_step` and writes `h` only from
`--handedness`; the CT and fibre values are in the report as candidates.
The phase is not measured either: no CT test without ink told phases apart. Before a
whole-scroll run, extract a few turns for each candidate step and phase, check on CT
that consecutive turns are one sheet apart, and choose the phase with ink.

## Recipe and command

The recipe is the `extract-range` one: `field`, `geometry`, `umbilicus` (world XYZ,
strictly increasing Z) and `h`. Range-only keys (`W_ref`, `theta_ref`,
`samples_per_w`, `max_edge_world`, `ray_support`) are accepted and ignored, and the
receipt lists them. Optional keys, also available as flags:

| Key / flag | Default | Meaning |
|---|---|---|
| `sheet_step` / `--calibrated-sheet-step` | geometry `sheet_step` | raw field units per turn |
| `phase` / `--phase` | 0.5 | level offset in [0, 1) |
| `nth` / `--nth` | 6400 | theta columns per turn |
| `min_area_mm2` / `--min-area-mm2` | 1.0 | isosurface components smaller than this are dropped |
| `output_voxel_um` / `--output-voxel-um` | geometry `voxel_um` | voxel size of the written XYZ (for example the CT voxel) |
| `slab` / `--slab` | 128 | field Z nodes per job |
| `turns_per_job` / `--turns-per-job` | 12 | turns extracted together in one job |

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
  rasterises every kept triangle onto the global grid and deletes the store.
- Grid: column `c` is at theta = (c + 0.5) * 2*pi / `nth`; row `r` is field Z node
  `r` (Z = origin_z + r * spacing_z). Each grid node inside a triangle (in theta and
  row) gets XYZ by barycentric interpolation, so every written node lies on the
  isosurface. Rows and columns that fall exactly on a slab boundary are kept (1e-4
  tolerance).
- Folds: when several triangles cover one node, the hit closest to a smooth
  reference radius (Gaussian, 1 mm, built from single-hit nodes) wins; ties go to
  the larger component. `SPIRAL.json` counts multi-hit nodes per turn by radial
  spread. Where several sheets of the level set cross one node far apart, the
  kept one is a choice: on PHerc 175A about half the nodes of some slabs had
  candidates more than 80 um apart, and the 1e-4 tolerance alone changed the
  kept sheet on 1-17 % of the nodes of a slab (mm-scale jumps). Check
  `sep_gt80um_share` before trusting a turn.
- Stitching joins the slabs of each turn (a later slab wins on the shared row). An
  empty row between two filled rows is filled by the 3D average of its neighbours
  and recorded in `seam_rows_interpolated` and `interp_mask.tif`; it is a safety net
  and is expected to stay at zero.
- `--workers N` runs N jobs at once (separate processes, each with its own field
  reader). Each job holds one slab of the field and its mesh in memory, so
  measure one job before choosing N (PHerc 175A at 34.56 um, 4 turns per job:
  124-301 s and about 2.7 GB RSS per job). Results do not depend on N.
- Resume: a job is skipped when its marker in `jobs/` exists and its pieces are
  still there. The recipe (code hashes included) must be identical.

## Output

```
spiral/
  SPIRAL_RECIPE.json      run identity (no paths)
  SPIRAL.json             receipt, written last: per-turn files and QC, pair gaps
  jobs/<job>.json         job markers
  turns/turn_<k>/x.tif y.tif z.tif meta.json [interp_mask.tif]
```

XYZ are float32 in output voxels (`world * voxel_um / output_voxel_um`), `-1` for
empty nodes. `meta.json` gives the turn, `level_s`, the grid, `scale` (cells per
output voxel; columns at the median radius) and geometric QC: fill, pieces,
stretch along theta and Z, degenerate edges, flipped quads (normal pointing inward)
and empty interior rows. `SPIRAL.json` adds, for consecutive turns, the radial gap
on shared nodes and the share of nodes where the order is reversed. None of these
is an on-sheet test.

## Flattening the turns

The grid is a cylindrical unwrap, good for finding ink but not for letter shapes. On
PHerc 175A, 74-87 % of the area is stretched or sheared by more than 10 %. `export-sheets`
flattens every turn on the default route (native sheet, Flatboi SLIM) when it is given
an `extract-spiral` output, or one turn folder to export that turn alone:

```sh
winding-field export-sheets --mesh-bundle spiral --source CT_ZARR --voxel-um 8.64 \
  --output sheets
winding-field export-sheets --mesh-bundle spiral/turns/turn_-107 --source CT_ZARR \
  --voxel-um 8.64 --output sheets-107   # one turn; run several of these in parallel
```

- Each turn is triangulated as its grid (two outward triangles per cell with four written
  corners), collapsed to 1/`--spiral-decimate` of its triangles (default 9) and imported
  as a single-level bundle in `<output>/turns/turn_<k>/mesh`. The deviation from the grid
  surface is measured and recorded per turn. Importing a PHerc 175A turn without the
  collapse took over 40 minutes before flattening started; at 1/9 the p99 deviation was
  2.5 um.
- Only the largest piece of each turn is flattened (`--main-sheet-only`); the other
  pieces are left unflattened and counted in `LEVEL.json` (`sheet_flatten.skipped`).
  On PHerc 175A turn -108 a side piece of 2.5 % of the faces fell back to 81k charts in
  2.6k components and took the tifxyz stage from minutes to ~10 h.
  `--spiral-all-pieces` flattens every piece.
- Each turn is one `render-ct` output, `<output>/turn_<k>`, like a level. The default
  render pitch is the field spacing in micrometres; `--pitch-um` overrides it.
- Next to each written tifxyz, `tifxyz-filled` is a copy whose enclosed holes of at
  most `--fill-holes-max-nodes` nodes (default 10, 0: no copy) are filled by harmonic
  interpolation. `filled_mask.tif` marks the filled nodes. The tifxyz itself is unchanged.
  On PHerc 175A turn -107.4 the ink on the filled copy matched the theta x Z grid.
- Cost on PHerc 175A: about 2 h of one core and 12-16 GB per turn. Turn -107.4 converged
  with 7.8 % of the area outside +-10 % (the W rings had 6-8 %); turn -60.4 had not
  converged at 200 iterations.

## Limits

- The grid is a cylindrical unwrap, not a flattening; see above.
- Turns very close to the umbilicus lose nodes near the seam, where the masked
  half-plane is wide in theta.
- A whole scroll is large: PHerc 175A (147 turns, 2500 Z rows, 6400 columns) wrote
  9.5 GB of tifxyz; jobs need scratch space for one mesh store each.
