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
- Cut recovery reads the original field on the native Z plane using signed theta about
  +X. The tail of `k` and the head of `k+h` now have the **same** level `k+h+phase`.
  Only one continuous contour may cross the gap. It must match the four consecutive
  original XYZ on **each** flank within one output voxel (set `--output-voxel-um` to
  the CT voxel size for that tolerance). Competing crossings, including a possible
  crossing in the cell containing the axis, and ambiguous exact-level contacts leave
  the cut open. Only missing columns are written.
- Each new triangle or quad between rows needs a fully observed field-grid box. On
  both Z planes the level must be bracketed in X, with a strictly rising or strictly
  falling field across the box in the same direction. This ensures one connected
  sheet between the rows; two valid endpoints alone do not. If this test fails, the
  affected rows are not repaired. Interpolated rows never supply anchors. Single-turn
  exports, the outer ends of a range, and `stored`-policy exports receive no cut additions.
  For NPY fields, support means finite values inside the supplied mask; supply a
  mask if extrapolated values are also finite.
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
  turns/turn_<k>/x.tif y.tif z.tif meta.json cut_recovered.tif [interp_mask.tif]
```

XYZ are float32 in output voxels (`world * voxel_um / output_voxel_um`), `-1` for
empty nodes. `meta.json` gives the turn, `level_s`, the grid, `scale` (cells per
output voxel; columns at the median radius) and geometric QC: fill, pieces,
stretch along theta and Z, degenerate edges, flipped quads (normal pointing inward)
and empty interior rows. `SPIRAL.json` adds, for consecutive turns, the radial gap
on shared nodes and the share of nodes where the order is reversed. None of these
is an on-sheet test.

`cut_recovered.tif` is uint8 on the same grid: `1` only at newly extracted XYZ,
`0` elsewhere. `cut_recovered_nodes` counts these in the turn metadata and receipt.
It is separate from `interp_mask.tif`; the field, all previously valid XYZ and the
original tifxyz `scale` (based on the pre-recovery median radius) are preserved.

## Limits

- The grid is a cylindrical unwrap, not a flattening: on PHerc 175A most of the
  area is stretched or sheared by more than 10 %. Letter shapes need a flattening
  step (not part of this command yet).
- The local search uses 24 columns per flank at `nth=6400` (at least 24 at coarser
  resolutions where the positive-X quadrant permits; proportionally more at finer
  ones). A gap too wide to anchor, a fold with ambiguous crossings or missing
  support leaves the cut open.
- A whole scroll is large: PHerc 175A (147 turns, 2500 Z rows, 6400 columns) wrote
  9.5 GB of tifxyz; jobs need scratch space for one mesh store each.
