# Continuous W ranges

Use `extract-range` to build one mesh across a calibrated interval of W, then
`join-ranges` to combine compatible intervals. Start with an existing field and
its physical geometry. This is a specific radial model, not a general sheet finder.

The extractor assumes
`theta = 2*pi*h*(W - (-60))`, with angular origin +X toward +Y and `h` equal
to +1 or -1. It solves `field(X,Y,Z) = sheet_step * W` along each forward
radial ray. This is **not** scalar `--levels` extraction, physical sheet
validation, or a claim that arbitrary surfaces have one radial root.

## Recipe and commands

Use absolute source paths and SHA256 hashes, as for `FieldSource`:

```json
{
  "field": {
    "kind": "npy",
    "path": "/absolute/field.npy",
    "sha256": "<64 lowercase hex characters>",
    "mask": {
      "path": "/absolute/support.npy",
      "sha256": "<64 lowercase hex characters>"
    }
  },
  "geometry": {
    "frame": "scan/world",
    "voxel_um": 9.6,
    "origin_xyz": [0, 0, 0],
    "spacing_xyz": [32, 32, 32],
    "shape_zyx": [593, 256, 256],
    "sheet_step": 1.192497988541921
  },
  "umbilicus": [[4000, 3900, 0], [4010, 3890, 18944]],
  "W_ref": -60,
  "theta_ref": 0,
  "h": 1,
  "samples_per_w": 1000,
  "max_edge_world": 128
}
```

The numbers above illustrate the format, **not a verified scan calibration**.
Supply the actual saved geometry and umbilicus. `mask` is optional; omitted
means all finite NPY samples are supported. SHA-bound chunk checkpoints with
explicit `support_policy` are also accepted by the existing FieldSource.
Umbilicus entries are XYZ in the declared world frame, strictly increasing in
Z. Centers interpolate only inside that Z support and must lie within XY
source bounds. Source arrays use ZYX; geometry vectors use XYZ. `voxel_um`
converts one world unit to micrometres. `max_edge_world` is optional and is
measured in those world units, not micrometres or grid samples.

```sh
winding-field extract-range --config recipe.json --w-range -61 -60 --output left
winding-field extract-range --config recipe.json --w-range -60 -59 --output right
winding-field join-ranges right left --output joined
# Resume the identical recipe and bounds after a crash:
winding-field extract-range --config recipe.json --w-range -61 -60 --output left --resume
```

Python API:

```python
from winding_field.range_surface import extract_range, join_ranges, RangeReader

extract_range(recipe, ["-61", "-60.375"], "left", block_ticks=16)
extract_range(recipe, ["-60.375", "-59"], "right", block_ticks=8)
join_ranges(["right", "left"], "joined")
with RangeReader("joined") as reader:
    print(reader.receipt)
    # reader.mesh is an ordinary MeshReader over joined/mesh.
```

## Determinism and supported domain

- Default: 1000 intervals per W unit. Endpoints use Decimal and must be exact
  lattice members; they are never rounded. Bounds must increase. Python callers
  should use strings to preserve decimal input literals. `-60.375` is valid.
- Global node keys are `recipe_sha:n:tickW:tickZ`; cell keys are
  `recipe_sha:c:tickW:tickZ`, with face suffix `:0` or `:1`. Z ticks are source
  sample indices. Both endpoint columns are present; cells own `[A,B)`.
- Trigonometry uses the global W tick modulo samples-per-W; cardinal directions
  are exact. Coordinates and raw target levels never depend on the request's
  start, transaction grouping, or partitioning.
- Rays are divided at every XY grid-cell boundary. The fixed-Z bilinear
  interpolant restricted to each segment is quadratic; both roots are solved,
  including same-sign endpoint cases. Boundary roots are deduplicated. Tangent,
  zero-radius, identically-zero, and numerically unresolved roots are rejected.
- Numeric policy, implementation file hashes, Python, NumPy and platform are
  part of the recipe identity. Source content/mask hashes, units, calibration,
  umbilicus, handedness, lattice and edge policy are bound too. Source paths,
  request bounds and `block_ticks` are not recipe identity. Different numeric
  runtimes are conservatively incompatible.
- A missing/nonfinite source cell anywhere on a ray makes uniqueness
  `unsupported`, even if another supported portion contains one root. This
  conservative rule avoids claiming uniqueness through a masked gap.
- Optional recipe key `ray_support` (`--ray-support`) chooses that rule. `"all"`
  is the default and is the rule above; it is not written to the recipe, so an
  absent key and `"all"` give the same recipe. (Ranges extracted by an earlier
  version still do not resume or join: the implementation file hashes above
  changed.) `"root"` is for a scroll or observed-support mask, where every ray
  from the umbilicus leaves the papyrus (empty core, air outside): unsupported
  segments are skipped, no root is taken from them, and the state is decided
  among the roots in supported cells. A ray with no supported segment stays
  `unsupported`. Under `"root"`, `unique` means unique among supported cells;
  it is **not** a claim about the field inside masked gaps. A root on the edge
  of a skipped segment is `degenerate`: from the supported side alone a
  crossing cannot be told from a touch, so a sheet that passes exactly through
  a sample on the mask edge loses that node. `"root"` is part of the recipe
  identity, records
  `policy.support = "root-cell-corners"`, and adds a `gaps` column to
  `range_nodes` with the number of unsupported segments each ray crossed.
  Ranges with different `ray_support` do not join.
- Optional recipe key `sheet_step` (`--calibrated-sheet-step`; finite, positive)
  is the calibrated number of raw field units per sheet. When present, the ray
  target is `sheet_step * W` with this value instead of the one in `geometry`.
  `geometry.sheet_step` must still equal what the source embeds (a published
  field without calibration embeds `1.0`) and is recorded unchanged, so the
  source keeps matching. An absent key gives the recipe document of before.
  The key is recipe identity: it survives `join-ranges`, and ranges with
  different values, or with and without the key, do not resume or join. The
  value belongs to one field; the recipe already binds that field's SHA256.
- `--correction DIR` (a `correct-field` sidecar, see
  [SPIRAL.md](SPIRAL.md#drift-correction-correct-field---correction)) applies a drift
  correction at extraction. It is checked against this request's field, geometry,
  umbilicus, `h` and effective `sheet_step`, and a `NO_GAIN` sidecar is refused unless
  `--allow-no-gain`. Python callers can pass `extract_range(..., correction=obj)`
  directly (`correction_workflow.load_correction` returns such an object). `obj.sha256` is 64
  lowercase hex characters; `obj.values(z, y, x)` receives **global** source
  node indices as integer arrays that broadcast against each other and returns
  `c` in sheets. Every value the extractor reads becomes
  `W + sheet_step * c`, with the recipe `sheet_step` when present, else the
  geometry one. `c` must be an elementwise function of the node index, so a
  node gets the same value from a whole plane and from a 2 x 2 cell read;
  support is unchanged and a nonfinite `c` on a supported node is refused. The
  recipe gains a `correction` key (its `sha256`, the formula and the hash of
  `range_surface.py`) only when a correction is passed; it is recipe identity.
- Node states: `unique`, `no_root`, `multiple`, `degenerate`, `unsupported`,
  `center_unsupported`. All finite radial candidates remain in the audit.
- Cells with four unique nodes use `(00,10,11)` and `(00,11,01)` in increasing
  W/Z order. Cells record `accepted`, `node_rejected`, `long_edge` or
  `degenerate`. Optional maximum-edge rejection includes the diagonal.

## Artifacts, crash recovery and joining

Each output contains `RANGE.json` and an inner `mesh/` MeshDB bundle. The
wrapper is published only after completion. Inner identity is
`kind=continuous_range`; **slot 0 is a storage slot, not W=0**. Scalar original
export rejects both the wrapper and a detached inner mesh path before CT or
optional flattening dependencies are accessed.

`mesh/mesh.sqlite` contains all geometry, topology, node and cell audit tables,
per-column audit hashes and the tile cursor. Each column's writes share one
SQLite transaction; `block_ticks` groups at most 256 columns per transaction
(default 16). Resume verifies committed geometry and audit checksums, and
rebuilds topology using the existing MeshDB mechanism. Abrupt death rolls the
unfinished transaction back, so a failure inside a block loses the whole block
and resume starts at its first column. No full W-range array is materialized.

Inside one block the extractor loops over Z outside and W ticks inside, then
commits the block's columns in tick order. One cached source plane therefore
serves every tick of the block: each plane with a supported centre is read once
per block, not once per column. Rows are the same as with the earlier
tick-outer loop. Working memory holds `block_ticks` Z columns of node records
(`block_ticks x nz` rows), root lists, SQLite's bounded cache and a source-plane
cache. `--cache-bytes` (`cache_bytes` in Python, 0 to 1 GiB) sets that cache;
the default is one plane (`ny * nx * 9 + 512` bytes) or 32 MiB, whichever is
larger, and 32 MiB when one plane exceeds 1 GiB. A 4081 x 4081 plane needs
149.9 MB. `0` disables the cache; planes larger than the allowance use bounded
2 x 2 cell reads, which is much slower on large planes. Neither `block_ticks`
nor the cache size changes any row or the recipe. Chunk sources also need
decoded-chunk workspace. Disk use grows with the requested domain, including
holes.

To use several cores, run separate `extract-range` processes on adjacent W
intervals that share their endpoint column, each with its own output, then
`join-ranges` (the commands above). There is no worker option. Each process
holds its own plane cache.

A Z window can be had by passing an umbilicus polyline cut at existing vertices
of the full polyline: rays outside its Z span are `center_unsupported` and read
nothing. Limits: the umbilicus is recipe identity, so two such windows do not
join in Z; every tick still stores all `nz` node rows; and coordinates equal a
full-polyline run only when the cut is at existing vertices.

Ranges made before the Z-outer loop, `sheet_step` and the correction hook were
added do not resume or join with later ones, whatever their recipe: the hash of
`range_surface.py` is recipe identity and it changed. Completed older ranges
stay readable with `RangeReader` and can still be joined with each other.

Joining accepts complete, recipe-identical contiguous or overlapping ranges
in any input order. Duplicates are idempotent. Every shared node record and
cell record must match exactly, including XYZ, root/state audit, rejection,
triangle presence and orientation. No tolerance welding or averaging occurs.
Source fields need not remain online to join. Join writes a new output; failed
joins leave an incomplete directory without `RANGE.json` and require a fresh
output path for retry.

An output with no faces is complete `EMPTY`, with domain and rejection causes
retained. EMPTY can be joined but is never positive surface evidence. Unique
isolated vertices can exist in EMPTY. Successful positive tests require both
faces and positive area. Compare direct and partitioned outputs by canonical
keyed node/cell/vertex/face data, **not SQLite bytes or local integer row IDs**.

## Export and limits

The default `export-sheets` route takes a complete range wrapper as
`--mesh-bundle`. It cuts the range into pieces with the `cut-range` defaults
(into `<output>/pieces`) and renders each piece through `render-ct` like a level,
in its own `<output>/piece-NNNN`. Use `cut-range` yourself to choose the pieces,
then pass its output directory as `--mesh-bundle`:

```bash
winding-field cut-range RANGE_DIR --output PIECES_DIR [--max-turns 3] \
  [--z-samples N] [--overlap-ticks N] [--columns columns.json] [--resume]
winding-field export-sheets --mesh-bundle PIECES_DIR --output SHEETS_DIR ...
```

A piece is a lattice window (W ticks × Z samples) and a single-level bundle whose
level value 0.0 is a storage slot, not W = 0. Every accepted face belongs to exactly
one piece (`core_faces`), and overlap cells are carried but not owned. Vertices and
faces are the range's own, not resampled. `PIECES.json` records each piece and its
SHA-256. A piece with no accepted faces is listed with no bundle and is skipped.
Three turns is the only piece size measured on the default route; other sizes are
unmeasured. A `cut-range` output made by another version of the code is refused,
so cut again.

The range wrapper also works with [historical patches](PATCHES.md) and the
[solver/scope matrix](FLATTENING.md). Do not pass its inner `mesh/` or relabel slot
0 as a winding value: `export-sheets` refuses both by name. The historical
original scalar exporter rejects continuous ranges.

The radial model does not prove physical continuity, freedom from
self-intersections, topology between samples or successful flattening. An
analytic test or small ROI does not establish full-scan resource requirements.
