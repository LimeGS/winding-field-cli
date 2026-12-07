# Spiral-fit crossings

`winding-field export-spiral-crossings` turns a saved field into local relative-winding
constraints for the spiral fit of [ScrollPrize/villa](https://github.com/ScrollPrize/villa)
(`spiral-fitting/fit_spiral.py`). The output is a `winding_inference_crossings` v1 store,
the same compact format the spiral reads from the neural winding model, so the fit consumes
it without code changes. The field supplies local sheet counts; the spiral supplies the
global solution.

```bash
winding-field export-spiral-crossings --run RUN --fit-voxel-um 9.6 --output wf_crossings
# or any field descriptor accepted by export-sheets / extract-range:
winding-field export-spiral-crossings --field-config field.json --fit-voxel-um 9.6 \
  --z-range 7000 8000 --workers 8 --output wf_crossings
```

Then name it in the spiral's input manifest (`"winding_inference": "wf_crossings"`) and
select `dense_spacing_mode = winding_model` (see villa `spiral-fitting/README.md`,
"Neural winding-inference losses"). The fit also requires an outer shell in its object store.

## What a ray is

1. Seeds lie on a lattice anchored at field node 0, every `--seed-spacing` fit voxels
   (default 60), inside the field's support and at least `--edge-margin` nodes from its
   edge (default 2). The lattice snaps to whole field nodes; with `--subnode-seeds` it uses
   fractional nodes (gradient by trilinear central differences one node apart), so a coarse
   field can be seeded finer than its nodes.
2. Each ray is a straight line through its seed along the field gradient (toward W + 1),
   sampled every half field node (or every `--step-um` µm) with trilinear interpolation; a
   sample needs all eight neighbouring nodes supported. On coarse fields, where sheets are
   closer than half a node (PHercParis4 at 307.2 µm), a finer `--step-um` keeps rays that
   would otherwise be cut as `skip`. Full length `--max-ray-um` (default 4000 µm).
3. A crossing is where `W = value / sheet_step` passes an integer `k` (linear interpolation
   between samples); its `crossing_level` is `k`.
4. Walking out from the seed, the ray ends at the first unsupported sample (`support`), a W
   decrease above `--retreat-tolerance` (`retreat`, default 0.05), two integers in one step
   (`skip`), or a gap between crossings outside `1 ± --gap-tolerance` of the ray's median
   gap (`gap`, default 0.25). Then `--edge-trim` crossings are dropped at each end
   (default 2). With `--w-range`, each run of consecutive crossings whose level lies in a
   band (inclusive) becomes its own ray, so a seed whose ray passes through two bands gives
   two rays; bands select crossings after the trim and never act as
   support, so a band edge is not trimmed like a field edge. Rays with fewer than
   `--min-crossings` (default 3) are dropped, and at most `--max-crossings` (default 32)
   around the seed are kept.
5. With `--min-gap-um G` (off by default), a ray whose median crossing gap is below `G` µm
   is dropped: its crossings are closer than any sheet pitch the scroll has, so the field
   counts more levels than there are sheets. On PHercParis4 CT shows this in tight coarse-field
   rays (gap ~90 µm vs ~180 µm pitch), and their adjacent errors are almost all +1.

A field can be defined beyond the papyrus: a coarse field whose valid mask fills the whole
volume, or a fine field read with its stored instead of its observed support. There W is
extrapolation, often decreasing outward, and rays that run into it give crossings where no
sheet is. `--support-mask FILE.npy` adds a scroll mask as extra support: a ZYX array in the
spiral fit frame, nonzero inside the scroll. A seed or a ray sample is supported only if the
field supports it and the mask voxel that contains it is nonzero (outside the array counts as
outside), so rays end at the papyrus border as `support`, and `--edge-trim`, the gap check and
`--min-crossings` act on the part inside, as at a field border. `--edge-margin` still counts
field nodes only. `--support-mask-voxels S` (default 1) is the edge of one mask voxel in fit
voxels: mask voxel `(i, j, k)` covers fit voxels `[i*S, (i+1)*S)` per axis, with the mask origin
at fit voxel 0. Build the mask from the scan's masked CT at a coarse level (`> 0`, saved with
`np.save`); for a fit in level-2 voxels and a level-5 mask, `S` is 8. The manifest records the
mask's sha256, shape and voxel size under `settings.support_mask`; without the flag nothing is
recorded and the store is the same as before.

`seed_winding` is `round(W)` at the seed. The spiral uses level differences only and
orients rays that run toward the umbilicus itself.

## Coordinates

Field geometry is XYZ world units (`origin + index * spacing`, times `voxel_um` for µm).
Store coordinates are spiral fit-volume voxels, ZYX:
`fit_zyx = reverse((um_xyz - fit_origin_um) / fit_voxel_um)`, with `--fit-origin-um`
defaulting to `0 0 0`. PHercParis4's spiral dataset uses 9.6 µm voxels (level 2 of the
2.4 µm scan `20260411134726`); the field must be in that scan's frame. `--z-range` is in fit
voxels, half-open, like the fit's z window.

## Output

| Path | Content |
| --- | --- |
| `manifest.json` | `artifact_type`, `format_version` 1, `coordinate_order` `zyx`, counts, `shards`, `fingerprint` (sha256 of the canonical manifest without it), `source_attributes` (field identity, geometry, settings) |
| `shard_0/*.npy` | `ray_origin_zyx` f32 N×3, `ray_step_zyx` f32 N×3 (unit), `crossing_offsets` i64 N+1, `crossing_t` f32 (fit voxels along the ray, ascending), `crossing_level` i16, `seed_winding` i16 |
| `confidence/ray_confidence.npy` | f32 per ray: 1 − max\|gap/median − 1\| / gap tolerance; not read by the spiral |
| `confidence/cut_reason.npy` | u8 N×2: why the ray ended on its low and high side (`length` 0, `support` 1, `retreat` 2, `skip` 3, `gap` 4, `max_crossings` 5) |
| `confidence/seed_node_zyx.npy`, `median_gap_um.npy` | seed node and median crossing gap per ray |
| `REPORT.json` | seeds, rays, crossings, cut reasons, confidence quantiles |

The format has no per-crossing weight, so confidence acts only by cutting rays. Work is
resumable: finished seed blocks are kept under `OUTPUT.partial/parts`, a rerun with the same
request finishes them, and a different request is refused. The output appears atomically.

`tools/check_spiral_store.py STORE --villa VILLA [--umbilicus umbilicus.json]` loads a store
with villa's own `WindingInferenceStore` (needs torch) and samples pairs from it.

## Phase to the CT (optional)

A crossing sits where W is a whole number, which can be anywhere between two CT sheets. Scorers
that match crossings to human clicks along the CT normal (within a few voxels) then miss pairs the
store counts correctly. `tools/snap_spiral_store.py STORE --cache CT_CACHE --output OUT --phase
--window 0.3` reads the CT level the store is expressed in (PHercParis4 L2 by default, fetched
into the cache) and moves each ray rigidly, by at most 0.3 of its median gap, onto the CT
intensity peaks. Levels, order and spacing are kept, and a ray without an interior optimum stays.
Without `--phase` each crossing moves on its own (experimental: it lowered the exact rate).
When the store is in finer voxels than the CT level you read (a store in a scan's level-0
voxels against its level 1), pass `--ct-scale 2` with that level's `--ct-url`: rays are sampled in
CT voxels and the moved crossings are written back in store voxels.

`--device cuda` (or `cpu`) samples the CT with torch instead of numpy, in both the snap tool and
`export-spiral-crossings` (where it samples the field along the rays). Every sample goes through
the same float64 operations, so the store is byte-identical to the numpy run; only the time
changes. Both paths now sample many rays per call, which alone made the snap step about 4x faster
on CPU.

Rays point toward W + 1, which is outward only where W grows away from the umbilicus. villa's
reader flips a ray when the fit has an umbilicus and the ray's radius falls by more than half its
crossing span; rays that run inward more obliquely keep the wrong sign, and a held-out scorer
that does not know the umbilicus sees every inward ray reversed. `tools/orient_spiral_store.py
STORE --umbilicus umbilicus.json --output OUT` reverses every inward ray onto the same crossing
points (step, t and levels negated), so the store no longer depends on that flip;
`--drop-ambiguous 0.5` also drops rays that run along the sheets' tangent. Run it after the snap.
On the full PHercParis4 store 13.6% of the rays run inward (2.0% by less than villa's threshold);
on the PHerc0175A store 11.9% (5.3%), mostly where that field is folded in its outer wraps.

Long snaps with `--no-cache --workers N` should pass `--checkpoint DIR`: each finished spatial
block is written there, and a rerun with the same store and options skips those blocks, so a
stopped or restarted run (to change `--workers` or free memory) resumes instead of starting over.
Workers read the store from the forked parent and receive only ray indices, so memory grows with
the number of workers, not with the number of blocks.

On PHercParis4 (coarse 307.2 µm field; `--step-um 20 --gap-tolerance 0.5 --subnode-seeds
--seed-spacing 15 --block-nodes 16`, rays with median gap under 150 µm dropped, `--phase
--window 0.3`), held-out adjacent pairs in W −40/−60/−80/−100 ±3 scored exact/coverage 96.9%/12.3%
raw and 99.8%/9.9% with CT normals on the test split, against 70.9%/8.9% and 80.6%/12.0% for the
published `winding_inference` crossings on the same support.

## Limits

- The field and the spiral may share inputs (Lasagna normals, AFV fibres): agreement with
  the spiral's other losses is not independent evidence.
- A crossing is a level set of W, not a detected papyrus surface. Score the store against
  human annotations (for PHercParis4, `windingcheck score --heldout --crossings STORE`)
  before using it in a fit.
