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
   (default 2). With `--w-range`, only the longest run of crossings whose level lies in a
   band (inclusive) is kept; bands select crossings after the trim and never act as
   support, so a band edge is not trimmed like a field edge. Rays with fewer than
   `--min-crossings` (default 3) are dropped, and at most `--max-crossings` (default 32)
   around the seed are kept.
5. With `--min-gap-um G` (off by default), a ray whose median crossing gap is below `G` µm
   is dropped: its crossings are closer than any sheet pitch the scroll has, so the field
   counts more levels than there are sheets. On PHercParis4 CT shows this in tight coarse-field
   rays (gap ~90 µm vs ~180 µm pitch), and their adjacent errors are almost all +1.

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

## Limits

- The field and the spiral may share inputs (Lasagna normals, AFV fibres): agreement with
  the spiral's other losses is not independent evidence.
- A crossing is a level set of W, not a detected papyrus surface. Score the store against
  human annotations (for PHercParis4, `windingcheck score --heldout --crossings STORE`)
  before using it in a fit.
