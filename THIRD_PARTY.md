# Attribution and source provenance

## Winding-field numerical core

The original [winding-field](https://github.com/LimeGS/winding-field) library is
installed from git at an immutable commit as `winding-field` version
`1.6.0` (observer-capable stable release). Numerical modules are imported
directly from that distribution; no numerical core is bundled here. The original
revision and numerical source hashes are recorded in `provenance/core.json`.

Prepared workflows (`field_workflow.py`, `surface_workflow.py`), CPU geometry
rendering (`surface_render.py`), their tests and supporting recipes/examples/tools
were moved from the original repository to this CLI. Their source revision and
hashes are also recorded there. Adaptations are package imports, prepared command
routing and module-based supervised launch; solver mathematics are unchanged.

Surface extraction/readers (`surface_mesh`, `surface_sources`), Flatboi/PCA export,
atlas/probe/geometry tools, `run_watch`, CT overlays and patch pictures also moved
here with their tests. `migrated_postprocessing` records the original files and
hashes, including the split synthetic CT demo. The core retains the numerical
benchmark and patch-scoring APIs; visualization commands are CLI-owned.

License: MIT, copyright (c) 2026. Full notice: `licenses/winding-field-MIT.txt`.

## Villa neural network modules and interchange formats

Source: <https://github.com/ScrollPrize/villa>, revision
`b29f310957c7b29e7d332f9876e0e487819cfaa3`.

Five required SD2 model/direction/utility files are bundled under
`winding_field._vendor.vesuvius`. Namespace imports and empty package initializers
are the only adaptations. Exact hashes: `provenance/villa.json`.
License: MIT, copyright (c) 2024 Vesuvius Challenge, `licenses/villa-MIT.txt`.

Lasagna v2 and AFV v1 interchange schemas follow this same pinned Villa source.
Our exporter records its ROI/source coordinate frames explicitly.

## Direct TIFXYZ coarse-guide helpers

`winding_field.tifxyz_guide` adapts the bounded guide validation, conservative
cuts, harmonic parameterization and SLIM relaxation helpers from
`vesuvius-challenge/tools/mesh_to_tifxyz/geometry.py` (MIT). Exact source SHA-256,
adapted function names and changes are recorded in `provenance/tifxyz-guide.json`,
also packaged under `share/winding-field-cli/provenance/`.

Source SHA-256: `26b17a649860cdc45f63cb6abd95068d2638fe3abd68921e375ca9a9b54b2d3d`.
The adaptation uses only a bounded coarse guide, preserves seam normals and adds
interruptible SLIM iterations; it does not include largest-component selection,
OBJ reading or native-mesh raster conversion. The shared project's MIT notice is
in `licenses/winding-field-MIT.txt`.

The optional `tifxyz` extra uses separately installed libigl 2.6.3 and tifffile
(>=2023.7); these distributions are not vendored or installed by runtime commands.

## Native shared-edge assembly

`winding_field.flattening.native_charts.weld` adapts the bounded cotangent-displacement
seam welding from this project's Paris4 experiment:
`vesuvius-challenge/experiments/winding-field-exp/six-surfaces-opt-20261016/global_sheet.py`.
The native implementation keeps a disk-backed frontier and explicit cycle cuts;
it does not copy Paris4-specific checkpoints, units or component selection.
Streaming raster/CT rendering follows the same barycentric-coordinate approach
as `global_sheet_render.py`, with the CLI's existing source/frame/cache reader.
The shared project's MIT notice is in `licenses/winding-field-MIT.txt`.

## Original global CT recipe

`flattening/original.py` and `flattening/original_tifxyz.py` port this project's frozen
`whole-code-05` global LSCM, robust barycentric raster, positive-weight CT sampling,
and November 3 mesh-derived TIFXYZ adapter. Provenance and the frozen entry-point
SHA256 are in `provenance/original-recipe.json`, included in installed distributions.
The project MIT notice is in `licenses/winding-field-MIT.txt`. libigl is installed
separately through the `tifxyz` extra. The port contains no campaign SSH/runtime
dependencies or scroll-specific geometry constants.

## Lasagna surface inference

The official `vesuvius-lasagna` distribution is installed separately under Python
3.14 from the pinned Villa archive above. Its `predict3d` implementation supplies
surface cos, magnitude and hemisphere-encoded normals. The private CLI worker
uses FP32 on CPU (BF16 can be emulated there), retaining upstream BF16 on CUDA;
model architecture, normalization, blending and decoding remain upstream's.
The model is downloaded separately from `scrollprize/lasagna/model_current.pt`.
Exact runtime/checkpoint pins and the adapter settings are in
`provenance/lasagna.json`; weights are not bundled. The upstream model card lists
MIT, without documenting coverage for every scroll.

## vc_reader

Native CT/Zarr transport, decoding and sampling use the separately installed
[`vc-reader`](https://github.com/LimeGS/villa/tree/84207424c3a988e6cafe6b50fe7d4d7e5f839929/vc_reader)
package from the LimeGS Villa fork, revision
`84207424c3a988e6cafe6b50fe7d4d7e5f839929`. Its package metadata declares MIT.
The CLI retains source hashes, geometry, missing-data and resource checks around
that dependency; it does not bundle a copy of the native reader.

## Flatboi and VC3D

SLIM flattening invokes the external Flatboi executable from
[VC3D / Volume Cartographer](https://github.com/ScrollPrize/villa/tree/main/volume-cartographer).
The official archive URL, source revision and executable hashes are recorded in
[`provenance/flatboi.json`](provenance/flatboi.json). Docker downloads and extracts
that archive; the Python wheel does not bundle the executable.

Volume Cartographer derives from EduceLab's project and the Vesuvius community
forks, including the work of Hendrik Schilling and Sean Johnson. Its
[upstream license](https://github.com/ScrollPrize/villa/blob/fc25b4d1f160b494eee5e5f69726df2c1008bf26/volume-cartographer/LICENSE)
is GPL-3.0; the archive and its third-party components retain their upstream
notices and terms. This repository's MIT license does not relicense those tools.

## SD2 weights

Downloaded separately from `scrollprize/lasagna-fiber`, Hugging Face revision
`a9aaf89cc504206f4dda0f0398a4f3e263fee25f`, file
`s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt`.
SHA-256: `2528a46e38844c06e591084f1dc1af9442ccb45a17aae9b2a68441e6028bbdd6`.

Weights are not included or relicensed by this repository. Their upstream terms
and those of each original CT dataset apply independently. The PHerc0175A catalog
records its CT as CC BY-NC 4.0. This repository's MIT license does not replace that.

## Qual AFV fibre V2

Model: <https://huggingface.co/Qualzz20/afv_fiber_9um_v2>, revision
`2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81`. The upstream `model.py` and
`plans.json` are bundled unchanged under `winding_field._vendor`; exact hashes
are in `provenance/qual.json`. The adapter uses the upstream normalization and
architecture (`dynamic-network-architectures==0.4.4`).
On CPUs without oneDNN, the application adapter evaluates convolutions in depth
slabs to bound temporary allocations; upstream source files remain unchanged.

The separately downloaded checkpoint SHA-256 is
`b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967`.
Model code and weights are published under Apache-2.0; see
`licenses/qual-Apache-2.0.txt`. Weights are not bundled.

Spline generator: <https://github.com/Qualzz/AVF_SPLINE_GENERATOR>, pinned to
`3c8b73628ca56cb28042b9b2e79439b2e1c693d2`, Apache-2.0. Its V2 model outputs
use the AFV schema v1 container; V2 does not designate a different SQLite schema.

## Winding Surface Model (`AtlasWindingModel` + `dinovol_2`)

Source: <https://github.com/ScrollPrize/villa>, revision
`514d256b8c73e4bf6f6ac8037245ec8237ae6d71`.

Ten pure-PyTorch inference modules for `AtlasWindingModel` (`vesuvius/src/vesuvius/neural_tracing/winding_models/`)
and its DINOvol backbone (`dinovol/dinovol_2/`) are vendored under `winding_field._vendor`
with namespace-import rewrites, empty package initializers, and a small pure-PyTorch
`_timm_layers.py` shim adapted from `timm.layers` (`licenses/dinovol-Apache-2.0.txt`) to
avoid importing `torchvision`. Exact upstream and vendored file hashes are recorded in
`provenance/winding-surface.json`. Upstream licenses: MIT (`licenses/villa-MIT.txt`),
Apache-2.0 (`licenses/dinovol-Apache-2.0.txt`), and the DINOv3 License Agreement
(`licenses/dinovol-DINOv3-LICENSE.txt`).

The separately downloaded checkpoint (`scrollprize/winding_surface_model`, revision
`dcd02fe36a8dcc9bdda35c8b0b70106681e73992`, file `atlas_joint_192_v4_step9000.pt`,
1,945,523,111 bytes, SHA-256 `812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9`)
is not bundled or relicensed by this repository.
