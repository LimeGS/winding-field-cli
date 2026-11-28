# PHerc0175A: extract and flatten the main sheet of every level on rented CPU hosts

Run scripts for the 98 levels (W −127..−30) of the converged fine field
(`LimeGS/175A-fine-winding-field`, `field-run2-final`, checkpoint sha256 `28ba38d3…cfab7`).
They are not part of the installed package.

What a level costs (W −66, one core of an i9-9900K): extraction 23 min, then
`render-ct --main-sheet-only` 84 min (decimate 14, prepare 7, SLIM solve 56, raster and
TIFXYZ 7); 17 GiB of RAM (19 GiB for the largest level); 11 GB of disk in flight, 4 GB kept.

The SLIM solve is bound by memory bandwidth, not by cores: on two DDR4 channels, 4 solves
at once run 1.29× slower each and 6 run 1.53× slower (3.9× the throughput of one). Rent by
memory channels (about two full-speed solves per DDR4 channel), whole machines only, and
split the levels over the hosts in proportion to their channels (`SHARD`).

| File | Use |
|---|---|
| `host-setup.sh` | `COMMIT=<cli sha> bash host-setup.sh`: packages, CLI at that commit (`tools/install-runtime.sh cpu`), Flatboi, field download (public, no token), level configs |
| `configs_175a.py` | the 98 requests, equal to the published `surfaces/W<w>/config.json` except `field.path` |
| `published_obj.py` | sha256 of the published OBJs; each re-extracted OBJ is compared with it (`MESHDIFF`) |
| `calibrate.sh` | `bash calibrate.sh K [N]`: K pinned SLIM solves of the W −66 benchmark, seconds per iteration |
| `host-run.sh` | `plan`, `start` (needs `J`, and `SHARD` or `LIST`), `status`, `stop`, `upload` |
| `extract-flatten.sh` | the batch: one process per level, pinned per NUMA node, resumable |
| `upload_levels.py` | rolling upload of the products of finished levels (about 15 files, 230 MB per level) |
| `summary.py` | one line per level |

Order on a host (root, Ubuntu 22.04 or 24.04, `R=/workspace/175a`):

```bash
COMMIT=<cli main sha> bash host-setup.sh
bash calibrate.sh 1; bash calibrate.sh <half the levels>; bash calibrate.sh <all the levels>   # optional
SHARD=0-1/5 bash host-run.sh plan
SHARD=0-1/5 J=<levels in flight> bash host-run.sh start
bash host-run.sh status
bash host-run.sh upload        # token in $R/hf-token, mode 600
```

Output per level in `$R/out/W<w>/`: `mesh/` (OBJ, `MESH.json`), `flat/LEVEL.json`,
`flat/component-*/tifxyz/` (x, y, z in level-0 voxels of the 8.64 µm volume, `scale` 0.25 at
34.56 µm per pixel), and the markers `DONE`, `SHORT` (finished under its coverage target),
`FAILED`, `MESHDIFF`, `UPLOADED`. VC3D (`vc_tifxyz2obj`) opens this TIFXYZ as written.

`lists/level-faces.json` has the faces of each published level (2,235 M in all; W −50 is the
largest with 36.8 M, W −127 the smallest with 2.5 M). Work and peak memory per level scale
with it. `lists/*.txt` are `LIST` files for a pair of hosts of different speed: the slow host
takes the smallest levels up to its share of the memory channels and of its RAM (`assign.py`).
