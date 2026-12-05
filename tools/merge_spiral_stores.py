#!/usr/bin/env python3
"""Merge crossing stores into one store that villa loads as a single winding_inference input.

villa's fit takes one `winding_inference` directory, and its reader (spiral-fitting/
winding_supervision.py) concatenates every entry of the manifest's `shards`. This tool writes one
directory whose shards are the shards of each source store, in order, under new names
(`s<source>_<shard name>`), with their array files hard-linked when the filesystem allows it and
copied otherwise. Rays keep their sources' content exactly, and the fit samples them uniformly per
ray (no reweighting). The manifest records each source's path, fingerprint, ray and crossing counts
(`merged_from`, `rays_per_source`), and its fingerprint is recomputed with the reader's rule.

The stores must be in the same coordinate frame (zyx voxels of the same fit volume). The tool
checks the format and every array checksum, refuses the same store given twice and stores whose
manifests declare different fit voxel sizes, and carries that size into the merged manifest when
every source declares it. It cannot check the frame origin, and it does not look for rays that two
different sources share (overlapping --z-range exports would weigh those rays twice). The
`confidence/` side files of the sources are not carried.

    python tools/merge_spiral_stores.py SEAN_STORE OUR_STORE --labels sean winding-field --output B2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from winding_field import spiral_crossings as sc  # noqa: E402


def _place(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def merge(stores, labels, output):
    out = Path(output)
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        raise SystemExit(f"leftover partial output: {tmp}")
    tmp.mkdir(parents=True)
    shards, sources, voxels = [], [], {}
    for k, (path, label) in enumerate(zip(stores, labels)):
        root = Path(path)
        man = json.loads((root / "manifest.json").read_text())
        if man.get("artifact_type") != sc.ARTIFACT_TYPE:
            raise SystemExit(f"not a crossing store: {root}")
        if int(man.get("format_version", -1)) != sc.FORMAT_VERSION:
            raise SystemExit(f"unsupported format version: {root}")
        if man.get("coordinate_order") != "zyx":
            raise SystemExit(f"coordinates must be zyx: {root}")
        if man.get("fingerprint") != sc.manifest_fingerprint(man):
            raise SystemExit(f"manifest fingerprint mismatch: {root}")
        if man["fingerprint"] in {s["fingerprint"] for s in sources}:
            raise SystemExit(f"the same store is given twice: {root}")
        vox = man.get("source_attributes", {}).get("fit_voxel_um")
        if vox is not None:
            voxels[label] = float(vox)
        names = []
        for shard in man["shards"]:
            name = f"s{k}_{shard['name']}"
            (tmp / name).mkdir()
            for desc in shard["arrays"].values():
                file = root / shard["name"] / desc["file"]
                if sc._file_sha(file) != desc["sha256"]:
                    raise SystemExit(f"checksum mismatch: {file}")
                _place(file, tmp / name / desc["file"])
            shards.append(dict(shard, name=name))
            names.append(name)
        sources.append(
            dict(
                label=label,
                path=str(root),
                fingerprint=man["fingerprint"],
                num_rays=int(man["num_rays"]),
                num_crossings=int(man["num_crossings"]),
                shards=names,
                coordinate_space=man.get("coordinate_space") or man.get("coordinate_units"),
            )
        )
    manifest = dict(
        artifact_type=sc.ARTIFACT_TYPE,
        format_version=sc.FORMAT_VERSION,
        coordinate_order="zyx",
        export_mode="merged",
        num_rays=sum(s["num_rays"] for s in sources),
        num_crossings=sum(s["num_crossings"] for s in sources),
        rays_per_source={s["label"]: s["num_rays"] for s in sources},
        merged_from=sources,
        shards=shards,
    )
    if len(set(voxels.values())) > 1:
        shutil.rmtree(tmp)
        raise SystemExit(f"stores are in different fit voxel sizes (um): {voxels}")
    if voxels and len(voxels) == len(sources):  # carried so later tools keep the unit
        manifest["source_attributes"] = dict(fit_voxel_um=next(iter(voxels.values())))
    manifest["fingerprint"] = sc.manifest_fingerprint(manifest)
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stores", nargs="+", help="crossing store directories, in shard order")
    p.add_argument("--output", required=True)
    p.add_argument("--labels", nargs="+", help="one name per store (default: directory names)")
    args = p.parse_args(argv)
    labels = args.labels or [Path(s).name for s in args.stores]
    if len(labels) != len(args.stores) or len(set(labels)) != len(labels):
        raise SystemExit("--labels needs one distinct name per store")
    m = merge(args.stores, labels, args.output)
    print(
        json.dumps(
            dict(
                output=args.output,
                rays_per_source=m["rays_per_source"],
                num_rays=m["num_rays"],
                num_crossings=m["num_crossings"],
                fingerprint=m["fingerprint"],
            )
        )
    )


if __name__ == "__main__":
    main()
