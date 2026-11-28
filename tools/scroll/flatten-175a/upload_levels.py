"""Rolling upload of finished levels to HF: the products only, nothing is deleted locally.

Loop: every --every seconds, take up to --batch levels OUT/W*/ with DONE and no UPLOADED,
upload their products to REPO under PREFIX/W<w>/ in one commit, check every uploaded file is
in the repo with the same size, then write UPLOADED. Exits when OUT/ALL_DONE exists and
nothing is pending (or with --once after one pass).

Uploaded per level (about 15 files, ~230 MB at 34.56 um):
  mesh/MESH.json                         the extracted mesh's manifest (the OBJ itself is
                                         already in the repo under surfaces/W<w>/)
  flat.decimated/decimated.npz, DECIMATION.json   the mesh that was flattened
  flat/LEVEL.json, IDENTITY.json, SCROLL-RENDER.json
  flat/component-*/tifxyz/*  (x.tif, y.tif, z.tif, meta.json, .segment.json)
  flat/component-*/RENDER.json, TIFXYZ.json, TIFXYZ-MASK.json, *.png
Not uploaded: mesh.sqlite, the OBJ, work.sqlite, ct-source.sqlite, charts/, uv/, tiles/
(internal state: ~20,000 files per level).

Needs HF_TOKEN in the environment (never printed). Usage:
  HF_TOKEN=... python upload_levels.py OUT --repo LimeGS/175A-fine-winding-field --prefix flattened
  python upload_levels.py OUT --repo x --dry-run     # list what would go, upload nothing
"""

import argparse
import sys
import time
from pathlib import Path

TOP = ("LEVEL.json", "IDENTITY.json", "SCROLL-RENDER.json")
COMPONENT = ("RENDER.json", "TIFXYZ.json", "TIFXYZ-MASK.json")


def pending(out):
    return sorted(
        d for d in out.glob("W*") if (d / "DONE").exists() and not (d / "UPLOADED").exists()
    )


def files(level):
    found = [level / "mesh" / "MESH.json"]
    found += [level / "flat.decimated" / n for n in ("decimated.npz", "DECIMATION.json")]
    found += [level / "flat" / n for n in TOP]
    for component in sorted((level / "flat").glob("component-*")):
        if not (component / "tifxyz").is_dir():
            continue
        found += [component / n for n in COMPONENT]
        found += sorted(component.glob("*.png"))
        found += sorted(p for p in (component / "tifxyz").iterdir() if p.is_file())
    return [p for p in found if p.is_file()]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out")
    a.add_argument("--repo", required=True)
    a.add_argument("--prefix", default="flattened")
    a.add_argument("--batch", type=int, default=10)
    a.add_argument("--every", type=int, default=120)
    a.add_argument("--once", action="store_true")
    a.add_argument("--dry-run", action="store_true")
    args = a.parse_args()
    out = Path(args.out)
    if args.dry_run:
        for level in pending(out):
            got = files(level)
            print(
                f"{level.name}: {len(got)} files, {sum(p.stat().st_size for p in got) / 1e6:.0f} MB"
            )
            for p in got:
                print(f"  {args.prefix}/{level.name}/{p.relative_to(level)}  {p.stat().st_size}")
        return 0
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    while True:
        todo = pending(out)[: args.batch]
        if not todo:
            if args.once or (out / "ALL_DONE").exists():
                print("uploader: nothing pending", flush=True)
                return 0
            time.sleep(args.every)
            continue
        ops, local = [], {}
        for level in todo:
            got = files(level)
            if (
                not any(p.name == "x.tif" for p in got)
                or not (level / "flat" / "LEVEL.json").is_file()
            ):
                print(
                    f"uploader: {level.name} has DONE but no TIFXYZ or LEVEL.json; stopping",
                    flush=True,
                )
                return 1
            for p in got:
                remote = f"{args.prefix}/{level.name}/{p.relative_to(level)}"
                ops.append(CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(p)))
                local[remote] = p.stat().st_size
        names = ",".join(d.name for d in todo)
        for attempt in range(4):
            try:
                api.create_commit(
                    args.repo,
                    repo_type="dataset",
                    operations=ops,
                    commit_message=f"175A flattened main sheets {names}",
                )
                break
            except Exception as error:  # network/HF hiccup: back off and retry the same commit
                print(
                    f"uploader: commit failed ({type(error).__name__}), retry {attempt + 1}",
                    flush=True,
                )
                time.sleep(30 * 2**attempt)
        else:
            print("uploader: giving up on this batch", flush=True)
            return 1
        remote = {}
        for level in todo:
            for entry in api.list_repo_tree(
                args.repo,
                path_in_repo=f"{args.prefix}/{level.name}",
                repo_type="dataset",
                recursive=True,
            ):
                if hasattr(entry, "size"):
                    remote[entry.path] = entry.size
        missing = [k for k, v in local.items() if remote.get(k) != v]
        if missing:
            print(
                f"uploader: {len(missing)} files missing/different after commit: {missing[:5]}",
                flush=True,
            )
            return 1
        for level in todo:
            (level / "UPLOADED").write_text(time.strftime("%FT%TZ", time.gmtime()))
        print(
            f"uploader: uploaded {names} ({len(local)} files, {sum(local.values()) / 1e9:.2f} GB)",
            flush=True,
        )
        if args.once and not pending(out):
            return 0


if __name__ == "__main__":
    sys.exit(main())
