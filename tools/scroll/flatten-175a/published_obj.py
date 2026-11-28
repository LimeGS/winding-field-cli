"""sha256 and size of the published OBJ of every level (HF LFS metadata, public, no token).

Usage: python published_obj.py OUT.json
Writes {"W-66": {"sha256": ..., "size": ...}, ...} for surfaces/W<w>/level.obj of
LimeGS/175A-fine-winding-field. extract-flatten.sh compares each re-extracted OBJ with it.
"""

import json
import sys

from huggingface_hub import HfApi


def main(out):
    api, found = HfApi(token=False), {}  # anonymous on purpose: the dataset is public
    for entry in api.list_repo_tree(
        "LimeGS/175A-fine-winding-field",
        path_in_repo="surfaces",
        repo_type="dataset",
        recursive=True,
    ):
        parts = entry.path.split("/")
        lfs = getattr(entry, "lfs", None)
        if len(parts) == 3 and parts[2] == "level.obj" and lfs is not None:
            sha = lfs["sha256"] if isinstance(lfs, dict) else lfs.sha256
            found[parts[1]] = dict(sha256=sha, size=entry.size)
    if len(found) != 98:
        raise SystemExit(f"expected 98 published OBJs, found {len(found)}")
    with open(out, "w") as f:
        json.dump(found, f, indent=1)
    print(f"{len(found)} published OBJ hashes -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
