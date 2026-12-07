"""tools/merge_spiral_stores.py: shards of every source, counts per source, reader fingerprint."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from winding_field import spiral_crossings as sc

TOOL = Path(__file__).resolve().parents[1] / "tools" / "merge_spiral_stores.py"
spec = importlib.util.spec_from_file_location("merge_spiral_stores", TOOL)
merge = importlib.util.module_from_spec(spec)
sys.modules["merge_spiral_stores"] = merge
spec.loader.exec_module(merge)


def store(root, rays, shards=1):
    """rays: list of crossing t arrays; split into ``shards`` shards."""
    root.mkdir(parents=True)
    parts = np.array_split(np.arange(len(rays)), shards)
    descs = []
    for s, idx in enumerate(parts):
        sub = [rays[i] for i in idx]
        arrays = dict(
            ray_origin_zyx=np.tile(np.float32([0, 64, 64]), (len(sub), 1)),
            ray_step_zyx=np.tile(np.float32([1, 0, 0]), (len(sub), 1)),
            crossing_offsets=np.r_[0, np.cumsum([len(r) for r in sub])].astype(np.int64),
            crossing_t=np.concatenate(sub).astype(np.float32),
            crossing_level=np.concatenate([np.arange(len(r)) for r in sub]).astype(np.int16),
            seed_winding=np.zeros(len(sub), np.int16),
        )
        (root / f"shard_{s}").mkdir()
        descs.append(
            dict(
                name=f"shard_{s}",
                arrays={k: sc._save(root / f"shard_{s}", k, v) for k, v in arrays.items()},
            )
        )
    n = sum(len(r) for r in rays)
    manifest = dict(
        artifact_type=sc.ARTIFACT_TYPE,
        format_version=1,
        coordinate_order="zyx",
        num_rays=len(rays),
        num_crossings=n,
        shards=descs,
    )
    manifest["fingerprint"] = sc.manifest_fingerprint(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_merge_keeps_every_shard_and_counts_rays_per_source(tmp_path):
    a = store(
        tmp_path / "a",
        [np.float32([1, 2, 3]), np.float32([4, 5, 6, 7]), np.float32([8, 9, 10])],
        shards=2,
    )
    b = store(tmp_path / "b", [np.float32([20, 40, 60])])
    out = tmp_path / "m"
    merge.main([str(a), str(b), "--labels", "sean", "wf", "--output", str(out)])
    man = json.loads((out / "manifest.json").read_text())
    assert man["fingerprint"] == sc.manifest_fingerprint(man)
    assert [s["name"] for s in man["shards"]] == ["s0_shard_0", "s0_shard_1", "s1_shard_0"]
    assert man["rays_per_source"] == {"sean": 3, "wf": 1}
    assert man["num_rays"] == 4 and man["num_crossings"] == 13
    # every shard reads back unchanged and passes its checksum (the reader's per-shard rule)
    t = []
    for shard in man["shards"]:
        for desc in shard["arrays"].values():
            assert sc._file_sha(out / shard["name"] / desc["file"]) == desc["sha256"]
        t.append(np.load(out / shard["name"] / shard["arrays"]["crossing_t"]["file"]))
    want = np.float32([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 40, 60])
    assert np.array_equal(np.concatenate(t), want)


def test_merge_refuses_a_tampered_source(tmp_path):
    a = store(tmp_path / "a", [np.float32([1, 2, 3])])
    b = store(tmp_path / "b", [np.float32([4, 5, 6])])
    f = next((b / "shard_0").glob("crossing_t*"))
    f.write_bytes(f.read_bytes()[:-4] + b"\0\0\0\0")
    with pytest.raises(SystemExit, match="checksum"):
        merge.main([str(a), str(b), "--output", str(tmp_path / "m")])
    assert not (tmp_path / "m").exists()


def test_load_reads_every_shard_of_a_merged_store(tmp_path):
    rays_a = [np.float32([1, 2, 3]), np.float32([4, 5, 6, 7])]
    rays_b = [np.float32([8, 9, 10]), np.float32([11, 12, 13, 14, 15])]
    a, b = store(tmp_path / "a", rays_a), store(tmp_path / "b", rays_b)
    out = tmp_path / "m"
    merge.main([str(a), str(b), "--output", str(out)])
    got = sc.load(out)
    assert len(got["ray_origin_zyx"]) == 4 and len(got["seed_winding"]) == 4
    assert got["crossing_offsets"].tolist() == [0, 3, 7, 10, 15]
    assert np.array_equal(got["crossing_t"], np.concatenate(rays_a + rays_b))


def test_merge_refuses_the_same_store_twice(tmp_path):
    a = store(tmp_path / "a", [np.float32([1, 2, 3])])
    with pytest.raises(SystemExit, match="given twice"):
        merge.main([str(a), str(a), "--labels", "x", "y", "--output", str(tmp_path / "m")])


def _with_voxel(root, um):
    man = json.loads((root / "manifest.json").read_text())
    man["source_attributes"] = dict(fit_voxel_um=um)
    man["fingerprint"] = sc.manifest_fingerprint(man)
    (root / "manifest.json").write_text(json.dumps(man))
    return root


def test_merge_carries_one_voxel_size_and_refuses_two(tmp_path):
    a = _with_voxel(store(tmp_path / "a", [np.float32([1, 2, 3])]), 8.64)
    b = _with_voxel(store(tmp_path / "b", [np.float32([4, 5, 6])]), 8.64)
    c = _with_voxel(store(tmp_path / "c", [np.float32([7, 8, 9])]), 9.6)
    merge.main([str(a), str(b), "--output", str(tmp_path / "ab")])
    assert sc.load(tmp_path / "ab")["manifest"]["source_attributes"]["fit_voxel_um"] == 8.64
    with pytest.raises(SystemExit, match="different fit voxel sizes"):
        merge.main([str(a), str(c), "--output", str(tmp_path / "ac")])
    assert not (tmp_path / "ac.partial").exists()
