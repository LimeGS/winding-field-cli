"""tools/snap_spiral_store.py on a synthetic CT with bright planes at known depths."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from winding_field import spiral_crossings as sc

TOOL = Path(__file__).resolve().parents[1] / "tools" / "snap_spiral_store.py"
spec = importlib.util.spec_from_file_location("snap_spiral_store", TOOL)
snap = importlib.util.module_from_spec(spec)
sys.modules["snap_spiral_store"] = snap  # worker processes unpickle its functions by name
spec.loader.exec_module(snap)

PLANES = (20, 40, 60, 80)  # CT voxels along z


def ct_cache(root):
    z = np.arange(128.0)
    prof = sum(np.exp(-0.5 * ((z - p) / 1.5) ** 2) for p in PLANES)
    vol = np.broadcast_to((40 + 200 * prof)[:, None, None], (128, 128, 128)).astype(np.uint8)
    (root / "0" / "0").mkdir(parents=True)
    vol.tofile(root / "0" / "0" / "0")
    meta = dict(
        shape=[128, 128, 128],
        chunks=[128, 128, 128],
        dtype="|u1",
        compressor=None,
        fill_value=0,
        order="C",
        filters=None,
        zarr_format=2,
    )
    (root / ".zarray").write_text(json.dumps(meta))
    return root


def store(root, rays, origin=(0, 64, 64), voxel_um=9.6):
    """rays: list of crossing t (store voxels) along +z from ``origin``."""
    (root / "shard_0").mkdir(parents=True)
    n = len(rays)
    arrays = dict(
        ray_origin_zyx=np.tile(np.float32(origin), (n, 1)),
        ray_step_zyx=np.tile(np.float32([1, 0, 0]), (n, 1)),
        crossing_offsets=np.r_[0, np.cumsum([len(r) for r in rays])].astype(np.int64),
        crossing_t=np.concatenate(rays).astype(np.float32),
        crossing_level=np.concatenate([np.arange(len(r)) for r in rays]).astype(np.int16),
        seed_winding=np.zeros(n, np.int16),
    )
    desc = {k: sc._save(root / "shard_0", k, v) for k, v in arrays.items()}
    manifest = dict(
        artifact_type=sc.ARTIFACT_TYPE,
        format_version=1,
        coordinate_order="zyx",
        num_rays=n,
        num_crossings=int(arrays["crossing_t"].size),
        source_attributes=dict(fit_voxel_um=voxel_um),
        shards=[dict(name="shard_0", arrays=desc)],
    )
    manifest["fingerprint"] = sc.manifest_fingerprint(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_snap_moves_crossings_onto_planes_and_keeps_levels(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    src = store(tmp_path / "in", [np.float32([22, 37, 63, 78]), np.float32([30, 35, 40, 45])])
    out = tmp_path / "out"
    snap.main(
        [str(src), "--cache", str(cache), "--offline", "--output", str(out), "--min-gap-um", "110"]
    )
    got = sc.load(out)
    assert got["manifest"]["num_rays"] == 1  # the 5-voxel (48 um) ray is below the 110 um floor
    assert np.allclose(got["crossing_t"], PLANES, atol=0.3)
    assert np.array_equal(got["crossing_level"], np.arange(4))
    assert got["manifest"]["source_attributes"]["ct_snap"]["window"] == 0.3


def test_snap_leaves_a_crossing_without_a_maximum_in_its_window(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    src = store(tmp_path / "in", [np.float32([22, 50, 78])])  # 50 is 10 vx from both planes
    out = tmp_path / "out"
    snap.main(
        [str(src), "--cache", str(cache), "--offline", "--output", str(out), "--window", "0.2"]
    )
    t = sc.load(out)["crossing_t"]
    assert np.allclose(t[[0, 2]], [20, 80], atol=0.3) and abs(t[1] - 50) < 1e-4


def test_phase_shifts_a_ray_rigidly_onto_the_planes(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    src = store(tmp_path / "in", [np.float32([23, 43, 63, 83])])  # 3 vx past every plane
    out = tmp_path / "out"
    snap.main([str(src), "--cache", str(cache), "--offline", "--output", str(out), "--phase"])
    got = sc.load(out)
    t = got["crossing_t"]
    assert np.allclose(t, PLANES, atol=0.3)
    assert np.allclose(np.diff(t), 20, atol=1e-4)  # spacing kept exactly
    assert np.array_equal(got["crossing_level"], np.arange(4))
    assert got["manifest"]["source_attributes"]["ct_snap"]["mode"] == "phase"


def test_phase_leaves_a_ray_without_an_interior_optimum(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    src = store(tmp_path / "in", [np.float32([30, 50, 70])])  # halfway between planes
    out = tmp_path / "out"
    snap.main(
        [
            str(src),
            "--cache",
            str(cache),
            "--offline",
            "--output",
            str(out),
            "--phase",
            "--window",
            "0.2",
        ]
    )  # +-4 vx cannot reach a plane 10 vx away
    assert np.allclose(sc.load(out)["crossing_t"], [30, 50, 70], atol=1e-4)


def test_no_cache_workers_match_the_serial_run_and_write_no_ct(tmp_path):
    ct = ct_cache(tmp_path / "ct")  # a zarr v2 directory, served as file://
    rays = [np.float32([23, 43, 63, 83]), np.float32([22, 37, 63, 78]), np.float32([30, 50, 70])]
    src = store(tmp_path / "in", rays)
    ser, par = tmp_path / "ser", tmp_path / "par"
    snap.main([str(src), "--cache", str(ct), "--offline", "--output", str(ser), "--phase"])
    empty = tmp_path / "empty"
    empty.mkdir()
    snap.main(
        [
            str(src),
            "--cache",
            str(empty),
            "--ct-url",
            ct.as_uri(),
            "--output",
            str(par),
            "--phase",
            "--no-cache",
            "--workers",
            "2",
            "--block-chunks",
            "1",
        ]
    )
    a, b = sc.load(ser), sc.load(par)
    for k in ("crossing_t", "crossing_offsets", "crossing_level", "ray_origin_zyx"):
        assert np.array_equal(a[k], b[k])
    assert not any(empty.iterdir())  # no chunk and no .zarray written


def test_ct_scale_reads_a_coarser_ct_level_and_writes_store_voxels(tmp_path):
    cache = ct_cache(tmp_path / "ct")  # CT voxels are 2 store voxels (store 4.8 um, CT 9.6 um)
    t = 2 * np.float32(PLANES) + 6  # 3 CT voxels past every plane, in store voxels
    src = store(tmp_path / "in", [t], origin=(0, 128, 128), voxel_um=4.8)
    out = tmp_path / "out"
    snap.main(
        [str(src), "--cache", str(cache), "--offline", "--output", str(out), "--phase"]
        + ["--ct-scale", "2"]
    )
    got = sc.load(out)
    assert np.allclose(got["crossing_t"], 2 * np.float32(PLANES), atol=0.6)
    assert np.allclose(np.diff(got["crossing_t"]), 40, atol=1e-4)
    assert got["manifest"]["source_attributes"]["ct_snap"]["ct_scale"] == 2.0


def test_torch_device_samples_the_same_values(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    rays = [np.float32([23, 43, 63, 83]), np.float32([22, 37, 63, 78]), np.float32([30, 50, 70])]
    src = store(tmp_path / "in", rays)
    a, b = tmp_path / "a", tmp_path / "b"
    snap.main([str(src), "--cache", str(cache), "--offline", "--output", str(a), "--phase"])
    snap.main(
        [str(src), "--cache", str(cache), "--offline", "--output", str(b), "--phase"]
        + ["--device", "cpu"]
    )
    assert sc.load(a)["manifest"]["fingerprint"] == sc.load(b)["manifest"]["fingerprint"]
    rng = np.random.default_rng(0)
    p = rng.uniform(-3, 131, (5000, 3))  # includes points outside the volume
    ct = snap.U8Zarr("unused", cache, offline=True)
    want = ct.sample(p)
    ct.device = "cpu"
    assert np.array_equal(want, ct.sample(p))


def test_checkpoint_resumes_from_finished_blocks(tmp_path):
    ct = ct_cache(tmp_path / "ct")
    rays = [np.float32([23, 43, 63, 83]), np.float32([22, 37, 63, 78]), np.float32([30, 50, 70])]
    src = store(tmp_path / "in", rays)
    ckpt = tmp_path / "ckpt"
    args = [str(src), "--cache", str(ct), "--ct-url", ct.as_uri(), "--phase", "--no-cache"]
    args += ["--workers", "2", "--block-chunks", "1", "--checkpoint", str(ckpt)]
    snap.main(args + ["--output", str(tmp_path / "a")])
    ref = tmp_path / "ref"
    snap.main(args[:-2] + ["--output", str(ref)])
    a = sc.load(tmp_path / "a")
    assert np.array_equal(a["crossing_t"], sc.load(ref)["crossing_t"])
    blocks = sorted(ckpt.glob("block_*.npz"))
    assert len(blocks) == 1
    # a rerun reads the finished block instead of snapping again: mark it and look for the mark
    z = dict(np.load(blocks[0]))
    z["t"] = z["t"] + 0.5
    np.savez(blocks[0], **z)
    snap.main(args + ["--output", str(tmp_path / "b")])
    assert np.allclose(sc.load(tmp_path / "b")["crossing_t"], a["crossing_t"] + 0.5)


def test_checkpoint_refuses_other_options(tmp_path):
    ct = ct_cache(tmp_path / "ct")
    src = store(tmp_path / "in", [np.float32([23, 43, 63, 83])])
    ckpt = tmp_path / "ckpt"
    args = [str(src), "--cache", str(ct), "--ct-url", ct.as_uri(), "--phase", "--no-cache"]
    args += ["--checkpoint", str(ckpt)]
    snap.main(args + ["--output", str(tmp_path / "a")])
    try:
        snap.main(args + ["--window", "0.2", "--output", str(tmp_path / "b")])
    except SystemExit as e:
        assert "another store or other options" in str(e)
    else:
        raise AssertionError("a checkpoint from other options was reused")


def test_checkpoint_block_round_trip(tmp_path):
    res = [(7, np.float64([1.5, 2.5]), 2), (3, None, 0), (9, np.float64([4.0]), 1)]
    f = tmp_path / "block.npz"
    snap._save_block(f, res)
    got = snap._load_block(f)
    assert [(i, m) for i, _, m in got] == [(7, 2), (3, 0), (9, 1)]
    assert got[1][1] is None
    assert np.array_equal(got[0][1], res[0][1]) and np.array_equal(got[2][1], res[2][1])


def test_download_retries_a_truncated_response(tmp_path, monkeypatch):
    import http.client

    body = bytes(128**3)
    calls = []

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            calls.append(1)
            if len(calls) == 1:
                raise http.client.IncompleteRead(b"partial", 10)
            return body

    monkeypatch.setattr(snap.urllib.request, "urlopen", lambda *a, **k: Resp())
    monkeypatch.setattr(snap.time, "sleep", lambda s: None)
    ct = snap.U8Zarr.__new__(snap.U8Zarr)
    ct.url = "https://example.invalid/ct"
    assert ct._download((0, 0, 0)) == body
    assert len(calls) == 2


def test_chunk_keys_cover_all_eight_corner_chunks():
    class CT:
        shape = np.array([256, 256, 256])

    # floor (127, 127, 10): corners straddle z and y, so four chunks hold them
    keys = snap._chunk_keys(CT, np.array([[127.5, 127.5, 10.5]]))
    assert set(keys) >= {(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)}


def test_snapping_a_merged_store_keeps_every_shard(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    a = store(tmp_path / "a", [np.float32([23, 43, 63, 83])])
    b = store(tmp_path / "b", [np.float32([22, 42, 62, 82]), np.float32([24, 44, 64])])
    spec_m = importlib.util.spec_from_file_location(
        "merge_spiral_stores", TOOL.with_name("merge_spiral_stores.py")
    )
    merge = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(merge)
    merged, out = tmp_path / "m", tmp_path / "out"
    merge.main([str(a), str(b), "--output", str(merged)])
    snap.main([str(merged), "--cache", str(cache), "--offline", "--output", str(out), "--phase"])
    got = sc.load(out)
    assert len(got["ray_origin_zyx"]) == 3 and got["crossing_offsets"].tolist() == [0, 4, 8, 11]


def test_min_gap_needs_a_voxel_size_when_the_manifest_has_none(tmp_path):
    cache = ct_cache(tmp_path / "ct")
    src = store(tmp_path / "in", [np.float32([23, 43, 63, 83])])
    man = json.loads((src / "manifest.json").read_text())
    del man["source_attributes"]
    man["fingerprint"] = sc.manifest_fingerprint(man)
    (src / "manifest.json").write_text(json.dumps(man))
    args = [str(src), "--cache", str(cache), "--offline", "--phase", "--min-gap-um", "150"]
    try:
        snap.main(args + ["--output", str(tmp_path / "a")])
    except SystemExit as e:
        assert "--fit-voxel-um" in str(e)
    else:
        raise AssertionError("a store without a voxel size was floored in assumed 9.6 um voxels")
    snap.main(args + ["--fit-voxel-um", "8.64", "--output", str(tmp_path / "b")])
    assert len(sc.load(tmp_path / "b")["ray_origin_zyx"]) == 1  # gap 20 vx = 172.8 um >= 150
