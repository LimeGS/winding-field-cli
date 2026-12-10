"""tools/orient_spiral_store.py: inward rays are reversed onto the same crossing points."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from winding_field import spiral_crossings as sc

TOOL = Path(__file__).resolve().parents[1] / "tools" / "orient_spiral_store.py"
spec = importlib.util.spec_from_file_location("orient_spiral_store", TOOL)
orient = importlib.util.module_from_spec(spec)
sys.modules["orient_spiral_store"] = orient
spec.loader.exec_module(orient)


def store(root, rays):
    """rays: list of (origin zyx, step zyx, t, levels)."""
    (root / "shard_0").mkdir(parents=True)
    arrays = dict(
        ray_origin_zyx=np.float32([r[0] for r in rays]),
        ray_step_zyx=np.float32([r[1] for r in rays]),
        crossing_offsets=np.r_[0, np.cumsum([len(r[2]) for r in rays])].astype(np.int64),
        crossing_t=np.concatenate([r[2] for r in rays]).astype(np.float32),
        crossing_level=np.concatenate([r[3] for r in rays]).astype(np.int16),
        seed_winding=np.int16([r[3][0] for r in rays]),
    )
    manifest = dict(
        artifact_type=sc.ARTIFACT_TYPE,
        format_version=1,
        coordinate_order="zyx",
        num_rays=len(rays),
        num_crossings=int(arrays["crossing_t"].size),
        source_attributes=dict(fit_voxel_um=9.6),
        shards=[
            dict(
                name="shard_0",
                arrays={k: sc._save(root / "shard_0", k, v) for k, v in arrays.items()},
            )
        ],
    )
    manifest["fingerprint"] = sc.manifest_fingerprint(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "confidence").mkdir()
    np.save(root / "confidence" / "median_gap_um.npy", np.arange(len(rays), dtype=np.float32))
    return root


def points(s):
    off = s["crossing_offsets"]
    ray = np.repeat(np.arange(len(off) - 1), np.diff(off))
    return s["ray_origin_zyx"][ray] + s["crossing_t"][:, None] * s["ray_step_zyx"][ray]


def umbilicus(tmp_path):
    f = tmp_path / "umb.json"  # axis along z at y = 100, x = 100
    f.write_text(json.dumps([dict(x=100, y=100, z=0), dict(x=100, y=100, z=50)]))
    return f


RAYS = [
    ((10, 100, 120), (0, 0, 1), [1, 3, 5, 7], [4, 5, 6, 7]),  # outward along +x
    ((10, 100, 160), (0, 0, -1), [2, 4, 6], [-3, -2, -1]),  # inward along -x
    ((10, 130, 100), (0.0, -0.3, 0.954), [1, 3, 5], [0, 1, 2]),  # obliquely inward
    ((10, 100, 140), (0, 1, 0), [-4, 0, 4], [8, 9, 10]),  # tangent: radius equal at both ends
]


def test_inward_rays_are_reversed_onto_the_same_points(tmp_path):
    src = store(tmp_path / "in", RAYS)
    out = tmp_path / "out"
    orient.main([str(src), "--umbilicus", str(umbilicus(tmp_path)), "--output", str(out)])
    a, b = sc.load(src), sc.load(out)
    assert np.array_equal(a["crossing_offsets"], b["crossing_offsets"])
    assert np.array_equal(b["ray_step_zyx"][0], a["ray_step_zyx"][0])  # outward ray untouched
    assert np.array_equal(b["crossing_t"][:4], a["crossing_t"][:4])
    assert np.array_equal(b["ray_step_zyx"][1], -a["ray_step_zyx"][1])
    assert b["crossing_t"][4:7].tolist() == [-6, -4, -2]
    assert b["crossing_level"][4:7].tolist() == [1, 2, 3]  # same sheets, rising outward
    assert b["seed_winding"].tolist() == [4, 3, 0, 8]
    # every ray: the same crossing points (listed from the other end when reversed)
    pa, pb = points(a), points(b)
    for lo, hi in zip(a["crossing_offsets"][:-1], a["crossing_offsets"][1:]):
        same = np.allclose(pa[lo:hi], pb[lo:hi], atol=1e-4)
        assert same or np.allclose(pa[lo:hi][::-1], pb[lo:hi], atol=1e-4)
    # and now no ray runs inward by villa's measure
    lookup = orient.umbilicus_lookup(umbilicus(tmp_path))
    trend = orient.radius_trend(
        b["ray_origin_zyx"].astype(float),
        b["ray_step_zyx"].astype(float),
        b["crossing_t"].astype(float),
        b["crossing_offsets"],
        lookup,
    )
    assert (trend >= -1e-6).all()
    att = b["manifest"]["source_attributes"]
    assert att["orientation"]["rays_reversed"] == 2 and att["fit_voxel_um"] == 9.6
    assert att["oriented_from_fingerprint"] == a["manifest"]["fingerprint"]


def test_drop_ambiguous_removes_tangent_rays_from_every_array(tmp_path):
    src = store(tmp_path / "in", RAYS)
    man = json.loads((src / "manifest.json").read_text())
    man["crossings_per_ray"] = dict(min=1, max=99)
    man["fingerprint"] = sc.manifest_fingerprint(man)
    (src / "manifest.json").write_text(json.dumps(man))
    out = tmp_path / "out"
    orient.main(
        [str(src), "--umbilicus", str(umbilicus(tmp_path)), "--output", str(out)]
        + ["--drop-ambiguous", "0.5"]
    )
    b = sc.load(out)
    # the tangent ray and the obliquely inward one (trend between -0.5 and 0) are both ambiguous
    assert len(b["ray_origin_zyx"]) == 2 and b["crossing_offsets"].tolist() == [0, 4, 7]
    assert b["manifest"]["source_attributes"]["orientation"]["rays_dropped"] == 2
    assert b["manifest"]["crossings_per_ray"] == dict(min=3, max=4)
    assert np.load(out / "confidence" / "median_gap_um.npy").tolist() == [0, 1]
    lookup = orient.umbilicus_lookup(umbilicus(tmp_path))
    empty = orient.radius_trend(
        np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.array([0], np.int64), lookup
    )
    assert len(empty) == 0
