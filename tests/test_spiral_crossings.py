"""Ray crossings for villa's spiral fit, on analytic fields with known sheets."""

import hashlib
import json

import numpy as np
import pytest

from winding_field import spiral_crossings as sc

SPACING = 10.0  # field node spacing, micrometres
SHEET = 50.0  # sheet spacing, micrometres
SHAPE = (24, 64, 64)  # ZYX nodes


def geometry(sheet_step=1.0, origin=(0.0, 0.0, 0.0)):
    return dict(
        frame="synthetic/test-XYZ",
        voxel_um=1.0,
        origin_xyz=list(origin),
        spacing_xyz=[SPACING] * 3,
        shape_zyx=list(SHAPE),
        sheet_step=sheet_step,
    )


def centre_um(origin=(0.0, 0.0, 0.0)):
    return np.asarray(origin[:2]) + SPACING * (np.asarray(SHAPE[:0:-1]) - 1) / 2


def cylinders(sheet_step=1.0, origin=(0.0, 0.0, 0.0)):
    z, y, x = np.indices(SHAPE).astype(float)
    cx, cy = centre_um(origin)
    r = np.hypot(origin[0] + x * SPACING - cx, origin[1] + y * SPACING - cy)
    return (r / SHEET + 0.3) * sheet_step


def descriptor(tmp_path, values, mask=None):
    path = tmp_path / "field.npy"
    np.save(path, values.astype(np.float32))
    field = dict(kind="npy", path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if mask is not None:
        mpath = tmp_path / "mask.npy"
        np.save(mpath, mask)
        field["mask"] = dict(path=str(mpath), sha256=hashlib.sha256(mpath.read_bytes()).hexdigest())
    return field


def run(tmp_path, values, *, mask=None, name="out", sheet_step=1.0, origin=(0, 0, 0), **opts):
    source = dict(field=descriptor(tmp_path, values, mask), geometry=geometry(sheet_step, origin))
    options = dict(seed_spacing=8, max_ray_um=400, block_nodes=16, edge_trim=1)
    options.update(opts)
    out = tmp_path / name
    result = sc.export(source, out, fit_voxel_um=5.0, **options)
    return result, sc.load(out)


def crossing_points(store):
    origin, step = store["ray_origin_zyx"], store["ray_step_zyx"]
    offsets, t = store["crossing_offsets"], store["crossing_t"]
    ray = np.repeat(np.arange(len(origin)), np.diff(offsets))
    return origin[ray] + t[:, None] * step[ray], ray


def test_cylinders_cross_at_integer_radii(tmp_path):
    result, store = run(tmp_path, cylinders())
    assert result["rays"] > 20
    points_fit, ray = crossing_points(store)
    um = points_fit[:, ::-1] * 5.0  # fit voxels -> micrometre XYZ
    cx, cy = centre_um()
    radius = np.hypot(um[:, 0] - cx, um[:, 1] - cy)
    expected = (store["crossing_level"] - 0.3) * SHEET
    assert np.max(np.abs(radius - expected)) < 1.0  # well under one field node
    # levels step by exactly one along every ray and t increases
    offsets = store["crossing_offsets"]
    for a, b in zip(offsets[:-1], offsets[1:]):
        assert np.all(np.diff(store["crossing_level"][a:b]) == 1)
        assert np.all(np.diff(store["crossing_t"][a:b]) > 0)
    # rays point outward (toward W + 1) and are unit vectors
    assert np.allclose(np.linalg.norm(store["ray_step_zyx"], axis=1), 1, atol=1e-5)


def test_sheet_step_and_origin_are_honoured(tmp_path):
    origin = (100.0, -40.0, 30.0)
    _, store = run(
        tmp_path, cylinders(sheet_step=6.0, origin=origin), sheet_step=6.0, origin=origin
    )
    points_fit, _ = crossing_points(store)
    um = points_fit[:, ::-1] * 5.0
    cx, cy = centre_um(origin)
    radius = np.hypot(um[:, 0] - cx, um[:, 1] - cy)
    assert np.max(np.abs(radius - (store["crossing_level"] - 0.3) * SHEET)) < 1.0
    _, shifted = run(tmp_path, cylinders(), name="shift", fit_origin_um=(10.0, 0.0, 0.0))
    assert shifted["ray_origin_zyx"].size


def test_fold_cuts_rays(tmp_path):
    values = cylinders()
    z, y, x = np.indices(SHAPE)
    # a W retreat on one side of the scroll (x > 48 nodes): sheets fold back
    fold = x > 48
    values[fold] = 2 * values[:, :, 48:49].repeat(SHAPE[2], 2)[fold] - values[fold]
    _, store = run(tmp_path, values, name="fold")
    points_fit, ray = crossing_points(store)
    x_node = points_fit[:, 2] * 5.0 / SPACING
    # no ray keeps crossings on both sides of the fold
    left = np.bincount(ray, x_node < 48, minlength=len(store["ray_origin_zyx"])) > 0
    right = np.bincount(ray, x_node > 49, minlength=len(store["ray_origin_zyx"])) > 0
    assert not (left & right).any()
    reasons = np.load(tmp_path / "fold" / "confidence" / "cut_reason.npy")
    assert (reasons == sc.CUT["retreat"]).any()


def test_hole_cuts_rays_and_skipped_sheet_breaks_gap(tmp_path):
    values = cylinders()
    mask = np.ones(SHAPE, bool)
    mask[:, 28:36, 40:48] = False
    _, store = run(tmp_path, values, mask=mask, name="hole")
    points_fit, _ = crossing_points(store)
    node = points_fit * 5.0 / SPACING
    inside = (node[:, 1] > 28) & (node[:, 1] < 35) & (node[:, 2] > 40) & (node[:, 2] < 47)
    assert not inside.any()
    # a doubled gap (a sheet missing from W) cuts at the gap check
    w = cylinders()
    stretched = np.where(w < 4.0, w, np.where(w < 5.0, 4.0 + (w - 4.0) * 0.5, w - 0.5))
    _, store2 = run(tmp_path, stretched, name="gap", gap_tolerance=0.25, edge_trim=0)
    reasons = np.load(tmp_path / "gap" / "confidence" / "cut_reason.npy")
    assert (reasons == sc.CUT["gap"]).any()
    offsets, t = store2["crossing_offsets"], store2["crossing_t"]
    for a, b in zip(offsets[:-1], offsets[1:]):
        gaps = np.diff(t[a:b])
        assert np.max(np.abs(gaps / np.median(gaps) - 1)) <= 0.25 + 1e-6


def test_manifest_matches_reader_contract(tmp_path):
    _, store = run(tmp_path, cylinders())
    manifest = store["manifest"]
    assert manifest["artifact_type"] == "winding_inference_crossings"
    assert manifest["format_version"] == 1
    assert manifest["coordinate_order"] == "zyx"
    dtypes = {k: v["dtype"] for k, v in manifest["shards"][0]["arrays"].items()}
    assert dtypes == {
        "ray_origin_zyx": "<f4",
        "ray_step_zyx": "<f4",
        "crossing_offsets": "<i8",
        "crossing_t": "<f4",
        "crossing_level": "<i2",
        "seed_winding": "<i2",
    }
    # the reader recomputes the fingerprint from the canonical manifest
    view = dict(manifest)
    view.pop("fingerprint")
    digest = hashlib.sha256(
        json.dumps(view, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == manifest["fingerprint"]


def test_deterministic_and_resumable(tmp_path):
    values = cylinders()
    _, a = run(tmp_path, values, name="a")
    _, b = run(tmp_path, values, name="b", workers=1)
    assert a["manifest"]["fingerprint"] != ""
    for key in ("ray_origin_zyx", "crossing_t", "crossing_level"):
        assert np.array_equal(a[key], b[key])
    # an interrupted run keeps finished parts and finishes to the same arrays
    source = dict(field=descriptor(tmp_path, values), geometry=geometry())
    opts = dict(seed_spacing=8, max_ray_um=400, block_nodes=16, edge_trim=1)
    out = tmp_path / "c"
    calls = []
    real = sc._process_block

    def flaky(job):
        if len(calls) == 3:
            raise KeyboardInterrupt
        calls.append(job)
        return real(job)

    sc._process_block = flaky
    try:
        with pytest.raises(KeyboardInterrupt):
            sc.export(source, out, fit_voxel_um=5.0, **opts)
    finally:
        sc._process_block = real
    assert len(list((tmp_path / "c.partial" / "parts").glob("*.npz"))) == 3
    sc.export(source, out, fit_voxel_um=5.0, **opts)
    c = sc.load(out)
    for key in ("ray_origin_zyx", "crossing_t", "crossing_level"):
        assert np.array_equal(a[key], c[key])
    with pytest.raises(FileExistsError):
        sc.export(source, out, fit_voxel_um=5.0, **opts)


def test_partial_from_another_request_is_refused(tmp_path):
    source = dict(field=descriptor(tmp_path, cylinders()), geometry=geometry())
    partial = tmp_path / "d.partial"
    partial.mkdir()
    (partial / "REQUEST.json").write_text(json.dumps({"other": 1}))
    with pytest.raises(ValueError, match="different request"):
        sc.export(source, tmp_path / "d", fit_voxel_um=5.0)


def test_parallel_workers_match_serial(tmp_path):
    values = cylinders()
    _, a = run(tmp_path, values, name="serial")
    _, b = run(tmp_path, values, name="parallel", workers=2)
    for key in ("ray_origin_zyx", "crossing_t", "crossing_level", "seed_winding"):
        assert np.array_equal(a[key], b[key])


def test_w_bands_limit_crossings(tmp_path):
    _, store = run(
        tmp_path, cylinders(), name="bands", edge_trim=0, w_range=[[1.0, 6.0], [6.5, 9.5]]
    )
    levels = store["crossing_level"]
    assert levels.size
    # a crossing at level k sits at W = k, so inclusive bands keep k = 6 in [1, 6]
    assert np.all(((levels >= 1) & (levels <= 6)) | ((levels >= 7) & (levels <= 9)))
    assert (levels <= 5).any()


def test_w_band_edges_are_not_trimmed_as_support(tmp_path):
    # G1 on Paris4: a 6-W band with edge_trim 2 and min_crossings 3 kept no ray, because the
    # band was applied as support and the trim then ate the in-band crossings
    _, store = run(tmp_path, cylinders(), name="narrow", edge_trim=2, w_range=[[3.0, 7.0]])
    levels = store["crossing_level"]
    assert levels.size
    assert np.all((levels >= 3) & (levels <= 7))
    offsets = store["crossing_offsets"]
    assert len(offsets) - 1 > 20  # before the fix: no ray (5 in-band crossings - 2 * 2 < 3)


def test_ray_through_two_bands_keeps_both_runs(tmp_path):
    _, store = run(tmp_path, cylinders(), name="two", edge_trim=0, w_range=[[1.0, 3.0], [6.0, 8.0]])
    seeds = np.load(tmp_path / "two" / "confidence" / "seed_node_zyx.npy")
    offsets = store["crossing_offsets"]
    first = store["crossing_level"][offsets[:-1]]
    _, inverse, counts = np.unique(seeds, axis=0, return_inverse=True, return_counts=True)
    split = counts[inverse.ravel()] == 2
    assert split.any()  # one seed, one ray per band
    assert set(first[split].tolist()) >= {1, 6}


def test_step_um_resolves_sheets_closer_than_half_a_node(tmp_path):
    z, y, x = np.indices(SHAPE).astype(float)
    cx, cy = centre_um()
    values = np.hypot(x * SPACING - cx, y * SPACING - cy) / 4.0 + 0.3  # 4 um sheets
    opts = dict(edge_trim=0, max_ray_um=120, max_crossings=64)
    _, coarse = run(tmp_path, values, name="half", **opts)
    _, fine = run(tmp_path, values, name="fine", step_um=1.0, **opts)
    skips = lambda name: (  # noqa: E731
        np.load(tmp_path / name / "confidence" / "cut_reason.npy") == sc.CUT["skip"]
    ).sum()
    assert skips("half") > 0 and skips("fine") < skips("half")
    assert fine["crossing_t"].size > coarse["crossing_t"].size
    offsets = fine["crossing_offsets"]
    for a, b in zip(offsets[:-1], offsets[1:]):
        assert np.all(np.diff(fine["crossing_level"][a:b]) == 1)
    settings = sc.load(tmp_path / "half")["manifest"]["source_attributes"]["settings"]
    assert "step_um" not in settings


def test_min_gap_um_drops_rays_with_crossings_closer_than_a_sheet(tmp_path):
    _, base = run(tmp_path, cylinders(), name="base")
    _, same = run(tmp_path, cylinders(), name="low", min_gap_um=0.5 * SHEET)
    _, none = run(tmp_path, cylinders(), name="high", min_gap_um=1.5 * SHEET)
    assert base["crossing_t"].size > 0
    assert np.array_equal(base["crossing_t"], same["crossing_t"])  # 50 um sheets pass 25 um
    assert none["crossing_t"].size == 0  # and all fail 75 um

    def settings(name):
        return sc.load(tmp_path / name)["manifest"]["source_attributes"]["settings"]

    assert "min_gap_um" not in settings("base") and settings("low")["min_gap_um"] == 25.0
    with pytest.raises(ValueError):
        run(tmp_path, cylinders(), name="bad", min_gap_um=0)


def test_subnode_seeds_seed_between_nodes_with_the_same_sheets(tmp_path):
    _, base = run(tmp_path, cylinders(), name="node")
    _, sub = run(tmp_path, cylinders(), name="sub", seed_spacing=1, subnode_seeds=True)
    # seed spacing 1 fit voxel = 5 um < 10 um nodes: more rays, from fractional seeds
    assert len(sub["ray_origin_zyx"]) > 4 * len(base["ray_origin_zyx"])
    seeds = np.load(tmp_path / "sub" / "confidence" / "seed_node_zyx.npy")
    assert seeds.dtype == np.float32 and np.any(seeds % 1 != 0)
    points_fit, _ = crossing_points(sub)
    um = points_fit[:, ::-1] * 5.0
    cx, cy = centre_um()
    radius = np.hypot(um[:, 0] - cx, um[:, 1] - cy)
    assert np.max(np.abs(radius - (sub["crossing_level"] - 0.3) * SHEET)) < 1.0
    offsets = sub["crossing_offsets"]
    for a, b in zip(offsets[:-1], offsets[1:]):
        assert np.all(np.diff(sub["crossing_level"][a:b]) == 1)
    settings = sc.load(tmp_path / "node")["manifest"]["source_attributes"]["settings"]
    assert "subnode_seeds" not in settings


def test_torch_device_writes_the_same_store(tmp_path):
    values = cylinders()
    opts = dict(step_um=5.0, subnode_seeds=True, seed_spacing=3, gap_tolerance=0.5)
    _, a = run(tmp_path, values, name="numpy", **opts)
    _, b = run(tmp_path, values, name="torch", device="cpu", **opts)
    assert a["manifest"]["fingerprint"] == b["manifest"]["fingerprint"]
    for key in ("crossing_t", "crossing_offsets", "crossing_level", "ray_origin_zyx"):
        assert np.array_equal(a[key], b[key])
