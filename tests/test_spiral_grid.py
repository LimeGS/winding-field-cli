"""Whole-turn spiral extraction on an analytic field: geometry, seams, resume, parallel."""

import json
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from winding_field.spiral_grid import extract_spiral
from winding_field.util import file_sha

PITCH = 6.0  # world units between turns
STEP = 2.0  # raw field units per turn
UMB = [[31.7, 32.3, -1.0], [31.2, 32.9, 30.0]]


def centre(z):
    u = np.asarray(UMB)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def recipe(tmp_path, h=1, **extra):
    # Ring field W = STEP * r / PITCH about a tilted axis. The spiral turn k is then
    # the Archimedean spiral r = PITCH * (k + phase + h * theta / 2pi).
    z, y, x = np.indices((20, 64, 64)).astype(float)
    cx, cy = centre(z)
    values = STEP * np.hypot(x - cx, y - cy) / PITCH
    path = tmp_path / "field.npy"
    np.save(path, values)
    return dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=4.0,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[20, 64, 64],
        ),
        umbilicus=UMB,
        h=h,
        nth=256,
        slab=7,
        turns_per_job=2,
        min_area_mm2=0.0,
        **extra,
    )


def load(turn):
    xyz = np.stack([tifffile.imread(turn / f"{a}.tif") for a in "xyz"], -1).astype(float)
    return xyz, xyz[..., 0] >= 0, json.loads((turn / "meta.json").read_text())


@pytest.mark.parametrize("h", [1, -1])
def test_turns_follow_the_analytic_spiral(tmp_path, h):
    result = extract_spiral(recipe(tmp_path, h=h), [2, 4], tmp_path / "out")
    assert result["status"] == "SPIRAL_READY" and result["turns_written"] == 3
    assert result["seam_rows_interpolated"] == 0
    for k in (2, 3, 4):
        xyz, valid, meta = load(tmp_path / f"out/turns/turn_{k}")
        r0, r1 = meta["grid"]["rows"]
        assert (r0, r1) == (0, 20) and meta["level_s"] == k + 0.5
        # Every node away from the masked theta = 0 seam is filled, across slab boundaries.
        column_theta = (np.arange(256) + 0.5) * 2 * np.pi / 256
        assert valid[:, (column_theta > 0.7) & (column_theta < 2 * np.pi - 0.7)].all()
        assert meta["qc"]["empty_interior_rows"] == 0 and meta["qc"]["flipped_quad_share"] == 0
        assert (
            meta["qc"]["degenerate_edge_share"] == 0
        )  # no edge from a turn's tail to its own head
        rows, cols = np.nonzero(valid)
        p = xyz[rows, cols]
        np.testing.assert_allclose(p[:, 2], rows + r0, atol=1e-4)  # rows are field Z nodes
        theta = (cols + 0.5) * 2 * np.pi / 256
        cx, cy = centre(p[:, 2])
        np.testing.assert_allclose(
            np.mod(np.arctan2(p[:, 1] - cy, p[:, 0] - cx), 2 * np.pi), theta, atol=1e-3
        )
        expected = PITCH * (k + 0.5 + h * theta / (2 * np.pi))
        np.testing.assert_allclose(np.hypot(p[:, 0] - cx, p[:, 1] - cy), expected, atol=0.05)
    for turn in result["per_turn"]:
        # A single analytic sheet: hits on shared edges only, never far apart.
        assert turn["multi_hit"]["multi_hit_sep_gt80um"] == 0
    for pair in result["pairs"]:
        assert pair["crossing_share"] == 0
        np.testing.assert_allclose(pair["gap_um_p10_p50_p90"], [PITCH * 4.0] * 3, atol=0.5)


@pytest.mark.parametrize("h", [1, -1])
def test_only_observed_cut_between_requested_turns_is_added(tmp_path, h):
    r = recipe(tmp_path, h=h, phase=0.625, output_voxel_um=2.0)
    r["turns_per_job"] = 1  # the flanks need not belong to the same mesh job
    path = tmp_path / "field.npy"
    np.save(path, np.load(path) - 5 * STEP)
    r["field"]["sha256"] = file_sha(path)
    result = extract_spiral(r, [-3, -2], tmp_path / "pair")
    for index, k in enumerate((-3, -2)):
        folder = tmp_path / f"pair/turns/turn_{k}"
        xyz, valid, meta = load(folder)
        side = -1 if (k + h) in (-3, -2) else 0
        assert valid[:, side].all()
        single = tmp_path / f"single-{k}"
        extract_spiral(r, [k, k], single)
        original, before, original_meta = load(single / f"turns/turn_{k}")
        assert meta["grid"] == original_meta["grid"] and meta["scale"] == original_meta["scale"]
        recovered = tifffile.imread(folder / "cut_recovered.tif").astype(bool)
        np.testing.assert_array_equal(xyz[~recovered], original[~recovered])
        np.testing.assert_array_equal(recovered, valid & ~before)
        assert recovered[:, side].all() and not recovered[:, -1 - side].any()
        assert result["per_turn"][index]["cut_recovered_nodes"] == recovered.sum()
        rows, cols = np.nonzero(recovered)
        p = xyz[recovered] / 2  # world voxels are twice the output voxel size
        cx, cy = centre(rows)
        radius = PITCH * (k + 5 + 0.625 + h * (cols + 0.5) / 256)
        np.testing.assert_allclose(np.hypot(p[:, 0] - cx, p[:, 1] - cy), radius, atol=0.05)
        np.testing.assert_allclose(p[:, 2], rows)


def test_masked_native_and_interpolated_rows_are_not_repair_anchors(tmp_path):
    r = recipe(tmp_path)
    mask = np.ones((20, 64, 64), bool)
    mask[6:9, 31:35, 45:] = False  # finite W beneath the cut but no observation
    mask[12] = False  # the legacy exporter interpolates this empty row
    path = tmp_path / "observed.npy"
    np.save(path, mask)
    r["field"]["mask"] = dict(path=str(path), sha256=file_sha(path))
    extract_spiral(r, [2, 3], tmp_path / "out")
    for k, col in [(2, -1), (3, 0)]:
        p = tmp_path / f"out/turns/turn_{k}"
        _, valid, meta = load(p)
        added = tifffile.imread(p / "cut_recovered.tif").astype(bool)
        assert added[2, col] and added[17, col]
        assert not valid[6:9, col].any()
        assert 12 in meta["seam_rows_interpolated"]
        assert not added[12].any()
        assert not (added & tifffile.imread(p / "interp_mask.tif").astype(bool)).any()


def test_stored_values_without_observations_leave_the_cut_open(tmp_path):
    from field_store import BlockStore

    r = recipe(tmp_path)
    values = np.load(r["field"]["path"])
    root = tmp_path / "chunks"
    with BlockStore(root, values.shape, 64, dict(geometry=r["geometry"])) as store:
        store.commit((0, 0, 0), values, {}, None)
    path = root / "CHECKPOINT.json"
    r["field"] = dict(kind="chunks", path=str(path), sha256=file_sha(path), support_policy="stored")
    result = extract_spiral(r, [2, 3], tmp_path / "out")
    assert result["turns_written"] == 2 and result["cut_recovered_nodes"] == 0
    for k, side in ((2, -1), (3, 0)):
        _, valid, _ = load(tmp_path / f"out/turns/turn_{k}")
        assert valid[:, 128].all() and not valid[:, side].any()


@pytest.mark.parametrize("case", ["fold", "wrong flank", "missing flank"])
def test_contour_must_be_unique_and_match_all_eight_native_anchors(case):
    from winding_field.spiral_cut import _recover_row

    y, x = np.indices((31, 42))
    angles = np.linspace(-0.2, 0.2, 20)
    native = np.column_stack((np.full(20, 18.5), 15 + 18.5 * np.tan(angles), np.zeros(20)))
    native[8:12] = np.nan
    s = x - 18.5
    if case == "fold":
        s = s * (x - 33.5)  # the farther crossing cannot be discarded in favour of the near one
    elif case == "wrong flank":
        native[15, 0] += 1.1
    else:
        native[4] = np.nan
    assert (
        _recover_row(
            native, angles, s, np.ones_like(y, bool), 0, [0, 15], np.zeros(2), np.ones(2), 0, 1
        )
        is None
    )


def test_observed_endpoints_do_not_bridge_an_unobserved_interrow_volume(tmp_path):
    from winding_field.spiral_cut import recover_cuts
    from winding_field.surface_sources import FieldSource

    r = recipe(tmp_path)
    spacing, origin = np.array([1.2, 0.7, 1.7]), np.array([100.0, 200.0, 300.0])
    r["geometry"].update(
        origin_xyz=origin.tolist(), spacing_xyz=spacing.tolist(), shape_zyx=[2, 32, 45]
    )
    r.update(sheet_step=STEP, output_voxel_um=2)
    z, y, x = np.indices((2, 32, 45)) * spacing[::-1, None, None, None]
    cy = 11.2
    radius = np.array([14.5, 32.5])
    phi = STEP * (x - radius[:, None, None] + np.arctan2(y - cy, x) / (2 * np.pi))
    path = tmp_path / "field.npy"
    np.save(path, phi)
    r["field"]["sha256"] = file_sha(path)
    angles = (np.arange(-12, 12) + 0.5) * 2 * np.pi / r["nth"]
    grid = (
        np.array(
            [
                np.column_stack((np.full(24, rx), cy + rx * np.tan(angles), np.full(24, zz)))
                for rx, zz in zip(radius, z[:, 0, 0])
            ]
        )
        + origin
    )
    grid[:, 10:14] = np.nan
    centres = np.tile(origin[:2] + [0, cy], (2, 1))

    def recover():
        with FieldSource(r["field"], r["geometry"]) as field:
            return recover_cuts(
                field, r, 0, centres, [0], grid[None].copy(), np.ones((1, 2), bool)
            )[0]

    np.testing.assert_array_equal(recover(), np.isnan(grid[..., 0]))
    observed = np.ones_like(phi, bool)
    observed[:, :, 20] = False  # x=24 lies strictly between the two observed contours
    path = tmp_path / "observed.npy"
    np.save(path, observed)
    r["field"]["mask"] = dict(path=str(path), sha256=file_sha(path))
    assert not recover().any()


@pytest.mark.parametrize(
    "case", ["disconnected", "axis cell", "plateau", "isolated contact", "regular exact crossing"]
)
def test_cut_requires_a_single_connected_signed_level(tmp_path, case):
    r = recipe(tmp_path, phase=0)
    cx, cy = (6.2, 17.5) if case == "axis cell" else (3.7, 18.5)
    shape = (2, 40, 48)
    z, y, x = np.indices(shape)
    if case == "disconnected":
        # Both native sections have a unique crossing, but S=7 everywhere halfway between them.
        s = np.where(z == 0, x - 18.5, 32.5 - x)
    elif case == "axis cell":
        s = (x - 6.6) * (x - 24.7)  # one crossing in the field cell straddling the umbilicus
    elif case == "regular exact crossing":
        s = 18 - x
    else:
        s = 18.5 - x
        if case == "plateau":
            s[:, 18:20, 32:36] = 0
        else:
            s[:, 18, 33] = 0
    path = tmp_path / "field.npy"
    np.save(path, STEP * (s + np.arctan2(y - cy, x - cx) / (2 * np.pi)))
    r["field"]["sha256"] = file_sha(path)
    r["geometry"]["shape_zyx"] = list(shape)
    r["umbilicus"] = [[cx, cy, 0], [cx, cy, 1]]
    report = extract_spiral(r, [-1, 0], tmp_path / "out")
    assert report["turns_written"] == 2
    assert (report["cut_recovered_nodes"] > 0) == (case == "regular exact crossing")


def test_cut_reads_adjacent_planes_without_refetching_the_same_remote_chunk(monkeypatch):
    from test_remote_field import export_fixture

    from winding_field.spiral_cut import recover_cuts
    from winding_field.surface_sources import FieldSource

    _, field, geometry, _, _, _, requests, *_ = export_fixture(monkeypatch, observed=True)
    field["support_policy"] = "observed"
    with FieldSource(field, geometry) as source:
        recipe = dict(nth=256, sheet_step=source.sheet_step, h=1, output_voxel_um=source.voxel_um)
        centres = np.tile(source.origin[:2], (2, 1))
        edges = np.full((1, 2, 24, 3), np.nan)
        requests.clear()
        assert not recover_cuts(source, recipe, 0, centres, [1], edges, np.ones((1, 2), bool)).any()
        assert requests and len(requests) == len(set(requests))  # includes receipts and mask


def test_oversize_cut_plane_keeps_values_and_support_across_read_tiles(tmp_path):
    from winding_field.spiral_cut import _field_planes
    from winding_field.surface_sources import FieldSource

    r = recipe(tmp_path)
    field = np.load(r["field"]["path"])
    field[7, 17:19, 21:23] = np.nan
    np.save(r["field"]["path"], field)
    r["field"]["sha256"] = file_sha(r["field"]["path"])
    with FieldSource(r["field"], r["geometry"]) as source:
        planes = list(_field_planes(source, [6, 15, 18], [9, 20, 25], max_nodes=4))
    values, support = (np.stack(a) for a in zip(*planes))
    expected = field[6:9, 15:20, 18:25]
    np.testing.assert_array_equal(values, expected)
    np.testing.assert_array_equal(support, np.isfinite(expected))


def test_resume_parallel_and_output_units_are_consistent(tmp_path):
    r = recipe(tmp_path, output_voxel_um=2.0)
    serial = extract_spiral(r, [1, 3], tmp_path / "serial", keep_pieces=True)
    parallel = extract_spiral(r, [1, 3], tmp_path / "parallel", workers=3)
    assert [t["files"] for t in serial["per_turn"]] == [t["files"] for t in parallel["per_turn"]]
    # A run interrupted after some jobs resumes to the same files.
    done = sorted((tmp_path / "serial/jobs").glob("*.json"))
    for marker in done[::2]:
        marker.unlink()
    (tmp_path / "serial/SPIRAL.json").unlink()
    resumed = extract_spiral(r, [1, 3], tmp_path / "serial", resume=True)
    assert [t["files"] for t in resumed["per_turn"]] == [t["files"] for t in serial["per_turn"]]
    # Resuming a finished run whose pieces were removed re-extracts them.
    again = extract_spiral(r, [1, 3], tmp_path / "serial", resume=True)
    assert [t["files"] for t in again["per_turn"]] == [t["files"] for t in serial["per_turn"]]
    # XYZ are written in output voxels: world (4 um) / output voxel (2 um) = 2.
    xyz, valid, meta = load(tmp_path / "serial/turns/turn_2")
    np.testing.assert_allclose(xyz[valid][:, 2] / 2, np.nonzero(valid)[0], atol=1e-4)
    assert meta["coordinate_units"] == "output voxels of 2.0 um"
    with pytest.raises(ValueError, match="identical spiral recipe"):
        extract_spiral(dict(r, phase=0.25), [1, 3], tmp_path / "serial", resume=True)
    with pytest.raises(FileExistsError):
        extract_spiral(r, [1, 3], tmp_path / "serial")


def test_cli_extract_spiral(tmp_path):
    r = recipe(tmp_path)
    for key in ("nth", "slab", "turns_per_job", "min_area_mm2"):
        r.pop(key)
    (tmp_path / "recipe.json").write_text(json.dumps(r))
    command = [sys.executable, "-m", "winding_field", "extract-spiral"]
    command += ["--config", str(tmp_path / "recipe.json"), "--turns", "2", "2"]
    command += ["--nth", "128", "--slab", "9", "--min-area-mm2", "0", "--phase", "0.25"]
    command += ["--output", str(tmp_path / "cli")]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    report = json.loads((tmp_path / "cli/SPIRAL.json").read_text())
    assert report["status"] == "SPIRAL_READY" and report["turns_written"] == 1
    _, valid, meta = load(tmp_path / "cli/turns/turn_2")
    assert valid.shape == (20, 128) and meta["level_s"] == 2.25


def test_surface_npz_preserves_3d_s_fold_overhang_and_welds_across_slabs(tmp_path):
    """An S-fold crosses one (theta, Z) ray three times: surface.npz keeps all 3 branches."""
    nz, ny, nx = 16, 72, 72
    z, y, x = np.indices((nz, ny, nx)).astype(float)
    cx, cy = 36.0, 36.0
    r = np.hypot(x - cx, y - cy)
    theta = np.mod(np.arctan2(y - cy, x - cx), 2 * np.pi)
    # At theta = pi, turn 2 (s = 2.5) sits at W/STEP = 3.0 -> r_mid = 3.0 * PITCH = 18.0.
    # A negative sine slope |0.45 * 1.6| = 0.72 > 1/6 folds s(r) back so theta = pi has 3 radii.
    r_mid = PITCH * 3.0
    s_fold = -0.45 * np.exp(-0.5 * ((theta - np.pi) / 0.35) ** 2) * np.sin((r - r_mid) * 1.6)
    values = STEP * (r / PITCH + s_fold)
    path = tmp_path / "sfold.npy"
    np.save(path, values)
    req = dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=4.0,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[nz, ny, nx],
        ),
        umbilicus=[[cx, cy, -1.0], [cx, cy, 20.0]],
        h=1,
        nth=256,
        slab=5,
        min_area_mm2=0.0,
    )
    res = extract_spiral(req, [2, 2], tmp_path / "sfold_out")
    assert res["status"] == "SPIRAL_READY"
    with np.load(tmp_path / "sfold_out/turns/turn_2/surface.npz") as surf:
        verts = surf["vertices_xyz"]
        faces = surf["faces"]
    assert len(faces) > 500
    # Manifold weld check across slab boundaries z = 5 and z = 10: every interior edge has 2 faces.
    tail = faces.ravel()
    head = np.roll(faces, -1, axis=1).ravel()
    lo, hi = np.minimum(tail, head), np.maximum(tail, head)
    _, counts = np.unique(lo.astype(np.int64) * len(verts) + hi, return_counts=True)
    assert (counts <= 2).all() and (counts == 2).mean() > 0.9
    # In the S-fold band around theta = pi, the 3D mesh spans all 3 fold branches (> 2.5 units).
    v_th = np.mod(np.arctan2(verts[:, 1] - cy, verts[:, 0] - cx), 2 * np.pi)
    v_r = np.hypot(verts[:, 0] - cx, verts[:, 1] - cy)
    band = np.abs(v_th - np.pi) < 0.05
    assert band.sum() > 20 and np.ptp(v_r[band]) > 2.5


def test_tiled_tifxyz_vc_reader_and_output_origin_xyz_um(tmp_path):
    import vc_reader.tifxyz as vcr_tifxyz

    r = recipe(tmp_path, output_voxel_um=2.0, output_origin_xyz_um=[10.0, 20.0, 4.0])
    res = extract_spiral(r, [2, 3], tmp_path / "shifted")
    base = extract_spiral(recipe(tmp_path, output_voxel_um=2.0), [2, 3], tmp_path / "unshifted")
    np.testing.assert_allclose(
        res["pairs"][0]["gap_um_p10_p50_p90"], base["pairs"][0]["gap_um_p10_p50_p90"], atol=0.1
    )
    turn_dir = tmp_path / "shifted/turns/turn_2"
    for name in ("x.tif", "y.tif", "z.tif", "mask.tif", "cut_recovered.tif"):
        with tifffile.TiffFile(turn_dir / name) as tif:
            page = tif.pages[0]
            assert page.is_tiled and (page.tilelength, page.tilewidth) == (256, 256)
    surf = vcr_tifxyz.read(turn_dir)
    meta = vcr_tifxyz.read_metadata(turn_dir)
    assert surf.valid.sum() > 1000 and meta.bbox is not None
    # Shifted coordinates equal unshifted minus [10, 20, 4] um / 2 um = [5, 10, 2] voxels.
    s_xyz, s_ok, _ = load(turn_dir)
    u_xyz, u_ok, _ = load(tmp_path / "unshifted/turns/turn_2")
    mask = tifffile.imread(turn_dir / "mask.tif") != 0
    assert np.array_equal(mask, u_ok)
    np.testing.assert_allclose(s_xyz[mask], u_xyz[mask] - np.array([5.0, 10.0, 2.0]), atol=1e-4)
    del s_ok


def test_steeply_tilted_umbilicus_has_no_seam_bridging_triangles(tmp_path):
    """Even when cy shifts by 2.5 cells per Z slice, no 3D triangle bridges across theta = 0."""
    nz, ny, nx = 10, 64, 64
    z, y, x = np.indices((nz, ny, nx)).astype(float)
    umb = [[24.0, 18.0, 0.0], [24.0, 40.5, 9.0]]  # dcy/dz = 2.5 cells per Z step!
    cx = np.interp(z, [0.0, 9.0], [24.0, 24.0])
    cy = np.interp(z, [0.0, 9.0], [18.0, 40.5])
    path = tmp_path / "tilted.npy"
    np.save(path, STEP * np.hypot(x - cx, y - cy) / PITCH)
    req = dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=4.0,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[nz, ny, nx],
        ),
        umbilicus=umb,
        h=1,
        nth=256,
        slab=4,
        min_area_mm2=0.0,
    )
    res = extract_spiral(req, [2, 2], tmp_path / "tilted_out")
    assert res["status"] == "SPIRAL_READY"
    with np.load(tmp_path / "tilted_out/turns/turn_2/surface.npz") as surf:
        verts, faces = surf["vertices_xyz"], surf["faces"]
    vcx = np.interp(verts[:, 2], [0.0, 9.0], [24.0, 24.0])
    vcy = np.interp(verts[:, 2], [0.0, 9.0], [18.0, 40.5])
    th = np.mod(np.arctan2(verts[:, 1] - vcy, verts[:, 0] - vcx), 2 * np.pi)
    tri_th = th[faces]
    assert (tri_th.max(1) - tri_th.min(1) < np.pi).all()


def test_tile_mesh_packed_matches_tile_mesh():
    from winding_field.surface_mesh import _format_lattice_keys, _tile_mesh, _tile_mesh_packed

    # Case 1: analytic field with exact lattice nodes and regular edge crossings
    z, y, x = np.indices((6, 8, 8), dtype=np.float64)
    vals = np.hypot(x - 3.5, y - 3.5) + 0.1 * z
    valid = np.ones_like(vals, dtype=bool)
    low = np.array([4, 2, 1], dtype=np.int64)
    origin = np.array([1.5, -2.0, 0.5], dtype=np.float64)
    spacing = np.array([0.5, 0.75, 1.25], dtype=np.float64)
    for level in (1.5, 2.5, 2.0):
        k_ref, w_ref, f_ref = _tile_mesh(vals, valid, low, level, origin, spacing)
        kd, c, p, w_got, f_got = _tile_mesh_packed(vals, valid, low, level, origin, spacing)
        k_got = _format_lattice_keys(kd, c, p)
        assert k_got == k_ref
        assert np.array_equal(w_got, w_ref)
        assert np.array_equal(f_got, f_ref)
        k_rebased = _format_lattice_keys(kd, c, p, z_offset=10)
        from winding_field.spiral_grid import _rebase_key

        assert k_rebased == [_rebase_key(k, 10) for k in k_ref]

    # Case 2: trigger _LatticePrecisionError subdivision fallback (huge offset + tiny delta)
    sub_vals = np.full((5, 5, 5), 1e9, dtype=np.float64)
    sub_vals[2:, 2:, 2:] += 1.0
    sub_valid = np.ones_like(sub_vals, dtype=bool)
    k_ref, w_ref, f_ref = _tile_mesh(sub_vals, sub_valid, low, 1e9 + 1e-4, origin, spacing)
    kd, c, p, w_got, f_got = _tile_mesh_packed(
        sub_vals, sub_valid, low, 1e9 + 1e-4, origin, spacing
    )
    assert _format_lattice_keys(kd, c, p) == k_ref
    assert np.array_equal(w_got, w_ref)
    assert np.array_equal(f_got, f_ref)


def test_gaussian_filter_2d_exact_matches_scipy():
    from scipy import ndimage
    from winding_field.spiral_grid import _gaussian_filter_2d_exact

    rng = np.random.default_rng(123)
    for shape, sigma in [
        ((32, 64), (0.0, 0.0)),
        ((32, 64), (4.5, 10.0)),
        ((64, 128), (58.0, 151.0)),
        ((48, 96), (120.0, 400.0)),
        ((1, 40), (10.0, 25.0)),
    ]:
        arr = rng.random(shape)
        ref = ndimage.gaussian_filter(arr, sigma, mode=("nearest", "nearest"))
        got = _gaussian_filter_2d_exact(arr, sigma)
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_deduplicate_faces_matches_numpy_unique():
    from winding_field.spiral_grid import _deduplicate_faces

    faces = np.array(
        [
            [5, 2, 9],
            [2, 9, 5],
            [1, 3, 4],
            [9, 5, 2],
            [0, 1, 2],
            [4, 1, 3],
        ],
        dtype=np.int32,
    )
    _, uid = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    expected = faces[np.sort(uid)]
    assert np.array_equal(_deduplicate_faces(faces), expected)

    # Fallback path with vertex indices exceeding 2^21
    big = faces.astype(np.int64) + (1 << 22)
    assert np.array_equal(_deduplicate_faces(big), big[np.sort(uid)])


def test_extract_spiral_turn_workers_and_no_hash_scan_parity(tmp_path):
    from field_store import BlockStore

    shape = (20, 64, 64)
    z, y, x = np.indices(shape, dtype=np.float64)
    cx, cy = centre(z)
    vals = (STEP * np.hypot(x - cx, y - cy) / PITCH).astype(np.float32)
    obs = np.ones(shape, dtype=bool)
    geometry = dict(
        frame="test/world",
        voxel_um=4.0,
        sheet_step=STEP,
        origin_xyz=[0.0, 0.0, 0.0],
        spacing_xyz=[1.0, 1.0, 1.0],
        shape_zyx=list(shape),
    )
    chunks_dir = tmp_path / "chunks"
    with BlockStore(chunks_dir, shape, 32, dict(geometry=geometry)) as store:
        for yi in range(2):
            for xi in range(2):
                sl = (slice(0, 20), slice(yi * 32, (yi + 1) * 32), slice(xi * 32, (xi + 1) * 32))
                store.commit((0, yi, xi), vals[sl], {}, obs[sl])
    cp = chunks_dir / "CHECKPOINT.json"
    req = dict(
        field=dict(
            kind="chunks",
            path=str(cp),
            sha256=file_sha(cp),
            support_policy="observed",
        ),
        geometry=geometry,
        umbilicus=UMB,
        h=1,
        nth=256,
        slab=8,
        turns_per_job=4,
        min_area_mm2=0.0,
    )
    out1 = tmp_path / "ref_w1"
    out2 = tmp_path / "fast_w2_t1_nohash"
    r1 = extract_spiral(req, [2, 3], out1, workers=1, validate_hashes=True)
    r2 = extract_spiral(req, [2, 3], out2, workers=2, turn_workers=1, validate_hashes=False)
    assert r1["status"] == r2["status"] == "SPIRAL_READY"
    assert r1["turns_written"] == r2["turns_written"] == 2
    for k in (2, 3):
        t1, t2 = out1 / "turns" / f"turn_{k}", out2 / "turns" / f"turn_{k}"
        for name in ("x.tif", "y.tif", "z.tif", "mask.tif", "cut_recovered.tif"):
            assert np.array_equal(
                tifffile.imread(t1 / name), tifffile.imread(t2 / name), equal_nan=True
            )
        with np.load(t1 / "surface.npz") as s1, np.load(t2 / "surface.npz") as s2:
            assert np.array_equal(s1["vertices_xyz"], s2["vertices_xyz"])
            assert np.array_equal(s1["faces"], s2["faces"])


def test_seam_mask_localized_matches_reference():
    from winding_field.spiral_cut import SEAM_HALF_WIDTH_CELLS, centre_xy, seam_band_y, seam_mask

    umb = [[30.2, 29.7, -1.0], [32.8, 33.4, 25.0]]
    spacing = np.array([1.0, 1.0, 1.0])
    z = np.arange(0, 16, dtype=np.float64)[:, None, None]
    for y0, x0 in ((0, 0), (16, 16)):
        y = np.arange(y0, y0 + 24, dtype=np.float64)[None, :, None]
        x = np.arange(x0, x0 + 24, dtype=np.float64)[None, None, :]
        cx_lo, _ = centre_xy(umb, z - 0.5 * spacing[2])
        cx, cy = centre_xy(umb, z)
        cx_hi, _ = centre_xy(umb, z + 0.5 * spacing[2])
        ref = (seam_band_y(y, z, umb, spacing) & (x > np.minimum(cx_lo, np.minimum(cx, cx_hi)))) | (
            np.hypot(x - cx, y - cy) < SEAM_HALF_WIDTH_CELLS * max(spacing[0], spacing[1])
        )
        assert np.array_equal(seam_mask(x, y, z, umb, spacing), ref)


def test_extract_slab_direct_mixed_packable_and_saddle_vertices(tmp_path):
    """Verify _extract_slab_direct matches naive extract_mesh + _read_store even on saddle tiles with kind==4."""
    from winding_field.native_mesh import extract_mesh
    from winding_field.spiral_grid import (
        SpiralSource,
        _extract_slab_direct,
        _read_store,
        spiral_recipe,
    )
    from winding_field.surface_sources import FieldSource

    shape = (20, 64, 64)
    z, y, x = np.indices(shape, dtype=np.float64)
    cx, cy = centre(z)
    vals = STEP * np.hypot(x - cx, y - cy) / PITCH
    path = tmp_path / "mixed.npy"
    np.save(path, vals)
    req = dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=4.0,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=list(shape),
        ),
        umbilicus=UMB,
        h=1,
        nth=256,
        slab=12,
        tile=16,
    )
    z0, z1 = 0, 13
    with FieldSource(req["field"], req["geometry"]) as base:
        rec = spiral_recipe(req, base, [3, 4])
        src = SpiralSource(base, rec, z0, z1)
        levels = [3.5, 4.5]
        dz = float(base.spacing[2])
        z_lo, z_hi = float(base.origin[2]) + z0 * dz, float(base.origin[2]) + (z1 - 1) * dz
        store = tmp_path / "ref_store"
        extract_mesh(src, store, levels, tile=rec["tile"], level_batch=len(levels))
        ref = list(_read_store(store / "mesh.sqlite", z0, z_lo, z_hi, dz))
        got = list(_extract_slab_direct(src, levels, rec["tile"], z0, z_lo, z_hi, dz))
    assert len(got) == len(ref) >= 1
    for (lv_g, v_g, f_g, bi_g, bk_g), (lv_r, v_r, f_r, bi_r, bk_r) in zip(got, ref):
        assert lv_g == lv_r
        assert np.array_equal(v_g, v_r)
        assert np.array_equal(f_g, f_r)
        assert np.array_equal(bi_g, bi_r)
        assert np.array_equal(bk_g, bk_r)
