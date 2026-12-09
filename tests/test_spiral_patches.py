"""Verified tifxyz patches: holonomy-checked field correction and _spliced turn export."""

import json
import math

import numpy as np
import tifffile

from winding_field.correction_workflow import correct_field, load_correction
from winding_field.spiral_grid import extract_spiral
from winding_field.spiral_sheets import spiral_pieces, spiral_root
from winding_field.util import file_sha

PITCH = 6.0  # world units between sheets
STEP = 2.0  # raw field units per sheet
UM = 4.0  # micrometres per world unit
UMB = [[31.7, 32.3, -1.0], [31.2, 32.9, 30.0]]
SHAPE = (24, 64, 64)
DRIFT = np.array([0.008, -0.006, 0.02])  # sheets per world unit


def centre(z):
    u = np.asarray(UMB)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def recipe(tmp_path, drift=DRIFT, h=1):
    z, y, x = np.indices(SHAPE).astype(float)
    cx, cy = centre(z)
    drift_val = drift[0] * x + drift[1] * y + drift[2] * z
    path = tmp_path / "field.npy"
    np.save(path, STEP * (np.hypot(x - cx, y - cy) / PITCH + drift_val))
    return dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=UM,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=list(SHAPE),
        ),
        umbilicus=UMB,
        h=h,
    )


def write_tifxyz_patch(
    folder,
    k_turn=2,
    h=1,
    *,
    theta_range=(-0.55, 0.75),
    z_range=(4.0, 19.0),
    radial_offset_sheets=0.0,
    patch_voxel_um=2.0,
    shape=(24, 32),
):
    from winding_field.spiral_grid import _write_tiled_tiff

    folder.mkdir(parents=True, exist_ok=True)
    th = np.linspace(theta_range[0], theta_range[1], shape[1])
    zs = np.linspace(z_range[0], z_range[1], shape[0])
    tt, zz = np.meshgrid(th, zs)
    cx, cy = centre(zz)
    rr = PITCH * (k_turn + 0.5 + radial_offset_sheets + h * tt / math.tau)
    world_xyz = np.stack([cx + rr * np.cos(tt), cy + rr * np.sin(tt), zz], axis=-1)
    tif_xyz = (world_xyz * UM / patch_voxel_um).astype(np.float32)
    for idx, axis in enumerate("xyz"):
        _write_tiled_tiff(folder / f"{axis}.tif", tif_xyz[..., idx], fill=-1.0)
    (folder / "meta.json").write_text(
        json.dumps(
            dict(
                format="tifxyz",
                type="seg",
                uuid=folder.name,
                voxel_size_um=patch_voxel_um,
                invalid_xyz_sentinel=-1.0,
            )
        )
    )
    return world_xyz


def fibre_chains(count=70, seed=11):
    rng = np.random.default_rng(seed)
    for chain_id in range(count):
        n = int(rng.integers(2, 4))
        start = rng.uniform(0.2, 2.5)
        theta = start + rng.uniform(1.2, 2.5) * np.linspace(0.0, 1.0, 1500)
        rise = rng.uniform(3.0, 10.0) * (1 if chain_id % 2 else -1)
        z0 = rng.uniform(1.5 + max(0.0, -rise), 21.5 - max(0.0, rise))
        z = z0 + rise * np.linspace(0.0, 1.0, 1500)
        r = PITCH * (n + theta / math.tau)
        cx, cy = centre(z)
        yield chain_id, np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta), z])


def test_verified_patch_crossing_branch_cut_anchors_correction(tmp_path):
    r = recipe(tmp_path)
    patch_dir = tmp_path / "patches/p_cross"
    write_tifxyz_patch(patch_dir, k_turn=2, h=1, theta_range=(-0.6, 0.7), shape=(20, 28))

    settings = dict(
        model="affine",
        fibre_step_um=0.5 * UM,
        fibre_r_min_um=2 * UM,
        lags_um=[2 * UM, 5 * UM],
        decision_lag_um=5 * UM,
        patch_step_um=1.0 * UM,
        patch_erosion_cells=1,
        patch_weight=4.0,
        bootstrap=100,
    )

    # Patch-only fit recovers full 3D affine drift and is loadable with allow_no_gain=True.
    only_summary = correct_field(
        r, tmp_path / "corr_patch_only", verified_patches=[tmp_path / "patches"], settings=settings
    )
    assert only_summary["status"] == "NO_GAIN"
    manifest_only = json.loads((tmp_path / "corr_patch_only/CORRECTION.json").read_text())
    np.testing.assert_allclose(manifest_only["model"]["gradient"], -DRIFT, atol=2e-3)
    sat_only = json.loads((tmp_path / "corr_patch_only/SATISFACTION.json").read_text())
    vp = sat_only["verified_patches"]
    assert vp["before"]["span_median"] > 0.2 and vp["after"]["span_median"] < 0.02
    assert vp["after"]["consistent_piece_share"] == 1.0
    assert load_correction(tmp_path / "corr_patch_only", r, allow_no_gain=True).status == "NO_GAIN"

    # Fibres + verified patch achieves GAIN with zero leak and clean patch residuals.
    both_summary = correct_field(
        r,
        tmp_path / "corr_both",
        chains=list(fibre_chains()),
        chains_identity=dict(source="test", id="fibre id"),
        verified_patches=[patch_dir],
        settings=settings,
    )
    assert both_summary["status"] == "GAIN"
    manifest_both = json.loads((tmp_path / "corr_both/CORRECTION.json").read_text())
    np.testing.assert_allclose(manifest_both["model"]["gradient"], -DRIFT, atol=1e-3)
    assert manifest_both["fit"]["settings"]["sample_weights"] == "provided"
    assert len(manifest_both["binding"]["chains"]["verified_patches"]) == 1


def test_extract_spiral_splice_patches_snaps_feathers_and_bundles(tmp_path):
    r = recipe(tmp_path, drift=np.zeros(3), h=1)
    run = dict(r, nth=192, slab=10, turns_per_job=2, min_area_mm2=0.0)

    # Offset +0.25 sheets (+1.5 world = 6.0 um): within gap/2 (12 um) and max_distance_um.
    good_dir = tmp_path / "patches/good"
    write_tifxyz_patch(
        good_dir,
        k_turn=2,
        h=1,
        theta_range=(1.1, 2.3),
        z_range=(4.0, 17.0),
        radial_offset_sheets=0.25,
        shape=(28, 36),
    )

    out = tmp_path / "spiral_out"
    res = extract_spiral(
        run,
        [1, 3],
        out,
        splice_patches=[good_dir],
        splice_settings=dict(
            erosion_cells=1, max_distance_um=150.0, min_quad_fraction=0.90, blend_cells=8
        ),
    )
    assert res["status"] == "SPIRAL_READY"
    assert res["spliced"]["patches"][0]["status"] == "SPLICED"
    assert res["spliced"]["spliced_nodes_total"] > 0
    assert res["spliced"]["blended_nodes_total"] > 0

    def load_tif_turn(folder):
        xyz = np.stack([tifffile.imread(folder / f"{a}.tif") for a in "xyz"], -1).astype(float)
        mask = tifffile.imread(folder / "mask.tif") != 0
        return xyz, mask

    base_xyz, base_valid = load_tif_turn(out / "turns/turn_2")
    spliced_xyz, spliced_valid = load_tif_turn(out / "turns_spliced/turn_2")
    smask = tifffile.imread(out / "turns_spliced/turn_2/splice_mask.tif")

    snapped = smask == 255
    collar = (smask >= 1) & (smask <= 254)
    untouched = smask == 0
    assert snapped.any() and collar.any() and untouched.any()

    # Exact raw turns/turn_2 stays on sheet 2 + 0.5, while turns_spliced/turn_2 snaps to +0.25.
    cols = np.arange(192)
    theta = (cols + 0.5) * math.tau / 192
    rows_s, cols_s = np.nonzero(snapped)
    p_base = base_xyz[rows_s, cols_s]
    p_spliced = spliced_xyz[rows_s, cols_s]
    cx, cy = centre(p_spliced[:, 2])
    r_base = np.hypot(p_base[:, 0] - cx, p_base[:, 1] - cy)
    r_spliced = np.hypot(p_spliced[:, 0] - cx, p_spliced[:, 1] - cy)
    np.testing.assert_allclose(r_base, PITCH * (2.5 + theta[cols_s] / math.tau), atol=0.1)
    np.testing.assert_allclose(r_spliced, PITCH * (2.75 + theta[cols_s] / math.tau), atol=0.1)

    # Collar nodes lie strictly between base and snapped target (no cliff), untouched unchanged.
    rows_c, cols_c = np.nonzero(collar & base_valid)
    p_c_base = base_xyz[rows_c, cols_c]
    p_c_spliced = spliced_xyz[rows_c, cols_c]
    r_c_base = np.hypot(
        p_c_base[:, 0] - centre(p_c_base[:, 2])[0], p_c_base[:, 1] - centre(p_c_base[:, 2])[1]
    )
    r_c_spliced = np.hypot(
        p_c_spliced[:, 0] - centre(p_c_spliced[:, 2])[0],
        p_c_spliced[:, 1] - centre(p_c_spliced[:, 2])[1],
    )
    assert np.all(r_c_spliced > r_c_base)
    np.testing.assert_array_equal(spliced_xyz[untouched], base_xyz[untouched])

    # Flattening bundle recognises turns_spliced/ without colliding with turns/.
    assert spiral_root(out / "turns_spliced") == (out, None)
    assert spiral_root(out / "turns_spliced/turn_2") == (out, [2])
    pieces = spiral_pieces(out / "turns_spliced", tmp_path / "pieces_spliced", decimate=1)
    assert pieces["identity"]["variant"] == "turns_spliced"
    assert len(pieces["pieces"]) == 3

    # Out-of-tolerance patches:
    # 1) k=3 shifted +0.6 sheets (14.4 um > 0.495 * 24 um inter-turn gap) fails gap check.
    # 2) k=3 shifted +7.0 sheets (168 um > 150 um max_distance_um) fails distance bound.
    bad_dir = tmp_path / "patches/bad"
    write_tifxyz_patch(
        bad_dir,
        k_turn=3,
        h=1,
        theta_range=(1.1, 2.3),
        z_range=(4.0, 17.0),
        radial_offset_sheets=0.6,
    )
    res_bad = extract_spiral(run, [1, 3], tmp_path / "spiral_bad", splice_patches=[bad_dir])
    assert res_bad["spliced"]["patches"][0]["status"] == "REJECTED"
    assert res_bad["spliced"]["spliced_nodes_total"] == 0

    far_dir = tmp_path / "patches/far"
    write_tifxyz_patch(
        far_dir,
        k_turn=3,
        h=1,
        theta_range=(1.1, 2.3),
        z_range=(4.0, 17.0),
        radial_offset_sheets=7.0,
    )
    res_far = extract_spiral(run, [1, 3], tmp_path / "spiral_far", splice_patches=[far_dir])
    assert res_far["spliced"]["patches"][0]["status"] == "REJECTED"
    assert res_far["spliced"]["spliced_nodes_total"] == 0


def test_cli_verified_and_splice_patches_with_relative_cli_config(tmp_path, monkeypatch, capsys):
    from winding_field.cli import main

    r = recipe(tmp_path, drift=np.zeros(3), h=1)
    (tmp_path / "recipe.json").write_text(json.dumps(r))
    write_tifxyz_patch(
        tmp_path / "patches/p2",
        k_turn=2,
        h=1,
        theta_range=(1.0, 2.2),
        z_range=(4.0, 17.0),
        radial_offset_sheets=0.25,
    )
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (cfg_dir / "correct.json").write_text(
        json.dumps(
            dict(
                config="../recipe.json",
                verified_patches=["../patches"],
                model="affine",
                fibre_step_um=2.0,
                fibre_r_min_um=8.0,
                patch_step_um=4.0,
                patch_erosion_cells=1,
                patch_weight=3.0,
                lags_um=[8.0, 20.0],
                decision_lag_um=20.0,
                bootstrap=50,
                output="../corr_out",
            )
        )
    )
    (cfg_dir / "spiral.json").write_text(
        json.dumps(
            dict(
                config="../recipe.json",
                turns=[1, 3],
                nth=128,
                slab=10,
                min_area_mm2=0.0,
                splice_patches=["../patches"],
                splice_erosion_cells=1,
                splice_blend_cells=6,
                output="../spiral_out",
            )
        )
    )
    monkeypatch.chdir(elsewhere)
    assert main(["correct-field", "--cli-config", str(cfg_dir / "correct.json")]) == 0, (
        capsys.readouterr().err
    )
    _ = capsys.readouterr()
    assert (tmp_path / "corr_out/SATISFACTION.json").is_file()
    assert main(["extract-spiral", "--cli-config", str(cfg_dir / "spiral.json")]) == 0, (
        capsys.readouterr().err
    )
    _ = capsys.readouterr()
    receipt = json.loads((tmp_path / "spiral_out/SPIRAL.json").read_text())
    assert receipt["spliced"]["patches"][0]["status"] == "SPLICED"
    assert (tmp_path / "spiral_out/turns_spliced/turn_2/splice_mask.tif").is_file()
