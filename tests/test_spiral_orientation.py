"""Catalog orientation conventions, GridLayout, and multi-turn combined sheets."""

from __future__ import annotations

import json

import numpy as np
import pytest
import tifffile

from winding_field.cli import main
from winding_field.io import source_choices
from winding_field.spiral_calibration import calibrate_spiral
from winding_field.spiral_grid import _weld_sheet_meshes, extract_spiral, spiral_recipe
from winding_field.spiral_orientation import (
    GridLayout,
    handedness_from_sense,
    orientation_metadata,
    outward_sense_from_handedness,
    radial_w_sign,
    resolve_orientation,
    spiral_outward_sense_for,
)
from winding_field.spiral_sheets import read_turn, spiral_pieces, spiral_root
from winding_field.surface_sources import FieldSource
from winding_field.util import atomic_json, file_sha

PITCH = 6.0
STEP = 2.0
UMB = [[31.7, 32.3, -1.0], [31.2, 32.9, 30.0]]


def _centre(z):
    u = np.asarray(UMB)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def _recipe(tmp_path, *, h=1, w_sign=1, shape=(20, 64, 64), **extra):
    z, y, x = np.indices(shape).astype(float)
    cx, cy = _centre(z)
    values = w_sign * STEP * np.hypot(x - cx, y - cy) / PITCH
    path = tmp_path / f"field_{w_sign:+d}.npy"
    np.save(path, values)
    out = dict(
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
        nth=128,
        slab=7,
        turns_per_job=2,
        min_area_mm2=0.0,
        **extra,
    )
    if h is not None:
        out["h"] = h
    return out


def _read_tifxyz(folder):
    xyz = np.stack([tifffile.imread(folder / f"{a}.tif") for a in "xyz"], -1).astype(float)
    mask = tifffile.imread(folder / "mask.tif") != 0
    return xyz, mask, json.loads((folder / "meta.json").read_text())


def _net_outward_radial(vertices, faces, umbilicus):
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normals = np.cross(b - a, c - a)
    mid = (a + b + c) / 3.0
    u = np.asarray(umbilicus, float)
    cx = np.interp(mid[:, 2], u[:, 2], u[:, 0])
    cy = np.interp(mid[:, 2], u[:, 2], u[:, 1])
    return float((normals[:, 0] * (mid[:, 0] - cx) + normals[:, 1] * (mid[:, 1] - cy)).sum())


@pytest.mark.parametrize(
    ("z_top", "left_handed", "expected_sense"),
    [
        (True, True, "CW"),
        (True, False, "ACW"),
        (False, True, "ACW"),
        (False, False, "CW"),
    ],
)
@pytest.mark.parametrize("w_sign", [1, -1])
def test_orientation_truth_table_all_combos(tmp_path, z_top, left_handed, expected_sense, w_sign):
    assert spiral_outward_sense_for(z_top, left_handed) == expected_sense
    h = handedness_from_sense(expected_sense, w_sign)
    assert outward_sense_from_handedness(h, w_sign) == expected_sense

    resolved = resolve_orientation(
        z_direction_is_top_to_bottom=z_top,
        left_handed_coordinates=left_handed,
    )
    assert resolved["spiral_outward_sense"] == expected_sense

    layout = GridLayout.catalog(outward_sense=expected_sense, z_direction_is_top_to_bottom=z_top)
    assert layout.reverse_columns == (expected_sense == "CW")
    assert layout.reverse_rows == (z_top is False)

    req = _recipe(tmp_path, h=None, w_sign=w_sign, shape=(8, 64, 64))
    with FieldSource(req["field"], req["geometry"]) as source:
        assert radial_w_sign(source, req["umbilicus"]) == w_sign
        r = spiral_recipe(
            dict(
                req,
                grid_layout="catalog",
                z_direction_is_top_to_bottom=z_top,
                left_handed_coordinates=left_handed,
            ),
            source,
            [2, 3] if w_sign > 0 else [-3, -2],
        )
    assert r["h"] == h
    assert r["grid_layout"] == "catalog"
    assert r["orientation"]["spiral_outward_sense"] == expected_sense
    assert r["orientation"]["reverse_columns"] == (expected_sense == "CW")
    assert r["orientation"]["reverse_rows"] == (z_top is False)


def test_orientation_rejects_contradictions_and_bad_types(tmp_path):
    with pytest.raises(ValueError, match="CW"):
        resolve_orientation(spiral_outward_sense="CCW")
    with pytest.raises(ValueError, match="boolean"):
        spiral_outward_sense_for(1, True)  # type: ignore[arg-type]

    req = _recipe(tmp_path, h=-1, w_sign=1, shape=(8, 64, 64))
    with FieldSource(req["field"], req["geometry"]) as source:
        with pytest.raises(ValueError, match="contradicts"):
            spiral_recipe(
                dict(req, spiral_outward_sense="CW"),
                source,
                [1, 2],
            )
    with pytest.raises(ValueError, match="contradicts"):
        calibrate_spiral(
            dict(field=req["field"], geometry=req["geometry"], umbilicus=UMB, h=-1),
            tmp_path / "cal_bad",
            orientation=dict(spiral_outward_sense="CW"),
        )


def test_source_choices_orientation_booleans_and_calibration(tmp_path):
    catalog = {
        "samples": {
            "PHercTest": {
                "volumes": {
                    "vol-oriented": {
                        "properties": {
                            "pixel_size_um": 7.91,
                            "z_direction_is_top_to_bottom": False,
                            "left_handed_coordinates": True,
                        },
                        "data": [
                            {
                                "type": "zarr",
                                "origins": [
                                    {
                                        "path": "scan.zarr",
                                        "access_roots": [
                                            {
                                                "usage": "public-read",
                                                "url": "https://example.invalid/data",
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                    "vol-plain": {
                        "properties": {"pixel_size_um": 8.0},
                        "data": [
                            {
                                "type": "zarr",
                                "origins": [
                                    {
                                        "path": "plain.zarr",
                                        "access_roots": [
                                            {
                                                "usage": "public-read",
                                                "url": "https://example.invalid/data",
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    },
                }
            }
        }
    }
    choices = source_choices("PHercTest", catalog)
    assert choices[0]["z_direction_is_top_to_bottom"] is False
    assert choices[0]["left_handed_coordinates"] is True
    assert "z_direction_is_top_to_bottom" not in choices[1]
    assert "left_handed_coordinates" not in choices[1]

    req = _recipe(tmp_path, h=None, w_sign=1, shape=(16, 64, 64))
    cfg = tmp_path / "field_cfg.json"
    atomic_json(cfg, dict(field=req["field"], geometry=req["geometry"], umbilicus=UMB))
    cal_out = tmp_path / "cal_out"
    report = calibrate_spiral(
        json.loads(cfg.read_text()),
        cal_out,
        orientation=dict(z_direction_is_top_to_bottom=False, left_handed_coordinates=True),
        apply_estimates=True,
    )
    assert report["orientation"]["spiral_outward_sense"] == "ACW"
    assert report["h"]["source"] == "catalog"
    assert report["h"]["value"] == -1
    cal_recipe = json.loads((cal_out / "recipe.json").read_text())
    assert cal_recipe["grid_layout"] == "catalog"
    assert cal_recipe["h"] == -1

    cache_dir = tmp_path / "ct_cache"
    cache_dir.mkdir()
    atomic_json(cache_dir / "catalog.json", catalog)
    cal_cli = tmp_path / "cal_cli"
    rc = main(
        [
            "calibrate-spiral",
            "--config",
            str(cfg),
            "--scroll",
            "PHercTest",
            "--scan",
            "vol-oriented",
            "--cache",
            str(cache_dir),
            "--offline",
            "--no-ct",
            "--apply-estimates",
            "--output",
            str(cal_cli),
        ]
    )
    assert rc == 0
    cli_report = json.loads((cal_cli / "SPIRAL-CALIBRATION.json").read_text())
    assert cli_report["orientation"]["spiral_outward_sense"] == "ACW"
    assert cli_report["h"]["value"] == -1
    cli_recipe = json.loads((cal_cli / "recipe.json").read_text())
    assert cli_recipe["grid_layout"] == "catalog"
    assert cli_recipe["z_direction_is_top_to_bottom"] is False
    assert cli_recipe["left_handed_coordinates"] is True


def test_catalog_layout_flips_grid_keeps_pair_gap_and_outward_normals(tmp_path):
    base_req = _recipe(tmp_path, h=1, w_sign=1)
    spiral_dir = tmp_path / "out_spiral"
    cat_dir = tmp_path / "out_catalog"

    r_sp = extract_spiral(base_req, [2, 3], spiral_dir)
    cat_req = dict(
        base_req,
        grid_layout="catalog",
        z_direction_is_top_to_bottom=False,
        left_handed_coordinates=False,
    )
    r_cat = extract_spiral(cat_req, [2, 3], cat_dir)

    assert "grid_layout" not in json.loads((spiral_dir / "SPIRAL_RECIPE.json").read_text())
    assert "turns_per_sheet" not in r_sp
    assert "per_sheet" not in r_sp

    assert r_cat["pairs"] == r_sp["pairs"]

    xyz_sp, mask_sp, _ = _read_tifxyz(spiral_dir / "turns" / "turn_2")
    xyz_cat, mask_cat, meta_cat = _read_tifxyz(cat_dir / "turns" / "turn_2")
    assert meta_cat["grid_orientation"]["reverse_rows"] is True
    assert meta_cat["grid_orientation"]["reverse_columns"] is True
    assert meta_cat["grid_orientation"]["spiral_outward_sense"] == "CW"

    np.testing.assert_array_equal(mask_cat, np.flip(mask_sp, axis=(0, 1)))
    np.testing.assert_allclose(xyz_cat[mask_cat], np.flip(xyz_sp, axis=(0, 1))[mask_cat])

    raw_read, _ = read_turn(cat_dir / "turns" / "turn_2")
    canon_read, _ = read_turn(cat_dir / "turns" / "turn_2", spiral_order=True)
    np.testing.assert_allclose(
        canon_read[mask_sp],
        np.where(mask_sp[..., None], xyz_sp, np.nan)[mask_sp],
    )
    assert raw_read.shape == xyz_cat.shape

    # Grid fallback in spiral_pieces must still orient triangles outward after un-flipping.
    (cat_dir / "turns" / "turn_2" / "surface.npz").unlink()
    (cat_dir / "turns" / "turn_3" / "surface.npz").unlink()
    pieces = spiral_pieces(cat_dir / "turns" / "turn_2", tmp_path / "pieces_cat", decimate=1)
    assert pieces["pieces"][0]["mesh_source"] == "grid"
    with np.load(tmp_path / "pieces_cat" / "turn_2" / "turn.npz") as z:
        assert _net_outward_radial(z["vertices_xyz"], z["faces"], UMB) > 0.0


@pytest.mark.parametrize("h", [1, -1])
def test_multi_turn_sheets_seam_continuity_weld_and_bundling(tmp_path, h):
    turns_range = [1, 4] if h == 1 else [-4, -1]
    req = _recipe(tmp_path, h=h, w_sign=1 if h == 1 else -1, turns_per_sheet=3)
    out = tmp_path / f"sheets_h{h:+d}"
    res = extract_spiral(req, turns_range, out)
    assert res["turns_per_sheet"] == 3
    assert res["sheets_written"] == 2
    assert len(res["per_sheet"]) == 2

    s0 = res["per_sheet"][0]
    assert len(s0["turns"]) == 3
    assert s0["welded_seam_vertices"] > 0
    s0_dir = out / "sheets" / s0["name"]
    xyz, mask, meta = _read_tifxyz(s0_dir)
    assert meta["component_winding_ids"] == s0["turns"]
    assert meta["turn_column_ranges"] == [[0, 128], [128, 256], [256, 384]]
    assert xyz.shape[1] == 3 * 128

    # Across theta=0 seam at column 127 -> 128, XYZ is continuous without wrapping backwards.
    row = xyz.shape[0] // 2
    assert mask[row, 127] and mask[row, 128]
    jump = float(np.linalg.norm(xyz[row, 128] - xyz[row, 127]))
    step_adjacent = float(np.linalg.norm(xyz[row, 129] - xyz[row, 128]))
    assert jump < 2.0 * step_adjacent

    # 3D mesh was welded: vertex count strictly less than sum of constituent turns, and outward.
    with np.load(s0_dir / "surface.npz") as z:
        sv, sf = z["vertices_xyz"], z["faces"]
    turn_verts = sum(
        len(np.load(out / "turns" / f"turn_{t}" / "surface.npz")["vertices_xyz"])
        for t in s0["turns"]
    )
    assert len(sv) < turn_verts
    assert len(sv) == turn_verts - s0["welded_seam_vertices"]
    assert _net_outward_radial(sv, sf, UMB) > 0.0

    # spiral_root and spiral_pieces recognize root (defaults to sheets), sheets/, and single sheet.
    assert spiral_root(out) == (out, None)
    assert spiral_root(out / "sheets") == (out, None)
    assert spiral_root(s0_dir) == (out, [s0["name"]])

    bundled = spiral_pieces(out, tmp_path / f"bundle_{h:+d}", decimate=1)
    assert bundled["identity"]["variant"] == "sheets"
    assert [p["name"] for p in bundled["pieces"]] == [s["name"] for s in res["per_sheet"]]
    assert all(p["bundle"] is not None for p in bundled["pieces"])


def test_catalog_cw_sheets_group_from_outer_end_and_splice(tmp_path):
    # Catalog CW with w_sign=+1 (h=+1): turns 1..4 ordered outer->inner as [4, 3, 2] and [1].
    req = _recipe(
        tmp_path,
        h=1,
        w_sign=1,
        turns_per_sheet=3,
        grid_layout="catalog",
        z_direction_is_top_to_bottom=True,
        left_handed_coordinates=True,
    )
    # Build a synthetic verified patch near turn 3 so --splice-patches runs on turns_spliced too.
    patch_dir = tmp_path / "patch" / "p0"
    patch_dir.mkdir(parents=True)
    th = np.linspace(0.4, 1.2, 24)
    zv = np.linspace(4.0, 15.0, 16)
    tt, zz = np.meshgrid(th, zv)
    cx, cy = _centre(zz)
    rr = PITCH * (3 + 0.5 + tt / (2 * np.pi))
    px = cx + rr * np.cos(tt)
    py = cy + rr * np.sin(tt)
    for ax, arr in zip("xyz", (px, py, zz)):
        tifffile.imwrite(patch_dir / f"{ax}.tif", arr.astype(np.float32))
    atomic_json(patch_dir / "meta.json", dict(format="tifxyz", scale=[1.0, 1.0]))

    out = tmp_path / "cat_cw_spliced"
    res = extract_spiral(req, [1, 4], out, splice_patches=[tmp_path / "patch"])
    assert res["per_sheet"][0]["turns"] == [4, 3, 2]
    assert res["per_sheet"][0]["name"] == "sheet_000_turns_4_2"
    assert res["per_sheet"][1]["turns"] == [1]
    assert res["per_sheet"][0]["turn_column_ranges"] == [[0, 128], [128, 256], [256, 384]]

    # Check spliced variant sheets exist and contain splice_mask.tif
    spliced_sheets = res["spliced"]["sheets"]
    assert [s["name"] for s in spliced_sheets] == [s["name"] for s in res["per_sheet"]]
    assert (out / "sheets_spliced" / spliced_sheets[0]["name"] / "splice_mask.tif").is_file()

    # Check CLI flags round-trip --turns-per-sheet, --grid-layout, and orientation booleans.
    cfg = tmp_path / "cli_cfg.json"
    atomic_json(cfg, dict(field=req["field"], geometry=req["geometry"], umbilicus=UMB, h=1))
    cli_out = tmp_path / "cli_out"
    rc = main(
        [
            "extract-spiral",
            "--config",
            str(cfg),
            "--turns",
            "1",
            "3",
            "--turns-per-sheet",
            "3",
            "--grid-layout",
            "catalog",
            "--z-direction-is-top-to-bottom",
            "--left-handed-coordinates",
            "--nth",
            "128",
            "--slab",
            "7",
            "--min-area-mm2",
            "0",
            "--output",
            str(cli_out),
        ]
    )
    assert rc == 0
    cli_receipt = json.loads((cli_out / "SPIRAL.json").read_text())
    assert cli_receipt["sheets_written"] == 1
    assert cli_receipt["per_sheet"][0]["turns"] == [3, 2, 1]

    # Unused _weld_sheet_meshes & orientation_metadata smoke import coverage.
    assert orientation_metadata(z_direction_is_top_to_bottom=True, outward_sense="CW")[
        "reverse_columns"
    ]
    v0, f0, w0 = _weld_sheet_meshes(out / "turns", out / "turns", [4, 3, 2], UMB)
    assert len(v0) > 0 and len(f0) > 0 and w0 == 0


def test_column_ranges_helper():
    lay = GridLayout.catalog(outward_sense="CW", z_direction_is_top_to_bottom=True)
    assert lay.column_ranges([[0, 10], [10, 20]], 20) == [[0, 10], [10, 20]]
    assert lay.column_ranges([[0, 10], [10, 20], [20, 30]], 30) == [[0, 10], [10, 20], [20, 30]]
    sp = GridLayout.spiral()
    assert sp.column_ranges([[0, 10], [10, 20]], 20) == [[0, 10], [10, 20]]


def test_explicit_sense_or_handedness_overrides_catalog_booleans_like_175a(tmp_path):
    assert (
        resolve_orientation(
            z_direction_is_top_to_bottom=True,
            left_handed_coordinates=False,
            spiral_outward_sense="CW",
        )["spiral_outward_sense"]
        == "CW"
    )
    catalog = {
        "samples": {
            "PHerc0175ATest": {
                "volumes": {
                    "scan1": {
                        "properties": {
                            "pixel_size_um": 8.64,
                            "z_direction_is_top_to_bottom": True,
                            "left_handed_coordinates": False,
                        },
                        "data": [
                            {
                                "type": "zarr",
                                "origins": [
                                    {
                                        "path": "175a.zarr",
                                        "access_roots": [
                                            {
                                                "usage": "public-read",
                                                "url": "https://example.invalid/data",
                                            }
                                        ],
                                    }
                                ],
                            }
                        ],
                    }
                }
            }
        }
    }
    cache_dir = tmp_path / "ct_cache"
    cache_dir.mkdir()
    atomic_json(cache_dir / "catalog.json", catalog)

    req = _recipe(tmp_path, h=None, w_sign=1, shape=(16, 64, 64))
    cfg = tmp_path / "cfg_175a.json"
    atomic_json(cfg, dict(field=req["field"], geometry=req["geometry"], umbilicus=UMB))

    # 1. calibrate-spiral with --scroll (default ACW, h=-1) and --handedness 1 -> sense_override=True
    cal_dir = tmp_path / "cal_override"
    rc = main(
        [
            "calibrate-spiral",
            "--config",
            str(cfg),
            "--scroll",
            "PHerc0175ATest",
            "--scan",
            "scan1",
            "--cache",
            str(cache_dir),
            "--offline",
            "--no-ct",
            "--handedness",
            "1",
            "--output",
            str(cal_dir),
        ]
    )
    assert rc == 0
    cal_rep = json.loads((cal_dir / "SPIRAL-CALIBRATION.json").read_text())
    assert cal_rep["orientation"]["catalog_spiral_outward_sense"] == "ACW"
    assert cal_rep["orientation"]["spiral_outward_sense"] == "CW"
    assert cal_rep["orientation"]["sense_override"] is True
    assert cal_rep["h"]["value"] == 1
    assert cal_rep["h"]["source"] == "request"
    cal_recipe = json.loads((cal_dir / "recipe.json").read_text())
    assert cal_recipe["h"] == 1
    assert cal_recipe["spiral_outward_sense"] == "CW"
    assert cal_recipe["grid_layout"] == "catalog"

    out_cal_ext = tmp_path / "ext_from_cal"
    extract_spiral(
        dict(cal_recipe, nth=128, slab=7, min_area_mm2=0.0),
        [2, 3],
        out_cal_ext,
    )
    meta_turn = json.loads((out_cal_ext / "turns" / "turn_2" / "meta.json").read_text())
    assert meta_turn["grid_orientation"]["sense_override"] is True
    assert meta_turn["grid_orientation"]["reverse_columns"] is True
    assert meta_turn["grid_orientation"]["catalog_spiral_outward_sense"] == "ACW"

    # 2. Two-step workflow: calibrate-spiral without --handedness, then extract-spiral --handedness 1
    cal_noh = tmp_path / "cal_noh"
    rc2 = main(
        [
            "calibrate-spiral",
            "--config",
            str(cfg),
            "--scroll",
            "PHerc0175ATest",
            "--scan",
            "scan1",
            "--cache",
            str(cache_dir),
            "--offline",
            "--no-ct",
            "--output",
            str(cal_noh),
        ]
    )
    assert rc2 == 0
    rec_noh = json.loads((cal_noh / "recipe.json").read_text())
    assert "spiral_outward_sense" not in rec_noh
    out_step2 = tmp_path / "ext_step2"
    rc3 = main(
        [
            "extract-spiral",
            "--config",
            str(cal_noh / "recipe.json"),
            "--handedness",
            "1",
            "--turns",
            "2",
            "3",
            "--nth",
            "128",
            "--slab",
            "7",
            "--min-area-mm2",
            "0",
            "--output",
            str(out_step2),
        ]
    )
    assert rc3 == 0
    meta_step2 = json.loads((out_step2 / "turns" / "turn_2" / "meta.json").read_text())
    assert meta_step2["grid_orientation"]["spiral_outward_sense"] == "CW"
    assert meta_step2["grid_orientation"]["sense_override"] is True

    # 3. extract-spiral with --scroll (default layout='spiral') and --handedness 1 succeeds;
    # explicit --spiral-outward-sense ACW + --handedness 1 still fails cleanly.
    out_scroll = tmp_path / "ext_scroll_h1"
    rc4 = main(
        [
            "extract-spiral",
            "--config",
            str(cfg),
            "--scroll",
            "PHerc0175ATest",
            "--scan",
            "scan1",
            "--cache",
            str(cache_dir),
            "--offline",
            "--handedness",
            "1",
            "--turns",
            "2",
            "3",
            "--nth",
            "128",
            "--slab",
            "7",
            "--min-area-mm2",
            "0",
            "--output",
            str(out_scroll),
        ]
    )
    assert rc4 == 0
    assert json.loads((out_scroll / "SPIRAL_RECIPE.json").read_text())["h"] == 1

    out_bad = tmp_path / "ext_bad_explicit"
    rc_bad = main(
        [
            "extract-spiral",
            "--config",
            str(cfg),
            "--scroll",
            "PHerc0175ATest",
            "--scan",
            "scan1",
            "--cache",
            str(cache_dir),
            "--offline",
            "--handedness",
            "1",
            "--spiral-outward-sense",
            "ACW",
            "--turns",
            "2",
            "3",
            "--nth",
            "128",
            "--slab",
            "7",
            "--min-area-mm2",
            "0",
            "--output",
            str(out_bad),
        ]
    )
    assert rc_bad != 0
