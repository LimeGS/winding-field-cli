"""calibrate-spiral on analytic fields: umbilicus, handedness and field units per sheet."""

import json
import math
import sqlite3

import numpy as np
import pytest

from winding_field.spiral_calibration import (
    DEFAULTS,
    afv_chains,
    calibrate_spiral,
    sheet_step_from_ct,
    turns_from_fibres,
    umbilicus_from_field,
)
from winding_field.surface_sources import FieldSource
from winding_field.util import file_sha

PITCH = 6.0  # world units between sheets
STEP = 2.0  # field units per sheet
UMB = [[31.7, 32.3, -1.0], [33.2, 30.9, 40.0]]
UM = 4.0  # micrometres per world unit


def centre(z):
    u = np.asarray(UMB)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def request(tmp_path, shape=(40, 64, 64)):
    """Ring field W = STEP * r / PITCH about a tilted axis (low W at the core)."""
    z, y, x = np.indices(shape).astype(float)
    cx, cy = centre(z)
    path = tmp_path / "field.npy"
    np.save(path, STEP * np.hypot(x - cx, y - cy) / PITCH)
    return dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=UM,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=list(shape),
        ),
    )


SETTINGS = dict(
    DEFAULTS,
    slab_um=4 * UM,
    smooth_um=8 * UM,
    plane_stride=1,
    min_core_nodes=20,
    fibre_step_um=0.5 * UM,
    fibre_r_min_um=2 * UM,
    ct_planes=4,
    ct_window_um=20 * UM,
    min_pitch_um=2 * UM,
    max_pitch_um=12 * UM,
)


def spiral_chains(h, count=6):
    """H fibres lying on sheets r = PITCH * (c + h * theta / 2pi), a third of a turn each."""
    for i in range(count):
        c, z, start = 2.0 + 0.3 * i, 8.0 + 4 * i, 0.5 * i
        theta = np.linspace(start, start + 2.2, 200)
        r = PITCH * (c + h * (theta - start) / (2 * math.pi))
        cx, cy = centre(z)
        yield i, np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta), np.full(200, z)])


def test_umbilicus_follows_the_core_of_a_tilted_ring_field(tmp_path):
    r = request(tmp_path)
    with FieldSource(r["field"], r["geometry"]) as source:
        polyline, report = umbilicus_from_field(source, SETTINGS)
    assert report["core"] == "low W" and report["planes_used"] >= 8
    cx, cy = centre(polyline[:, 2])
    error = np.hypot(polyline[:, 0] - cx, polyline[:, 1] - cy)
    assert error.max() < 0.3  # world units
    assert np.all(np.diff(polyline[:, 2]) > 0)
    assert report["polyline_to_straight_line_um_max"] < 0.5 * UM


def test_inverted_field_puts_the_core_at_high_w(tmp_path):
    r = request(tmp_path)
    values = np.load(r["field"]["path"])
    np.save(r["field"]["path"], 100.0 - values)
    r["field"]["sha256"] = file_sha(r["field"]["path"])
    with FieldSource(r["field"], r["geometry"]) as source:
        polyline, report = umbilicus_from_field(source, SETTINGS)
    assert report["core"] == "high W"
    cx, cy = centre(polyline[:, 2])
    assert np.hypot(polyline[:, 0] - cx, polyline[:, 1] - cy).max() < 0.3


def test_extreme_w_in_a_corner_of_the_box_is_not_the_core(tmp_path):
    r = request(tmp_path)
    values = np.load(r["field"]["path"])
    values[:, 52:, 52:] = -50.0  # unconstrained low W in a corner, below the real core
    np.save(r["field"]["path"], values)
    r["field"]["sha256"] = file_sha(r["field"]["path"])
    with FieldSource(r["field"], r["geometry"]) as source:
        polyline, report = umbilicus_from_field(source, SETTINGS)
    assert report["core"] == "low W"
    cx, cy = centre(polyline[:, 2])
    assert np.hypot(polyline[:, 0] - cx, polyline[:, 1] - cy).max() < 0.3


def test_a_plane_whose_core_jumps_is_dropped(tmp_path):
    r = request(tmp_path)
    values = np.load(r["field"]["path"])
    # Planes 0-3: a deeper enclosed basin 20 units from the axis.
    basin = np.hypot(np.indices(values.shape[1:])[1] - 54.0, np.indices(values.shape[1:])[0] - 12.0)
    values[:8] = np.minimum(values[:8], basin[None] - 3.0)
    np.save(r["field"]["path"], values)
    r["field"]["sha256"] = file_sha(r["field"]["path"])
    with FieldSource(r["field"], r["geometry"]) as source:
        polyline, report = umbilicus_from_field(source, dict(SETTINGS, max_jump_um=3 * UM))
    assert report["planes_dropped_jump"] >= 1
    assert sum(not plane["kept"] for plane in report["planes"]) == report["planes_dropped_jump"]
    cx, cy = centre(polyline[:, 2])
    assert np.hypot(polyline[:, 0] - cx, polyline[:, 1] - cy).max() < 1.0


@pytest.mark.parametrize("h", [1, -1])
def test_fibres_give_handedness_and_field_units_per_turn(tmp_path, h):
    r = request(tmp_path)
    with FieldSource(r["field"], r["geometry"]) as source:
        found, per_turn, report = turns_from_fibres(source, spiral_chains(h), UMB, SETTINGS)
    assert found == h and report["h"] == h and report["h_support"] == 1.0
    assert per_turn == pytest.approx(STEP, rel=0.02)
    low, high = report["w_per_turn_ci95"]
    assert low == pytest.approx(h * STEP, rel=0.02) and high == pytest.approx(h * STEP, rel=0.02)
    assert report["chains_used"] == 6


def test_fibres_that_disagree_leave_h_undetermined(tmp_path):
    r = request(tmp_path)
    mixed = [(i, p) for i, p in spiral_chains(1, 3)]
    mixed += [(10 + i, p) for i, p in spiral_chains(-1, 3)]
    with FieldSource(r["field"], r["geometry"]) as source:
        found, per_turn, report = turns_from_fibres(source, mixed, UMB, SETTINGS)
    assert found is None and report["h"] is None and "undetermined" in report["note"]
    assert report["h_support"] < 0.6


def test_short_fibres_measure_nothing(tmp_path):
    r = request(tmp_path)
    short = [(0, np.array([[50.0, 32.0, 10.0], [50.0, 33.0, 10.0]]))]
    with FieldSource(r["field"], r["geometry"]) as source:
        found, per_turn, report = turns_from_fibres(source, short, UMB, SETTINGS)
    assert found is None and per_turn is None and "min_turn" in report["reason"]


def test_ct_pitch_times_field_slope_is_the_field_change_per_sheet(tmp_path):
    r = request(tmp_path)

    def ct_line(xyz):
        cx, cy = centre(xyz[:, 2])
        return 100 + 50 * np.cos(2 * math.pi * np.hypot(xyz[:, 0] - cx, xyz[:, 1] - cy) / PITCH)

    with FieldSource(r["field"], r["geometry"]) as source:
        step, report = sheet_step_from_ct(source, UMB, ct_line, 0.25 * UM, SETTINGS)
    assert report["windows"] >= 6
    assert step == pytest.approx(STEP, rel=0.03)
    assert report["pitch_um_p25_p50_p75"][1] == pytest.approx(PITCH * UM, rel=0.03)


def write_afv(path, chains, spacing_um):
    """Minimal AFV v1: one block per fibre, points in voxels of ``spacing_um``."""
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);"
        "CREATE TABLE fibers(id INTEGER PRIMARY KEY, point_count INTEGER, annotation TEXT,"
        " family TEXT);"
        "CREATE TABLE blocks(id INTEGER PRIMARY KEY, fiber_id INTEGER, first_segment INTEGER,"
        " points BLOB);"
    )
    points_total = 0
    for fid, points in chains:
        voxels = points * UM / spacing_um
        db.execute("INSERT INTO fibers VALUES (?,?,?,?)", (fid, len(voxels), "{}", "H"))
        db.execute(
            "INSERT INTO blocks VALUES (?,?,?,?)", (fid, fid, 0, voxels.astype("<f8").tobytes())
        )
        points_total += len(voxels)
    count = db.execute("SELECT count(*) FROM fibers").fetchone()[0]
    db.execute("INSERT INTO fibers VALUES (?,?,?,?)", (99, 2, "{}", "V"))
    db.execute(
        "INSERT INTO blocks VALUES (?,?,?,?)",
        (99, 99, 0, np.zeros((2, 3)).astype("<f8").tobytes()),
    )
    meta = dict(
        complete=True,
        root=dict(coordinate_order="XYZ"),
        fiber_count=count + 1,
        point_count=points_total + 2,
        block_count=count + 1,
        frame=dict(origin_xyz_um=[0.0, 0.0, 0.0], spacing_xyz_um=[spacing_um] * 3),
    )
    db.executemany(
        "INSERT INTO metadata VALUES (?,?)", [(k, json.dumps(v)) for k, v in meta.items()]
    )
    db.execute("PRAGMA application_id=1447249475")
    db.execute("PRAGMA user_version=1")
    db.commit()
    db.close()


def test_calibration_writes_an_extract_spiral_recipe(tmp_path):
    r = request(tmp_path)
    afv = tmp_path / "fibres.afv"
    write_afv(afv, list(spiral_chains(-1)), spacing_um=2.0)
    chains = list(afv_chains(afv, None, UM, SETTINGS, "H"))
    assert [c for c, _ in chains] == list(range(6))  # the V fibre is left out
    np.testing.assert_allclose(chains[0][1], next(spiral_chains(-1))[1], atol=1e-9)

    def ct_line(xyz):
        cx, cy = centre(xyz[:, 2])
        return np.cos(2 * math.pi * np.hypot(xyz[:, 0] - cx, xyz[:, 1] - cy) / PITCH)

    report = calibrate_spiral(
        dict(r, phase=0.625),
        tmp_path / "calib",
        fibres=(afv, None, "H"),
        ct=(ct_line, 0.25 * UM, dict(source="analytic")),
        settings=SETTINGS,
    )
    recipe = json.loads((tmp_path / "calib/recipe.json").read_text())
    assert "h" not in recipe and recipe["phase"] == 0.625
    assert report["h"]["fibres_estimate"] == -1 and report["h"]["value"] is None
    # Estimates are reported, not used: the recipe keeps the geometry's sheet_step.
    assert recipe["sheet_step"] == STEP and report["sheet_step"]["source"] == "geometry"
    assert report["sheet_step"]["ct_estimate"] == pytest.approx(STEP, rel=0.03)
    assert report["sheet_step"]["fibres_estimate"] == pytest.approx(STEP, rel=0.03)
    assert report["phase"]["value"] is None
    saved = json.loads((tmp_path / "calib/SPIRAL-CALIBRATION.json").read_text())
    assert saved["umbilicus"]["core"] == "low W" and saved["fibres"]["h"] == -1
    # The recipe runs as it is.
    from winding_field.spiral_grid import extract_spiral

    run = dict(recipe, h=-1, nth=128, slab=20, min_area_mm2=0.0)
    done = extract_spiral(run, [2, 2], tmp_path / "x")
    assert done["status"] == "SPIRAL_READY"


def test_cli_calibrate_spiral_without_fibres_or_ct(tmp_path, capsys):
    from winding_field.cli import main

    r = request(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(r))
    argv = ["calibrate-spiral", "--config", str(tmp_path / "config.json"),
            "--slab-um", "16", "--smooth-um", "32", "--output", str(tmp_path / "c")]  # fmt: skip
    assert main(argv) == 0, capsys.readouterr().err
    report = json.loads((tmp_path / "c/SPIRAL-CALIBRATION.json").read_text())
    recipe = json.loads((tmp_path / "c/recipe.json").read_text())
    assert report["sheet_step"]["source"] == "geometry" and "h" not in recipe
    assert report["h"]["value"] is None and len(recipe["umbilicus"]) >= 2


def test_cli_calibrate_spiral_keeps_a_given_axis_and_handedness(tmp_path, capsys):
    from winding_field.cli import main

    r = request(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(r))
    axis = [[1.0, 2.0, 0.0], [1.5, 2.5, 50.0]]
    argv = ["calibrate-spiral", "--config", str(tmp_path / "config.json"), "--handedness", "-1",
            "--umbilicus-point", *map(str, axis[0]), "--umbilicus-point", *map(str, axis[1]),
            "--output", str(tmp_path / "c")]  # fmt: skip
    assert main(argv) == 0, capsys.readouterr().err
    report = json.loads((tmp_path / "c/SPIRAL-CALIBRATION.json").read_text())
    recipe = json.loads((tmp_path / "c/recipe.json").read_text())
    assert recipe["umbilicus"] == axis and report["umbilicus"]["method"] == "given"
    assert recipe["h"] == -1 and report["h"]["source"] == "request"


def test_double_wall_ct_profile_picks_fundamental_sheet_period_over_subpeak(tmp_path):
    """Two bright epidermal walls per sheet (0.38 * P apart) must yield P, not 0.38 * P."""
    r = request(tmp_path)

    def ct_line(xyz):
        cx, cy = centre(xyz[:, 2])
        rad = np.hypot(xyz[:, 0] - cx, xyz[:, 1] - cy)
        phase = (rad % PITCH) / PITCH
        wall_a = np.exp(-0.5 * (np.minimum(phase, 1.0 - phase) / 0.06) ** 2)
        wall_b = 0.85 * np.exp(-0.5 * ((phase - 0.38) / 0.06) ** 2)
        return 40.0 + 160.0 * (wall_a + wall_b)

    settings = dict(SETTINGS, min_pitch_um=1.5 * UM, max_pitch_um=14 * UM)
    with FieldSource(r["field"], r["geometry"]) as source:
        step, report = sheet_step_from_ct(source, UMB, ct_line, 0.25 * UM, settings)
    assert step == pytest.approx(STEP, rel=0.04)
    assert report["pitch_um_p25_p50_p75"][1] == pytest.approx(PITCH * UM, rel=0.04)


def test_exterior_masked_scroll_rim_artifact_is_not_mistaken_for_core(tmp_path):
    """Unconstrained extreme W touching the exterior ~ok scroll mask must be rejected."""
    r = request(tmp_path)
    values = np.load(r["field"]["path"])
    _, y, x = np.indices(values.shape).astype(float)
    dist = np.hypot(x - 32.0, y - 32.0)
    mask = dist <= 26.0  # circular scroll support inside 64x64 box; never touches box edge!
    # Put an unconstrained extreme-low-W artifact along one arc of the scroll's outer rim.
    rim_artifact = mask & (dist > 22.0) & (x > 40.0)
    values[rim_artifact] = -80.0
    mask_path = tmp_path / "mask.npy"
    np.save(r["field"]["path"], values)
    np.save(mask_path, mask)
    r["field"]["sha256"] = file_sha(r["field"]["path"])
    r["field"]["mask"] = dict(path=str(mask_path), sha256=file_sha(mask_path))
    with FieldSource(r["field"], r["geometry"]) as source:
        polyline, report = umbilicus_from_field(source, SETTINGS)
    assert report["core"] == "low W"
    cx, cy = centre(polyline[:, 2])
    assert np.hypot(polyline[:, 0] - cx, polyline[:, 1] - cy).max() < 0.4


def test_apply_estimates_writes_directly_runnable_recipe(tmp_path, capsys):
    from winding_field.cli import main
    from winding_field.spiral_grid import extract_spiral

    r = request(tmp_path)
    # Use 100 um world units so default fibre_r_min_um=1000 um sits inside r >= 12 world units.
    r["geometry"]["voxel_um"] = 100.0
    r["geometry"]["sheet_step"] = 9.0  # deliberately uncalibrated geometry step
    (tmp_path / "config.json").write_text(json.dumps(r))
    afv = tmp_path / "fibres.afv"
    write_afv(afv, list(spiral_chains(-1)), spacing_um=UM)
    # Set AFV frame spacing to 100 um so AFV voxels (= world units) map back 1:1 to world units.
    db = sqlite3.connect(afv)
    db.execute(
        "UPDATE metadata SET value=? WHERE key='frame'",
        (json.dumps(dict(origin_xyz_um=[0.0, 0.0, 0.0], spacing_xyz_um=[100.0] * 3)),),
    )
    db.commit()
    db.close()
    argv = [
        "calibrate-spiral",
        "--config",
        str(tmp_path / "config.json"),
        "--fibres-afv",
        str(afv),
        "--apply-estimates",
        "--inner-w",
        "6",
        "--slab-um",
        "400",
        "--smooth-um",
        "800",
        "--plane-stride",
        "1",
        "--output",
        str(tmp_path / "c"),
    ]
    assert main(argv) == 0, capsys.readouterr().err
    recipe = json.loads((tmp_path / "c/recipe.json").read_text())
    report = json.loads((tmp_path / "c/SPIRAL-CALIBRATION.json").read_text())
    assert recipe["h"] == -1 and report["h"]["source"] == "fibres_estimate"
    assert recipe["sheet_step"] == pytest.approx(STEP, rel=0.03)
    assert report["sheet_step"]["source"] == "fibres_estimate"
    done = extract_spiral(dict(recipe, nth=128, slab=20, min_area_mm2=0.0), [2, 2], tmp_path / "s")
    assert done["status"] == "SPIRAL_READY"
