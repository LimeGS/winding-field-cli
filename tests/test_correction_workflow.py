"""correct-field end to end: fit on a drifted field, satisfaction report, extraction with it."""

import json
import math
import pickle

import numpy as np
import pytest
import tifffile

from winding_field import field_correction as fc
from winding_field.correction_workflow import correct_field, load_correction
from winding_field.spiral_grid import extract_spiral
from winding_field.util import file_sha

PITCH = 6.0  # world units between sheets
STEP = 2.0  # raw field units per sheet
UM = 4.0  # micrometres per world unit
UMB = [[31.7, 32.3, -1.0], [31.2, 32.9, 30.0]]
SHAPE = (24, 64, 64)
DRIFT = 0.02  # sheets the field gains per world unit of Z (cap: 0.2 / PITCH)
SETTINGS = dict(
    model="affine",
    fibre_step_um=0.5 * UM,
    fibre_r_min_um=2 * UM,
    lags_um=[2 * UM, 5 * UM, 10 * UM],
    decision_lag_um=5 * UM,
    lattice_spacing_um=8 * UM,
    support_weight=2.0,
    bootstrap=200,
)


def centre(z):
    u = np.asarray(UMB)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def recipe(tmp_path, drift=DRIFT, h=1):
    """W = STEP * (r / PITCH + drift * z): the true sheets are rings, the field drifts in Z."""
    z, y, x = np.indices(SHAPE).astype(float)
    cx, cy = centre(z)
    path = tmp_path / "field.npy"
    np.save(path, STEP * (np.hypot(x - cx, y - cy) / PITCH + drift * z))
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


def chains(count=80, seed=4):
    """Fibres in the true sheets r = PITCH * (n + theta / 2pi) that climb or fall in Z."""
    rng = np.random.default_rng(seed)
    for chain_id in range(count):
        n = int(rng.integers(2, 4))
        start = rng.uniform(0.0, math.pi)
        theta = start + rng.uniform(1.5, 3.0) * np.linspace(0.0, 1.0, 2000)
        rise = rng.uniform(4.0, 12.0) * (1 if chain_id % 2 else -1) * (1 if chain_id % 4 else -1)
        z0 = rng.uniform(1.5 + max(0.0, -rise), 21.5 - max(0.0, rise))
        z = z0 + rise * np.linspace(0.0, 1.0, 2000)
        r = PITCH * (n + theta / math.tau)
        cx, cy = centre(z)
        yield chain_id, np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta), z])


IDENTITY = dict(source="test", id="synthetic chain id")


def fit(tmp_path, name="corr", drift=DRIFT, **settings):
    r = recipe(tmp_path, drift)
    summary = correct_field(
        r,
        tmp_path / name,
        chains=list(chains()),
        chains_identity=IDENTITY,
        settings=dict(SETTINGS, **settings),
    )
    return r, summary


def load_turn(turn):
    xyz = np.stack([tifffile.imread(turn / f"{a}.tif") for a in "xyz"], -1).astype(float)
    return xyz, xyz[..., 0] >= 0


def residual_by_row(turn, k, nth):
    """Per Z row: median of r / PITCH - theta / 2pi - (k + 0.5) on the turn."""
    xyz, valid = load_turn(turn)
    rows, cols = np.nonzero(valid)
    p = xyz[rows, cols]
    cx, cy = centre(p[:, 2])
    theta = (cols + 0.5) * math.tau / nth
    res = np.hypot(p[:, 0] - cx, p[:, 1] - cy) / PITCH - theta / math.tau - (k + 0.5)
    keep = (theta > 0.7) & (theta < math.tau - 0.7)
    z = np.unique(rows)
    return z, np.array([np.median(res[keep & (rows == i)]) for i in z])


def test_affine_correction_recovers_the_z_drift_and_reports_satisfaction(tmp_path):
    _, summary = fit(tmp_path)
    assert summary["status"] == "GAIN" and summary["held_out_chains"] >= fc.MIN_SCORE_CHAINS
    manifest = json.loads((tmp_path / "corr/CORRECTION.json").read_text())
    assert manifest["sha256"] == summary["sha256"]
    np.testing.assert_allclose(manifest["model"]["gradient"], [0.0, 0.0, -DRIFT], atol=1e-3)
    assert manifest["binding"]["chains"] == dict(
        IDENTITY, step_um=SETTINGS["fibre_step_um"], r_min_um=SETTINGS["fibre_r_min_um"]
    )
    report = json.loads((tmp_path / "corr/SATISFACTION.json").read_text())
    assert report["schema"] == "winding-field-correction-satisfaction-v1"
    assert report["correction_sha256"] == summary["sha256"] and report["status"] == "GAIN"
    assert report["held_out"]["chains"] == summary["held_out_chains"]
    assert report["sheets_per_mm"] == pytest.approx(1000 / UM / PITCH, rel=1e-2)
    before, after = report["held_out"]["before"], report["held_out"]["after"]
    assert [e["lag_um"] for e in before["lags"]] == SETTINGS["lags_um"]
    for b, a in zip(before["lags"], after["lags"]):
        assert a["median"] < b["median"] / 3 and a["p90"] < b["p90"]
    assert after["span_median"] < before["span_median"] / 3
    assert after["consistent_piece_share"] == 1.0
    assert report["decision"]["median_after"] < report["decision"]["median_before"]
    assert report["physical_acceptance"] is False
    assert summary["max_gradient_sheets_per_mm"] == pytest.approx(DRIFT * 1000 / UM, rel=0.05)


def test_outputs_are_reproducible_and_never_overwritten(tmp_path):
    fit(tmp_path, "a")
    _, summary = fit(tmp_path, "b")
    for name in ("CORRECTION.json", "SATISFACTION.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert str(tmp_path) not in (tmp_path / "a/SATISFACTION.json").read_text()
    with pytest.raises(FileExistsError):
        fit(tmp_path, "b")
    with pytest.raises(ValueError, match="exactly one"):
        correct_field(recipe(tmp_path), tmp_path / "c", settings=SETTINGS)
    with pytest.raises(ValueError, match="unknown correction settings"):
        fit(tmp_path, "d", nonsense=1)
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()


def test_lattice_correction_gains_on_the_same_drift(tmp_path):
    _, summary = fit(tmp_path, model="lattice")
    assert summary["status"] == "GAIN" and summary["model"] == "lattice"
    assert (tmp_path / "corr/c.npy").exists() and (tmp_path / "corr/support.npy").exists()
    assert summary["held_out_median_after"] < summary["held_out_median_before"] / 2


def test_node_values_match_the_model_on_any_crop_and_pickle(tmp_path):
    for model in ("affine", "lattice"):
        r, _ = fit(tmp_path, model, model=model)
        loaded = fc.load(tmp_path / model)
        nodes = load_correction(tmp_path / model, r)
        assert nodes.sha256 == loaded.sha256 and nodes.status == "GAIN"
        lo, hi = (3, 10, 7), (9, 30, 41)
        expected = loaded.nodes(lo, hi, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        z, y, x = (np.arange(a, b) for a, b in zip(lo, hi))
        got = nodes.values(z[:, None, None], y[None, :, None], x[None, None, :])
        assert np.array_equal(got, expected)
        again = pickle.loads(pickle.dumps(nodes))
        assert np.array_equal(
            again.values(z[:, None, None], y[None, :, None], x[None, None, :]), got
        )


def test_binding_and_gain_are_checked_on_load(tmp_path):
    r, _ = fit(tmp_path)
    with pytest.raises(ValueError, match="another h"):
        load_correction(tmp_path / "corr", dict(r, h=-1))
    with pytest.raises(ValueError, match="another sheet_step"):
        load_correction(tmp_path / "corr", dict(r, sheet_step=2.5))
    with pytest.raises(ValueError, match="another umbilicus"):
        load_correction(
            tmp_path / "corr", dict(r, umbilicus=[[31.7, 32.3, -1.0], [31.0, 33.0, 30.0]])
        )
    with pytest.raises(ValueError, match="handedness"):
        load_correction(tmp_path / "corr", {k: v for k, v in r.items() if k != "h"})
    flat = tmp_path / "flat"
    flat.mkdir()
    _, summary = fit(flat, drift=0.0)
    assert summary["status"] == "NO_GAIN"
    with pytest.raises(ValueError, match="NO_GAIN"):
        load_correction(flat / "corr", recipe(flat, 0.0))
    assert load_correction(flat / "corr", recipe(flat, 0.0), allow_no_gain=True).status == "NO_GAIN"


def test_extract_spiral_with_the_correction_follows_the_true_sheets(tmp_path):
    r, summary = fit(tmp_path)
    run = dict(r, nth=256, slab=9, turns_per_job=2, min_area_mm2=0.0)
    correction = load_correction(tmp_path / "corr", r)
    plain = extract_spiral(run, [2, 2], tmp_path / "plain")
    fixed = extract_spiral(run, [2, 2], tmp_path / "fixed", correction=correction)
    assert plain["status"] == fixed["status"] == "SPIRAL_READY"
    assert plain["correction"] is None
    assert fixed["correction"] == dict(sha256=summary["sha256"], status="GAIN")
    saved = json.loads((tmp_path / "fixed/SPIRAL_RECIPE.json").read_text())
    assert saved["correction"]["sha256"] == summary["sha256"]
    assert "correction" not in json.loads((tmp_path / "plain/SPIRAL_RECIPE.json").read_text())
    # Rows inside the Z extent of the training chains (the affine model holds c outside).
    z, drifted = residual_by_row(tmp_path / "plain/turns/turn_2", 2, 256)
    inner = (z >= 5) & (z <= 18)
    assert np.polyfit(z[inner], drifted[inner], 1)[0] == pytest.approx(-DRIFT, abs=2e-3)
    z, corrected = residual_by_row(tmp_path / "fixed/turns/turn_2", 2, 256)
    inner = (z >= 5) & (z <= 18)
    assert abs(np.polyfit(z[inner], corrected[inner], 1)[0]) < 2e-3
    assert np.ptp(corrected[inner]) < 0.03 < np.ptp(drifted[inner])
    # Resume needs the same correction; a run without one, or with another, is refused.
    with pytest.raises(ValueError, match="identical spiral recipe"):
        extract_spiral(run, [2, 2], tmp_path / "fixed", resume=True)
    with pytest.raises(ValueError, match="identical spiral recipe"):
        extract_spiral(run, [2, 2], tmp_path / "plain", resume=True, correction=correction)
    again = extract_spiral(run, [2, 2], tmp_path / "fixed", resume=True, correction=correction)
    assert again["recipe_sha256"] == fixed["recipe_sha256"]


def test_extract_spiral_with_correction_is_the_same_with_workers(tmp_path):
    r, _ = fit(tmp_path)
    run = dict(r, nth=128, slab=9, turns_per_job=1, min_area_mm2=0.0)
    correction = load_correction(tmp_path / "corr", r)
    serial = extract_spiral(run, [2, 3], tmp_path / "serial", correction=correction)
    parallel = extract_spiral(run, [2, 3], tmp_path / "parallel", workers=2, correction=correction)
    assert serial["recipe_sha256"] == parallel["recipe_sha256"]
    for k in (2, 3):
        for a in "xyz":
            name = f"turns/turn_{k}/{a}.tif"
            assert (tmp_path / "serial" / name).read_bytes() == (
                tmp_path / "parallel" / name
            ).read_bytes()


def test_cli_correct_field_then_extract_spiral_and_extract_range(tmp_path, capsys):
    from test_spiral_calibration import write_afv
    from winding_field.cli import main

    r = recipe(tmp_path)
    # An AFV block holds at most 257 points; 200 keep the chords within 1e-3 units of a sheet.
    afv = [(i, points[::10]) for i, points in chains()]
    write_afv(tmp_path / "fibres.afv", afv, spacing_um=2.0)
    (tmp_path / "recipe.json").write_text(json.dumps(r))
    argv = ["correct-field", "--config", str(tmp_path / "recipe.json"),
            "--fibres-afv", str(tmp_path / "fibres.afv"), "--model", "affine",
            "--fibre-step-um", "2", "--fibre-r-min-um", "8", "--lags-um", "8", "20", "40",
            "--decision-lag-um", "20", "--bootstrap", "200",
            "--output", str(tmp_path / "corr")]  # fmt: skip
    assert main(argv) == 0, capsys.readouterr().err
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "GAIN"
    manifest = json.loads((tmp_path / "corr/CORRECTION.json").read_text())
    assert manifest["binding"]["chains"]["afv_sha256"] == file_sha(tmp_path / "fibres.afv")
    assert manifest["binding"]["chains"]["family"] == "H"
    argv = ["extract-spiral", "--config", str(tmp_path / "recipe.json"), "--turns", "2", "2",
            "--nth", "128", "--slab", "12", "--min-area-mm2", "0",
            "--correction", str(tmp_path / "corr"), "--output", str(tmp_path / "spiral")]  # fmt: skip
    assert main(argv) == 0, capsys.readouterr().err
    report = json.loads((tmp_path / "spiral/SPIRAL.json").read_text())
    assert report["correction"] == dict(sha256=manifest["sha256"], status="GAIN")
    # A correction fitted for h = +1 is refused for an h = -1 extraction.
    argv[argv.index("--output") + 1] = str(tmp_path / "other")
    assert main([*argv, "--handedness", "-1"]) != 0
    assert "another h" in capsys.readouterr().err
    assert not (tmp_path / "other").exists()
    (tmp_path / "range.json").write_text(json.dumps(dict(r, samples_per_w=4)))
    argv = ["extract-range", "--config", str(tmp_path / "range.json"), "--w-range", "2", "3",
            "--correction", str(tmp_path / "corr"), "--output", str(tmp_path / "range")]  # fmt: skip
    assert main(argv) == 0, capsys.readouterr().err
    saved = json.loads(capsys.readouterr().out)
    assert saved["recipe"]["correction"]["sha256"] == manifest["sha256"]


def test_cli_config_relative_paths_and_flag_equivalence(tmp_path, monkeypatch, capsys):
    from test_spiral_calibration import write_afv
    from winding_field.cli import main

    r = recipe(tmp_path)
    afv = [(i, points[::10]) for i, points in chains()]
    write_afv(tmp_path / "fibres.afv", afv, spacing_um=2.0)
    (tmp_path / "recipe.json").write_text(json.dumps(r))
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    corr_cfg = {
        "config": "../recipe.json",
        "fibres_afv": "../fibres.afv",
        "fibre_family": "H",
        "model": "affine",
        "fibre_step_um": 2.0,
        "fibre_r_min_um": 8.0,
        "lags_um": [8.0, 20.0, 40.0],
        "decision_lag_um": 20.0,
        "delta": 0.3,
        "gradient_cap": 0.2,
        "seed": 0,
        "max_fibres": 60000,
        "bootstrap": 200,
        "output": "../corr_cfg",
    }
    (cfg_dir / "correct.json").write_text(json.dumps(corr_cfg))
    spiral_cfg = {
        "config": "../recipe.json",
        "turns": [2, 2],
        "nth": 128,
        "slab": 12,
        "min_area_mm2": 0.0,
        "correction": "../corr_cfg",
        "output": "../spiral_cfg",
    }
    (cfg_dir / "spiral.json").write_text(json.dumps(spiral_cfg))

    monkeypatch.chdir(elsewhere)
    assert main(["correct-field", "--cli-config", str(cfg_dir / "correct.json")]) == 0, (
        capsys.readouterr().err
    )
    _ = capsys.readouterr()

    argv_flags = [
        "correct-field",
        "--config",
        str(tmp_path / "recipe.json"),
        "--fibres-afv",
        str(tmp_path / "fibres.afv"),
        "--fibre-family",
        "H",
        "--model",
        "affine",
        "--fibre-step-um",
        "2",
        "--fibre-r-min-um",
        "8",
        "--lags-um",
        "8",
        "20",
        "40",
        "--decision-lag-um",
        "20",
        "--delta",
        "0.3",
        "--gradient-cap",
        "0.2",
        "--seed",
        "0",
        "--max-fibres",
        "60000",
        "--bootstrap",
        "200",
        "--output",
        str(tmp_path / "corr_flags"),
    ]
    assert main(argv_flags) == 0, capsys.readouterr().err
    _ = capsys.readouterr()

    for name in ("CORRECTION.json", "SATISFACTION.json"):
        assert (tmp_path / "corr_cfg" / name).read_bytes() == (
            tmp_path / "corr_flags" / name
        ).read_bytes()
    manifest = json.loads((tmp_path / "corr_cfg/CORRECTION.json").read_text())

    assert main(["extract-spiral", "--cli-config", str(cfg_dir / "spiral.json")]) == 0, (
        capsys.readouterr().err
    )
    _ = capsys.readouterr()
    report = json.loads((tmp_path / "spiral_cfg/SPIRAL.json").read_text())
    assert report["correction"] == dict(sha256=manifest["sha256"], status="GAIN")
