"""Automatic CT phase calibration and H/V recto-verso physical offset tests."""

from __future__ import annotations

import json
import math
import sqlite3

import numpy as np
import pytest
import tifffile

from winding_field.cli import main
from winding_field.correction_workflow import correct_field
from winding_field.export_settings import auto_or_float
from winding_field.spiral_calibration import (
    DEFAULTS as CAL_DEFAULTS,
    calibrate_spiral,
    measure_hv_offset,
    phase_from_ct,
    sheet_step_from_ct,
)
from winding_field.spiral_grid import extract_spiral
from winding_field.surface_sources import FieldSource
from winding_field.util import atomic_json, file_sha

UMB_PHASE = [[50.0, 50.5, -1.0], [50.5, 50.0, 13.0]]


def _centre_arr(umb, z):
    u = np.asarray(umb, float)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def _write_ct_zarr(root, data_zyx, *, voxel_um=35.0, origin_xyz_um=(0.0, 0.0, 0.0)):
    root.mkdir(parents=True, exist_ok=True)
    ox, oy, oz = (float(v) for v in origin_xyz_um)
    atomic_json(
        root / ".zattrs",
        {
            "multiscales": [
                {
                    "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
                    "datasets": [
                        {
                            "path": "0",
                            "coordinateTransformations": [
                                {"type": "scale", "scale": [voxel_um, voxel_um, voxel_um]},
                                {"type": "translation", "translation": [oz, oy, ox]},
                            ],
                        }
                    ],
                }
            ]
        },
    )
    arr_dir = root / "0"
    arr_dir.mkdir(exist_ok=True)
    atomic_json(
        arr_dir / ".zarray",
        dict(
            zarr_format=2,
            shape=list(data_zyx.shape),
            chunks=list(data_zyx.shape),
            dtype="|u1",
            compressor=None,
            fill_value=0,
            order="C",
            filters=None,
            dimension_separator=".",
        ),
    )
    (arr_dir / "0.0.0").write_bytes(np.ascontiguousarray(data_zyx, dtype=np.uint8).tobytes())


def _phase_field_request(
    tmp_path, *, h=1, shape=(12, 100, 100), voxel_um=100.0, pitch=3.5, step=1.0
):
    z, y, x = np.indices(shape).astype(float)
    cx, cy = _centre_arr(UMB_PHASE, z)
    values = step * np.hypot(x - cx, y - cy) / pitch
    fpath = tmp_path / "phase_field.npy"
    np.save(fpath, values)
    return dict(
        field=dict(kind="npy", path=str(fpath), sha256=file_sha(fpath)),
        geometry=dict(
            frame="test/world",
            voxel_um=voxel_um,
            sheet_step=step,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=list(shape),
        ),
        umbilicus=UMB_PHASE,
        h=h,
        sheet_step=step,
    )


def _synth_ct_from_phase(
    shape_ct, *, ct_voxel_um=35.0, field_voxel_um=100.0, h=1, pitch=3.5, walls=(0.35,)
):
    zz, yy, xx = np.indices(shape_ct).astype(float) * (ct_voxel_um / field_voxel_um)
    cx, cy = _centre_arr(UMB_PHASE, zz)
    r = np.hypot(xx - cx, yy - cy)
    theta = np.arctan2(yy - cy, xx - cx) % (2.0 * math.pi)
    s_true = r / pitch - h * theta / (2.0 * math.pi)
    frac = s_true % 1.0
    sig = np.zeros(shape_ct, dtype=float)
    for w_phase in walls:
        diff = np.abs(((frac - w_phase + 0.5) % 1.0) - 0.5)
        sig += np.exp(-0.5 * (diff / 0.08) ** 2)
    ct = np.clip(40.0 + (180.0 / len(walls)) * sig, 0, 255).astype(np.uint8)
    return ct


def test_auto_or_float_rejects_booleans():
    assert auto_or_float("auto") == "auto"
    assert auto_or_float("0.625") == 0.625
    assert auto_or_float(0.5) == 0.5
    with pytest.raises(ValueError, match="boolean"):
        auto_or_float(True)
    with pytest.raises(ValueError, match="finite"):
        auto_or_float("nan")


def test_ct_phase_single_peak_double_wall_and_incoherent_failure(tmp_path):
    req = _phase_field_request(tmp_path, h=1)

    # 1. Single bright peak at phase 0.35 -> CLI extract-spiral --phase auto resolves ~0.35.
    ct_single = _synth_ct_from_phase((35, 286, 286), ct_voxel_um=35.0, walls=(0.35,))
    zarr_single = tmp_path / "ct_single.zarr"
    _write_ct_zarr(zarr_single, ct_single, voxel_um=35.0)

    def ct_fn_single(xyz):
        idx = np.clip(
            np.rint(xyz[:, ::-1] * (100.0 / 35.0)).astype(int),
            [0, 0, 0],
            np.asarray(ct_single.shape) - 1,
        )
        return ct_single[idx[:, 0], idx[:, 1], idx[:, 2]]

    with FieldSource(req["field"], req["geometry"]) as src:
        est, report = phase_from_ct(src, UMB_PHASE, 1, 1.0, ct_fn_single, 35.0, CAL_DEFAULTS)
    assert est is not None and abs(((est - 0.35 + 0.5) % 1.0) - 0.5) < 0.03
    assert report["coherence"] > 0.85

    cfg = tmp_path / "cfg_auto.json"
    atomic_json(cfg, dict(req, nth=128, slab=6, min_area_mm2=0.0))
    out_auto = tmp_path / "out_auto"
    rc = main(
        [
            "extract-spiral",
            "--config",
            str(cfg),
            "--turns",
            "8",
            "9",
            "--phase",
            "auto",
            "--source",
            str(zarr_single),
            "--output",
            str(out_auto),
        ]
    )
    assert rc == 0
    receipt = json.loads((out_auto / "SPIRAL.json").read_text())
    assert receipt["phase_calibration"]["usable"] is True
    assert abs(((receipt["phase_calibration"]["phase"] - 0.35 + 0.5) % 1.0) - 0.5) < 0.03
    turn_meta = json.loads((out_auto / "turns" / "turn_8" / "meta.json").read_text())
    assert turn_meta["level_s"] == pytest.approx(8.0 + receipt["phase_calibration"]["phase"])

    # 2. Double-wall profile: two walls at 0.50 and 0.80 around midline 0.65 -> recovers ~0.65.
    ct_dw = _synth_ct_from_phase((35, 286, 286), ct_voxel_um=35.0, walls=(0.50, 0.80))

    def ct_fn_dw(xyz):
        idx = np.clip(
            np.rint(xyz[:, ::-1] * (100.0 / 35.0)).astype(int),
            [0, 0, 0],
            np.asarray(ct_dw.shape) - 1,
        )
        return ct_dw[idx[:, 0], idx[:, 1], idx[:, 2]]

    with FieldSource(req["field"], req["geometry"]) as src:
        est_dw, rep_dw = phase_from_ct(src, UMB_PHASE, 1, 1.0, ct_fn_dw, 35.0, CAL_DEFAULTS)
    assert est_dw is not None and abs(((est_dw - 0.65 + 0.5) % 1.0) - 0.5) < 0.04
    assert rep_dw["coherence"] > 0.75

    # 3. Pure incoherent noise CT -> --phase auto refuses cleanly without creating output dir.
    rng = np.random.default_rng(7)
    ct_noise = rng.integers(20, 200, size=(35, 286, 286), dtype=np.uint8)
    zarr_noise = tmp_path / "ct_noise.zarr"
    _write_ct_zarr(zarr_noise, ct_noise, voxel_um=35.0)
    bad_out = tmp_path / "out_noise"
    rc_bad = main(
        [
            "extract-spiral",
            "--config",
            str(cfg),
            "--turns",
            "8",
            "9",
            "--phase",
            "auto",
            "--source",
            str(zarr_noise),
            "--output",
            str(bad_out),
        ]
    )
    assert rc_bad != 0
    assert not bad_out.exists()


def _write_tagged_afv(path, items, *, spacing_um=100.0):
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT);"
        "CREATE TABLE fibers (id INTEGER PRIMARY KEY, point_count INTEGER, annotation TEXT,"
        " family TEXT);"
        "CREATE TABLE blocks (id INTEGER PRIMARY KEY, fiber_id INTEGER, first_segment INTEGER,"
        " points BLOB);"
    )
    total_pts = 0
    for idx, (fid, fam, pts) in enumerate(items, start=1):
        arr = np.asarray(pts, "<f8")
        db.execute("INSERT INTO fibers VALUES (?, ?, ?, ?)", (fid, len(arr), "{}", fam))
        db.execute("INSERT INTO blocks VALUES (?, ?, 0, ?)", (idx, fid, arr.tobytes()))
        total_pts += len(arr)
    meta = dict(
        complete=True,
        root=dict(coordinate_order="XYZ"),
        fiber_count=len(items),
        point_count=total_pts,
        block_count=len(items),
        frame=dict(origin_xyz_um=[0.0, 0.0, 0.0], spacing_xyz_um=[spacing_um] * 3),
    )
    db.executemany(
        "INSERT INTO metadata VALUES (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()]
    )
    db.execute("PRAGMA application_id=1447249475")
    db.execute("PRAGMA user_version=1")
    db.commit()
    db.close()


def _variable_compression_hv_fixture(tmp_path):
    """Field with 2x Z-dependent radial compression, linear drift c(z), and H/V physical offset."""
    umb = [[40.0, 40.0, -1.0], [40.0, 40.0, 35.0]]
    shape = (32, 80, 80)
    um = 100.0
    step = 1.0
    z, y, x = np.indices(shape).astype(float)
    r = np.hypot(x - 40.0, y - 40.0)
    # Radial sheet density k(z) varies from 0.36 sheets/world at z=0 to 0.18 at z=30 (2x range).
    k_z = 0.36 / (1.0 + z / 30.0)
    # Smooth 3D field drift in sheets (~0.013 sheets/world, well below gradient_cap).
    drift = 0.01 * (z - 15.0) + 0.008 * (y - 40.0)
    values = r * k_z - drift
    fpath = tmp_path / "hv_field.npy"
    np.save(fpath, values)
    req = dict(
        field=dict(kind="npy", path=str(fpath), sha256=file_sha(fpath)),
        geometry=dict(
            frame="test/world",
            voxel_um=um,
            sheet_step=step,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=list(shape),
        ),
        umbilicus=umb,
        h=1,
        sheet_step=step,
    )

    # Place H and V chains on physical sheets separated by 80 um (0.80 world units) along +grad W.
    offset_w = 0.80  # 80 um
    tagged = []
    # H chains (40 chains, half even / half odd, circumferential along theta)
    for i in range(40):
        z_i = 4.0 + 0.6 * i
        kz_i = 0.36 / (1.0 + z_i / 30.0)
        s0 = 4.5
        th = np.linspace(0.2 + 0.05 * (i % 5), 1.4 + 0.05 * (i % 5), 25)
        rr = (s0 + th / (2.0 * math.pi)) / kz_i
        pts = np.column_stack(
            [40.0 + rr * np.cos(th), 40.0 + rr * np.sin(th), np.full_like(th, z_i)]
        )
        tagged.append((i, "H", pts))

    # V chains (40 chains, half even / half odd, spanning Z across the 2x compression zone)
    zs_v = np.linspace(4.0, 27.0, 35)
    kz_v = 0.36 / (1.0 + zs_v / 30.0)
    dk_v = -0.36 / (30.0 * (1.0 + zs_v / 30.0) ** 2)
    for j in range(40):
        fid = 100 + j
        th_j = 0.35 + 0.025 * j
        s0 = 4.5
        r_h = (s0 + th_j / (2.0 * math.pi)) / kz_v
        gx = kz_v * math.cos(th_j)
        gy = kz_v * math.sin(th_j) - 0.008
        gz = r_h * dk_v - 0.01
        gnorm = np.sqrt(gx**2 + gy**2 + gz**2)
        pts = np.column_stack(
            [
                40.0 + r_h * math.cos(th_j) + offset_w * gx / gnorm,
                40.0 + r_h * math.sin(th_j) + offset_w * gy / gnorm,
                zs_v + offset_w * gz / gnorm,
            ]
        )
        tagged.append((fid, "V", pts))

    afv_path = tmp_path / "hv_fibres.afv"
    _write_tagged_afv(afv_path, tagged, spacing_um=um)
    return req, afv_path, tagged


def test_hv_physical_offset_zero_leakage_and_recto_verso_extraction(tmp_path, monkeypatch):
    req, afv_path, tagged = _variable_compression_hv_fixture(tmp_path)
    with FieldSource(req["field"], req["geometry"]) as src:
        est_um, est_sheets, rep = measure_hv_offset(
            src,
            tagged,
            req["umbilicus"],
            1,
            1.0,
            dict(
                fibre_step_um=100.0,
                fibre_r_min_um=200.0,
                hv_pair_radius_um=400.0,
                min_hv_pairs=12,
                bootstrap=100,
                seed=0,
            ),
        )
    assert est_um == pytest.approx(80.0, abs=3.0)
    assert rep["usable"] is True and est_sheets is not None

    # Spy on measure_hv_offset during correct_field to prove NO odd (held-out) chain enters it.
    seen_ids: list[int] = []
    real_measure = measure_hv_offset

    def spy_measure(source, train_chains, umbilicus, h, sheet_step, settings):
        train_list = list(train_chains)
        seen_ids.extend(int(fid) for fid, _, _ in train_list)
        assert all(fid % 2 == 0 for fid in seen_ids)
        return real_measure(source, train_list, umbilicus, h, sheet_step, settings)

    monkeypatch.setattr("winding_field.spiral_calibration.measure_hv_offset", spy_measure)

    cfg = tmp_path / "hv_cfg.json"
    atomic_json(cfg, req)
    corr_dir = tmp_path / "corr_hv"
    rc = main(
        [
            "correct-field",
            "--config",
            str(cfg),
            "--fibres-afv",
            str(afv_path),
            "--fibre-family",
            "HV",
            "--hv-offset-um",
            "auto",
            "--hv-pair-radius-um",
            "400",
            "--fibre-r-min-um",
            "200",
            "--lags-um",
            "400",
            "800",
            "--decision-lag-um",
            "800",
            "--lattice-spacing-um",
            "600",
            "--support-weight",
            "4",
            "--output",
            str(corr_dir),
        ]
    )
    assert rc == 0
    assert seen_ids and all(fid % 2 == 0 for fid in seen_ids)
    monkeypatch.undo()

    manifest = json.loads((corr_dir / "CORRECTION.json").read_text())
    assert manifest["status"] == "GAIN"
    assert manifest["binding"]["chains"]["hv_offset_um"] == pytest.approx(80.0, abs=4.0)

    sat = json.loads((corr_dir / "SATISFACTION.json").read_text())
    assert sat["hv_offset"]["mode"] == "auto_train_only"
    v_fam = sat["hv_offset"]["held_out_by_family"]["V"]
    assert v_fam["after"]["span_median"] < v_fam["before"]["span_median"]
    assert v_fam["before"]["span_median"] < v_fam["raw_before"]["span_median"]

    # Reject hv_offset_um without V chains.
    with pytest.raises(ValueError, match="V-labelled"):
        correct_field(
            req,
            tmp_path / "corr_no_v",
            chains=[(fid, fam, pts) for fid, fam, pts in tagged if fam == "H"],
            chains_identity=dict(source="mem"),
            settings=dict(
                hv_offset_um="auto", fibre_r_min_um=200.0, decision_lag_um=800.0, lags_um=[800.0]
            ),
        )

    # calibrate-spiral with --fibres-afv --fibre-family HV records hv_offset & applies estimates.
    cal_out = tmp_path / "cal_hv"
    cal_rep = calibrate_spiral(
        dict(req, sheet_step=1.0),
        cal_out,
        fibres=(afv_path, None, "HV"),
        settings=dict(
            CAL_DEFAULTS,
            fibre_r_min_um=200.0,
            hv_pair_radius_um=400.0,
            plane_stride=1,
            slab_um=400.0,
        ),
        apply_estimates=True,
    )
    assert cal_rep["hv_offset"]["usable"] is True
    assert "hv_offset_sheets" in json.loads((cal_out / "recipe.json").read_text())

    # extract-spiral --surface-side recto/mid/verso shifts extracted radius by +-0.5 * hv_offset_sheets * pitch.
    base = _phase_field_request(tmp_path, h=1, shape=(12, 84, 84), pitch=4.0, step=1.0)
    base_ext = dict(base, nth=128, slab=12, min_area_mm2=0.0, phase=0.5, hv_offset_sheets=0.20)
    out_mid = tmp_path / "ext_mid"
    out_recto = tmp_path / "ext_recto"
    out_verso = tmp_path / "ext_verso"
    extract_spiral(dict(base_ext, surface_side="mid"), [3, 3], out_mid)
    extract_spiral(dict(base_ext, surface_side="recto"), [3, 3], out_recto)
    extract_spiral(dict(base_ext, surface_side="verso"), [3, 3], out_verso)

    mid_recipe = json.loads((out_mid / "SPIRAL_RECIPE.json").read_text())
    assert "surface_side" not in mid_recipe and "hv_offset_sheets" not in mid_recipe

    def med_r(folder):
        x = tifffile.imread(folder / "turns/turn_3/x.tif")
        y = tifffile.imread(folder / "turns/turn_3/y.tif")
        z = tifffile.imread(folder / "turns/turn_3/z.tif")
        ok = tifffile.imread(folder / "turns/turn_3/mask.tif") != 0
        cx, cy = _centre_arr(UMB_PHASE, z[ok])
        return float(np.median(np.hypot(x[ok] - cx, y[ok] - cy)))

    r_recto, r_mid, r_verso = med_r(out_recto), med_r(out_mid), med_r(out_verso)
    # pitch = 4.0, offset = 0.20 sheets -> half-offset = 0.10 * 4.0 = 0.40 world units!
    assert r_mid - r_recto == pytest.approx(0.40, abs=0.05)
    assert r_verso - r_mid == pytest.approx(0.40, abs=0.05)
    recto_meta = json.loads((out_recto / "turns/turn_3/meta.json").read_text())
    assert recto_meta["surface_side"] == "recto"
    assert recto_meta["hv_offset_sheets"] == pytest.approx(0.20)
    with pytest.raises(ValueError, match="hv_offset_sheets"):
        extract_spiral(dict(base, surface_side="verso"), [3, 3], tmp_path / "bad_side")


def test_ct_calibration_intersects_umbilicus_z_with_field_subvolume(tmp_path):
    req = _phase_field_request(tmp_path, h=1, shape=(12, 100, 100), pitch=3.5, step=1.0)
    full_scroll_umb = [[50.0, 50.5, -200.0], [50.5, 50.0, 400.0]]
    ct_vol = _synth_ct_from_phase((35, 286, 286), ct_voxel_um=35.0, pitch=3.5, walls=(0.35,))

    def ct_fn(xyz):
        idx = np.clip(
            np.rint(xyz[:, ::-1] * (100.0 / 35.0)).astype(int),
            [0, 0, 0],
            np.asarray(ct_vol.shape) - 1,
        )
        return ct_vol[idx[:, 0], idx[:, 1], idx[:, 2]]

    cal_settings = dict(
        CAL_DEFAULTS,
        ct_planes=4,
        ct_window_um=2000.0,
        min_pitch_um=150.0,
        max_pitch_um=600.0,
        fibre_r_min_um=200.0,
    )
    with FieldSource(req["field"], req["geometry"]) as src:
        step, step_rep = sheet_step_from_ct(src, full_scroll_umb, ct_fn, 35.0, cal_settings)
        est, phase_rep = phase_from_ct(src, full_scroll_umb, 1, 1.0, ct_fn, 35.0, cal_settings)

    assert step_rep["windows"] >= 4
    assert step == pytest.approx(1.0, abs=0.05)
    assert phase_rep["usable"] is True
    assert est is not None and abs(((est - 0.35 + 0.5) % 1.0) - 0.5) < 0.03
