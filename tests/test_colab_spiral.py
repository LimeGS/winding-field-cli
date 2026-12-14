"""Exercise the actual Colab cells, including CLI extraction and native export."""

import json
from pathlib import Path

import numpy as np
import pytest

from colab_cells import stage
from ct_fixture import write_ct
from test_native_slim import flatboi_app  # noqa: F401
from test_spiral_grid import recipe
from winding_field.cli import main
from winding_field.util import file_sha


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scope = {}
    stage(1, scope, USE_DRIVE=False)
    return scope


@pytest.mark.parametrize(
    "scroll,scan",
    [
        ("PHerc0125", "20250821151825"),
        ("PHerc0846A", "20250728152254"),
        ("PHerc1203", "20250820131727"),
    ],
)
def test_colab_registered_scan(pilot, scroll, scan):
    stage(1, pilot, USE_DRIVE=False, SCAN=scan)
    assert pilot["SCAN_ID"] == scan
    assert pilot["SCROLL"] == scroll and pilot["fibre_source"] == "public"
    assert pilot["RUN_BASE"].parts[-3:] == (scroll, scan, "pilot_slab")


def test_colab_rejects_incomplete_turn_range(pilot):
    with pytest.raises(ValueError, match="both turn endpoints"):
        stage(1, pilot, USE_DRIVE=False, TURN_MIN="0")


def test_colab_rejects_wrong_scan_before_downloading_fibres(pilot, monkeypatch):
    import winding_field.io as io
    from urllib import request

    def wrong_scan(**kwargs):
        return dict(scan=pilot["SCAN_ID"], source="https://example.invalid/other", voxel_um=2.403)

    meta = pilot["AFV_CACHE"] / "PHerc0175A_afv_v2_clean.json"
    meta.write_text(json.dumps({"exterior_ct": "https://example.invalid/registered/0"}))
    pilot["META_SHA"]["PHerc0175A"] = file_sha(meta)
    monkeypatch.setattr(io, "resolve_source", wrong_scan)
    monkeypatch.setattr(request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="Scan and fibre source differ"):
        stage(3, pilot)


@pytest.fixture
def local_scan(pilot, tmp_path, monkeypatch):
    from urllib import request
    import winding_field.io as io

    path = tmp_path / "ct.zarr"
    shape = (64, 72, 80)
    write_ct(path, np.ones(shape, np.uint8), spacing=(9.0,) * 3)

    def resolve(*, scroll, scan, cache):
        assert scroll == pilot["SCROLL"] and scan == pilot["SCAN_ID"]
        return dict(scan=scan, source=str(path), voxel_um=9.0)

    monkeypatch.setattr(io, "resolve_source", resolve)
    monkeypatch.setattr(request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    pilot["MODEL_CACHE"].write_bytes(b"test")
    return path, shape


def make_afv(path, scan, *, embed=False):
    import sqlite3
    from test_splines import upstream_curves

    source, shape = scan
    upstream_curves(path, shape, [(1, np.array([[10.0, 20.0, 12.0], [25.0, 20.0, 12.0]]))])
    if embed:
        frame = dict(
            source=dict(
                source=str(source), shape=shape, level=0, origin_xyz=[0] * 3, spacing_xyz=[9] * 3
            ),
            coordinate_order="XYZ",
            units="selected-source voxels",
            level=0,
            origin_xyz_um=[0] * 3,
            spacing_xyz_um=[9] * 3,
        )
        with sqlite3.connect(path) as db:
            db.execute("UPDATE metadata SET value=? WHERE key='frame'", (json.dumps(frame),))


def test_colab_custom_afv_registration_and_cache(pilot, tmp_path, local_scan):
    afv = tmp_path / "my fibres.afv"
    make_afv(afv, local_scan)
    original = file_sha(afv)
    params = dict(
        USE_DRIVE=False,
        FIBER_INPUT="Custom upload",
        CUSTOM_AFV_PATH=str(afv),
        SCAN="20261202110721",
    )
    stage(1, pilot, **params)
    with pytest.raises(ValueError, match="Unregistered AFV"):
        stage(3, pilot)
    stage(1, pilot, **params, CUSTOM_IN_CT_VOXELS=True)
    stage(3, pilot)
    assert pilot["SCAN_ID"] == "20261202110721" and pilot["afv_path"] == afv
    assert json.loads(pilot["fibres_geometry_path"].read_text())["source"] == str(local_scan[0])
    geometry = tmp_path / "frame.json"
    descriptor = dict(source=str(local_scan[0]), origin_xyz_um=[0] * 3, spacing_xyz_um=[9] * 3)
    geometry.write_text(json.dumps(descriptor))
    stage(1, pilot, **params, CUSTOM_GEOMETRY_PATH=str(geometry))
    stage(3, pilot)
    old = pilot["STAGE_ROOT"]
    geometry.write_text(json.dumps(dict(descriptor, origin_xyz_um=[0.1] * 3)))
    stage(3, pilot)
    assert pilot["STAGE_ROOT"] != old and file_sha(afv) == original
    geometry.write_text(json.dumps(dict(descriptor, source="other")))
    with pytest.raises(ValueError, match="AFV source mismatch"):
        stage(3, pilot)


@pytest.mark.parametrize("mode", ["public", "custom"])
def test_colab_registered_vc3d_fibres(pilot, local_scan, mode):
    import sqlite3

    source, _ = local_scan
    afv = pilot["AFV_CACHE"] / "PHerc0175A_afv_v2_clean.afv"
    make_afv(afv, local_scan)
    with sqlite3.connect(afv) as db:
        root = json.loads(db.execute("SELECT value FROM metadata WHERE key='root'").fetchone()[0])
        root.update(
            vc_open_data_source_path=str(source),
            vc_open_data_coordinate_space="PHerc0175A/20250521115057",
        )
        db.execute("UPDATE metadata SET value=? WHERE key='root'", (json.dumps(root),))
    if mode == "public":
        meta = afv.with_suffix(".json")
        meta.write_text(
            json.dumps(
                dict(
                    exterior_ct=str(source) + "/0",
                    sha256=file_sha(afv),
                    bytes=afv.stat().st_size,
                    counts={"blocks": 1},
                )
            )
        )
        pilot["META_SHA"]["PHerc0175A"] = file_sha(meta)
    else:
        stage(1, pilot, USE_DRIVE=False, FIBER_INPUT="Custom upload", CUSTOM_AFV_PATH=str(afv))
    stage(3, pilot)
    assert pilot["afv_path"] == afv
    assert pilot["plan_inputs"]["afv_sha256"] == file_sha(afv)
    assert json.loads(pilot["fibres_geometry_path"].read_text())["source"] == str(source)
    if mode == "custom":
        with sqlite3.connect(afv) as db:
            root.update(vc_open_data_coordinate_space="PHerc0175A/1234")
            db.execute("UPDATE metadata SET value=? WHERE key='root'", (json.dumps(root),))
        with pytest.raises(ValueError, match="different scan"):
            stage(3, pilot)


@pytest.mark.parametrize("source", ["public", "custom"])
def test_colab_roi_with_inferred_surfaces(pilot, local_scan, source):
    ct, _ = local_scan
    afv = pilot["AFV_CACHE"] / "PHerc0175A_afv_v2_clean.afv"
    make_afv(afv, local_scan, embed=True)
    kwargs = {"MODE": "Custom ROI", "ROI_ZYX": "4 36 8 40 0 32"}
    if source == "public":
        stage(1, pilot, skip_options=True, **kwargs)
        meta = afv.with_suffix(".json")
        meta.write_text(
            json.dumps(
                dict(
                    exterior_ct=str(ct) + "/0",
                    sha256=file_sha(afv),
                    bytes=afv.stat().st_size,
                    counts={"blocks": 1},
                )
            )
        )
        pilot["META_SHA"]["PHerc0175A"] = file_sha(meta)
    else:
        stage(
            1,
            pilot,
            **kwargs,
            USE_DRIVE=False,
            FIBER_INPUT="Custom upload",
            CUSTOM_AFV_PATH=str(afv),
        )
    stage(3, pilot)
    assert pilot["bounds_zyx"] == [4, 36, 8, 40, 0, 32]
    assert pilot["nodes_zyx"] == [8, 8, 8]
    assert pilot["surface_args"][0] == "--winding-model-path"
    first = pilot["STAGE_ROOT"]
    pilot["ROI_ZYX"] = "4 40 8 40 0 32"
    stage(3, pilot)
    assert pilot["STAGE_ROOT"] != first
    if source == "public":
        afv.unlink()
        pilot["ROI_ZYX"] = "0 128 0 32 0 32"
        with pytest.raises(ValueError, match="inside"):
            stage(3, pilot)


def test_colab_custom_rejects_wrong_embedded_scan(pilot, tmp_path, local_scan):
    afv = tmp_path / "wrong.afv"
    make_afv(afv, ("other", local_scan[1]), embed=True)
    stage(1, pilot, USE_DRIVE=False, FIBER_INPUT="Custom upload", CUSTOM_AFV_PATH=str(afv))
    with pytest.raises(ValueError, match="AFV source mismatch"):
        stage(3, pilot)


def test_colab_infer_fresh_resume_reuse_and_tamper(pilot, local_scan):
    bounds = [0, 48, 8, 56, 16, 64]
    stage(
        1,
        pilot,
        USE_DRIVE=False,
        FIBER_INPUT="Infer",
        MODE="Custom ROI",
        ROI_ZYX="0 48, 8 56, 16 64",
    )
    calls = []

    def run(cmd):
        calls.append(cmd[3])
        if cmd[3] == "models":
            assert cmd[cmd.index("--prediction") + 1] == "qual-v2"
            return
        if cmd[3] == "run":
            for flag, value in [
                ("--prediction", "qual-v2"),
                ("--surface-model", "winding-surface"),
                ("--until", "fibres"),
            ]:
                assert cmd[cmd.index(flag) + 1] == value
            index = cmd.index("--roi") + 1
            assert list(map(int, cmd[index : index + 6])) == bounds
            folder = Path(cmd[cmd.index("--output") + 1])
            folder.mkdir()
            (folder / "fibres").mkdir()
        else:
            assert cmd[3] == "fibres"
            folder = Path(cmd[4])
        afv = folder / "fibres/fibres.afv"
        make_afv(afv, local_scan, embed=True)
        (folder / "FIBRES.json").write_text(
            json.dumps(dict(status="FIBRES_READY", afv_sha256=file_sha(afv)))
        )

        config = dict(
            source=str(local_scan[0]), roi_lo=bounds[::2], roi_hi=bounds[1::2], prediction="qual-v2"
        )
        stages = dict(fibres=dict(sha256=file_sha(folder / "FIBRES.json")))
        (folder / "RUN.json").write_text(json.dumps(dict(config=config, stages=stages)))

    pilot["run_cmd"] = run
    stage(3, pilot)
    assert pilot["bounds_zyx"] == bounds and pilot["fibres_geometry_path"] is None
    afv = pilot["afv_path"]
    stage(3, pilot)
    assert calls == ["models", "run"]
    (afv.parents[1] / "FIBRES.json").unlink()
    afv.unlink()
    stage(3, pilot)
    assert calls == ["models", "run", "models", "fibres"]
    afv.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Invalid inferred AFV"):
        stage(3, pilot)
    bounds[1] = 40
    pilot["ROI_ZYX"] = " ".join(map(str, bounds))
    stage(3, pilot)
    assert pilot["afv_path"] != afv and calls[-1] == "run"


def test_colab_invalid_fibre_settings(pilot, local_scan):
    with pytest.raises(ValueError, match="registered scan"):
        stage(
            1,
            pilot,
            USE_DRIVE=False,
            SCAN="20261202110721",
            FIBER_INPUT="Community fibers · Match scan",
        )
    with pytest.raises(ValueError, match="CUSTOM_AFV_PATH"):
        stage(1, pilot, USE_DRIVE=False, FIBER_INPUT="Custom upload")
    stage(1, pilot, USE_DRIVE=False, FIBER_INPUT="Infer", MODE="Full scroll", ROI_ZYX="1 2")
    assert pilot["requested_roi"] is None and not pilot["ROI_ZYX"]
    stage(
        1,
        pilot,
        USE_DRIVE=False,
        FIBER_INPUT="Infer",
        MODE="Custom ROI",
        ROI_ZYX="0 1000 0 48 0 48",
    )
    pilot["run_cmd"] = lambda cmd: pytest.fail("invalid region started inference")
    with pytest.raises(ValueError, match="inside"):
        stage(3, pilot)


@pytest.fixture
def surface_bundle(pilot, tmp_path, local_scan):
    from test_winding_surface_cli import _synthetic_tile_fields, _write_npz_manifest_tile

    afv = tmp_path / "test.afv"
    make_afv(afv, local_scan, embed=True)
    pilot["MODEL_CACHE"].unlink()
    folder = tmp_path / "saved surfaces"
    tile = _write_npz_manifest_tile(
        folder / "tiles/0.npz",
        "A",
        (0, 0, 0),
        (9,) * 3,
        _synthetic_tile_fields((32,) * 3, 0, 9.0),
    )
    tile["path"] = "tiles/0.npz"
    doc = dict(
        schema="winding-tiles-v1",
        frame="PHerc0175A/20250521115057",
        voxel_um=9,
        spacing_xyz=[9] * 3,
        tiles=[tile],
    )
    manifest = folder / "winding_tiles.json"
    manifest.write_text(json.dumps(doc))
    params = dict(
        USE_DRIVE=False,
        FIBER_INPUT="Custom upload",
        CUSTOM_AFV_PATH=str(afv),
        SURFACE_INPUT="Custom upload",
        CUSTOM_SURFACE_PATH=str(folder),
        MODE="Custom ROI",
        ROI_ZYX="0 32 0 32 0 32",
    )
    return params, manifest


def test_colab_custom_surface_solve_and_resume(pilot, surface_bundle, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    params, manifest = surface_bundle
    orig = file_sha(manifest)
    # x=0,16 is entirely in the gaps of this periodic fixture. Sample at x=2,18.
    params["ROI_ZYX"] = "0 32 0 32 2 32"
    stage(1, pilot, **params, SOLVE_TO="Coarse only", RUN_EXPORT_SHEETS=True)
    stage(3, pilot)
    assert pilot["bounds_zyx"] == [0, 32, 0, 32, 2, 32]
    root = pilot["STAGE_ROOT"]
    for number in range(4, 10):
        stage(number, pilot)
    assert not (root / "plan").exists() and not (root / "merged").exists()
    assert not {"MERGED_DIR", "sample_cmd", "SPIRAL_WORK", "plan_doc"} & pilot.keys()
    prior = pilot["COARSE_DIR"]
    checkpoint = prior / "field/CHECKPOINT.json"
    stamp = checkpoint.stat().st_mtime_ns
    assert (prior / "CALIBRATION.json").is_file()
    assert pilot["coarse_meta"]["geometry"]["spacing_xyz"] == [144.0] * 3
    assert pilot["coarse_meta"]["solver"]["local_solves_converged"]
    stage(1, pilot, **params)
    stage(3, pilot)
    assert root == pilot["STAGE_ROOT"] and pilot["RUN_FINE"]
    original = pilot["STAGE_ROOT"] / "plan"
    original.mkdir()
    stage(4, pilot)
    assert pilot["PLAN_DIR"] == original.with_name("plan-retry-1")
    assert original.is_dir() and not any(original.iterdir())
    assert (pilot["PLAN_DIR"] / "FIBRES.i64").is_file()
    assert not (pilot["PLAN_DIR"] / "fibres").exists()
    stage(4, pilot)
    assert pilot["PLAN_DIR"] == original.with_name("plan-retry-1")
    args = pilot["plan_doc"]["run_args"]
    assert checkpoint.stat().st_mtime_ns == stamp
    assert args[args.index("--field-prior") + 1] == str(prior)
    assert args[args.index("--field-prior-calibration") + 1] == "inherit"
    assert args[args.index("--stride") + 1] == "1"
    assert args[args.index("--winding-tiles") + 1] == pilot["surface_args"][1]
    assert not {"--winding-model-path", "--winding-tile-size", "--winding-tile-stride"} & set(args)
    stage(5, pilot)
    assert "--cleanup-surface-cache" not in pilot["cmd"]
    stage(6, pilot)
    assert (pilot["MERGED_DIR"] / "FIELD.json").is_file()
    fine = json.loads(next((pilot["PLAN_DIR"] / "tiles").glob("*/FIELD.json")).read_bytes())
    assert fine["field_prior"]["checkpoint_sha256"] == file_sha(checkpoint)
    assert fine["geometry"]["spacing_xyz"] == [36.0] * 3
    assert pilot["sign_sync"]["anchor_source"] == "coarse"
    from winding_field import scroll

    cal = prior / "CALIBRATION.json"
    saved = cal.read_bytes()
    cal.write_text("{}")
    with pytest.raises(ValueError, match="Coarse field changed"):
        scroll._read_plan(pilot["PLAN_DIR"])
    cal.write_bytes(saved)
    assert file_sha(manifest) == orig and (manifest.parent / "tiles/0.npz").is_file()
    first = pilot["STAGE_ROOT"]
    stage(3, pilot)
    assert first == pilot["STAGE_ROOT"]
    doc = json.loads(manifest.read_bytes())
    doc["model"] = "different"
    manifest.write_text(json.dumps(doc))
    stage(3, pilot)
    assert first != pilot["STAGE_ROOT"]
    (manifest.parent / "tiles/0.npz").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="tile hash mismatch"):
        stage(3, pilot)


@pytest.mark.parametrize("pin", [True, False])
def test_colab_public_surface_download_and_reuse(pilot, surface_bundle, monkeypatch, pin):
    from io import BytesIO
    from urllib import request

    params, manifest = surface_bundle
    doc = json.loads(manifest.read_bytes())
    doc["tiles"].append(
        dict(doc["tiles"][0], id="outside", origin_xyz=[450] * 3, path="outside.npz")
    )
    manifest.write_text(json.dumps(doc))
    base = "https://example.invalid/predictions/"
    url = base + manifest.name
    urls = []

    def download(req, **kwargs):
        uri = req if isinstance(req, str) else req.full_url
        urls.append(uri)
        assert uri in (url, base + "tiles/0.npz")
        response = BytesIO((manifest.parent / uri.removeprefix(base)).read_bytes())
        response.status = 200
        return response

    monkeypatch.setattr(request, "urlopen", download)
    params.update(
        SURFACE_INPUT="Community predictions",
        PUBLIC_SURFACE_URL=url,
        SURFACE_CREATOR="Example",
        PUBLIC_SURFACE_SHA256=file_sha(manifest) if pin else "",
    )
    stage(1, pilot, **params)
    stage(3, pilot)
    assert urls == [url, base + "tiles/0.npz"]
    first = pilot["STAGE_ROOT"]
    stage(3, pilot)
    assert urls[2:] == ([] if pin else [url])
    assert first == pilot["STAGE_ROOT"]
    params.update(PUBLIC_SURFACE_SHA256="0" * 64)
    stage(1, pilot, **params)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage(3, pilot)
    doc["tiles"][0]["path"] = "../escape.npz"
    manifest.write_text(json.dumps(doc))
    params.update(PUBLIC_SURFACE_SHA256=file_sha(manifest))
    stage(1, pilot, **params)
    with pytest.raises(ValueError, match="relative NPZ"):
        stage(3, pilot)


def test_colab_rejects_incompatible_surfaces_before_tracing(pilot, surface_bundle):
    params, manifest = surface_bundle
    params.update(FIBER_INPUT="Infer", CUSTOM_SURFACE_PATH=str(manifest))
    stage(1, pilot, **params)
    pilot["run_cmd"] = lambda cmd: pytest.fail("unexpected inference")
    doc = json.loads(manifest.read_bytes())
    manifest.write_text(json.dumps(dict(doc, frame="PHerc0175A/9999")))
    with pytest.raises(ValueError, match="surface frame"):
        stage(3, pilot)
    manifest.write_text(json.dumps(doc))
    pilot["ROI_ZYX"] = "0 40 0 32 0 32"
    with pytest.raises(ValueError, match="cover"):
        stage(3, pilot)


def test_colab_qual_tracing_uses_imported_surfaces(pilot, surface_bundle):
    params, manifest = surface_bundle
    params.update(FIBER_INPUT="Infer", CUSTOM_SURFACE_PATH=str(manifest))
    stage(1, pilot, **params)
    calls = []

    def capture(cmd):
        calls.append(cmd)
        if cmd[3] == "run":
            raise InterruptedError

    pilot["run_cmd"] = capture
    with pytest.raises(InterruptedError):
        stage(3, pilot)
    models, cmd = calls
    assert "qual-v2" in models
    assert cmd[cmd.index("--winding-tiles") + 1] == pilot["surface_args"][1]
    assert "--winding-model-path" not in cmd and "--winding-tile-size" not in cmd
    assert cmd[cmd.index("--prediction") + 1] == "qual-v2"
    assert not pilot["MODEL_CACHE"].exists()


def test_colab_surface_gap_inside_region(pilot, surface_bundle):
    params, manifest = surface_bundle
    stage(1, pilot, **params)
    doc = json.loads(manifest.read_bytes())
    left = doc["tiles"][0]
    # Two archives cover both extremes, leaving one missing X plane between them.
    left["origin_xyz"] = [-16 * 9, 0, 0]
    right = dict(left, id="B", origin_xyz=[17 * 9, 0, 0])
    doc["tiles"].append(right)
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="cover"):
        stage(3, pilot)
    right["origin_xyz"][0] -= 9
    manifest.write_text(json.dumps(doc))
    stage(3, pilot)
    assert len(json.loads(Path(pilot["surface_args"][1]).read_bytes())["tiles"]) == 2


def test_colab_surface_form_checks(pilot):
    with pytest.raises(ValueError, match="CUSTOM_SURFACE_PATH"):
        stage(1, pilot, USE_DRIVE=False, SURFACE_INPUT="Custom upload")
    with pytest.raises(ValueError, match="HTTPS"):
        stage(
            1,
            pilot,
            USE_DRIVE=False,
            SURFACE_INPUT="Community predictions",
            PUBLIC_SURFACE_URL="file:///tmp/surface",
        )
    with pytest.raises(ValueError, match="PUBLIC_SURFACE_SHA256"):
        stage(
            1,
            pilot,
            USE_DRIVE=False,
            SURFACE_INPUT="Community predictions",
            PUBLIC_SURFACE_URL="https://example.invalid/manifest",
            PUBLIC_SURFACE_SHA256="invalid",
        )


def prepare_spiral(pilot, tmp_path):
    """Supply a calibrated analytic field and offline scan. Run extract-spiral unchanged."""
    cache = pilot["CT_CACHE"]
    scan = pilot["SCAN_ID"]
    origin = {
        "path": "test.zarr",
        "access_roots": [{"usage": "public-read", "url": "https://example.invalid"}],
    }
    volume = {"properties": {"pixel_size_um": 4.0}, "data": [{"type": "zarr", "origins": [origin]}]}
    (cache / "catalog.json").write_text(
        json.dumps({"samples": {pilot["SCROLL"]: {"volumes": {scan: volume}}}})
    )
    merged = tmp_path / "merged"
    merged.mkdir()
    model = recipe(tmp_path, sheet_step=2.0)
    meta = dict(
        geometry=dict(model["geometry"], sheet_step=1.0), checkpoint_sha256=model["field"]["sha256"]
    )
    (merged / "FIELD.json").write_text(json.dumps(meta))
    (merged / "LEVELS.json").write_text(json.dumps(dict(raw_low=-2, raw_high=6)))
    calls = []

    def run(argv):
        if "calibrate-spiral" in argv:
            out = Path(argv[argv.index("--output") + 1])
            out.mkdir()
            (out / "recipe.json").write_text(json.dumps(model))
            (out / "SPIRAL-CALIBRATION.json").write_text("{}")
        else:
            calls.append(argv)
            assert main(argv[3:]) == 0

    pilot.update(
        STAGE_ROOT=tmp_path,
        MERGED_DIR=merged,
        afv_path=tmp_path / "unused.afv",
        fibres_geometry_path=None,
        run_cmd=run,
    )
    return calls


def test_colab_cold_start_partial_resume_and_completed_export_identity(pilot, tmp_path):
    calls = prepare_spiral(pilot, tmp_path)
    stage(7, pilot)
    assert (pilot["k0"], pilot["k1"]) == (-3, 3)
    assert "--resume" not in calls[0]
    assert calls[0][calls[0].index("--slab") + 1] == "16"
    receipt = pilot["SPIRAL_OUT"] / "SPIRAL.json"
    receipt.unlink()
    stage(7, pilot)
    assert "--resume" in calls[1]
    digest = file_sha(receipt)
    stage(7, pilot)
    assert len(calls) == 2 and file_sha(receipt) == digest
    (pilot["extracted_dirs"][0] / "mask.tif").write_bytes(b"broken")
    with pytest.raises(ValueError, match="mask.tif"):
        stage(7, pilot)
    pilot.update(TURN_MIN="2", TURN_MAX="2")
    stage(7, pilot)
    assert "--resume" not in calls[-1]
    assert pilot["SPIRAL_OUT"] != receipt.parent


def test_colab_native_export_and_resume(pilot, tmp_path, monkeypatch, flatboi_app):  # noqa: F811
    """Render one real turn bundle against a local CT fixture with the pinned SLIM runtime."""
    prepare_spiral(pilot, tmp_path)
    pilot.update(TURN_MIN="3", TURN_MAX="3")
    stage(7, pilot)
    z, y, x = np.indices((20, 64, 64))
    ct = write_ct(tmp_path / "ct.zarr", (x + 2 * y + 3 * z).astype(np.uint8), spacing=(4.0,) * 3)
    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", flatboi_app)
    pilot.update(ct_source=str(ct), ct_voxel_um=4.0, RUN_EXPORT_SHEETS=True)
    for _ in range(2):
        stage(7, pilot)
        stage(9, pilot)
        assert set(pilot["rendered_levels"]) == {"turn_3"}
        assert list((pilot["EXPORTS_DIR"] / "turn_3").rglob("tifxyz/x.tif"))


def test_colab_refuses_reuse_after_tile_change(pilot, tmp_path):
    from test_scroll import plan_two_biased_tiles

    plan, tiles = plan_two_biased_tiles(tmp_path)
    pilot.update(STAGE_ROOT=tmp_path, PLAN_DIR=plan)

    def merge(argv):
        assert main([*argv[3:], "--workers", "1"]) == 0

    pilot["run_cmd"] = merge
    stage(6, pilot)
    stage(6, pilot)
    checkpoint = plan / "tiles" / tiles[0]["id"] / "field" / "CHECKPOINT.json"
    checkpoint.write_bytes(checkpoint.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed since merging"):
        stage(6, pilot)


def test_colab_linked_afv_uses_embedded_registration(pilot, tmp_path, local_scan):
    afv = tmp_path / "input.afv"
    make_afv(afv, local_scan, embed=True)
    sha = file_sha(afv)
    stage(
        1,
        pilot,
        FIBER_INPUT="Community fibers · Other URL",
        AFV_CREATOR="Researcher",
        PUBLIC_AFV_SHA256=sha,
        PUBLIC_AFV_URL="https://example.org/test.afv",
        MODE="Custom ROI",
        ROI_ZYX="0 48 0 48 0 48",
    )
    cached = pilot["CACHE_ROOT"] / f"{sha}.afv"
    cached.write_bytes(afv.read_bytes())
    stage(3, pilot)
    assert pilot["afv_path"] == cached
    assert pilot["plan_inputs"]["afv_sha256"] == sha
    assert pilot["credits"]["fibers"] == "Community · Researcher (as entered)"


def test_raw_provider_requires_exact_ct_before_download(pilot, local_scan):
    stage(
        1,
        pilot,
        SCAN="20250521140913",
        FIBER_INPUT=pilot["dataset_label"](
            "20250521140913", pilot["FIBER_CATALOG"]["20250521140913"]["pscamillo"]
        ),
    )
    with pytest.raises(ValueError, match="registered CT volume"):
        stage(3, pilot)


def test_colab_pinned_provider_download_and_registration(pilot, monkeypatch, tmp_path, local_scan):
    from io import BytesIO
    from urllib import request
    import sqlite3
    import winding_field.io as io

    stage(
        1,
        pilot,
        SCAN="20250521140913",
        FIBER_INPUT=pilot["dataset_label"](
            "20250521140913", pilot["FIBER_CATALOG"]["20250521140913"]["pscamillo"]
        ),
        MODE="Custom ROI",
        ROI_ZYX="0 48 0 48 0 48",
    )
    preset = pilot["preset"]
    ct = "s3://vesuvius-challenge-open-data/PHerc0483A/volumes/" + preset["volume"]
    monkeypatch.setattr(
        io, "resolve_source", lambda **kw: dict(source=ct, scan=kw["scan"], voxel_um=9.0)
    )
    reader = io.Volume
    monkeypatch.setattr(io, "Volume", lambda source, **kw: reader(str(local_scan[0]), **kw))
    afv = tmp_path / "raw.afv"
    make_afv(afv, local_scan)
    with sqlite3.connect(afv) as db:
        root = json.loads(db.execute("SELECT value FROM metadata WHERE key='root'").fetchone()[0])
        root.update(
            vc_open_data_source_original_resolution=9.0,
            vc_open_data_source_coordinate_scale_factor=1,
            vc_open_data_source_coordinate_level=0,
            coordinate_base_shape_zyx=list(local_scan[1]),
        )
        db.execute("UPDATE metadata SET value=? WHERE key='root'", (json.dumps(root),))
        db.execute("UPDATE metadata SET value='{}' WHERE key='frame'")
    preset.update(bytes=afv.stat().st_size, sha256=file_sha(afv))

    def download(req, timeout):
        assert req.full_url == preset["url"]
        response = BytesIO(afv.read_bytes())
        response.status = 200
        return response

    monkeypatch.setattr(request, "urlopen", download)
    stage(3, pilot)
    assert pilot["nblocks"] == 1
    assert pilot["afv_sha"] == preset["sha256"]
    assert "Paulo Sergio Camillo" in pilot["credits"]["fibers"]
    assert pilot["afv_path"].parent != pilot["AFV_CACHE"]


def test_colab_does_not_start_fine_without_observed_coarse_nodes(
    pilot, surface_bundle, monkeypatch
):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    params, _ = surface_bundle
    stage(1, pilot, **params)
    stage(3, pilot)
    with pytest.raises(ValueError, match="No observed coarse nodes"):
        stage(4, pilot)
    assert not (pilot["STAGE_ROOT"] / "plan").exists()
