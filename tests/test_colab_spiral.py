"""Exercise the actual Colab cells, including CLI extraction and native export."""

import json
from pathlib import Path

import numpy as np
import pytest

from ct_fixture import write_ct
from test_native_slim import flatboi_app  # noqa: F401
from test_spiral_grid import recipe
from winding_field.cli import main
from winding_field.util import file_sha

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/scroll_winding_surface_to_spiral.ipynb"


def stage(number, scope, **params):
    cell = json.loads(NOTEBOOK.read_text())["cells"][2 * number]
    source = "".join(cell["source"])
    # Override only form defaults, leaving validation and the cell body intact.
    for name, value in params.items():
        (line,) = (line for line in source.splitlines() if line.startswith(name + " = "))
        assert "# @param" in line
        source = source.replace(line, f"{name} = {value!r}")
    exec(compile(source, f"{NOTEBOOK}:stage-{number}", "exec"), scope)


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
    stage(1, pilot, USE_DRIVE=False, SCROLL=scroll)
    assert pilot["SCAN_ID"] == scan
    assert len(pilot["AFV_SCANS"]) == 20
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
