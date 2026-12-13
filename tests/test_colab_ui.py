"""Exercise the notebook presentation without a GPU, Drive or network."""

import json
import shlex
import subprocess
import sys
from types import ModuleType

import pytest

from colab_cells import NOTEBOOK, stage


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scope = {}
    stage(1, scope, USE_DRIVE=False)
    return scope


def test_colab_html_and_command_log(notebook, monkeypatch):
    outputs = []
    display = ModuleType("IPython.display")
    display.HTML = str
    display.display = outputs.append
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    notebook["IN_COLAB"] = True
    value = "<img src=x> & folder"
    result = notebook["run_cmd"]([sys.executable, "-c", "print('<script>')"])
    assert result.stdout.strip() == "<script>"
    notebook["print_summary"](3, "CT region", [("File", value)])
    card, log = outputs
    assert "&lt;img src=x&gt; &amp; folder" in card
    assert "<img" not in card
    assert "<details>" in log and "&lt;script&gt;" in log and "<script>" not in log
    notebook["print_summary"](4, "Tile plan", [])
    assert len(outputs) == 3


def test_command_failure_shows_diagnostics(notebook, capsys):
    notebook["IN_COLAB"] = True
    with pytest.raises(subprocess.CalledProcessError) as exc:
        notebook["run_cmd"]([sys.executable, "-c", "print('bad input'); exit(1)"])
    assert "bad input" in capsys.readouterr().out
    assert exc.value.output.strip() == "bad input"


def test_export_off_shows_copyable_command(notebook, tmp_path, capsys):
    notebook.update(
        SPIRAL_WORK=tmp_path / "a b",
        SPIRAL_OUT=tmp_path / "results",
        extracted_dirs=[tmp_path / f"turn {i}" for i in range(3)],
        ct_source="scan with spaces",
        ct_voxel_um=8.64,
        turn_id="pilot",
        run_cmd=lambda *args: pytest.fail("Export must stay off by default"),
    )
    stage(9, notebook)
    out = capsys.readouterr().out
    cmd = shlex.split(out.split("Shell command", 1)[1])
    assert cmd == notebook["sample_cmd"]
    assert cmd[cmd.index("--mesh-bundle") + 1] == str(tmp_path / "turn 1")


def test_optional_section_is_closed_and_matches_defaults(notebook):
    nb = json.loads(NOTEBOOK.read_text())
    cells = {c["id"]: c for c in nb["cells"]}
    assert nb["metadata"]["colab"]["collapsed_sections"] == [
        cells["optional-settings"]["metadata"]["id"]
    ]
    assert cells["optional-settings"]["source"][0].startswith("### Optional settings")
    assert cells["check-settings"]["source"][0].startswith("### Check settings")

    def controls(key):
        return [s.split()[0] for s in cells[key]["source"] if "# @param" in s]

    assert controls("cell-02") == []
    optional = controls("run-options")
    assert len(set(optional)) == 24
    initial = {}
    stage(1, initial)
    stage(1, notebook, skip_options=True)
    assert {k: notebook[k] for k in optional} == {k: initial[k] for k in optional}


@pytest.mark.parametrize(
    "mode,roi,expected",
    [
        ("pilot_slab", "", "Pilot"),
        ("full_scroll", "", "Full scroll"),
        ("custom_roi", "0 48, 8 56, 16 64", "Z [0, 48) · Y [8, 56) · X [16, 64)"),
    ],
)
def test_minimal_setup_resets_previous_options(notebook, mode, roi, expected):
    stage(1, notebook, AFV_SOURCE="infer", RUN_EXPORT_SHEETS=True, USE_DRIVE=False)
    stage(1, notebook, skip_options=True, MODE=mode, ROI_ZYX=roi)
    assert expected in notebook["region_label"]
    assert notebook["fibre_source"] == "public" and notebook["SURFACE_SOURCE"] == "infer"
    assert not notebook["RUN_EXPORT_SHEETS"]
    assert notebook["RUN_BASE"].name == mode


@pytest.mark.parametrize("roi", ["", "0 16", "-1 9 1 9 1 9", "16 0 0 32 0 32", "0 7 0 10 0 10"])
def test_invalid_custom_roi_stops_at_setup(notebook, roi):
    with pytest.raises(ValueError, match="ROI"):
        stage(1, notebook, skip_options=True, MODE="custom_roi", ROI_ZYX=roi)


def test_scan_catalog_and_community_coverage(notebook):
    catalog = notebook["SCAN_CATALOG"]
    presets = notebook["FIBER_CATALOG"]
    assert len(catalog) == 74 and len(presets) == 27
    assert notebook["SCAN_ID"] == "20250521115057"
    assert {catalog[k][0] for k in presets if "praveenperera" in presets[k]} == set(
        notebook["META_SHA"]
    )
    for scan, (scroll, pitch) in catalog.items():
        stage(1, notebook, SCAN=scan, AFV_SOURCE="custom", CUSTOM_AFV_PATH="my.afv")
        assert notebook["RUN_BASE"].parts[-3:] == (scroll, scan, "pilot_slab")
        assert notebook["scan_pitch"] == pitch
        for provider, item in presets.get(scan, {}).items():
            stage(1, notebook, SCAN=scan, skip_options=True, AFV_PROVIDER=provider)
            assert notebook["fiber_label"].startswith(item["label"])
            assert item["bytes"] > 0
            if "volume" in item:
                assert item["volume"].startswith(scan + "-")
                assert len(item["sha256"]) == 64
                assert item["url"].startswith("https://")
    stage(1, notebook, SCAN="20250521140913", AFV_PROVIDER="pscamillo")
    assert "Paulo Sergio Camillo" in notebook["fiber_label"]
    with pytest.raises(ValueError, match="registered scan"):
        stage(1, notebook, AFV_PROVIDER="pscamillo")


def test_simple_view_filters_providers_and_ignores_hidden_roi(notebook):
    pytest.importorskip("ipywidgets")
    panel, selection, _ = notebook["make_picker"]()
    scan_box, mode_box, roi_box, fibers, surfaces = panel.children
    scan, mode, roi = [box.children[1] for box in (scan_box, mode_box, roi_box)]
    assert all("AFV" not in label and "Qual" not in label for label, _ in scan.options)
    assert len(scan.options) == 75
    assert roi_box.layout.display == "none"
    mode.value = "custom_roi"
    roi.value = "0 12 0 12 0 12"
    assert roi_box.layout.display == "flex" and selection()["ROI_ZYX"] == roi.value
    mode.value = "full_scroll"
    assert roi_box.layout.display == "none" and not selection()["ROI_ZYX"]
    provider = fibers.children[2].children[0]
    scan.value = "20250521140913"
    assert "Praveen Perera" in provider.options[0][0]
    assert "Paulo Sergio Camillo" in provider.options[1][0]
    provider.value = "pscamillo"
    assert selection()["AFV_PROVIDER"] == "pscamillo"
    for f in ("public", "upload", "drive", "infer"):
        fibers.children[1].value = f
        for s in ("public", "upload", "drive", "infer"):
            surfaces.children[1].value = s
            state = selection()
            assert (state["AFV_SOURCE"], state["SURFACE_SOURCE"]) == (f, s)
            assert state["SCAN"] == "20250521140913"
            for box in (fibers, surfaces):
                assert sum(c.layout.display != "none" for c in box.children[2:]) == 1
    scan.value = "20261202110721"
    assert selection()["AFV_SOURCE"] == selection()["SURFACE_SOURCE"] == "infer"
    assert provider.value == "other" and len(provider.options) == 1
    scan.value = "20250521115057"
    assert provider.value == "praveenperera"


def test_imported_inputs_and_contributor_labels(notebook):
    opts = dict(
        AFV_SOURCE="public", AFV_PROVIDER="other", PUBLIC_AFV_URL="https://example.org/x.afv"
    )
    with pytest.raises(ValueError, match="PUBLIC_AFV_SHA256"):
        stage(1, notebook, **opts)
    opts.update(PUBLIC_AFV_SHA256="a" * 64)
    with pytest.raises(ValueError, match="contributor"):
        stage(1, notebook, **opts)
    opts.update(
        AFV_CREATOR="A",
        SURFACE_SOURCE="public",
        PUBLIC_SURFACE_URL="https://example.org/manifest.json",
    )
    with pytest.raises(ValueError, match="contributor"):
        stage(1, notebook, **opts)
    stage(1, notebook, **opts, SURFACE_CREATOR="B")
    assert "A (as entered)" in notebook["fiber_label"]
    assert "B (as entered)" in notebook["surface_label"]


def test_surface_archive_and_drive_scope(notebook, tmp_path):
    from zipfile import ZipFile

    archive = tmp_path / "tiles.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("bundle/winding_tiles.json", "{}")
        z.writestr("bundle/tiles/0.npz", b"tile")
    path = notebook["unpack_tiles"](archive)
    assert (path.parent / "tiles/0.npz").read_bytes() == b"tile"
    notebook["DRIVE_ROOT"] = path.parent
    assert notebook["drive_path"](str(path)) == path
    with pytest.raises(ValueError, match="inside Google Drive"):
        notebook["drive_path"](str(archive))
    with ZipFile(archive, "w") as z:
        z.writestr("../x.npz", b"escape")
    with pytest.raises(ValueError, match="relative"):
        notebook["unpack_tiles"](archive)
    assert not (tmp_path / "x.npz").exists()


@pytest.mark.parametrize(
    "scan,source,z0,z1",
    [
        ("20250521115057", "qual_1mm", 1490, 11486),
        ("20250821151825", "qual_3mm", 9425, 11985),
    ],
)
def test_partial_preset_bounds(notebook, scan, source, z0, z1):
    opts = dict(SCAN=scan, AFV_PROVIDER=source)
    with pytest.raises(ValueError, match="covers only"):
        stage(1, notebook, MODE="full_scroll", **opts)
    with pytest.raises(ValueError, match="covers only"):
        stage(1, notebook, MODE="custom_roi", ROI_ZYX=f"{z0 - 1} {z1} 0 16 0 16", **opts)
    stage(1, notebook, MODE="custom_roi", ROI_ZYX=f"{z0} {z1} 0 16 0 16", **opts)
    assert "Qual" in notebook["fiber_label"]


def test_colab_picker_snapshot_and_uploads(monkeypatch, tmp_path):
    pytest.importorskip("ipywidgets")
    from pathlib import Path
    from zipfile import ZipFile
    from IPython import display

    monkeypatch.chdir(tmp_path)
    colab = ModuleType("google.colab")
    google = ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(display, "display", lambda *_: None)
    uploads = []

    def upload(target_dir):
        file = Path(target_dir) / ("test.zip" if uploads else "test.afv")
        if uploads:
            with ZipFile(file, "w") as zipfile:
                zipfile.writestr("winding_tiles.json", "{}")
        else:
            file.write_bytes(b"input")
        uploads.append(file)
        return {str(file): b""}

    colab.files = ModuleType("files")
    colab.files.upload = upload
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]}
    scope = {}
    exec(cells["cell-02"], scope)
    scope["USE_DRIVE"] = False
    panel = scope["panel"]
    fiber, surface = panel.children[-2:]
    fiber.children[1].value = "upload"
    surface.children[1].value = "upload"
    exec(cells["run-check"], scope)
    assert scope["CUSTOM_AFV_PATH"] == str(uploads[0])
    assert Path(scope["CUSTOM_SURFACE_PATH"]).name == "winding_tiles.json"
    exec(cells["run-check"], scope)
    assert len(uploads) == 2
    scope["DRIVE_ROOT"] = tmp_path
    scope["mount_drive"] = lambda: None
    drive_file = tmp_path / "my.afv"
    drive_file.touch()
    fiber.children[1].value = "drive"
    browse, listing, path, _ = fiber.children[4].children
    browse.click()
    dropdown, choose = listing.children
    dropdown.value = str(drive_file)
    choose.click()
    assert path.value == str(drive_file)
    assert scope["FIBER_INPUT"] == "upload"
    exec(cells["run-check"], scope)
    assert scope["FIBER_INPUT"] == "drive" and scope["CUSTOM_AFV_PATH"] == str(drive_file)
    assert scope["SURFACE_INPUT"] == "upload"


@pytest.mark.parametrize("scan", ["20261202110721", "20260319102732", "20260319130212"])
def test_alternate_scans_never_reuse_registered_fibres(notebook, scan):
    with pytest.raises(ValueError, match="registered scan"):
        stage(1, notebook, SCAN=scan, AFV_SOURCE="public")
    if scan == "20261202110721":
        stage(1, notebook, SCAN=scan, skip_options=True, AFV_SOURCE="infer")
        assert (notebook["SCROLL"], notebook["fibre_source"]) == ("PHerc0125", "infer")
    else:
        with pytest.raises(ValueError, match="Qual V2"):
            stage(1, notebook, SCAN=scan, AFV_SOURCE="infer")


def test_invalid_scan_selection(notebook):
    with pytest.raises(ValueError, match="14-digit"):
        stage(1, notebook, SCAN="PHerc0175A")
    with pytest.raises(ValueError, match="does not match"):
        stage(1, notebook, SCAN="20250521115057 · PHerc0125")


def test_new_catalog_scan_id(notebook, monkeypatch):
    import gzip
    from io import BytesIO
    from urllib import request

    scan = "20260102030405"
    volume = {"properties": {"pixel_size_um": 8.64}, "data": [{"type": "ome-zarr"}]}
    samples = {"PHerc0175B": {"volumes": {scan: volume}}}

    def fetch(*args, **kwargs):
        response = BytesIO(gzip.compress(json.dumps({"samples": samples}).encode()))
        response.headers = {"Content-Encoding": "gzip"}
        return response

    monkeypatch.setattr(request, "urlopen", fetch)
    stage(1, notebook, SCAN=scan, skip_options=True, AFV_SOURCE="infer")
    assert notebook["RUN_BASE"].parts[-3:] == ("PHerc0175B", scan, "pilot_slab")
    assert notebook["fibre_source"] == "infer"
    samples["PHerc0175A"] = samples["PHerc0175B"]
    with pytest.raises(ValueError, match="unique"):
        stage(1, notebook, SCAN=scan)
