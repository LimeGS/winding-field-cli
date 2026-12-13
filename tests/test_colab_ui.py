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

    assert controls("cell-02") == ["SCAN", "MODE", "ROI_ZYX"]
    optional = controls("run-options")
    assert len(set(optional)) == 30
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


def test_scan_options_identify_scroll_and_fibres(notebook):
    nb = json.loads(NOTEBOOK.read_text())
    line = next(s for s in nb["cells"][2]["source"] if s.startswith("SCAN = "))
    labels, _ = json.JSONDecoder().raw_decode(line.split("# @param ")[1])
    catalog = notebook["SCAN_CATALOG"]
    assert len(labels) == len(catalog) == 23
    assert {label.split(" · ")[0] for label in labels} == set(catalog)
    assert notebook["SCAN"] in labels
    assert notebook["SCAN_ID"] == "20250521115057"
    assert {scroll for scroll, _, public in catalog.values() if public} == set(notebook["META_SHA"])
    assert len(notebook["META_SHA"]) == 20
    for label in labels:
        scan, scroll, pitch, route = label.split(" · ")
        if route == "Custom AFV":
            with pytest.raises(ValueError, match="CUSTOM_AFV_PATH"):
                stage(1, notebook, SCAN=label, skip_options=True)
            stage(1, notebook, SCAN=label, AFV_SOURCE="custom", CUSTOM_AFV_PATH="my.afv")
        else:
            stage(1, notebook, SCAN=label, skip_options=True)
        assert notebook["RUN_BASE"].parts[-3:] == (scroll, scan, "pilot_slab")
        assert notebook["scan_pitch"] == float(pitch.split()[0])
        assert (
            notebook["fibre_source"]
            == {"Public AFV": "public", "Qual V2": "infer", "Custom AFV": "custom"}[route]
        )


@pytest.mark.parametrize("scan", ["20261202110721", "20260319102732", "20260319130212"])
def test_alternate_scans_never_reuse_registered_fibres(notebook, scan):
    with pytest.raises(ValueError, match="registered scan"):
        stage(1, notebook, SCAN=scan, AFV_SOURCE="public")
    if scan == "20261202110721":
        stage(1, notebook, SCAN=scan, skip_options=True)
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
    stage(1, notebook, SCAN=scan, skip_options=True)
    assert notebook["RUN_BASE"].parts[-3:] == ("PHerc0175B", scan, "pilot_slab")
    assert notebook["fibre_source"] == "infer"
    samples["PHerc0175A"] = samples["PHerc0175B"]
    with pytest.raises(ValueError, match="unique"):
        stage(1, notebook, SCAN=scan)
