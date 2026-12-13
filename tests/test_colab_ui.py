"""Exercise the notebook presentation without a GPU, Drive or network."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/scroll_winding_surface_to_spiral.ipynb"


def cell(stage):
    return "".join(json.loads(NOTEBOOK.read_text())["cells"][2 * stage]["source"])


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scope = {}
    exec(cell(1).replace("USE_DRIVE = True", "USE_DRIVE = False"), scope)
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
    exec(cell(9), notebook)
    out = capsys.readouterr().out
    cmd = shlex.split(out.split("Shell command", 1)[1])
    assert cmd == notebook["sample_cmd"]
    assert cmd[cmd.index("--mesh-bundle") + 1] == str(tmp_path / "turn 1")
