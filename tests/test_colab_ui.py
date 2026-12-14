"""Exercise the notebook presentation without a GPU, Drive or network."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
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


def form_choices(name):
    cell = next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "cell-02")
    line = next(s for s in cell["source"] if s.startswith(name + " = "))
    value, metadata = line.split("# @param ")
    options, _ = json.JSONDecoder().raw_decode(metadata)
    assert json.loads(value.split(" = ")[1]) in options
    return options


def test_native_setup_is_visible_without_execution():
    nb = json.loads(NOTEBOOK.read_text())
    cells = {c["id"]: c for c in nb["cells"]}
    assert nb["metadata"]["colab"]["collapsed_sections"] == ["input-files", "optional-settings"]
    assert cells["input-files"]["source"][0].startswith("### Files and links")
    assert cells["optional-settings"]["source"][0].startswith("### Optional settings")
    assert cells["check-settings"]["source"][0].startswith("### Check settings")
    assert nb["cells"][2]["id"] == "cell-02"
    assert "Run all" in "".join(cells["cell-01"]["source"])
    controls = {}
    for cell in nb["cells"]:
        params = [s.split(" = ")[0] for s in cell["source"] if "# @param" in s]
        if params:
            assert cell["metadata"]["cellView"] == "form"
            assert all(name.isidentifier() for name in params)
            controls[cell["id"]] = params
    assert list(controls) == ["cell-02", "file-options", "run-options"]
    assert controls["cell-02"] == [
        "SCAN",
        "MODE",
        "ROI_ZYX",
        "FIBER_INPUT",
        "SURFACE_INPUT",
        "SOLVE_TO",
    ]
    assert form_choices("SOLVE_TO") == ["Coarse then fine", "Coarse only"]
    assert form_choices("MODE") == ["Pilot slab", "Full scroll", "Custom ROI"]
    assert form_choices("SURFACE_INPUT") == [
        "Community predictions",
        "Custom upload",
        "Google Drive",
        "Infer",
    ]
    assert "ipywidgets" not in NOTEBOOK.read_text()


@pytest.mark.parametrize("minor", [11, 12, 13, 14])
def test_colab_uses_default_runtime(colab, monkeypatch, minor):
    nb = json.loads(NOTEBOOK.read_text())
    assert nb["metadata"]["accelerator"] == "GPU"
    assert "runtime_version" not in nb["metadata"]["colab"].get("runtime_attributes", {})
    monkeypatch.setattr(sys, "version_info", (3, minor, 0))
    scope = {}
    stage(1, scope, USE_DRIVE=False)
    assert (
        scope["EXPECTED_CORE"]
        == json.loads((NOTEBOOK.parents[1] / "provenance/core.json").read_text())["revision"]
    )


@pytest.mark.parametrize("minor", [10, 15])
def test_colab_rejects_unsupported_python_before_drive(colab, monkeypatch, minor):
    mounts = []
    colab.drive.mount = lambda *a, **kw: mounts.append(a)
    monkeypatch.setattr(sys, "version_info", (3, minor, 0))
    monkeypatch.setattr(sys, "version", f"3.{minor}.0 (test)")
    with pytest.raises(RuntimeError) as error:
        stage(1, {}, USE_DRIVE=True)
    message = str(error.value)
    assert f"3.{minor}.0" in message and "3.11 through 3.14" in message
    assert "Save" in message and "Run all" in message
    assert not mounts


def test_colab_cache_is_local_to_commands(colab, monkeypatch):
    name = "WINDING_FLATBOI_CACHE"
    monkeypatch.delenv(name, raising=False)
    scope = {}
    stage(1, scope, USE_DRIVE=False)
    command = [sys.executable, "-c", f"import os; print(os.environ[{name!r}])"]
    assert scope["run_cmd"](command).stdout.strip() == "/content/flatboi"
    assert name not in os.environ
    monkeypatch.setenv(name, "/custom/cache")
    assert scope["run_cmd"](command).stdout.strip() == "/custom/cache"


def test_manual_setup_matches_form_defaults(notebook):
    cells = {c["id"]: c for c in json.loads(NOTEBOOK.read_text())["cells"]}
    controls = {
        key: [s.split(" = ")[0] for s in cells[key]["source"] if "# @param" in s]
        for key in ("file-options", "run-options")
    }
    optional = controls["file-options"] + controls["run-options"]
    assert len(set(optional)) == len(optional) == 35
    stage(1, notebook, skip_options=True)
    initial = {}
    stage(1, initial)
    assert {k: notebook[k] for k in optional} == {k: initial[k] for k in optional}


def test_native_menus_cover_exact_scans_and_datasets(notebook, tmp_path):
    catalog = notebook["SCAN_CATALOG"]
    presets = notebook["FIBER_CATALOG"]
    assert len(catalog) == 74 and len(presets) == 27
    assert notebook["SCAN_ID"] == "20250521115057"
    assert {catalog[k][0] for k in presets if "praveenperera" in presets[k]} == set(
        notebook["META_SHA"]
    )
    assert notebook["fiber_label"].startswith("Praveen Perera")
    scans = form_choices("SCAN")
    assert scans == [f"{sid} · {scroll} · {pitch:g} µm" for sid, (scroll, pitch) in catalog.items()]
    choices = form_choices("FIBER_INPUT")
    assert choices[:5] == [
        "Community fibers · Match scan",
        "Custom upload",
        "Google Drive",
        "Infer",
        "Community fibers · Other URL",
    ]
    assert len(set(choices[5:])) == 37
    custom = tmp_path / "my.afv"
    custom.touch()
    named = []
    for scan in scans:
        sid = scan.split(" · ")[0]
        scroll, pitch = catalog[sid]
        stage(1, notebook, SCAN=scan, FIBER_INPUT="Custom upload", CUSTOM_AFV_PATH=str(custom))
        assert notebook["RUN_BASE"].parts[-3:] == (scroll, sid, "pilot_slab")
        assert notebook["scan_pitch"] == pitch
        if sid in presets:
            stage(1, notebook, SCAN=scan, MODE="Full scroll")
            assert "z" not in notebook["preset"]
            assert notebook["AFV_PROVIDER"] == next(iter(presets[sid]))
        for provider, item in presets.get(sid, {}).items():
            label = notebook["dataset_label"](sid, item)
            named.append(label)
            assert item["label"].split(" · ")[0] in label and "GiB" in label and sid in label
            stage(1, notebook, SCAN=scan, FIBER_INPUT=label, skip_options=True)
            assert notebook["AFV_PROVIDER"] == provider and notebook["fiber_label"].startswith(
                item["label"]
            )
            assert item["bytes"] > 0
            if "volume" in item:
                assert item["volume"].startswith(sid + "-")
                assert len(item["sha256"]) == 64
                assert item["url"].startswith("https://")
    assert choices[5:] == named
    with pytest.raises(ValueError, match="registered scan"):
        stage(1, notebook, FIBER_INPUT=next(opt for opt in named if "Paulo Sergio Camillo" in opt))


@pytest.mark.parametrize(
    "mode,roi,expected",
    [
        ("Pilot slab", "stale", "Pilot"),
        ("Full scroll", "1 2", "Full scroll"),
        ("Custom ROI", "0 48, 8 56, 16 64", "Z [0, 48) · Y [8, 56) · X [16, 64)"),
    ],
)
def test_minimal_setup_resets_previous_options(notebook, mode, roi, expected):
    stage(1, notebook, FIBER_INPUT="Infer", RUN_EXPORT_SHEETS=True, USE_DRIVE=False)
    stage(1, notebook, skip_options=True, MODE=mode, ROI_ZYX=roi)
    assert expected in notebook["region_label"]
    assert notebook["fibre_source"] == "public" and notebook["SURFACE_SOURCE"] == "infer"
    assert not notebook["RUN_EXPORT_SHEETS"]
    assert notebook["RUN_BASE"].name == mode.lower().replace(" ", "_")
    if mode != "Custom ROI":
        assert notebook["requested_roi"] is None and not notebook["ROI_ZYX"]


@pytest.mark.parametrize("roi", ["", "0 16", "-1 9 1 9 1 9", "16 0 0 32 0 32", "0 7 0 10 0 10"])
def test_invalid_custom_roi_stops_at_setup(notebook, roi):
    with pytest.raises(ValueError, match="ROI"):
        stage(1, notebook, skip_options=True, MODE="Custom ROI", ROI_ZYX=roi)


def test_imported_inputs_and_contributor_labels(notebook):
    opts = dict(
        FIBER_INPUT="Community fibers · Other URL", PUBLIC_AFV_URL="https://example.org/x.afv"
    )
    with pytest.raises(ValueError, match="PUBLIC_AFV_SHA256"):
        stage(1, notebook, **opts)
    opts.update(PUBLIC_AFV_SHA256="a" * 64)
    with pytest.raises(ValueError, match="contributor"):
        stage(1, notebook, **opts)
    opts.update(
        AFV_CREATOR="A",
        SURFACE_INPUT="Community predictions",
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
    assert notebook["unpack_tiles"](archive) == path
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
    opts = dict(
        SCAN=scan,
        FIBER_INPUT=notebook["dataset_label"](scan, notebook["FIBER_CATALOG"][scan][source]),
    )
    with pytest.raises(ValueError, match="covers only"):
        stage(1, notebook, MODE="Full scroll", **opts)
    with pytest.raises(ValueError, match="covers only"):
        stage(1, notebook, MODE="Custom ROI", ROI_ZYX=f"{z0 - 1} {z1} 0 16 0 16", **opts)
    stage(1, notebook, MODE="Custom ROI", ROI_ZYX=f"{z0} {z1} 0 16 0 16", **opts)
    assert "Qual" in notebook["fiber_label"]


@pytest.fixture
def colab(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    colab = ModuleType("google.colab")
    google = ModuleType("google")
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    display = ModuleType("IPython.display")
    display.HTML = str
    display.display = lambda *_: None
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    colab.drive = ModuleType("drive")
    colab.drive.mount = lambda *args, **kwargs: None
    return colab


def test_colab_uploads_wait_and_reuse_paths(colab):
    from zipfile import ZipFile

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
    scope = {}
    stage(1, scope, USE_DRIVE=False, FIBER_INPUT="Custom upload", SURFACE_INPUT="Custom upload")
    assert scope["CUSTOM_AFV_PATH"] == str(uploads[0])
    assert Path(scope["CUSTOM_SURFACE_PATH"]).name == "winding_tiles.json"
    check = next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "run-check")
    exec("".join(check["source"]), scope)
    assert len(uploads) == 2
    assert scope["SURFACE_SOURCE"] == "custom" and scope["surface_route"] == "upload"


def test_drive_dialog_waits_for_choice_and_can_cancel(colab, tmp_path):
    drive = tmp_path / "Drive"
    drive.mkdir()
    item = drive / "files.afv"
    item.touch()
    scope = {}
    stage(1, scope, USE_DRIVE=False)
    scope["DRIVE_ROOT"] = drive
    colab.output = ModuleType("output")
    colab.output.eval_js = lambda _: 0
    assert scope["local_input"]("drive", "", 0) == str(item)
    colab.output.eval_js = lambda _: -1
    with pytest.raises(ValueError, match="canceled"):
        scope["local_input"]("drive", "", 0)


@pytest.mark.parametrize(
    "fiber", ["Community fibers · Match scan", "Custom upload", "Google Drive", "Infer"]
)
@pytest.mark.parametrize(
    "surface", ["Community predictions", "Custom upload", "Google Drive", "Infer"]
)
def test_run_all_uses_prefilled_inputs_without_waiting(
    colab, tmp_path, monkeypatch, fiber, surface
):
    # No widgets or file dialogs are available. Run the saved form cells in order.
    root = tmp_path / "drive"
    (root / "MyDrive").mkdir(parents=True)
    mounts = []
    colab.drive.mount = lambda path, **kw: mounts.append(path)
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        if path.is_relative_to("/content/drive"):
            path = root / path.relative_to("/content/drive")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    afv = root / "MyDrive" / "data.afv"
    manifest = root / "MyDrive" / "winding_tiles.json"
    afv.touch()
    manifest.write_text("{}")
    scope = {}
    stage(
        1,
        scope,
        SCAN="20250521140913",
        MODE="Custom ROI",
        ROI_ZYX="0 32 0 32 0 32",
        FIBER_INPUT=fiber,
        SURFACE_INPUT=surface,
        CUSTOM_AFV_PATH="MyDrive/data.afv" if fiber == "Google Drive" else str(afv),
        CUSTOM_SURFACE_PATH=str(manifest),
        SURFACE_CREATOR="Example",
        PUBLIC_SURFACE_URL="https://example.org/winding_tiles.json",
        USE_DRIVE=False,
        RUN_EXPORT_SHEETS=True,
        TURN_MIN="1",
        TURN_MAX="3",
        PILOT_EXTRACT_PLANES=12,
    )
    assert bool(mounts) == ("Google Drive" in (fiber, surface))
    assert (scope["FIBER_INPUT"], scope["SURFACE_INPUT"]) == (fiber, surface)
    assert scope["requested_roi"] == [0, 32] * 3
    assert scope["fibre_source"] == {
        "Community fibers · Match scan": "public",
        "Infer": "infer",
    }.get(fiber, "custom")
    assert scope["SURFACE_SOURCE"] == {"Community predictions": "public", "Infer": "infer"}.get(
        surface, "custom"
    )
    assert scope["CUSTOM_AFV_PATH"] == (str(afv) if scope["fibre_source"] == "custom" else "")
    assert scope["CUSTOM_SURFACE_PATH"] == (
        str(manifest) if scope["SURFACE_SOURCE"] == "custom" else ""
    )
    assert scope["RUN_EXPORT_SHEETS"] and scope["PILOT_EXTRACT_PLANES"] == 12
    assert (scope["TURN_MIN"], scope["TURN_MAX"]) == ("1", "3")


def test_export_option_from_run_all_reaches_stage_nine(notebook, tmp_path):
    stage(1, notebook, USE_DRIVE=False, RUN_EXPORT_SHEETS=True)
    commands = []

    def export(cmd):
        commands.append(cmd)
        folder = Path(cmd[cmd.index("--output") + 1])
        (folder / "turn_1").mkdir(parents=True)
        receipt = folder / "turn_1" / "LEVEL.json"
        receipt.write_text("{}")
        (folder / "SHEETS.json").write_text(
            json.dumps(
                dict(
                    status="SHEETS_READY",
                    levels=["turn_1"],
                    level_receipts={"turn_1": notebook["file_sha256"](receipt)},
                )
            )
        )

    notebook.update(
        SPIRAL_WORK=tmp_path,
        SPIRAL_OUT=tmp_path / "results",
        extracted_dirs=[tmp_path / "turn_1"],
        ct_source="test",
        ct_voxel_um=8.64,
        turn_id="test",
        run_cmd=export,
    )
    stage(9, notebook)
    assert len(commands) == 1 and "export-sheets" in commands[0]
    assert commands[0][commands[0].index("--mesh-bundle") + 1] == str(tmp_path / "results")


@pytest.mark.parametrize("scan", ["20261202110721", "20260319102732", "20260319130212"])
def test_alternate_scans_never_reuse_registered_fibres(notebook, scan):
    with pytest.raises(ValueError, match="registered scan"):
        stage(1, notebook, SCAN=scan, FIBER_INPUT="Community fibers · Match scan")
    if scan == "20261202110721":
        stage(1, notebook, SCAN=scan, skip_options=True, FIBER_INPUT="Infer")
        assert (notebook["SCROLL"], notebook["fibre_source"]) == ("PHerc0125", "infer")
    else:
        with pytest.raises(ValueError, match="Qual V2"):
            stage(1, notebook, SCAN=scan, FIBER_INPUT="Infer")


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
    stage(1, notebook, SCAN=scan, skip_options=True, FIBER_INPUT="Infer")
    assert notebook["RUN_BASE"].parts[-3:] == ("PHerc0175B", scan, "pilot_slab")
    assert notebook["fibre_source"] == "infer"
    samples["PHerc0175A"] = samples["PHerc0175B"]
    with pytest.raises(ValueError, match="unique"):
        stage(1, notebook, SCAN=scan)


def _fine_plan(notebook, tmp_path):
    """Exercise the fine planner independently of the numerical coarse solve."""
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]}
    from winding_field import scroll

    prior = {"path": str(tmp_path), "checkpoint_sha256": "prior"}
    notebook.update(COARSE_DIR=tmp_path, coarse_meta=prior)
    exec(cells["coarse-solve"].split("COARSE_DIR = None")[0], notebook)

    def read(folder):
        data = json.loads((folder / "TILES.json").read_text())
        return dict(data, coarse=prior)

    from unittest.mock import patch

    with patch.object(scroll, "_read_plan", read):
        exec(cells["cell-08"], notebook)


def test_pilot_plan_respects_drive_space(notebook, tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace

    import torch
    from winding_field import scroll

    gib = 2**30
    root = tmp_path / notebook["key"]({})
    old = root / "plan"
    old.mkdir(parents=True)
    (old / "TILES.json").write_text('{"tile_nodes":704}')
    afv = tmp_path / "test.afv"
    afv.touch()
    original = Path.stat
    monkeypatch.setattr(
        Path,
        "stat",
        lambda p, **kw: (
            SimpleNamespace(st_size=int(4.4142 * gib)) if p == afv else original(p, **kw)
        ),
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=int(215.8 * gib)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=96 * gib)
    )
    nodes = [116, 1578, 1727]

    def plan(cmd):
        memory = float(cmd[cmd.index("--gpu-memory-gib") + 1])
        core, _ = scroll.auto_tile_nodes(memory * gib, 34.56, 32)
        assert core == 256
        assert "--tile-nodes" not in cmd
        out = Path(cmd[cmd.index("--output") + 1])
        assert out == root / "disk-fit" / "plan"
        out.mkdir()
        doc = dict(
            tiles=[{"supported": True}],
            grid=dict(voxel_lo_zyx=[0] * 3, shape_zyx=nodes, ratio=4, spacing_um=34.56),
            ct=dict(source="scan"),
            surface_model="winding-surface",
            overlap_nodes=32,
            tile_nodes=core,
        )
        (out / "TILES.json").write_text(json.dumps(doc))

    monkeypatch.setattr(scroll, "plan_indexed", lambda cmd, inventory: plan(cmd))
    notebook.update(
        afv_inventory={},
        RUN_BASE=tmp_path,
        plan_inputs={},
        afv_path=afv,
        ct_source="scan",
        ct_voxel_um=8.64,
        ratio=4,
        nodes_zyx=nodes,
        bounds_zyx=[0, 461, 0, 6309, 0, 6905],
        fibres_geometry_path=None,
        surface_args=[],
        run_cmd=plan,
    )
    _fine_plan(notebook, tmp_path)
    assert notebook["tile_space"](256, 0) / gib == pytest.approx(106.73, abs=0.01)
    assert notebook["disk_budget"](96 * gib, 1000 * gib, 0) is None
    with pytest.raises(RuntimeError, match="Smaller|smaller ROI"):
        notebook["disk_budget"](96 * gib, 5 * gib, 0)
    monkeypatch.setattr(scroll, "plan_indexed", lambda *a: pytest.fail("Rebuilt a saved plan"))
    _fine_plan(notebook, tmp_path)
    assert json.loads((old / "TILES.json").read_text())["tile_nodes"] == 704


@pytest.mark.parametrize(
    "artifact", ["plan/tiles", "plan/status", "plan/LOCAL_SURFACE.json", "merged", "spiral"]
)
def test_incomplete_plan_preserves_solver_results(notebook, tmp_path, artifact):
    fitted = tmp_path / notebook["key"]({}) / "disk-fit"
    (fitted / "plan").mkdir(parents=True)
    saved = fitted / artifact
    saved.touch()
    notebook.update(RUN_BASE=tmp_path, plan_inputs={}, LOCAL_SURFACE=False)
    with pytest.raises(RuntimeError, match="Missing TILES.json"):
        _fine_plan(notebook, tmp_path)
    assert saved.exists() and not (fitted / "plan-retry-1").exists()


def test_failed_tile_reports_disk_requirement(notebook, tmp_path, capsys):
    for path, data in (
        ("status/A.json", '{"status":"FAILED"}'),
        ("logs/A.log", "disk error"),
        (
            "tiles/A/RUN.json",
            json.dumps(
                dict(
                    error="insufficient disk space",
                    plan=dict(
                        estimated_remaining_bytes=342 << 30,
                        reserve_bytes=1 << 30,
                        free_bytes=215 << 30,
                    ),
                )
            ),
        ),
    ):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data)

    def fail(cmd):
        raise subprocess.CalledProcessError(3, cmd)

    cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]}
    exec(cells["coarse-solve"].split("command_logs.clear()")[0], notebook)
    notebook.update(PLAN_DIR=tmp_path, run_cmd=fail)
    with pytest.raises(RuntimeError, match="Tile A failed"):
        stage(5, notebook)
    assert "Disk required: 343.0 GiB. Free: 215.0 GiB" in capsys.readouterr().out


def test_solver_progress_with_live_window_counts(notebook, tmp_path, monkeypatch):
    source = (NOTEBOOK.parents[1] / "tools/colab_progress.py").read_text()
    code = "".join(
        next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "coarse-solve")[
            "source"
        ]
    )
    assert (
        source[source.index("class SolverProgress:") : source.index("if __name__")].strip() in code
    )
    exec(code.split("command_logs.clear()")[0], notebook)
    clock = [0]
    notebook["monotonic"] = lambda: clock[0]
    from winding_field.scroll import tile_ranges
    import itertools

    axes = [tile_ranges(n, 256, 32) for n in [116, 1578, 1727]]
    tiles = []
    for idx, ranges in enumerate(itertools.product(*axes)):
        roi = [v for a in ranges for v in (a["nodes"][0] * 4, a["nodes"][1] * 4 + 1)]
        tiles.append(dict(id=str(idx), supported=True, roi=roi))
    tiles.append(dict(id="skip", supported=False))
    (tmp_path / "TILES.json").write_text(
        json.dumps(
            dict(
                tiles=tiles, run_args=["--winding-tile-size", "192", "--winding-tile-stride", "128"]
            )
        )
    )
    monitor = notebook["SolverProgress"](tmp_path)
    assert sum(monitor.windows.values()) == 16104
    tile = tmp_path / "tiles/0"
    work = tile / "winding-surface-source/WORK.json"
    work.parent.mkdir(parents=True)
    (tile / "RUN.json").write_text('{"status":"RUNNING","active_stage":"prepare"}')
    work.write_text(json.dumps(dict.fromkeys(range(43))))
    done, total, rows = monitor.snapshot()
    assert (done, total) == (0, 49)
    assert dict(rows)["Surface windows"] == "43 / 196 · 21.9%"
    assert "Inference left on tile" not in dict(rows)
    clock[0] = 120
    work.write_text(json.dumps(dict.fromkeys(range(49))))
    rows = dict(monitor.snapshot()[2])
    assert rows["Seconds per window"] == "20.0"
    assert rows["Inference left on tile"] == "00:49:00"
    (tmp_path / "status").mkdir()
    (tmp_path / "status/0.json").write_text('{"status":"DONE","seconds":196}')
    done, total, rows = monitor.snapshot()
    assert (done, total) == (1, 49)
    assert dict(rows)["Stage 5 left (approx.)"] == "04:25:08"
    assert "Surface windows" not in dict(rows)
    assert monitor.snapshot()[0] == 1


def test_colab_live_output_keeps_solver_result(notebook, tmp_path, monkeypatch):
    code = "".join(
        next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "coarse-solve")[
            "source"
        ]
    )
    exec(code.split("command_logs.clear()")[0], notebook)
    outputs = []
    display = ModuleType("IPython.display")
    display.display = outputs.append
    display.HTML = str
    display.clear_output = lambda wait: None
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    notebook.update(IN_COLAB=True, PLAN_DIR=tmp_path)
    (tmp_path / "TILES.json").write_text('{"tiles":[{"id":"a","supported":true}],"run_args":[]}')
    result = notebook["run_solver"](
        [sys.executable, "-c", "import time; time.sleep(0.1); print(42)"]
    )
    assert result.strip() == "42" and "<progress" in outputs[0]
    with pytest.raises(subprocess.CalledProcessError) as exc:
        notebook["run_solver"]([sys.executable, "-c", "exit(3)"])
    assert exc.value.returncode == 3


@pytest.mark.parametrize("interrupted", [False, True])
def test_local_scratch_disk_and_solver_options(notebook, tmp_path, monkeypatch, interrupted):
    import shutil
    from types import SimpleNamespace
    from winding_field import scroll
    import torch

    gib = 2**30
    root = tmp_path / notebook["key"]({})
    root.mkdir()
    afv = tmp_path / "test.afv"
    afv.touch()
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=227 * gib))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=96 * gib)
    )
    nodes = [116, 1578, 1727]

    def plan(cmd):
        assert "--run-arg=--reserve-gib=30" in cmd
        memory = float(cmd[cmd.index("--gpu-memory-gib") + 1])
        core, _ = scroll.auto_tile_nodes(memory * gib, 34.56, 32)
        assert core == 192
        out = Path(cmd[cmd.index("--output") + 1])
        out.mkdir()
        doc = dict(
            tiles=[{"id": "0", "supported": True}],
            run_args=[],
            grid=dict(voxel_lo_zyx=[0] * 3, shape_zyx=nodes, ratio=4, spacing_um=34.56),
            ct=dict(source="scan"),
            surface_model="winding-surface",
            overlap_nodes=32,
            tile_nodes=core,
        )
        (out / "TILES.json").write_text(json.dumps(doc))

    monkeypatch.setattr(scroll, "plan_indexed", lambda cmd, inventory: plan(cmd))
    notebook.update(
        afv_inventory={},
        LOCAL_SURFACE=True,
        SURFACE_BATCH="2",
        RUN_BASE=tmp_path,
        plan_inputs={},
        afv_path=afv,
        ct_source="scan",
        ct_voxel_um=8.64,
        ratio=4,
        nodes_zyx=nodes,
        bounds_zyx=[0, 461, 0, 6309, 0, 6905],
        fibres_geometry_path=None,
        surface_args=[],
        run_cmd=plan,
    )
    # Redirect only the runtime path, leaving the Drive substitute separate.
    path = tmp_path / "local"
    notebook["Path"] = lambda p: path if p == "/content/winding-field-scratch" else Path(p)
    fitted = root / "disk-fit"
    partial = fitted / "plan/fibres/.000-000-000.afv.partial"
    if interrupted:
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"unfinished split")
        (fitted / "plan-retry-1").mkdir()
        (fitted / "plan-retry-1/FIBRES.i64").write_bytes(b"partial index")
        (fitted / "plan-retry-1.ct-cache").mkdir()
    _fine_plan(notebook, tmp_path)
    expected = fitted / ("plan-retry-2" if interrupted else "plan")
    assert notebook["PLAN_DIR"] == expected
    assert notebook["STAGE_ROOT"] == fitted
    if interrupted:
        assert partial.read_bytes() == b"unfinished split"
        monkeypatch.setattr(
            scroll, "plan_indexed", lambda *a: pytest.fail("Rebuilt a completed retry")
        )
        _fine_plan(notebook, tmp_path)
        assert notebook["PLAN_DIR"] == expected
    assert notebook["tile_space"](192, 4.4142 * gib) / gib == pytest.approx(225.29, abs=0.01)

    def solver(cmd):
        assert cmd[-4:] == ["--surface-scratch", str(path), "--surface-batch", "2"]
        return SimpleNamespace(
            stdout=json.dumps(
                dict(
                    status="TILES_DONE", DONE=1, PREPARED=0, FAILED=0, STOPPED=0, jobs=1, gpus=["0"]
                )
            )
        )

    notebook["run_cmd"] = solver
    stage(5, notebook)
    plan = notebook["PLAN_DIR"]
    (plan / "LOCAL_SURFACE.json").write_text(json.dumps({"root": str(path)}))
    folder = path / "tiles/0"
    folder.mkdir(parents=True)
    (folder / "RUN.json").write_text('{"status":"RUNNING","active_stage":"prepare"}')
    monitor = notebook["SolverProgress"](plan)
    rows = dict(monitor.snapshot()[2])
    assert rows["Active tile"] == "0 · prepare"
    assert "Local disk free" in rows


def test_solver_progress_after_inference(notebook, tmp_path):
    code = "".join(
        next(c for c in json.loads(NOTEBOOK.read_text())["cells"] if c["id"] == "coarse-solve")[
            "source"
        ]
    )
    exec(code.split("command_logs.clear()")[0], notebook)
    tile = tmp_path / "tiles/0"
    (tile / "winding-surface-source").mkdir(parents=True)
    (tmp_path / "TILES.json").write_text(
        json.dumps(
            dict(
                tiles=[dict(id="0", supported=True, roi=[0, 32, 0, 56, 0, 56])],
                run_args=["--winding-tile-size", "16", "--winding-tile-stride", "8"],
            )
        )
    )
    monitor = notebook["SolverProgress"](tmp_path)
    state = tile / "RUN.json"
    state.write_text('{"status":"RUNNING","active_stage":"prepare"}')
    folder = tile / "winding-surface-source"
    (folder / "WORK.json").write_text(json.dumps(dict.fromkeys(range(108))))
    for phase in ("Synchronize overlaps", "Anchor normals", "Build maps", "Field constraints"):
        if phase == "Field constraints":
            state.write_text('{"status":"RUNNING","active_stage":"field"}')
        (folder / "PROGRESS.json").write_text(
            json.dumps(
                dict(
                    phase=phase,
                    done=3,
                    total=12,
                    ram_bytes=1 << 30,
                    budget_bytes=3 << 30,
                    spill_bytes=2 << 30,
                )
            )
        )
        rows = dict(monitor.snapshot()[2])
        assert rows[phase] == "3 / 12 · 25.0%"
        assert "Surface windows" not in rows
        assert rows["Window cache (disk)"] == "2.0 GiB"
    for stage_name, data, label in (
        ("fibres", dict(blocks_total=12, blocks_committed=3), "Fiber blocks saved"),
        ("field", dict(total_blocks=12, next_block=3), "Blocks in sweep"),
    ):
        state.write_text(json.dumps(dict(status="RUNNING", active_stage=stage_name)))
        (tile / stage_name).mkdir()
        (tile / stage_name / "STATUS.json").write_text(json.dumps(data))
        assert dict(monitor.snapshot()[2])[label] == "3 / 12"


def test_same_runtime_upgrade(notebook, tmp_path, monkeypatch):
    from winding_field.scroll_checkpoint import local_root

    cells = {c["id"]: "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]}
    exec(cells["coarse-solve"].split("command_logs.clear()")[0], notebook)
    old = "b03dcf28566bd5737a7cb9d0d2d110443e17255b"
    current = notebook["EXPECTED_CLI"]
    plan = tmp_path / "disk-fit/plan-retry-1"
    plan.mkdir(parents=True)
    notebook.update(
        RUN_BASE=tmp_path, PLAN_DIR=plan, SCRATCH_DIR=tmp_path / "scratch", LOCAL_SURFACE=True
    )
    (plan / "TILES.json").write_text("{}")
    scratch = local_root(notebook["SCRATCH_DIR"], plan)
    (plan / "LOCAL_SURFACE.json").write_text(json.dumps(dict(root=str(scratch), batch=1)))
    cmd = [sys.executable, "-m", "winding_field", "scroll", "tiles", str(plan)]
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    environment = notebook["solver_environment"]
    assert environment(cmd, checkout) == os.environ.copy()
    notebook["EXPECTED_CLI"] = old
    with pytest.raises(RuntimeError, match="original local"):
        environment(cmd, checkout)
    (scratch / "tiles").mkdir(parents=True)

    def git(args, cwd):
        assert cwd == checkout
        if "fetch" in args:
            assert args[-1] == current
        return subprocess.CompletedProcess(args, 0, stdout=current)

    notebook["run_cmd"] = git
    env = environment(cmd, checkout)
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(checkout / "src")
    assert notebook["EXPECTED_CLI"] == old
    assert (scratch / "tiles").is_dir()
    notebook["run_cmd"] = lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout=old)
    with pytest.raises(RuntimeError, match="revision"):
        environment(cmd, checkout)
    proc = tmp_path / "1234/cmdline"
    proc.parent.mkdir()
    proc.write_bytes(b"\0".join(os.fsencode(arg) for arg in cmd))
    monkeypatch.setattr(Path, "glob", lambda *args: [proc])
    with pytest.raises(RuntimeError, match="Solver 1234"):
        environment(cmd, checkout)
