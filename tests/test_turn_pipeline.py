"""Exercise real spawned stages, product parity and the durable UV handoff."""

import json
import sqlite3

import numpy as np
import pytest

from ct_fixture import write_ct
from test_native_slim import flatboi_app  # noqa: F401
from test_spiral_grid import recipe
from winding_field.cli import main
from winding_field.spiral_grid import extract_spiral


@pytest.fixture
def inputs(tmp_path):
    # Two small planar strips with different CT values and deterministic SLIM seeds.
    root = tmp_path / "spiral"
    extract_spiral(recipe(tmp_path), [2, 3], root)
    y, x = np.mgrid[:5, :8]
    grid = np.arange(x.size).reshape(x.shape)
    a = grid[:-1, :-1].ravel()
    faces = np.concatenate(
        [np.stack([a, a + 1, a + 9], axis=1), np.stack([a, a + 9, a + 8], axis=1)]
    )
    for k in (2, 3):
        xyz = np.column_stack((x.ravel() + 18, y.ravel() + 22, np.full(x.size, k + 5)))
        np.savez(root / "turns" / f"turn_{k}" / "surface.npz", vertices_xyz=xyz, faces=faces)
    z, y, x = np.indices((20, 64, 64))
    ct = write_ct(tmp_path / "ct.zarr", (x + 2 * y + 3 * z).astype(np.uint8), spacing=(4.0,) * 3)
    return root, ct


def test_concurrent_turns_match_sequential_and_resume(
    tmp_path, inputs, flatboi_app, monkeypatch, capsys
):
    from PIL import Image
    import tifffile

    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", str(flatboi_app))
    root, ct = inputs
    argv = [
        "export-sheets",
        "--mesh-bundle",
        str(root),
        "--source",
        str(ct),
        "--spiral-decimate",
        "2",
        "--pitch-um",
        "2",
        "--turn-timings",
    ]
    serial, concurrent = tmp_path / "serial", tmp_path / "concurrent"
    for out, options in [(serial, []), (concurrent, ["--turn-pipeline"])]:
        assert main(argv + ["--output", str(out)] + options) == 0, capsys.readouterr().err

    def read(out, name):
        return json.loads((out / name).read_bytes())

    trace = read(concurrent, "TURN-TIMINGS.json")["turns"]
    assert set(trace) == {"turn_2", "turn_3"}
    assert read(serial, "EXPORT.json") == read(concurrent, "EXPORT.json")
    assert read(serial, "turns/SPIRAL-PIECES.json") == read(concurrent, "turns/SPIRAL-PIECES.json")
    for name, events in trace.items():
        assert (
            events["prepare"]["end"]
            <= events["uv"]["start"]
            <= events["uv"]["end"]
            <= events["ct"]["start"]
        )
        assert len({event["pid"] for event in events.values()}) == 3
        left, right = serial / name, concurrent / name
        for key in ("status", "mapped_faces", "coverage_fraction", "usable_render"):
            assert read(left, "LEVEL.json")[key] == read(right, "LEVEL.json")[key]
        assert read(right, "LEVEL.json")["usable_render"]
        for suffix, reader in [
            ("*.tif", tifffile.imread),
            ("*.png", Image.open),
            ("*.npz", np.load),
        ]:
            paths = {p.relative_to(left) for p in left.rglob(suffix)}
            assert paths and paths == {p.relative_to(right) for p in right.rglob(suffix)}
            for path in paths:
                if suffix == "*.npz":
                    with reader(left / path) as a, reader(right / path) as b:
                        assert set(a.files) == set(b.files)
                        for key in a.files:
                            np.testing.assert_array_equal(a[key], b[key])
                else:
                    np.testing.assert_array_equal(
                        np.asarray(reader(left / path)), np.asarray(reader(right / path))
                    )
    original = read(concurrent, "SHEETS.json")
    assert (
        main(
            argv
            + [
                "--output",
                str(concurrent),
                "--resume",
                "--turn-pipeline",
                "--turn-prep-workers",
                "1",
            ]
        )
        == 0
    )
    assert read(concurrent, "SHEETS.json") == original


def test_resume_from_uv_with_sequential_worker(tmp_path, inputs, flatboi_app, monkeypatch):
    from winding_field import scroll
    from winding_field.flattening import native_global
    from winding_field.spiral_sheets import spiral_pieces

    root, ct = inputs
    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", str(flatboi_app))
    pieces = spiral_pieces(root / "turns/turn_2", tmp_path / "pieces")
    mesh = tmp_path / "pieces" / pieces["pieces"][0]["bundle"]
    out = tmp_path / "render"
    args = scroll._parser().parse_args(
        [
            "render-ct",
            "--mesh",
            str(mesh),
            "--source",
            str(ct),
            "--render-pitch-um",
            "2",
            "--output",
            str(out),
        ]
    )
    ready = scroll.render_ct(args, turn_stage="uv")
    assert ready["status"] == "UV_READY" and not (out / "LEVEL.json").exists()
    with sqlite3.connect(out / "work.sqlite") as db:
        assert db.execute("SELECT value FROM state WHERE name='turn_uv_ready'").fetchone() == (
            "true",
        )

    def unexpected(*args, **kwargs):
        pytest.fail("a committed UV map must not be flattened again")

    monkeypatch.setattr(native_global, "flatten_sheet", unexpected)
    # Simulate losing the coordinator and every in-memory message at the handoff.
    args.extra_surface_seconds = 10
    ready = scroll.render_ct(args, turn_stage="uv")
    from winding_field.native_store import Journal, Paused

    original_register = Journal.register

    def stop_during_render(store, name):
        original_register(store, name)
        if name.endswith("/RENDER.json"):
            raise Paused("STOP")

    with monkeypatch.context() as interrupted:
        interrupted.setattr(Journal, "register", stop_during_render)
        paused = scroll.render_ct(args, turn_stage="ct", handoff=ready)
        assert paused["status"] == "PAUSED" and paused["reason"] == "STOP"
        assert not (out / "LEVEL.json").exists()
    # Reopen all files as a new CLI invocation would after the CT interruption.
    args.extra_surface_seconds = 0
    ready = scroll.render_ct(args, turn_stage="uv")
    result = scroll.render_ct(args, turn_stage="ct", handoff=ready)
    assert result["usable_render"] and len(result["time_extensions"]) == 1
    assert scroll.render_ct(args)["status"] == result["status"]


def test_failed_render_preserves_prepared_index(tmp_path, inputs, monkeypatch, capsys):
    from winding_field import scroll
    from winding_field.flattening import native_export

    root, ct = inputs
    out = tmp_path / "failed"
    monkeypatch.setattr(native_export, "available", lambda: True)

    def fail(args):
        assert (out / "turns/SPIRAL-PIECES.json").is_file()
        raise RuntimeError("injected render failure")

    monkeypatch.setattr(scroll, "render_ct", fail)
    argv = ["export-sheets", "--mesh-bundle", str(root), "--source", str(ct), "--output", str(out)]
    assert main(argv) == 1 and "injected render failure" in capsys.readouterr().err
    assert (out / "turns/turn_2/PIECE.json").is_file() and not (out / "SHEETS.json").exists()
    # A changed source must not reuse the durable piece, even if its root recipe matches.
    (root / "turns/turn_2/surface.npz").write_bytes(b"changed")
    assert main(argv + ["--resume"]) == 1 and "input files changed" in capsys.readouterr().err
