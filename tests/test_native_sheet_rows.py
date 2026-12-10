"""Whole-sheet flattening records each finished piece in its own small state row.

The SLIM solve is replaced by its own seed (always a valid map), so these tests run
without Flatboi and exercise only the bookkeeping: the receipt, resume after an
interruption, and stores written before per-piece rows.
"""

import json

import numpy as np
import pytest

from test_native_sheet_scope import bundle, grid_faces


def pieces(count=12, size=5):
    vertices, faces = [], []
    for index in range(count):
        s, h = np.meshgrid(np.arange(size) * 1.0, np.arange(size) * 1.0)
        offset = np.array([index % 4, index // 4, 0]) * (size + 3) + 5
        vertices.append(
            np.column_stack([s.ravel(), 0.3 * np.sin(s + h).ravel(), h.ravel()]) + offset
        )
        faces.append(grid_faces(size, size) + index * size * size)
    return np.concatenate(vertices), np.concatenate(faces)


@pytest.fixture
def seeded_solve(monkeypatch):
    from winding_field.flattening import flatboi, patches

    monkeypatch.setattr(flatboi, "resolve_app_run", lambda app_run, offline=False: "seeded")
    monkeypatch.setattr(patches, "check_flatboi", lambda app_run, mode: {"app_run": app_run})
    monkeypatch.setattr(
        flatboi,
        "solve_batch",
        lambda items, app_run, **kw: (
            [seed for _, _, seed in items],
            dict(steps=1, converged=True),
        ),
    )


def run(tmp_path, root, name, interrupt_after=None, workers=1, main_only=False):
    from winding_field.flattening import native_global
    from winding_field.native_store import Journal, Paused
    from winding_field.surface_mesh import MeshReader

    with MeshReader(root) as reader, Journal(tmp_path / name, {"source": name}) as store:
        if interrupt_after is not None:
            real, rows = store.set, []

            def set_and_stop(key, value):
                if key.startswith(native_global.PIECE_ROW):
                    rows.append(key)
                    if len(rows) > interrupt_after:
                        raise Paused("STOP")
                real(key, value)

            store.set = set_and_stop
            with pytest.raises(Paused):
                native_global.flatten_sheet(reader, store, 64, workers=workers, main_only=main_only)
            store.set = real
            return None
        receipt = native_global.flatten_sheet(
            reader, store, 64, workers=workers, main_only=main_only
        )
        charts = store.db.execute(
            "SELECT name,component,area,faces,status,minx,maxx,miny,maxy FROM charts ORDER BY name"
        ).fetchall()
        edges = store.db.execute("SELECT * FROM edges ORDER BY a,b,chart").fetchall()
        rows = store.db.execute(
            "SELECT count(*) FROM state WHERE name GLOB ?", (native_global.PIECE_ROW + "*",)
        ).fetchone()[0]
        progress = store.get("sheet_progress")
    assert (
        progress["finished"]
        == progress["pieces"]
        == len(receipt["pieces"]) + len(receipt["fallback"])
    )
    assert progress["prepared"] <= progress["pieces"]
    return dict(receipt, seconds=None), charts, edges, rows


def test_every_piece_gets_one_row_and_the_receipt_lists_them_in_order(tmp_path, seeded_solve):
    root = bundle(tmp_path, *pieces())
    receipt, charts, _, rows = run(tmp_path, root, "out")
    assert len(receipt["pieces"]) == rows == 12 and receipt["fallback"] == []
    components = [piece["component"] for piece in receipt["pieces"]]
    assert components == sorted(components)
    assert {c[1] for c in charts} == set(components)


def test_sheet_uv_reuses_the_committed_chart_payload(tmp_path, seeded_solve):
    from winding_field.native_store import Journal
    from winding_field.native_render import _geometry_sha

    root = bundle(tmp_path, *pieces(count=2))
    run(tmp_path, root, "out")
    with Journal(tmp_path / "out", {"source": "out"}) as store:
        rows = store.db.execute("SELECT name,uv_path FROM charts WHERE status='MAPPED'").fetchall()
        assert rows
        for name, path in rows:
            assert path == f"charts/{name}.npz"
            assert np.isfinite(store.load_arrays(path)["uv"]).all()
        assert not list((store.root / "uv").glob("*.npz"))
        assert len(_geometry_sha(store)) == 64


def uneven_pieces(sizes=(5, 5, 9, 5, 4)):
    """Separate square pieces; the largest is neither the first nor the last."""
    vertices, faces, used = [], [], 0
    for index, size in enumerate(sizes):
        s, h = np.meshgrid(np.arange(size) * 1.0, np.arange(size) * 1.0)
        offset = np.array([index * 14 + 5, 5, 5])
        vertices.append(
            np.column_stack([s.ravel(), 0.3 * np.sin(s + h).ravel(), h.ravel()]) + offset
        )
        faces.append(grid_faces(size, size) + used)
        used += size * size
    return np.concatenate(vertices), np.concatenate(faces)


def test_main_only_flattens_the_largest_piece_and_counts_the_rest(tmp_path, seeded_solve):
    root = bundle(tmp_path, *uneven_pieces())
    full, full_charts, _, _ = run(tmp_path, root, "full")
    whole = run(tmp_path, root, "main", main_only=True)
    receipt, charts, _, rows = whole
    largest = max(full["pieces"], key=lambda piece: piece["faces"])
    assert largest["faces"] == 2 * 8 * 8 and "skipped" not in full
    # The main piece is flattened exactly as in a full run: same record, same charts.
    assert receipt["pieces"] == [largest] and receipt["fallback"] == [] and rows == 1
    assert charts == [chart for chart in full_charts if chart[1] == largest["component"]]
    others = [chart for chart in full_charts if chart[1] != largest["component"]]
    assert receipt["skipped"]["pieces"] == 4
    assert receipt["skipped"]["faces"] == sum(chart[3] for chart in others) == 2 * (3 * 16 + 9)
    assert receipt["skipped"]["area"] == pytest.approx(sum(chart[2] for chart in others))
    # A finished store returns its receipt; an interrupted one resumes to the same.
    assert run(tmp_path, root, "main", main_only=True) == whole
    run(tmp_path, root, "resumed", interrupt_after=0, main_only=True)
    assert run(tmp_path, root, "resumed", main_only=True) == whole


def test_resume_after_an_interruption_matches_an_uninterrupted_run(tmp_path, seeded_solve):
    root = bundle(tmp_path, *pieces())
    whole = run(tmp_path, root, "whole")
    run(tmp_path, root, "resumed", interrupt_after=5)
    assert run(tmp_path, root, "resumed") == whole


def test_a_store_with_the_old_whole_receipt_resumes_to_the_same_result(tmp_path, seeded_solve):
    from winding_field.flattening.native_global import PIECE_ROW

    root = bundle(tmp_path, *pieces())
    whole = run(tmp_path, root, "whole")
    run(tmp_path, root, "old", interrupt_after=5)

    def as_old_format(store):
        # Rewrite the finished rows as the single receipt value older versions kept.
        values = [
            json.loads(v)
            for (v,) in store.db.execute(
                "SELECT value FROM state WHERE name GLOB ? ORDER BY name", (PIECE_ROW + "*",)
            )
        ]
        receipt = store.get("sheet_receipt") or None
        assert receipt is None and len(values) == 5
        with store.db:
            store.db.execute("DELETE FROM state WHERE name GLOB ?", (PIECE_ROW + "*",))
            store.set("sheet_pieces", sorted(v["component"] for v in values))
            store.set(
                "sheet_receipt",
                dict(
                    schema="native-sheet-flatten-v1",
                    repair=whole[0]["repair"],
                    pieces=[v["record"] for v in values if v["kind"] == "pieces"],
                    fallback=[v["record"] for v in values if v["kind"] == "fallback"],
                ),
            )

    from winding_field.native_store import Journal

    with Journal(tmp_path / "old", {"source": "old"}) as store:
        as_old_format(store)
    result = run(tmp_path, root, "old")
    assert result[0] == whole[0] and result[1:3] == whole[1:3]
    assert result[3] == 7  # only the pieces finished after the switch have rows


def refuse_seed(*args, **kwargs):
    raise ValueError("no seed (test)")


def without_seed(replace):
    """Make every piece fail its whole-sheet seed in this process."""
    from winding_field.flattening import native_global, native_sheet

    replace(native_global, "_minimal_cut", lambda *args, **kwargs: None)
    replace(native_sheet, "cut_component", refuse_seed)


def seedless_prepare_task(task):
    """``_prepare_task`` for the workers of a seedless run.

    A spawned worker imports the modules afresh, so what the fixture replaced in the test
    process is replaced again in the worker before it prepares the piece.
    """
    from winding_field.flattening import native_global

    without_seed(setattr)
    vertices, faces, umbilicus = task
    return native_global._prepare(
        vertices, faces, True, native_global._unchecked, umbilicus=umbilicus
    )


@pytest.fixture
def no_sheet_seed(monkeypatch):
    """Every piece fails its whole-sheet seed, so all of them take the chart route."""
    from winding_field.flattening import native_global

    without_seed(monkeypatch.setattr)
    monkeypatch.setattr(native_global, "_prepare_task", seedless_prepare_task)
    monkeypatch.setattr(native_global, "SLIM_BATCH_FACES", 100)  # groups of 4 pieces


def test_seedless_pieces_share_flatboi_calls_and_resume_to_the_same_groups(
    tmp_path, monkeypatch, seeded_solve, no_sheet_seed
):
    from winding_field.flattening import flatboi

    calls = []
    solve = flatboi.solve_batch
    monkeypatch.setattr(
        flatboi,
        "solve_batch",
        lambda items, *a, **k: calls.append(len(items)) or solve(items, *a, **k),
    )
    root = bundle(tmp_path, *pieces())
    receipt, charts, edges, rows = run(tmp_path, root, "whole")
    assert receipt["pieces"] == [] and rows == 12
    assert [f["reason"] for f in receipt["fallback"]] == ["no seed (test)"] * 12
    calls = calls[1:]  # the first is the start-up smoke test
    assert len(calls) == 3 and sum(calls) == len(charts)  # 12 pieces of 32 faces, 4 per call
    assert {c[4] for c in charts} == {"LOCAL"}
    run(tmp_path, root, "resumed", interrupt_after=5)  # inside the second group
    assert run(tmp_path, root, "resumed") == (receipt, charts, edges, rows)


@pytest.mark.parametrize("seedless", [False, True])
def test_prepare_workers_give_the_same_result_as_one(tmp_path, request, seeded_solve, seedless):
    if seedless:
        request.getfixturevalue("no_sheet_seed")
    root = bundle(tmp_path, *pieces())
    pool, serial = run(tmp_path, root, "pool", workers=3), run(tmp_path, root, "serial")
    assert pool == serial
    # Both runs took the route the case is about, not just the same one.
    assert len(serial[0]["fallback" if seedless else "pieces"]) == 12


def test_prepare_workers_must_be_positive(tmp_path, seeded_solve):
    root = bundle(tmp_path, *pieces(count=2))
    with pytest.raises(ValueError, match="workers"):
        run(tmp_path, root, "bad", workers=0)


def test_a_flatboi_that_cannot_start_stops_the_run_instead_of_falling_back(tmp_path):
    from winding_field.flattening import flatboi

    # The real solve_batch, with a launcher whose loader fails like the vast image did.
    app = tmp_path / "AppRun"
    app.write_text(
        "#!/bin/sh\necho 'flatboi: error while loading shared libraries: libGLX.so.0' >&2\n"
        "exit 127\n"
    )
    app.chmod(0o755)
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(flatboi.FlatboiUnavailable, match="exit 127"):
        flatboi.smoke_test(str(app))
    with pytest.raises(flatboi.FlatboiUnavailable):
        flatboi.solve_batch([(vertices, np.array([[0, 1, 2]]), vertices[:, :2])], str(app))
    assert not issubclass(flatboi.FlatboiUnavailable, RuntimeError)


def test_source_writes_during_a_capped_tiff_phase_are_not_capped(tmp_path):
    import errno

    from winding_field.tifxyz_store import _file_limit, _outside_file_limit

    big, small = tmp_path / "work.sqlite", tmp_path / "x.tif"
    with _file_limit(4096):
        with pytest.raises(OSError) as raised, small.open("wb") as stream:
            stream.write(b"\0" * 8192)
            stream.flush()
        assert raised.value.errno == errno.EFBIG
        with _outside_file_limit(), big.open("wb") as stream:
            stream.write(b"\0" * 65536)  # like NativeStore.check committing work.sqlite
        with pytest.raises(OSError), small.open("wb") as stream:
            stream.write(b"\0" * 8192)
            stream.flush()
    assert big.stat().st_size == 65536


def test_an_inverted_mean_value_map_falls_back_to_the_uniform_map(monkeypatch):
    from winding_field.flattening import native_sheet
    from winding_field.tifxyz_guide import validate_map

    vertices, faces = pieces(count=1, size=12)
    cut, _ = native_sheet.cut_component(vertices, faces)
    plain, record = native_sheet.mean_value_map(cut)
    assert "mvc" in record and "rejected" not in record["mvc"]

    def inverted(*args):
        raise ValueError("inverted UV triangle")

    monkeypatch.setattr(native_sheet, "_mean_value_step", inverted)
    with pytest.raises(ValueError, match="inverted"):
        native_sheet.mean_value_map(cut)
    uv, record = native_sheet.mean_value_map(cut, uniform_fallback=True)
    assert record["mvc"] == {"rejected": "inverted UV triangle"}
    validate_map(dict(world=cut["vertices"], faces=cut["faces"], uv=uv))
    assert not np.array_equal(uv, plain)
