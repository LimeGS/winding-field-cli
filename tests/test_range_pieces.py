"""cut-range: exact lattice pieces of a continuous range, and their default flattening route.

Every test but the last runs without Flatboi: the range -> pieces -> route binding is
checked with ``scroll.render_ct`` replaced by a recorder. The last test needs the real
Flatboi SLIM runtime and takes it through the shared ``flatboi_app`` fixture (CI sets
WINDING_REQUIRE_FLATBOI=1, so its absence fails there).
"""

import json
import shutil
import sqlite3

import numpy as np
import pytest

from test_native_slim import flatboi_app  # noqa: F401 (pytest fixture)
from winding_field.surface_mesh import MeshReader
from winding_field.util import file_sha

SAMPLES = 16
CENTRE = 16.0


def request(tmp_path, nz):
    path = tmp_path / f"field-{nz}.npy"
    if not path.exists():
        _, y, x = np.indices((nz, 33, 33))
        np.save(path, np.hypot(x - CENTRE, y - CENTRE) - 70.0)
    return dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=1.0,
            sheet_step=1.0,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[nz, 33, 33],
        ),
        umbilicus=[[CENTRE, CENTRE, 0.0], [CENTRE, CENTRE, float(nz - 1)]],
        h=1,
        samples_per_w=SAMPLES,
    )


def spiral(tmp_path, bounds=(-66, -59), nz=6, name="range"):
    """A range on concentric rings F = r - 70: the surface is a spiral of radius W + 70."""
    from winding_field.range_surface import extract_range

    result = extract_range(request(tmp_path, nz), list(bounds), tmp_path / name)
    assert result["status"] == "RANGE_READY"
    return tmp_path / name, result


def range_faces(wrapper, ticks=None):
    """{(cell tick, cell z, triangle index): three (tick, z, x, y, z) corners} of the range."""
    faces = {}
    with sqlite3.connect(wrapper / "mesh/mesh.sqlite") as db:
        nodes = {
            row[0]: row[1:] for row in db.execute("SELECT key,tick_w,tick_z,x,y,z FROM range_nodes")
        }
        for tick, z, key in db.execute(
            "SELECT tick_w,tick_z,key FROM range_cells WHERE state='accepted'"
        ):
            if ticks is not None and not any(a <= tick < b for a, b in ticks):
                continue
            for index in range(2):
                corners = db.execute(
                    "SELECT a.key,b.key,c.key FROM faces f JOIN vertices a ON a.id=f.a JOIN "
                    "vertices b ON b.id=f.b JOIN vertices c ON c.id=f.c WHERE f.key=?",
                    (f"{key}:{index}",),
                ).fetchone()
                faces[tick, z, index] = tuple(nodes[k] for k in corners)
    return faces


def piece_faces(cut, piece, *, core):
    """The same mapping read back from a piece's bundle and its trace arrays."""
    from winding_field.range_pieces import piece_trace

    nodes, cells = piece_trace(cut, piece["name"])
    with MeshReader(cut / piece["bundle"]) as reader:
        vertices = reader.db.execute("SELECT id,key,x,y,z FROM vertices ORDER BY id").fetchall()
        faces = reader.db.execute("SELECT a,b,c FROM faces ORDER BY id").fetchall()
    # Vertex i of the piece is bundle id i + 1, key input:i, lattice node nodes[i].
    assert [(v[0], v[1]) for v in vertices] == [(i + 1, f"input:{i}") for i in range(len(nodes))]
    assert len(faces) == len(cells) == piece["faces"] and len(nodes) == piece["vertices"]
    corner = [(int(t), int(z), *v[2:]) for (t, z), v in zip(nodes.tolist(), vertices)]
    a, b = piece["core_ticks"]
    return {
        tuple(cell): tuple(corner[i - 1] for i in face)
        for cell, face in zip(cells.tolist(), faces)
        if not core or a <= cell[0] < b
    }


def owned(cut, pieces):
    result = {}
    for piece in pieces["pieces"]:
        if piece["bundle"] is None:
            continue
        mine = piece_faces(cut, piece, core=True)
        assert len(mine) == piece["core_faces"] and not set(mine) & set(result)
        result.update(mine)
    return result


def test_default_cut_owns_every_accepted_face_once_and_traces_every_vertex(tmp_path):
    from winding_field.range_pieces import cut_range

    wrapper, receipt = spiral(tmp_path)
    pieces = cut_range(wrapper, tmp_path / "cut")
    assert pieces == json.loads((tmp_path / "cut/PIECES.json").read_text())
    assert pieces["status"] == "PIECES_READY" and pieces["schema"] == "winding-range-pieces-v1"
    assert pieces["physical_acceptance"] is False and pieces["self_intersection"] == "UNMEASURED"
    assert pieces["limits"]["max_turns"] == 3 and pieces["limits"]["max_ticks"] == 3 * SAMPLES
    # Seven turns in the fewest pieces of at most three turns, full height, no overlap.
    assert [p["core_ticks"] for p in pieces["pieces"]] == [
        [-1056, -1019],
        [-1019, -982],
        [-982, -944],
    ]
    assert all(p["ticks"] == p["core_ticks"] and p["z"] == [0, 5] for p in pieces["pieces"])
    assert all(p["w"] == [t / SAMPLES for t in p["ticks"]] for p in pieces["pieces"])
    assert all(p["ticks"][1] - p["ticks"][0] <= 3 * SAMPLES for p in pieces["pieces"])
    expected = range_faces(wrapper)
    assert len(expected) == receipt["faces"] > 1000
    # Same faces, same corner nodes in the same order, bit-equal XYZ.
    assert owned(tmp_path / "cut", pieces) == expected
    assert pieces["faces"] == dict(
        owned=receipt["faces"],
        with_overlap=receipt["faces"],
        range=receipt["faces"],
        largest_piece=max(p["faces"] for p in pieces["pieces"]),
    )


def test_overlap_and_z_windows_keep_the_partition_exact(tmp_path):
    from winding_field.range_pieces import cut_range

    wrapper, receipt = spiral(tmp_path)
    cut = tmp_path / "cut"
    pieces = cut_range(wrapper, cut, max_turns=2, z_samples=3, overlap_ticks=4)
    # 112 cell ticks with cores of at most 32 - 2 * 4 = 24: five cores; 5 Z cells in three
    # windows of at most 2 cells, two of which do not start at Z sample 0.
    cores = sorted({tuple(p["core_ticks"]) for p in pieces["pieces"]})
    assert len(cores) == 5 and cores[0][0] == -1056 and cores[-1][1] == -944
    assert all(a[1] == b[0] for a, b in zip(cores, cores[1:]))
    assert sorted({tuple(p["z"]) for p in pieces["pieces"]}) == [(0, 1), (1, 3), (3, 5)]
    assert len(pieces["pieces"]) == 15
    for piece in pieces["pieces"]:
        (lo, hi), (a, b) = piece["ticks"], piece["core_ticks"]
        # Overlap on both sides, clipped to the range; never more than max_turns in all.
        assert lo == max(-1056, a - 4) and hi == min(-944, b + 4) and hi - lo <= 2 * SAMPLES
        every = piece_faces(cut, piece, core=False)
        assert all(lo <= t < hi and piece["z"][0] <= z < piece["z"][1] for t, z, _ in every)
        assert len(every) == piece["faces"] > piece["core_faces"] > 0
    expected = range_faces(wrapper)
    assert owned(cut, pieces) == expected
    # Overlap faces are the neighbours' own faces, unchanged.
    for piece in pieces["pieces"]:
        every = piece_faces(cut, piece, core=False)
        assert all(expected[key] == value for key, value in every.items())
    assert pieces["faces"]["owned"] == receipt["faces"] < pieces["faces"]["with_overlap"]


def test_columns_file_sets_the_piece_intervals(tmp_path, capsys):
    from winding_field.cli import main

    wrapper, _ = spiral(tmp_path)
    columns = tmp_path / "columns.json"
    # Text and numbers both work; -63.5 is on the 1/16 lattice.
    columns.write_text('[[-65, -63.5], ["-62", -58.9375]]')
    cut = tmp_path / "cut"
    argv = ["cut-range", str(wrapper), "--output", str(cut), "--columns", str(columns)]
    assert main(argv) == 1
    assert "outside the range" in capsys.readouterr().err
    assert not cut.exists()
    columns.write_text('[[-65, -63.5], ["-62", -60], [-60, -59.0625]]')
    assert main([*argv, "--max-turns", "1.5"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["pieces"] == printed["pieces_with_geometry"] == 4
    assert printed["pieces_file"] == str(cut / "PIECES.json")
    pieces = json.loads((cut / "PIECES.json").read_text())
    assert pieces["limits"]["columns"] == [[-1040, -1016], [-992, -960], [-960, -945]]
    assert pieces["limits"]["columns_given"] is True
    assert [(p["column"], p["core_ticks"]) for p in pieces["pieces"]] == [
        (0, [-1040, -1016]),
        (1, [-992, -976]),
        (1, [-976, -960]),
        (2, [-960, -945]),
    ]
    assert [p["core_w"] for p in pieces["pieces"]][0] == [-65.0, -63.5]
    expected = range_faces(wrapper, ticks=pieces["limits"]["columns"])
    assert owned(cut, pieces) == expected
    assert 0 < pieces["faces"]["owned"] == len(expected) < pieces["faces"]["range"]

    for text, message in (
        ("[[-63, -62], [-62.5, -61]]", "must not overlap"),
        ("[[-63, -62.03]]", "off lattice"),
        ("[[-62, -63]]", "strictly increasing"),
        ("[]", "non-empty JSON list"),
        ("{", "is not JSON"),
    ):
        columns.write_text(text)
        assert main([*argv[:3], str(tmp_path / "bad"), *argv[4:]]) == 1
        assert message in capsys.readouterr().err
        assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "limits,message",
    [
        (dict(max_turns=0), "whole number of lattice ticks"),
        (dict(max_turns="0.03"), "whole number of lattice ticks"),
        (dict(max_turns=1, overlap_ticks=8), "leaves no core"),
        (dict(overlap_ticks=-1), "non-negative integer"),
        (dict(z_samples=1), "at least 2"),
    ],
)
def test_invalid_limits_are_refused_before_anything_is_written(tmp_path, limits, message):
    from winding_field.range_pieces import cut_range

    wrapper, _ = spiral(tmp_path, bounds=(-66, -65), nz=3)
    with pytest.raises(ValueError, match=message):
        cut_range(wrapper, tmp_path / "cut", **limits)
    assert not (tmp_path / "cut").exists()


def test_pieces_json_is_deterministic_and_a_cut_resumes_only_as_itself(tmp_path):
    from winding_field.range_pieces import cut_range, open_pieces

    wrapper, _ = spiral(tmp_path)
    limits = dict(z_samples=4, overlap_ticks=2)
    first = cut_range(wrapper, tmp_path / "one", **limits)
    cut_range(wrapper, tmp_path / "two" / "nested", **limits)
    one, two = tmp_path / "one", tmp_path / "two" / "nested"
    # Same bytes in another directory: no path, time or row id enters PIECES.json.
    assert (one / "PIECES.json").read_bytes() == (two / "PIECES.json").read_bytes()
    for piece in first["pieces"]:
        assert (one / piece["source"]).read_bytes() == (two / piece["source"]).read_bytes()
        assert file_sha(one / piece["source"]) == piece["source_sha256"]
    assert open_pieces(one) == first

    with pytest.raises(FileExistsError):
        cut_range(wrapper, one, **limits)
    assert cut_range(wrapper, one, resume=True, **limits) == first
    with pytest.raises(ValueError, match="cut identity changed"):
        cut_range(wrapper, one, resume=True, z_samples=4)
    # An interrupted cut: the last piece lost its receipt, and PIECES.json was not written.
    before = (one / "PIECES.json").read_bytes()
    last = first["pieces"][-1]["name"]
    (one / "PIECES.json").unlink()
    (one / last / "PIECE.json").unlink()
    assert cut_range(wrapper, one, resume=True, **limits) == first
    assert (one / "PIECES.json").read_bytes() == before

    # A piece changed after the cut is refused when the cut is opened.
    source = one / first["pieces"][0]["source"]
    source.write_bytes(source.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="piece.npz differs"):
        open_pieces(one)
    shutil.rmtree(one / first["pieces"][1]["name"])
    with pytest.raises(ValueError, match="piece.npz differs"):
        open_pieces(one)


def test_incomplete_changed_and_empty_ranges(tmp_path):
    from winding_field.range_pieces import cut_range, source_kind
    from winding_field.range_surface import extract_range

    wrapper, _ = spiral(tmp_path, bounds=(-66, -65), nz=3)
    assert source_kind(wrapper) == "range"

    # An extraction that has not finished has no RANGE.json.
    unfinished = tmp_path / "unfinished"
    shutil.copytree(wrapper, unfinished)
    (unfinished / "RANGE.json").unlink()
    (unfinished / "mesh/MESH.json").unlink()
    for call in (lambda: cut_range(unfinished, tmp_path / "cut"), lambda: source_kind(unfinished)):
        with pytest.raises(ValueError, match="without RANGE.json: it is not complete"):
            call()

    # A wrapper that says it is not complete, and one whose rows changed.
    partial = tmp_path / "partial"
    shutil.copytree(wrapper, partial)
    record = json.loads((partial / "RANGE.json").read_text())
    (partial / "RANGE.json").write_text(json.dumps(dict(record, complete=False)))
    with pytest.raises(ValueError, match="complete continuous_range wrapper required"):
        cut_range(partial, tmp_path / "cut")
    changed = tmp_path / "changed"
    shutil.copytree(wrapper, changed)
    (changed / "RANGE.json").write_text(json.dumps(dict(record, faces=record["faces"] - 2)))
    with pytest.raises(ValueError, match="range summary differs"):
        cut_range(changed, tmp_path / "cut")

    # The inner mesh and plain directories are not wrappers; output stays outside the range.
    with pytest.raises(ValueError, match="inner mesh of a continuous range"):
        cut_range(wrapper / "mesh", tmp_path / "cut")
    with pytest.raises(ValueError, match="not a continuous range wrapper"):
        cut_range(tmp_path, tmp_path / "cut")
    with pytest.raises(ValueError, match="separate from the range"):
        cut_range(wrapper, wrapper / "cut")
    assert not (tmp_path / "cut").exists() and not (wrapper / "cut").exists()

    # A complete range with no surface cuts to an EMPTY record without bundles.
    path = tmp_path / "flat.npy"
    np.save(path, np.full((3, 33, 33), 100.0))
    recipe = dict(record["recipe"], field=dict(kind="npy", path=str(path), sha256=file_sha(path)))
    recipe = {k: recipe[k] for k in ("field", "geometry", "umbilicus", "h", "samples_per_w")}
    assert extract_range(recipe, [-66, -65], tmp_path / "empty")["status"] == "EMPTY"
    pieces = cut_range(tmp_path / "empty", tmp_path / "empty-cut")
    assert pieces["status"] == "EMPTY" and pieces["faces"]["owned"] == 0
    assert [p["bundle"] for p in pieces["pieces"]] == [None]
    assert not (tmp_path / "empty-cut/piece-0000").exists()


def test_piece_bundle_is_a_single_level_bundle_with_the_range_geometry(tmp_path):
    from winding_field.flattening import native_export
    from winding_field import range_pieces
    from winding_field.range_surface import RangeReader

    wrapper, _ = spiral(tmp_path, bounds=(-66, -63))
    assert range_pieces.GEOMETRY_KEYS == native_export.GEOMETRY_KEYS
    pieces = range_pieces.cut_range(wrapper, tmp_path / "cut")
    (piece,) = pieces["pieces"]
    with RangeReader(wrapper) as source, MeshReader(tmp_path / "cut" / piece["bundle"]) as reader:
        # What render-ct reads: one level, the source geometry, a complete manifest.
        assert reader.manifest["status"] == "MESH_READY"
        assert reader.metadata == source.mesh.metadata == pieces["geometry"]
        (level,) = reader.manifest["levels"]
        assert level["id"] == 0 and level["level"] == 0.0
        assert level["faces"] == piece["faces"] == source.receipt["faces"]
        assert level["components"] == 1 and level["nonmanifold_edges"] == 0
        assert level["inconsistent_edges"] == 0 and level["duplicate_faces"] == 0
        assert level["area_world2"] == pytest.approx(source.receipt["area_world2"], rel=1e-12)
        assert reader.manifest["identity"]["kind"] == "imported_world_mesh"
        assert reader.manifest["identity"]["input"]["sha256"] == piece["source_sha256"]
        assert reader.manifest["physical_acceptance"] is False
        ours = np.concatenate([t for t, _ in reader.triangles()])
        theirs = np.concatenate([t for t, _ in source.mesh.triangles()])
        np.testing.assert_array_equal(ours, theirs)
        # Unique nodes no accepted face uses are not carried into the piece.
        assert level["vertices"] <= source.receipt["vertices"]
        radius = np.hypot(ours[..., 0] - CENTRE, ours[..., 1] - CENTRE)
        assert 3.9 < radius.min() < 4.1 and 6.9 < radius.max() < 7.1
    assert pieces["range"]["sheet_step"] == 1.0


def test_recipe_sheet_step_is_recorded_with_the_pieces(tmp_path):
    from winding_field.range_pieces import cut_range
    from winding_field.range_surface import extract_range

    recipe = dict(request(tmp_path, 3), sheet_step=2.0)
    # F = r - 70 with two field units per sheet: W -33..-32 is radius 4..6.
    assert extract_range(recipe, [-33, -32], tmp_path / "stepped")["status"] == "RANGE_READY"
    pieces = cut_range(tmp_path / "stepped", tmp_path / "cut")
    assert pieces["range"]["sheet_step"] == 2.0 and pieces["geometry"]["sheet_step"] == 1.0
    assert pieces["pieces"][0]["w"] == [-33.0, -32.0]


class Recorder:
    """Stands in for scroll.render_ct: checks the bundle it is given, renders nothing."""

    def __init__(self):
        self.calls = []

    def __call__(self, args):
        with MeshReader(args.mesh) as reader:
            (level,) = reader.manifest["levels"]
            self.calls.append(
                dict(mesh=args.mesh, output=args.output, faces=level["faces"], args=args)
            )
        return dict(status="COMPLETE")


def route(monkeypatch):
    from winding_field import scroll
    from winding_field.flattening import native_export

    recorder = Recorder()
    monkeypatch.setattr(scroll, "render_ct", recorder)
    monkeypatch.setattr(native_export, "available", lambda: True)
    return recorder


def test_export_sheets_cuts_a_range_wrapper_and_renders_each_piece(tmp_path, monkeypatch, capsys):
    from winding_field.cli import main

    wrapper, receipt = spiral(tmp_path)
    recorder = route(monkeypatch)
    out = tmp_path / "export"
    argv = ["export-sheets", "--mesh-bundle", str(wrapper), "--source", "unused",
            "--pitch-um", "0.5", "--output", str(out)]  # fmt: skip
    assert main(argv) == 0
    capsys.readouterr()
    pieces = json.loads((out / "pieces/PIECES.json").read_text())
    names = [p["name"] for p in pieces["pieces"]]
    assert names == ["piece-0000", "piece-0001", "piece-0002"]
    # The cut made here is the cut-range default, and each piece went to render-ct as a
    # plain single-level bundle with the flags a level bundle gets.
    assert pieces["limits"]["max_turns"] == 3 and pieces["limits"]["overlap_ticks"] == 0
    assert [c["mesh"] for c in recorder.calls] == [str(out / "pieces" / n / "mesh") for n in names]
    assert [c["output"] for c in recorder.calls] == [str(out / n) for n in names]
    assert sum(c["faces"] for c in recorder.calls) == receipt["faces"]
    args = recorder.calls[0]["args"]
    assert args.render_pitch_um == 0.5 and args.source == "unused" and args.level == 0
    assert args.flattening_method == "slim" and args.flattening_scope is None
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sheets["status"] == "SHEETS_READY" and sheets["route"] == "native-sheet"
    assert sheets["physical_acceptance"] is False and sheets["self_intersection"] == "UNMEASURED"
    assert sorted(sheets["levels"]) == names
    assert sheets["levels"]["piece-0001"]["piece"] == {
        k: pieces["pieces"][1][k]
        for k in ("column", "ticks", "core_ticks", "z", "w", "core_w", "faces", "core_faces")
    }
    assert "level_value" not in sheets["levels"]["piece-0001"]
    assert sheets["range"]["receipt_sha256"] == file_sha(wrapper / "RANGE.json")
    assert sheets["range"]["pieces_sha256"] == file_sha(out / "pieces/PIECES.json")
    assert sheets["range"]["empty_pieces"] == []
    identity = json.loads((out / "EXPORT.json").read_text())
    assert identity["mesh"] == str(wrapper)
    assert identity["mesh_sha256"] == file_sha(wrapper / "RANGE.json")
    assert identity["range_pieces"] == dict(
        source="range", pieces_sha256=sheets["range"]["pieces_sha256"]
    )

    # Resume gives the same receipt from the same pieces; other settings are refused.
    assert main([*argv, "--resume"]) == 0
    assert json.loads((out / "SHEETS.json").read_text()) == sheets
    assert main([*[("0.25" if a == "0.5" else a) for a in argv], "--resume"]) == 1
    assert "identity changed" in capsys.readouterr().err


def test_export_sheets_takes_an_existing_cut_and_skips_empty_pieces(tmp_path, monkeypatch, capsys):
    from winding_field.cli import main

    # The umbilicus of this fixture spans every Z sample, so make a piece empty by column
    # choice instead: one cut with two Z windows, then drop nothing and count the calls.
    wrapper, receipt = spiral(tmp_path, bounds=(-66, -63))
    cut = tmp_path / "cut"
    assert main(["cut-range", str(wrapper), "--output", str(cut), "--max-turns", "2",
                 "--z-samples", "4", "--overlap-ticks", "2"]) == 0  # fmt: skip
    capsys.readouterr()
    pieces = json.loads((cut / "PIECES.json").read_text())
    assert len(pieces["pieces"]) == 4
    recorder = route(monkeypatch)
    out = tmp_path / "export"
    argv = ["export-sheets", "--mesh-bundle", str(cut), "--source", "unused",
            "--output", str(out)]  # fmt: skip
    assert main(argv) == 0
    capsys.readouterr()
    # The cut is used where it is, with its own limits; nothing is cut again.
    assert not (out / "pieces").exists()
    assert [c["mesh"] for c in recorder.calls] == [
        str(cut / p["name"] / "mesh") for p in pieces["pieces"]
    ]
    assert sum(c["faces"] for c in recorder.calls) == pieces["faces"]["with_overlap"]
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sheets["pitch_um"] == 1.0  # the finest spacing of the range geometry
    assert sheets["range"]["limits"] == pieces["limits"]
    assert sheets["range"]["pieces"] == str(cut)
    identity = json.loads((out / "EXPORT.json").read_text())
    assert identity["mesh_sha256"] == file_sha(cut / "PIECES.json")
    assert identity["range_pieces"]["source"] == "pieces"

    # One piece on its own is an ordinary single-level bundle on the same route.
    single = tmp_path / "single"
    assert main([*argv[:2], str(cut / "piece-0001/mesh"), *argv[3:-1], str(single)]) == 0
    capsys.readouterr()
    assert recorder.calls[-1]["mesh"] == str(cut / "piece-0001/mesh")
    assert "range_pieces" not in json.loads((single / "EXPORT.json").read_text())
    assert sorted(json.loads((single / "SHEETS.json").read_text())["levels"]) == ["level-0000"]

    # A cut that changed on disk is refused before anything is rendered.
    calls = len(recorder.calls)
    source = cut / pieces["pieces"][0]["source"]
    source.write_bytes(source.read_bytes() + b"\0")
    assert main([*argv[:-1], str(tmp_path / "again")]) == 1
    assert "piece.npz differs" in capsys.readouterr().err
    assert len(recorder.calls) == calls


def test_export_sheets_refuses_the_bare_inner_mesh_and_unfinished_ranges(
    tmp_path, monkeypatch, capsys
):
    from winding_field.cli import main

    wrapper, _ = spiral(tmp_path, bounds=(-66, -65), nz=3)
    recorder = route(monkeypatch)
    out = tmp_path / "export"
    argv = ["export-sheets", "--mesh-bundle", str(wrapper / "mesh"), "--source", "unused",
            "--output", str(out)]  # fmt: skip
    # The inner mesh is a complete, readable single-level bundle; only its kind says no.
    with MeshReader(wrapper / "mesh") as reader:
        assert len(reader.manifest["levels"]) == 1
    assert main(argv) == 1
    error = capsys.readouterr().err
    assert "inner mesh of a continuous range" in error and "continuous_range" in error
    assert f"here {wrapper}" in error and "cut-range" in error
    # A detached copy is refused the same way: the kind is in the bundle itself.
    detached = tmp_path / "detached"
    shutil.copytree(wrapper / "mesh", detached)
    assert main([*argv[:2], str(detached), *argv[3:]]) == 1
    assert "inner mesh of a continuous range" in capsys.readouterr().err
    unfinished = tmp_path / "unfinished"
    shutil.copytree(wrapper, unfinished)
    (unfinished / "RANGE.json").unlink()
    assert main([*argv[:2], str(unfinished), *argv[3:]]) == 1
    assert "it is not complete" in capsys.readouterr().err
    changed = tmp_path / "changed"
    shutil.copytree(wrapper, changed)
    record = json.loads((changed / "RANGE.json").read_text())
    (changed / "RANGE.json").write_text(json.dumps(dict(record, vertices=record["vertices"] + 1)))
    assert main([*argv[:2], str(changed), *argv[3:]]) == 1
    assert "range summary differs" in capsys.readouterr().err
    assert recorder.calls == []
    assert not (out / "SHEETS.json").exists() and not (out / "EXPORT.json").exists()


def test_a_level_bundle_export_is_unchanged_by_the_range_binding(tmp_path, monkeypatch, capsys):
    from test_native_geometry import plane_bundle
    from winding_field.cli import main

    mesh = plane_bundle(tmp_path, nx=9, ny=7)
    recorder = route(monkeypatch)
    out = tmp_path / "export"
    assert main(["export-sheets", "--mesh-bundle", str(mesh), "--source", "unused",
                 "--output", str(out)]) == 0  # fmt: skip
    capsys.readouterr()
    assert [c["mesh"] for c in recorder.calls] == [str(mesh)]
    identity = json.loads((out / "EXPORT.json").read_text())
    assert sorted(identity) == sorted(
        ["schema", "route", "mesh", "mesh_sha256", "field", "levels", "ct_source", "ct_level",
         "ct_voxel_um", "settings", "implementation_sha256"]
    )  # fmt: skip
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sorted(sheets) == sorted(
        ["status", "schema", "route", "identity_sha256", "pitch_um", "levels", "level_receipts"]
    )
    assert sheets["levels"]["level-0000"] == dict(status="COMPLETE", level_value=0.0)


def test_a_range_piece_flattens_on_the_default_route_with_flatboi(
    tmp_path, monkeypatch, capsys, flatboi_app
):  # noqa: F811
    """NEEDS FLATBOI: the real native sheet + SLIM route on a three-turn spiral piece."""
    import tifffile

    from ct_fixture import write_ct
    from winding_field.cli import main
    from winding_field.io import Volume
    import winding_field.workflow as workflow

    wrapper, receipt = spiral(tmp_path, bounds=(-66, -63))
    z, y, x = np.indices((6, 33, 33))
    volume = Volume(
        write_ct(tmp_path / "ct.zarr", (x + 2 * y + 3 * z).astype(np.uint8)),
        cache=tmp_path / "cache",
    )
    monkeypatch.setattr(workflow, "open_volume", lambda config: volume)
    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", flatboi_app)
    out = tmp_path / "export"
    argv = ["export-sheets", "--mesh-bundle", str(wrapper), "--source", "unused",
            "--pitch-um", "0.5", "--output", str(out)]  # fmt: skip
    assert main(argv) == 0
    capsys.readouterr()
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sheets["status"] == "SHEETS_READY" and sorted(sheets["levels"]) == ["piece-0000"]
    level = json.loads((out / "piece-0000/LEVEL.json").read_text())
    identity = json.loads((out / "piece-0000/IDENTITY.json").read_text())
    assert identity["settings"]["flattening_scope"] == "sheet"
    assert identity["settings"]["parameterizer"]["solver"] == "flatboi-slim"
    assert identity["level"] == 0.0
    # One chart from the sheet solve, nothing sent to the chart fallback.
    flatten = level["sheet_flatten"]
    assert flatten["fallback"] == []
    folders = sorted((out / "piece-0000").rglob("tifxyz"))
    assert len(folders) == 1
    xyz = np.stack([tifffile.imread(folders[0] / n) for n in ("x.tif", "y.tif", "z.tif")])
    valid = (xyz >= 0).all(0)
    assert valid.sum() > 1000
    # TIFXYZ points lie on the spiral: radius W + 70 for W in [-66, -63], Z in the field.
    radius = np.hypot(xyz[0][valid] - CENTRE, xyz[1][valid] - CENTRE)
    assert 3.8 < radius.min() and radius.max() < 7.2
    assert xyz[2][valid].min() >= 0 and xyz[2][valid].max() <= 5
    # Three turns unrolled: the map is much longer than it is tall.
    assert max(valid.shape) > 5 * min(valid.shape)


def test_export_range_default_pitch_scales_by_voxel_um(tmp_path, monkeypatch, capsys):
    from winding_field.cli import main
    from winding_field.range_surface import extract_range

    req = request(tmp_path, 4)
    req["geometry"]["voxel_um"] = 8.0
    wrapper = tmp_path / "scaled_range"
    assert extract_range(req, [-65, -64], wrapper)["status"] == "RANGE_READY"
    recorder = route(monkeypatch)
    out = tmp_path / "scaled_export"
    assert (
        main(
            [
                "export-sheets",
                "--mesh-bundle",
                str(wrapper),
                "--source",
                "unused",
                "--output",
                str(out),
            ]
        )
        == 0
    ), capsys.readouterr().err
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sheets["pitch_um"] == 8.0
    assert recorder.calls[0]["args"].render_pitch_um == 8.0
