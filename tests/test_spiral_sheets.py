"""extract-spiral turns as flattenable bundles, and export-sheets on an extract-spiral output."""

import json

import numpy as np
import pytest

from test_native_slim import flatboi_app  # noqa: F401 (pytest fixture)
from test_range_pieces import route
from test_spiral_grid import PITCH, centre, recipe
from winding_field.spiral_grid import extract_spiral
from winding_field.spiral_sheets import (
    fill_small_holes,
    grid_mesh,
    read_turn,
    spiral_pieces,
    spiral_root,
)
from winding_field.surface_mesh import MeshReader
from winding_field.util import file_sha


@pytest.fixture
def spiral(tmp_path):
    r = recipe(tmp_path, output_voxel_um=2.0)
    extract_spiral(r, [2, 3], tmp_path / "spiral")
    return tmp_path / "spiral", r


def bundle_arrays(mesh):
    with MeshReader(mesh) as reader:
        meta = reader.manifest["metadata"]
        ids = []
        xyz = []
        for row in reader.db.execute("SELECT id,x,y,z FROM vertices ORDER BY id"):
            ids.append(row[0])
            xyz.append(row[1:])
        faces = np.asarray(reader.db.execute("SELECT a,b,c FROM faces ORDER BY id").fetchall())
    return np.asarray(xyz, float), np.searchsorted(np.asarray(ids), faces), meta


def test_grid_mesh_has_two_outward_triangles_per_full_cell():
    theta = np.linspace(0.2, 1.4, 7)
    z = np.arange(5.0)
    xyz = np.stack(np.broadcast_arrays(10 * np.cos(theta), 10 * np.sin(theta), z[:, None]), -1)
    xyz = xyz.astype(float)
    xyz[2, 3] = np.nan  # removes the four cells around it
    vertices, faces, nodes = grid_mesh(xyz)
    assert len(faces) == 2 * (4 * 6 - 4)
    np.testing.assert_array_equal(vertices, xyz[nodes[:, 0], nodes[:, 1]])
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    centroid = (a + b + c) / 3
    assert (np.einsum("ij,ij->i", normal[:, :2], centroid[:, :2]) > 0).all()  # outward


def test_turns_become_single_level_bundles_in_world_units(tmp_path, spiral):
    root, r = spiral
    pieces = spiral_pieces(root, tmp_path / "pieces", decimate=1)
    assert [p["turn"] for p in pieces["pieces"]] == [2, 3]
    assert pieces["geometry"]["voxel_um"] == 4.0 and pieces["output_voxel_um"] == 2.0
    for piece in pieces["pieces"]:
        xyz, meta = read_turn(root / "turns" / f"turn_{piece['turn']}")
        vertices, faces, _ = bundle_arrays(tmp_path / "pieces" / piece["bundle"])
        grid_v, grid_f, _ = grid_mesh(xyz * 2.0 / 4.0)  # output voxels of 2 um -> world (4 um)
        np.testing.assert_allclose(vertices, grid_v, atol=1e-5)
        np.testing.assert_array_equal(faces, grid_f)
        assert piece["faces"] == piece["grid_faces"] == len(faces)
        assert piece["level_s"] == meta["level_s"] and piece["decimation"] == dict(factor=1)
        # The bundle lies on the analytic spiral turn.
        cx, cy = centre(vertices[:, 2])
        theta = np.mod(np.arctan2(vertices[:, 1] - cy, vertices[:, 0] - cx), 2 * np.pi)
        expected = PITCH * (meta["level_s"] + theta / (2 * np.pi))
        np.testing.assert_allclose(
            np.hypot(vertices[:, 0] - cx, vertices[:, 1] - cy), expected, atol=0.05
        )
    # Resume returns the same pieces; another request on the same output is refused.
    again = spiral_pieces(root, tmp_path / "pieces", decimate=1, resume=True)
    assert again == pieces
    with pytest.raises(ValueError, match="another spiral or request"):
        spiral_pieces(root, tmp_path / "pieces", decimate=4, resume=True)


def test_decimated_turn_stays_on_the_grid_surface(tmp_path, spiral):
    root, _ = spiral
    pieces = spiral_pieces(root / "turns/turn_3", tmp_path / "pieces", decimate=4)
    (piece,) = pieces["pieces"]
    assert piece["turn"] == 3 and pieces["identity"]["turns"] == [3]
    decimation = piece["decimation"]
    assert decimation["factor"] == 4 and decimation["source_faces"] == piece["grid_faces"]
    assert piece["faces"] == decimation["faces"] <= piece["grid_faces"] // 4 + 1
    # Deviation is measured in micrometres (world units of 4 um), and small on a smooth turn.
    assert decimation["deviation_um"]["p99"] < 4.0


def test_spiral_root_and_unfinished_spiral(tmp_path, spiral):
    root, r = spiral
    assert spiral_root(root) == (root, None)
    assert spiral_root(root / "turns/turn_2") == (root, [2])
    assert spiral_root(tmp_path) is None
    receipt = json.loads((root / "SPIRAL.json").read_text())
    (root / "SPIRAL.json").write_text(json.dumps(dict(receipt, status="EMPTY")))
    with pytest.raises(ValueError, match="not a finished extract-spiral output"):
        spiral_pieces(root, tmp_path / "pieces")
    (root / "SPIRAL.json").write_text(json.dumps(receipt))
    recipe_doc = json.loads((root / "SPIRAL_RECIPE.json").read_text())
    (root / "SPIRAL_RECIPE.json").write_text(json.dumps(dict(recipe_doc, phase=0.25)))
    with pytest.raises(ValueError, match="differs from the one its receipt"):
        spiral_pieces(root, tmp_path / "pieces")


def test_fill_small_holes_is_harmonic_and_leaves_border_and_large_holes():
    rows, cols = np.mgrid[0:20, 0:30].astype(float)
    xyz = np.stack([cols, rows, 2 * cols + 3 * rows], -1)
    plane = xyz.copy()
    xyz[5:8, 5:8] = np.nan  # 9 nodes, enclosed
    xyz[12:16, 10:16] = np.nan  # 24 nodes, enclosed but large
    xyz[0:2, 20:22] = np.nan  # touches the border
    filled, mask = fill_small_holes(xyz, 10)
    assert mask.sum() == 9 and mask[5:8, 5:8].all()
    np.testing.assert_allclose(filled[5:8, 5:8], plane[5:8, 5:8], atol=1e-9)  # linear: exact
    assert np.isnan(filled[12:16, 10:16]).all() and np.isnan(filled[0:2, 20:22]).all()
    assert fill_small_holes(plane, 10)[1].sum() == 0


def test_export_sheets_flattens_each_spiral_turn(tmp_path, monkeypatch, capsys, spiral):
    from winding_field.cli import main

    root, _ = spiral
    recorder = route(monkeypatch)
    out = tmp_path / "export"
    argv = ["export-sheets", "--mesh-bundle", str(root), "--source", "unused",
            "--spiral-decimate", "4", "--output", str(out)]  # fmt: skip
    assert main(argv) == 0
    capsys.readouterr()
    pieces = json.loads((out / "turns/SPIRAL-PIECES.json").read_text())
    assert [c["mesh"] for c in recorder.calls] == [
        str(out / "turns" / f"turn_{k}" / "mesh") for k in (2, 3)
    ]
    assert [c["output"] for c in recorder.calls] == [str(out / f"turn_{k}") for k in (2, 3)]
    args = recorder.calls[0]["args"]
    # Default pitch: the field spacing (1 world unit) in micrometres.
    assert args.render_pitch_um == 4.0 and args.flattening_method == "slim"
    # A turn is one sheet: only its largest piece is flattened unless asked otherwise.
    assert args.main_sheet_only is True
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sheets["status"] == "SHEETS_READY" and sorted(sheets["levels"]) == ["turn_2", "turn_3"]
    assert sheets["levels"]["turn_2"]["piece"]["decimation"]["factor"] == 4
    assert sheets["spiral"]["pieces_sha256"] == file_sha(out / "turns/SPIRAL-PIECES.json")
    identity = json.loads((out / "EXPORT.json").read_text())
    assert identity["spiral_turns"]["turns"] == [2, 3]
    assert identity["spiral_turns"]["fill_holes_max_nodes"] == 10
    assert identity["spiral_turns"]["main_sheet_only"] is True
    assert pieces["identity"]["decimate"] == 4
    # Resume gives the same receipt; another decimation is refused.
    assert main([*argv, "--resume"]) == 0
    assert json.loads((out / "SHEETS.json").read_text()) == sheets
    assert main([*[("2" if a == "4" else a) for a in argv], "--resume"]) == 1
    assert "another spiral or request" in capsys.readouterr().err
    # One turn folder exports that turn alone.
    one = tmp_path / "one"
    assert main(["export-sheets", "--mesh-bundle", str(root / "turns/turn_3"), "--source",
                 "unused", "--output", str(one)]) == 0  # fmt: skip
    assert sorted(json.loads((one / "SHEETS.json").read_text())["levels"]) == ["turn_3"]


def test_a_spiral_turn_flattens_on_the_default_route_with_flatboi(
    tmp_path, monkeypatch, capsys, flatboi_app, spiral
):  # noqa: F811
    """NEEDS FLATBOI: one analytic spiral turn through native sheet + SLIM, holes filled."""
    import tifffile

    from ct_fixture import write_ct
    from winding_field.cli import main
    from winding_field.io import Volume
    import winding_field.workflow as workflow

    root, _ = spiral
    z, y, x = np.indices((20, 64, 64))
    volume = Volume(
        # CT voxels of 4 um: the field's world unit, so tifxyz XYZ are world units too.
        write_ct(tmp_path / "ct.zarr", (x + 2 * y + 3 * z).astype(np.uint8), spacing=(4.0,) * 3),
        cache=tmp_path / "cache",
    )
    monkeypatch.setattr(workflow, "open_volume", lambda config: volume)
    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", flatboi_app)
    out = tmp_path / "export"
    argv = ["export-sheets", "--mesh-bundle", str(root / "turns/turn_3"), "--source", "unused",
            "--pitch-um", "2", "--output", str(out)]  # fmt: skip
    assert main(argv) == 0, capsys.readouterr().err
    sheets = json.loads((out / "SHEETS.json").read_text())
    assert sheets["status"] == "SHEETS_READY" and sorted(sheets["levels"]) == ["turn_3"]
    level = json.loads((out / "turn_3/LEVEL.json").read_text())
    assert level["sheet_flatten"]["fallback"] == []
    folders = sorted(p for p in (out / "turn_3").rglob("tifxyz") if p.is_dir())
    assert len(folders) == 1
    xyz = np.stack([tifffile.imread(folders[0] / n) for n in ("x.tif", "y.tif", "z.tif")])
    valid = (xyz >= 0).all(0)
    assert valid.sum() > 500
    # Flattened points lie on turn 3: radius PITCH * (3.5 + theta / 2pi) in world units.
    p = xyz[:, valid].T
    cx, cy = centre(p[:, 2])
    theta = np.mod(np.arctan2(p[:, 1] - cy, p[:, 0] - cx), 2 * np.pi)
    expected = PITCH * (3.5 + theta / (2 * np.pi))
    assert np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - expected).max() < 0.3
    # The filled copy keeps every written node and only adds enclosed ones.
    filled = folders[0].parent / "tifxyz-filled"
    copy = np.stack([tifffile.imread(filled / n) for n in ("x.tif", "y.tif", "z.tif")])
    np.testing.assert_array_equal(copy[:, valid], xyz[:, valid])
    mask = tifffile.imread(filled / "filled_mask.tif").astype(bool)
    assert not (mask & valid).any()
    assert sheets["levels"]["turn_3"]["holes_filled"]
