"""Whole-sheet native flattening (`flattening_scope: sheet`): one map per connected piece."""

import json

import numpy as np
import pytest

from test_native_slim import flatboi_app  # noqa: F401 (pytest fixture)


def bundle(tmp_path, vertices, faces, name="mesh"):
    from winding_field.surface_mesh import import_mesh
    from winding_field.util import file_sha

    path = tmp_path / (name + ".npz")
    np.savez(path, vertices_xyz=np.asarray(vertices, float), faces=np.asarray(faces, np.int64))
    root = tmp_path / name
    import_mesh(
        {"path": str(path), "sha256": file_sha(path)},
        root,
        {
            "frame": "test",
            "origin_xyz": [0.0, 0.0, 0.0],
            "spacing_xyz": [1.0, 1.0, 1.0],
            "shape_zyx": [200, 200, 200],
            "voxel_um": 1.0,
            "sheet_step": 1.0,
        },
    )
    return root


def grid_faces(nu, nv, *, wrap=False):
    faces = []
    for row in range(nv - 1):
        for col in range(nu - (0 if wrap else 1)):
            a = row * nu + col
            b = row * nu + (col + 1) % nu
            faces.extend([(a, b, a + nu), (b, b + nu, a + nu)])
    return np.array(faces)


def curved_sheet(nu=60, nv=40, radius=30.0):
    """A cylinder arc with non-developable bumps: an atlas of charts opens cuts on it."""
    s, h = np.meshgrid(np.arange(nu) * 1.0, np.arange(nv) * 1.0)
    r = radius + 0.8 * np.sin(s / 7.0) * np.cos(h / 5.0)
    theta = s / radius
    vertices = np.column_stack(
        [(r * np.cos(theta)).ravel() + 60, (r * np.sin(theta)).ravel() + 60, h.ravel() + 10]
    )
    return vertices, grid_faces(nu, nv)


def cylinder(nu=48, nv=20, radius=12.0):
    theta, h = np.meshgrid(np.arange(nu) * 2 * np.pi / nu, np.arange(nv) * 1.5)
    vertices = np.column_stack(
        [radius * np.cos(theta).ravel() + 60, radius * np.sin(theta).ravel() + 60, h.ravel() + 10]
    )
    return vertices, grid_faces(nu, nv, wrap=True)


def flatten(tmp_path, root, name="out", chart_faces=256):
    from winding_field.flattening.native_charts import assemble
    from winding_field.flattening.native_global import flatten_sheet
    from winding_field.native_store import Journal
    from winding_field.surface_mesh import MeshReader

    with MeshReader(root) as reader, Journal(tmp_path / name, {"source": name}) as store:
        receipt = flatten_sheet(reader, store, chart_faces)
        again = flatten_sheet(reader, store, chart_faces)
        summary = assemble(store)
        charts = {
            name: (status, store.load_arrays(path)["uv"], store.load_arrays(f"charts/{name}.npz"))
            for name, status, path in store.db.execute("SELECT name,status,uv_path FROM charts")
            if path is not None
        }
        unmapped = store.db.execute(
            "SELECT count(*) FROM charts WHERE status!='MAPPED'"
        ).fetchone()[0]
        seams = store.db.execute(
            "SELECT e.chart,e.ia,e.ib,p.chart,p.ia,p.ib FROM edges e JOIN edges p "
            "ON e.a=p.a AND e.b=p.b AND e.chart<p.chart"
        ).fetchall()
        cuts = store.db.execute("SELECT count(*) FROM cuts").fetchone()[0]
        frontier = store.db.execute("SELECT count(*) FROM frontier").fetchone()[0]
    return receipt, again, summary, charts, seams, cuts, frontier + 0 * unmapped


def raster_counts(charts, pitch=0.5):
    from winding_field.native_render import TILE, rasterize

    low = np.min([uv.min(0) for _, uv, _ in charts.values()], axis=0)
    high = np.max([uv.max(0) for _, uv, _ in charts.values()], axis=0)
    origin = np.floor(low / pitch) * pitch
    width, height = (np.ceil((high - origin) / pitch) + 1).astype(int)
    counts = np.zeros(4, np.int64)
    for y in range(0, height, TILE):
        for x in range(0, width, TILE):
            shape = (min(TILE, height - y), min(TILE, width - x))
            here = origin + np.array([x, y]) * pitch
            items = [(c["vertices"], c["faces"], uv) for _, uv, c in charts.values()]
            counts += np.bincount(rasterize(items, here, pitch, shape)[2].ravel(), minlength=4)
    return counts


def test_curved_sheet_is_one_map_without_cuts_or_ambiguous_pixels(tmp_path, flatboi_app):  # noqa: F811
    vertices, faces = curved_sheet()
    receipt, again, summary, charts, seams, cuts, frontier = flatten(
        tmp_path, bundle(tmp_path, vertices, faces)
    )
    assert again == receipt  # idempotent on a completed store
    assert receipt["fallback"] == [] and len(receipt["pieces"]) == 1
    piece = receipt["pieces"][0]
    assert piece["faces"] == len(faces) and piece["seam_vertex_copies"] == 0
    # Near-isometric everywhere: no chart-to-chart drift to absorb.
    assert 0.97 < piece["edge_stretch"]["p01"] and piece["edge_stretch"]["p99"] < 1.03
    assert 0.95 < piece["area_ratio"]["p01"] and piece["area_ratio"]["p99"] < 1.05
    assert summary["coverage_fraction"] == pytest.approx(1.0) and summary["components"] == 1
    assert len(charts) > 4 and all(status == "MAPPED" for status, _, _ in charts.values())
    assert cuts == 0 and frontier == 0
    # Raster charts already agree on every shared edge: nothing was welded.
    assert seams
    for chart, ia, ib, other, pia, pib in seams:
        np.testing.assert_array_equal(charts[chart][1][[ia, ib]], charts[other][1][[pia, pib]])
    counts = raster_counts(charts)
    area = sum(
        np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2
        for v, f in ((c["vertices"], c["faces"]) for _, _, c in charts.values())
    )
    assert counts[3] == 0  # no ambiguous pixels
    assert abs(counts[1] - area / 0.25) < 0.02 * area / 0.25
    # +v follows world +Z, so every level is laid out the same way up.
    uv = np.concatenate([uv for _, uv, _ in charts.values()])
    z = np.concatenate([c["vertices"][:, 2] for _, _, c in charts.values()])
    assert np.corrcoef(uv[:, 1], z)[0, 1] > 0.99


def test_closed_winding_is_cut_once_and_unrolled_as_a_strip(tmp_path, flatboi_app):  # noqa: F811
    vertices, faces = cylinder()
    receipt, _, summary, charts, _, cuts, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    piece = receipt["pieces"][0]
    assert receipt["fallback"] == [] and piece["euler_characteristic"] == 0
    assert piece["seam_vertex_copies"] > 0  # the cylinder was opened along one seam
    assert 0.97 < piece["edge_stretch"]["p01"] and piece["edge_stretch"]["p99"] < 1.03
    assert summary["coverage_fraction"] == pytest.approx(1.0) and cuts == 0
    uv = np.concatenate([uv for _, uv, _ in charts.values()])
    extent = np.ptp(uv, axis=0)
    # Unrolled: the height is exact; the seam need not be vertical, so the strip is at
    # least one circumference (a 48-gon of radius 12) wide and keeps the cylinder's area.
    circumference = 48 * 2 * 12 * np.sin(np.pi / 48)
    assert extent[1] == pytest.approx(28.5, rel=0.03) and extent[0] >= 0.97 * circumference
    counts = raster_counts(charts)
    assert counts[3] == 0
    assert counts[1] * 0.25 == pytest.approx(circumference * 28.5, rel=0.03)


def punch(vertices, faces, centres, radius):
    """Remove the faces around some points and the vertices nothing uses any more."""
    middle = vertices[faces].mean(1)
    keep = np.ones(len(faces), bool)
    for centre in centres:
        keep &= np.linalg.norm(middle - vertices[centre], axis=1) > radius
    used, local = np.unique(faces[keep], return_inverse=True)
    return vertices[used], local.reshape(-1, 3)


def test_holes_are_kept_instead_of_cut_to_the_boundary(tmp_path, flatboi_app):  # noqa: F811
    vertices, faces = curved_sheet()
    vertices, faces = punch(vertices, faces, [12 * 60 + 15, 25 * 60 + 40, 20 * 60 + 28], 3.5)
    receipt, _, summary, charts, _, cuts, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    piece = receipt["pieces"][0]
    assert receipt["fallback"] == [] and len(receipt["pieces"]) == 1
    assert piece["euler_characteristic"] == -2 and piece["holes"] == 3
    assert piece["seam_vertex_copies"] == 0  # no cut joins a hole to the boundary
    assert 0.97 < piece["edge_stretch"]["p01"] and piece["edge_stretch"]["p99"] < 1.03
    assert summary["coverage_fraction"] == pytest.approx(1.0) and cuts == 0
    assert raster_counts(charts)[3] == 0


@pytest.mark.parametrize("distorted", [1, 2])
def test_a_distorted_holed_map_is_solved_unrolled_and_then_as_a_disk(
    tmp_path,
    monkeypatch,
    flatboi_app,  # noqa: F811
    distorted,
):
    from winding_field.flattening import native_global

    vertices, faces = curved_sheet()
    vertices, faces = punch(vertices, faces, [20 * 60 + 28], 3.5)
    stats, calls = native_global._stats, []

    def first_are_distorted(*args):
        result = stats(*args)
        calls.append(1)
        if len(calls) <= distorted:
            result["edge_stretch"]["p99"] = 2.5
        return result

    monkeypatch.setattr(native_global, "_stats", first_are_distorted)
    receipt, _, summary, charts, _, _, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    piece = receipt["pieces"][0]
    assert receipt["fallback"] == [] and len(calls) == distorted + 1
    if distorted == 1:
        # The LSCM-seeded solve was refused: the second one starts from the unrolled map.
        assert piece["initialization"] == "unroll"
        assert piece["holes"] == 1 and piece["seam_vertex_copies"] == 0
    else:
        # Unrolled it is distorted too: cut to a disk this time.
        assert piece["holes"] == 0 and piece["seam_vertex_copies"] > 0
    assert summary["coverage_fraction"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "first,second",
    [
        ("median", "better"),
        ("median", "raises"),
        ("median", "no nearer"),
        ("median", "does not unroll"),
        ("tails", "better"),
        ("tails", "no nearer"),
    ],
)
def test_an_unconverged_lscm_map_off_scale_is_solved_again_unrolled(
    tmp_path,
    monkeypatch,
    flatboi_app,  # noqa: F811
    first,
    second,
):
    # 175A W -41, W -48, W -95: LSCM seed, 200 steps without converging, median edge 0.80 to
    # 0.96, all inside the stretch gate, and the level's picture came out off scale. W -61
    # re-extracted: median 0.985 but edges from 0.72 to 1.32, and the picture uneven.
    off = dict(p50=0.88) if first == "median" else dict(p01=0.72, p50=0.985, p99=1.32)
    from winding_field.flattening import flatboi, native_global

    vertices, faces = curved_sheet()
    vertices, faces = punch(vertices, faces, [20 * 60 + 28], 3.5)
    stats, solve, calls, solves = native_global._stats, flatboi.solve_batch, [], []

    def drifted_stats(*args):
        result = stats(*args)
        calls.append(1)
        if len(calls) == 1:
            result["edge_stretch"].update(off)
        elif second == "no nearer":
            result["edge_stretch"]["p50"] = 1.2
        return result

    def out_of_steps(items, *args, **kwargs):
        if len(items[0][1]) == 2:  # the smoke test of the runtime
            return solve(items, *args, **kwargs)
        solves.append(1)
        if len(solves) == 2 and second == "raises":
            raise RuntimeError("Flatboi reported a negative diagonal term")
        uvs, solver = solve(items, *args, **kwargs)
        return uvs, dict(solver, converged=len(solves) > 1)

    monkeypatch.setattr(native_global, "_stats", drifted_stats)
    monkeypatch.setattr(flatboi, "solve_batch", out_of_steps)
    if second == "does not unroll":
        monkeypatch.setattr(native_global, "_unrolled_seed", lambda *args, **kwargs: None)
    receipt, _, summary, _, _, _, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    piece = receipt["pieces"][0]
    assert receipt["fallback"] == [] and piece["holes"] == 1
    if second == "better":
        assert piece["initialization"] == "unroll" and piece["converged"]
        assert piece["scale_retry"]["kept"] == "unroll"
    else:
        # The first map is the one that stays: never worse than before the second solve.
        assert piece["initialization"] == "LSCM" and not piece["converged"]
        assert piece["scale_retry"]["kept"] == "LSCM"
        assert len(solves) == (1 if second == "does not unroll" else 2)
    assert piece["scale_retry"]["edge_stretch_p50"] == off["p50"]
    assert sorted(piece["scale_retry"]) == [
        "edge_stretch_p01",
        "edge_stretch_p50",
        "edge_stretch_p99",
        "kept",
    ]
    assert summary["coverage_fraction"] == pytest.approx(1.0)


def test_a_converged_or_in_scale_lscm_map_is_not_solved_again(tmp_path, monkeypatch, flatboi_app):  # noqa: F811
    from winding_field.flattening import flatboi

    vertices, faces = curved_sheet()
    vertices, faces = punch(vertices, faces, [20 * 60 + 28], 3.5)
    solve, solves = flatboi.solve_batch, []

    def out_of_steps(items, *args, **kwargs):
        solves.append(len(items[0][1]) > 2)
        uvs, solver = solve(items, *args, **kwargs)
        return uvs, dict(solver, converged=False)

    monkeypatch.setattr(flatboi, "solve_batch", out_of_steps)
    receipt, _, _, _, _, _, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    assert sum(solves) == 1 and "scale_retry" not in receipt["pieces"][0]


@pytest.mark.parametrize("collapsed", [False, True])
def test_a_disk_map_made_because_the_holes_failed_is_gated_and_names_the_error(
    tmp_path,
    monkeypatch,
    flatboi_app,  # noqa: F811
    collapsed,
):
    # 175A W -81: the hole-keeping cut raised, the piece was cut to a disk through its
    # 13,000 holes without a word, and the collapsed map was accepted as the main sheet.
    from winding_field.flattening import native_global

    vertices, faces = curved_sheet()
    vertices, faces = punch(vertices, faces, [20 * 60 + 28], 3.5)

    def refuse(*args, **kwargs):
        raise ValueError("refused for the test")

    stats = native_global._stats

    def collapsed_stats(*args):
        result = stats(*args)
        result["edge_stretch"].update(p01=0.002, p99=18.1)
        return result

    monkeypatch.setattr(native_global, "_keep_holes", refuse)
    if collapsed:
        monkeypatch.setattr(native_global, "_stats", collapsed_stats)
    receipt, _, summary, _, _, _, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    if collapsed:
        assert receipt["pieces"] == [] and len(receipt["fallback"]) == 1
        reason = receipt["fallback"][0]["reason"]
        assert reason.startswith("whole-sheet map is distorted as a disk (edge stretch p01 0.002")
        assert reason.endswith("; holes not kept: refused for the test")
    else:
        # A sound disk map is still taken, and the receipt says why the hole was cut.
        piece = receipt["pieces"][0]
        assert receipt["fallback"] == [] and piece["holes_error"] == "refused for the test"
        assert piece["holes"] == 0 and piece["seam_vertex_copies"] > 0
    assert summary["mapped_faces"] == len(faces)


def test_a_piece_whose_handles_were_not_cut_goes_to_charts_not_to_a_disk(
    tmp_path,
    monkeypatch,
    flatboi_app,  # noqa: F811
):
    # 175A W -81 again: the handle search cut none of its 118 handles, the cut that keeps
    # the holes then failed, and the disk cut through the handles collapsed the map.
    from winding_field.flattening import handles, native_global

    vertices, faces = curved_sheet()
    vertices, faces = punch(vertices, faces, [20 * 60 + 28], 3.5)

    def none_cut(v, f, check=None, **kwargs):
        report = dict(genus=2, loops=0, loop_length=[], seam_length=0.0, rounds=[], genus_left=2)
        return np.zeros(len(f), bool), report

    def broken(*args, **kwargs):
        raise ValueError("refused for the test")

    monkeypatch.setattr(handles, "handle_collars", none_cut)
    monkeypatch.setattr(native_global, "_minimal_cut", broken)
    receipt, _, summary, _, _, _, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    assert receipt["pieces"] == [] and len(receipt["fallback"]) == 1
    assert receipt["fallback"][0]["reason"] == (
        "no whole-sheet seed: 2 of 2 handles were not cut (refused for the test)"
    )
    assert summary["mapped_faces"] == len(faces)


def test_closed_winding_with_a_hole_is_cut_once_and_keeps_the_hole(tmp_path, flatboi_app):  # noqa: F811
    vertices, faces = cylinder()
    vertices, faces = punch(vertices, faces, [10 * 48 + 7], 3.0)
    receipt, _, summary, charts, _, _, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    piece = receipt["pieces"][0]
    assert receipt["fallback"] == [] and piece["euler_characteristic"] == -1
    assert piece["holes"] == 1 and piece["seam_vertex_copies"] > 0  # only the wrap is cut
    assert 0.97 < piece["edge_stretch"]["p01"] and piece["edge_stretch"]["p99"] < 1.03
    assert summary["coverage_fraction"] == pytest.approx(1.0)
    assert raster_counts(charts)[3] == 0


def test_irregular_contacts_are_split_and_the_sheet_stays_whole(tmp_path, flatboi_app):  # noqa: F811
    nu = 60
    vertices, faces = curved_sheet(nu=nu, nv=40)
    # A fin: a third face on an interior edge.
    a, b = 13 * nu + 30, 13 * nu + 31
    fin = (vertices[a] + vertices[b]) / 2 + [0.0, 0.0, 0.3]
    fin[:2] += 0.02 * (fin[:2] - 60)
    vertices = np.vstack([vertices, fin])
    extra = [[a, b, len(vertices) - 1], faces[700]]  # and a duplicated face
    faces = np.vstack([faces, extra])
    faces[1500] = faces[1500][::-1]  # a flipped face
    # A pinched vertex: two fans that touch only there.
    pinch = 20 * nu + 20
    fan = np.flatnonzero((faces == pinch).any(1))
    middle = vertices[faces[fan]].mean(1) - vertices[pinch]
    fan = fan[np.argsort(np.arctan2(middle[:, 2], middle[:, 0] * -0.6 + middle[:, 1] * 0.8))]
    faces = np.delete(faces, [fan[0], fan[3]], axis=0)
    receipt, _, summary, charts, _, cuts, _ = flatten(tmp_path, bundle(tmp_path, vertices, faces))
    assert receipt["fallback"] == []
    assert receipt["repair"]["vertex_copies"] > 0 and receipt["repair"]["irregular_edges"] == 7
    pieces = sorted(receipt["pieces"], key=lambda piece: -piece["faces"])
    # The sheet is one map; only the fin, the flipped face and both duplicates left it.
    assert [piece["faces"] for piece in pieces] == [len(faces) - 4, 1, 1, 1, 1]
    assert pieces[0]["seam_vertex_copies"] == 0
    assert 0.97 < pieces[0]["edge_stretch"]["p01"] and pieces[0]["edge_stretch"]["p99"] < 1.03
    assert summary["coverage_fraction"] == pytest.approx(1.0) and cuts == 0
    assert summary["mapped_faces"] == len(faces)


def test_a_clean_mesh_is_not_changed_by_the_repair():
    from winding_field.flattening.native_global import _manifold_pieces

    _, faces = curved_sheet(nu=12, nv=9)
    faces = np.vstack([faces, faces[:4] + 500])  # a second, separate piece
    split, parent, groups, repair = _manifold_pieces(faces)
    used = np.unique(faces)
    np.testing.assert_array_equal(parent, used)
    np.testing.assert_array_equal(parent[split], faces)
    assert repair == {"vertex_copies": 0, "irregular_edges": 0}
    assert [len(group) for group in groups] == [len(faces) - 4, 4]


def test_pieces_that_cannot_be_flattened_whole_use_the_chart_route(
    tmp_path,
    monkeypatch,
    flatboi_app,  # noqa: F811
):
    from winding_field.flattening import native_sheet

    vertices, faces = curved_sheet(nu=20, nv=12)
    island = np.array([[150.0, 150, 50], [151, 150, 50], [150, 151, 50], [151, 151, 50.2]])
    faces = np.vstack([faces, np.array([[0, 1, 2], [1, 3, 2]]) + len(vertices)])
    cut_component = native_sheet.cut_component

    def refuse_small(v, f, check=None):
        if len(f) == 2:
            raise ValueError("refused for the test")
        return cut_component(v, f, check)

    monkeypatch.setattr(native_sheet, "cut_component", refuse_small)
    receipt, _, summary, charts, _, _, _ = flatten(
        tmp_path, bundle(tmp_path, np.vstack([vertices, island]), faces)
    )
    assert len(receipt["pieces"]) == 1 and len(receipt["fallback"]) == 1
    assert receipt["fallback"][0] == {
        "component": receipt["fallback"][0]["component"],
        "faces": 2,
        "reason": "refused for the test",
    }
    # The good sheet is still mapped whole; the other piece is reported, never dropped.
    assert summary["mapped_faces"] >= len(faces) - 2


def test_sheet_scope_settings_key_only_when_enabled_and_needs_slim():
    from winding_field.native_pipeline import _settings

    default = _settings({})
    assert "flattening_scope" not in default and "scope" not in default["parameterizer"]
    assert _settings({"flattening_scope": None}) == default
    assert _settings({"flattening_scope": "charts"}) == default
    with pytest.raises(ValueError, match="requires flattening_method slim"):
        _settings({"flattening_scope": "sheet"})
    with pytest.raises(ValueError, match="charts or sheet"):
        _settings({"flattening_scope": "atlas"})


def test_sheet_settings_record_the_global_recipe(flatboi_app):  # noqa: F811
    from winding_field.native_pipeline import _settings

    settings = _settings({"flattening_method": "slim", "flattening_scope": "sheet"})
    assert settings["flattening_scope"] == "sheet"
    assert settings["parameterizer"]["scope"] == "sheet"
    assert settings["parameterizer"]["solver"] == "flatboi-slim"
    assert settings["parameterizer"]["repair"] == "split-irregular-edges"
    assert settings["parameterizer"]["cut"] == "holes-kept-igl-cut-to-disk"
    assert settings != _settings({"flattening_method": "slim"})


def test_render_ct_sheet_scope_renders_and_resumes(tmp_path, monkeypatch, flatboi_app):  # noqa: F811
    from test_native_geometry import plane_bundle
    from test_native_render import analytic_ct
    from winding_field import scroll
    import winding_field.workflow as workflow

    mesh = plane_bundle(tmp_path, nx=9, ny=7)
    volume = analytic_ct(tmp_path)
    monkeypatch.setattr(workflow, "open_volume", lambda config: volume.thing)
    args = scroll._parser().parse_args(
        [
            "render-ct",
            "--mesh",
            str(mesh),
            "--source",
            "unused",
            "--render-pitch-um",
            "0.5",
            "--chart-faces",
            "16",
            "--flattening-scope",
            "sheet",
            "--output",
            str(tmp_path / "out"),
        ]  # fmt: skip
    )
    result = scroll.render_ct(args)
    assert result["status"] == "COMPLETE" and result["coverage_fraction"] == 1.0
    assert result["sheet_flatten"]["fallback"] == []
    assert sum(c["counts"]["ambiguous_xyz"] for c in result["components"]) == 0
    identity = json.loads((tmp_path / "out" / "IDENTITY.json").read_text())
    assert identity["settings"]["flattening_scope"] == "sheet"
    level = json.loads((tmp_path / "out" / "LEVEL.json").read_text())
    assert level["sheet_flatten"]["pieces"][0]["converged"] in (True, False)
    assert (
        scroll.render_ct(args)["status"] == "COMPLETE"
    )  # completed output is verified, not redone
    args.flattening_scope = "charts"
    with pytest.raises(ValueError, match="identity"):
        scroll.render_ct(args)


def _render_args(tmp_path, *extra):
    from test_native_geometry import plane_bundle
    from winding_field import scroll

    mesh = plane_bundle(tmp_path, nx=5, ny=4)
    return scroll._parser().parse_args(
        ["render-ct", "--mesh", str(mesh), "--source", "unused", "--render-pitch-um", "0.5",
         "--output", str(tmp_path / "out"), *extra]
    )  # fmt: skip


@pytest.mark.parametrize(
    "extra,want",
    [
        ((), "sheet"),
        (("--flattening-scope", "charts"), None),
        (("--flattening-method", "default"), None),
        (("--flattening-method", "slim", "--flattening-scope", "sheet"), "sheet"),
    ],
)
def test_render_ct_defaults_to_sheet_with_slim(tmp_path, monkeypatch, extra, want):
    import winding_field.native_pipeline as native_pipeline
    import winding_field.workflow as workflow
    from winding_field import scroll

    seen = {}

    def capture(reader, output, volume, config):
        seen.update(config)
        return dict(status="COMPLETE")

    monkeypatch.setattr(native_pipeline, "render_mesh", capture)
    monkeypatch.setattr(workflow, "open_volume", lambda config: _NoVolume())
    scroll.render_ct(_render_args(tmp_path, *extra))
    assert seen["flattening_scope"] == want


def test_render_ct_time_limit_defaults_to_twelve_hours_and_takes_an_extension(
    tmp_path, monkeypatch
):
    import winding_field.native_pipeline as native_pipeline
    import winding_field.workflow as workflow
    from winding_field import scroll

    seen = []
    monkeypatch.setattr(
        native_pipeline,
        "render_mesh",
        lambda reader, output, volume, config: seen.append(config) or dict(status="COMPLETE"),
    )
    monkeypatch.setattr(workflow, "open_volume", lambda config: _NoVolume())
    args = _render_args(tmp_path)
    scroll.render_ct(args)
    again = ["render-ct", "--mesh", args.mesh, "--source", "unused", "--render-pitch-um", "0.5",
             "--output", args.output]  # fmt: skip
    extended = [*again, "--surface-time-limit", "600", "--extra-surface-seconds", "90"]
    scroll.render_ct(scroll._parser().parse_args(extended))
    assert [c["surface_time_limit_s"] for c in seen] == [43200.0, 600.0]
    assert [c["extra_surface_seconds"] for c in seen] == [0.0, 90.0]
    # The extension is not a setting: the output's identity stays the one it was made with.
    # Checked with LSCM settings: SLIM ones exist only where Flatboi does (Linux x86_64).
    plain = dict(seen[1], flattening_method="default", flattening_scope=None)
    settings = native_pipeline._settings(plain)
    assert "extra_surface_seconds" not in settings
    assert settings == native_pipeline._settings(dict(plain, extra_surface_seconds=0.0))


def test_render_ct_main_sheet_only_is_an_opt_in_setting_of_the_sheet_scope(tmp_path, monkeypatch):
    import winding_field.native_pipeline as native_pipeline
    import winding_field.workflow as workflow
    from winding_field import scroll

    seen = []
    monkeypatch.setattr(
        native_pipeline,
        "render_mesh",
        lambda reader, output, volume, config: seen.append(config) or dict(status="COMPLETE"),
    )
    monkeypatch.setattr(workflow, "open_volume", lambda config: _NoVolume())
    args = _render_args(tmp_path)
    scroll.render_ct(args)
    only = ["render-ct", "--mesh", args.mesh, "--source", "unused", "--render-pitch-um", "0.5",
            "--output", args.output, "--main-sheet-only"]  # fmt: skip
    scroll.render_ct(scroll._parser().parse_args(only))
    assert "main_sheet_only" not in seen[0] and seen[1]["main_sheet_only"] is True
    # Outside the sheet scope it is refused, and off it leaves the settings as they were.
    assert native_pipeline._settings({"main_sheet_only": False}) == native_pipeline._settings({})
    with pytest.raises(ValueError, match="requires flattening_scope sheet"):
        native_pipeline._settings({"main_sheet_only": True})
    with pytest.raises(ValueError, match="must be a boolean"):
        native_pipeline._settings({"main_sheet_only": 1})


def test_main_sheet_only_is_recorded_in_the_sheet_settings_only_when_enabled(
    flatboi_app,  # noqa: F811
):
    from winding_field.native_pipeline import _settings

    # Recorded only when enabled, so every other output keeps its identity.
    sheet = {"flattening_method": "slim", "flattening_scope": "sheet"}
    settings = _settings(sheet)
    assert _settings(dict(sheet, main_sheet_only=False)) == settings
    assert _settings(dict(sheet, main_sheet_only=True)) == dict(settings, main_sheet_only=True)
    with pytest.raises(ValueError, match="must be a boolean"):
        _settings(dict(sheet, main_sheet_only=1))


def test_render_ct_main_sheet_only_renders_the_largest_piece_and_reports_the_rest(
    tmp_path,
    monkeypatch,
    flatboi_app,  # noqa: F811
):
    from test_native_render import analytic_ct
    from winding_field import scroll
    import winding_field.workflow as workflow

    # Two flat pieces, the larger one second: 2 * 8 * 6 and 2 * 3 * 3 faces of area 1/2.
    # Flat in z like plane_bundle: their outlines fall on pixel borders, so no TIFXYZ cell
    # straddles one (such a cell is left out and makes the level PARTIAL).
    large = np.array([[x, y, 4.0] for y in range(1, 8) for x in range(2, 11)], float)
    small = np.array([[x, y, 8.0] for y in range(1, 5) for x in range(2, 6)], float)
    faces = np.concatenate([grid_faces(4, 4), grid_faces(9, 7) + len(small)])
    mesh = bundle(tmp_path, np.concatenate([small, large]), faces)
    volume = analytic_ct(tmp_path)
    monkeypatch.setattr(workflow, "open_volume", lambda config: volume.thing)

    def render(output, *extra):
        argv = ["render-ct", "--mesh", str(mesh), "--source", "unused", "--no-ct-texture",
                "--render-pitch-um", "0.5", "--chart-faces", "16", "--flattening-scope", "sheet",
                "--output", str(tmp_path / output), *extra]  # fmt: skip
        args = scroll._parser().parse_args(argv)
        return args, scroll.render_ct(args)

    _, full = render("full")
    assert full["status"] == "COMPLETE" and len(full["components"]) == 2
    assert "skipped" not in full["sheet_flatten"] and "main_sheet_only" not in full
    args, result = render("main", "--main-sheet-only")
    assert result["status"] == "COMPLETE" and result["target_met"] is True
    assert scroll.render_short(result) is None
    assert result["main_sheet_only"] is True and len(result["components"]) == 1
    (piece,) = result["sheet_flatten"]["pieces"]
    assert piece["faces"] == 96 and result["sheet_flatten"]["fallback"] == []
    assert result["sheet_flatten"]["skipped"] == dict(pieces=1, faces=18, area=pytest.approx(9.0))
    # The level-wide fraction stays honest; the target is met on the main piece.
    assert result["coverage_fraction"] == pytest.approx(48 / 57)
    assert result["selected_area"] == pytest.approx(48.0)
    assert result["selected_coverage_fraction"] == pytest.approx(1.0)
    assert result["components"][0]["tifxyz"]["status"] == "WRITTEN"
    level = json.loads((tmp_path / "main" / "LEVEL.json").read_text())
    assert level["sheet_flatten"]["skipped"]["pieces"] == 1 and level["main_sheet_only"] is True
    identity = json.loads((tmp_path / "main" / "IDENTITY.json").read_text())
    assert identity["settings"]["main_sheet_only"] is True
    assert scroll.render_ct(args)["status"] == "COMPLETE"  # verified, not redone
    args.main_sheet_only = False
    with pytest.raises(ValueError, match="identity"):
        scroll.render_ct(args)


class _NoVolume:
    remote = False

    def close(self):
        pass


@pytest.mark.parametrize(
    "result,code,message",
    [
        (dict(status="COMPLETE", coverage_fraction=1.0, coverage_target=1.0, target_met=True), 0,
         None),
        (dict(status="PARTIAL", coverage_fraction=0.125, coverage_target=1.0, target_met=False,
              elapsed_s=1800.0), 4, "only 12.5% of the mesh area was flattened"),
        (dict(status="PARTIAL", coverage_fraction=0.5, selected_coverage_fraction=0.25,
              coverage_target=1.0, target_met=False, elapsed_s=10.0), 4,
         "only 25.0% of the main sheet area was flattened"),
        (dict(status="PAUSED", reason="TIME_LIMIT", elapsed_s=1800.0), 4, "TIME_LIMIT"),
        (dict(status="PAUSED", reason="TIME_LIMIT", elapsed_s=43200.5, time_limit_s=43200.0), 4,
         "(time limit 43200 s). Repeat the same command with --extra-surface-seconds N"),
        (dict(status="PAUSED", reason="STOP", elapsed_s=12.0, time_limit_s=43200.0), 4,
         "render paused (STOP) before the level finished: no LEVEL.json; components already "
         "published are kept"),
        # A full map without CT contrast is PARTIAL but not short of its coverage target.
        (dict(status="PARTIAL", coverage_fraction=1.0, coverage_target=1.0, target_met=True), 0,
         None),
    ],
)  # fmt: skip
def test_render_ct_fails_loudly_when_short_of_coverage(
    tmp_path, monkeypatch, capsys, result, code, message
):
    from winding_field import scroll

    monkeypatch.setattr(scroll, "render_ct", lambda args: result)
    argv = ["render-ct", "--mesh", str(tmp_path), "--source", "unused", "--render-pitch-um", "1", "--output",
            str(tmp_path / "out")]  # fmt: skip
    assert scroll.main(argv) == code
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == result["status"]
    if message:
        assert "WARNING" in captured.err and message in captured.err
    else:
        assert "WARNING" not in captured.err
