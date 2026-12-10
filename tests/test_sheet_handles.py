"""Handles of a sheet piece are cut out along short loops and the piece stays whole.

A piece with tunnels through it used to be cut to a disk through every tunnel, and its
whole-sheet map collapsed. These tests build a sheet with holes and bent tubes (one handle
each) and check the loops, the faces set aside and the receipt of the whole-sheet route.
"""

import numpy as np
import pytest

from test_native_sheet_rows import run, seeded_solve  # noqa: F401
from test_native_sheet_scope import bundle


def tunnel_sheet(n=60, holes=6, arches=3, hole=2, seed=0, long=1.0):
    """Grid sheet with square holes and ``arches`` tubes that each join two of its holes."""
    rng = np.random.default_rng(seed)
    nx, ny = int(n * long), n
    idx = np.arange(nx * ny).reshape(nx, ny)
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    v = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(nx * ny)]).astype(float)
    alive = np.ones((nx - 1, ny - 1), bool)
    taken = np.zeros((nx, ny), bool)
    taken[:4] = taken[-4:] = True
    taken[:, :4] = taken[:, -4:] = True

    def place(w, h):
        for _ in range(10000):
            i, j = int(rng.integers(4, nx - w - 4)), int(rng.integers(4, ny - h - 4))
            if not taken[i - 3 : i + w + 4, j - 3 : j + h + 4].any():
                taken[i - 3 : i + w + 4, j - 3 : j + h + 4] = True
                return i, j
        raise RuntimeError("no room")

    def rim(i, j, k):
        a = [(i + t, j) for t in range(k)] + [(i + k, j + t) for t in range(k)]
        return a + [(i + k - t, j + k) for t in range(k)] + [(i, j + k - t) for t in range(k)]

    more_v, more_f = [], []
    for _ in range(arches):
        gap, rings = 4, 6
        i, j = place(2 * hole + gap, hole)
        alive[i : i + hole, j : j + hole] = False
        i2 = i + hole + gap
        alive[i2 : i2 + hole, j : j + hole] = False
        ra = rim(i, j, hole)
        rb = [(i2 + hole - (p - i), q) for p, q in ra]  # mirrored, so the tube is orientable
        prev = [idx[p] for p in ra]
        for r in range(1, rings + 1):
            t = r / rings
            if r == rings:
                cur = [idx[p] for p in rb]
            else:
                # Half a torus: each rim point turns about the axis midway between the holes.
                start = np.array(ra, float)
                middle = i + hole + gap / 2
                reach = middle - start[:, 0]
                first = nx * ny + len(more_v)
                cur = list(range(first, first + len(ra)))
                more_v.extend(
                    np.column_stack(
                        [
                            middle - reach * np.cos(np.pi * t),
                            start[:, 1],
                            reach * np.sin(np.pi * t),
                        ]
                    ).tolist()
                )
            for a in range(len(ra)):
                b = (a + 1) % len(ra)
                more_f += [[prev[a], prev[b], cur[a]], [prev[b], cur[b], cur[a]]]
            prev = cur
    for _ in range(holes):
        i, j = place(hole, hole)
        alive[i : i + hole, j : j + hole] = False
    ii, jj = np.nonzero(alive)
    a, b, c, d = idx[ii, jj], idx[ii + 1, jj], idx[ii + 1, jj + 1], idx[ii, jj + 1]
    f = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    if more_f:
        v = np.concatenate([v, np.asarray(more_v)])
        f = np.concatenate([f, np.asarray(more_f, np.int64)])
    used, inverse = np.unique(f, return_inverse=True)
    return v[used], inverse.reshape(-1, 3).astype(np.int64)


@pytest.fixture
def relaxed_solve(monkeypatch):
    """Flatboi's place is taken by libigl's own SLIM, so the stretch gates see a real map."""
    import igl

    from winding_field.flattening import flatboi, patches

    def solve(items, app_run, **kw):
        maps = []
        for vertices, faces, seed in items:
            faces = np.asarray(faces).astype(np.int32)
            data = igl.slim_precompute(
                np.asfortranarray(vertices, dtype=float),
                np.asfortranarray(faces),
                np.asfortranarray(seed, dtype=float),
                igl.SYMMETRIC_DIRICHLET,
                np.zeros(0, np.int32),
                np.zeros((0, 2), order="F"),
                0.0,
            )
            maps.append(np.ascontiguousarray(igl.slim_solve(data, 30)[:, :2]))
        return maps, dict(steps=30, converged=True)

    monkeypatch.setattr(flatboi, "resolve_app_run", lambda app_run, offline=False: "libigl")
    monkeypatch.setattr(patches, "check_flatboi", lambda app_run, mode: {"app_run": app_run})
    monkeypatch.setattr(flatboi, "smoke_test", lambda app_run: None)
    monkeypatch.setattr(flatboi, "solve_batch", solve)


def genus(faces):
    import igl

    rims = len(igl.boundary_loop_all(faces))
    return (2 - int(igl.euler_characteristic(faces)) - rims) // 2, rims


def test_edges_on_a_cycle_are_told_from_bridges():
    from winding_field.flattening.handles import _on_cycle

    # A triangle 0-1-2, a tail 2-3-4, a doubled edge 4-5 and a self loop at 5.
    a = np.array([0, 1, 2, 2, 3, 4, 4, 5])
    b = np.array([1, 2, 0, 3, 4, 5, 5, 5])
    found = _on_cycle(7, a, b, np.random.default_rng(0))
    assert found.tolist() == [True, True, True, False, False, True, True, False]


def test_each_handle_is_cut_along_a_short_loop_and_the_piece_stays_whole():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from winding_field.flattening.handles import cut_handles

    vertices, faces = tunnel_sheet()
    assert genus(faces) == (3, 7)
    v, f, parent, report = cut_handles(vertices, faces)
    assert report["genus"] == 3 and report["loops"] == 3 and report["genus_left"] == 0
    assert np.array_equal(parent[f], faces) and np.array_equal(v, vertices[parent])
    # A loop adds two rims, or one when it runs through a hole.
    left, rims = genus(f)
    assert left == 0 and 7 + 3 <= rims <= 7 + 2 * 3
    graph = coo_matrix((np.ones(f.size), (f.ravel(), np.roll(f, -1, axis=1).ravel())))
    assert connected_components(graph, directed=False)[0] == 1
    # A tube of 2 x 2 cells is 8 edges around; no loop runs through a tube and back.
    assert max(report["loop_length"]) < 12


def test_sites_are_found_when_the_first_vertex_is_shut_in():
    # On PHerc0175A the first vertex of the main piece had links only to the closed outline:
    # the single root reached nothing and no handle was found at any radius.
    from winding_field.flattening.handles import _Surface

    vertices, faces = tunnel_sheet()
    surface = _Surface(vertices, faces, np.inf)
    start = int(surface.node[np.flatnonzero(~surface.blocked[surface.node])[0]])
    assert len(surface.sites()) > 0
    row = slice(surface.graph.indptr[start], surface.graph.indptr[start + 1])
    for x in surface.graph.indices[row].tolist():
        surface.block(x)
    assert len(surface.sites()) > 0


def strap_sheet(n=24):
    """Grid sheet with two holes and a one-face-wide strap that arches from one to the other."""
    idx = np.arange(n * n).reshape(n, n)
    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(n * n)]).astype(float)
    alive = np.ones((n - 1, n - 1), bool)
    alive[6:8, 10:12] = alive[14:16, 10:12] = False
    ii, jj = np.nonzero(alive)
    a, b, c, d = idx[ii, jj], idx[ii + 1, jj], idx[ii + 1, jj + 1], idx[ii, jj + 1]
    f = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    # From the rim edge (8,10)-(8,11) of one hole over the sheet to (14,10)-(14,11) of the other.
    rungs = [(idx[8, 10], idx[8, 11])]
    for x in np.linspace(8, 14, 8)[1:-1]:
        rungs.append((len(v), len(v) + 1))
        z = 2.0 * np.sin(np.pi * (x - 8) / 6)
        v = np.concatenate([v, [[x, 10.0, z], [x, 11.0, z]]])
    rungs.append((idx[14, 10], idx[14, 11]))
    strap = []
    for (p0, p1), (q0, q1) in zip(rungs[:-1], rungs[1:]):
        strap += [[p0, p1, q1], [p0, q1, q0]]
    used, inverse = np.unique(np.concatenate([f, np.asarray(strap, np.int64)]), return_inverse=True)
    return v[used], inverse.reshape(-1, 3).astype(np.int64)


def test_a_handle_that_runs_from_hole_to_hole_gets_its_collar():
    # A strap between two holes is a handle whose shortest loop has both ends on a rim.
    from winding_field.flattening.handles import cut_handles, handle_collars

    vertices, faces = strap_sheet()
    assert genus(faces) == (1, 2)
    _, _, _, report = cut_handles(vertices, faces)
    assert report["loops"] == 1 and report["genus_left"] == 0
    assert len(report["loop_vertices"][0]) >= 2
    aside, _ = handle_collars(vertices, faces)
    assert 0 < aside.sum() < 12
    left = faces[~aside]
    assert genus(np.unique(left, return_inverse=True)[1].reshape(-1, 3))[0] == 0


def test_a_piece_without_handles_is_left_alone():
    from winding_field.flattening.handles import cut_handles, handle_collars

    vertices, faces = tunnel_sheet(arches=0)
    v, f, parent, report = cut_handles(vertices, faces)
    assert report["genus"] == 0 and report["loops"] == 0 and f is not None
    assert np.array_equal(f, faces) and np.array_equal(parent, np.arange(len(vertices)))
    aside, _ = handle_collars(vertices, faces)
    assert not aside.any()


def test_a_piece_with_no_inner_edge_has_no_handles(tmp_path, relaxed_solve):
    from winding_field.flattening.handles import handle_collars

    # One triangle, and two that share an edge whose ends are both on the rim: a level has
    # thousands of such slivers next to its sheet.
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    for faces in ([[0, 1, 2]], [[0, 1, 2], [1, 3, 2]]):
        aside, report = handle_collars(points[: np.max(faces) + 1], np.asarray(faces))
        assert not aside.any() and report["genus"] == 0 and report["loops"] == 0
    vertices, faces = tunnel_sheet()
    sliver = np.array([[0.0, 0, 50], [1, 0, 50], [0, 1, 50]])
    both = np.concatenate([faces, [[len(vertices), len(vertices) + 1, len(vertices) + 2]]])
    root = bundle(tmp_path, np.concatenate([vertices, sliver]), both)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    assert sum(c[3] for c in charts) == len(both)
    assert max(p["handles"]["loops"] for p in receipt["pieces"] if p["handles"]) == 3


def test_a_handle_wider_than_the_last_radius_is_cut_along_its_shortest_loop(monkeypatch):
    # PHerc0175A W -81: 3 of 118 handles had no loop within 256 edges (wraps touching along
    # a band), were left in the piece, and the cut that keeps the holes then broke it.
    from winding_field.flattening import handles
    from winding_field.flattening.native_global import _part

    vertices, faces = tunnel_sheet()
    monkeypatch.setattr(handles, "DOUBLINGS", 0)
    # One edge of radius sees no loop around a tube of 8 edges.
    v, f, parent, report = handles.cut_handles(vertices, faces, radius_edges=1)
    assert report["rounds"][0]["found"] == 0 and np.isinf(report["rounds"][1]["radius"])
    assert report["loops"] == 3 and report["genus_left"] == 0 and report["loop_long"] == [True] * 3
    assert genus(f)[0] == 0 and max(report["loop_length"]) < 12
    aside, report = handles.handle_collars(vertices, faces, radius_edges=1)
    assert report["long_loops"] == 3
    # No collar around such a loop: only the faces at the loop itself leave the piece
    # (8 edges around a tube, at most 6 faces at each of its vertices).
    assert 0 < aside.sum() <= 3 * 8 * 6
    _, kept, _, _ = _part(vertices, faces, np.flatnonzero(~aside))
    assert genus(kept)[0] == 0


def test_the_faces_around_each_tunnel_leave_a_piece_with_only_holes():
    from winding_field.flattening.handles import handle_collars
    from winding_field.flattening.native_global import _part

    vertices, faces = tunnel_sheet()
    aside, report = handle_collars(vertices, faces)
    assert report["loops"] == 3 and 0 < aside.sum() < 0.1 * len(faces)
    _, kept, _, rows = _part(vertices, faces, np.flatnonzero(~aside))
    assert genus(kept)[0] == 0
    assert len(rows) > 0.9 * len(faces)


def test_a_sheet_with_handles_is_flattened_whole_and_the_tunnels_apart(tmp_path, relaxed_solve):
    vertices, faces = tunnel_sheet()
    root = bundle(tmp_path, vertices, faces)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    assert receipt["fallback"] == []
    (piece,) = receipt["pieces"]
    assert piece["handles"]["loops"] == 3 and piece["handles"]["genus_left"] == 0
    assert piece["aside_faces"] > 0 and piece["faces"] + piece["aside_faces"] == len(faces)
    assert piece["holes"] >= 6
    # Every face is in exactly one chart; the tunnels are components of their own.
    assert sum(c[3] for c in charts) == len(faces)
    components = {c[1] for c in charts}
    assert piece["component"] in components and len(components) > 1
    sheet_faces = sum(c[3] for c in charts if c[1] == piece["component"])
    assert sheet_faces == piece["faces"]
    # Main only: the same sheet, and the tunnels are counted instead of flattened.
    alone, main_charts, _, _ = run(tmp_path, root, "main", main_only=True)
    (main,) = alone["pieces"]
    assert main_charts == [c for c in charts if c[1] == piece["component"]]
    assert main.pop("aside_area") == pytest.approx(
        sum(c[2] for c in charts if c[1] != piece["component"])
    )
    assert main == piece
    assert alone["skipped"] == dict(
        pieces=0, faces=piece["aside_faces"], area=alone["skipped"]["area"]
    )
    assert alone["skipped"]["area"] > 0


def test_a_folded_first_seed_is_replaced_by_the_capped_mean_value_map(monkeypatch):
    from winding_field.flattening import native_global as sheet

    vertices, faces = tunnel_sheet()
    monkeypatch.setattr(sheet, "_planar_seed", lambda cut, drop=False: None)
    monkeypatch.setattr(sheet, "_unrolled_seed", lambda cut, drop=None, umbilicus=None: None)
    made = sheet._prepare(vertices, faces, True, sheet._unchecked)
    assert "error" not in made and made["minimal"]
    assert made["initialization"]["capped_holes"] == made["topology"]["holes"] >= 6
    cut, seed = made["cut"], made["seed"]
    assert len(seed) == len(cut["vertices"])
    corners = seed[cut["faces"]]
    edge_a, edge_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    assert (edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0] > 0).all()


def rolled(vertices, turn=300.0, spiral=0.1):
    """Bend a flat sheet into ``turn`` degrees of a spiral around the y axis."""
    x = vertices[:, 0] - vertices[:, 0].min()
    angle = np.radians(turn) * x / x.max()
    radius = x.max() / np.radians(turn) * (1 + spiral * angle) + vertices[:, 2]
    return np.column_stack([radius * np.cos(angle), vertices[:, 1], radius * np.sin(angle)])


def closed_wrap(**sheet):
    """A sheet rolled into a full turn, its last column of vertices joined to the first."""
    flat, faces = tunnel_sheet(long=2.0, **sheet)
    last = flat[:, 0].max()
    on_grid = flat[:, 2] == 0
    first = np.flatnonzero(on_grid & (flat[:, 0] == 0))
    final = np.flatnonzero(on_grid & (flat[:, 0] == last))
    first, final = first[np.argsort(flat[first, 1])], final[np.argsort(flat[final, 1])]
    a, b, c, d = final[:-1], first[:-1], first[1:], final[1:]
    joint = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    vertices = rolled(flat, turn=360 * last / (last + 1), spiral=0.0)
    return vertices, np.concatenate([faces, joint])


def flat_domain(vertices, faces):
    import igl

    return dict(
        vertices=vertices,
        faces=faces,
        parent=np.arange(len(vertices)),
        boundary=igl.boundary_loop(faces).astype(np.int64),
    )


def test_a_patch_near_the_axis_does_not_stop_the_unroll():
    # 175A W -100, W -106: one small patch close to the fitted axis, where the angle has no
    # meaning, failed the angle check and the whole level went to charts.
    from winding_field.flattening import native_global as sheet

    flat, faces = tunnel_sheet(arches=0, long=2.0)
    vertices = rolled(flat)
    patch = (flat[:, 0] >= flat[:, 0].max() - 3) & (np.abs(flat[:, 1] - flat[:, 1].mean()) < 4)
    angle = np.random.default_rng(1).uniform(-np.pi, np.pi, patch.sum())
    vertices[patch, 0], vertices[patch, 2] = 5 * np.cos(angle), 5 * np.sin(angle)
    uv, initialization, rows = sheet._unrolled_seed(flat_domain(vertices, faces))
    assert initialization["method"] == "unroll"
    # Only faces at the patch leave the piece.
    gone = np.setdiff1d(np.arange(len(faces)), rows)
    assert 0 < len(gone) < 40 and patch[faces[gone]].any(1).all()


def test_far_vertices_cut_off_by_a_patch_near_the_axis_follow_their_neighbours():
    # 175A W -89, W -91: the patch near the axis cut a few far vertices off from the rest.
    from winding_field.flattening import native_global as sheet

    flat, faces = tunnel_sheet(n=100, arches=0, long=2.0)
    vertices = rolled(flat)
    top = flat[:, 0].max()
    # A thin wall of vertices pulled in towards the axis around a corner of the sheet.
    patch = (flat[:, 0] == top - 6) & (flat[:, 1] <= 8)
    patch |= (flat[:, 0] >= top - 6) & (flat[:, 1] == 8)
    corner = (flat[:, 0] > top - 6) & (flat[:, 1] < 8)
    vertices[patch, 0] *= 0.4
    vertices[patch, 2] *= 0.4
    uv, initialization, rows = sheet._unrolled_seed(flat_domain(vertices, faces))
    assert initialization["method"] == "unroll"
    # Only faces at the wall leave the piece; the corner behind it stays.
    gone = [] if rows is None else np.setdiff1d(np.arange(len(faces)), rows)
    assert len(gone) < 0.05 * len(faces) and not corner[faces[gone]].all(1).any()


def test_a_wrap_is_unrolled_around_its_axis_without_drift():
    from winding_field.flattening import native_global as sheet

    flat, faces = tunnel_sheet(arches=0, long=2.0)
    cut = flat_domain(rolled(flat), faces)
    uv, initialization, rows = sheet._unrolled_seed(cut)
    assert initialization["method"] == "unroll" and rows is None
    assert abs(initialization["angle_degrees"] - 300) < 3
    assert abs(abs(initialization["axis"][1]) - 1) < 1e-6
    stretch = sheet._stats(cut["vertices"], faces, uv)["edge_stretch"]
    assert stretch["p01"] > 0.95 and stretch["p99"] < 1.05


def test_a_closed_wrap_and_a_flat_sheet_are_not_unrolled():
    from winding_field.flattening import native_global as sheet

    flat, faces = tunnel_sheet(arches=0)
    assert sheet._unrolled_seed(flat_domain(flat, faces)) is None
    # A tube: the last column of a grid joined to the first.
    n, m = 40, 12
    index = np.arange(n * m).reshape(n, m)
    a, b = index[:, :-1].ravel(), np.roll(index, -1, axis=0)[:, :-1].ravel()
    tube = np.concatenate([np.column_stack([a, b, b + 1]), np.column_stack([a, b + 1, a + 1])])
    angle = 2 * np.pi * (np.arange(n * m) // m) / n
    points = np.column_stack([5 * np.cos(angle), np.arange(n * m) % m, 5 * np.sin(angle)])
    assert sheet._unrolled_seed(flat_domain(points, tube)) is None


def test_a_folded_first_seed_gives_way_to_the_unrolled_one(monkeypatch):
    from winding_field.flattening import native_global as sheet

    flat, faces = tunnel_sheet(long=2.0)
    vertices = rolled(flat)
    made = sheet._prepare(vertices, faces, True, sheet._unchecked)
    assert made["initialization"]["method"] == "LSCM"
    monkeypatch.setattr(sheet, "_planar_seed", lambda cut, drop=False: None)
    made = sheet._prepare(vertices, faces, True, sheet._unchecked)
    assert "error" not in made and made["minimal"]
    assert made["initialization"]["method"] == "unroll"
    assert made["handles"]["loops"] == 3 and made["topology"]["holes"] >= 6
    # Asked for alone, the unrolled map is all there is: a flat sheet has none.
    again = sheet._prepare(vertices, faces, True, sheet._unchecked, True)
    assert again["initialization"]["method"] == "unroll"
    assert "error" in sheet._prepare(*tunnel_sheet(arches=0), True, sheet._unchecked, True)


def test_a_stretched_solve_is_run_again_from_the_unrolled_map(tmp_path, relaxed_solve, monkeypatch):
    from winding_field.flattening import flatboi

    solve, calls = flatboi.solve_batch, []

    def drifted(items, app_run, **kw):
        calls.append(len(items))
        if len(calls) == 1:
            # What a solve that ran out of steps leaves: a valid map, far too stretched.
            return [seed * [4.0, 0.25] for _, _, seed in items], dict(steps=30, converged=False)
        return solve(items, app_run, **kw)

    monkeypatch.setattr(flatboi, "solve_batch", drifted)
    flat, faces = tunnel_sheet(long=2.0)
    root = bundle(tmp_path, rolled(flat), faces)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    assert len(calls) >= 2 and receipt["fallback"] == []
    (piece,) = receipt["pieces"]
    assert piece["initialization"] == "unroll" and piece["handles"]["loops"] == 3
    assert sum(c[3] for c in charts) == len(faces)


@pytest.mark.parametrize("failure", ["native", "folded"])
def test_a_failed_lscm_solve_is_run_again_from_the_unrolled_map(
    tmp_path, relaxed_solve, monkeypatch, failure
):
    # 175A W -106, -117, -126: a drifted LSCM seed made PaStiX stop on a negative diagonal
    # (or SLIM end folded) and the piece went to charts; the unrolled map is a second start.
    from winding_field.flattening import flatboi

    solve, calls = flatboi.solve_batch, []

    def failing(items, app_run, **kw):
        calls.append(len(items))
        if len(calls) == 1:
            if failure == "native":
                raise RuntimeError("Flatboi reported a negative diagonal term")
            return [seed * [-1.0, 1.0] for _, _, seed in items], dict(steps=30, converged=False)
        return solve(items, app_run, **kw)

    monkeypatch.setattr(flatboi, "solve_batch", failing)
    flat, faces = tunnel_sheet(long=2.0)
    root = bundle(tmp_path, rolled(flat), faces)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    # The first solve fails, the second starts from the unrolled map (then the aside charts).
    assert calls[:2] == [1, 1] and receipt["fallback"] == []
    (piece,) = receipt["pieces"]
    assert piece["initialization"] == "unroll"
    assert sum(c[3] for c in charts) == len(faces)


def test_a_failed_solve_that_does_not_unroll_goes_to_charts(tmp_path, relaxed_solve, monkeypatch):
    from winding_field.flattening import flatboi
    from winding_field.flattening import native_global as sheet

    def failing(items, app_run, **kw):
        raise RuntimeError("Flatboi reported a negative diagonal term")

    monkeypatch.setattr(flatboi, "solve_batch", failing)
    monkeypatch.setattr(sheet, "_unrolled_seed", lambda cut, drop=None, umbilicus=None: None)
    flat, faces = tunnel_sheet(long=2.0)
    root = bundle(tmp_path, rolled(flat), faces)
    receipt, _, _, _ = run(tmp_path, root, "out")
    assert receipt["pieces"] == []
    (fallback,) = receipt["fallback"]
    assert "negative diagonal" in fallback["reason"]


def test_a_rolled_sheet_with_handles_is_flattened_whole(tmp_path, relaxed_solve):
    flat, faces = tunnel_sheet(long=2.0)
    root = bundle(tmp_path, rolled(flat), faces)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    assert receipt["fallback"] == []
    (piece,) = receipt["pieces"]
    assert piece["handles"]["loops"] == 3 and piece["handles"]["genus_left"] == 0
    assert piece["faces"] + piece["aside_faces"] == len(faces)
    assert sum(c[3] for c in charts) == len(faces)


def test_the_ends_of_a_wrap_get_a_seam_and_its_holes_stay(monkeypatch):
    from winding_field.flattening import native_global as sheet

    vertices, faces = closed_wrap(arches=0)
    assert genus(faces) == (0, 8)
    cut, topology = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    assert topology["holes"] == 6 and 0 < topology["seam_duplicates"] < 70
    assert sheet._unrolled_seed(dict(cut, vertices=vertices, faces=faces)) is None
    uv, initialization, rows = sheet._unrolled_seed(cut)
    assert rows is None and abs(initialization["angle_degrees"] - 360) < 1
    stretch = sheet._stats(cut["vertices"], cut["faces"].astype(np.int64), uv)["edge_stretch"]
    assert stretch["p01"] > 0.95 and stretch["p99"] < 1.05
    # An end too short for LONG_RIM still goes once around the axis: it gets its seam
    # (175A W -124, W -126, where the inner end of a wrap is short).
    monkeypatch.setattr(sheet, "LONG_RIM", 2.0)
    _, short = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    assert short["holes"] == 6 and 0 < short["seam_duplicates"] < 70
    # Kept closed, the wrap is a ring: no seam, and one end counts as a hole.
    monkeypatch.setattr(sheet, "_axis_fit", lambda world, faces: None)
    _, ring = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    assert ring["holes"] == 7 and ring["seam_duplicates"] == 0


def test_a_closed_wrap_with_handles_is_flattened_whole(tmp_path, relaxed_solve):
    vertices, faces = closed_wrap()
    root = bundle(tmp_path, vertices, faces)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    assert receipt["fallback"] == []
    (piece,) = receipt["pieces"]
    assert piece["handles"]["loops"] == 3 and piece["handles"]["genus_left"] == 0
    assert piece["holes"] >= 6 and piece["seam_vertex_copies"] > 0
    assert piece["faces"] + piece["aside_faces"] == len(faces)
    assert sum(c[3] for c in charts) == len(faces)


def test_a_sheet_without_handles_gives_the_same_charts_as_before(tmp_path, seeded_solve):  # noqa: F811
    vertices, faces = tunnel_sheet(arches=0)
    root = bundle(tmp_path, vertices, faces)
    receipt, charts, _, _ = run(tmp_path, root, "out")
    (piece,) = receipt["pieces"]
    assert piece["aside_faces"] == 0 and piece["handles"] is None and piece["holes"] == 6
    assert {c[1] for c in charts} == {piece["component"]}


def _ring_around(vertices, faces):
    """The loop of edges around the interior vertex farthest from every rim, and its fan."""
    import igl

    rim = np.unique(np.concatenate(igl.boundary_loop_all(faces)))
    far = np.linalg.norm(vertices[:, None] - vertices[rim][None], axis=2).min(1)
    centre = int(np.argmax(far))
    fan = np.flatnonzero((faces == centre).any(1))
    nxt = {}
    for face in faces[fan]:
        c = int(np.flatnonzero(face == centre)[0])
        nxt[int(face[(c + 1) % 3])] = int(face[(c + 2) % 3])
    start = next(iter(nxt))
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
    return np.array(loop + [start]), fan


def test_a_seam_that_closes_around_a_small_region_sets_it_aside(monkeypatch):
    # 175A W -109, W -117: the cut left an island of 0.22% / 0.14% of the area and the
    # whole level fell to charts.
    from winding_field import tifxyz_guide
    from winding_field.flattening import native_global as sheet

    vertices, faces = closed_wrap(arches=0)
    loop, fan = _ring_around(vertices, faces)
    real = tifxyz_guide._cut_flags
    monkeypatch.setattr(
        tifxyz_guide, "_cut_flags", lambda f, paths, nv: real(f, [*paths, loop], nv)
    )
    cut, topology = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    # The region it gave up leaves one more hole.
    assert topology["cut_dropped_faces"] == len(fan) and topology["holes"] == 7
    assert np.array_equal(cut["rows"], np.setdiff1d(np.arange(len(faces)), fan))
    # Each kept face is the same source face, over the same source vertices.
    assert np.array_equal(cut["parent"][cut["faces"]], faces[cut["rows"]])
    uv, initialization, rows = sheet._unrolled_seed(cut)
    assert rows is None and abs(initialization["angle_degrees"] - 360) < 1
    # A larger part cut off is not a small slip of the seam: the cut is refused.
    monkeypatch.setattr(sheet, "CUT_DROP", 1e-6)
    with pytest.raises(ValueError, match="splits the piece"):
        sheet._minimal_cut(vertices, faces, sheet._unchecked, True)


def _grid_with_a_hole(n=24, removed=None):
    import itertools

    removed = removed or (lambda i, j: 4 <= i < 7 and 4 <= j < 7)

    xs, ys = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij")
    vertices = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    faces = []
    for i, j in itertools.product(range(n), range(n)):
        if removed(i, j):
            continue
        a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
        c, d = b + 1, a + 1
        faces += [[a, b, c], [a, c, d]]
    used, faces = np.unique(np.asarray(faces, np.int64), return_inverse=True)
    return vertices[used], faces.reshape(-1, 3)


def followed(about, cut):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order

    from winding_field.flattening.native_global import _turn

    world, f = cut["vertices"], cut["faces"].astype(np.int64)
    _, _, radius, angle = about(world, f)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = edges[(radius[edges] >= 2).all(1)]
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(world),) * 2).tocsr()
    start = int(edges[0, 0])
    order, tree = breadth_first_order(graph, start, directed=False)
    theta = np.zeros(len(world))
    for at in order[1:]:
        theta[at] = theta[tree[at]] + _turn(angle[at] - angle[tree[at]])
    edges = edges[np.isin(edges, order).all(1)]
    step = _turn(angle[edges[:, 1]] - angle[edges[:, 0]])
    return bool((np.abs(theta[edges[:, 1]] - theta[edges[:, 0]] - step) < np.pi).all())


def test_a_seam_runs_from_where_the_axis_passes_through_the_piece(monkeypatch):
    # 175A W -124, W -126: the axis passes through the sheet next to the umbilicus, and no
    # rim or seam opened the loops around it, so the angle could not be followed.
    import igl

    from winding_field.flattening import native_global as sheet

    vertices, faces = _grid_with_a_hole()
    centre = np.array([12.3, 15.6])

    def about(world, f):
        arm = world[:, :2] - centre
        return (
            np.array([0, 0, 1.0]),
            world[:, 2],
            np.hypot(*arm.T),
            np.arctan2(arm[:, 1], arm[:, 0]),
        )

    monkeypatch.setattr(sheet, "_axis_fit", about)
    (point,) = sheet._pierce_points(vertices, faces)
    assert np.linalg.norm(vertices[point, :2] - centre) < 1
    plain, _ = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    cut, topology = sheet._minimal_cut(vertices, faces, sheet._unchecked, True, pierce=True)
    assert len(plain["vertices"]) == len(vertices)
    assert topology["seam_duplicates"] > 0 and topology["holes"] == 1
    # The seam is a slit: the piece keeps its hole and its outline, nothing comes apart.
    assert len(igl.boundary_loop_all(cut["faces"].astype(np.int64))) == 2
    assert np.array_equal(cut["parent"][cut["faces"]], faces)
    # Away from the axis, the angle followed along a spanning tree agrees on every edge
    # once the slit is made, and not before.
    assert not followed(about, plain) and followed(about, cut)
    # Where the axis misses the piece, there is nothing to cut.
    monkeypatch.setattr(sheet, "_axis_fit", lambda world, f: about(world + [40.0, 0, 0], f))
    assert sheet._minimal_cut(vertices, faces, sheet._unchecked, True, pierce=True) is None


def test_the_last_unroll_may_fold_on_more_of_the_piece(monkeypatch):
    # 175A W -102, W -103: the unroll folded 6.4% / 7.8% of the area in specks, over
    # SEED_DROP, and every other seed failed.
    from winding_field.flattening import native_global as sheet

    vertices, faces = closed_wrap()
    real = sheet._unrolled_seed
    drops = []

    def unrolled(cut, drop=sheet.SEED_DROP, umbilicus=None):
        drops.append(drop)
        return real(cut, umbilicus=umbilicus) if drop == sheet.UNROLL_DROP else None

    def capped(cut, check):
        raise ValueError("capped seed failed")

    monkeypatch.setattr(sheet, "_planar_seed", lambda cut, drop=False: None)
    monkeypatch.setattr(sheet, "_unrolled_seed", unrolled)
    monkeypatch.setattr(sheet, "_capped_seed", capped)
    made, seeded, rows, _ = sheet._keep_holes(vertices, faces, sheet._unchecked)
    assert seeded is not None and seeded[1]["method"] == "unroll"
    assert drops[0] == sheet.SEED_DROP and drops[-1] == sheet.UNROLL_DROP
    cut, _ = made
    assert len(rows) == len(cut["faces"])


def test_the_longest_loop_is_the_outline_when_no_seam_reaches_the_one_that_turns_most(
    monkeypatch,
):
    # 175A W -92: a 22 mm rim turned more than the 366 mm outline and was taken for it;
    # no seam could join the real outline to it and the level fell to charts.
    from winding_field.flattening import native_global as sheet

    assert sheet._outlines(np.array([0.0, 1.0, -6.0]), np.array([9.0, 1.0, 2.0]), True) == [1, 0]
    assert sheet._outlines(np.array([0.0, 1.0, -6.0]), np.array([9.0, 1.0, 2.0]), False) == [1]
    assert sheet._outlines(np.array([1.0, 0.0]), np.array([9.0, 1.0]), True) == [0]
    vertices, faces = closed_wrap(arches=0)
    real = sheet._rim_seams
    outers = []

    def seams(world, f, rims, outer, ends):
        outers.append(outer)
        if outer == 2:
            raise ValueError("no seam joins the end of a wrap to the outline")
        return real(world, f, rims, outer, ends)

    # Loop 2 is a small hole; loops 0 and 1 are the ends of the wrap.
    monkeypatch.setattr(sheet, "_outlines", lambda turning, length, all_holes: [2, 0])
    monkeypatch.setattr(sheet, "_rim_seams", seams)
    _, topology = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    assert outers == [2, 0] and topology["holes"] == 6 and topology["seam_duplicates"] > 0
    # When no outline works either, the error is raised as before.
    monkeypatch.setattr(sheet, "_outlines", lambda turning, length, all_holes: [2])
    with pytest.raises(ValueError, match="no seam joins"):
        sheet._minimal_cut(vertices, faces, sheet._unchecked, True)


def test_a_point_shut_in_by_holes_is_joined_through_them(monkeypatch):
    # 175A W -126: the axis passes through the sheet twice, each time where holes shut
    # the point in, and no seam through interior vertices reached the outline.
    from winding_field.flattening import native_global as sheet

    def removed(i, j):
        ring = 8 <= i < 16 and 8 <= j < 16 and not (10 <= i < 14 and 10 <= j < 14)
        bridge = (i == 11 and j in (8, 9, 14, 15)) or (j == 11 and i in (8, 9, 14, 15))
        return ring and not bridge

    vertices, faces = _grid_with_a_hole(removed=removed)
    centre = np.array([12.3, 12.6])

    def about(world, f):
        arm = world[:, :2] - centre
        return (
            np.array([0, 0, 1.0]),
            world[:, 2],
            np.hypot(*arm.T),
            np.arctan2(arm[:, 1], arm[:, 0]),
        )

    monkeypatch.setattr(sheet, "_axis_fit", about)
    monkeypatch.setattr(sheet, "LONG_RIM", 2.0)
    plain, _ = sheet._minimal_cut(vertices, faces, sheet._unchecked, True)
    cut, topology = sheet._minimal_cut(vertices, faces, sheet._unchecked, True, pierce=True)
    assert topology["seam_duplicates"] > 0
    assert np.array_equal(cut["parent"][cut["faces"]], faces)
    assert not followed(about, plain) and followed(about, cut)
