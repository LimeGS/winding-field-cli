"""Experimental long same-fibre pairs (``fibre_long_lags_um``): rule, catalog, blocks, identity."""

import io
import json
import sqlite3

import numpy as np
import pytest


def _blob(points):
    raw = io.BytesIO()
    np.save(raw, np.asarray(points), allow_pickle=False)
    return raw.getvalue()


def _fibres(path, rows, *, sources=True):
    """``rows``: (points, source_id, source_block) in id order; AFV-like columns when asked."""
    db = sqlite3.connect(path)
    extra = ",source_id INTEGER,source_block INTEGER" if sources else ""
    db.execute(f"CREATE TABLE curves (id INTEGER PRIMARY KEY,tile TEXT,points BLOB{extra})")
    db.execute(
        "CREATE VIRTUAL TABLE curve_bounds USING rtree(id,min_x,max_x,min_y,max_y,min_z,max_z)"
    )
    for i, (points, source, block) in enumerate(rows, start=1):
        points = np.asarray(points, float)
        values = (i, "imported", _blob(points)) + ((source, block) if sources else ())
        db.execute(f"INSERT INTO curves VALUES ({','.join('?' * len(values))})", values)
        box = [float(v) for pair in zip(points.min(0), points.max(0)) for v in pair]
        db.execute("INSERT INTO curve_bounds VALUES (?,?,?,?,?,?,?)", (i, *box))
    db.commit()
    db.close()


def _chains(path):
    from winding_field import long_pairs

    db = sqlite3.connect(path)
    try:
        return list(long_pairs.chains(db))
    finally:
        db.close()


GEOMETRY = dict(origin_xyz=[3.0, -2.0, 1.0], spacing_xyz=[1.5, 1.5, 1.5])
SHAPE = (21, 18, 26)  # ZYX


def _upper():
    return np.array(GEOMETRY["origin_xyz"]) + (np.array(SHAPE[::-1]) - 1) * 1.5


def test_pairs_follow_the_arclength_of_a_bent_polyline():
    from winding_field import long_pairs

    # 10 along x, then 10 along y: arclength 20, with a corner at s = 10.
    points = np.array([[0.0, 0, 0], [4, 0, 0], [10, 0, 0], [10, 10, 0]])
    np.testing.assert_array_equal(long_pairs.arclength(points), [0, 4, 10, 20])
    a, b = long_pairs.chain_pairs(points, 8.0)
    # Starts every half lag while the far end stays on the chain: 0, 4, 8, 12.
    np.testing.assert_allclose(a, [[0, 0, 0], [4, 0, 0], [8, 0, 0], [10, 2, 0]])
    np.testing.assert_allclose(b, [[8, 0, 0], [10, 2, 0], [10, 6, 0], [10, 10, 0]])
    # The lag is arclength, not chord: the pair across the corner is closer than 8.
    assert np.linalg.norm(b[1] - a[1]) < 8
    assert len(long_pairs.chain_pairs(points, 20.0)[0]) == 1
    assert len(long_pairs.chain_pairs(points, 20.5)[0]) == 0  # shorter than the lag
    assert len(long_pairs.chain_pairs(points[:1], 1.0)[0]) == 0
    assert long_pairs.LONG_STRIDE_FRACTION == 0.5


def test_the_last_pair_never_leaves_the_chain_when_the_division_is_exact():
    from winding_field import long_pairs

    for lag in (0.1, 0.3, 0.7, 1.1, 2.3):
        for count in (1, 2, 3, 7, 50):
            total = lag + (count - 1) * (lag * 0.5)
            points = np.array([[0.0, 0, 0], [total, 0, 0]])
            a, b = long_pairs.chain_pairs(points, lag)
            assert len(a) in (count - 1, count)  # floor of a rounded quotient
            assert np.isfinite(b).all() and b[:, 0].max() <= total and a[:, 0].min() == 0


def test_rows_of_one_source_are_chained_at_shared_endpoints_only(tmp_path):
    line = lambda x0, x1: np.array([[x0, 0.0, 0.0], [x1, 0.0, 0.0]])  # noqa: E731
    rows = [
        (line(4, 8), 7, 4),  # second block of source 7, stored first
        (line(0, 4), 7, 0),  # first block
        (line(8, 9), 7, 8),
        (line(9.5, 12), 7, 9),  # a gap: clipped away, not bridged
        (line(0, 5), None, None),  # no source: one chain per row
        (line(5, 9), None, None),
        (line(0, 4), 9, 0),  # another source touching the same point: never joined
        (np.array([[4.0, 0, 0], [4, 0, 0], [6, 0, 0]]), 9, 4),  # duplicate point removed
    ]
    _fibres(tmp_path / "f.sqlite", rows)
    chains = _chains(tmp_path / "f.sqlite")
    expected = [
        [[0, 0, 0], [5, 0, 0]],
        [[5, 0, 0], [9, 0, 0]],
        [[0, 0, 0], [4, 0, 0], [8, 0, 0], [9, 0, 0]],
        [[9.5, 0, 0], [12, 0, 0]],
        [[0, 0, 0], [4, 0, 0], [6, 0, 0]],
    ]
    assert len(chains) == len(expected)
    for got, want in zip(chains, expected):
        np.testing.assert_array_equal(got, np.array(want, float))

    # Without source columns (traced tiles) every row is its own chain, in id order.
    _fibres(tmp_path / "plain.sqlite", rows, sources=False)
    plain = _chains(tmp_path / "plain.sqlite")
    assert len(plain) == len(rows)
    np.testing.assert_array_equal(plain[0], rows[0][0])
    np.testing.assert_array_equal(plain[-1], [[4.0, 0, 0], [6, 0, 0]])


def test_blocks_the_importer_clipped_an_ulp_apart_are_one_chain(tmp_path):
    """The clipper rebuilds a block's last vertex as start + 1.0 * (end - start), which is
    not the next block's first vertex near a low face; the fibre must not split there."""
    from winding_field import afv_clip, long_pairs

    class Support:
        shape, chunk, dense = (400, 400, 400), 64, np.ones((400, 400, 400), bool)

    spacing, origin = np.array([7.91, 7.91, 7.91]), np.array([0.0, -250.0, 4000.0])
    junction = [0.01, 215.239061884928, 254.213507334933]
    first = np.array(
        [[2.0, 216.0, 254.0], [0.0345433444863994, 215.54391488785868, 254.1044840924626]]
        + [junction]
    )
    second = np.array([junction, [1.5, 214.0, 255.0], [3.0, 213.0, 256.5]])
    rows = []
    for block, voxels in ((0, first), (2, second)):
        (piece,) = afv_clip.pieces(voxels, Support)
        # As afv.py stores a piece. A large origin on the axis would absorb the ulp.
        rows.append((piece * spacing + origin, 5, block))
    # The defect's precondition: the stored junction points differ, by far less than a gap.
    assert not np.array_equal(rows[0][0][-1], rows[1][0][0])
    assert np.abs(rows[0][0][-1] - rows[1][0][0]).max() < 1e-9
    gap = rows[1][0] + [0.0, 0.0, 2 * long_pairs.JOIN_ATOL_UM]
    rows.append((rows[0][0], 6, 0))
    rows.append((gap, 6, 2))  # a real gap, however small, is still not bridged
    _fibres(tmp_path / "f.sqlite", rows)
    chains = _chains(tmp_path / "f.sqlite")
    assert [len(c) for c in chains] == [5, 3, 3]
    # One junction vertex, the earlier block's, and no near-zero segment.
    np.testing.assert_array_equal(chains[0], np.concatenate([rows[0][0], rows[1][0][1:]]))
    assert long_pairs.arclength(chains[0])[-1] == pytest.approx(
        sum(long_pairs.arclength(r[0])[-1] for r in rows[:2]), rel=1e-12
    )
    # A long pair now spans the junction: none existed in either block alone.
    lag = 0.75 * long_pairs.arclength(chains[0])[-1]
    assert max(long_pairs.arclength(r[0])[-1] for r in rows[:2]) < lag
    assert len(long_pairs.chain_pairs(chains[0], lag)[0]) == 1
    assert not len(long_pairs.chain_pairs(chains[1], lag)[0])


def test_the_catalog_keeps_only_pairs_inside_the_grid_and_counts_the_rest(tmp_path):
    from winding_field import long_pairs

    shape = (8, 8, 20)
    geometry = dict(origin_xyz=[0.0, 0.0, 0.0], spacing_xyz=[1.0, 1.0, 1.0])
    rows = [
        # Along x from -4 to 22 (grid x is 0..19): lag 6, starts every 3.
        (np.array([[-4.0, 2, 2], [22, 2, 2]]), 1, 0),
        # A hairpin, 6 out and 6 back 0.25 apart (length 12.25): the lag-6 pair that starts
        # at 3 and the lag-12 pair end beside their own start, closer than one node.
        (np.array([[1.0, 5, 5], [7, 5, 5], [7, 5.25, 5], [1, 5.25, 5]]), 2, 0),
        (np.array([[1.0, 1, 1], [3, 1, 1]]), 3, 0),  # shorter than every lag
    ]
    _fibres(tmp_path / "f.sqlite", rows)
    args = (tmp_path / "long", tmp_path / "f.sqlite", "sha", geometry, shape)
    assert long_pairs.build(*args, [6, 12.0]) == "COMPLETE"
    manifest = json.loads((tmp_path / "long/PAIRS.json").read_bytes())
    catalog = long_pairs.LongPairs(tmp_path / "long", geometry, shape, verify=True)
    pairs = catalog.read(np.arange(len(catalog)))
    # Lag 6 on the straight fibre: starts -4, -1, 2, ..., 14 (ends 2 .. 20); inside: 2 .. 11.
    straight = [[[x, 2, 2], [x + 6, 2, 2]] for x in (2.0, 5, 8, 11)]
    # Lag 12: starts -4, 2, 8 (ends 8, 14, 20); only the start at 2 is inside.
    np.testing.assert_allclose(pairs[:4], straight)
    np.testing.assert_allclose(pairs[4], [[2, 2, 2], [14, 2, 2]])
    # Canonical order: chain, then lag, then start. The hairpin keeps its starts 0 and 6.
    np.testing.assert_allclose(pairs[5:], [[[1, 5, 5], [7, 5, 5]], [[7, 5, 5], [1.25, 5.25, 5]]])
    assert manifest["count_by_lag"] == [6, 1] and manifest["count"] == 7
    assert manifest["dropped_outside"] == [3, 2]
    assert manifest["dropped_short_chord"] == [1, 1]
    assert (np.linalg.norm(pairs[:, 1] - pairs[:, 0], axis=1) >= 1.0).all()
    assert manifest["chains"] == 3 and manifest["chains_reaching_lag"] == [2, 2]
    assert manifest["chain_length_um"]["max"] == 26.0
    assert manifest["identity"]["lags_um"] == [6.0, 12.0]
    assert manifest["identity"]["stride_fraction"] == 0.5
    # Deterministic manifest: a rebuild elsewhere has the same bytes (no timings or paths).
    assert long_pairs.build(tmp_path / "again", *args[1:], [6.0, 12]) == "COMPLETE"
    assert (tmp_path / "again/PAIRS.json").read_bytes() == (
        tmp_path / "long/PAIRS.json"
    ).read_bytes()
    # A finished catalog is reused; other lags, fibres or grids are refused.
    stamp = (tmp_path / "long/PAIRS.json").stat().st_mtime_ns
    assert long_pairs.build(*args, [6.0, 12.0]) == "COMPLETE"
    assert (tmp_path / "long/PAIRS.json").stat().st_mtime_ns == stamp
    with pytest.raises(ValueError, match="other fibres, grid or lags"):
        long_pairs.build(*args, [6.0])
    with pytest.raises(ValueError, match="other fibres, grid or lags"):
        long_pairs.build(args[0], args[1], "other", geometry, shape, [6.0, 12.0])
    # A stop leaves nothing behind; the next build starts again.
    assert long_pairs.build(tmp_path / "stopped", *args[1:], [6.0], stop=lambda: True) == "PAUSED"
    assert not (tmp_path / "stopped").exists()
    # A changed array is refused where the main process opens the catalog.
    pairs_file = tmp_path / "long/pairs.npy"
    changed = np.load(pairs_file)
    changed[0, 0, 0] += 0.5
    np.save(pairs_file, changed)
    with pytest.raises(ValueError, match="catalog changed"):
        long_pairs.LongPairs(tmp_path / "long", geometry, shape, verify=True)


def _random_rows(rng, count, upper):
    rows = []
    for source in range(count):
        start = rng.uniform(-3, upper + 3)
        steps = rng.normal(scale=2.5, size=(int(rng.integers(4, 60)), 3))
        points = np.cumsum(np.vstack([start, steps]), 0)
        # Two stored blocks sharing a point, like AFV blocks of one fibre.
        cut = len(points) // 2
        rows.append((points[: cut + 1], source, 0))
        rows.append((points[cut:], source, cut))
    return rows


def _node_rows(first_source):
    """Axis-aligned fibres of length exactly 9 whose ends sit on, and one ulp beside, nodes
    (the last node of the grid included): the cases where the core's node base is not the
    floor of the grid coordinate."""
    origin, spacing = np.array(GEOMETRY["origin_xyz"]), 1.5
    rows = []
    last = np.array(SHAPE[::-1]) - 1
    starts = [(2, 3, 4), (7, 0, 0), (8, 8, 8), (0, 15, 20), (15, 16, 3)]
    for i, node in enumerate(starts):
        for axis in range(3):
            a = origin + np.array(node) * spacing
            b = a.copy()
            b[axis] += 9.0
            if b[axis] > origin[axis] + last[axis] * spacing:
                b[axis] = a[axis] - 9.0
            for shift in (0, 1, -1):
                p, q = a.copy(), b.copy()
                for point in (p, q):
                    for k in range(3):
                        if shift:
                            point[k] = np.nextafter(point[k], np.inf * shift)
                if abs(q[axis] - p[axis]) != 9.0 or np.linalg.norm(q - p) != 9.0:
                    continue
                rows.append((np.stack([p, q]), first_source + len(rows), 0))
    # Both ends on the last node plane of every axis.
    corner = origin + last * spacing
    rows.append((np.stack([corner - [9.0, 0, 0], corner]), first_source + len(rows), 0))
    return rows


def _catalogs(tmp_path, monkeypatch, lags, long_weight, short_weight=7.0, seed=11):
    """Short and long catalogs of random fibres plus node-aligned ones, and the same rows
    as one in-memory core set: [short in curve order; long in canonical order]."""
    from constraint_templates import StencilConstraints
    from winding_field import global_pairs, long_pairs
    from winding_field.field import spline_pairs

    monkeypatch.setattr(global_pairs, "BUCKET", 4)
    monkeypatch.setattr(long_pairs, "BUCKET", 4)
    rng = np.random.default_rng(seed)
    origin, spacing = np.array(GEOMETRY["origin_xyz"]), np.array(GEOMETRY["spacing_xyz"])
    upper = _upper()
    rows = _random_rows(rng, 70, upper)
    rows += _node_rows(len(rows))
    path = tmp_path / "fibres.sqlite"
    _fibres(path, rows)
    assert global_pairs.build(tmp_path / "pairs", path, "sha", GEOMETRY, SHAPE, workers=1) == (
        "COMPLETE"
    )
    assert long_pairs.build(tmp_path / "long", path, "sha", GEOMETRY, SHAPE, lags) == "COMPLETE"
    catalog = global_pairs.GlobalPairs(
        tmp_path / "pairs", GEOMETRY, SHAPE, short_weight, long=(tmp_path / "long", long_weight)
    )
    left, right = zip(*(spline_pairs(r[0], origin, upper, min(spacing)) for r in rows))
    a, b = np.concatenate(left), np.concatenate(right)
    far = np.load(tmp_path / "long/pairs.npy")
    assert len(far) > 100
    reference = StencilConstraints.pairs(
        np.concatenate([a, far[:, 0]]),
        np.concatenate([b, far[:, 1]]),
        origin,
        spacing,
        SHAPE,
        weight=np.r_[np.full(len(a), short_weight), np.full(len(far), long_weight)],
    )
    assert len(catalog) == len(a) + len(far)
    return catalog, reference, len(a), far, rng


def test_every_pair_with_a_stencil_node_in_a_box_is_a_candidate(tmp_path, monkeypatch):
    from physical_grid import constraint_stencils
    from winding_field import long_pairs

    catalog, _, _, far, rng = _catalogs(tmp_path, monkeypatch, [6.0, 9.0], 2.0)
    index = long_pairs.LongPairs(tmp_path / "long", GEOMETRY, SHAPE, verify=True)
    manifest = index.manifest
    assert manifest["count_by_lag"][0] > 50 and manifest["count_by_lag"][1] > 50
    origin, spacing = GEOMETRY["origin_xyz"], GEOMETRY["spacing_xyz"]
    touched = []
    for end in (0, 1):
        nodes, weights, valid = constraint_stencils(far[:, end], origin, spacing, SHAPE)
        assert valid.all()
        coords = np.stack(np.unravel_index(nodes, SHAPE), -1)  # (N, 8, ZYX)
        touched.append((coords, weights != 0))
    second_only = 0
    shape = np.array(SHAPE)
    boxes = [(rng.integers(0, shape - 1), None) for _ in range(300)]
    boxes = [(lo, rng.integers(lo + 1, np.minimum(lo + 6, shape) + 1)) for lo, _ in boxes]
    boxes += [(np.zeros(3, int), shape), (shape - 1, shape), (np.zeros(3, int), np.ones(3, int))]
    for lo, hi in boxes:
        inside = [
            (((coords >= lo) & (coords < hi)).all(-1) & nonzero).any(1)
            for coords, nonzero in touched
        ]
        needed = np.flatnonzero(inside[0] | inside[1])
        second_only += int((inside[1] & ~inside[0]).sum())
        got = index.candidates(lo, hi)
        assert got.dtype == np.int64 and (np.diff(got) > 0).all()  # canonical, no duplicates
        assert np.isin(needed, got).all()
    assert second_only > 100  # boxes that hold only the far endpoint were exercised
    np.testing.assert_array_equal(index.candidates(np.zeros(3, int), shape), np.arange(len(far)))


def test_block_rows_with_long_pairs_equal_the_whole_set_restricted(tmp_path, monkeypatch):
    catalog, reference, short, far, rng = _catalogs(tmp_path, monkeypatch, [6.0, 9.0], 2.0)
    values = rng.normal(size=int(np.prod(SHAPE)))
    read = lambda nodes: values[nodes]  # noqa: E731
    shape = np.array(SHAPE)
    boxes = [(rng.integers(0, shape - 1), None) for _ in range(60)]
    boxes = [(lo, rng.integers(lo + 1, shape + 1)) for lo, _ in boxes]
    boxes += [(np.zeros(3, int), shape), (shape - 1, shape)]
    both_weights = 0
    for lo, hi in boxes:
        expected = reference.restrict(lo, hi, read)
        got = catalog(lo, hi, read)
        if expected is None:
            assert got is None
            continue
        for name in ("targets", "weights", "diagonal"):
            np.testing.assert_array_equal(getattr(got, name), getattr(expected, name))
        for name in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(got.matrix, name), getattr(expected.matrix, name))
        for x, y in zip(reference.prepare(lo, hi).exterior(), catalog.exterior(lo, hi)):
            np.testing.assert_array_equal(x, y)
        both_weights += set(np.unique(got.weights)) == {2.0, 7.0}
    assert both_weights > 10  # short and long rows, each with its own weight


def test_owned_cores_count_every_long_pair_once(tmp_path, monkeypatch):
    """The gradient and energy of the pair term assembled from block restrictions (rows of a
    crop, far endpoints as exterior values, owned nodes only) equal the whole-domain ones."""
    catalog, reference, short, far, rng = _catalogs(tmp_path, monkeypatch, [6.0, 9.0], 0.5)
    shape = np.array(SHAPE)
    values = rng.normal(size=int(np.prod(SHAPE)))
    read = lambda nodes: values[nodes]  # noqa: E731
    whole = reference.restrict(np.zeros(3, int), shape, read)
    residual = whole.matrix @ values - whole.targets
    expected = (whole.matrix.T @ (whole.weights * residual)).reshape(SHAPE)
    energy = 0.5 * float(whole.weights @ residual**2)
    assembled = np.zeros(SHAPE)
    chunk, halo = 8, 2
    cut = 0
    for key in np.ndindex(*((shape - 1) // chunk + 1)):
        low = np.array(key) * chunk
        high = np.minimum(low + chunk, shape)
        lo, hi = np.maximum(low - halo, 0), np.minimum(high + halo, shape)
        rows = catalog(lo, hi, read)
        if rows is None:
            continue
        crop = values.reshape(SHAPE)[tuple(slice(a, b) for a, b in zip(lo, hi))]
        local = rows.matrix @ crop.ravel() - rows.targets
        gradient = (rows.matrix.T @ (rows.weights * local)).reshape(hi - lo)
        owned = tuple(slice(a - c, b - c) for a, b, c in zip(low, high, lo))
        assembled[tuple(slice(a, b) for a, b in zip(low, high))] = gradient[owned]
        cut += len(catalog.exterior(lo, hi)[0])
    assert cut > len(far)  # most long pairs leave their blocks
    np.testing.assert_allclose(assembled, expected, rtol=1e-12, atol=1e-11)
    # Each row's energy once: residuals are the same in every block that holds the row.
    full = catalog(np.zeros(3, int), shape, read)
    np.testing.assert_array_equal(full.weights, whole.weights)
    full_residual = full.matrix @ values - full.targets
    assert 0.5 * float(full.weights @ full_residual**2) == energy
    assert (full.weights == 0.5).sum() == len(far) and (full.weights == 7.0).sum() == short


def test_prefetched_templates_with_long_pairs_equal_the_ones_built_in_place(tmp_path, monkeypatch):
    from winding_field import global_pairs

    plain, _, _, _, rng = _catalogs(tmp_path, monkeypatch, [6.0, 9.0], 2.0)
    monkeypatch.undo()  # worker processes use the real bucket size: build with it
    import shutil

    shutil.rmtree(tmp_path / "pairs")
    shutil.rmtree(tmp_path / "long")
    from winding_field import long_pairs

    path = tmp_path / "fibres.sqlite"
    global_pairs.build(tmp_path / "pairs", path, "sha", GEOMETRY, SHAPE, workers=1)
    long_pairs.build(tmp_path / "long", path, "sha", GEOMETRY, SHAPE, [6.0, 9.0])
    make = lambda: global_pairs.GlobalPairs(  # noqa: E731
        tmp_path / "pairs", GEOMETRY, SHAPE, 3.0, long=(tmp_path / "long", 2.0)
    )
    plain, pooled = make(), make()
    shape = np.array(SHAPE)
    boxes = [
        (np.maximum(np.array(k) * 12 - 2, 0), np.minimum(np.array(k) * 12 + 14, shape))
        for k in np.ndindex(2, 2, 2)
    ]
    pooled.prefetch(boxes, 2)
    values = rng.normal(size=int(np.prod(SHAPE)))
    try:
        for _ in range(2):
            for lo, hi in boxes:
                a = plain(lo, hi, lambda n: values[n])
                b = pooled(lo, hi, lambda n: values[n])
                np.testing.assert_array_equal(a.targets, b.targets)
                np.testing.assert_array_equal(a.weights, b.weights)
                assert set(np.unique(a.weights)) == {2.0, 3.0}
                assert (a.matrix != b.matrix).nnz == 0
                for x, y in zip(plain.exterior(lo, hi), pooled.exterior(lo, hi)):
                    np.testing.assert_array_equal(x, y)
    finally:
        pooled.close()
    assert pooled.stats["prefetched"] == 2 * len(boxes)


# ── Runs through field.solve ─────────────────────────────────────────────────


def long_run(root, shape=(32, 6, 6), chunk=8, tilt=0.0, lines=None, fibre_rows=None):
    """A prepared run with planar sheets (normal along x, tilted towards z by ``tilt``) and
    imported-style fibres: straight lines along z at constant x, each stored as two blocks
    of one source. Spacing is (2, 3, 4) µm, so a fibre spans (shape[0] - 1) * 4 µm."""
    from winding_field.artifacts import Tiles
    from winding_field.util import atomic_json, file_sha

    root.mkdir()
    maps = Tiles(root / "maps", shape=shape, chunk=chunk, identity={"test": "tilted layers"})
    normal = np.array([1.0, 0.0, tilt]) / np.hypot(1.0, tilt)
    for key in maps.keys():
        lo, hi = maps.box(key)
        local = tuple(hi - lo)
        normals = np.broadcast_to(normal.astype(np.float32), local + (3,)).copy()
        tangents = np.zeros(local + (3,), np.float32)
        tangents[..., 2] = 1
        maps.write(
            key,
            dict(
                density=np.full(local, 1 / 16, np.float32),
                normals=normals,
                tangents=tangents,
                support=np.ones(local, bool),
                presence=np.ones(local, np.float32),
                ct=np.full(local, 128, np.uint8),
            ),
        )
    origin, spacing = np.array([10.0, 20.0, 30.0]), np.array([2.0, 3.0, 4.0])
    atomic_json(
        root / "PREPARED.json",
        dict(
            shape_zyx=list(shape),
            spacing_xyz=spacing.tolist(),
            origin_xyz=origin.tolist(),
            frame="test",
            tiles_sha256=maps.identity(),
            prediction="analytic-test",
            physical_accuracy="synthetic",
        ),
    )
    maps.close()
    if fibre_rows is None:
        fibre_rows = []
        top = (shape[0] - 1) * spacing[2]
        if lines is None:
            lines = [(x, y) for x in range(1, shape[2], 3) for y in range(1, shape[1], 2)]
        for source, (x, y) in enumerate(lines):
            z = origin[2] + np.linspace(0, top, 2 * shape[0] - 1)
            points = np.stack(
                [np.full_like(z, origin[0] + x * 2.0), np.full_like(z, origin[1] + y * 3.0), z], 1
            )
            cut = len(points) // 2
            fibre_rows.append((points[: cut + 1], source, 0))
            fibre_rows.append((points[cut:], source, cut))
    (root / "fibres").mkdir()
    _fibres(root / "fibres/fibres.sqlite", fibre_rows)
    atomic_json(
        root / "FIBRES.json",
        dict(
            sha256=file_sha(root / "fibres/fibres.sqlite"),
            spatial_index=True,
            coordinates="XYZ micrometres",
        ),
    )
    return root


BLOCKS = dict(
    field_chunk=8, field_coarse_factor=4, field_halo=2, rtol=1e-11, maxiter=20000, sweeps=12
)
QUIET = dict(field_observation_disk="off")


def _solved(run, config, shape=(32, 6, 6)):
    from winding_field.field import open_field, solve

    result = solve(run, dict(QUIET, **config))
    assert result["status"] == "FIELD_READY", result
    identity = json.loads((run / "field/CHECKPOINT.json").read_bytes())["identity"]
    with open_field(run) as source:
        values, _ = source.read([0, 0, 0], list(shape))
    return result, identity, values - values.mean()


def test_two_level_blocks_with_long_pairs_solve_the_one_block_problem(tmp_path, capsys):
    # Tilted sheets: the targets disagree with the fibres, so the pairs change the field.
    long = dict(fibre_long_lags_um=[40.0, 72.0], fibre_long_weight=0.5, fibre_weight=0.05)
    one, one_identity, exact = _solved(
        long_run(tmp_path / "one", tilt=0.1),
        dict(long, field_chunk=64, field_pair_scope="global", sweeps=1, rtol=1e-12, maxiter=40000),
    )
    # One block still takes the global rows: its ordinary rows hold no long pair.
    assert one_identity["source_identity"]["pair_scope"] == "global-grid-v1"
    summary = one["fibre_long_pairs"]
    assert summary["count"] == sum(summary["count_by_lag"]) > 0 and min(summary["count_by_lag"]) > 0
    assert one["fibre_constraint_rows"] > summary["count"]
    assert "long fibre pairs, lag 40 um" in capsys.readouterr().err

    # Without them the field is another one: the pairs are not a no-op here.
    _, _, without = _solved(
        long_run(tmp_path / "short", tilt=0.1),
        dict(fibre_weight=0.05, field_chunk=64, sweeps=1, rtol=1e-12, maxiter=40000),
    )
    assert np.abs(without - exact).max() > 1e-4

    blocked, identity, values = _solved(
        long_run(tmp_path / "blocks", tilt=0.1), dict(long, field_memory="disk", **BLOCKS)
    )
    assert blocked["fibre_long_pairs"]["count"] == summary["count"]
    assert blocked["setup_seconds"]["long_pair_catalog"] >= 0
    assert identity["source_identity"]["fibre_long_pairs"] == dict(
        one_identity["source_identity"]["fibre_long_pairs"]
    )
    assert np.abs(values - exact).max() < 1e-6
    assert "block checkpoints" in capsys.readouterr().err

    coloured, _, values = _solved(
        long_run(tmp_path / "colours", tilt=0.1),
        dict(long, field_memory="field", field_colours=8, field_local_workers=2, **BLOCKS),
    )
    assert np.abs(values - exact).max() < 1e-6
    assert coloured["fibre_long_pairs"]["count"] == summary["count"]


def test_the_settings_are_absent_by_default_everywhere(tmp_path, monkeypatch):
    import hashlib

    from winding_field import global_pairs, workflow
    from winding_field.cli import main

    received = []
    monkeypatch.setattr(workflow, "plan", lambda config: received.append(config.copy()) or {})
    flags = ["plan", "--source", str(tmp_path / "ct"), "--output", str(tmp_path / "out")]
    assert main([*flags, "--device", "cpu"]) == 0
    assert not [k for k in received[0] if "long" in k]

    run = long_run(tmp_path / "run")
    result, identity, _ = _solved(run, dict(field_memory="disk", **BLOCKS))
    assert "fibre_long_pairs" not in identity["source_identity"]
    assert "fibre_long_pairs" not in result
    assert "long_pair_catalog" not in result["setup_seconds"]
    assert not (run / "field-long-pairs").exists()
    manifest = json.loads((run / "field-pairs/PAIRS.json").read_bytes())
    geometry = identity["source_identity"]["geometry"]
    catalog = global_pairs.GlobalPairs(run / "field-pairs", geometry, geometry["shape_zyx"], 1.0)
    assert (
        catalog.digest == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    )
    assert catalog._long is None and catalog.count == manifest["count"]
    assert np.isscalar(catalog.weight)


def test_long_pairs_are_part_of_the_field_identity_and_refuse_another_resume(tmp_path):
    from winding_field import long_pairs
    from winding_field.field import solve

    base = dict(QUIET, field_memory="disk", **BLOCKS)
    base["sweeps"] = 2
    run = long_run(tmp_path / "run")
    result, identity, _ = _solved(run, dict(base, fibre_long_lags_um=[40, 72]))
    catalog = long_pairs.LongPairs(run / "field-long-pairs", result["geometry"], (32, 6, 6))
    assert identity["source_identity"]["fibre_long_pairs"] == dict(
        rule="same-fibre-arclength-lag-v1",
        lags_um=[40.0, 72.0],
        stride_fraction=0.5,
        weight=1.0,  # the fibre weight
        chain="source-id-endpoint-atol-v1",
        chain_join_atol_um=1e-6,
        min_chord="min-spacing-v1",
        catalog_sha256=catalog.digest,
    )
    # Integers and floats name the same pairs.
    assert solve(run, dict(base, fibre_long_lags_um=[40.0, 72.0], fibre_long_weight=1))[
        "status"
    ] == ("FIELD_READY")
    for other in (
        dict(fibre_long_lags_um=[40.0, 72.0], fibre_long_weight=0.5),
        dict(fibre_long_lags_um=[40.0, 72.0], fibre_weight=3.0),
        dict(),
    ):
        with pytest.raises(ValueError):
            solve(run, dict(base, **other))
    with pytest.raises(ValueError, match="checkpoint identity differs"):
        solve(run, dict(base, fibre_long_lags_um=[40.0]))

    # Other pairs under the same rule name (a rebuilt or replaced catalog): the checkpoint
    # pins the catalog's hash, so the resume is refused even though the catalog is coherent.
    import hashlib

    pairs = np.load(run / "field-long-pairs/pairs.npy")
    pairs[0, 1, 2] -= 1.0
    np.save(run / "field-long-pairs/pairs.npy", pairs)
    with pytest.raises(ValueError, match="catalog changed"):
        solve(run, dict(base, fibre_long_lags_um=[40.0, 72.0]))
    manifest = json.loads((run / "field-long-pairs/PAIRS.json").read_bytes())
    manifest["sha256"]["pairs"] = hashlib.sha256(
        (run / "field-long-pairs/pairs.npy").read_bytes()
    ).hexdigest()
    (run / "field-long-pairs/PAIRS.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as refused:
        solve(run, dict(base, fibre_long_lags_um=[40.0, 72.0]))
    assert "catalog changed" not in str(refused.value)


def _tree(run):
    return {
        path.relative_to(run).as_posix(): path.read_bytes()
        for path in sorted(run.rglob("*"))
        if path.is_file()
    }


def test_a_refused_long_pair_resume_writes_nothing_and_keeps_the_catalog(tmp_path):
    from winding_field import long_pairs
    from winding_field.field import solve

    base = dict(QUIET, field_memory="disk", **BLOCKS)
    base["sweeps"] = 2
    # A finished short-only run asked for long pairs: no catalog may appear in it.
    short = long_run(tmp_path / "short")
    _solved(short, base)
    before = _tree(short)
    with pytest.raises(ValueError, match="checkpoint identity differs.*no long fibre pairs"):
        solve(short, dict(base, fibre_long_lags_um=[40, 72]))
    assert not (short / "field-long-pairs").exists()
    assert _tree(short) == before
    assert solve(short, base)["status"] == "FIELD_READY"

    # A finished long-pair run asked for other lags, another weight or another stride: the
    # refusal names the checkpoint, never advises removing the catalog the run was solved
    # with, and leaves every file as it was.
    run = long_run(tmp_path / "long")
    lags = dict(fibre_long_lags_um=[40, 72])
    _solved(run, dict(base, **lags))
    before = _tree(run)
    for other in (dict(fibre_long_lags_um=[40]), dict(lags, fibre_long_weight=0.5)):
        with pytest.raises(ValueError, match="checkpoint identity differs") as refused:
            solve(run, dict(base, **other))
        assert "remove" not in str(refused.value)
        assert _tree(run) == before
    # The catalog alone belonging to other lags (the checkpoint agrees with the request):
    # removing it is no remedy either, and the message does not say so.
    marker = run / "field-long-pairs/PAIRS.json"
    manifest = json.loads(marker.read_bytes())
    manifest["identity"]["lags_um"] = [40.0]
    marker.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="other fibres, grid or lags") as refused:
        solve(run, dict(base, **lags))
    assert "remove" not in str(refused.value)
    marker.write_bytes(before["field-long-pairs/PAIRS.json"])
    assert solve(run, dict(base, **lags))["status"] == "FIELD_READY"

    # Without a checkpoint the catalog is only a cache of the request: removal is right.
    fresh = long_run(tmp_path / "fresh")
    geometry = dict(origin_xyz=[10.0, 20.0, 30.0], spacing_xyz=[2.0, 3.0, 4.0])
    args = (fresh / "fibres/fibres.sqlite", "sha", geometry, (32, 6, 6))
    assert long_pairs.build(fresh / "field-long-pairs", *args, [40.0]) == "COMPLETE"
    with pytest.raises(ValueError, match="remove "):
        long_pairs.build(fresh / "field-long-pairs", *args, [72.0])


def test_static_combinations_are_refused_before_any_stage(tmp_path):
    from winding_field.config import fibre_long_pairs, validate_config

    good = dict(field_coarse_factor=8, fibre_long_lags_um=[2000, 5000.0], fibre_weight=1000.0)
    validate_config(good)
    assert fibre_long_pairs(good) == ([2000.0, 5000.0], 1000.0)
    assert fibre_long_pairs(dict(good, fibre_long_weight=250)) == ([2000.0, 5000.0], 250.0)
    assert fibre_long_pairs(dict(fibre_weight=3.0)) is None
    validate_config(dict(field_pair_scope="global", fibre_long_lags_um=[1.5]))
    for bad, message in (
        (dict(good, fibre_long_lags_um=[]), "nonempty strictly increasing"),
        (dict(good, fibre_long_lags_um=[5000, 2000]), "strictly increasing"),
        (dict(good, fibre_long_lags_um=[2000, 2000]), "strictly increasing"),
        (dict(good, fibre_long_lags_um=[0.0, 5]), "positive"),
        (dict(good, fibre_long_lags_um=[float("inf")]), "finite"),
        (dict(good, fibre_long_lags_um=2000), "list"),
        (dict(good, fibre_long_lags_um=["2000"]), "list"),
        (dict(good, fibre_long_weight=0), "fibre_long_weight must be a positive"),
        (dict(good, fibre_long_weight=float("nan")), "fibre_long_weight must be a positive"),
        (dict(good, fibre_weight=0), "fibre_long_weight is required when fibre_weight is 0"),
        (dict(fibre_long_weight=2.0), "fibre_long_weight requires fibre_long_lags_um"),
        (dict(fibre_long_lags_um=[2000]), "requires field_pair_scope global"),
        (dict(good, field_pair_scope="block"), "requires field_pair_scope global"),
        (
            dict(
                fibre_long_lags_um=[2000],
                field_pair_scope="global",
                field_scope="supported",
                field_prior="coarse",
            ),
            "field_scope supported",
        ),
        (dict(good, bounded_preparation=True), "bounded preparation"),
    ):
        with pytest.raises(ValueError, match=message):
            fibre_long_pairs(bad)
        with pytest.raises(ValueError, match=message):
            validate_config(bad)
    # fibre_weight 0 with an explicit long weight is a long-pairs-only run.
    validate_config(dict(good, fibre_weight=0, fibre_long_weight=5.0))


def test_solve_refuses_what_it_cannot_do_with_long_pairs(tmp_path):
    from test_field import prepared_run
    from winding_field import field_convergence
    from winding_field.field import solve
    from winding_field.util import atomic_json, file_sha

    long = dict(QUIET, fibre_long_lags_um=[40.0], field_memory="disk")
    run = long_run(tmp_path / "run")
    with pytest.raises(ValueError, match="requires field_pair_scope global"):
        solve(run, dict(long, field_chunk=8))
    with pytest.raises(ValueError, match="requires field_pair_scope global"):
        solve(run, dict(long, field_chunk=8, field_coarse_factor=4, field_pair_scope="block"))
    with pytest.raises(ValueError, match="fibre_long_weight requires"):
        solve(run, dict(QUIET, fibre_long_weight=2.0))
    with pytest.raises(ValueError, match="bounded preparation or field-converge"):
        solve(run, dict(long, field_pair_scope="global"), convergence=object())
    assert not (run / "field").exists() and not (run / "pairs").exists()
    # Chains shorter than every lag: an error naming the longest chain, not a silent no-op.
    with pytest.raises(ValueError, match=r"produced no pairs: longest chain is 124 um"):
        solve(run, dict(long, fibre_long_lags_um=[125.0, 400.0], field_pair_scope="global"))
    assert not (run / "field").exists()

    # Traced tile streamlines have no spatial index: no catalog path, so refuse.
    traced = prepared_run(tmp_path / "traced", shape=(32, 6, 6), chunk=8)
    with pytest.raises(ValueError, match="spatial index"):
        solve(traced, dict(long, fibre_long_lags_um=[8.0], field_pair_scope="global"))
    fibres = json.loads((run / "FIBRES.json").read_bytes())
    fibres.pop("coordinates")
    atomic_json(run / "FIBRES.json", fibres)
    with pytest.raises(ValueError, match="XYZ micrometres"):
        solve(run, dict(long, field_pair_scope="global"))

    # field-converge filters the source settings: it would silently drop the pairs.
    source = tmp_path / "source"
    source.mkdir()
    for name in ("PREPARED.json", "FIBRES.json"):
        atomic_json(source / name, dict(name=name))
    state = dict(
        schema="winding-field-run-v1",
        stages={
            stage: dict(receipt=name, sha256=file_sha(source / name))
            for stage, name in (("prepare", "PREPARED.json"), ("fibres", "FIBRES.json"))
        },
        config=dict(fibre_long_lags_um=[2000.0], field_coarse_factor=8),
    )
    atomic_json(source / "RUN.json", state)
    with pytest.raises(ValueError, match="field-converge would drop the long fibre pairs"):
        field_convergence._admit(source, 5, None, {})


def test_cli_and_config_long_pair_parity(tmp_path, monkeypatch):
    from winding_field import execution, reuse, workflow
    from winding_field.cli import main
    from winding_field.util import atomic_json

    received = []
    monkeypatch.setattr(workflow, "plan", lambda config: received.append(config.copy()) or {})
    flags = ["plan", "--source", str(tmp_path / "ct"), "--output", str(tmp_path / "out")]
    flags += ["--device", "cpu", "--field-coarse-factor", "8"]
    assert main([*flags, "--fibre-long-lags-um", "2000", "5000", "--fibre-long-weight", "250"]) == 0
    settings = tmp_path / "config.json"
    atomic_json(settings, dict(fibre_long_lags_um=[2000, 5000], fibre_long_weight=250))
    assert main([*flags, "--cli-config", str(settings)]) == 0
    assert received[0] == received[1]
    assert received[0]["fibre_long_lags_um"] == [2000.0, 5000.0]
    assert received[0]["fibre_long_weight"] == 250.0
    # A flag list replaces the file list.
    assert main([*flags, "--cli-config", str(settings), "--fibre-long-lags-um", "3000"]) == 0
    assert received[2]["fibre_long_lags_um"] == [3000.0]
    # The run identity: a reuse may change them, a resume may not.
    names = {"fibre_long_lags_um", "fibre_long_weight"}
    assert names <= reuse.VARIABLE and not names & set(execution.EXECUTION)


def test_long_pairs_hold_a_sheet_that_short_pairs_let_drift(tmp_path):
    """The mechanism: sheet normals tilted towards z make the edge targets ask for a change
    of W along z, the direction of the fibres. A chain of weak short links gives way; pairs
    over a long lag hold the two ends together, also on the lines that have no fibre."""
    shape = (40, 4, 12)
    lines = [(x, y) for x in (1, 5, 9) for y in (0, 2)]

    def drift(name, **config):
        run = long_run(tmp_path / name, shape=shape, chunk=8, tilt=0.1, lines=lines)
        base = dict(field_chunk=64, field_pair_scope="global", sweeps=1, rtol=1e-11, maxiter=40000)
        _, _, values = _solved(run, dict(base, fibre_weight=0.02, **config), shape)
        ends = values[-1] - values[0]  # (y, x): W(z max) - W(z min)
        on = np.zeros(ends.shape, bool)
        for x, y in lines:
            on[y, x] = True
        return abs(ends[on]).mean(), abs(ends[~on]).mean()

    short_on, short_off = drift("short")
    long_on, long_off = drift("long", fibre_long_lags_um=[60.0, 120.0], fibre_long_weight=2.0)
    print(f"end-to-end |dW| short only: on {short_on:.4f} off {short_off:.4f}")
    print(f"end-to-end |dW| with long : on {long_on:.4f} off {long_off:.4f}")
    assert short_on > 0.3 and short_off > 0.3
    assert long_on < short_on / 5 and long_off < short_off / 3
