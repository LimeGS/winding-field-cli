"""Experimental field correction from same-fibre chains: statistic, cuts, fit, score, sidecar."""

import json
import math

import numpy as np
import pytest

from winding_field import field_correction as fc

PITCH = 1.0  # world units per sheet, so the field has one sheet per unit
SHEET_STEP = 2.0
UMBILICUS = [[50.0, 50.0, -5.0], [52.0, 51.0, 65.0]]
STEP = 0.5
R_MIN = 5 * PITCH
LAGS = (2.0, 5.0, 10.0)


def _centre(z):
    cp = np.asarray(UMBILICUS)
    return np.interp(z, cp[:, 2], cp[:, 0]), np.interp(z, cp[:, 2], cp[:, 1])


def _field(drift=None):
    """``sample`` of the exact spiral field W = sheet_step * (r / pitch + drift(x))."""

    def sample(points):
        cx, cy = _centre(points[:, 2])
        sheets = np.hypot(points[:, 0] - cx, points[:, 1] - cy) / PITCH
        if drift is not None:
            sheets = sheets + drift(points)
        return SHEET_STEP * sheets, np.ones(len(points), bool)

    return sample


def _on_sheet(n, theta, z, h=1):
    """Points of sheet ``n``: r / pitch - h * theta / (2 pi) = n, theta unwrapped."""
    cx, cy = _centre(z)
    r = PITCH * (n + h * theta / math.tau)
    return np.stack([cx + r * np.cos(theta), cy + r * np.sin(theta), z], axis=1)


def _chains(count, seed, *, z_range=(5.0, 55.0), h=1):
    """Fibres in the true sheets: arcs that climb or fall, and near-vertical runs."""
    rng = np.random.default_rng(seed)
    out = []
    for chain_id in range(count):
        n = int(rng.integers(9, 24))
        start = rng.uniform(-math.pi, math.pi)
        turn = rng.uniform(1.0, 3.5) if chain_id % 3 else rng.uniform(0.02, 0.1)
        span = z_range[1] - z_range[0]
        rise = span * (rng.uniform(-0.2, 0.2) if chain_id % 3 else rng.uniform(0.3, 0.6))
        z0 = rng.uniform(z_range[0] + max(0.0, -rise), z_range[1] - max(0.0, rise))
        # Dense enough that the chords of the polyline leave the sheet by under 1e-5 sheets.
        t = np.linspace(0.0, 1.0, 4000)
        out.append((chain_id, _on_sheet(n, start + turn * t, z0 + rise * t, h)))
    return out


def _gather(chains, sample, h=1, **kwargs):
    settings = dict(
        umbilicus=UMBILICUS, h=h, sheet_step=SHEET_STEP, sample=sample, step=STEP, r_min=R_MIN
    )
    return fc.gather(chains, **{**settings, **kwargs})


def _halves(samples):
    even = fc.split(samples.chain)
    return samples.subset(even), samples.subset(~even)


def _held_out(samples, model, seed=7):
    scores = fc.score(samples, model(samples.points), LAGS, np.random.default_rng(seed))
    return scores, fc.status(scores[1])


def _noisy(samples, sigma, seed):
    noise = np.random.default_rng(seed).normal(0.0, sigma, len(samples.s))
    return fc.Samples(samples.points, samples.s + noise, samples.piece, samples.chain, STEP)


def _binding(**changes):
    values = dict(
        field=dict(kind="npy", path="/somewhere/w.npy", sha256="ab" * 32),
        geometry=dict(
            frame="world",
            voxel_um=8.0,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[61, 101, 101],
            sheet_step=SHEET_STEP,
        ),
        umbilicus=UMBILICUS,
        h=1,
        sheet_step=SHEET_STEP,
        chains=dict(sha256="cd" * 32, id="fibre id of the file"),
    )
    return fc.binding(**{**values, **changes})


def test_exact_spiral_without_drift_gives_no_correction_and_no_gain():
    samples = _gather(_chains(120, 1), _field())
    assert np.ptp(samples.s[samples.piece == 0]) < 1e-5
    train, test = _halves(_noisy(samples, 0.02, 3))
    for model, spacing in (("affine", None), ("lattice", 10.0)):
        result = fc.fit(train, model=model, sheets_per_unit=1 / PITCH, spacing=spacing)
        assert np.max(np.abs(result.model(samples.points))) < 0.02
        scores, verdict = _held_out(test, result.model)
        assert verdict == "NO_GAIN"
        assert abs(scores[1]["difference"]) < 2e-3
    exact = fc.fit(_halves(samples)[0], model="affine", sheets_per_unit=1 / PITCH)
    assert np.max(np.abs(exact.model(samples.points))) < 1e-5


def test_affine_drift_is_recovered_and_removed_on_held_out_chains():
    tilt = np.array([0.004, -0.003, 0.006])
    samples = _gather(_chains(120, 2), _field(lambda p: p @ tilt))
    train, test = _halves(samples)
    result = fc.fit(train, model="affine", sheets_per_unit=1 / PITCH)
    np.testing.assert_allclose(result.model.parameters["gradient"], -tilt, atol=1e-6)
    assert abs(np.mean(result.model(train.points))) < 1e-9  # gauge
    scores, verdict = _held_out(test, result.model)
    assert verdict == "GAIN"
    assert [entry["lag_samples"] for entry in scores] == [4, 10, 20]
    for entry in scores:
        assert entry["median_before"] > 5e-3 and entry["median_after"] < 1e-5
        assert entry["ci95"][1] < 0
    # A constant added to W changes no fitted value, and the bootstrap is seeded.
    shifted = _gather(_chains(120, 2), _field(lambda p: p @ tilt + 37.25))
    again = fc.fit(_halves(shifted)[0], model="affine", sheets_per_unit=1 / PITCH)
    np.testing.assert_allclose(again.model(samples.points), result.model(samples.points), atol=1e-9)
    assert _held_out(test, result.model)[0] == scores


def test_lattice_beats_affine_on_smooth_drift_that_is_not_affine():
    def drift(p):
        return 0.35 * np.sin(p[:, 2] / 9.0) + 0.25 * np.cos((p[:, 0] - 50.0) / 8.0)

    samples = _gather(_chains(600, 4), _field(drift))
    train, test = _halves(samples)
    affine = fc.fit(train, model="affine", sheets_per_unit=1 / PITCH)
    lattice = fc.fit(train, model="lattice", sheets_per_unit=1 / PITCH, spacing=6.0)
    by_affine, _ = _held_out(test, affine.model)
    by_lattice, verdict = _held_out(test, lattice.model)
    assert verdict == "GAIN"
    for a, b in zip(by_affine, by_lattice):
        assert b["median_after"] < 0.5 * a["median_after"]
        assert b["median_after"] < 0.35 * b["median_before"]
    assert abs(lattice.model.c[lattice.model.support].mean()) < 1e-12  # gauge
    # c is not compared with the injected drift: chains stay in a sheet, so a function of
    # the sheet number is invisible to them and the fit is free in it.
    assert lattice.model.supported(test.points).mean() > 0.5


def _stepped(samples, seed, direction):
    """A fifth of the chains jump one sheet part of the way along."""
    rng = np.random.default_rng(seed)
    s = samples.s.copy()
    for piece in np.unique(samples.piece):
        rows = np.flatnonzero(samples.piece == piece)
        if samples.chain[rows[0]] % 5 == 0:
            cut = rows[int(len(rows) * rng.uniform(0.6, 0.9))]
            upward = samples.points[rows[-1], 2] > samples.points[rows[0], 2]
            if direction == "random":
                upward = rng.random() < 0.5
            s[rows[rows >= cut] if upward else rows[rows < cut]] += 1.0
    return fc.Samples(samples.points, s, samples.piece, samples.chain, STEP)


def test_huber_holds_the_fit_when_a_fifth_of_the_chains_step_one_sheet():
    tilt = np.array([0.004, -0.003, 0.006])
    samples = _gather(_chains(300, 5), _field(lambda p: p @ tilt))

    def errors(direction):
        train, _ = _halves(_stepped(samples, 11, direction))
        fits = [
            fc.fit(train, model="affine", sheets_per_unit=1 / PITCH, delta=delta)
            for delta in (fc.HUBER_DELTA, 1e6)
        ]
        assert fits[0].diagnostics["outside_delta"] > 0
        return [np.linalg.norm(np.add(f.model.parameters["gradient"], tilt)) for f in fits]

    # Steps in either direction: under a quarter of the tilt, least squares twice as far.
    robust, squares = errors("random")
    assert robust < 2e-3 < 3e-3 < squares
    # Steps that all go up in z look like drift. Huber bounds their pull by delta but
    # does not remove it: the error is about half of least squares, not zero.
    robust, squares = errors("up")
    assert 0.4 * squares < robust < 0.55 * squares and squares > 0.012


@pytest.mark.parametrize("h", [1, -1])
def test_unwrapping_across_the_branch_cut_for_both_handedness(h):
    # Two and a half turns through theta = pi, in either direction of travel.
    for direction in (1, -1):
        theta = direction * np.linspace(0.5, 0.5 + 2.5 * math.tau, 40000)
        chain = _on_sheet(14, theta, np.linspace(10.0, 40.0, len(theta)), h)
        samples = _gather([(0, chain)], _field(), h=h)
        assert samples.counts["pieces"] == 1
        np.testing.assert_allclose(samples.s, samples.s[0], atol=1e-5)
        assert abs(samples.s[0] - 14) < 1e-9
        # The wrong handedness is not constant along the chain: it runs with theta.
        wrong = _gather([(0, chain)], _field(), h=-h)
        assert np.ptp(wrong.s) > 4.0
    wrapped = np.array([3.0, -3.1, -2.9, 3.1])
    np.testing.assert_allclose(np.diff(fc.unwrap(wrapped)), [math.tau - 6.1, 0.2, 6.0 - math.tau])


def test_chain_cuts():
    assert fc.pieces([1, 1, 0, 1, 1, 1, 0, 1], np.zeros(8)) == [(0, 2), (3, 6)]
    assert fc.pieces([1, 1, 1, 1], [0.0, 0.1, 2.0, 2.1]) == [(0, 2), (2, 4)]
    assert fc.pieces([1, 0, 1], np.zeros(3)) == [] and fc.pieces([], []) == []
    np.testing.assert_allclose(
        fc.resample([[0, 0, 0], [0, 0, 0], [3, 0, 0], [3, 4, 0]], 2.0),
        [[0, 0, 0], [2, 0, 0], [3, 1, 0], [3, 3, 0]],
    )

    theta = np.linspace(0.3, 1.5, 200)
    arc = _on_sheet(12, theta, np.linspace(20.0, 30.0, 200))

    def holed(points):
        w, valid = _field()(points)
        return w, valid & ~((points[:, 2] > 24.0) & (points[:, 2] < 26.0))

    cut = _gather([(4, arc)], holed)
    assert cut.counts["pieces"] == 2 and cut.counts["invalid_w"] > 0
    assert not np.any((cut.points[:, 2] > 24.0) & (cut.points[:, 2] < 26.0))
    assert set(cut.chain) == {4} and list(np.unique(cut.piece)) == [0, 1]

    # A vertical fibre that leaves the umbilicus in z keeps only the part with a centre.
    rising = _on_sheet(12, np.full(200, 0.4), np.linspace(50.0, 80.0, 200))
    high = _gather([(0, rising)], _field())
    assert high.counts["no_centre"] > 0 and high.points[:, 2].max() <= 65.0
    # The same fibre has no centre at all when the grid box does not hold the axis.
    box = ([60.0, 0.0, 0.0], [100.0, 100.0, 60.0])
    assert len(_gather([(0, rising)], _field(), box=box).s) == 0

    # A straight line through the axis is cut where it comes within r_min.
    cx, cy = _centre(30.0)
    line = np.stack([np.linspace(cx - 21, cx + 21, 400), np.full(400, cy + 0.2)], axis=1)
    line = np.column_stack([line, np.full(400, 30.0)])
    crossing = _gather([(0, line)], _field())
    assert crossing.counts["pieces"] == 2 and crossing.counts["near_axis"] > 0
    assert np.hypot(crossing.points[:, 0] - cx, crossing.points[:, 1] - cy).min() >= R_MIN
    # With r_min out of the way the half turn at the axis still cuts it.
    turning = _gather([(0, line)], _field(), r_min=1e-3, step=2.0)
    assert turning.counts["pieces"] == 2 and turning.counts["near_axis"] == 0

    with pytest.raises(ValueError, match="distinct"):
        _gather([(1, arc), (1, arc)], _field())
    with pytest.raises(ValueError, match="kept or dropped whole"):
        cut.subset(np.arange(len(cut.s)) < 3)
    assert list(fc.split(np.array([0, 1, 2, 7, -3]))) == [True, False, True, False, False]


def test_region_without_chains_holds_the_nearest_supported_value():
    tilt = np.array([0.004, -0.003, 0.006])
    low = _chains(200, 6, z_range=(5.0, 20.0))
    high = [(i + 200, p) for i, p in _chains(200, 8, z_range=(45.0, 60.0))]
    samples = _gather(low + high, _field(lambda p: p @ tilt))
    result = fc.fit(samples, model="lattice", sheets_per_unit=1 / PITCH, spacing=5.0)
    model = result.model
    origin = np.asarray(model.parameters["origin"])
    z = origin[2] + 5.0 * np.arange(model.c.shape[2])
    gap = (z >= 30.0) & (z <= 35.0)
    assert gap.any() and not model.support[:, :, gap].any()
    assert model.support[:, :, z < 20.0].any() and model.support[:, :, z > 45.0].any()
    assert result.diagnostics["supported_nodes"] == np.count_nonzero(model.support)
    assert not model.c.flags.writeable and not model.support.flags.writeable

    supported = np.argwhere(model.support)
    rng = np.random.default_rng(0)
    for node in np.argwhere(~model.support)[rng.permutation(np.count_nonzero(~model.support))[:60]]:
        distance = np.sum((supported - node) ** 2, axis=1)
        nearest = supported[distance == distance.min()]
        assert model.c[tuple(node)] in model.c[tuple(nearest.T)]
    # Nothing is extrapolated: outside the lattice the value is the one at its face.
    far = np.array([[1e6, 50.0, 12.0], [-1e6, -1e6, 1e6]])
    face = np.clip(far, origin, origin + 5.0 * (np.array(model.c.shape) - 1))
    assert np.array_equal(model(far), model(face))
    assert np.abs(model(far)).max() <= np.abs(model.c[model.support]).max()
    assert not model.supported(far).any()
    assert not model.supported(np.array([[50.0, 62.0, 32.5]]))[0]

    affine = fc.fit(samples, model="affine", sheets_per_unit=1 / PITCH).model
    box = np.asarray(affine.parameters["support_box"])
    assert np.array_equal(affine(far), affine(np.clip(far, box[0], box[1])))
    assert list(affine.supported(np.array([far[0], samples.points[0]]))) == [False, True]


def test_gradient_above_the_cap_is_refused():
    steep = np.array([0.0, 0.0, 0.3])
    samples = _gather(_chains(120, 9), _field(lambda p: p @ steep))
    for model, spacing in (("affine", None), ("lattice", 10.0)):
        with pytest.raises(ValueError, match="exceeds the cap"):
            fc.fit(samples, model=model, sheets_per_unit=1 / PITCH, spacing=spacing)
        allowed = fc.fit(
            samples, model=model, sheets_per_unit=1 / PITCH, spacing=spacing, gradient_cap=0.5
        )
        assert 0.29 < allowed.diagnostics["max_gradient"] <= allowed.diagnostics["gradient_limit"]
        # The same c on a field four times denser is under the default cap.
        fc.fit(samples, model=model, sheets_per_unit=4 / PITCH, spacing=spacing)
    with pytest.raises(ValueError, match="affine' or 'lattice"):
        fc.fit(samples, model="z-table", sheets_per_unit=1.0)
    with pytest.raises(ValueError, match="lattice spacing"):
        fc.fit(samples, model="lattice", sheets_per_unit=1.0)


def _fitted(model, spacing=None):
    tilt = np.array([0.004, -0.003, 0.006])
    samples = _gather(_chains(120, 2), _field(lambda p: p @ tilt))
    train, test = _halves(samples)
    result = fc.fit(train, model=model, sheets_per_unit=1 / PITCH, spacing=spacing)
    return result, fc.score(test, result.model(test.points), LAGS, np.random.default_rng(5)), test


@pytest.mark.parametrize("model,spacing", [("affine", None), ("lattice", 10.0)])
def test_sidecar_is_reproducible_and_checked_on_load(tmp_path, model, spacing):
    names = {"CORRECTION.json"} | ({"c.npy", "support.npy"} if model == "lattice" else set())
    for directory in ("a", "b/nested"):
        result, scores, test = _fitted(model, spacing)
        manifest = fc.write(tmp_path / directory, result, _binding(), scores=scores, decision_lag=5)
        assert {p.name for p in (tmp_path / directory).iterdir()} == names
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b/nested" / name).read_bytes()
    text = (tmp_path / "a/CORRECTION.json").read_text()
    assert str(tmp_path) not in text and "/somewhere" not in text and "path" not in text
    assert manifest["schema"] == "winding-field-correction-v1" and manifest["status"] == "GAIN"
    assert manifest["binding"]["split_rule"] == "chain-id-parity-v1"
    assert set(manifest["environment"]) == {"python", "numpy", "scipy", "platform", "machine"}

    expect = dict(_binding(), field=dict(kind="npy", path="/moved/w.npy", sha256="ab" * 32))
    loaded = fc.load(tmp_path / "a", expect=expect, require_gain=True)
    assert loaded.status == "GAIN" and loaded.sha256 == manifest["sha256"]
    assert loaded.manifest == manifest
    assert np.array_equal(loaded(test.points), result.model(test.points))
    if model == "lattice":
        with pytest.raises(ValueError, match="read-only"):
            loaded.model.c[0, 0, 0] = 1.0

    other = [[50.0, 50.0, -5.0], [52.0, 51.5, 65.0]]
    for key, value in (
        ("h", -1),
        ("umbilicus", other),
        ("sheet_step", 1.0),
        ("field", dict(kind="npy", sha256="ef" * 32)),
        ("geometry", dict(_binding()["geometry"], voxel_um=4.0)),
    ):
        with pytest.raises(ValueError, match=f"another {key}"):
            fc.load(tmp_path / "a", expect={key: value})

    edited = json.loads(text)
    edited["status"] = "NO_GAIN"
    (tmp_path / "a/CORRECTION.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="fingerprint"):
        fc.load(tmp_path / "a")
    if model == "lattice":
        path = tmp_path / "b/nested/c.npy"
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="checksum mismatch: c.npy"):
            fc.load(tmp_path / "b/nested")


def test_no_gain_sidecar_is_a_diagnostic_that_extraction_refuses(tmp_path):
    samples = _noisy(_gather(_chains(120, 1), _field()), 0.02, 3)
    train, test = _halves(samples)
    result = fc.fit(train, model="affine", sheets_per_unit=1 / PITCH)
    scores = fc.score(test, result.model(test.points), LAGS, np.random.default_rng(5))
    manifest = fc.write(tmp_path, result, _binding(), scores=scores, decision_lag=5.0)
    assert manifest["status"] == "NO_GAIN" and fc.load(tmp_path).status == "NO_GAIN"
    with pytest.raises(ValueError, match="NO_GAIN"):
        fc.load(tmp_path, require_gain=True)
    with pytest.raises(ValueError, match="decision lag"):
        fc.write(tmp_path / "x", result, _binding(), scores=scores, decision_lag=7.0)
    with pytest.raises(ValueError, match="without a path"):
        _binding(chains=dict(path="/data/fibers.afv"))
    assert fc.status(dict(pairs=0)) == "NO_GAIN"


@pytest.mark.parametrize("model,spacing", [("affine", None), ("lattice", 10.0)])
def test_a_node_has_the_same_value_from_any_crop(tmp_path, model, spacing):
    result, scores, _ = _fitted(model, spacing)
    fc.write(tmp_path, result, _binding(), scores=scores, decision_lag=5.0)
    correction = fc.load(tmp_path)
    origin, step = [3.3, -1.7, 0.9], [0.37, 0.41, 0.53]
    whole = correction.nodes([0, 0, 0], [70, 130, 140], origin, step)
    assert whole.shape == (70, 130, 140) and np.ptp(whole) > 0
    for lo, hi in (
        ([0, 0, 0], [1, 130, 140]),
        ([13, 57, 101], [14, 59, 103]),
        ([5, 9, 2], [69, 77, 139]),
    ):
        crop = correction.nodes(lo, hi, origin, step)
        assert np.array_equal(crop, whole[tuple(slice(a, b) for a, b in zip(lo, hi))])
    node = np.array([41, 77, 120])
    point = np.asarray(origin) + node[::-1] * np.asarray(step)
    assert correction(point) == whole[tuple(node)]
    assert np.array_equal(
        result.model.nodes([40, 70, 110], [45, 80, 125], origin, step), whole[40:45, 70:80, 110:125]
    )


class _Grid:
    """The read interface of FieldSource over an in-memory linear field."""

    origin = np.array([10.0, 20.0, 30.0])
    spacing = np.array([0.5, 0.25, 2.0])
    shape = (70, 90, 150)
    slope = np.array([0.3, -0.2, 0.05])

    def __init__(self):
        self.reads = []

    def read(self, lo, hi):
        self.reads.append((tuple(lo), tuple(hi)))
        z, y, x = (np.arange(a, b) for a, b in zip(lo, hi))
        world = [self.origin[i] + v * self.spacing[i] for i, v in enumerate((x, y, z))]
        values = (
            self.slope[0] * world[0][None, None, :]
            + self.slope[1] * world[1][None, :, None]
            + self.slope[2] * world[2][:, None, None]
        )
        valid = np.ones(values.shape, bool)
        valid &= ~((z[:, None, None] == 40) & (y[None, :, None] == 40) & (x[None, None, :] == 40))
        return values, valid


def test_sample_field_reads_blocks_and_needs_eight_valid_corners():
    grid = _Grid()
    rng = np.random.default_rng(2)
    top = grid.origin + (np.array(grid.shape[::-1]) - 1) * grid.spacing
    points = rng.uniform(grid.origin, top, (400, 3))
    points[0] = grid.origin + np.array([40.5, 39.5, 39.5]) * grid.spacing  # touches the hole
    points[1] = top  # the last node is inside
    points[2] = top + [0.0, 0.0, 1e-6]  # just outside
    points[3] = np.nan
    w, valid, slope = fc.sample_field(grid, points)
    expected = np.ones(400, bool)
    expected[[0, 2, 3]] = False
    assert np.array_equal(valid, expected)
    np.testing.assert_allclose(w[valid], points[valid] @ grid.slope, rtol=0, atol=1e-11)
    np.testing.assert_allclose(slope[valid], np.linalg.norm(grid.slope), atol=1e-9)
    assert not w[~valid].any() and len(grid.reads) == len(set(grid.reads)) <= 2 * 2 * 3
    assert all(b - a <= fc.SAMPLE_BLOCK + 1 for lo, hi in grid.reads for a, b in zip(lo, hi))
    empty = fc.sample_field(grid, np.empty((0, 3)))
    assert [len(v) for v in empty] == [0, 0, 0]
