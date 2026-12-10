import os

import numpy as np
import pytest
from scipy import sparse

from winding_field.flattening.slim_cuda import Backend, prepare


def test_direct_triangle_assembly_matches_weighted_arap_system():
    r, c = np.mgrid[:7, :9]
    v = np.stack((c, r, 0.2 * np.sin(c) * np.cos(r)), axis=-1).reshape(-1, 3)
    i = (r[:-1, :-1] * 9 + c[:-1, :-1]).ravel()
    f = np.concatenate((np.c_[i, i + 1, i + 9], np.c_[i + 1, i + 10, i + 9]))
    n = len(v)
    nf = len(f)
    seed = v[:, :2] * [1.3, 0.7]
    g, area, offsets, refs, rows, cols, csr, rhso, rhsr = prepare(v, f)
    g = g.reshape(nf, 3, 2)
    j = np.einsum("fvc,fvd->fcd", seed[f], g)
    u, s, vt = np.linalg.svd(j)
    rot = u @ vt
    weights = np.sqrt(1 + 1 / s + 1 / s**2 + 1 / s**3)
    w = (u * weights[:, None, :]) @ u.transpose(0, 2, 1)
    q = w @ w
    a = np.zeros((4 * nf, 2 * n))
    b = np.zeros(4 * nf)
    for t in range(nf):
        for out in range(2):
            for deriv in range(2):
                row = 4 * t + 2 * out + deriv
                b[row] = (w[t] @ rot[t])[out, deriv]
                for k in range(3):
                    for coord in range(2):
                        a[row, 2 * f[t, k] + coord] = w[t, out, coord] * g[t, k, deriv]
    mass = np.repeat(area, 4)
    expected = a.T @ (a * mass[:, None]) + np.eye(2 * n) * 1e-4
    expected_rhs = a.T @ (mass * b) + seed.ravel() * 1e-4
    values = []
    for k in range(len(cols)):
        value = 1e-4 if rows[k] == cols[k] else 0.0
        for ref in refs[offsets[k] : offsets[k + 1]]:
            if ref < 0:
                continue
            t, i, j = int(ref) // 9, (int(ref) % 9) // 3, int(ref) % 3
            value += area[t] * q[t, rows[k] % 2, cols[k] % 2] * (g[t, i] @ g[t, j])
        values.append(value)
    upper = sparse.csr_matrix((values, cols, csr), shape=(2 * n, 2 * n)).toarray()
    actual = upper + upper.T - np.diag(np.diag(upper))
    rhs = seed.ravel() * 1e-4
    wr = q @ rot
    for k in range(2 * n):
        for ref in rhsr[rhso[k // 2] : rhso[k // 2 + 1]]:
            t, i = int(ref) // 3, int(ref) % 3
            rhs[k] += area[t] * (wr[t, k % 2] @ g[t, i])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(rhs, expected_rhs, atol=1e-12, rtol=1e-12)


@pytest.fixture
def cuda_runtime():
    if os.environ.get("WINDING_REQUIRE_CUDA") != "1":
        pytest.skip("set WINDING_REQUIRE_CUDA=1 on a CUDA host")
    from winding_field.flattening.slim_cuda import identity

    assert identity()["precision"] == "float64"


def test_resident_solve_matches_reference_and_preserves_inputs(cuda_runtime, tmp_path):
    from winding_field.flattening.flatboi import resolve_app_run, solve_batch

    r, c = np.mgrid[:7, :9]
    vertices = np.stack((c, r, 0.2 * np.sin(c) * np.cos(r)), axis=-1).reshape(-1, 3)
    i = (r[:-1, :-1] * 9 + c[:-1, :-1]).ravel()
    faces = np.concatenate((np.c_[i, i + 1, i + 9], np.c_[i + 1, i + 10, i + 9]))
    seed = vertices[:, :2] * [1.3, 0.7]
    arrays = [(vertices, faces, seed)]
    snapshots = [a.copy() for a in arrays[0]]
    cpu, reference = solve_batch(arrays, resolve_app_run(offline=True))
    gpu, receipt = solve_batch(arrays, Backend())
    repeated, again = solve_batch(arrays, Backend())
    assert receipt["steps"] == reference["steps"]
    assert receipt["converged"] == reference["converged"]
    assert receipt["energy_last"] == pytest.approx(reference["energy_last"], rel=1e-8)
    np.testing.assert_allclose(gpu[0], cpu[0], atol=1e-4, rtol=1e-7)
    np.testing.assert_array_equal(gpu[0], repeated[0])
    for a, b in zip(arrays[0], snapshots):
        np.testing.assert_array_equal(a, b)


def test_cuda_selection_is_part_of_native_export_identity(cuda_runtime, monkeypatch):
    from winding_field.native_pipeline import _settings
    from winding_field.flattening.flatboi import native_slim_app

    monkeypatch.setenv("WINDING_SLIM_BACKEND", "flatboi")
    original = _settings(dict(flattening_method="slim", flattening_scope="sheet"))
    monkeypatch.setenv("WINDING_SLIM_BACKEND", "cuda")
    accelerated = _settings(dict(flattening_method="slim", flattening_scope="sheet"))
    assert original["parameterizer"] != accelerated["parameterizer"]
    assert accelerated["parameterizer"]["recipe"] == "cuda-resident-fp64-v1"
    assert isinstance(native_slim_app(None, accelerated["parameterizer"]["recipe"]), Backend)


def test_cuda_cancellation_releases_the_solve(cuda_runtime):
    from winding_field.flattening.slim_cuda import solve

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    seed = vertices[:, :2].copy()
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("cancelled test solve")

    with pytest.raises(RuntimeError, match="cancelled test solve"):
        solve(vertices, faces, seed, check=cancelled)
    result = solve(vertices, faces, seed)
    assert np.isfinite(result["uv"]).all()


def test_disconnected_chart_batch_matches_reference(cuda_runtime):
    from winding_field.flattening.flatboi import resolve_app_run, solve_batch

    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.1]])
    faces = np.array([[0, 1, 2]])
    charts = [
        (vertices, faces, vertices[:, :2] * [1.2, 0.8]),
        (vertices * 2, faces, vertices[:, :2] * [1.7, 2.3]),
    ]
    expected, reference = solve_batch(charts, resolve_app_run(offline=True))
    actual, receipt = solve_batch(charts, Backend())
    assert receipt["steps"] == reference["steps"]
    assert receipt["charts"] == 2
    assert receipt["energy_last"] == pytest.approx(reference["energy_last"], rel=1e-8)
    for cpu, gpu in zip(expected, actual):
        np.testing.assert_allclose(gpu, cpu, atol=1e-6, rtol=1e-7)
