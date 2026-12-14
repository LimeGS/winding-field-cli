import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from winding_surface_observations import (
    compute_overlap_coupling,
    orient_tile_normals_to_phase,
    WindingTile,
)

from winding_field import (
    surface_cache as cache,
    surface_pipeline,
    surface_overlap,
    winding_surface as ws,
)
from test_surface_pipeline import inferred


@pytest.mark.parametrize(
    "step,offset",
    [(1.0, 4.0), (8.64, 8.64 * 4), (8.64, 0.0), (1.0, 4.25), (1.0, np.nextafter(4.0, 5.0))],
)
def test_same_coupling_for_exact_and_fractional_grids(step, offset, monkeypatch):
    rng = np.random.default_rng(73)
    shape = (9, 11, 13)

    def make(x):
        return WindingTile(
            str(x),
            np.array([x, 0.0, 0.0]),
            np.full(3, step),
            shape,
            rng.random(shape, dtype="f4"),
            rng.normal(size=shape + (3,)).astype("f4"),
            rng.normal(size=shape),
            None,
            rng.random(shape, dtype="f4"),
            None,
        )

    a, b = make(0), make(offset)
    if step == 1 and offset == 4:
        monkeypatch.setattr(
            surface_overlap,
            "_sample_tile_overlap",
            lambda *a: pytest.fail("interpolated an exact intersection"),
        )
        monkeypatch.setattr(
            surface_overlap,
            "compute_overlap_coupling",
            lambda *a: pytest.fail("skipped direct read"),
        )
    assert surface_overlap.coupling(a, b) == compute_overlap_coupling(a, b)
    b.phase.fill(0)
    assert surface_overlap.coupling(a, b) == compute_overlap_coupling(a, b)


def test_prediction_matches_two_core_alignments():
    rng = np.random.default_rng(43)
    shape = (7, 8, 13)
    normals = rng.standard_normal(shape + (3,)).astype("f4")
    normals[1] = 0
    spacing = np.array([8.64, 9.0, 9.6])
    for phase in (rng.random(shape, dtype="f4"), np.zeros(shape, "f4")):
        prob = rng.random(shape, dtype="f4")
        first, _ = orient_tile_normals_to_phase(normals, phase, prob, spacing)
        second, g = orient_tile_normals_to_phase(first, phase, prob, spacing)
        for x, y in zip(
            cache.align_prediction(normals, phase, prob, spacing), (first, second, g), strict=True
        ):
            np.testing.assert_array_equal(x, y, strict=True)


@pytest.mark.parametrize("spill", [False, True])
def test_retained_windows_once_and_mutation(tmp_path, monkeypatch, spill):
    from winding_field import surface_pipeline as pipeline

    monkeypatch.setenv("WF_LOCAL_SURFACE_BATCH", "1")
    old = inferred(tmp_path, monkeypatch)
    entries = old["manifest_tiles"]
    expected = ws._synchronize_store(entries)
    if spill:
        monkeypatch.setenv("WINDING_SURFACE_TILE_CACHE_BYTES", "1")
        monkeypatch.setattr(cache.shutil, "disk_usage", lambda p: SimpleNamespace(free=128 << 30))
    counts = []
    loader = cache.load_winding_tiles_manifest

    def count(*a, **kw):
        counts.append(1)
        return loader(*a, **kw)

    monkeypatch.setattr(cache, "load_winding_tiles_manifest", count)
    session = pipeline.Session(1)
    with session.activate(None, run=tmp_path):
        local = session.windows
        local.validate_manifest({"path": old["manifest_path"]})
        monkeypatch.setattr(pipeline, "file_sha", lambda p: pytest.fail("rehash"))
        monkeypatch.setattr(
            pipeline, "predict", lambda *a: pytest.fail("predicted a retained window")
        )
        assert inferred(tmp_path, monkeypatch) == old
        assert ws._synchronize_store(entries, stop=lambda: True) is None
        signs, audit = ws._synchronize_store(entries)
        np.testing.assert_array_equal(signs, expected[0])
        assert audit == expected[1]
        store = ws.WindingTileStore(entries, signs, {})
        for i, e in enumerate(entries):
            basic = store.get_tile(i, include_embedding=False)
            full = store.get_tile(i)
            ref = ws._load_tile_arrays(e)
            for attr in (
                "phase",
                "surface_prob",
                "normal_xyz",
                "grad_phi_xyz",
                "feather",
                "embedding",
            ):
                np.testing.assert_array_equal(getattr(full, attr), getattr(ref, attr), strict=True)
            assert basic.grad_phi_xyz is full.grad_phi_xyz
        assert local.loads == len(entries)
        assert bool(local.spilled) == spill
        assert local.used <= local.budget
        assert counts == [1]
        path = Path(entries[-1]["path"])
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="window changed"):
            store.get_tile(len(entries) - 1)
    assert session.windows is None


def test_fresh_windows_reuse_decoded_gradients(tmp_path, monkeypatch):
    session = surface_pipeline.Session(1)
    with session.activate(None, run=tmp_path):
        result = inferred(tmp_path, monkeypatch)
        entries = result["manifest_tiles"]
        assert len(session.windows.tiles) == len(entries)
        monkeypatch.setattr(
            ws, "_load_tile_arrays", lambda *a, **kw: pytest.fail("duplicate decode")
        )
        ws._synchronize_store(entries)
        assert session.windows.loads == 0
        progress = json.loads((tmp_path / "winding-surface-source/PROGRESS.json").read_text())
        assert progress["phase"] in ("Anchor normals", "Radial orientation")


def test_cache_budget_and_no_space(tmp_path, monkeypatch):
    monkeypatch.delenv("WINDING_SURFACE_TILE_CACHE_BYTES", raising=False)
    monkeypatch.setattr(cache, "available_memory", lambda: 150 << 30)
    assert cache.cache_budget() == 75 << 30
    monkeypatch.setenv("WINDING_SURFACE_TILE_CACHE_BYTES", "512")
    c = cache.LocalWindows(tmp_path)
    c.configure((2, 3, 4), 0)
    monkeypatch.setattr(cache.shutil, "disk_usage", lambda p: SimpleNamespace(free=100))
    c.keep(tmp_path / "x", "a", (np.zeros(1200),))
    assert c.used == c.spilled == 0 and not c.tiles
