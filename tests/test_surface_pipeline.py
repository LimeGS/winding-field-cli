import json
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest
import torch

from winding_field import (
    scroll,
    scroll_checkpoint,
    surface_pipeline as pipeline,
    winding_surface as surface,
)
from winding_field.util import file_sha


def inferred(tmp_path, monkeypatch, stop=None, constant=False):
    class Encoder:
        def __init__(self, **kwargs):
            pass

        def predict(self, ct):
            data = ct.astype(np.float32)
            normal = np.zeros((*ct.shape, 3), np.float32)
            normal[..., 0] = 1
            return dict(surface_prob=data / 30, normal_xyz=normal, phase=data / 4, embedding=normal)

        def predict_batch(self, inputs):
            return [self.predict(x) for x in inputs]

    monkeypatch.setattr(surface, "checkpoint", lambda *a, **kw: None)
    monkeypatch.setattr(surface, "WindingSurfaceEncoder", Encoder)

    def sample(indices):
        return (
            np.zeros((16, 16, 16), np.uint8)
            if constant
            else np.broadcast_to(indices[-1], (16, 16, 16)).astype("u1")
        )

    volume = SimpleNamespace(identity={"source": "fixture"}, sample=sample)
    geom = dict(
        shape_zyx=[16, 16, 48],
        roi_lo_zyx=[0] * 3,
        spacing_xyz=[1] * 3,
        origin_xyz=[0] * 3,
        stride=1,
        frame="ct",
    )
    config = dict(winding_tile_size=16, winding_tile_stride=8, invalid_value=0)
    return surface._prepare_inferred(volume, tmp_path, config, geom, stop=stop)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_windows_match_reference_and_detect_corruption(tmp_path, monkeypatch, batch):
    reference = inferred(tmp_path / "baseline", monkeypatch)
    monkeypatch.setenv("WF_LOCAL_SURFACE_BATCH", str(batch))
    actual = inferred(tmp_path, monkeypatch)
    assert actual == inferred(tmp_path, monkeypatch)
    for expected, item in zip(reference["manifest_tiles"], actual["manifest_tiles"], strict=True):
        assert item["origin_xyz"] == expected["origin_xyz"]
        assert file_sha(item["path"]) == item["sha256"]
        with ZipFile(item["path"]) as z:
            assert all(x.compress_type == ZIP_STORED for x in z.infolist())
        with np.load(expected["path"]) as before, np.load(item["path"]) as after:
            assert before.files == after.files
            for key in before.files:
                np.testing.assert_array_equal(before[key], after[key], strict=True)
    from pathlib import Path

    Path(item["path"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        inferred(tmp_path, monkeypatch)


def test_stop_and_resume_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setenv("WF_LOCAL_SURFACE_BATCH", "1")
    root = tmp_path / "winding-surface-source"
    monkeypatch.setattr(pipeline, "capacity", lambda *a: (1, 1))
    assert (
        inferred(tmp_path, monkeypatch, stop=lambda: (root / "WORK.json").exists(), constant=True)
        is None
    )
    assert 0 < len(json.loads((root / "WORK.json").read_text())) < 5
    assert len(inferred(tmp_path, monkeypatch, constant=True)["tile_hashes"]) == 5
    assert json.loads((root / "TIMING.json").read_text())["reused"] > 0


def test_failed_write_not_committed(tmp_path, monkeypatch):
    monkeypatch.setenv("WF_LOCAL_SURFACE_BATCH", "1")

    def fail(stream, **kw):
        stream.write(b"partial")
        raise OSError("full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="full"):
        inferred(tmp_path, monkeypatch)
    assert not list(tmp_path.rglob("*.npz"))
    assert not list(tmp_path.rglob("WORK.json"))


def test_retry_preserves_every_input():
    def oom(x):
        raise torch.cuda.OutOfMemoryError

    encoder = SimpleNamespace(predict_batch=oom, predict=lambda x: x)
    assert pipeline.predict(encoder, [1, 2, 3, 4], 4) == ([1, 2, 3, 4], 1)
    encoder.predict = oom
    with pytest.raises(torch.cuda.OutOfMemoryError):
        pipeline.predict(encoder, [1], 1)


def test_phase_grid_matches_merge(tmp_path):
    from winding_field.artifacts import Tiles
    from winding_field.field import map_axes
    from winding_field.util import atomic_json

    meta = dict(
        surface_method="winding-surface",
        origin_xyz=[1, 2, 3],
        spacing_xyz=[1, 1, 1],
        shape_zyx=[35, 11, 15],
    )
    atomic_json(tmp_path / "PREPARED.json", meta)
    maps = Tiles(tmp_path / "maps", meta["shape_zyx"], 8, {})
    rng = np.random.default_rng(7)
    for key in maps.keys():
        lo, hi = maps.box(key)
        maps.write(key, dict(surface_phase=rng.random(tuple(hi - lo), dtype=np.float32)))
    geometry = dict(meta, shape_zyx=[18, 6, 8], spacing_xyz=[1.9, 1.8, 2.0])
    out = tmp_path / "phase.npy"
    scroll_checkpoint.phase_grid(tmp_path, out, geometry)
    lo, hi = np.array([3, 0, 1]), np.array([18, 5, 8])
    expected = maps.sample(("surface_phase",), map_axes(meta, geometry, lo, hi))["surface_phase"]
    maps.close()
    tile = scroll._Tile.__new__(scroll._Tile)
    tile.run, tile.geometry, tile.maps, tile.phase = tmp_path, geometry, None, None
    atomic_json(tmp_path / "MERGE_INPUT.json", dict(phase_sha256=file_sha(out)))
    np.testing.assert_array_equal(tile.merge_phase(lo, hi), expected, strict=True)
    tile.phase = None
    out.write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        tile.merge_phase(lo, hi)


def test_publish_failure_preserves_retriable_run(tmp_path, monkeypatch):
    from winding_field.util import atomic_json

    root = tmp_path / "plan"
    atomic_json(
        root / "TILES.json",
        dict(
            schema=scroll.PLAN_SCHEMA,
            surface_model="winding-surface",
            tiles=[dict(id="a", supported=True)],
            run_args=[],
        ),
    )
    args = scroll._parser().parse_args(
        [
            "tiles",
            str(root),
            "--surface-scratch",
            str(tmp_path / "scratch"),
            "--cleanup-surface-cache",
            "--gpus",
            "",
        ]
    )
    run = scroll_checkpoint.local_root(args.surface_scratch, root) / "tiles/a"
    dest = root / "tiles/a"
    atomic_json(run / "RUN.json", dict(status="COMPLETE", stages={"field": {}}))
    atomic_json(run / "PREPARED.json", {})
    checkpoint = run / "field/CHECKPOINT.json"
    atomic_json(checkpoint, dict(chunks={}))
    atomic_json(
        run / "FIELD.json",
        dict(checkpoint_sha256=file_sha(checkpoint), geometry=dict(shape_zyx=[1] * 3)),
    )
    monkeypatch.setattr(
        scroll_checkpoint, "phase_grid", lambda _, p, g: np.save(p, np.zeros((1, 1, 1)))
    )
    with monkeypatch.context() as patch:
        patch.setattr(scroll_checkpoint.shutil, "copyfile", lambda _, p: p.write_bytes(b"corrupt"))
        with pytest.raises(ValueError, match="copy mismatch"):
            scroll.run_tiles(args)
    assert checkpoint.exists() and not dest.exists() and not list(root.glob(".publish-*"))
    assert scroll.run_tiles(args)["DONE"] == 1
    assert (dest / "phase.npy").exists() and not run.exists()
    assert scroll.run_tiles(args)["DONE"] == 1
    args.surface_batch = 2
    with pytest.raises(ValueError, match="batch changed"):
        scroll.run_tiles(args)


def test_local_rejects_imported_predictions(tmp_path):
    from winding_field.util import atomic_json

    atomic_json(
        tmp_path / "TILES.json",
        dict(
            schema=scroll.PLAN_SCHEMA,
            surface_model="winding-surface",
            tiles=[],
            run_args=["--winding-tiles", "a"],
        ),
    )
    args = scroll._parser().parse_args(
        [
            "tiles",
            str(tmp_path),
            "--surface-scratch",
            str(tmp_path / "scratch"),
            "--cleanup-surface-cache",
            "--gpus",
            "",
        ]
    )
    with pytest.raises(ValueError, match="inferred surfaces"):
        scroll.run_tiles(args)


def test_session_reuses_only_matching_single_windows(tmp_path, monkeypatch):
    session = pipeline.Session(1)
    session.limit = 4 << 20
    next_tile = dict(roi=[0, 16, 0, 16, 16, 64])
    warmed = []
    monkeypatch.delenv("WF_LOCAL_SURFACE_BATCH", raising=False)
    with session.activate(next_tile, lambda: warmed.append(1)):
        assert pipeline.local_batch() == 1
        inferred(tmp_path / "first", monkeypatch)
    assert warmed == [1]
    assert pipeline.local_batch() == 0
    assert len(session.cache) == 3
    with session.activate(next_tile):
        inferred(tmp_path / "next", monkeypatch)

    def timing(name):
        return json.loads((tmp_path / name / "winding-surface-source/TIMING.json").read_text())

    assert timing("next")["adjacent_hits"] == 3
    with session.activate(None):
        inferred(tmp_path / "different", monkeypatch, constant=True)
    assert not timing("different").get("adjacent_hits")
    assert not session.cache and session.used == 0
    assert pipeline.ACTIVE.get() is None
    assert session.model is not None
    session.prepare(("different-model",))
    assert session.model is None
