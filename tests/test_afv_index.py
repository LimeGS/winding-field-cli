"""Whole-fibre parity, source identity and interrupted local publication."""

from copy import deepcopy
import hashlib
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

from winding_field import afv, afv_index, colab_storage, scroll
from winding_field.util import file_sha


def test_membership_matches_inclusive_boxes_across_axes_and_block_boundaries():
    rng = np.random.default_rng(42)
    axes = [scroll.tile_ranges(n, 64, 16) for n in [215, 147, 119]]
    grid = dict(spacing_um=2.75, origin_zyx_um=[-17, 20, 33])
    origin = np.array([3, -9, 6])
    spacing = np.array([1, 2, 4])
    lo = rng.uniform(-100, 400, size=(800, 3))
    hi = lo + rng.uniform(0, 20, size=lo.shape)
    ids = rng.integers(0, 500, size=len(lo)) + 2**54
    # Exact contact with both margins of the first X tile.
    lo[:2] = hi[:2] = [[24.5, 25, 0], [30 + 81 * 2.75, 25, 0]]
    ids[:2] = [0, -1]
    parts, counts = afv_index.membership(dict(ids=ids, lo=lo, hi=hi), axes, grid, origin, spacing)
    unique = np.unique(ids)
    lows = np.array([lo[ids == i].min(0) for i in unique])
    highs = np.array([hi[ids == i].max(0) for i in unique])
    for boxes, pieces, count in zip(itertools.product(*axes), parts, counts, strict=True):
        edges = np.array([box["nodes"] for box in boxes]).T * 2.75 + grid["origin_zyx_um"]
        first = (edges[0, ::-1] - 5.5 - origin) / spacing
        last = (edges[1, ::-1] + 5.5 - origin) / spacing
        wanted = unique[np.all((lows <= last) & (highs >= first), axis=1)]
        np.testing.assert_array_equal(np.concatenate(pieces) if pieces else [], wanted)
        assert count == np.isin(ids, wanted).sum()
    assert {-1, 0} <= set(np.concatenate(parts[0]))


def test_inventory_matches_split_and_rejects_drift(tmp_path):
    from test_splines import upstream_curves
    import sqlite3

    path = tmp_path / "input.afv"
    points = np.column_stack([np.arange(300) * 2 + 0.5, np.full(300, 3.5), np.full(300, 3.5)])
    upstream_curves(path, (8, 8, 600), [(2, points), (1, points[:5] + [0, 1, 0])])
    geometry = tmp_path / "geometry.json"
    geometry.write_text(
        json.dumps(dict(source="ct", origin_xyz_um=[0] * 3, spacing_xyz_um=[1] * 3))
    )
    data = afv_index.inventory(path, expected_sha=file_sha(path))
    assert len(data["ids"]) == 3
    axes = [scroll.tile_ranges(n, 128, 16) for n in (8, 8, 600)]
    boxes = {}
    for n, box in enumerate(itertools.product(*axes)):
        boxes[str(n)] = np.array([b["nodes"] for b in box]).T[:, ::-1]
    scroll.split_afv(path, boxes, tmp_path / "legacy", 2, geometry_path=geometry)
    source = dict(source="ct")
    ct_sha = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    doc = dict(
        grid=dict(spacing_um=1, origin_zyx_um=[0] * 3),
        ct=dict(identity_sha256=ct_sha),
        tiles=[dict(id=tid) for tid in boxes],
        run_args=["--fibres", str(path), "--fibres-geometry", str(geometry)],
    )
    info = scroll._afv_geometry_and_bounds(path, geometry, inventory=data)
    afv_index.write_index(tmp_path, doc, data, axes, info, geometry)
    index = afv_index.Index(tmp_path, doc)
    for t in doc["tiles"]:
        with index.select(t), sqlite3.connect(tmp_path / "legacy" / (t["id"] + ".afv")) as db:
            assert index.selected.tolist() == [
                i for (i,) in db.execute("SELECT id FROM fibers ORDER BY id")
            ]
            assert index.blocks == db.execute("SELECT count(*) FROM blocks").fetchone()[0]
            identity = afv.source_identity(path, geometry, source)
            assert identity["selection"]["tile"] == t["id"]
    assert afv_index.ACTIVE.get() is None
    changed = deepcopy(doc)
    changed["tiles"][0]["id"] = "other"
    with pytest.raises(ValueError, match="plan changed"):
        afv_index.Index(tmp_path, changed)
    (tmp_path / "FIBRES.i64").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum mismatch"):
        afv_index.Index(tmp_path, doc)
    with pytest.raises(ValueError, match="geometry changed"), index.select(doc["tiles"][0]):
        geometry.write_text("{}")
        afv.source_identity(path, geometry, source)
    with pytest.raises(ValueError, match="AFV changed"), index.select(doc["tiles"][0]):
        path.write_bytes(b"changed")
        afv.source_identity(path, geometry, source)
    with pytest.raises(ValueError, match="changed since"):
        afv_index.write_index(tmp_path, doc, data, axes, info, geometry)


def test_local_staging(tmp_path):
    source = tmp_path / "x.afv"
    source.write_bytes(b"original")
    cache = tmp_path / "local"
    sha = file_sha(source)
    dest = colab_storage.stage_input(source, sha, cache=cache)
    assert dest == cache / sha / source.name
    dest.write_bytes(b"corrupt")
    assert colab_storage.stage_input(source, sha, cache=cache).read_bytes() == b"original"
    assert colab_storage.stage_input(source, cache=cache) == dest
    with pytest.raises(ValueError, match="Checksum"):
        colab_storage.stage_input(source, "0" * 64, cache=cache)
    assert not (cache / ("0" * 64)).exists()
    (tmp_path / "x.afv-wal").write_bytes(b"active")
    with pytest.raises(ValueError, match="journal"):
        colab_storage.stage_input(source, sha, cache=cache)


def test_scratch_prefers_local_disk_and_ignores_drive(tmp_path, monkeypatch):
    info = tmp_path / "mountinfo"
    mounts = ["extra", "drive", "remote"]
    for name in mounts:
        (tmp_path / name).mkdir()
    info.write_text(
        "".join(
            f"1 2 3 / {tmp_path / name} rw - {kind} /dev/x rw\n"
            for name, kind in zip(mounts, ["ext4", "ext4", "fuse"])
        )
    )
    monkeypatch.setattr(
        colab_storage.shutil,
        "disk_usage",
        lambda p: SimpleNamespace(free={"extra": 20, "drive": 100, "remote": 100}.get(p.name, 10)),
    )
    fallback = tmp_path / "workspace"
    assert colab_storage.scratch_directory(fallback, info) == tmp_path / "extra/workspace"
    assert colab_storage.scratch_directory(fallback, tmp_path / "missing") == fallback


def test_prefetch_clips_window_and_closes_on_error(monkeypatch, tmp_path):
    from winding_field import indexed_runner, workflow

    calls = []

    class Volume:
        def read(self, lo, hi):
            calls.append((lo, hi))
            raise OSError("transient")

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(workflow, "open_volume", lambda config: Volume())
    ct = dict(source="s3://example", level=0, voxel_um=8.64)
    tile = dict(roi=[0, 100, 20, 400, 30, 450])
    assert indexed_runner._prefetch(ct, tile, tmp_path, 192) == "transient"
    assert calls == [([0, 20, 30], [100, 212, 222]), "closed"]
