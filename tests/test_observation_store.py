"""Field observations on disk: a cache that changes how long a field takes, never the field."""

import json

import numpy as np
import pytest

from test_field import prepared_run
from winding_field.observation_store import DIRECTORY, ObservationStore


def _arrays(seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(2, 3, 4, 3)),
        rng.random((2, 3, 4)).astype(np.float32),
        rng.random((2, 3, 4)) > 0.5,
    )


def test_box_round_trip_is_bit_identical_and_reopens(tmp_path):
    store = ObservationStore(tmp_path, dict(k=1), floor_bytes=0)
    arrays = _arrays()
    store.put((0, 0, 0, 2, 3, 4), *arrays, dict(prior_signed=7))
    again = ObservationStore(tmp_path, dict(k=1), floor_bytes=0)
    assert again.stats["boxes_on_open"] == 1 and again.has((0, 0, 0, 2, 3, 4))
    *got, counts = again.get((0, 0, 0, 2, 3, 4))
    for a, b in zip(arrays, got):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    assert counts == dict(prior_signed=7)
    assert again.get((1, 1, 1, 2, 3, 4)) is None


def test_another_key_empties_the_store(tmp_path):
    ObservationStore(tmp_path, dict(k=1), floor_bytes=0).put((0,) * 6, *_arrays(), {})
    other = ObservationStore(tmp_path, dict(k=2), floor_bytes=0)
    assert other.stats["discarded_stale_store"] and other.stats["boxes_on_open"] == 0
    assert not other.has((0,) * 6)


def test_a_damaged_box_is_dropped_not_read(tmp_path):
    store = ObservationStore(tmp_path, dict(k=1), floor_bytes=0)
    store.put((0,) * 6, *_arrays(), {})
    path = tmp_path / DIRECTORY / "0_0_0_0_0_0.npz"
    raw = bytearray(path.read_bytes())
    raw[-10] ^= 1
    path.write_bytes(bytes(raw))
    assert store.get((0,) * 6) is None
    assert store.stats["corrupt"] == 1 and not store.has((0,) * 6) and not path.exists()


def test_writes_stop_at_the_disk_floor(tmp_path):
    store = ObservationStore(tmp_path, dict(k=1), floor_bytes=1 << 62)
    store.put((0,) * 6, *_arrays(), {})
    assert store.stats["full"] and store.stats["writes"] == 0 and not store.has((0,) * 6)


def _solve(root, config, **kwargs):
    from winding_field import field

    receipt = field.solve(root, config, **kwargs)
    checkpoint = json.loads((root / "field/CHECKPOINT.json").read_bytes())
    chunks = {k: r["sha256"] for k, r in checkpoint["chunks"].items()}
    return receipt, chunks


@pytest.mark.parametrize("cpu_workers", [0, 2])
def test_a_continued_field_reads_its_observations_from_disk(tmp_path, monkeypatch, cpu_workers):
    from winding_field import field_cpu

    monkeypatch.setattr(field_cpu, "headroom_bytes", lambda: 8 << 30)
    monkeypatch.setattr(field_cpu, "cpu_limit", lambda: 8)
    base = dict(field_chunk=8, field_memory="disk", observation_cache_bytes=0)
    if cpu_workers:
        # Global pairs: the pool computes only observations, which the disk store replaces.
        # (With block pairs it still builds each box's rows, so it samples them too.)
        base.update(
            field_cpu_workers=cpu_workers,
            field_cpu_buffer_bytes=16 << 20,
            field_pair_scope="global",
        )
    direct = prepared_run(tmp_path / "direct", shape=(6, 6, 32), variable=True)
    _, expected = _solve(direct, dict(base, sweeps=3, field_observation_disk="off"))
    assert not (direct / DIRECTORY).exists()

    run = prepared_run(tmp_path / "continued", shape=(6, 6, 32), variable=True)
    first, _ = _solve(run, dict(base, sweeps=1))
    assert first["observation_disk_stats"]["writes"] > 0
    # A new solve (as a new process would) samples nothing: every box comes from disk.
    receipt, chunks = _solve(run, dict(base, sweeps=1), sweep_target=3)
    disk = receipt["observation_disk_stats"]
    assert disk["boxes_on_open"] == first["observation_disk_stats"]["writes"]
    assert disk["hits"] > 0 and disk["writes"] == 0 and disk["corrupt"] == 0
    assert receipt["observation_cache_stats"]["misses"] == 0
    assert chunks == expected
