"""Global coarse grid, disk limits and availability of fine reference values."""

from types import SimpleNamespace

import numpy as np
import pytest
from winding_field import colab_coarse as coarse, scroll
from winding_field.config import validate_config, validate_observations


def test_grid_and_space_limit():
    ratio, shape, spacing = coarse.grid([5, 134, 4, 133, 7, 136], 4, 4, 8.64)
    assert (ratio, shape, spacing) == (16, [9, 9, 9], 138.24)
    options = dict(imported=False, size=192, step=128, afv_bytes=100, reserve=1000)
    stride, need = coarse.sampling(shape, ratio, **options, free=1 << 30, requested="Auto")
    assert stride == 1
    assert coarse.sampling(shape, ratio, **options, free=need - 1, requested="Auto")[0] == 2
    with pytest.raises(OSError, match="Free space"):
        coarse.sampling(shape, ratio, **options, free=need - 1, requested="1")
    with pytest.raises(ValueError, match="divides"):
        coarse.sampling(shape, ratio, **options, free=need, requested="3")
    with pytest.raises(ValueError, match="CT voxels"):
        coarse.grid([0, 16] * 3, 4, 4, 8.64)
    with pytest.raises(ValueError, match="COARSE_FACTOR"):
        coarse.grid([0, 99] * 3, 4, 1, 8.64)


def test_sampled_coarse_limits():
    cfg = dict(stride=16, prediction="winding-surface", field_spacing_um=138.24, fibres="x")
    volume = SimpleNamespace(dtype=np.dtype("uint8"), spacing_xyz=[8.64] * 3)
    validate_config(cfg)
    validate_observations(cfg, volume, [8] * 3)
    with pytest.raises(ValueError, match="exceeds"):
        validate_observations(dict(cfg, field_spacing_um=34.56), volume, [8] * 3)
    for extra in (dict(fibres=None), dict(field_prior="prior")):
        with pytest.raises(ValueError, match="stride"):
            validate_config(dict(cfg, **extra))


def test_coarse_anchor_requires_observed_cell():
    seen = np.zeros((4, 4, 4), bool)

    def read(lo, hi):
        return None, seen[tuple(slice(a, b) for a, b in zip(lo, hi))]

    source = SimpleNamespace(shape=seen.shape, read=read)
    prior = (source, dict(spacing_xyz=[4] * 3, origin_xyz=[0] * 3))
    grid = dict(spacing_um=1, origin_zyx_um=[0] * 3)
    seen[2:, 2:, 2:] = True
    assert scroll._coarse_supported(prior, grid, [8] * 3, [12] * 3, require_anchor=True)
    assert not scroll._coarse_supported(prior, grid, [0] * 3, [7] * 3, require_anchor=True)
    seen[2, 3, 3] = False
    assert scroll._coarse_supported(prior, grid, [8] * 3, [12] * 3)
    assert not scroll._coarse_supported(prior, grid, [8] * 3, [12] * 3, require_anchor=True)
