"""Direct reads on identical physical nodes, with the core sampler for fractional axes."""

import math

import numpy as np
from winding_surface_observations import compute_overlap_coupling, _sample_tile_overlap


def _slices(tile, lo, spacing, shape):
    spans = []
    for axis, n in enumerate(shape[::-1]):
        origin = tile.origin_xyz[axis]
        step = spacing[axis]
        start = int(np.rint((lo[axis] - origin) / step))
        if start < 0 or start + n > tile.shape_zyx[2 - axis]:
            return None
        # The physical-grid core distinguishes adjacent representable floats.
        # An integer offset alone does not imply that all interior nodes coincide.
        if not np.array_equal(
            origin + (start + np.arange(n)) * step, lo[axis] + np.arange(n) * step
        ):
            return None
        spans.append(slice(start, start + n))
    return tuple(spans[::-1])


def _read(tile, region, lo, h, shape):
    if region is None:
        return _sample_tile_overlap(tile, lo, h, shape)
    n = tile.normal_xyz[region].astype(np.float64)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    np.divide(n, np.maximum(norm, 1e-12), out=n, where=norm > 1e-8)
    return (
        tile.surface_prob[region].astype(np.float64),
        n,
        np.ascontiguousarray(tile.phase[region], dtype=np.float64),
        tile.feather[region].astype(np.float64),
    )


def coupling(a, b):
    if not np.array_equal(a.spacing_xyz, b.spacing_xyz):
        return compute_overlap_coupling(a, b)
    h = a.spacing_xyz
    lo = np.maximum(a.origin_xyz, b.origin_xyz)
    hi = np.minimum(a.high_xyz, b.high_xyz)
    if (hi <= lo).any():
        return 0.0
    size = np.floor((hi - lo) / h + 1e-9).astype(int) + 1
    for j in range(3):
        while size[j] >= 2 and lo[j] + (size[j] - 1) * h[j] > hi[j]:
            size[j] -= 1
    if (size < 2).any():
        return 0.0
    shape = tuple(map(int, size[::-1]))
    left, right = (_slices(tile, lo, h, shape) for tile in (a, b))
    if left is None and right is None:
        return compute_overlap_coupling(a, b)
    p, n, x, w = _read(a, left, lo, h, shape)
    q, m, y, v = _read(b, right, lo, h, shape)
    # Keep the exact reduction order of winding_surface_observations.
    mass = w * v * p * q
    total = float(np.sum(mass))
    if total <= 1e-6:
        return 0.0
    normal = float(np.sum(mass * np.sum(n * m, axis=-1)) / total)
    weight = mass / total
    dx = x - float(np.sum(weight * x))
    dy = y - float(np.sum(weight * y))
    vx = float(np.sum(weight * dx * dx))
    vy = float(np.sum(weight * dy * dy))
    if vx > 1e-4 and vy > 1e-4:
        correlation = float(np.sum(weight * dx * dy) / math.sqrt(vx * vy))
        normal = 0.5 * normal + 0.5 * correlation
    return total * normal
