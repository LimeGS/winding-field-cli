"""Experimental long same-fibre pairs: two points of one fitted fibre an arclength lag apart.

The ordinary fibre pairs join consecutive samples at most one grid step apart, so a fibre
is a chain of N short links and resists an end-to-end change of the field only with
stiffness weight / N. A long pair ``(x(t), x(t + L))`` adds a direct link over the lag L.

Rule ``same-fibre-arclength-lag-v1``

* Frame: curve points are world XYZ in micrometres (``FIBRES.json`` ``coordinates``), the
  frame of the field geometry's ``origin_xyz`` and ``spacing_xyz``; a lag in micrometres is
  polyline arclength with no conversion.
* Fibre chain (``source-id-endpoint-atol-v1``): one ``curves`` row is one clipped piece of
  one stored block of a fibre, not a fibre. Rows with the same ``source_id`` are ordered by
  ``(source_block, id)`` and consecutive rows are joined when the first point of the next
  is within ``JOIN_ATOL_UM`` of the last point of the chain on every axis; that first
  point is then dropped. Bit-equality is not enough: the importer's clipper rebuilds the
  last vertex of a block as ``start + 1.0 * (end - start)``, an ulp off the next block's
  first vertex near a low face of the volume. Any other row starts a new chain: gaps are
  not bridged. Rows without a ``source_id`` are one chain each.
* Arclength: ``s_0 = 0``, ``s_i = s_(i-1) + |P_i - P_(i-1)|`` in float64 after removing
  consecutive duplicate points; ``x(t)`` interpolates linearly along the polyline.
* Pairs: for each lag L in the given order, ``(x(k * f * L), x(k * f * L + L))`` for
  ``k = 0 .. floor((S - L) / (f * L))`` with ``f = LONG_STRIDE_FRACTION`` and S the chain's
  length. Starts are anchored at the chain's first point, so the pairs do not depend on the
  solve's blocks.
* Filters, each dropping only that pair: both endpoints inside the closed grid box (the box
  the core accepts; nothing is clipped or moved), and a chord of at least the smallest grid
  spacing (a fibre that curls back on itself gives no usable difference).
* Canonical order: chain order, then lag, then k.

The catalog (``pairs.npy`` and postings of every pair under the bucket of each endpoint)
lets a block read exactly the pairs with an endpoint near its crop; the core then keeps the
rows with a stencil node inside and reads the other endpoint as a live exterior value.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3

import numpy as np

from .util import atomic_json

ALGORITHM = "fibre-long-pairs-v1"
RULE = "same-fibre-arclength-lag-v1"
CHAIN = "source-id-endpoint-atol-v1"
# Largest per-axis distance, in micrometres, between the end of a chain and the first point
# of the next row of the same fibre that still continues the chain. The clipper stitches
# its own segments within 1e-9 voxels (afv_clip.pieces) and the rounding of the block
# junction is a few ulps of a world coordinate (about 1e-10 um at 1e5 um); a real gap is a
# clipped-away stretch of fibre, many orders of magnitude longer.
JOIN_ATOL_UM = 1e-6
MIN_CHORD = "min-spacing-v1"
# Pair starts along a fibre are this fraction of the lag apart.
LONG_STRIDE_FRACTION = 0.5
BUCKET = 32  # nodes per bucket edge
ARRAYS = ("pairs", "keys", "starts", "rows")
# Coarse operator entries one cut long pair can add (two 8-node stencils, each prolonged
# from 8 coarse nodes, both orders), at 12 bytes per CSR entry, in about three live copies.
COARSE_BYTES_PER_PAIR = 128 * 12 * 3


def field_identity(lags_um, weight):
    """What the field identity records: the pairs are a function of this, fibres and grid."""
    return dict(
        rule=RULE,
        lags_um=[float(v) for v in lags_um],
        stride_fraction=LONG_STRIDE_FRACTION,
        weight=float(weight),
        chain=CHAIN,
        chain_join_atol_um=JOIN_ATOL_UM,
        min_chord=MIN_CHORD,
    )


def _grid(geometry, shape):
    origin = np.asarray(geometry["origin_xyz"], float)
    spacing = np.asarray(geometry["spacing_xyz"], float)
    shape = np.asarray(shape, np.int64)
    return origin, spacing, shape, origin + (shape[::-1] - 1) * spacing


def _buckets(shape, bucket):
    return (np.asarray(shape, np.int64) + bucket - 1) // bucket


def _identity(fibres_sha, geometry, shape, lags_um):
    return dict(
        algorithm=ALGORITHM,
        rule=RULE,
        chain=CHAIN,
        chain_join_atol_um=JOIN_ATOL_UM,
        min_chord=MIN_CHORD,
        fibres_sha256=fibres_sha,
        origin_xyz=[float(v) for v in geometry["origin_xyz"]],
        spacing_xyz=[float(v) for v in geometry["spacing_xyz"]],
        shape_zyx=[int(n) for n in shape],
        bucket=BUCKET,
        lags_um=[float(v) for v in lags_um],
        stride_fraction=LONG_STRIDE_FRACTION,
    )


def chains(db, stop=None):
    """Yield each fibre chain as (N, 3) float64 points without consecutive duplicates."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(curves)")}
    source = "source_id" if "source_id" in columns else "NULL"
    block = "source_block" if "source_block" in columns else "NULL"
    ids, sources, blocks = [], [], []
    cursor = db.execute(f"SELECT id, {source}, {block} FROM curves")
    while True:
        rows = cursor.fetchmany(65536)
        if not rows:
            break
        for name, kind in (("source_id", 1), ("source_block", 2)):
            if any(r[kind] is not None and type(r[kind]) is not int for r in rows):
                raise ValueError(f"fibre curves need an integer {name}")
        ids.append(np.array([r[0] for r in rows], np.int64))
        sources.append(np.array([-1 if r[1] is None else r[1] for r in rows], np.int64))
        blocks.append(np.array([-1 if r[2] is None else r[2] for r in rows], np.int64))
        if any(r[kind] is not None and r[kind] < 0 for r in rows for kind in (1, 2)):
            raise ValueError("fibre curves need nonnegative source_id and source_block")
    if not ids:
        return
    ids, sources, blocks = (np.concatenate(a) for a in (ids, sources, blocks))
    # Rows without a source first (id order), then by (source, block, id).
    order = np.lexsort((ids, blocks, sources))
    parts, previous, tail = [], None, None
    for curve, fibre in zip(ids[order].tolist(), sources[order].tolist()):
        if stop and stop():
            raise InterruptedError("long fibre pair catalog stopped")
        (raw,) = db.execute("SELECT points FROM curves WHERE id=?", (curve,)).fetchone()
        points = np.load(io.BytesIO(raw), allow_pickle=False)
        if (
            not isinstance(points, np.ndarray)
            or points.ndim != 2
            or points.shape[1] != 3
            or points.dtype.kind != "f"
            or not np.isfinite(points).all()
        ):
            raise ValueError("fibre curves must contain finite float XYZ points")
        points = points.astype(np.float64)
        if not len(points):
            continue
        joined = (
            parts
            and fibre >= 0
            and fibre == previous
            and float(np.abs(points[0] - tail).max()) <= JOIN_ATOL_UM
        )
        if parts and not joined:
            yield _chain(parts)
            parts = []
        # A joined row continues from the chain's own last point, so the junction is one
        # vertex and the chain does not depend on which of the two near-equal points wins.
        parts.append(points[1:] if joined else points)
        tail = points[-1]
        previous = fibre
    if parts:
        yield _chain(parts)


def _chain(parts):
    points = np.concatenate(parts)
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    return points[keep]


def arclength(points):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]


def chain_pairs(points, lag, stride_fraction=LONG_STRIDE_FRACTION):
    """Endpoints ``(a, b)`` of the pairs of one chain at one lag, before any filter."""
    s = arclength(points)
    total = float(s[-1])
    lag = float(lag)
    if len(points) < 2 or total < lag:
        return np.empty((0, 3)), np.empty((0, 3))
    stride = lag * stride_fraction
    count = int(np.floor((total - lag) / stride)) + 1
    start = np.arange(count) * stride
    # k * stride + lag may exceed the length by an ulp when the division is exact.
    end = np.minimum(start + lag, total)
    at = lambda t: np.stack([np.interp(t, s, points[:, axis]) for axis in range(3)], 1)  # noqa: E731
    return at(start), at(end)


def build(root, source, fibres_sha, geometry, shape, lags_um, *, stop=None, pinned=False):
    """Build the catalog at ``root`` in one pass; returns "COMPLETE" or "PAUSED".

    A stopped build leaves nothing and starts again; a finished catalog is reused when it
    belongs to these fibres, grid and lags and is refused otherwise. ``pinned`` says a
    field checkpoint was solved with the catalog in ``root``, so removing it is no remedy.
    """
    root = Path(root)
    identity = _identity(fibres_sha, geometry, shape, lags_um)
    marker = root / "PAIRS.json"
    if marker.exists():
        if json.loads(marker.read_bytes())["identity"] != identity:
            raise ValueError(
                "long fibre pair catalog belongs to other fibres, grid or lags; "
                + (
                    f"the field checkpoint was solved with {root}: restore this run's fibres "
                    "and grid, or use a new run directory"
                    if pinned
                    else f"remove {root}"
                )
            )
        return "COMPLETE"
    origin, spacing, shape, upper = _grid(geometry, shape)
    lags = identity["lags_um"]
    floor = float(min(spacing))
    kept, lengths = [], []
    count = [0] * len(lags)
    outside = [0] * len(lags)
    short = [0] * len(lags)
    db = sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for points in chains(db, stop):
            lengths.append(float(arclength(points)[-1]))
            for i, lag in enumerate(lags):
                a, b = chain_pairs(points, lag)
                if not len(a):
                    continue
                inside = ((a >= origin) & (a <= upper) & (b >= origin) & (b <= upper)).all(1)
                far = np.linalg.norm(b - a, axis=1) >= floor
                outside[i] += int((~inside).sum())
                short[i] += int((inside & ~far).sum())
                keep = inside & far
                count[i] += int(keep.sum())
                if keep.any():
                    kept.append(np.stack([a[keep], b[keep]], 1))
    except InterruptedError:
        return "PAUSED"
    finally:
        db.close()
    pairs = np.concatenate(kept) if kept else np.empty((0, 2, 3))
    node = np.floor((pairs - origin) / spacing).astype(np.int64)[..., ::-1]  # (N, 2, ZYX)
    node = np.clip(node, 0, shape - 1)
    grid = _buckets(shape, BUCKET)
    bucket = np.ravel_multi_index(tuple(np.moveaxis(node // BUCKET, -1, 0)), grid)  # (N, 2)
    pair = np.arange(len(pairs), dtype=np.int64)
    twice = bucket[:, 0] != bucket[:, 1]
    posted = np.concatenate([bucket[:, 0], bucket[twice, 1]])
    owner = np.concatenate([pair, pair[twice]])
    order = np.lexsort((owner, posted))
    posted, owner = posted[order], owner[order]
    keys, starts = np.unique(posted, return_index=True)
    arrays = dict(
        pairs=np.ascontiguousarray(pairs),
        keys=keys.astype(np.int64),
        starts=np.r_[starts, len(posted)].astype(np.int64),
        rows=owner.astype(np.int64),
    )
    temporary = root.with_name(root.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    shutil.rmtree(root, ignore_errors=True)  # no PAIRS.json: an unfinished directory
    temporary.mkdir(parents=True)
    hashes = {}
    for name in ARRAYS:
        np.save(temporary / f"{name}.npy", arrays[name])
        hashes[name] = hashlib.sha256((temporary / f"{name}.npy").read_bytes()).hexdigest()
    lengths = np.asarray(lengths)
    # Deterministic: no timings or paths, so the manifest's hash names the pairs.
    atomic_json(
        temporary / "PAIRS.json",
        dict(
            identity=identity,
            count=int(len(pairs)),
            count_by_lag=count,
            dropped_outside=outside,
            dropped_short_chord=short,
            chains=int(len(lengths)),
            chains_reaching_lag=[int((lengths >= lag).sum()) for lag in lags],
            chain_length_um=dict(
                max=float(lengths.max()) if len(lengths) else 0.0,
                median=float(np.median(lengths)) if len(lengths) else 0.0,
            ),
            sha256=hashes,
        ),
    )
    os.replace(temporary, root)
    return "COMPLETE"


class LongPairs:
    """A finished catalog: the pairs that can touch a crop, in canonical order."""

    def __init__(self, root, geometry, shape, *, verify=False):
        root = Path(root)
        raw = (root / "PAIRS.json").read_bytes()
        self.manifest = json.loads(raw)
        self.identity = self.manifest["identity"]
        if self.identity["shape_zyx"] != [int(n) for n in shape]:
            raise ValueError("long fibre pair catalog belongs to another grid")
        self.count = int(self.manifest["count"])
        self.digest = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        self.origin, self.spacing, self.shape, _ = _grid(geometry, shape)
        if verify:
            for name in ARRAYS:
                found = hashlib.sha256((root / f"{name}.npy").read_bytes()).hexdigest()
                if found != self.manifest["sha256"][name]:
                    raise ValueError(f"long fibre pair catalog changed ({name}.npy); remove {root}")
        self.pairs, self.keys, self.starts, self.rows = (
            np.load(root / f"{name}.npy", mmap_mode="r") for name in ARRAYS
        )
        if len(self.pairs) != self.count:
            raise ValueError("long fibre pair catalog is incomplete")

    def __len__(self):
        return self.count

    def candidates(self, lo, hi):
        """Sorted ids of the pairs that can have a nonzero stencil node in ``lo..hi``."""
        size = self.identity["bucket"]
        grid = _buckets(self.shape, size)
        # An endpoint whose floor node is n has its stencil in [n - 1, n + 1] (the core may
        # take the cell below at an exact node and at the last node), so floors lo - 1 .. hi
        # can touch the box. One more node each side is slack: the core keeps exactly the
        # rows that touch, so a superset costs nothing.
        first = np.maximum(np.asarray(lo) - 2, 0) // size
        last = np.minimum(np.asarray(hi) + 1, self.shape - 1) // size
        z, y = np.meshgrid(
            np.arange(first[0], last[0] + 1), np.arange(first[1], last[1] + 1), indexing="ij"
        )
        line = (z.ravel() * grid[1] + y.ravel()) * grid[2]
        a = np.searchsorted(self.keys, line + first[2], side="left")
        b = np.searchsorted(self.keys, line + last[2], side="right")
        counts = self.starts[b] - self.starts[a]
        if not counts.sum():
            return np.empty(0, np.int64)
        begin = np.repeat(self.starts[a] - np.cumsum(counts) + counts, counts)
        return np.unique(np.asarray(self.rows[np.sort(begin + np.arange(int(counts.sum())))]))

    def read(self, ids):
        return np.asarray(self.pairs[ids])

    def summary(self):
        """Counts for the receipt and the log (no paths, no timings)."""
        keys = (
            "count",
            "count_by_lag",
            "dropped_outside",
            "dropped_short_chord",
            "chains",
            "chains_reaching_lag",
            "chain_length_um",
        )
        return dict(lags_um=self.identity["lags_um"], **{k: self.manifest[k] for k in keys})
