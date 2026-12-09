"""Experimental smooth correction of a winding field from same-fibre chains.

``winding-field correct-field`` (``correction_workflow``) fits and writes the sidecar;
``extract-spiral`` and ``extract-range`` apply it with ``--correction`` through
``NodeCorrection``.

A fibre lies in one sheet, so along a fibre the spiral statistic

    S = W / sheet_step - h * theta / (2 * pi)

is constant when the field is right. ``theta = atan2(y - cy, x - cx)`` about the umbilicus
centre interpolated linearly in z (the convention of ``range_surface._ray`` and
``_direction``), unwrapped along the chain by summing wrapped increments. A slow change of
S along fibres is drift of the field. This module fits a single-valued smooth ``c(x)`` in
sheets that removes it, ``r = S + c(x) - m_chain``, and writes it as a sidecar; the
corrected field is ``W + sheet_step * c``. Nothing here reads a run or changes a stored
field; extraction evaluates ``c`` on the field nodes as it reads them.

Frame and units: every position is world XYZ in the unit of the field geometry
(``origin_xyz``, ``spacing_xyz``); lengths (``step``, ``r_min``, lattice ``spacing``, lags)
are in that unit, ``c`` and S are in sheets. Converting fibre coordinates is the caller's
job.

Chains (rule ``explicit-chain-arrays-v1``): the caller gives ``(chain_id, points)`` with
``points`` an ordered ``(N, 3)`` array. Nothing depends on ``long_pairs.chains`` or on a
``source_id`` column; where the ids come from is recorded by the caller in the binding.
``gather`` hashes the ids and resampled points in the order given and keeps that hash, the
umbilicus, ``h``, ``sheet_step``, ``r_min``, ``box`` and its cut counts on the samples;
``fit`` copies them into its settings and ``write`` refuses a binding that says otherwise.

* Resampling: consecutive duplicate points are removed and the polyline is sampled at
  arclength ``0, step, 2 * step, ...`` (the last partial step is dropped).
* Cuts: a chain is cut, not just thinned, at a sample whose W is not valid, whose z plane
  has no centre (z outside the umbilicus, or centre outside ``box`` in XY), or that is
  within ``r_min`` of the axis, and between two samples whose wrapped ``theta`` differ by
  more than pi/2. Each remaining run of at least two samples is a piece with its own
  unwrapping and its own constant ``m``.

Fit: Huber loss with ``delta`` sheets by iteratively reweighted least squares. The piece
constants are solved together with ``c`` in one sparse normal system, which has the same
minimiser as eliminating them; the solver is SuperLU in symmetric mode (direct, one
thread), factorised once per iteration. IRLS converges linearly; it stops when no training
sample's ``c`` moves by more than ``tolerance`` sheets in one iteration.

Size limit of the lattice fit: the factor fills in like a 3D mesh. Measured on synthetic
chains, 5,300 nodes with 1,000 pieces take 0.6 s per iteration and 13,800 nodes with 4,000
pieces take 12 s per iteration (32 million factor entries), for 25-90 iterations. Count
nodes and pieces before a fit beyond about 10,000 nodes.

* ``affine``: ``c = g . (x - x0)``, ``x0`` the mean training sample; support is the box of
  the training samples and ``c`` is held at the nearest box point outside it.
* ``lattice``: trilinear on a Cartesian lattice anchored at world multiples of
  ``spacing``. First differences between neighbouring nodes are penalised with weight
  ``smoothness``. Nodes are linked by a neighbour difference or by a chain piece that
  touches both; between groups that nothing links the relative constant of ``c`` is not
  measured. A node is supported when its trilinear sample weight reaches
  ``support_weight`` and it is in the linked group with the most such nodes (the other
  groups are counted in the diagnostics). Every other node stores the value of the
  nearest supported node, and a point outside the lattice gets the value at its nearest
  face, so nothing is extrapolated. Gauge: mean ``c`` zero over the supported nodes.

Limits. Chains stay in a sheet, so a function of the sheet number is invisible to them:
``c`` is free in it and the smoothing picks the flattest. Huber bounds the pull of a
whole-sheet step by ``delta`` but does not remove it; steps that all go one way along an
axis leave a gradient error of about half of least squares (tests).

After the fit ``|grad c|`` is bounded and a fit above ``gradient_cap * sheets_per_unit``
is refused: the cap is a check, not a constraint of the solve. For a lattice the bound is
taken over every cell of the stored lattice, filled nodes included, because that is what
is evaluated; a step that the nearest-value fill puts between two supported areas counts.

Split and score (rule ``chain-id-parity-v1``): even chain ids fit, odd ids score. The
score is the median of ``|S(s + lag) - S(s)|`` before and after, with a seeded bootstrap
over chains of the difference; ``GAIN`` needs at least ``MIN_SCORE_CHAINS`` chains at the
decision lag, a lower median and a 95 % interval below zero.

Sidecar ``winding-field-correction-v1``: ``CORRECTION.json`` (and ``c.npy``,
``support.npy`` for a lattice) holds no path and no time, so two writes on one platform
with the same numpy and scipy are byte-identical. ``write`` scores the fit itself on the
held-out samples, so the status belongs to the fit that is written. ``load`` checks every
hash, the binding and the status rule and returns a read-only evaluator. Values are
computed from global world coordinates with elementwise operations, so a node gets the
same value from any crop. ``code_sha256`` is the hash of this file and is part of the
sidecar's ``sha256``: any edit of this file changes the bytes of every sidecar written
after it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
from pathlib import Path
import platform
from typing import Any

import numpy as np
from numpy.typing import NDArray
import scipy
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

from .util import atomic_bytes, digest, file_sha

SCHEMA = "winding-field-correction-v1"
CHAIN_RULE = "explicit-chain-arrays-v1"
SPLIT_RULE = "chain-id-parity-v1"
MODELS = ("affine", "lattice")
STATUSES = ("GAIN", "NO_GAIN")
MANIFEST = "CORRECTION.json"
ARRAYS = ("c", "support")
BINDING_KEYS = frozenset(
    ("field", "geometry", "umbilicus", "h", "sheet_step", "chains", "chain_rule", "split_rule")
)
# Binding entries a reader must compare before it applies a correction.
EXPECTED = ("field", "geometry", "umbilicus", "h", "sheet_step")

# Huber threshold in sheets. A residual of a third of a sheet is still drift; a whole-sheet
# slip (1.0) is three times past it and keeps only linear pull.
HUBER_DELTA = 0.3
# Weight of one squared first difference between neighbouring lattice nodes, in units of
# one sample's squared residual. At 1.0 a node with many samples follows its data and a
# node with a handful follows its neighbours. Not tuned on data: stage 0 did not measure it.
SMOOTHNESS = 1.0
# Trilinear sample weight a lattice node needs to count as supported: three times the
# total smoothing weight of its six edges at SMOOTHNESS = 1, so data, not smoothing, sets
# every supported value. It depends on the resampling step, which the sidecar records.
SUPPORT_WEIGHT = 18.0
# Largest |grad c| as a fraction of the field's sheets per unit length. On Paris 4 the
# 99th percentile of dc/dr was 0.31 sheets/mm on 7-9 sheets/mm, a fraction of 0.03-0.045.
# 0.2 leaves room above that and stays far from 1, where W + sheet_step * c stops
# increasing along a ray and sheets fold.
GRADIENT_CAP = 0.2
# IRLS stops when no training sample's c moves by more than this many sheets in one
# iteration. Convergence is linear: at the measured rate of 0.93 per iteration on a lattice
# with one-sheet slips, the fit is then within about 13 times this of its limit, far under
# the noise of S. 1e-7 needed about 150 iterations there.
IRLS_TOLERANCE = 1e-5
IRLS_ITERATIONS = 300
# Relative diagonal load that fixes the constant shared by c and the piece constants;
# the gauge removes what it leaves.
RIDGE = 1e-9
# A chain piece ends where theta turns by more than this in one step.
MAX_TURN = math.pi / 2
BOOTSTRAP_REPLICATES = 1000
# Fewest held-out chains with a pair at the decision lag for GAIN. A bootstrap over chains
# of one chain is a point, and of a handful it is a few values; 30 is the usual floor for a
# percentile interval. Not tuned on data.
MIN_SCORE_CHAINS = 30
# Nodes per axis of one read in ``sample_field``.
SAMPLE_BLOCK = 64

Array = NDArray[np.float64]


def _vector(value: Any, name: str) -> Array:
    out = np.asarray(value, dtype=np.float64)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError(f"{name} must be three finite numbers")
    return out


def _umbilicus(value: Any) -> Array:
    cp = np.asarray(value, dtype=np.float64)
    if (
        cp.ndim != 2
        or cp.shape[1:] != (3,)
        or len(cp) < 2
        or not np.isfinite(cp).all()
        or not np.all(np.diff(cp[:, 2]) > 0)
    ):
        raise ValueError("umbilicus requires finite world XYZ points in strictly increasing Z")
    return cp


def _points(value: Any) -> Array:
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be an (N, 3) array of world XYZ")
    return points


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


# --- chains ---------------------------------------------------------------------------------


def resample(points: Any, step: float) -> Array:
    """Points of a polyline at arclength ``0, step, 2 * step, ...``."""
    points = _points(points)
    step = _positive(step, "step")
    if not np.isfinite(points).all():
        raise ValueError("chain points must be finite")
    if len(points) == 0:
        return points.copy()
    points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    t = np.arange(int(math.floor(s[-1] / step)) + 1) * step
    return np.stack([np.interp(t, s, points[:, axis]) for axis in range(3)], axis=1)


def theta_radius(points: Any, umbilicus: Any, box: Any = None) -> tuple[Array, Array, Any]:
    """Wrapped theta, radius about the axis, and whether each point's z plane has a centre.

    ``box`` is the field grid as ``(low_xyz, high_xyz)``; a centre outside it in XY is no
    centre, as in ``range_surface._ray``.
    """
    points, cp = _points(points), _umbilicus(umbilicus)
    z = points[:, 2]
    ok = (z >= cp[0, 2]) & (z <= cp[-1, 2])
    cx, cy = np.interp(z, cp[:, 2], cp[:, 0]), np.interp(z, cp[:, 2], cp[:, 1])
    if box is not None:
        low, high = _vector(box[0], "box low"), _vector(box[1], "box high")
        ok &= (cx >= low[0]) & (cx <= high[0]) & (cy >= low[1]) & (cy <= high[1])
    dx, dy = points[:, 0] - cx, points[:, 1] - cy
    return np.arctan2(dy, dx), np.hypot(dx, dy), ok


def wrapped_steps(theta: Any) -> Array:
    """Increments of ``theta`` wrapped into [-pi, pi)."""
    return (np.diff(np.asarray(theta, dtype=np.float64)) + math.pi) % math.tau - math.pi


def unwrap(theta: Any) -> Array:
    """``theta`` made continuous by summing wrapped increments from its first value."""
    theta = np.asarray(theta, dtype=np.float64)
    if len(theta) == 0:
        return theta.copy()
    return theta[0] + np.r_[0.0, np.cumsum(wrapped_steps(theta))]


def pieces(keep: Any, theta: Any) -> list[tuple[int, int]]:
    """Half-open sample runs of one resampled chain after the cuts; runs of one are dropped."""
    keep = np.asarray(keep, dtype=bool)
    if len(keep) == 0:
        return []
    joined = keep[1:] & keep[:-1] & (np.abs(wrapped_steps(theta)) <= MAX_TURN)
    edge = np.flatnonzero(np.diff(np.r_[False, joined, False]))
    return [(int(a), int(b) + 1) for a, b in zip(edge[::2], edge[1::2])]


def statistic(w: Any, theta: Any, h: int, sheet_step: float) -> Array:
    """S = W / sheet_step - h * theta / (2 pi), with ``theta`` already unwrapped."""
    if type(h) is not int or h not in (-1, 1):
        raise ValueError("explicit handedness h must be -1 or +1")
    sheet_step = _positive(sheet_step, "sheet_step")
    return np.asarray(w, dtype=np.float64) / sheet_step - h * np.asarray(theta) / math.tau


@dataclass(frozen=True)
class Samples:
    """Chain samples after the cuts. ``piece`` is nondecreasing; a piece is consecutive
    samples one ``step`` of arclength apart."""

    points: Array
    s: Array
    piece: NDArray[np.int64]
    chain: NDArray[np.int64]
    step: float
    counts: dict[str, int] = field(default_factory=dict)

    def subset(self, keep: Any) -> Samples:
        """Samples where ``keep`` holds; a piece must be kept or dropped whole."""
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != self.piece.shape:
            raise ValueError("subset mask must have one value per sample")
        if len(keep) and np.any(
            np.maximum.reduceat(keep, _starts(self.piece))
            != np.minimum.reduceat(keep, _starts(self.piece))
        ):
            raise ValueError("a chain piece must be kept or dropped whole")
        return Samples(
            self.points[keep], self.s[keep], self.piece[keep], self.chain[keep], self.step, {}
        )


def _starts(piece: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.flatnonzero(np.r_[True, piece[1:] != piece[:-1]])


def gather(
    chains: Iterable[tuple[int, Any]],
    *,
    umbilicus: Any,
    h: int,
    sheet_step: float,
    sample: Callable[[Array], tuple[Any, Any]],
    step: float,
    r_min: float,
    box: Any = None,
) -> Samples:
    """Resample chains, sample W once for all of them, cut, unwrap and return S.

    ``sample(points)`` returns W and a validity flag per world XYZ point (``sample_field``
    is one). Chain ids must be distinct integers.
    """
    r_min = _positive(r_min, "r_min")
    ids, parts = [], []
    for chain_id, raw in chains:
        if isinstance(chain_id, bool) or not isinstance(chain_id, (int, np.integer)):
            raise ValueError("chain ids must be integers")
        ids.append(int(chain_id))
        parts.append(resample(raw, step))
    if len(set(ids)) != len(ids):
        raise ValueError("chain ids must be distinct")
    lengths = np.asarray([len(p) for p in parts], np.int64)
    points = np.concatenate(parts) if parts else np.empty((0, 3))
    w, valid = sample(points)
    w, valid = np.asarray(w, dtype=np.float64), np.asarray(valid, dtype=bool)
    if w.shape != (len(points),) or valid.shape != w.shape:
        raise ValueError("sample must return W and validity per point")
    valid = valid & np.isfinite(w)
    theta, radius, centred = theta_radius(points, umbilicus, box)
    far = radius >= r_min
    keep = valid & centred & far
    counts = dict(
        chains=len(ids),
        resampled=int(len(points)),
        invalid_w=int(np.count_nonzero(~valid)),
        no_centre=int(np.count_nonzero(valid & ~centred)),
        near_axis=int(np.count_nonzero(valid & centred & ~far)),
    )
    out_points, out_s, out_piece, out_chain = [], [], [], []
    number = 0
    for chain_id, lo, n in zip(ids, np.r_[0, np.cumsum(lengths)], lengths):
        for a, b in pieces(keep[lo : lo + n], theta[lo : lo + n]):
            run = slice(lo + a, lo + b)
            out_points.append(points[run])
            out_s.append(statistic(w[run], unwrap(theta[run]), h, sheet_step))
            out_piece.append(np.full(b - a, number, np.int64))
            out_chain.append(np.full(b - a, chain_id, np.int64))
            number += 1
    if not out_points:
        empty = np.empty(0, np.int64)
        return Samples(np.empty((0, 3)), np.empty(0), empty, empty, float(step), counts)
    result = Samples(
        np.concatenate(out_points),
        np.concatenate(out_s),
        np.concatenate(out_piece),
        np.concatenate(out_chain),
        float(step),
        counts,
    )
    counts.update(pieces=number, samples=int(len(result.s)))
    counts["dropped_by_cuts"] = int(np.count_nonzero(keep)) - counts["samples"]
    return result


def _sample_field(
    source: Any, points: Any, *, with_gradient: bool = False
) -> tuple[Array, NDArray[np.bool_], Array] | tuple[Array, NDArray[np.bool_], Array, Array]:
    points = _points(points)
    origin, spacing = np.asarray(source.origin, float), np.asarray(source.spacing, float)
    shape = np.asarray(source.shape, np.int64)
    nodes = ((points - origin) / spacing)[:, ::-1]
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(nodes).all(axis=1) & np.all((nodes >= 0) & (nodes <= shape - 1), 1)
    base = np.zeros(nodes.shape, np.int64)
    base[inside] = np.minimum(np.floor(nodes[inside]).astype(np.int64), shape - 2)
    w, valid, slope = np.zeros(len(points)), np.zeros(len(points), bool), np.zeros(len(points))
    grad = np.zeros((len(points), 3), dtype=np.float64) if with_gradient else None
    block = base // SAMPLE_BLOCK
    order = np.flatnonzero(inside)
    if len(order) == 0:
        if with_gradient:
            return w, valid, slope, grad
        return w, valid, slope
    order = order[np.lexsort(block[order].T[::-1])]
    cuts = np.flatnonzero(np.r_[True, np.any(np.diff(block[order], axis=0) != 0, axis=1), True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        rows = order[a:b]
        lo = block[rows[0]] * SAMPLE_BLOCK
        hi = np.minimum(lo + SAMPLE_BLOCK + 1, shape)
        values, ok = source.read([int(v) for v in lo], [int(v) for v in hi])
        cell = base[rows] - lo
        f = nodes[rows] - base[rows]
        corner = np.empty((2, 2, 2, len(rows)))
        good = np.ones(len(rows), bool)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    index = (cell[:, 0] + dz, cell[:, 1] + dy, cell[:, 2] + dx)
                    corner[dz, dy, dx] = values[index]
                    good &= ok[index]
        fz, fy, fx = f[:, 0], f[:, 1], f[:, 2]
        w[rows] = _bilinear(corner[:, :, 0] * (1 - fx) + corner[:, :, 1] * fx, fz, fy)
        d_x = _bilinear(corner[:, :, 1] - corner[:, :, 0], fz, fy) / spacing[0]
        d_y = _bilinear(corner[:, 1] - corner[:, 0], fz, fx) / spacing[1]
        d_z = _bilinear(corner[1] - corner[0], fy, fx) / spacing[2]
        slope[rows] = np.sqrt(d_x**2 + d_y**2 + d_z**2)
        if with_gradient:
            grad[rows, 0] = d_x
            grad[rows, 1] = d_y
            grad[rows, 2] = d_z
        valid[rows] = good
    w[~valid] = 0.0
    slope[~valid] = 0.0
    if with_gradient:
        grad[~valid] = 0.0
        return w, valid, slope, grad
    return w, valid, slope


def sample_field(source: Any, points: Any) -> tuple[Array, NDArray[np.bool_], Array]:
    """Trilinear W, validity and ``|grad W|`` per world unit at world XYZ points.

    ``source`` has ``origin``, ``spacing`` (XYZ), ``shape`` (ZYX) and ``read(lo, hi)`` like
    ``FieldSource``. A sample needs its eight corner nodes valid, as in
    ``spiral_crossings._trilinear``. Points are read in blocks of ``SAMPLE_BLOCK`` nodes.
    The median of ``|grad W| / sheet_step`` over valid samples is the field's sheets per
    unit length.
    """
    return _sample_field(source, points, with_gradient=False)


def sample_field_gradient(
    source: Any, points: Any
) -> tuple[Array, NDArray[np.bool_], Array, Array]:
    """Like :func:`sample_field`, plus the trilinear gradient ``[dW/dx, dW/dy, dW/dz]``."""
    return _sample_field(source, points, with_gradient=True)


def _bilinear(corner: Any, first: Any, second: Any) -> Any:
    low = corner[0, 0] * (1 - second) + corner[0, 1] * second
    high = corner[1, 0] * (1 - second) + corner[1, 1] * second
    return low * (1 - first) + high * first


# --- model ----------------------------------------------------------------------------------


def _cells(n: int, u: Any) -> tuple[Any, Any]:
    """Cell index and fraction of lattice coordinate ``u`` on an axis of ``n`` nodes; a
    coordinate outside the lattice is held at its end."""
    base = np.clip(np.floor(u), 0, n - 2)
    return base.astype(np.int64), np.clip(u - base, 0.0, 1.0)


class Model:
    """Read-only ``c`` in sheets. ``kind`` is ``affine`` or ``lattice``."""

    def __init__(self, kind: str, parameters: dict[str, Any], c: Any = None, support: Any = None):
        if kind not in MODELS:
            raise ValueError("correction model must be 'affine' or 'lattice'")
        self.kind = kind
        if kind == "affine":
            if set(parameters) != {"gradient", "reference", "support_box"} or c is not None:
                raise ValueError("affine model requires gradient, reference and support_box")
            self._gradient = _vector(parameters["gradient"], "gradient")
            self._reference = _vector(parameters["reference"], "reference")
            box = parameters["support_box"]
            self._low, self._high = _vector(box[0], "support_box"), _vector(box[1], "support_box")
            if np.any(self._high < self._low):
                raise ValueError("support_box is empty")
            self.c = self.support = None
        else:
            if set(parameters) != {"origin", "spacing", "shape_xyz"}:
                raise ValueError("lattice model requires origin, spacing and shape_xyz")
            self._origin = _vector(parameters["origin"], "origin")
            self._spacing = _positive(parameters["spacing"], "spacing")
            shape = tuple(parameters["shape_xyz"])
            if len(shape) != 3 or any(type(n) is not int or n < 2 for n in shape):
                raise ValueError("lattice shape_xyz must be three integers of at least 2")
            c = np.array(c, dtype=np.float64, order="C")
            support = np.array(support, dtype=bool, order="C")
            if c.shape != shape or support.shape != shape or not np.isfinite(c).all():
                raise ValueError("lattice arrays must be finite and match shape_xyz")
            if not support.any():
                raise ValueError("lattice has no supported node")
            c.flags.writeable = False
            support.flags.writeable = False
            self.c, self.support = c, support
        self.parameters = json.loads(json.dumps(parameters, allow_nan=False))

    def _evaluate(self, x: Any, y: Any, z: Any) -> Array:
        """``c`` at broadcastable world coordinates, one elementwise operation at a time."""
        if self.kind == "affine":
            terms = [
                g * (np.clip(v, lo, hi) - ref)
                for g, v, lo, hi, ref in zip(
                    self._gradient, (x, y, z), self._low, self._high, self._reference
                )
            ]
            return np.asarray((terms[0] + terms[1]) + terms[2], dtype=np.float64)
        c = self.c
        (ix, fx), (iy, fy), (iz, fz) = (
            _cells(n, (v - o) / self._spacing) for n, v, o in zip(c.shape, (x, y, z), self._origin)
        )
        out = None
        for dx in (0, 1):
            wx = fx if dx else 1 - fx
            for dy in (0, 1):
                wy = fy if dy else 1 - fy
                for dz in (0, 1):
                    wz = fz if dz else 1 - fz
                    term = ((wx * wy) * wz) * c[ix + dx, iy + dy, iz + dz]
                    out = term if out is None else out + term
        return np.asarray(out, dtype=np.float64)

    def __call__(self, points: Any) -> Array:
        """``c`` at ``(..., 3)`` world XYZ points."""
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1:] != (3,):
            raise ValueError("points must end in an axis of three world XYZ")
        return self._evaluate(points[..., 0], points[..., 1], points[..., 2])

    def supported(self, points: Any) -> NDArray[np.bool_]:
        """Whether each world XYZ point is inside the support (lattice: all eight corner
        nodes of its cell supported)."""
        points = np.asarray(points, dtype=np.float64)
        if points.shape[-1:] != (3,):
            raise ValueError("points must end in an axis of three world XYZ")
        if self.kind == "affine":
            return np.all((points >= self._low) & (points <= self._high), axis=-1)
        u = (points - self._origin) / self._spacing
        ok = np.all((u >= 0) & (u <= np.asarray(self.support.shape) - 1), axis=-1)
        (ix, _), (iy, _), (iz, _) = (_cells(n, u[..., a]) for a, n in enumerate(self.c.shape))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ok = ok & self.support[ix + dx, iy + dy, iz + dz]
        return ok

    def nodes(self, lo: Sequence[int], hi: Sequence[int], origin_xyz: Any, spacing_xyz: Any):
        """``c`` on the half-open ZYX node crop ``[lo, hi)`` of a grid, as a ZYX array.

        Node ``i`` on an axis is at ``origin + i * spacing`` with the global index ``i``,
        so the value of a node does not depend on the crop that contains it.
        """
        origin, spacing = _vector(origin_xyz, "origin_xyz"), _vector(spacing_xyz, "spacing_xyz")
        if len(lo) != 3 or len(hi) != 3 or any(b <= a for a, b in zip(lo, hi)):
            raise ValueError("node crop must be a nonempty half-open ZYX box")
        z, y, x = (
            origin[2 - axis] + np.arange(lo[axis], hi[axis]) * spacing[2 - axis]
            for axis in range(3)
        )
        return self._evaluate(x[None, None, :], y[None, :, None], z[:, None, None])


def _design(model: str, points: Array, frame: dict[str, Any]) -> sparse.csr_matrix:
    if model == "affine":
        return sparse.csr_matrix((points - frame["reference"]) / frame["scale"])
    shape = frame["shape"]
    u = (points - frame["origin"]) / frame["spacing"]
    (ix, fx), (iy, fy), (iz, fz) = (_cells(n, u[:, a]) for a, n in enumerate(shape))
    rows, cols, vals = [], [], []
    row = np.arange(len(points))
    for dx in (0, 1):
        wx = fx if dx else 1 - fx
        for dy in (0, 1):
            wy = fy if dy else 1 - fy
            for dz in (0, 1):
                wz = fz if dz else 1 - fz
                rows.append(row)
                cols.append(np.ravel_multi_index((ix + dx, iy + dy, iz + dz), shape))
                vals.append((wx * wy) * wz)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(points), int(np.prod(shape))),
    )


def _edges(active: NDArray[np.bool_], column: NDArray[np.int64]) -> sparse.csr_matrix:
    """One row ``c_a - c_b`` per pair of neighbouring active lattice nodes."""
    index = np.arange(active.size).reshape(active.shape)
    first, second = [], []
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        both = active[tuple(a)] & active[tuple(b)]
        first.append(column[index[tuple(a)][both]])
        second.append(column[index[tuple(b)][both]])
    first, second = np.concatenate(first), np.concatenate(second)
    n = len(first)
    return sparse.csr_matrix(
        (np.r_[np.ones(n), -np.ones(n)], (np.r_[np.arange(n), np.arange(n)], np.r_[first, second])),
        shape=(n, int(np.count_nonzero(active))),
    )


def _irls(design, s, piece, penalty, delta, prior=None):
    """Huber IRLS for ``s + design @ c - m[piece]``; returns c, residuals and iterations."""
    count, unknowns = design.shape
    constants = sparse.csr_matrix(
        (np.ones(count), (np.arange(count), piece)), shape=(count, int(piece[-1]) + 1)
    )
    system = sparse.hstack([design, -constants], format="csr")
    load = sparse.diags(np.r_[np.ones(unknowns), np.zeros(constants.shape[1])])
    if penalty is not None:
        penalty = sparse.block_diag(
            [penalty, sparse.csr_matrix((constants.shape[1],) * 2)], format="csr"
        )
    weights = np.ones(count) if prior is None else prior.copy()
    previous = None
    for iteration in range(1, IRLS_ITERATIONS + 1):
        weighted = system.T @ sparse.diags(weights)
        normal = weighted @ system
        if penalty is not None:
            normal = normal + penalty
        scale = normal.diagonal()[:unknowns].mean()
        normal = (normal + (RIDGE * (scale if scale > 0 else 1.0)) * load).tocsc()
        normal.sort_indices()
        solution = splu(normal, permc_spec="MMD_AT_PLUS_A").solve(weighted @ -s)
        if not np.isfinite(solution).all():
            raise ValueError("correction fit is singular")
        residual = s + system @ solution
        value = design @ solution[:unknowns]
        if previous is not None and np.max(np.abs(value - previous)) <= IRLS_TOLERANCE:
            return solution[:unknowns], residual, iteration
        previous = value
        huber = np.minimum(1.0, delta / np.maximum(np.abs(residual), delta))
        weights = huber if prior is None else prior * huber
    raise ValueError(f"correction fit did not converge in {IRLS_ITERATIONS} iterations")


@dataclass(frozen=True)
class Fit:
    """A fitted model, the settings that made it and what the fit measured."""

    model: Model
    settings: dict[str, Any]
    diagnostics: dict[str, Any]


def fit(
    samples: Samples,
    *,
    model: str,
    sheets_per_unit: float,
    spacing: float | None = None,
    delta: float = HUBER_DELTA,
    smoothness: float = SMOOTHNESS,
    support_weight: float = SUPPORT_WEIGHT,
    gradient_cap: float = GRADIENT_CAP,
    sample_weights: Any = None,
) -> Fit:
    """Fit ``c`` to training samples; refuse when ``|grad c|`` exceeds the cap.

    ``sheets_per_unit`` is the field's sheet density (``sample_field`` measures it) and
    ``spacing`` the lattice node spacing in world units. ``smoothness`` and
    ``support_weight`` apply to the lattice only.
    """
    if model not in MODELS:
        raise ValueError("correction model must be 'affine' or 'lattice'")
    sheets_per_unit = _positive(sheets_per_unit, "sheets_per_unit")
    delta, gradient_cap = _positive(delta, "delta"), _positive(gradient_cap, "gradient_cap")
    points, piece = samples.points, samples.piece
    if len(piece) == 0:
        raise ValueError("correction fit has no samples")
    if not (np.isfinite(samples.s).all() and np.isfinite(points).all()):
        raise ValueError("correction samples must be finite")
    prior = None
    if sample_weights is not None:
        prior = np.asarray(sample_weights, dtype=np.float64)
        if prior.shape != piece.shape or not np.isfinite(prior).all() or not np.all(prior > 0):
            raise ValueError("sample_weights must be finite and positive, one per sample")
    starts = _starts(piece)
    if np.any(np.diff(piece) < 0) or np.any(np.diff(np.r_[starts, len(piece)]) < 2):
        raise ValueError("samples must be grouped in pieces of at least two")
    piece = np.cumsum(np.r_[0, piece[1:] != piece[:-1]])
    # Centring each piece changes only its constant and keeps the numbers small.
    s = samples.s - (np.add.reduceat(samples.s, starts) / np.diff(np.r_[starts, len(piece)]))[piece]
    settings: dict[str, Any] = dict(
        model=model,
        delta=delta,
        gradient_cap=gradient_cap,
        sheets_per_unit=sheets_per_unit,
        step=float(samples.step),
        irls_tolerance=IRLS_TOLERANCE,
        ridge=RIDGE,
    )
    if prior is not None:
        settings["sample_weights"] = "provided"
    low, high = points.min(axis=0), points.max(axis=0)
    if model == "affine":
        if spacing is not None:
            raise ValueError("spacing applies to the lattice model only")
        reference = points.mean(axis=0)
        scale = float(max(np.max(high - low) / 2, np.finfo(float).tiny))
        frame = dict(reference=reference, scale=scale)
        solution, residual, iterations = _irls(
            _design(model, points, frame), s, piece, None, delta, prior=prior
        )
        gradient = solution / scale
        fitted = Model(
            model,
            dict(
                gradient=gradient.tolist(),
                reference=reference.tolist(),
                support_box=[low.tolist(), high.tolist()],
            ),
        )
        slope = float(np.linalg.norm(gradient))
        extra: dict[str, Any] = {}
    else:
        spacing = _positive(spacing, "lattice spacing")
        smoothness = _positive(smoothness, "smoothness")
        support_weight = _positive(support_weight, "support_weight")
        settings.update(spacing=spacing, smoothness=smoothness, support_weight=support_weight)
        first = np.floor(low / spacing)
        shape = tuple(int(v) for v in np.maximum(np.ceil(high / spacing) - first + 1, 2))
        frame = dict(origin=first * spacing, spacing=spacing, shape=shape)
        design = _design(model, points, frame)
        weight = (
            np.asarray(design.T @ prior).ravel()
            if prior is not None
            else np.asarray(design.sum(axis=0)).ravel()
        )
        active = weight > 0
        support = (weight >= support_weight).reshape(shape)
        if not support.any():
            raise ValueError("no lattice node reaches support_weight")
        column = np.cumsum(active) - 1
        edges = _edges(active.reshape(shape), column)
        solution, residual, iterations = _irls(
            design[:, np.flatnonzero(active)],
            s,
            piece,
            smoothness * (edges.T @ edges),
            delta,
            prior=prior,
        )
        c = np.zeros(active.size)
        c[active] = solution
        c = c.reshape(shape)
        c -= c[support].mean()
        nearest = ndimage.distance_transform_edt(
            ~support, return_distances=False, return_indices=True
        )
        c = np.ascontiguousarray(c[tuple(nearest)])
        fitted = Model(
            model,
            dict(origin=frame["origin"].tolist(), spacing=spacing, shape_xyz=list(shape)),
            c,
            support,
        )
        slope, cells = _lattice_slope(c, support, spacing)
        if not cells:
            raise ValueError("lattice has no cell with eight supported nodes")
        extra = dict(
            nodes=int(support.size),
            supported_nodes=int(np.count_nonzero(support)),
            solved_nodes=int(np.count_nonzero(active)),
            supported_cells=cells,
        )
    limit = gradient_cap * sheets_per_unit
    if slope > limit:
        raise ValueError(
            f"correction gradient {slope:.6g} sheets per unit exceeds the cap {limit:.6g} "
            f"({gradient_cap:g} of {sheets_per_unit:g} sheets per unit)"
        )
    diagnostics = dict(
        samples=int(len(piece)),
        pieces=int(piece[-1]) + 1,
        chains=int(len(np.unique(samples.chain))),
        iterations=iterations,
        max_gradient=slope,
        gradient_limit=limit,
        residual_rms=float(np.sqrt(np.mean(residual**2))),
        residual_median_abs=float(np.median(np.abs(residual))),
        outside_delta=int(np.count_nonzero(np.abs(residual) > delta)),
        **extra,
    )
    return Fit(fitted, settings, diagnostics)


def _lattice_slope(c: Array, support: NDArray[np.bool_], spacing: float) -> tuple[float, int]:
    """An upper bound of ``|grad c|`` over cells with eight supported nodes, and their count.

    Inside a cell each component of the gradient is a bilinear mean of the four edge
    differences along its axis, so their largest magnitudes bound it.
    """
    n = [slice(None, -1), slice(1, None)]
    full = np.ones(tuple(k - 1 for k in c.shape), bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                full &= support[n[dx], n[dy], n[dz]]
    if not full.any():
        return 0.0, 0
    square = np.zeros(full.shape)
    for axis in range(3):
        step = np.abs(np.diff(c, axis=axis))
        a, b = [k for k in range(3) if k != axis]
        largest = np.zeros(full.shape)
        for da in (0, 1):
            for db in (0, 1):
                pick = [slice(None)] * 3
                pick[a], pick[b] = n[da], n[db]
                largest = np.maximum(largest, step[tuple(pick)])
        square += largest**2
    return float(np.sqrt(square[full].max()) / spacing), int(np.count_nonzero(full))


# --- split and score --------------------------------------------------------------------------


def split(chain: Any) -> NDArray[np.bool_]:
    """``chain-id-parity-v1``: True where a chain id is even (fit), False where odd (score)."""
    chain = np.asarray(chain)
    if not np.issubdtype(chain.dtype, np.integer):
        raise ValueError("chain ids must be integers")
    return chain % 2 == 0


def lag_differences(samples: Samples, values: Any, lag: float):
    """``|v(s + lag) - v(s)|`` for every sample pair of one piece ``round(lag / step)``
    samples apart, with the chain id of each pair and that number of samples."""
    values = np.asarray(values, dtype=np.float64)
    if values.shape != samples.piece.shape:
        raise ValueError("values must have one entry per sample")
    k = max(1, int(round(_positive(lag, "lag") / samples.step)))
    same = samples.piece[k:] == samples.piece[:-k]
    return np.abs(values[k:] - values[:-k])[same], samples.chain[:-k][same], k


def _weighted_median(values: Array, order: NDArray[np.int64], weights: Array) -> float:
    """The smallest value whose cumulative weight reaches half of the total."""
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def score(
    samples: Samples,
    correction: Any,
    lags: Sequence[float],
    rng: np.random.Generator,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> list[dict[str, Any]]:
    """Median ``|dS|`` at each lag before and after adding ``correction`` (c per sample).

    The median is the lower one (the smallest value with half of the pairs at or below
    it), also in the bootstrap. A replicate draws chains with replacement and takes the
    difference after minus before on the same draw; ``ci95`` is its 2.5 and 97.5
    percentiles. ``rng`` is consumed in lag order.
    """
    if not isinstance(rng, np.random.Generator):
        raise ValueError("score requires a numpy Generator")
    if type(replicates) is not int or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    correction = np.asarray(correction, dtype=np.float64)
    if correction.shape != samples.s.shape:
        raise ValueError("correction must have one value per sample")
    out = []
    for lag in lags:
        before, chain, k = lag_differences(samples, samples.s, lag)
        after, _, _ = lag_differences(samples, samples.s + correction, lag)
        entry: dict[str, Any] = dict(
            lag=float(lag), lag_samples=k, pairs=int(len(before)), chains=0, replicates=replicates
        )
        if len(before):
            names, group = np.unique(chain, return_inverse=True)
            order_before = np.argsort(before, kind="stable")
            order_after = np.argsort(after, kind="stable")
            ones = np.ones(len(before))
            median_before = _weighted_median(before, order_before, ones)
            median_after = _weighted_median(after, order_after, ones)
            draws = np.empty(replicates)
            for i in range(replicates):
                weights = rng.multinomial(len(names), np.full(len(names), 1 / len(names)))[
                    group
                ].astype(np.float64)
                draws[i] = _weighted_median(after, order_after, weights) - _weighted_median(
                    before, order_before, weights
                )
            entry.update(
                chains=int(len(names)),
                median_before=median_before,
                median_after=median_after,
                difference=median_after - median_before,
                ci95=[float(v) for v in np.percentile(draws, [2.5, 97.5])],
            )
        out.append(entry)
    return out


def status(entry: dict[str, Any]) -> str:
    """``GAIN`` when at least ``MIN_SCORE_CHAINS`` held-out chains have a pair at the
    decision lag, their median of ``|dS|`` went down and the 95 % bootstrap interval of the
    difference lies below zero; otherwise ``NO_GAIN``."""
    if not entry.get("pairs") or entry.get("chains", 0) < MIN_SCORE_CHAINS:
        return "NO_GAIN"
    gain = entry["median_after"] < entry["median_before"] and entry["ci95"][1] < 0
    return "GAIN" if gain else "NO_GAIN"


# --- sidecar ----------------------------------------------------------------------------------


def binding(
    *,
    field: dict[str, Any],
    geometry: dict[str, Any],
    umbilicus: Any,
    h: int,
    sheet_step: float,
    chains: dict[str, Any],
    chain_rule: str = CHAIN_RULE,
    split_rule: str = SPLIT_RULE,
) -> dict[str, Any]:
    """What a correction is valid for, in the form of a range recipe.

    ``field`` loses its ``path`` and its mask is reduced to its sha256, as in
    ``range_surface._recipe``. ``chains`` says where the chains came from (for example the
    sha256 of the fibre file and which column gave the ids); a ``path`` key is refused.
    """
    if type(h) is not int or h not in (-1, 1):
        raise ValueError("explicit handedness h must be -1 or +1")
    if not isinstance(field, dict) or not isinstance(geometry, dict):
        raise ValueError("field and geometry must be JSON objects")
    if not isinstance(chains, dict) or "path" in chains:
        raise ValueError("chains must be a JSON object without a path")
    field = dict(field)
    field.pop("path", None)
    if "mask" in field:
        field["mask"] = {"sha256": field["mask"]["sha256"]}
    result = dict(
        field=field,
        geometry=geometry,
        umbilicus=_umbilicus(umbilicus).tolist(),
        h=h,
        sheet_step=_positive(sheet_step, "sheet_step"),
        chains=chains,
        chain_rule=chain_rule,
        split_rule=split_rule,
    )
    return json.loads(json.dumps(result, sort_keys=True, allow_nan=False))


def _npy(value: np.ndarray) -> bytes:
    raw = io.BytesIO()
    np.save(raw, np.ascontiguousarray(value), allow_pickle=False)
    return raw.getvalue()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fingerprint(manifest: dict[str, Any]) -> str:
    return digest({k: v for k, v in manifest.items() if k != "sha256"})


def write(
    directory: Any,
    result: Fit,
    bound: dict[str, Any],
    *,
    scores: list[dict[str, Any]],
    decision_lag: float,
) -> dict[str, Any]:
    """Write the sidecar and return its manifest; the status comes from ``scores``.

    ``scores`` is the output of ``score`` on held-out chains and must hold
    ``decision_lag``. A ``NO_GAIN`` sidecar is written too, as a diagnostic that
    ``load(..., require_gain=True)`` refuses.
    """
    decisive = [entry for entry in scores if entry["lag"] == float(decision_lag)]
    if len(decisive) != 1:
        raise ValueError("scores must hold the decision lag exactly once")
    if bound != binding(**bound):
        raise ValueError("binding must come from field_correction.binding")
    root = Path(directory)
    model = dict(kind=result.model.kind, **result.model.parameters)
    payloads = {}
    if result.model.kind == "lattice":
        model["arrays"] = {}
        for name, value in (("c", result.model.c), ("support", result.model.support)):
            payloads[f"{name}.npy"] = data = _npy(value)
            model["arrays"][name] = dict(
                file=f"{name}.npy",
                shape=list(value.shape),
                dtype=value.dtype.str,
                bytes=len(data),
                sha256=_sha(data),
            )
    manifest: dict[str, Any] = dict(
        schema=SCHEMA,
        status=status(decisive[0]),
        model=model,
        binding=bound,
        fit=dict(settings=result.settings, diagnostics=result.diagnostics),
        score=dict(decision_lag=float(decision_lag), lags=scores),
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            machine=platform.machine(),
        ),
        code_sha256=file_sha(__file__),
    )
    manifest = json.loads(json.dumps(manifest, sort_keys=True, allow_nan=False))
    manifest["sha256"] = _fingerprint(manifest)
    for name, data in payloads.items():
        atomic_bytes(root / name, data)
    atomic_bytes(
        root / MANIFEST,
        (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(),
    )
    return manifest


class Correction:
    """A loaded sidecar: the checked manifest and its read-only evaluator, all in memory."""

    def __init__(self, manifest: dict[str, Any], model: Model) -> None:
        self._manifest = manifest
        self.model = model
        self.status: str = manifest["status"]
        self.sha256: str = manifest["sha256"]

    @property
    def manifest(self) -> dict[str, Any]:
        return deepcopy(self._manifest)

    def __call__(self, points: Any) -> Array:
        return self.model(points)

    def nodes(self, lo: Sequence[int], hi: Sequence[int], origin_xyz: Any, spacing_xyz: Any):
        return self.model.nodes(lo, hi, origin_xyz, spacing_xyz)

    def supported(self, points: Any) -> NDArray[np.bool_]:
        return self.model.supported(points)

    def on_grid(self, origin_xyz: Any, spacing_xyz: Any) -> NodeCorrection:
        """This correction as ``c`` of global node indices of one field grid."""
        return NodeCorrection(self, origin_xyz, spacing_xyz)


class NodeCorrection:
    """A loaded correction on one field grid, in the form extraction reads it.

    ``values(z, y, x)`` takes GLOBAL node indices (integer arrays that broadcast, ZYX) and
    returns ``c`` in sheets, with the arithmetic of ``Model.nodes`` (``origin + i *
    spacing`` per axis), so a node gets the same value from any crop. ``sha256`` is the
    sidecar's. This is the ``range_surface.Correction`` protocol; the object holds only the
    model and two vectors, so it pickles to worker processes.
    """

    def __init__(self, correction: Correction, origin_xyz: Any, spacing_xyz: Any) -> None:
        self.sha256: str = correction.sha256
        self.status: str = correction.status
        self.model = correction.model
        self.origin = _vector(origin_xyz, "origin_xyz")
        self.spacing = _vector(spacing_xyz, "spacing_xyz")

    def values(self, z: Any, y: Any, x: Any) -> Array:
        o, d = self.origin, self.spacing
        return self.model._evaluate(
            o[0] + np.asarray(x) * d[0], o[1] + np.asarray(y) * d[1], o[2] + np.asarray(z) * d[2]
        )


def load(directory: Any, *, expect: dict[str, Any] | None = None, require_gain: bool = False):
    """Read a sidecar once, check every hash and return a ``Correction``.

    ``expect`` holds binding entries (``field``, ``geometry``, ``umbilicus``, ``h``,
    ``sheet_step``, ...) that must equal the sidecar's; ``field`` is compared in the
    recipe form. ``require_gain`` refuses a ``NO_GAIN`` sidecar.
    """
    root = Path(directory)
    manifest = json.loads((root / MANIFEST).read_bytes())
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("not a winding-field-correction-v1 sidecar")
    if manifest.get("sha256") != _fingerprint(manifest):
        raise ValueError("correction manifest fingerprint mismatch")
    if manifest.get("status") not in STATUSES:
        raise ValueError("correction status must be GAIN or NO_GAIN")
    bound = manifest["binding"]
    for key, value in (expect or {}).items():
        if key not in bound:
            raise ValueError(f"correction has no binding entry {key!r}")
        if key == "field":
            value = dict(value)
            value.pop("path", None)
            if "mask" in value:
                value["mask"] = {"sha256": value["mask"]["sha256"]}
        elif key == "umbilicus":
            value = _umbilicus(value).tolist()
        if json.loads(json.dumps(value, sort_keys=True, allow_nan=False)) != bound[key]:
            raise ValueError(f"correction was fitted for another {key}")
    if require_gain and manifest["status"] != "GAIN":
        raise ValueError("correction status is NO_GAIN: a diagnostic, not a correction")
    model = dict(manifest["model"])
    kind = model.pop("kind", None)
    arrays = {}
    if kind == "lattice":
        described = model.pop("arrays", None)
        if not isinstance(described, dict) or set(described) != {"c", "support"}:
            raise ValueError("lattice correction requires c and support arrays")
        for name, dtype in (("c", np.dtype(np.float64)), ("support", np.dtype(bool))):
            entry = described[name]
            if entry.get("file") != f"{name}.npy":
                raise ValueError("correction array file name mismatch")
            data = (root / entry["file"]).read_bytes()
            if len(data) != entry.get("bytes") or _sha(data) != entry.get("sha256"):
                raise ValueError(f"checksum mismatch: {entry['file']}")
            value = np.load(io.BytesIO(data), allow_pickle=False)
            if list(value.shape) != entry.get("shape") or value.dtype != dtype:
                raise ValueError(f"shape/dtype mismatch: {entry['file']}")
            arrays[name] = value
    return Correction(manifest, Model(kind, model, arrays.get("c"), arrays.get("support")))
