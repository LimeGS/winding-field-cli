"""Whole-scroll spiral surfaces: one tifxyz per turn on a cylindrical theta x z grid.

A spiral turn is a level set of the derived scalar

    s(x) = W(x) / sheet_step - h * theta(x) / (2 * pi),      s = k + phase

where ``theta`` is measured in XY about the umbilicus polyline (from +X toward +Y,
interpolated in Z) and ``h`` is the handedness. ``s`` jumps by exactly ``h`` across
the half-plane theta = 0; field nodes within 1.5 Y spacings of that half-plane are
marked inadmissible so the isosurface never closes across the jump.
At an interior cut, a second, signed-theta section can recover missing columns
of adjacent turns on their original grid (see ``spiral_cut``).

The field is cut into jobs (a Z slab of ``slab`` field nodes plus one overlap row,
times a group of ``turns_per_job`` turns). Each job runs the native isosurface
kernel (``native_mesh.extract_mesh``) on the derived source into a scratch store,
rasterises every kept triangle onto a global grid (``nth`` theta columns, rows =
field Z nodes) and deletes the store. Stitching joins the per-slab rows of each
turn into ``turns/turn_<k>/{x,y,z}.tif`` + ``meta.json``.

This imposes an explicit angular hypothesis; it does not establish that a turn
follows one physical sheet. The grid is a cylindrical unwrap, not a flattening.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .spiral_cut import cut_width, recover_cuts
from .surface_sources import FieldSource, chunk_cache_floor
from .util import atomic_json, file_sha

VERSION = "spiral-grid-v1"
SEAM_HALF_WIDTH_CELLS = 1.5
EPS = 1e-4  # grid rows/columns lying exactly on a slab boundary are kept
RANGE_ONLY_KEYS = ("W_ref", "theta_ref", "samples_per_w", "max_edge_world", "ray_support")
DEFAULTS = dict(
    phase=0.5,
    nth=6400,
    min_area_mm2=1.0,
    slab=128,
    turns_per_job=12,
    tile=128,
    smoothing_um=1000.0,
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _positive(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return value


def spiral_recipe(request, source, turns):
    """Normalise a spiral request; the result is the run identity (no paths)."""
    allowed = {"field", "geometry", "umbilicus", "h", "sheet_step", "output_voxel_um"}
    allowed |= set(DEFAULTS) | set(RANGE_ONLY_KEYS)
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError(f"unknown spiral recipe fields: {sorted(set(request) - allowed)}")
    if type(request.get("h")) is not int or request["h"] not in (-1, 1):
        raise ValueError("explicit handedness h must be -1 or +1")
    cp = np.asarray(request.get("umbilicus"), dtype=float)
    if (
        cp.ndim != 2
        or cp.shape[1:] != (3,)
        or len(cp) < 2
        or not np.isfinite(cp).all()
        or not np.all(np.diff(cp[:, 2]) > 0)
    ):
        raise ValueError("umbilicus requires finite world XYZ points in strictly increasing Z")
    if min(source.shape) < 2:
        raise ValueError("spiral source requires at least two samples on each axis")
    if (
        not isinstance(turns, (list, tuple))
        or len(turns) != 2
        or any(type(k) is not int for k in turns)
        or turns[0] > turns[1]
    ):
        raise ValueError("turns must be two integers K0 <= K1")
    settings = {k: request.get(k, v) for k, v in DEFAULTS.items()}
    phase = settings["phase"]
    if type(phase) not in (int, float) or not 0 <= phase < 1:
        raise ValueError("phase must be in [0,1)")
    _int(settings["nth"], "nth", 64, 65536)
    _int(settings["slab"], "slab", 2, 4096)
    _int(settings["turns_per_job"], "turns_per_job", 1, 256)
    _int(settings["tile"], "tile", 2, 256)
    if type(settings["min_area_mm2"]) not in (int, float) or not settings["min_area_mm2"] >= 0:
        raise ValueError("min_area_mm2 must be nonnegative")
    _positive(settings["smoothing_um"], "smoothing_um")
    step = _positive(request.get("sheet_step", source.sheet_step), "sheet_step")
    out_um = _positive(request.get("output_voxel_um", source.voxel_um), "output_voxel_um")
    field = dict(request["field"])
    field.pop("path", None)
    if "mask" in field:
        field["mask"] = {"sha256": field["mask"]["sha256"]}
    here = Path(__file__)
    return dict(
        version=VERSION,
        field=field,
        geometry=source.identity["geometry"],
        umbilicus=cp.tolist(),
        h=request["h"],
        sheet_step=step,
        phase=float(phase),
        turns=list(turns),
        output_voxel_um=out_um,
        nth=settings["nth"],
        min_area_mm2=float(settings["min_area_mm2"]),
        slab=settings["slab"],
        turns_per_job=settings["turns_per_job"],
        tile=settings["tile"],
        smoothing_um=float(settings["smoothing_um"]),
        seam_half_width_cells=SEAM_HALF_WIDTH_CELLS,
        numeric_contract=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scikit_image=version("scikit-image"),
            code={
                n: file_sha(here.with_name(n))
                for n in ("spiral_grid.py", "spiral_cut.py", "native_mesh.py")
            },
        ),
    )


def _centre(umbilicus, z):
    cp = np.asarray(umbilicus, float)
    return np.interp(z, cp[:, 2], cp[:, 0]), np.interp(z, cp[:, 2], cp[:, 1])


class SpiralSource:
    """Derived source ``s`` on field Z nodes [z0, z1), full XY; see the module docstring."""

    def __init__(self, base, recipe, z0, z1):
        if not 0 <= z0 < z1 <= base.shape[0] or z1 - z0 < 2:
            raise ValueError("invalid spiral slab")
        self.base, self.recipe, self.z0 = base, recipe, z0
        self.shape = (z1 - z0, base.shape[1], base.shape[2])
        self.spacing = base.spacing
        self.origin = base.origin + np.array([0.0, 0.0, z0 * base.spacing[2]])
        self.sheet_step = 1.0
        geometry = dict(base.identity["geometry"])
        geometry.update(
            origin_xyz=[float(v) for v in self.origin],
            shape_zyx=list(self.shape),
            sheet_step=1.0,
        )
        self.identity = dict(base.identity)
        self.identity["geometry"] = geometry
        self.identity["derived"] = dict(
            kind=VERSION,
            z_nodes=[z0, z1],
            recipe_sha256=hashlib.sha256(_canonical(recipe).encode()).hexdigest(),
        )

    def validate(self, hashes=False):
        return self.base.validate(hashes=hashes)

    def validate_region(self, lo, hi):
        return self.base.validate_region(
            [lo[0] + self.z0, lo[1], lo[2]], [hi[0] + self.z0, *hi[1:]]
        )

    def read(self, lo, hi):
        lo2, hi2 = [lo[0] + self.z0, lo[1], lo[2]], [hi[0] + self.z0, hi[1], hi[2]]
        values, valid = self.base.read(lo2, hi2)
        o, d = self.base.origin, self.base.spacing
        z = o[2] + np.arange(lo2[0], hi2[0])[:, None, None] * d[2]
        y = o[1] + np.arange(lo2[1], hi2[1])[None, :, None] * d[1]
        x = o[0] + np.arange(lo2[2], hi2[2])[None, None, :] * d[0]
        cx, cy = _centre(self.recipe["umbilicus"], z)
        theta = np.mod(np.arctan2(y - cy, x - cx), 2 * np.pi)
        with np.errstate(over="ignore", invalid="ignore"):
            s = values / self.recipe["sheet_step"] - self.recipe["h"] * theta / (2 * np.pi)
        seam = (np.abs(y - cy) < SEAM_HALF_WIDTH_CELLS * d[1]) & (x > cx)
        return s, valid & ~seam


def _jobs(recipe, nz):
    k0, k1 = recipe["turns"]
    slab, group = recipe["slab"], recipe["turns_per_job"]
    return [
        (z, min(z + slab + 1, nz), k, min(k + group - 1, k1))
        for z in range(0, nz - 1, slab)
        for k in range(k0, k1 + 1, group)
    ]


def _job_id(job):
    return f"z{job[0]:05d}_k{job[2]:+05d}"


def rasterise(vertices, faces, areas, recipe, rows_origin):
    """Rasterise one turn's triangles (world XYZ) onto the global theta x z grid.

    Returns None when nothing is kept, else dict(rows=[r0, r1], xyz (rows, nth, 3) world
    float64 with NaN for empty, stats). ``rows_origin`` is (origin_z, spacing_z).
    """
    nth = recipe["nth"]
    voxel_um = recipe["geometry"]["voxel_um"]
    z_origin, dz = rows_origin
    n = len(vertices)
    graph = coo_matrix(
        (
            np.ones(3 * len(faces)),
            (
                np.r_[faces[:, 0], faces[:, 1], faces[:, 2]],
                np.r_[faces[:, 1], faces[:, 2], faces[:, 0]],
            ),
        ),
        shape=(n, n),
    )
    _, label = connected_components(graph, directed=False)
    component_mm2 = (
        np.bincount(label[faces[:, 0]], weights=areas, minlength=label.max() + 1)
        * voxel_um**2
        / 1e6
    )
    kept_components = component_mm2 >= recipe["min_area_mm2"]
    stats = dict(
        kept_area_mm2=float(component_mm2[kept_components].sum()),
        dropped_components=int((~kept_components).sum()),
        dropped_area_mm2=float(component_mm2[~kept_components].sum()),
    )
    keep = kept_components[label[faces[:, 0]]]
    if not keep.any():
        return None
    faces = faces[keep]
    rank = component_mm2[label[faces[:, 0]]]
    cx, cy = _centre(recipe["umbilicus"], vertices[:, 2])
    theta = np.mod(np.arctan2(vertices[:, 1] - cy, vertices[:, 0] - cx), 2 * np.pi)
    u = theta / (2 * np.pi) * nth - 0.5  # column centres at integers
    w = (vertices[:, 2] - z_origin) / dz  # global field Z node index
    U, Wt = u[faces], w[faces]
    wrap = U.max(1) - U.min(1) > nth / 2
    U = np.where(wrap[:, None] & (U < nth / 2), U + nth, U)
    c0 = np.ceil(U.min(1) - EPS).astype(np.int64)
    c1 = np.floor(U.max(1) + EPS).astype(np.int64)
    q0 = np.ceil(Wt.min(1) - EPS).astype(np.int64)
    q1 = np.floor(Wt.max(1) + EPS).astype(np.int64)
    nc, nq = np.maximum(c1 - c0 + 1, 0), np.maximum(q1 - q0 + 1, 0)
    count = nc * nq
    tri = np.repeat(np.arange(len(faces)), count)
    if not len(tri):
        return None
    offset = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
    cc = c0[tri] + offset % nc[tri]
    qq = q0[tri] + offset // nc[tri]
    ua, ub, uc = U[tri, 0], U[tri, 1], U[tri, 2]
    wa, wb, wc = Wt[tri, 0], Wt[tri, 1], Wt[tri, 2]
    det = (wb - wc) * (ua - uc) + (uc - ub) * (wa - wc)
    ok = np.abs(det) > 1e-12
    det = np.where(ok, det, 1.0)
    l1 = ((wb - wc) * (cc - uc) + (uc - ub) * (qq - wc)) / det
    l2 = ((wc - wa) * (cc - uc) + (ua - uc) * (qq - wc)) / det
    l3 = 1 - l1 - l2
    inside = ok & (l1 >= -EPS) & (l2 >= -EPS) & (l3 >= -EPS)
    tri, cc, qq = tri[inside], cc[inside] % nth, qq[inside]
    l1, l2, l3 = l1[inside], l2[inside], l3[inside]
    if not len(tri):
        return None
    P = (
        l1[:, None] * vertices[faces[tri, 0]]
        + l2[:, None] * vertices[faces[tri, 1]]
        + l3[:, None] * vertices[faces[tri, 2]]
    )
    r0, r1 = int(qq.min()), int(qq.max()) + 1
    node = (qq - r0) * nth + cc
    px, py = _centre(recipe["umbilicus"], P[:, 2])
    radius = np.hypot(P[:, 0] - px, P[:, 1] - py)
    # Several triangles can hit one node (folds). Keep the hit closest to a smooth
    # reference radius made from single-hit nodes; ties go to the largest component.
    order = np.argsort(node, kind="stable")
    unique, start, hits = np.unique(node[order], return_index=True, return_counts=True)
    nrow = r1 - r0
    ref = np.zeros(nrow * nth)
    weight = np.zeros(nrow * nth)
    single = unique[hits == 1]
    ref[single] = radius[order[start[hits == 1]]]
    weight[single] = 1.0
    median = float(np.median(radius))
    smooth = recipe["smoothing_um"] / voxel_um
    sigma = (smooth / dz, smooth / max(2 * np.pi * median / nth, 1e-12))
    mode = ("nearest", "wrap")
    R = ndimage.gaussian_filter(ref.reshape(nrow, nth), sigma, mode=mode).ravel()
    S = ndimage.gaussian_filter(weight.reshape(nrow, nth), sigma, mode=mode).ravel()
    reference = np.where(S > 1e-3, R / np.maximum(S, 1e-9), median)
    sorted_radius = radius[order]
    spread = (
        np.maximum.reduceat(sorted_radius, start) - np.minimum.reduceat(sorted_radius, start)
    )[hits > 1] * voxel_um
    total = max(len(unique), 1)
    stats.update(
        nodes=int(len(unique)),
        multi_hit_nodes=int((hits > 1).sum()),
        multi_hit_sep_lt10um=int((spread < 10).sum()),
        multi_hit_sep_10_80um=int(((spread >= 10) & (spread <= 80)).sum()),
        multi_hit_sep_gt80um=int((spread > 80).sum()),
        multi_hit_share=round(float((hits > 1).sum() / total), 6),
    )
    key = np.lexsort((-rank[tri], np.abs(radius - reference[node]), node))
    first = key[np.r_[True, node[key][1:] != node[key][:-1]]]
    xyz = np.full((nrow * nth, 3), np.nan)
    xyz[node[first]] = P[first]
    return dict(rows=[r0, r1], xyz=xyz.reshape(nrow, nth, 3), stats=stats)


def _read_store(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        for level, value in db.execute("SELECT id,value FROM levels ORDER BY value").fetchall():
            ids = np.array(
                [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM vertices WHERE level=? ORDER BY id", (level,)
                    )
                ],
                np.int64,
            )
            if not len(ids):
                continue
            vertices = np.array(
                db.execute(
                    "SELECT x,y,z FROM vertices WHERE level=? ORDER BY id", (level,)
                ).fetchall(),
                np.float64,
            )
            fa = np.array(
                db.execute("SELECT a,b,c,area FROM faces WHERE level=?", (level,)).fetchall(),
                np.float64,
            ).reshape(-1, 4)
            if not len(fa):
                continue
            faces = np.searchsorted(ids, fa[:, :3].astype(np.int64))
            yield float(value), vertices, faces, fa[:, 3]
    finally:
        db.close()


def _level(recipe, k):
    return k + recipe["phase"]


def run_job(field, geometry, recipe, job, output):
    """Extract and rasterise one job; idempotent through its done marker."""
    from .native_mesh import extract_mesh

    output = Path(output)
    done = output / "jobs" / (_job_id(job) + ".json")
    if done.exists():
        previous = json.loads(done.read_text())
        # Pieces are removed after stitching; a job whose pieces are gone runs again.
        if all((output / p).exists() for p in previous["pieces"]):
            return previous
    z0, z1, k0, k1 = job
    started = time.monotonic()
    store = output / "work" / _job_id(job)
    if store.exists():
        shutil.rmtree(store)
    store.parent.mkdir(parents=True, exist_ok=True)
    levels = [_level(recipe, k) for k in range(k0, k1 + 1)]
    turn_of = {lv: k for k, lv in zip(range(k0, k1 + 1), levels)}
    with FieldSource(field, geometry) as base:
        source = SpiralSource(base, recipe, z0, z1)
        extract_mesh(source, store, levels, tile=recipe["tile"], level_batch=len(levels))
        rows_origin = (float(base.origin[2]), float(base.spacing[2]))
    turns, written = {}, []
    for value, vertices, faces, areas in _read_store(store / "mesh.sqlite"):
        k = turn_of[min(turn_of, key=lambda lv: abs(lv - value))]
        piece = rasterise(vertices, faces, areas, recipe, rows_origin)
        if piece is None:
            continue
        r0, r1 = piece["rows"]
        target = output / "pieces" / f"turn_{k}" / f"rows_{r0:05d}-{r1:05d}_{_job_id(job)}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.parent / ("." + target.name + ".part")
        with open(part, "wb") as handle:
            # float32 world coordinates; empty nodes are NaN and compress away.
            xyz = piece["xyz"].astype(np.float32)
            w = cut_width(recipe["nth"])
            np.savez_compressed(
                handle,
                xyz=xyz,
                edges=np.concatenate((xyz[:, :w], xyz[:, -w:]), axis=1),
                occupied=np.isfinite(xyz[..., 0]).any(axis=1),
            )
        os.replace(part, target)
        written.append(str(target.relative_to(output)))
        turns[str(k)] = dict(rows=piece["rows"], **piece["stats"])
    shutil.rmtree(store)
    result = dict(
        job=list(job), turns=turns, pieces=written, wall_s=round(time.monotonic() - started, 2)
    )
    done.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(done, result)
    return result


def _fill_seam_rows(valid, xyz, occupied=None):
    """Safety net: fill an empty row between two non-empty rows by their 3D average."""
    if occupied is None:
        occupied = valid.any(axis=1)
    rows = (1 + np.flatnonzero(~occupied[1:-1] & occupied[:-2] & occupied[2:])).tolist()
    filled = np.zeros(valid.shape, bool)
    for i in rows:
        both = valid[i - 1] & valid[i + 1]
        xyz[i, both] = (xyz[i - 1, both] + xyz[i + 1, both]) / 2
        filled[i, both] = True
    return rows, filled


def turn_qc(xyz, valid, recipe, rows_origin, *, recovered=None):
    """Geometric QC of one stitched turn (world units in, micrometres out)."""
    um = recipe["geometry"]["voxel_um"]
    nth = recipe["nth"]
    dz = rows_origin[1]
    labels, pieces = ndimage.label(valid, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    cx, cy = _centre(recipe["umbilicus"], np.where(valid, xyz[..., 2], 0.0))
    radius = np.hypot(xyz[..., 0] - cx, xyz[..., 1] - cy)
    # A turn is open: its last column continues on another turn, not its own first column.
    col = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    col_ok = valid[:, :-1] & valid[:, 1:]
    arc = 2 * np.pi * radius / nth
    stretch_theta = (col / np.maximum(arc[:, :-1], 1e-12))[col_ok]
    row = np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)
    row_ok = valid[1:] & valid[:-1]
    stretch_z = (row / dz)[row_ok]
    quad = row_ok[:, :-1] & row_ok[:, 1:] & col_ok[:-1]
    tu = (xyz[:-1, 1:] - xyz[:-1, :-1])[quad]
    tv = (xyz[1:, :-1] - xyz[:-1, :-1])[quad]
    rad = np.stack([xyz[:-1, :-1, 0] - cx[:-1, :-1], xyz[:-1, :-1, 1] - cy[:-1, :-1]], -1)[quad]
    flipped = (
        (np.einsum("ij,ij->i", np.cross(tu, tv)[:, :2], rad) < 0).mean() if quad.any() else 0.0
    )
    share = valid.mean(1)
    empty_interior = int(((share[1:-1] < 0.02) & (share[:-2] > 0.2) & (share[2:] > 0.2)).sum())

    def pct(a, q):
        return np.percentile(a, q).round(3).tolist() if len(a) else None

    def radius_p50(mask):
        return round(float(np.median(radius[mask])) * um, 1) if mask.any() else None

    median_radius = radius_p50(valid)
    return dict(
        fill=round(float(valid.mean()), 4),
        pieces=int(pieces),
        largest_piece_share=round(float(sizes.max() / valid.sum()), 4) if pieces else 0.0,
        radius_um_p50=median_radius,
        pre_recovery_radius_um_p50=median_radius
        if recovered is None
        else radius_p50(valid & ~recovered),
        stretch_theta_p50_p99=pct(stretch_theta, [50, 99]),
        stretch_z_p50_p99=pct(stretch_z, [50, 99]),
        degenerate_edge_share=round(
            float(
                np.mean(np.r_[stretch_theta, stretch_z] > 5)
                + np.mean(np.r_[stretch_theta, stretch_z] < 0.2)
            ),
            5,
        )
        if len(stretch_theta) + len(stretch_z)
        else None,
        flipped_quad_share=round(float(flipped), 5),
        empty_interior_rows=empty_interior,
    )


def _pieces(output, k):
    for path in sorted((output / "pieces" / f"turn_{k}").glob("rows_*.npz")):
        a, b = map(int, path.name.split("_")[1].split("-"))
        yield path, a, b


def _merge_rows(pieces, lo, hi, columns, key):
    xyz = np.full((hi - lo, columns, 3), np.nan)
    occupied = np.zeros(hi - lo, bool)
    for path, a, b in pieces:
        first, last = max(lo, a), min(hi, b)
        if first >= last:
            continue
        src, dst = slice(first - a, last - a), slice(first - lo, last - lo)
        with np.load(path) as data:
            part = data[key][src]
            if key == "edges":
                occupied[dst] |= data["occupied"][src]
        np.copyto(xyz[dst], part, where=np.isfinite(part[..., :1]))
    return xyz, occupied


def _cut_slab(field, geometry, recipe, output, start, stop):
    """Use the same winning native flanks as stitching, including across mesh job boundaries."""
    nz = geometry["shape_zyx"][0]
    # One halo row for inter-row faces, one more for the legacy empty-row interpolation.
    lo, hi = max(0, start - 2), min(nz, stop + 2)
    w, h = cut_width(recipe["nth"]), recipe["h"]
    k0, k1 = recipe["turns"]
    order = range(k0, k1 + 1) if h == 1 else range(k1, k0 - 1, -1)
    pairs, grids, native = [], [], []
    previous = None
    for k in order:
        edges, occupied = _merge_rows(_pieces(output, k), lo, hi, 2 * w, "edges")
        # Include legacy interpolations in face checks; only occupied native rows can anchor a cut.
        _fill_seam_rows(np.isfinite(edges[..., 0]), edges, occupied)
        if previous is not None:
            tail, tail_native = previous
            both = tail_native & occupied & np.isfinite(edges[:, :w, 0]).any(axis=1)
            if both.any():
                pairs.append((k - h, k))
                grids.append(np.concatenate((tail, edges[:, :w]), axis=1))
                native.append(both)
        previous = edges[:, w:], occupied & np.isfinite(edges[:, w:, 0]).any(axis=1)
    if not pairs:
        return {}
    cache = max(64 << 20, chunk_cache_floor(field, geometry))
    with FieldSource(field, geometry, cache_bytes=cache) as source:
        z = source.origin[2] + np.arange(lo, hi) * source.spacing[2]
        centres = np.column_stack(_centre(recipe["umbilicus"], z))
        grids = np.stack(grids)
        added = recover_cuts(
            source,
            recipe,
            lo,
            centres,
            [_level(recipe, k) for _, k in pairs],
            grids,
            np.stack(native),
        )
    core = slice(start - lo, stop - lo)
    updates = {}
    for i, (left, right) in enumerate(pairs):
        for k, offset, base_col in ((left, 0, recipe["nth"] - w), (right, w, 0)):
            row, col = np.nonzero(added[i, core, offset : offset + w])
            if len(row):
                updates.setdefault(k, []).append(
                    (start + row, base_col + col, grids[i, start - lo + row, offset + col])
                )
    return updates


def stitch_turn(output, recipe, k, rows_origin, cut_updates=()):
    """Join the per-slab pieces of turn ``k`` into turns/turn_<k>/ (tifxyz)."""
    import tifffile

    output = Path(output)
    pieces = list(_pieces(output, k))
    if not pieces:
        return None
    r0, r1 = min(a for _, a, _ in pieces), max(b for _, _, b in pieces)
    nth = recipe["nth"]
    xyz, _ = _merge_rows(pieces, r0, r1, nth, "xyz")
    valid = np.isfinite(xyz[..., 0])
    seam_rows, interpolated = _fill_seam_rows(valid, xyz)
    recovered = np.zeros(valid.shape, bool)
    for rows, cols, points in cut_updates:
        indices = (rows - r0, cols)
        if np.isfinite(xyz[indices]).any():
            raise ValueError("cut repair would replace an existing XYZ")
        xyz[indices] = points
        recovered[indices] = True
    valid = np.isfinite(xyz[..., 0])
    qc = turn_qc(xyz, valid, recipe, rows_origin, recovered=recovered if cut_updates else None)
    scale = recipe["geometry"]["voxel_um"] / recipe["output_voxel_um"]
    out = np.where(valid[..., None], xyz * scale, -1.0).astype(np.float32)
    folder = output / "turns" / f"turn_{k}"
    folder.mkdir(parents=True, exist_ok=True)
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(folder / f"{axis}.tif", out[..., i], compression="zlib")
    tifffile.imwrite(folder / "cut_recovered.tif", recovered.astype(np.uint8), compression="zlib")
    if interpolated.any():
        tifffile.imwrite(
            folder / "interp_mask.tif", interpolated.astype(np.uint8), compression="zlib"
        )
    row_pitch = rows_origin[1] * scale
    col_pitch = (
        2 * np.pi * (qc["pre_recovery_radius_um_p50"] or 0) / recipe["output_voxel_um"] / nth
    )
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=f"spiral-turn-{k}",
        scale=[1 / col_pitch if col_pitch > 0 else 1.0, 1 / row_pitch],
        scale_convention="[column,row] grid cells per output voxel; columns at the pre-recovery median radius",
        coordinate_units=f"output voxels of {recipe['output_voxel_um']} um",
        invalid_xyz_sentinel=-1.0,
        turn=k,
        level_s=_level(recipe, k),
        h=recipe["h"],
        sheet_step=recipe["sheet_step"],
        grid=dict(
            rows=[r0, r1],
            rows_description="field Z node index (global), Z = origin_z + row * spacing_z",
            columns=nth,
            columns_description="theta about the umbilicus, column c at (c + 0.5) * 2pi / nth, "
            "from +X toward +Y",
        ),
        seam_rows_interpolated=[r0 + i for i in seam_rows],
        cut_recovered_nodes=int(recovered.sum()),
        slabs=len(pieces),
        qc=qc,
        physical_acceptance=False,
    )
    atomic_json(folder / "meta.json", meta)
    return dict(
        turn=k,
        rows=[r0, r1],
        files={
            n: file_sha(folder / n)
            for n in ("x.tif", "y.tif", "z.tif", "cut_recovered.tif", "meta.json")
        },
        qc=qc,
        seam_rows=len(seam_rows),
        cut_recovered_nodes=meta["cut_recovered_nodes"],
    )


def _pair_gap(output, recipe, k, um):
    """Radial gap turn k -> k+1 on shared grid nodes (micrometres); crossings = gap <= 0."""
    import tifffile

    a, b = (Path(output) / "turns" / f"turn_{j}" for j in (k, k + 1))
    if not (a.exists() and b.exists()):
        return None
    ma, mb = (json.loads((p / "meta.json").read_text())["grid"]["rows"] for p in (a, b))
    lo, hi = max(ma[0], mb[0]), min(ma[1], mb[1])
    if lo >= hi:
        return None
    scale = recipe["output_voxel_um"] / um  # output voxels -> world

    def radius(p, rows):
        x, y, z = (tifffile.imread(p / f"{n}.tif")[lo - rows[0] : hi - rows[0]] for n in "xyz")
        ok = x >= 0
        cx, cy = _centre(recipe["umbilicus"], z * scale)
        return np.hypot(x * scale - cx, y * scale - cy), ok

    ra, oa = radius(a, ma)
    rb, ob = radius(b, mb)
    both = oa & ob
    if not both.any():
        return None
    gap = (rb - ra)[both] * um
    # Signed: positive when W grows outward. A crossing is a node whose gap has the
    # opposite sign to the median gap (or is zero).
    sign = np.sign(np.median(gap)) or 1.0
    return dict(
        turns=[k, k + 1],
        nodes=int(both.sum()),
        gap_um_p10_p50_p90=np.percentile(gap, [10, 50, 90]).round(1).tolist(),
        crossing_share=round(float((gap * sign <= 0).mean()), 5),
    )


def extract_spiral(request, turns, output, *, workers=1, resume=False, keep_pieces=False):
    """Extract turns K0..K1 (inclusive) as one tifxyz per turn; see the module docstring."""
    if type(resume) is not bool or type(workers) is not int or workers < 1:
        raise ValueError("invalid spiral run settings")
    if not isinstance(request, dict) or not {"field", "geometry"} <= request.keys():
        raise ValueError("spiral recipe requires field and geometry")
    output = Path(output)
    if output.is_symlink():
        raise ValueError("spiral output cannot be a symlink")
    with FieldSource(request["field"], request["geometry"]) as source:
        recipe = spiral_recipe(request, source, list(turns))
        nz = source.shape[0]
        rows_origin = (float(source.origin[2]), float(source.spacing[2]))
        source.validate(hashes=True)
    recipe_path = output / "SPIRAL_RECIPE.json"
    if resume:
        if not recipe_path.exists() or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("resume requires the identical spiral recipe in the same output")
    else:
        output.mkdir(parents=False, exist_ok=False)
        atomic_json(recipe_path, recipe)
    (output / "SPIRAL.json").unlink(missing_ok=True)
    started = time.monotonic()
    jobs = _jobs(recipe, nz)
    field, geometry = request["field"], request["geometry"]
    k0, k1 = recipe["turns"]
    um = recipe["geometry"]["voxel_um"]

    def run_all(pool):
        def each(function, items):
            if pool is None:
                return [function(*item) for item in items]
            return [f.result() for f in [pool.submit(function, *item) for item in items]]

        results = each(run_job, [(field, geometry, recipe, job, output) for job in jobs])
        patches = {}
        if k0 < k1 and field.get("support_policy") != "stored":
            slabs = [
                (field, geometry, recipe, output, z, min(z + recipe["slab"], nz))
                for z in range(0, nz, recipe["slab"])
            ]
            for updates in each(_cut_slab, slabs):
                for k, parts in updates.items():
                    patches.setdefault(k, []).extend(parts)
        turns = [(output, recipe, k, rows_origin, patches.get(k, ())) for k in range(k0, k1 + 1)]
        stitched = [s for s in each(stitch_turn, turns) if s is not None]
        present = {s["turn"] for s in stitched}
        pairs = each(
            _pair_gap, [(output, recipe, k, um) for k in sorted(present) if k + 1 in present]
        )
        return results, stitched, pairs

    if workers == 1:
        results, stitched, pairs = run_all(None)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results, stitched, pairs = run_all(pool)
    if not keep_pieces:
        shutil.rmtree(output / "pieces", ignore_errors=True)
    shutil.rmtree(output / "work", ignore_errors=True)
    stats = [t for r in results for t in r["turns"].values()]
    # Multi-hit nodes: several isosurface sheets cross one (theta, z) node and the
    # rasteriser keeps one. Where their radial spread is large, the kept sheet is a
    # choice that small tolerance changes can flip; report it per turn.
    folds = ("nodes", "multi_hit_nodes", "multi_hit_sep_lt10um")
    folds += ("multi_hit_sep_10_80um", "multi_hit_sep_gt80um")
    for turn in stitched:
        parts = [r["turns"][str(turn["turn"])] for r in results if str(turn["turn"]) in r["turns"]]
        counts = {f: sum(p[f] for p in parts) for f in folds}
        total = max(counts["nodes"], 1)
        turn["multi_hit"] = dict(
            counts,
            share=round(counts["multi_hit_nodes"] / total, 4),
            sep_gt80um_share=round(counts["multi_hit_sep_gt80um"] / total, 4),
        )
    result = dict(
        status="SPIRAL_READY" if stitched else "EMPTY",
        version=VERSION,
        recipe_sha256=hashlib.sha256(_canonical(recipe).encode()).hexdigest(),
        turns_requested=recipe["turns"],
        turns_written=len(stitched),
        jobs=len(jobs),
        kept_area_mm2=round(sum(s["kept_area_mm2"] for s in stats), 3),
        dropped_components=sum(s["dropped_components"] for s in stats),
        dropped_area_mm2=round(sum(s["dropped_area_mm2"] for s in stats), 3),
        seam_rows_interpolated=sum(s["seam_rows"] for s in stitched),
        cut_recovered_nodes=sum(s["cut_recovered_nodes"] for s in stitched),
        per_turn=stitched,
        pairs=[p for p in pairs if p is not None],
        wall_s=round(time.monotonic() - started, 1),
        ignored_range_keys=sorted(set(request) & set(RANGE_ONLY_KEYS)),
        physical_acceptance=False,
    )
    atomic_json(output / "SPIRAL.json", result)
    return result
