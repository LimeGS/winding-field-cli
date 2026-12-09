"""Verified ``tifxyz`` patch anchors for ``correct-field`` and ``_spliced`` turns.

A verified papyrus patch carries 2D grid coordinates ``(row, col) -> XYZ`` in one
physical sheet. Two places in the spiral pipeline use them:

1. ``correct-field --verified-patches``: unwrap ``theta`` on each 4-connected grid
   component (rejecting any component whose grid holonomy is inconsistent), sample ``W``,
   and feed ``S = W/sheet_step - h*theta/2pi`` into ``field_correction.fit`` alongside
   (or instead of) AFV fibres, with per-sample weight ``patch_weight``.
2. ``extract-spiral --splice-patches``: evaluate each patch component against the
   extracted turns (matching ``k_base`` by 3D median distance, checking inter-turn gap),
   accept components meeting ``min_quad_fraction`` within ``max_distance_um``, rasterise
   accepted quads onto the turn grid, and write ``OUTPUT/turns_spliced/turn_<k>`` with
   100% patch geometry on covered nodes and a smooth cosine feathering collar into the
   base turn surface. ``OUTPUT/turns/`` is never modified.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from . import field_correction as fc
from .util import atomic_json, file_sha

SPLICE_DEFAULTS = dict(
    erosion_cells=1,
    max_distance_um=150.0,
    min_quad_fraction=0.90,
    blend_cells=16,
)
_BARY_EPS = 1e-9
_MAX_STEP_MULT = 8.0


def _wrap(angles):
    return (np.asarray(angles, dtype=np.float64) + math.pi) % math.tau - math.pi


def _is_tifxyz_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "meta.json").is_file()
        and all((path / f"{a}.tif").is_file() for a in "xyz")
    )


def discover_patches(paths):
    """Resolve explicit patch folders or parent directories into sorted ``Path`` objects.

    Each input directory may either be a single ``tifxyz`` directory (containing
    ``meta.json`` with ``format == "tifxyz"`` and ``x/y/z.tif``) or a parent directory of
    such patch directories. Duplicate patch ids or empty inputs raise ``ValueError``.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    roots = list(paths or ())
    if not roots:
        raise ValueError("no verified patch directory was supplied")
    found = []
    seen = {}
    for raw in roots:
        p = Path(raw)
        if not p.is_dir():
            raise ValueError(f"patch path is not a directory: {p}")
        if _is_tifxyz_dir(p):
            meta = json.loads((p / "meta.json").read_text())
            if meta.get("format") != "tifxyz":
                raise ValueError(f"{p} meta.json format is not 'tifxyz'")
            candidates = [p]
        else:
            candidates = []
            for child in sorted(p.iterdir()):
                if _is_tifxyz_dir(child):
                    meta = json.loads((child / "meta.json").read_text())
                    if meta.get("format") == "tifxyz":
                        candidates.append(child)
            if not candidates:
                raise ValueError(f"no tifxyz patch found in {p}")
        for patch_dir in candidates:
            if patch_dir.name in seen:
                raise ValueError(f"duplicate patch id {patch_dir.name!r}")
            seen[patch_dir.name] = patch_dir
            found.append(patch_dir)
    found.sort(key=lambda item: item.name)
    return found


def _parse_unit_um(meta, field_voxel_um, override_um):
    if override_um is not None:
        return fc._positive(override_um, "patch_voxel_um")
    for key in ("voxel_size_um", "voxel_um"):
        if meta.get(key) is not None:
            return fc._positive(meta[key], key)
    cu = str(meta.get("coordinate_units", ""))
    if cu.startswith("output voxels of ") and cu.endswith(" um"):
        return fc._positive(float(cu[len("output voxels of ") : -len(" um")]), "coordinate_units")
    return float(field_voxel_um)


def _parse_origin_um(meta, override_um):
    raw = override_um
    if raw is None:
        if "output_origin_xyz_um" in meta:
            raw = meta["output_origin_xyz_um"]
        else:
            raw = meta.get("origin_xyz_um", [0.0, 0.0, 0.0])
    return fc._vector(raw, "patch_origin_xyz_um")


def load_patch(
    folder,
    field_voxel_um,
    *,
    patch_voxel_um=None,
    patch_origin_xyz_um=None,
    erosion_cells=0,
):
    """Load one ``tifxyz`` patch into field world coordinates (``voxel_um`` units)."""
    import tifffile

    folder = Path(folder)
    if type(erosion_cells) is not int or erosion_cells < 0:
        raise ValueError("erosion_cells must be a non-negative integer")
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != "tifxyz":
        raise ValueError(f"{folder} is not a tifxyz directory")
    xyz = np.stack([tifffile.imread(folder / f"{a}.tif").astype(np.float64) for a in "xyz"], -1)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[0] < 2 or xyz.shape[1] < 2:
        raise ValueError(f"{folder} must have shape (H>=2, W>=2, 3)")
    valid = np.isfinite(xyz).all(-1)
    mask_tif = folder / "mask.tif"
    valid_png = folder / "valid-mask.png"
    if mask_tif.is_file():
        valid &= tifffile.imread(mask_tif) != 0
    elif valid_png.is_file():
        with Image.open(valid_png) as im:
            arr = np.asarray(im)
        if arr.ndim == 3:
            arr = arr[..., 0]
        valid &= arr != 0
    else:
        sentinel = float(meta.get("invalid_xyz_sentinel", -1.0))
        valid &= ~((xyz == sentinel).all(-1)) & (xyz >= 0).all(-1)

    unit_um = _parse_unit_um(meta, field_voxel_um, patch_voxel_um)
    origin_um = _parse_origin_um(meta, patch_origin_xyz_um)
    world = np.full(xyz.shape, np.nan, dtype=np.float64)
    if valid.any():
        world[valid] = (xyz[valid] * unit_um + origin_um) / float(field_voxel_um)
    if erosion_cells > 0:
        valid = ndimage.binary_erosion(valid, iterations=erosion_cells, border_value=0)
        world[~valid] = np.nan
    tracked = ("meta.json", "x.tif", "y.tif", "z.tif", "mask.tif", "valid-mask.png")
    files = {n: file_sha(folder / n) for n in tracked if (folder / n).is_file()}
    return dict(
        id=folder.name,
        world_xyz=world,
        valid=valid,
        meta=meta,
        unit_um=float(unit_um),
        origin_um=origin_um.tolist(),
        files=files,
        shape=list(valid.shape),
    )


def load_patches(
    paths,
    field_voxel_um,
    *,
    patch_voxel_um=None,
    patch_origin_xyz_um=None,
    erosion_cells=0,
):
    """Discover and load every verified ``tifxyz`` patch from ``paths``."""
    folders = discover_patches(paths)
    return [
        load_patch(
            folder,
            field_voxel_um,
            patch_voxel_um=patch_voxel_um,
            patch_origin_xyz_um=patch_origin_xyz_um,
            erosion_cells=erosion_cells,
        )
        for folder in folders
    ]


def patches_identity(patches):
    """Deterministic identity list (no filesystem paths)."""
    return [
        dict(
            id=p["id"],
            shape=p["shape"],
            unit_um=p["unit_um"],
            origin_um=p["origin_um"],
            files=p["files"],
        )
        for p in patches
    ]


def _unwrap_components(n_verts, theta_raw, edge_u, edge_v):
    """BFS unwrap ``theta_raw`` per connected component and verify holonomy on non-tree edges.

    Returns ``(theta_unwrapped, component_id, valid_component_mask, holonomy_dropped)``.
    """
    theta_out = np.full(n_verts, np.nan, dtype=np.float64)
    if not len(edge_u):
        comp = np.arange(n_verts, dtype=np.int64)
        return theta_out, comp, np.zeros(n_verts, bool), 0
    graph = coo_matrix(
        (
            np.ones(2 * len(edge_u), dtype=np.int8),
            (np.r_[edge_u, edge_v], np.r_[edge_v, edge_u]),
        ),
        shape=(n_verts, n_verts),
    ).tocsr()
    n_comp, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=n_comp)
    edge_comp = labels[edge_u]
    # Group undirected edges by component once to check holonomy without scanning everything.
    edge_order = np.argsort(edge_comp, kind="stable")
    ec_sorted = edge_comp[edge_order]
    eu_sorted = edge_u[edge_order]
    ev_sorted = edge_v[edge_order]
    comp_splits = np.searchsorted(ec_sorted, np.arange(n_comp + 1))

    # Vertex membership per component.
    v_order = np.argsort(labels, kind="stable")
    v_splits = np.searchsorted(labels[v_order], np.arange(n_comp + 1))

    valid_comp = np.zeros(n_comp, bool)
    dropped_holonomy = 0
    for cid in range(n_comp):
        if sizes[cid] < 2:
            continue
        root = int(v_order[v_splits[cid]])
        order, pred = breadth_first_order(graph, root, directed=False)
        loc = np.empty(n_verts, dtype=np.int64)
        loc[order] = np.arange(len(order), dtype=np.int64)
        p_loc = np.zeros(len(order), dtype=np.int64)
        p_loc[1:] = loc[pred[order[1:]]]
        step = np.zeros(len(order), dtype=np.float64)
        step[1:] = _wrap(theta_raw[order[1:]] - theta_raw[order[p_loc[1:]]])
        theta_loc = step.copy()
        up = p_loc.copy()
        while not (up == 0).all():
            theta_loc += theta_loc[up]
            up = up[up]
        ea, eb = int(comp_splits[cid]), int(comp_splits[cid + 1])
        eu_c, ev_c = eu_sorted[ea:eb], ev_sorted[ea:eb]
        diff = theta_loc[loc[ev_c]] - theta_loc[loc[eu_c]]
        expected = _wrap(theta_raw[ev_c] - theta_raw[eu_c])
        if np.any(np.abs(diff - expected) > 1e-6):
            dropped_holonomy += 1
            continue
        theta_out[order] = theta_raw[root] + theta_loc
        valid_comp[cid] = True
    return theta_out, labels, valid_comp, dropped_holonomy


def patch_samples_for_correction(
    patches,
    *,
    source,
    umbilicus,
    h,
    sheet_step,
    step_um,
    r_min_um,
    piece_start=0,
    chain_start=-1,
):
    """Collect field-correction ``Samples`` from verified ``tifxyz`` patches.

    Each 4-connected, holonomy-consistent patch component becomes one ``piece`` with
    deterministic stride subsampling (~``step_um`` apart) and a negative ``chain`` id.
    """
    um = float(source.voxel_um)
    step = float(step_um) / um
    r_min = float(r_min_um) / um
    origin = np.asarray(source.origin, float)
    high = origin + (np.asarray(source.shape[::-1], float) - 1) * np.asarray(source.spacing, float)
    max_dtheta = fc.MAX_TURN * math.tau

    all_points, all_s, all_piece, all_chain = [], [], [], []
    piece_id = int(piece_start)
    chain_id = int(chain_start)
    counts = dict(
        patches=len(patches),
        valid_nodes=0,
        out_of_box=0,
        below_r_min=0,
        unsupported=0,
        components=0,
        dropped_holonomy=0,
        pieces=0,
        samples=0,
    )

    for patch in patches:
        world = patch["world_xyz"]
        valid = patch["valid"]
        rr, cc = np.nonzero(valid)
        counts["valid_nodes"] += len(rr)
        if len(rr) < 2:
            continue
        pts = world[rr, cc]
        in_box = np.all((pts >= origin) & (pts <= high), axis=1)
        counts["out_of_box"] += int((~in_box).sum())
        w = np.zeros(len(pts), dtype=np.float64)
        ok = np.zeros(len(pts), bool)
        if in_box.any():
            w[in_box], ok[in_box], _ = fc.sample_field(source, pts[in_box])
        counts["unsupported"] += int((in_box & ~ok).sum())
        theta_raw, r, _ = fc.theta_radius(pts, umbilicus)
        far = r >= r_min
        counts["below_r_min"] += int((in_box & ok & ~far).sum())
        keep = in_box & ok & far & np.isfinite(w)
        n_kept = int(keep.sum())
        if n_kept < 2:
            continue
        kr, kc = rr[keep], cc[keep]
        kpts = pts[keep]
        kw = w[keep]
        ktheta = theta_raw[keep]

        idx_grid = -np.ones(valid.shape, dtype=np.int64)
        idx_grid[kr, kc] = np.arange(n_kept, dtype=np.int64)
        h_mask = (idx_grid[:, :-1] >= 0) & (idx_grid[:, 1:] >= 0)
        v_mask = (idx_grid[:-1, :] >= 0) & (idx_grid[1:, :] >= 0)
        eu = np.r_[idx_grid[:, :-1][h_mask], idx_grid[:-1, :][v_mask]]
        ev = np.r_[idx_grid[:, 1:][h_mask], idx_grid[1:, :][v_mask]]
        if not len(eu):
            continue
        dists = np.linalg.norm(kpts[ev] - kpts[eu], axis=1)
        positive = dists > 0
        med_step = float(np.median(dists[positive])) if positive.any() else 0.0
        dtheta = np.abs(_wrap(ktheta[ev] - ktheta[eu]))
        edge_ok = dtheta <= max_dtheta
        if med_step > 0:
            edge_ok &= dists <= _MAX_STEP_MULT * med_step
        eu, ev = eu[edge_ok], ev[edge_ok]
        if not len(eu):
            continue

        theta_u, labels, valid_comp, dropped = _unwrap_components(n_kept, ktheta, eu, ev)
        counts["dropped_holonomy"] += dropped
        stride = max(1, int(round(float(step_um) / max(med_step * um, 1e-9))))
        for cid in np.flatnonzero(valid_comp):
            counts["components"] += 1
            mask_c = labels == cid
            sel = mask_c & ((kr % stride == 0) & (kc % stride == 0))
            if int(sel.sum()) < 2:
                sel = mask_c
            if int(sel.sum()) < 2:
                continue
            pts_c = kpts[sel]
            s_c = kw[sel] / float(sheet_step) - int(h) * theta_u[sel] / math.tau
            n_sel = len(s_c)
            all_points.append(pts_c)
            all_s.append(s_c)
            all_piece.append(np.full(n_sel, piece_id, dtype=np.int64))
            all_chain.append(np.full(n_sel, chain_id, dtype=np.int64))
            piece_id += 1
            chain_id -= 1
            counts["pieces"] += 1
            counts["samples"] += n_sel

    if not all_points:
        empty_i = np.empty(0, dtype=np.int64)
        samples = fc.Samples(
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            empty_i,
            empty_i,
            step,
            counts,
        )
    else:
        samples = fc.Samples(
            np.concatenate(all_points, axis=0),
            np.concatenate(all_s),
            np.concatenate(all_piece),
            np.concatenate(all_chain),
            step,
            counts,
        )
    return samples, counts


def patch_satisfaction(samples, values, *, consistent_span=0.5):
    """Per-piece span and RMS of ``values`` (S per patch sample)."""
    if not len(samples.s):
        return dict(pieces=0, samples=0)
    starts = np.flatnonzero(np.r_[True, samples.piece[1:] != samples.piece[:-1]])
    ends = np.r_[starts[1:], len(samples.piece)]
    span = np.maximum.reduceat(values, starts) - np.minimum.reduceat(values, starts)
    rms = np.array(
        [
            float(np.sqrt(np.mean((values[a:b] - values[a:b].mean()) ** 2)))
            for a, b in zip(starts, ends)
        ]
    )
    return dict(
        pieces=int(len(starts)),
        samples=int(len(values)),
        span_median=float(np.median(span)),
        span_p90=float(np.percentile(span, 90)),
        rms_median=float(np.median(rms)),
        consistent_piece_share=float(np.mean(span <= consistent_span)),
    )


def _interp_turn(turn_xyz, turn_valid, r0, q_c, u_c):
    """Bilinearly interpolate a turn grid (nrow, nth, 3) at (q_c, u_c) centroids."""
    nrow, nth = turn_valid.shape
    row = q_c - r0
    ir = np.floor(row).astype(np.int64)
    ic = np.floor(u_c).astype(np.int64)
    in_bounds = (ir >= 0) & (ir < nrow - 1) & (ic >= 0) & (ic < nth - 1)
    pts = np.full((len(q_c), 3), np.nan, dtype=np.float64)
    ok = np.zeros(len(q_c), bool)
    idx = np.flatnonzero(in_bounds)
    if not len(idx):
        return pts, ok
    r_i, c_i = ir[idx], ic[idx]
    four = (
        turn_valid[r_i, c_i]
        & turn_valid[r_i, c_i + 1]
        & turn_valid[r_i + 1, c_i]
        & turn_valid[r_i + 1, c_i + 1]
    )
    idx, r_i, c_i = idx[four], r_i[four], c_i[four]
    if not len(idx):
        return pts, ok
    dr = (row[idx] - r_i)[:, None]
    dc = (u_c[idx] - c_i)[:, None]
    tl = turn_xyz[r_i, c_i]
    tr = turn_xyz[r_i, c_i + 1]
    bl = turn_xyz[r_i + 1, c_i]
    br = turn_xyz[r_i + 1, c_i + 1]
    pts[idx] = (tl + (tr - tl) * dc) * (1.0 - dr) + (bl + (br - bl) * dc) * dr
    ok[idx] = True
    return pts, ok


def _rasterise_patch_triangles(u_tri, q_tri, p_tri, r0, nrow, nth, base_xyz, base_valid):
    """Rasterise accepted 3D triangles onto a turn's (nrow, nth) grid via barycentric coords."""
    if not len(u_tri):
        return np.zeros((nrow, nth), bool), np.full((nrow, nth, 3), np.nan, dtype=np.float64)
    no_wrap = (u_tri.max(1) - u_tri.min(1)) <= nth / 2
    if not no_wrap.any():
        return np.zeros((nrow, nth), bool), np.full((nrow, nth, 3), np.nan, dtype=np.float64)
    U, Q, P = u_tri[no_wrap], q_tri[no_wrap], p_tri[no_wrap]
    c0 = np.maximum(np.ceil(U.min(1) - _BARY_EPS).astype(np.int64), 0)
    c1 = np.minimum(np.floor(U.max(1) + _BARY_EPS).astype(np.int64), nth - 1)
    q0 = np.maximum(np.ceil(Q.min(1) - _BARY_EPS).astype(np.int64), r0)
    q1 = np.minimum(np.floor(Q.max(1) + _BARY_EPS).astype(np.int64), r0 + nrow - 1)
    nc = np.maximum(c1 - c0 + 1, 0)
    nq = np.maximum(q1 - q0 + 1, 0)
    count = nc * nq
    tri = np.repeat(np.arange(len(U)), count)
    if not len(tri):
        return np.zeros((nrow, nth), bool), np.full((nrow, nth, 3), np.nan, dtype=np.float64)
    offset = np.arange(len(tri)) - np.repeat(np.cumsum(count) - count, count)
    cc = c0[tri] + offset % nc[tri]
    qq = q0[tri] + offset // nc[tri]
    ua, ub, uc = U[tri, 0], U[tri, 1], U[tri, 2]
    qa, qb, qc = Q[tri, 0], Q[tri, 1], Q[tri, 2]
    det = (qb - qc) * (ua - uc) + (uc - ub) * (qa - qc)
    ok = np.abs(det) > 1e-12
    det = np.where(ok, det, 1.0)
    l1 = ((qb - qc) * (cc - uc) + (uc - ub) * (qq - qc)) / det
    l2 = ((qc - qa) * (cc - uc) + (ua - uc) * (qq - qc)) / det
    l3 = 1.0 - l1 - l2
    inside = ok & (l1 >= -_BARY_EPS) & (l2 >= -_BARY_EPS) & (l3 >= -_BARY_EPS)
    if not inside.any():
        return np.zeros((nrow, nth), bool), np.full((nrow, nth, 3), np.nan, dtype=np.float64)
    tri, cc, qq = tri[inside], cc[inside], qq[inside]
    l1, l2, l3 = l1[inside], l2[inside], l3[inside]
    hit_xyz = l1[:, None] * P[tri, 0] + l2[:, None] * P[tri, 1] + l3[:, None] * P[tri, 2]
    node = (qq - r0) * nth + cc
    base_flat = base_xyz.reshape(-1, 3)
    valid_flat = base_valid.ravel()
    dist = np.where(
        valid_flat[node],
        np.linalg.norm(hit_xyz - np.where(valid_flat[node, None], base_flat[node], 0.0), axis=1),
        0.0,
    )
    order = np.lexsort((tri, dist, node))
    first = order[np.r_[True, node[order][1:] != node[order][:-1]]]
    out_xyz = np.full((nrow * nth, 3), np.nan, dtype=np.float64)
    on_patch = np.zeros(nrow * nth, bool)
    out_xyz[node[first]] = hit_xyz[first]
    on_patch[node[first]] = True
    return on_patch.reshape(nrow, nth), out_xyz.reshape(nrow, nth, 3)


def _apply_grid_layout(grid, meta):
    """Apply (or undo — it is its own inverse) ``meta['grid_orientation']`` if present."""
    if not meta.get("grid_orientation"):
        return grid
    from .spiral_orientation import GridLayout

    return GridLayout.from_metadata(meta).apply(grid)


def splice_turns(
    output,
    recipe,
    patches,
    *,
    max_distance_um=SPLICE_DEFAULTS["max_distance_um"],
    min_quad_fraction=SPLICE_DEFAULTS["min_quad_fraction"],
    blend_cells=SPLICE_DEFAULTS["blend_cells"],
    turns_subdir="turns",
    spliced_subdir="turns_spliced",
):
    """Snap satisfied verified patches onto extracted turn grids; write ``turns_spliced/``."""
    import tifffile

    from .spiral_grid import _orient_outward, _write_deterministic_npz, _write_tiled_tiff
    from .spiral_sheets import grid_mesh

    output = Path(output)
    um = float(recipe["geometry"]["voxel_um"])
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)
    z_origin = float(recipe["geometry"]["origin_xyz"][2])
    dz = float(recipe["geometry"]["spacing_xyz"][2])
    nth = int(recipe["nth"])
    h = int(recipe["h"])
    umbilicus = recipe["umbilicus"]

    turns_data = {}
    for k in range(recipe["turns"][0], recipe["turns"][1] + 1):
        folder = output / turns_subdir / f"turn_{k}"
        if not (folder / "meta.json").is_file():
            continue
        meta = json.loads((folder / "meta.json").read_text())
        xyz = np.stack([tifffile.imread(folder / f"{a}.tif").astype(np.float64) for a in "xyz"], -1)
        mask_path = folder / "mask.tif"
        if mask_path.is_file():
            valid = tifffile.imread(mask_path) != 0
        else:
            sentinel = float(meta.get("invalid_xyz_sentinel", -1.0))
            valid = ~((xyz == sentinel).all(-1)) & np.isfinite(xyz).all(-1) & (xyz >= 0).all(-1)
        xyz = _apply_grid_layout(xyz, meta)
        valid = _apply_grid_layout(valid, meta)
        world = np.full(xyz.shape, np.nan, dtype=np.float64)
        world[valid] = (xyz[valid] * out_um + origin_um) / um
        turns_data[k] = dict(
            folder=folder,
            meta=meta,
            r0=int(meta["grid"]["rows"][0]),
            nrow=int(xyz.shape[0]),
            raw_tif=xyz,
            world=world,
            valid=valid,
        )

    written_turns = sorted(turns_data)
    accepted_u = {k: [] for k in written_turns}
    accepted_q = {k: [] for k in written_turns}
    accepted_p = {k: [] for k in written_turns}
    patch_reports = []

    for patch in patches:
        world = patch["world_xyz"]
        valid = patch["valid"]
        q_mask = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
        if not q_mask.any():
            patch_reports.append(
                dict(id=patch["id"], status="EMPTY", accepted_components=0, components=[])
            )
            continue
        qr, qc = np.nonzero(q_mask)
        # Vertices belonging to at least one valid quad.
        v_used = np.zeros(valid.shape, bool)
        for dr in (0, 1):
            for dc in (0, 1):
                v_used[qr + dr, qc + dc] = True
        vr, vc = np.nonzero(v_used)
        v_pts = world[vr, vc]
        v_idx = -np.ones(valid.shape, dtype=np.int64)
        v_idx[vr, vc] = np.arange(len(vr), dtype=np.int64)
        a = v_idx[qr, qc]
        b = v_idx[qr, qc + 1]
        c = v_idx[qr + 1, qc]
        d = v_idx[qr + 1, qc + 1]
        eu = np.r_[a, c, a, b]
        ev = np.r_[b, d, c, d]
        theta_raw, _, _ = fc.theta_radius(v_pts, umbilicus)
        dtheta = np.abs(_wrap(theta_raw[ev] - theta_raw[eu]))
        ok_edge = dtheta <= math.pi * 0.99
        theta_u, v_labels, valid_comp, dropped_hol = _unwrap_components(
            len(v_pts), theta_raw, eu[ok_edge], ev[ok_edge]
        )

        # Keep quads whose 4 corners all belong to the same valid holonomy-clean component.
        comp_a = v_labels[a]
        q_ok = (
            valid_comp[comp_a]
            & (v_labels[b] == comp_a)
            & (v_labels[c] == comp_a)
            & (v_labels[d] == comp_a)
        )
        comp_reports = []
        accepted_here = 0
        for cid in np.unique(comp_a[q_ok]).tolist():
            sel_q = np.flatnonzero(q_ok & (comp_a == cid))
            qa, qb, qc_idx, qd = a[sel_q], b[sel_q], c[sel_q], d[sel_q]
            q_corners_idx = np.stack([qa, qb, qd, qc_idx], axis=1)  # CCW quad corners: a, b, d, c
            theta_q = theta_u[q_corners_idx]
            pts_q = v_pts[q_corners_idx]
            center_theta = theta_q.mean(axis=1)
            center_xyz = pts_q.mean(axis=1)
            m_q = np.floor(center_theta / math.tau).astype(np.int64)
            q_z = (pts_q[..., 2] - z_origin) / dz
            q_c = (center_xyz[:, 2] - z_origin) / dz
            u_c = (center_theta - m_q * math.tau) / math.tau * nth - 0.5

            best = None
            unique_m = np.unique(m_q)
            candidates = sorted({k - h * int(m) for k in written_turns for m in unique_m})
            for k_base in candidates:
                k_target = k_base + h * m_q
                dists = []
                sat = 0
                ov = 0
                for k_t in np.unique(k_target).tolist():
                    td = turns_data.get(k_t)
                    if td is None:
                        continue
                    idx_k = np.flatnonzero(k_target == k_t)
                    t_pts, t_ok = _interp_turn(
                        td["world"], td["valid"], td["r0"], q_c[idx_k], u_c[idx_k]
                    )
                    if not t_ok.any():
                        continue
                    sub = idx_k[t_ok]
                    d_um = np.linalg.norm(center_xyz[sub] - t_pts[t_ok], axis=1) * um
                    gap_um = np.full(len(sub), math.inf, dtype=np.float64)
                    for adj in (k_t - 1, k_t + 1):
                        adj_d = turns_data.get(adj)
                        if adj_d is None:
                            continue
                        a_pts, a_ok = _interp_turn(
                            adj_d["world"], adj_d["valid"], adj_d["r0"], q_c[sub], u_c[sub]
                        )
                        if a_ok.any():
                            g = np.linalg.norm(t_pts[t_ok][a_ok] - a_pts[a_ok], axis=1) * um
                            gap_um[a_ok] = np.minimum(gap_um[a_ok], g)
                    within = (d_um <= max_distance_um) & (
                        np.isinf(gap_um) | (d_um < 0.495 * gap_um)
                    )
                    dists.append(d_um)
                    ov += len(sub)
                    sat += int(within.sum())
                if ov == 0:
                    continue
                med = float(np.median(np.concatenate(dists)))
                rank = (med, -ov, k_base)
                if best is None or rank < best[0]:
                    best = (rank, k_base, ov, sat, med)

            if best is None:
                comp_reports.append(
                    dict(component=int(cid), quads=int(len(sel_q)), overlapping=0, accepted=False)
                )
                continue
            _, k_base, ov, sat, med = best
            frac = sat / ov
            accepted = frac >= min_quad_fraction
            comp_reports.append(
                dict(
                    component=int(cid),
                    quads=int(len(sel_q)),
                    k_base=int(k_base),
                    overlapping=int(ov),
                    satisfied=int(sat),
                    satisfied_fraction=round(frac, 4),
                    median_distance_um=round(med, 2),
                    accepted=bool(accepted),
                )
            )
            if not accepted:
                continue
            accepted_here += 1
            # Triangulate quads along their shorter 3D diagonal (corners 0=tl,1=tr,2=br,3=bl).
            diag_13 = np.linalg.norm(pts_q[:, 1] - pts_q[:, 3], axis=1)
            diag_02 = np.linalg.norm(pts_q[:, 0] - pts_q[:, 2], axis=1)
            use_13 = diag_13 <= diag_02
            tri1 = np.where(use_13[:, None], [[0, 1, 3]], [[0, 1, 2]])
            tri2 = np.where(use_13[:, None], [[1, 2, 3]], [[0, 2, 3]])
            tri_idx = np.concatenate([tri1, tri2], axis=0)
            q_rep = np.r_[np.arange(len(sel_q)), np.arange(len(sel_q))]
            k_tri = k_base + h * m_q[q_rep]
            theta_local = theta_q - m_q[:, None] * math.tau
            u_tri = (theta_local[q_rep[:, None], tri_idx] / math.tau) * nth - 0.5
            q_tri = q_z[q_rep[:, None], tri_idx]
            p_tri = pts_q[q_rep[:, None], tri_idx]

            # Emit triangles onto target turn and any wrapped seam turn when straddling theta = 0.
            for k_t in np.unique(k_tri).tolist():
                sel_k = k_tri == k_t
                if k_t in accepted_u:
                    accepted_u[k_t].append(u_tri[sel_k])
                    accepted_q[k_t].append(q_tri[sel_k])
                    accepted_p[k_t].append(p_tri[sel_k])
                cross_lo = sel_k & (u_tri.min(1) < 0.0)
                if cross_lo.any() and (k_t - h) in accepted_u:
                    accepted_u[k_t - h].append(u_tri[cross_lo] + nth)
                    accepted_q[k_t - h].append(q_tri[cross_lo])
                    accepted_p[k_t - h].append(p_tri[cross_lo])
                cross_hi = sel_k & (u_tri.max(1) > nth - 1)
                if cross_hi.any() and (k_t + h) in accepted_u:
                    accepted_u[k_t + h].append(u_tri[cross_hi] - nth)
                    accepted_q[k_t + h].append(q_tri[cross_hi])
                    accepted_p[k_t + h].append(p_tri[cross_hi])

        patch_reports.append(
            dict(
                id=patch["id"],
                status="SPLICED" if accepted_here else "REJECTED",
                dropped_holonomy=dropped_hol,
                accepted_components=accepted_here,
                components=comp_reports,
            )
        )

    spliced_root = output / spliced_subdir
    spliced_root.mkdir(parents=True, exist_ok=True)
    turn_summaries = []
    for k in written_turns:
        td = turns_data[k]
        base_world, base_valid, r0, nrow = td["world"], td["valid"], td["r0"], td["nrow"]
        meta = dict(td["meta"])
        u_list = accepted_u[k]
        if u_list:
            on_patch, patch_world = _rasterise_patch_triangles(
                np.concatenate(u_list, axis=0),
                np.concatenate(accepted_q[k], axis=0),
                np.concatenate(accepted_p[k], axis=0),
                r0,
                nrow,
                nth,
                base_world,
                base_valid,
            )
        else:
            on_patch = np.zeros((nrow, nth), bool)
            patch_world = np.full((nrow, nth, 3), np.nan, dtype=np.float64)

        spliced_world = base_world.copy()
        spliced_world[on_patch] = patch_world[on_patch]
        collar = np.zeros((nrow, nth), bool)
        splice_mask = np.where(on_patch, 255, 0).astype(np.uint8)
        anchor = on_patch & base_valid
        if anchor.any() and blend_cells > 0:
            dist, nearest = ndimage.distance_transform_edt(~anchor, return_indices=True)
            collar = (~on_patch) & base_valid & (dist < blend_cells)
            w_blend = 0.5 * (1.0 + np.cos(np.pi * dist[collar] / float(blend_cells)))
            delta = patch_world - base_world
            spliced_world[collar] = (
                base_world[collar]
                + w_blend[:, None] * delta[nearest[0][collar], nearest[1][collar]]
            )
            splice_mask[collar] = np.clip(np.rint(254.0 * w_blend), 1, 254).astype(np.uint8)

        out_dir = spliced_root / f"turn_{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if on_patch.any():
            verts_s, faces_s, _ = grid_mesh(spliced_world)
            faces_s = _orient_outward(verts_s, faces_s, umbilicus).astype(np.int32)
            _write_deterministic_npz(
                out_dir / "surface.npz",
                dict(vertices_xyz=verts_s, faces=faces_s),
                compressed=True,
            )
        else:
            shutil.copy2(td["folder"] / "surface.npz", out_dir / "surface.npz")
            with np.load(out_dir / "surface.npz") as z:
                verts_s, faces_s = z["vertices_xyz"], z["faces"]

        spliced_valid = np.isfinite(spliced_world[..., 0])
        out_xyz = (spliced_world * um - origin_um) / out_um
        changed = on_patch | collar
        out_xyz = np.where(changed[..., None], out_xyz, td["raw_tif"])
        sentinel = float(meta.get("invalid_xyz_sentinel", -1.0))
        out_tif = np.where(spliced_valid[..., None], out_xyz, sentinel).astype(np.float32)

        # Match the base turn's GridLayout (if any).
        out_tif = _apply_grid_layout(out_tif, meta)
        spliced_valid_tif = _apply_grid_layout(spliced_valid, meta)
        splice_mask_tif = _apply_grid_layout(splice_mask, meta)
        for i, axis in enumerate("xyz"):
            _write_tiled_tiff(out_dir / f"{axis}.tif", out_tif[..., i], fill=sentinel)
        _write_tiled_tiff(
            out_dir / "mask.tif", np.where(spliced_valid_tif, 255, 0).astype(np.uint8), fill=0
        )
        _write_tiled_tiff(out_dir / "splice_mask.tif", splice_mask_tif, fill=0)
        if spliced_valid_tif.any():
            pts_out = out_tif[spliced_valid_tif]
            bbox = [[float(v) for v in pts_out.min(0)], [float(v) for v in pts_out.max(0)]]
        else:
            bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        meta["uuid"] = f"{meta.get('uuid', f'spiral-turn-{k}')}_spliced"
        meta["bbox"] = bbox
        meta["surface_3d"] = dict(vertices=int(len(verts_s)), faces=int(len(faces_s)))
        meta["splice"] = dict(
            spliced_nodes=int(on_patch.sum()),
            blended_nodes=int(collar.sum()),
            max_distance_um=float(max_distance_um),
            min_quad_fraction=float(min_quad_fraction),
            blend_cells=int(blend_cells),
        )
        atomic_json(out_dir / "meta.json", meta)
        turn_summaries.append(
            dict(
                turn=int(k),
                spliced_nodes=int(on_patch.sum()),
                blended_nodes=int(collar.sum()),
            )
        )

    return dict(
        patches=patch_reports,
        spliced_nodes_total=sum(t["spliced_nodes"] for t in turn_summaries),
        blended_nodes_total=sum(t["blended_nodes"] for t in turn_summaries),
        turns=turn_summaries,
    )
