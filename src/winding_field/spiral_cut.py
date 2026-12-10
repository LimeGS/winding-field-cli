"""Recover missing native columns at the positive-X cut between two spiral turns."""

import numpy as np
from skimage.measure import find_contours


SEAM_HALF_WIDTH_CELLS = 1.5


def centre_xy(umbilicus, z):
    cp = np.asarray(umbilicus, float)
    return np.interp(z, cp[:, 2], cp[:, 0]), np.interp(z, cp[:, 2], cp[:, 1])


def seam_band_y(y, z, umbilicus, spacing):
    """Boolean mask of Y-positions inside the Z-swept theta=0 seam half-band."""
    _, dy, dz = spacing
    _, cy_lo = centre_xy(umbilicus, z - 0.5 * dz)
    _, cy_mid = centre_xy(umbilicus, z)
    _, cy_hi = centre_xy(umbilicus, z + 0.5 * dz)
    lo = np.minimum(cy_lo, np.minimum(cy_mid, cy_hi)) - SEAM_HALF_WIDTH_CELLS * dy
    hi = np.maximum(cy_lo, np.maximum(cy_mid, cy_hi)) + SEAM_HALF_WIDTH_CELLS * dy
    return (y > lo) & (y < hi)


def seam_mask(x, y, z, umbilicus, spacing):
    """Inadmissible field nodes: Z-swept positive-X theta=0 seam plus umbilicus core."""
    dx, dy, dz = spacing
    cx_lo, _ = centre_xy(umbilicus, z - 0.5 * dz)
    cx, cy = centre_xy(umbilicus, z)
    cx_hi, _ = centre_xy(umbilicus, z + 0.5 * dz)
    min_cx = np.minimum(cx_lo, np.minimum(cx, cx_hi))
    sy = seam_band_y(y, z, umbilicus, spacing)
    sx = x > min_cx
    r_core = SEAM_HALF_WIDTH_CELLS * max(dx, dy)
    dx_v = x - cx
    dy_v = y - cy
    cx_in = np.abs(dx_v) < r_core
    cy_in = np.abs(dy_v) < r_core
    shape = np.broadcast_shapes(x.shape, y.shape, z.shape)
    has_seam = bool(sy.any() and sx.any())
    has_core = bool(cx_in.any() and cy_in.any())
    if not has_seam and not has_core:
        return np.zeros(shape, dtype=bool)
    out = np.broadcast_to(sy & sx, shape).copy() if has_seam else np.zeros(shape, dtype=bool)
    if has_core:
        if (
            dx_v.ndim == 3
            and dy_v.ndim == 3
            and dx_v.shape[0] == shape[0]
            and dy_v.shape[0] == shape[0]
            and dx_v.shape[1] == 1
            and dy_v.shape[2] == 1
        ):
            ix = np.flatnonzero(cx_in.any(axis=0).ravel())
            iy = np.flatnonzero(cy_in.any(axis=0).ravel())
            out[:, iy[:, None], ix[None, :]] |= np.hypot(dx_v[:, :, ix], dy_v[:, iy, :]) < r_core
        else:
            out |= np.hypot(dx_v, dy_v) < r_core
    return out


def cut_width(nth):
    # The pilot used 24 columns per flank at 6400 columns/turn. Stay in positive X.
    return min(nth // 4, max(24, (24 * nth + 6399) // 6400))


def _axis_candidates(w, observed, x, y, centre, max_angle, levels):
    """The signed chart omits the cell straddling the axis; rule out a hidden competing root."""
    c = np.searchsorted(x, centre[0], side="right")
    if c == 0 or c == len(x):
        return np.zeros(len(levels), bool)
    reach = (x[c] - centre[0]) * np.tan(max_angle)
    ok = observed[:, c - 1 : c + 1].all(axis=1)
    cells = ok[:-1] & ok[1:] & (y[:-1] <= centre[1] + reach) & (y[1:] >= centre[1] - reach)
    strip = w[:, c - 1 : c + 1]
    bounds = np.concatenate((strip[:-1][cells], strip[1:][cells]), axis=1)
    # Every possible signed angular contribution lies in [-0.5, 0.5], even at the singularity.
    return (
        (bounds.min(1) - 0.5 <= levels[:, None]) & (levels[:, None] <= bounds.max(1) + 0.5)
    ).any(1)


def _recover_row(original, angles, surface, valid, level, centre, xy0, spacing, z, tolerance):
    """One continuous, unambiguous contour must match four native nodes on each flank."""
    mid = len(angles) // 2
    known = np.isfinite(original).all(axis=1)
    left, right = np.flatnonzero(known[:mid]), mid + np.flatnonzero(known[mid:])
    if not len(left) or not len(right):
        return None
    a, b = left[-1], right[0]
    if b == a + 1 or a < 3 or b + 4 > len(angles):
        return None
    flank = np.r_[a - 3 : a + 1, b : b + 4]
    if not known[flank].all():
        return None
    target = angles[a - 3 : b + 4]
    # Marching squares can omit an exact-level contact or plateau with no sign change.
    iy, ix = np.nonzero(valid & (surface == level))
    if len(ix):
        dx = xy0[0] + (ix + 1) * spacing[0] - centre[0]
        dy = xy0[1] + iy * spacing[1] - centre[1]
        near = (dy >= dx * np.tan(target[0]) - spacing[1]) & (
            dy <= dx * np.tan(target[-1]) + spacing[1]
        )
        iy, ix = iy[near], ix[near]
        left = surface[iy, np.maximum(0, ix - 1)]
        right = surface[iy, np.minimum(ix + 1, surface.shape[1] - 1)]
        if not (((left < level) & (level < right)) | ((right < level) & (level < left))).all():
            return None
    hit = None
    for contour in find_contours(surface, level, mask=valid):
        xy = xy0 + contour[:, ::-1] * spacing
        theta = np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0])
        sense = np.sign(np.diff(theta))
        for edges in np.split(np.arange(len(sense)), np.flatnonzero(np.diff(sense)) + 1):
            nodes = np.r_[edges, edges[-1] + 1]
            if sense[edges[0]] < 0:
                nodes = nodes[::-1]
            t = theta[nodes]
            if t[-1] < target[0] or t[0] > target[-1]:
                continue
            # Even a second crossing *between* sampled columns makes this cut ambiguous.
            if hit is not None or t[0] > target[0] or t[-1] < target[-1]:
                return None
            hit = np.column_stack(
                (
                    np.interp(target, t, xy[nodes, 0]),
                    np.interp(target, t, xy[nodes, 1]),
                    np.full(len(target), z),
                )
            )
    if hit is None:
        return None
    errors = np.linalg.norm(hit[flank - (a - 3)] - original[flank], axis=1)
    if not (errors <= tolerance).all():
        return None
    return slice(a + 1, b), hit[4:-4]


def _one_sheet_bracket(planes, level, lo, hi):
    """Return local (x_start, x_end) of a common, strictly monotone X bracket, or None."""
    x0, y0 = lo
    x1, y1 = hi
    ny, nx = planes[0].shape
    if x0 < 0 or y0 < 0 or x1 >= nx or y1 >= ny:
        return None
    start, stop = max(0, x0 - 2), min(nx, x1 + 3)
    slab = np.stack([p[y0 : y1 + 1, start:stop] for p in planes]) - level
    for oriented in (slab, -slab):
        left = np.flatnonzero((oriented[..., : x0 - start + 1] < 0).all(axis=(0, 1)))
        right = np.flatnonzero((oriented[..., x1 - start :] > 0).all(axis=(0, 1)))
        if len(left) and len(right):
            a = int(left[-1])
            b = int(x1 - start + right[0])
            bracket = oriented[..., a : b + 1]
            if (np.diff(bracket, axis=-1) > 0).all():  # also rejects any unobserved (NaN) node
                return start + a, start + b
    return None


def _one_sheet(planes, level, lo, hi):
    """A common, strictly monotone X bracket survives interpolation in Y and Z."""
    return _one_sheet_bracket(planes, level, lo, hi) is not None


def _unsafe_rows(rows, added, planes, level, xy0, spacing):
    """Check the field prism of every new three- or four-corner face."""
    new = added[:, :-1] | added[:, 1:]
    corners = np.stack((rows[0, :-1, :2], rows[0, 1:, :2], rows[1, :-1, :2], rows[1, 1:, :2]))
    cols = np.flatnonzero(new.any(0) & (np.isfinite(corners[..., 0]).sum(0) >= 3))
    if not len(cols):
        return (False, False)
    indices = (corners[:, cols] - xy0) / spacing
    lo = np.floor(np.nanmin(indices, axis=0)).astype(int)
    hi = np.ceil(np.nanmax(indices, axis=0)).astype(int)
    if _one_sheet(planes, level, lo.min(0), hi.max(0)):
        return (False, False)
    bad = [not _one_sheet(planes, level, a, b) for a, b in zip(lo, hi)]
    return new[:, cols[bad]].any(axis=1)


def _field_planes(source, lo, hi, max_nodes=(64 << 20) // 9):
    """Read nearby Z planes together; even very wide cuts use bounded field requests."""
    z0, y0, x0 = lo
    z1, y1, x1 = hi
    ny, nx = y1 - y0, x1 - x0
    if ny * nx <= max_nodes:
        depth = max_nodes // (ny * nx)
        for z in range(z0, z1, depth):
            yield from zip(*source.read([z, y0, x0], [min(z + depth, z1), y1, x1]))
        return
    width = min(nx, max_nodes)
    height = max_nodes // width
    for z in range(z0, z1):
        values, observed = np.empty((ny, nx)), np.empty((ny, nx), bool)
        for y in range(y0, y1, height):
            for x in range(x0, x1, width):
                end_y, end_x = min(y + height, y1), min(x + width, x1)
                v, mask = source.read([z, y, x], [z + 1, end_y, end_x])
                tile = np.s_[y - y0 : end_y - y0, x - x0 : end_x - x0]
                values[tile], observed[tile] = v[0], mask[0]
        yield values, observed


def _split_seam_triangles(keys, vertices, faces, umbilicus, dy=1.0):
    """Split 3D seam-bridge triangles along phi = y - cy(z) = 0 into (left, right) patches."""
    if not len(faces):
        empty = (np.empty((0, 3), np.float64), np.empty((0, 3), np.int32), [])
        return empty, empty
    _, cy = centre_xy(umbilicus, vertices[:, 2])
    phi = vertices[:, 1] - cy
    phi = np.where(np.abs(phi) < 1e-12, 0.0, phi)
    eps_y = 1e-7 * max(float(dy), 1.0)

    class _Side:
        def __init__(self, sign):
            self.sign = sign
            self.key_to_id = {}
            self.verts = []
            self.keys = []
            self.tris = []

        def add_vertex(self, key, xyz):
            idx = self.key_to_id.get(key)
            if idx is None:
                idx = len(self.verts)
                pt = np.array(xyz, dtype=np.float64, copy=True)
                _, c_y = centre_xy(umbilicus, pt[2])
                if self.sign < 0 and pt[1] >= c_y - eps_y:
                    pt[1] = float(c_y) - eps_y
                elif self.sign > 0 and pt[1] <= c_y + eps_y:
                    pt[1] = float(c_y) + eps_y
                self.key_to_id[key] = idx
                self.verts.append(pt)
                self.keys.append(key)
            return idx

        def add_tri(self, a, b, c):
            ia = self.add_vertex(a[0], a[1])
            ib = self.add_vertex(b[0], b[1])
            ic = self.add_vertex(c[0], c[1])
            if ia != ib and ib != ic and ia != ic:
                self.tris.append((ia, ib, ic))

        def finish(self):
            if not self.tris:
                return np.empty((0, 3), np.float64), np.empty((0, 3), np.int32), []
            return (
                np.asarray(self.verts, np.float64),
                np.asarray(self.tris, np.int32),
                self.keys,
            )

    left, right = _Side(-1), _Side(+1)

    def crossing(i, j):
        ki, kj = keys[i], keys[j]
        key = f"c:{ki}|{kj}" if ki <= kj else f"c:{kj}|{ki}"
        t = phi[i] / (phi[i] - phi[j])
        xyz = (1.0 - t) * vertices[i] + t * vertices[j]
        return key, xyz

    for f in faces.tolist():
        p0, p1, p2 = phi[f[0]], phi[f[1]], phi[f[2]]
        lo, hi = min(p0, p1, p2), max(p0, p1, p2)
        if hi <= 0.0 and lo < 0.0:
            left.add_tri(*((keys[idx], vertices[idx]) for idx in f))
        elif lo >= 0.0 and hi > 0.0:
            right.add_tri(*((keys[idx], vertices[idx]) for idx in f))
        elif lo < 0.0 < hi:
            pts = [(keys[idx], vertices[idx], phi[idx], idx) for idx in f]
            zeros = [m for m in range(3) if pts[m][2] == 0.0]
            if zeros:
                m = zeros[0]
                a, b, c = pts[m], pts[(m + 1) % 3], pts[(m + 2) % 3]
                p_bc = crossing(b[3], c[3])
                (left if b[2] < 0.0 else right).add_tri(a[:2], b[:2], p_bc)
                (left if c[2] < 0.0 else right).add_tri(a[:2], p_bc, c[:2])
            else:
                for m in range(3):
                    if (pts[m][2] > 0.0) != (pts[(m + 1) % 3][2] > 0.0) and (
                        pts[(m + 1) % 3][2] > 0.0
                    ) == (pts[(m + 2) % 3][2] > 0.0):
                        a, b, c = pts[m], pts[(m + 1) % 3], pts[(m + 2) % 3]
                        break
                p_ab = crossing(a[3], b[3])
                p_ac = crossing(a[3], c[3])
                side_a = left if a[2] < 0.0 else right
                side_bc = right if a[2] < 0.0 else left
                side_a.add_tri(a[:2], p_ab, p_ac)
                side_bc.add_tri(p_ab, b[:2], c[:2])
                side_bc.add_tri(p_ab, c[:2], p_ac)
    return left.finish(), right.finish()


def _cell_bridge_patch(
    planes, level, row_points, added_mask, xy0, x, y_col, z_pair, r, y0, x0, source, recipe
):
    """Extract and split the 3D seam-bridge ribbon for one verified Z-cell [r, r + 1]."""
    from .surface_mesh import _tile_mesh

    umb = recipe["umbilicus"]
    spacing = source.spacing
    seam_y0 = seam_band_y(y_col, z_pair[0], umb, spacing)
    seam_y1 = seam_band_y(y_col, z_pair[1], umb, spacing)
    seam_ly = np.flatnonzero(seam_y0 | seam_y1)
    if not len(seam_ly):
        return None
    ly_a, ly_b = int(seam_ly[0]) - 1, int(seam_ly[-1]) + 1
    if ly_a < 0 or ly_b >= len(y_col):
        return None
    cols = np.flatnonzero(added_mask[0] | added_mask[1])
    if not len(cols):
        return None
    c_lo = max(0, int(cols[0]) - 1)
    c_hi = min(row_points.shape[1] - 1, int(cols[-1]) + 1)
    pts_x = row_points[:, c_lo : c_hi + 1, 0]
    finite_x = pts_x[np.isfinite(pts_x)]
    if not len(finite_x):
        return None
    lx_lo = int(np.floor((finite_x.min() - xy0[0]) / spacing[0]))
    lx_hi = int(np.ceil((finite_x.max() - xy0[0]) / spacing[0]))
    bracket = _one_sheet_bracket(planes, level, (lx_lo, ly_a), (lx_hi, ly_b))
    if bracket is None:
        return None
    lx_a, lx_b = bracket
    sub_x = x[lx_a : lx_b + 1][None, None, :]
    sub_y = y_col[ly_a : ly_b + 1][None, :, None]
    sub_z = np.asarray(z_pair, float)[:, None, None]
    cx, cy = centre_xy(umb, sub_z)
    # Every cube in [ly_a..ly_b] must stay outside the core cylinder so Disjoint-Cube holds.
    if (
        np.hypot(sub_x - cx, sub_y - cy) < SEAM_HALF_WIDTH_CELLS * max(spacing[0], spacing[1])
    ).any():
        return None
    sub_s = np.stack([p[ly_a : ly_b + 1, lx_a : lx_b + 1] for p in planes])
    if not np.isfinite(sub_s).all():
        return None
    low = np.array([r, y0 + ly_a, x0 + lx_a], dtype=np.int64)
    keys, verts, faces = _tile_mesh(
        sub_s,
        np.ones(sub_s.shape, bool),
        low,
        float(level),
        np.asarray(source.origin, float),
        np.asarray(spacing, float),
    )
    if not len(faces):
        return None
    return _split_seam_triangles(keys, verts, faces, umb, dy=spacing[1])


def recover_cuts(
    source,
    recipe,
    first_row,
    centres,
    levels,
    grids,
    native_rows,
    *,
    return_meshes=False,
    owned_cells=None,
):
    """Update temporary tail/head bands in world XYZ; return only supported new nodes."""
    added = np.zeros(grids.shape[:-1], bool)
    unsafe = np.zeros(grids.shape[:2], bool)
    width = grids.shape[2] // 2
    angles = (np.arange(-width, width) + 0.5) * (2 * np.pi / recipe["nth"])
    origin, spacing = source.origin[:2], source.spacing[:2]
    ny, nx = source.shape[1:]
    # Read the entire positive-X ray so a more distant crossing cannot go unnoticed.
    x0 = max(0, int(np.floor((centres[:, 0].min() - origin[0]) / spacing[0])))
    reach = max(0, origin[0] + (nx - 1) * spacing[0] - centres[:, 0].min())
    pad_y = max(2.0, SEAM_HALF_WIDTH_CELLS + 2.0) * spacing[1]
    half = reach * np.tan(angles[-1]) + pad_y
    y0 = max(0, int(np.floor((centres[:, 1].min() - half - origin[1]) / spacing[1])))
    y1 = min(ny, int(np.ceil((centres[:, 1].max() + half - origin[1]) / spacing[1])) + 1)
    empty_bridges = [[] for _ in range(len(levels))]
    if nx - x0 < 2 or y1 - y0 < 2:
        return (added, empty_bridges) if return_meshes else added
    xy0 = origin + np.array([x0, y0]) * spacing
    x = origin[0] + np.arange(x0, nx) * spacing[0]
    y = origin[1] + np.arange(y0, y1)[:, None] * spacing[1]
    levels = np.asarray(levels)
    previous = None
    surfaces = [] if return_meshes else None
    planes = _field_planes(source, [first_row, y0, x0], [first_row + len(centres), y1, nx])
    for i, (values, observed) in enumerate(planes):
        centre = centres[i]
        r = first_row + i
        z = source.origin[2] + r * source.spacing[2]
        signed = np.arctan2(y - centre[1], x - centre[0])
        with np.errstate(over="ignore", invalid="ignore"):
            w = values / recipe["sheet_step"]
            surface = w - recipe["h"] * signed / (2 * np.pi)
        valid = observed & np.isfinite(surface) & (x > centre[0])
        surface[~valid] = np.nan
        blocked = _axis_candidates(w, observed, x, y[:, 0], centre, angles[-1], levels)
        for j in np.flatnonzero(native_rows[:, i] & ~blocked):
            patch = _recover_row(
                grids[j, i],
                angles,
                surface,
                valid,
                levels[j],
                centre,
                xy0,
                spacing,
                z,
                recipe["output_voxel_um"] / source.voxel_um,
            )
            if patch is not None:
                cols, points = patch
                grids[j, i, cols] = points
                added[j, i, cols] = True
        if previous is not None:
            adjacent = slice(i - 1, i + 1)
            affected = np.flatnonzero(added[:, adjacent].any(axis=(1, 2)))
            for j in affected:
                unsafe[j, adjacent] |= _unsafe_rows(
                    grids[j, adjacent],
                    added[j, adjacent],
                    (previous, surface),
                    levels[j],
                    xy0,
                    spacing,
                )
        if surfaces is not None:
            surfaces.append(surface)
        previous = surface
    grids[added & unsafe[..., None]] = np.nan
    added[unsafe] = False
    if not return_meshes:
        return added
    bridges = [[] for _ in range(len(levels))]
    cell_start = 0 if owned_cells is None else max(0, owned_cells[0])
    cell_stop = len(centres) - 1 if owned_cells is None else min(len(centres) - 1, owned_cells[1])
    if "umbilicus" in recipe:
        for cell in range(cell_start, cell_stop):
            r = first_row + cell
            z_pair = (
                source.origin[2] + r * source.spacing[2],
                source.origin[2] + (r + 1) * source.spacing[2],
            )
            for j in range(len(levels)):
                if not (added[j, cell].any() and added[j, cell + 1].any()):
                    continue
                split = _cell_bridge_patch(
                    (surfaces[cell], surfaces[cell + 1]),
                    levels[j],
                    grids[j, cell : cell + 2],
                    added[j, cell : cell + 2],
                    xy0,
                    x,
                    y[:, 0],
                    z_pair,
                    r,
                    y0,
                    x0,
                    source,
                    recipe,
                )
                if split is not None:
                    bridges[j].append(split)
    return added, bridges
