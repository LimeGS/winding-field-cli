"""Recover missing native columns at the positive-X cut between two spiral turns."""

import numpy as np
from skimage.measure import find_contours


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


def _one_sheet(planes, level, lo, hi):
    """A common, strictly monotone X bracket survives interpolation in Y and Z."""
    x0, y0 = lo
    x1, y1 = hi
    ny, nx = planes[0].shape
    if x0 < 0 or y0 < 0 or x1 >= nx or y1 >= ny:
        return False
    start, stop = max(0, x0 - 2), min(nx, x1 + 3)
    slab = np.stack([p[y0 : y1 + 1, start:stop] for p in planes]) - level
    for oriented in (slab, -slab):
        left = np.flatnonzero((oriented[..., : x0 - start + 1] < 0).all(axis=(0, 1)))
        right = np.flatnonzero((oriented[..., x1 - start :] > 0).all(axis=(0, 1)))
        if len(left) and len(right):
            bracket = oriented[..., left[-1] : x1 - start + right[0] + 1]
            if (np.diff(bracket, axis=-1) > 0).all():  # also rejects any unobserved (NaN) node
                return True
    return False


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


def recover_cuts(source, recipe, first_row, centres, levels, grids, native_rows):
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
    half = reach * np.tan(angles[-1]) + 2 * spacing[1]
    y0 = max(0, int(np.floor((centres[:, 1].min() - half - origin[1]) / spacing[1])))
    y1 = min(ny, int(np.ceil((centres[:, 1].max() + half - origin[1]) / spacing[1])) + 1)
    if nx - x0 < 2 or y1 - y0 < 2:
        return added
    xy0 = origin + np.array([x0, y0]) * spacing
    x = origin[0] + np.arange(x0, nx) * spacing[0]
    y = origin[1] + np.arange(y0, y1)[:, None] * spacing[1]
    levels = np.asarray(levels)
    previous = None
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
        previous = surface
    grids[added & unsafe[..., None]] = np.nan
    added[unsafe] = False
    return added
