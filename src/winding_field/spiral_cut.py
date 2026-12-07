"""Recover missing native columns at the positive-X cut between two spiral turns."""

import numpy as np
from skimage.measure import find_contours


def cut_width(nth):
    # The pilot used 24 columns per flank at 6400 columns/turn. Stay in positive X.
    return min(nth // 4, max(24, (24 * nth + 6399) // 6400))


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


def _unsafe_rows(rows, added, missing, xy0, spacing):
    """Reject additions incident on a three- or four-corner face over missing field nodes."""
    new = added[:, :-1] | added[:, 1:]
    corners = np.stack((rows[0, :-1, :2], rows[0, 1:, :2], rows[1, :-1, :2], rows[1, 1:, :2]))
    cols = np.flatnonzero(new.any(0) & (np.isfinite(corners[..., 0]).sum(0) >= 3))
    if not len(cols):
        return (False, False)
    indices = (corners[:, cols] - xy0) / spacing
    x0, y0 = np.floor(np.nanmin(indices, axis=0)).astype(int).T
    x1, y1 = np.ceil(np.nanmax(indices, axis=0)).astype(int).T + 1
    inside = (x0 >= 0) & (y0 >= 0) & (x1 < missing.shape[1]) & (y1 < missing.shape[0])
    bad = ~inside
    x0, y0, x1, y1 = (v[inside] for v in (x0, y0, x1, y1))
    bad[inside] = missing[y1, x1] - missing[y1, x0] - missing[y0, x1] + missing[y0, x0] > 0
    return new[:, cols[bad]].any(axis=1)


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
    previous = None
    for i, centre in enumerate(centres):
        r = first_row + i
        z = source.origin[2] + r * source.spacing[2]
        values, support = source.read([r, y0, x0], [r + 1, y1, nx])
        observed = support[0]
        signed = np.arctan2(y - centre[1], x - centre[0])
        with np.errstate(over="ignore", invalid="ignore"):
            surface = values[0] / recipe["sheet_step"] - recipe["h"] * signed / (2 * np.pi)
        valid = observed & np.isfinite(surface) & (x > centre[0])
        for j in np.flatnonzero(native_rows[:, i]):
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
            if len(affected):
                missing = np.pad(~(previous & observed), ((1, 0), (1, 0)))
                missing = missing.cumsum(0, dtype=np.int64).cumsum(1)
                for j in affected:
                    unsafe[j, adjacent] |= _unsafe_rows(
                        grids[j, adjacent], added[j, adjacent], missing, xy0, spacing
                    )
        previous = observed
    added[unsafe] = False
    return added
