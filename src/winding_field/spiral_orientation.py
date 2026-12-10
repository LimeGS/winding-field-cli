"""Catalog orientation conventions and physical grid layout for spiral outputs.

Internally ``extract-spiral`` works in *spiral order*: rows ordered by increasing Z
and columns ordered by increasing ``theta`` (from +X toward +Y) about the umbilicus.

Catalog volumes record ``z_direction_is_top_to_bottom`` and
``left_handed_coordinates``; together they determine whether the canonical spiral viewed
from its scroll top winds outward clockwise (``CW``) or anti-clockwise (``ACW``). Along
with the radial sign of ``W`` (``+1`` when ``W`` grows outward from the core, ``-1``
when ``W`` falls outward), this fixes the spiral handedness ``h`` and the export
``GridLayout`` (row 0 = scroll top when ``z_direction_is_top_to_bottom`` is known;
column 0 = outermost wrap in the combined seam chain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping

import numpy as np

from .spiral_cut import centre_xy

METADATA_KEY = "grid_orientation"


def spiral_outward_sense_for(
    z_direction_is_top_to_bottom: bool, left_handed_coordinates: bool
) -> str:
    """Outward spiral sense (``CW`` or ``ACW``) for a volume's catalog orientation flags."""
    if type(z_direction_is_top_to_bottom) is not bool or type(left_handed_coordinates) is not bool:
        raise ValueError(
            "z_direction_is_top_to_bottom and left_handed_coordinates must be booleans"
        )
    return "ACW" if z_direction_is_top_to_bottom != left_handed_coordinates else "CW"


def radial_w_sign(source, umbilicus) -> int:
    """Sign of ``dW/dr`` from the umbilicus across up to 8 field Z planes (``+1`` or ``-1``)."""
    origin = np.asarray(source.origin, float)
    spacing = np.asarray(source.spacing, float)
    nz, ny, nx = (int(n) for n in source.shape)
    stride = 2 if min(ny, nx) >= 32 else 1
    yy, xx = np.mgrid[0:ny:stride, 0:nx:stride]
    x_world = origin[0] + xx * spacing[0]
    y_world = origin[1] + yy * spacing[1]
    z_indices = np.unique(np.linspace(0, nz - 1, min(8, nz), dtype=int))
    slopes = []
    for z_idx in z_indices.tolist():
        values, ok = source.read([z_idx, 0, 0], [z_idx + 1, ny, nx])
        v = np.asarray(values, float)[0, ::stride, ::stride]
        valid = np.asarray(ok, bool)[0, ::stride, ::stride] & np.isfinite(v)
        if int(valid.sum()) < 16:
            continue
        z_world = origin[2] + z_idx * spacing[2]
        cx, cy = centre_xy(umbilicus, z_world)
        r = np.hypot(x_world[valid] - cx, y_world[valid] - cy)
        pos = r > 0
        if int(pos.sum()) < 16 or np.ptp(r[pos]) <= 0:
            continue
        slope = float(np.polyfit(r[pos], v[valid][pos], 1)[0])
        if np.isfinite(slope) and slope != 0.0:
            slopes.append(slope)
    if not slopes:
        raise ValueError("cannot determine radial sign of W: no valid plane with radial spread")
    return 1 if float(np.median(slopes)) >= 0.0 else -1


def handedness_from_sense(outward_sense: str, w_sign: int) -> int:
    """Derive ``h`` (``+1`` or ``-1``) from outward spiral sense and radial W sign."""
    if outward_sense not in ("CW", "ACW"):
        raise ValueError(f"spiral_outward_sense must be 'CW' or 'ACW', got {outward_sense!r}")
    if type(w_sign) is not int or w_sign not in (-1, 1):
        raise ValueError("w_sign must be -1 or +1")
    return int(w_sign * (1 if outward_sense == "CW" else -1))


def outward_sense_from_handedness(h: int, w_sign: int) -> str:
    """Outward spiral sense implied by ``h`` and ``w_sign``."""
    if type(h) is not int or h not in (-1, 1):
        raise ValueError("h must be -1 or +1")
    if type(w_sign) is not int or w_sign not in (-1, 1):
        raise ValueError("w_sign must be -1 or +1")
    return "CW" if h * w_sign > 0 else "ACW"


def resolve_orientation(
    *,
    z_direction_is_top_to_bottom: bool | None = None,
    left_handed_coordinates: bool | None = None,
    spiral_outward_sense: str | None = None,
) -> dict[str, Any]:
    """Validate catalog orientation flags, deriving default sense from volume flags when omitted."""
    for name, val in (
        ("z_direction_is_top_to_bottom", z_direction_is_top_to_bottom),
        ("left_handed_coordinates", left_handed_coordinates),
    ):
        if val is not None and type(val) is not bool:
            raise ValueError(f"{name} must be a boolean")
    sense = None
    if spiral_outward_sense is not None:
        sense = str(spiral_outward_sense).upper()
        if sense not in ("CW", "ACW"):
            raise ValueError("spiral_outward_sense must be 'CW' or 'ACW'")
    elif z_direction_is_top_to_bottom is not None and left_handed_coordinates is not None:
        sense = spiral_outward_sense_for(z_direction_is_top_to_bottom, left_handed_coordinates)
    return dict(
        z_direction_is_top_to_bottom=z_direction_is_top_to_bottom,
        left_handed_coordinates=left_handed_coordinates,
        spiral_outward_sense=sense,
    )


def orientation_metadata(
    *,
    z_direction_is_top_to_bottom: bool | None,
    outward_sense: str,
    left_handed_coordinates: bool | None = None,
) -> dict[str, Any]:
    """Metadata payload stored under ``meta['grid_orientation']``."""
    out = dict(
        layout="catalog",
        spiral_outward_sense=outward_sense,
        z_direction_is_top_to_bottom=z_direction_is_top_to_bottom,
        reverse_columns=(outward_sense == "CW"),
        reverse_rows=(z_direction_is_top_to_bottom is False),
    )
    if left_handed_coordinates is not None:
        out["left_handed_coordinates"] = left_handed_coordinates
    if type(z_direction_is_top_to_bottom) is bool and type(left_handed_coordinates) is bool:
        default_sense = spiral_outward_sense_for(
            z_direction_is_top_to_bottom, left_handed_coordinates
        )
        if default_sense != outward_sense:
            out["catalog_spiral_outward_sense"] = default_sense
            out["sense_override"] = True
    return out


@dataclass(frozen=True)
class GridLayout:
    """Axis reversals between spiral order (increasing Z, increasing theta) and exported grid."""

    reverse_columns: bool = False
    reverse_rows: bool = False

    @classmethod
    def spiral(cls) -> GridLayout:
        return cls(False, False)

    @classmethod
    def catalog(
        cls, *, outward_sense: str, z_direction_is_top_to_bottom: bool | None
    ) -> GridLayout:
        if outward_sense not in ("CW", "ACW"):
            raise ValueError(f"spiral_outward_sense must be 'CW' or 'ACW', got {outward_sense!r}")
        if z_direction_is_top_to_bottom not in (None, True, False):
            raise ValueError("z_direction_is_top_to_bottom must be bool or None")
        return cls(
            reverse_columns=(outward_sense == "CW"),
            reverse_rows=(z_direction_is_top_to_bottom is False),
        )

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any]) -> GridLayout:
        raw = meta.get(METADATA_KEY)
        if not isinstance(raw, Mapping):
            return cls()
        if "reverse_columns" in raw and "reverse_rows" in raw:
            return cls(bool(raw["reverse_columns"]), bool(raw["reverse_rows"]))
        return cls.catalog(
            outward_sense=raw.get("spiral_outward_sense", "CW"),
            z_direction_is_top_to_bottom=raw.get("z_direction_is_top_to_bottom"),
        )

    def apply(self, grid: np.ndarray) -> np.ndarray:
        """Flip rows/columns between spiral order and this layout (its own inverse)."""
        axes = tuple(
            axis for axis, flip in ((0, self.reverse_rows), (1, self.reverse_columns)) if flip
        )
        if not axes:
            return grid
        return np.ascontiguousarray(np.flip(grid, axis=axes))

    def column_ranges(self, ranges, width: int) -> list[list[int]]:
        """Map half-open column ranges from spiral order into this layout."""
        if self.reverse_columns:
            return [[int(width - end), int(width - begin)] for begin, end in reversed(ranges)]
        return [[int(begin), int(end)] for begin, end in ranges]
