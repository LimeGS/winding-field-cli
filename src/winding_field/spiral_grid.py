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
from contextlib import ExitStack, nullcontext
import hashlib
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import time

import numpy as np
from scipy import fft, ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import io
import zipfile

from .range_surface import _CorrectedSource
from .spiral_cut import SEAM_HALF_WIDTH_CELLS, centre_xy, cut_width, recover_cuts, seam_mask
from .spiral_orientation import (
    METADATA_KEY,
    GridLayout,
    handedness_from_sense,
    orientation_metadata,
    outward_sense_from_handedness,
    radial_w_sign,
    resolve_orientation,
)
from .surface_mesh import _format_lattice_keys, _prepare_tile, _tile_mesh_packed
from .surface_sources import FieldSource, chunk_cache_floor
from .util import atomic_json, file_sha

VERSION = "spiral-grid-v1"
EPS = 1e-4  # grid rows/columns lying exactly on a slab boundary are kept
UNAMBIGUOUS_SPREAD_UM = 25.0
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

_centre = centre_xy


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


def _write_deterministic_npz(path, arrays, *, compressed=True, compresslevel=1):
    """Atomic NPZ writer with fixed ZIP timestamps so bytes depend only on arrays."""
    path = Path(path)
    part = path.with_name(f".{path.name}.part")
    mode = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    kw = {"compresslevel": compresslevel} if compressed else {}
    with zipfile.ZipFile(part, "w", compression=mode, **kw) as archive:
        for name, array in arrays.items():
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(array), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = mode
            archive.writestr(info, buf.getvalue(), **kw)
    os.replace(part, path)


def _write_tiled_tiff(path, array, *, fill=0):
    """Write a deterministic 256x256 tiled deflate TIFF with explicit tail padding."""
    import tifffile

    path = Path(path)
    array = np.asarray(array)
    h, w = array.shape

    def tiles():
        for y in range(0, h, 256):
            for x in range(0, w, 256):
                th, tw = min(256, h - y), min(256, w - x)
                tile = np.full((256, 256), fill, dtype=array.dtype)
                tile[:th, :tw] = array[y : y + th, x : x + tw]
                yield tile

    part = path.with_name(f".{path.name}.part")
    with tifffile.TiffWriter(part, byteorder="<") as writer:
        writer.write(
            tiles(),
            shape=(h, w),
            dtype=array.dtype,
            tile=(256, 256),
            compression="deflate",
            compressionargs={"level": 1},
            photometric="minisblack",
            metadata=None,
            software=False,
            maxworkers=min(4, os.cpu_count() or 1),
        )
    os.replace(part, path)


def spiral_recipe(request, source, turns):
    """Normalise a spiral request; the result is the run identity (no paths)."""
    allowed = {
        "field",
        "geometry",
        "umbilicus",
        "h",
        "sheet_step",
        "output_voxel_um",
        "output_origin_xyz_um",
        "turns_per_sheet",
        "grid_layout",
        "z_direction_is_top_to_bottom",
        "left_handed_coordinates",
        "spiral_outward_sense",
        "surface_side",
        "hv_offset_sheets",
    }
    allowed |= set(DEFAULTS) | set(RANGE_ONLY_KEYS)
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError(f"unknown spiral recipe fields: {sorted(set(request) - allowed)}")
    h_val = request.get("h")
    if h_val is not None and (type(h_val) is not int or h_val not in (-1, 1)):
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
    turns_per_sheet = _int(request.get("turns_per_sheet", 1), "turns_per_sheet", 1, 256)
    grid_layout = request.get("grid_layout", "spiral")
    if grid_layout not in ("spiral", "catalog"):
        raise ValueError("grid_layout must be 'spiral' or 'catalog'")
    explicit_sense = request.get("spiral_outward_sense")
    orient = resolve_orientation(
        z_direction_is_top_to_bottom=request.get("z_direction_is_top_to_bottom"),
        left_handed_coordinates=request.get("left_handed_coordinates"),
        spiral_outward_sense=explicit_sense,
    )
    need_orient = grid_layout == "catalog" or any(v is not None for v in orient.values())
    orientation_entry = None
    if need_orient:
        w_sign = radial_w_sign(source, cp)
        if explicit_sense is not None:
            expected_h = handedness_from_sense(orient["spiral_outward_sense"], w_sign)
            if h_val is None:
                h_val = expected_h
            elif h_val != expected_h:
                raise ValueError(
                    f"explicit h={h_val} contradicts orientation spiral_outward_sense="
                    f"{orient['spiral_outward_sense']!r} with radial W sign {w_sign:+d} "
                    f"(expected h={expected_h:+d})"
                )
            outward_sense = orient["spiral_outward_sense"]
        elif orient["spiral_outward_sense"] is not None:
            if h_val is None:
                h_val = handedness_from_sense(orient["spiral_outward_sense"], w_sign)
                outward_sense = orient["spiral_outward_sense"]
            else:
                outward_sense = outward_sense_from_handedness(h_val, w_sign)
        else:
            if h_val is None:
                raise ValueError("explicit handedness h must be -1 or +1")
            outward_sense = outward_sense_from_handedness(h_val, w_sign)
        if grid_layout == "catalog":
            orientation_entry = orientation_metadata(
                z_direction_is_top_to_bottom=orient["z_direction_is_top_to_bottom"],
                outward_sense=outward_sense,
                left_handed_coordinates=orient["left_handed_coordinates"],
            )
    elif h_val is None:
        raise ValueError("explicit handedness h must be -1 or +1")

    surface_side = request.get("surface_side", "mid")
    if surface_side not in ("mid", "recto", "verso"):
        raise ValueError("surface_side must be 'mid', 'recto', or 'verso'")
    hv_offset = request.get("hv_offset_sheets")
    if hv_offset is not None:
        if (
            type(hv_offset) not in (int, float)
            or not math.isfinite(hv_offset)
            or abs(hv_offset) >= 1.0
        ):
            raise ValueError("hv_offset_sheets must be a finite number with abs < 1.0")
        hv_offset = float(hv_offset)
    if surface_side != "mid" and hv_offset is None:
        raise ValueError("hv_offset_sheets is required when surface_side is 'recto' or 'verso'")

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
    raw_origin = request.get("output_origin_xyz_um", [0.0, 0.0, 0.0])
    if (
        not isinstance(raw_origin, (list, tuple))
        or len(raw_origin) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw_origin)
    ):
        raise ValueError("output_origin_xyz_um must be three finite numbers [X, Y, Z]")
    out_origin_um = [float(v) for v in raw_origin]
    field = dict(request["field"])
    field.pop("path", None)
    if "mask" in field:
        field["mask"] = {"sha256": field["mask"]["sha256"]}
    here = Path(__file__)
    code_files = ["spiral_grid.py", "spiral_cut.py", "native_mesh.py"]
    if grid_layout == "catalog" or turns_per_sheet > 1:
        code_files.append("spiral_orientation.py")
    recipe = dict(
        version=VERSION,
        field=field,
        geometry=source.identity["geometry"],
        umbilicus=cp.tolist(),
        h=h_val,
        sheet_step=step,
        phase=float(phase),
        turns=list(turns),
        output_voxel_um=out_um,
        output_origin_xyz_um=out_origin_um,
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
            code={n: file_sha(here.with_name(n)) for n in code_files},
        ),
    )
    if turns_per_sheet > 1:
        recipe["turns_per_sheet"] = turns_per_sheet
    if orientation_entry is not None:
        recipe["grid_layout"] = "catalog"
        recipe["orientation"] = orientation_entry
    if surface_side != "mid":
        recipe["surface_side"] = surface_side
        recipe["hv_offset_sheets"] = hv_offset
    return recipe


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
        if not valid.any():
            return values, valid
        o, d = self.base.origin, self.base.spacing
        z = o[2] + np.arange(lo2[0], hi2[0])[:, None, None] * d[2]
        y = o[1] + np.arange(lo2[1], hi2[1])[None, :, None] * d[1]
        x = o[0] + np.arange(lo2[2], hi2[2])[None, None, :] * d[0]
        valid &= ~seam_mask(x, y, z, self.recipe["umbilicus"], d)
        if not valid.any():
            return values, valid
        cx, cy = _centre(self.recipe["umbilicus"], z)
        h_val = self.recipe["h"]
        step = self.recipe["sheet_step"]
        with np.errstate(over="ignore", invalid="ignore"):
            s = values / step
            if int(valid.sum()) * 4 < valid.size * 3:
                iz, iy, ix = np.nonzero(valid)
                dy_v = y - cy
                dx_v = x - cx
                th = np.arctan2(dy_v[iz, iy, 0], dx_v[iz, 0, ix])
                np.mod(th, 2 * np.pi, out=th)
                th *= h_val
                th /= 2 * np.pi
                s[iz, iy, ix] -= th
            else:
                th = np.arctan2(y - cy, x - cx)
                np.mod(th, 2 * np.pi, out=th)
                th *= h_val
                th /= 2 * np.pi
                s -= th
        return s, valid


class _CorrectedView(_CorrectedSource):
    """``range_surface._CorrectedSource`` that forwards other attributes (``voxel_um``)."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._source, name)


def _corrected(source, recipe, correction):
    """``source`` reading ``W + sheet_step * c`` when the recipe names a correction.

    The recipe and the object must agree: a recipe with a correction never reads the raw
    field, and a correction never enters a recipe that does not record it.
    """
    expected = recipe.get("correction")
    if expected is None and correction is None:
        return source
    if expected is None or correction is None or correction.sha256 != expected["sha256"]:
        raise ValueError("spiral recipe and field correction disagree")
    return _CorrectedView(source, correction, recipe["sheet_step"])


def _correction_entry(correction):
    """Recipe identity of a correction: its sha256, the formula and the evaluating code."""
    code = getattr(correction, "sha256", None)
    if (
        type(code) is not str
        or len(code) != 64
        or set(code) - set("0123456789abcdef")
        or not callable(getattr(correction, "values", None))
    ):
        raise ValueError("correction requires a sha256 and a values(z, y, x) method")
    here = Path(__file__)
    return dict(
        sha256=code,
        application="s = (W + sheet_step * c(global node index zyx)) / sheet_step "
        "- h * theta / 2pi",
        code={n: file_sha(here.with_name(n)) for n in ("field_correction.py", "range_surface.py")},
    )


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


def _filter_3d_components(vertices, faces, min_area_mm2, voxel_um, *, return_vertex_map=False):
    """Filter 3D mesh faces by connected-component area; return compacted mesh and stats."""
    if not len(vertices) or not len(faces):
        empty_stats = dict(kept_area_mm2=0.0, dropped_components=0, dropped_area_mm2=0.0)
        out = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            empty_stats,
        )
        if return_vertex_map:
            return (*out, np.full(len(vertices), -1, dtype=np.int64))
        return out
    v0 = vertices[faces[:, 0]]
    areas = 0.5 * np.linalg.norm(
        np.cross(vertices[faces[:, 1]] - v0, vertices[faces[:, 2]] - v0), axis=1
    )
    non_deg = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
        & (areas > 0)
    )
    faces = faces[non_deg]
    areas = areas[non_deg]
    if not len(faces):
        empty_stats = dict(kept_area_mm2=0.0, dropped_components=0, dropped_area_mm2=0.0)
        out = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            empty_stats,
        )
        if return_vertex_map:
            return (*out, np.full(len(vertices), -1, dtype=np.int64))
        return out
    used_v, local_f = np.unique(faces, return_inverse=True)
    local_f = local_f.reshape(-1, 3)
    n = len(used_v)
    graph = coo_matrix(
        (
            np.ones(3 * len(local_f), dtype=np.int8),
            (
                np.r_[local_f[:, 0], local_f[:, 1], local_f[:, 2]],
                np.r_[local_f[:, 1], local_f[:, 2], local_f[:, 0]],
            ),
        ),
        shape=(n, n),
    )
    _, label = connected_components(graph, directed=False)
    component_mm2 = (
        np.bincount(label[local_f[:, 0]], weights=areas, minlength=label.max() + 1)
        * voxel_um**2
        / 1e6
    )
    kept_components = component_mm2 >= min_area_mm2
    stats = dict(
        kept_area_mm2=float(component_mm2[kept_components].sum()),
        dropped_components=int((~kept_components).sum()),
        dropped_area_mm2=float(component_mm2[~kept_components].sum()),
    )
    keep = kept_components[label[local_f[:, 0]]]
    if not keep.any():
        out = (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int32),
            np.empty(0, np.float64),
            np.empty(0, np.float64),
            stats,
        )
        if return_vertex_map:
            return (*out, np.full(len(vertices), -1, dtype=np.int64))
        return out
    kept_orig_f = faces[keep]
    kept_areas = areas[keep]
    ranks = component_mm2[label[local_f[keep, 0]]]
    comp_used, comp_f = np.unique(kept_orig_f, return_inverse=True)
    out = (
        vertices[comp_used],
        comp_f.reshape(-1, 3).astype(np.int32),
        kept_areas,
        ranks,
        stats,
    )
    if return_vertex_map:
        vmap = np.full(len(vertices), -1, dtype=np.int64)
        vmap[comp_used] = np.arange(len(comp_used), dtype=np.int64)
        return (*out, vmap)
    return out


def _gaussian_filter1d_exact(arr, sigma, axis=-1, truncate=4.0):
    sd = float(sigma)
    if sd <= 0.0:
        return np.array(arr, dtype=np.float64, copy=True)
    lw = int(truncate * sd + 0.5)
    if lw <= 32 or lw > 5_000_000:
        return ndimage.gaussian_filter1d(arr, sd, axis=axis, mode="nearest", truncate=truncate)
    x = np.arange(-lw, lw + 1, dtype=np.float64)
    phi_x = np.exp(-0.5 / (sd * sd) * x * x)
    k = phi_x / phi_x.sum()

    a = np.moveaxis(np.asarray(arr, dtype=np.float64), axis, -1)
    n = a.shape[-1]
    if n == 1:
        return np.array(arr, dtype=np.float64, copy=True)

    k_pos = k[lw:]
    csum_rev = np.cumsum(k_pos[::-1])[::-1]
    idx = np.arange(1, n + 1)
    left_tail = np.where(idx <= lw, csum_rev[np.minimum(idx, lw)], 0.0)
    right_tail = left_tail[::-1]

    m = min(lw, n - 1)
    n_fft = fft.next_fast_len(n + m, real=True)
    k_pad = np.zeros(n_fft, dtype=np.float64)
    k_pad[: m + 1] = k[lw : lw + m + 1]
    if m > 0:
        k_pad[n_fft - m :] = k[lw - m : lw]
    k_fft = fft.rfft(k_pad)

    orig_shape = a.shape
    flat = a.reshape(-1, n)
    out = np.empty_like(flat)
    chunk_rows = 256
    for start in range(0, len(flat), chunk_rows):
        chunk = flat[start : start + chunk_rows]
        conv = fft.irfft(fft.rfft(chunk, n=n_fft, axis=-1) * k_fft, n=n_fft, axis=-1)[:, :n]
        out[start : start + chunk_rows] = (
            conv + chunk[:, :1] * left_tail + chunk[:, -1:] * right_tail
        )
    return np.moveaxis(out.reshape(orig_shape), -1, axis)


def _gaussian_filter_2d_exact(arr, sigma, truncate=4.0):
    out = _gaussian_filter1d_exact(arr, sigma[0], axis=0, truncate=truncate)
    return _gaussian_filter1d_exact(out, sigma[1], axis=1, truncate=truncate)


def rasterise(vertices, faces, areas, recipe, rows_origin, *, precomputed_ranks=None):
    """Rasterise one turn's triangles (world XYZ) onto the global theta x z grid.

    Returns None when nothing is kept, else dict(rows=[r0, r1], xyz (rows, nth, 3) world
    float64 with NaN for empty, stats). ``rows_origin`` is (origin_z, spacing_z).
    """
    nth = recipe["nth"]
    voxel_um = recipe["geometry"]["voxel_um"]
    z_origin, dz = rows_origin
    if not len(vertices) or not len(faces):
        return None
    if precomputed_ranks is not None:
        rank = np.asarray(precomputed_ranks, dtype=np.float64)
        stats = dict(
            kept_area_mm2=float(np.asarray(areas, dtype=np.float64).sum() * voxel_um**2 / 1e6),
            dropped_components=0,
            dropped_area_mm2=0.0,
        )
    else:
        n = len(vertices)
        graph = coo_matrix(
            (
                np.ones(3 * len(faces), dtype=np.int8),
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
    theta = np.arctan2(vertices[:, 1] - cy, vertices[:, 0] - cx)
    np.mod(theta, 2 * np.pi, out=theta)
    u = theta / (2 * np.pi) * nth - 0.5  # column centres at integers
    w = (vertices[:, 2] - z_origin) / dz  # global field Z node index
    f0_all, f1_all, f2_all = faces[:, 0], faces[:, 1], faces[:, 2]
    u0, u1, u2 = u[f0_all], u[f1_all], u[f2_all]
    w0, w1, w2 = w[f0_all], w[f1_all], w[f2_all]
    umin = np.minimum(np.minimum(u0, u1), u2)
    umax = np.maximum(np.maximum(u0, u1), u2)
    # A turn is open at theta = 0; drop any rogue triangle straddling the branch cut.
    no_wrap = (umax - umin) <= nth / 2
    if not no_wrap.any():
        return None
    wmin = np.minimum(np.minimum(w0, w1), w2)
    wmax = np.maximum(np.maximum(w0, w1), w2)
    c0 = np.maximum(np.ceil(umin - EPS).astype(np.int64), 0)
    c1 = np.minimum(np.floor(umax + EPS).astype(np.int64), nth - 1)
    q0 = np.ceil(wmin - EPS).astype(np.int64)
    q1 = np.floor(wmax + EPS).astype(np.int64)
    nc = np.maximum(c1 - c0 + 1, 0)
    nq = np.maximum(q1 - q0 + 1, 0)
    count = nc * nq
    a1 = w1 - w2
    b1 = u2 - u1
    a2 = w2 - w0
    b2 = u0 - u2
    det = a1 * b2 + b1 * (w0 - w2)
    idx_tri = np.flatnonzero(no_wrap & (count > 0) & (np.abs(det) > 1e-12))
    if not len(idx_tri):
        return None

    c0_s = c0[idx_tri]
    nc_s = nc[idx_tri]
    q0_s = q0[idx_tri]
    cnt_s = count[idx_tri]
    a1_s, b1_s = a1[idx_tri], b1[idx_tri]
    a2_s, b2_s = a2[idx_tri], b2[idx_tri]
    det_s = det[idx_tri]
    uc_s, wc_s = u2[idx_tri], w2[idx_tri]
    f_sub = faces[idx_tri]
    r_sub = rank[idx_tri]

    tri_chunks, cc_chunks, qq_chunks, p_chunks = [], [], [], []
    block_size = 65536
    for s in range(0, len(idx_tri), block_size):
        e = min(s + block_size, len(idx_tri))
        cnt_b = cnt_s[s:e]
        total_c = int(cnt_b.sum())
        if not total_c:
            continue
        idx_dtype = np.int32 if total_c < (1 << 30) else np.int64
        loc = np.repeat(np.arange(e - s, dtype=np.int32), cnt_b)
        off = np.arange(total_c, dtype=idx_dtype) - np.repeat(
            np.cumsum(cnt_b, dtype=idx_dtype) - cnt_b.astype(idx_dtype, copy=False), cnt_b
        )
        nc_b = nc_s[s:e]
        nc_loc = nc_b[loc].astype(idx_dtype, copy=False)
        qq = q0_s[s:e][loc] + (off // nc_loc)
        cc = c0_s[s:e][loc] + (off % nc_loc)
        du = cc - uc_s[s:e][loc]
        dw = qq - wc_s[s:e][loc]
        det_loc = det_s[s:e][loc]
        l1 = (a1_s[s:e][loc] * du + b1_s[s:e][loc] * dw) / det_loc
        m1 = l1 >= -EPS
        if not m1.any():
            continue
        loc = loc[m1]
        cc = cc[m1]
        qq = qq[m1]
        du = du[m1]
        dw = dw[m1]
        det_loc = det_loc[m1]
        l1 = l1[m1]
        l2 = (a2_s[s:e][loc] * du + b2_s[s:e][loc] * dw) / det_loc
        l3 = 1 - l1 - l2
        m2 = (l2 >= -EPS) & (l3 >= -EPS)
        if not m2.any():
            continue
        loc = loc[m2]
        cc = cc[m2]
        qq = qq[m2]
        l1 = l1[m2]
        l2 = l2[m2]
        l3 = l3[m2]
        g_tri = loc.astype(np.int64) + s
        P_b = (
            l1[:, None] * vertices[f_sub[g_tri, 0]]
            + l2[:, None] * vertices[f_sub[g_tri, 1]]
            + l3[:, None] * vertices[f_sub[g_tri, 2]]
        )
        tri_chunks.append(g_tri)
        cc_chunks.append(cc.astype(np.int64, copy=False))
        qq_chunks.append(qq.astype(np.int64, copy=False))
        p_chunks.append(P_b)

    if not tri_chunks:
        return None
    if len(tri_chunks) == 1:
        tri, cc, qq, P = tri_chunks[0], cc_chunks[0], qq_chunks[0], p_chunks[0]
    else:
        tri = np.concatenate(tri_chunks)
        cc = np.concatenate(cc_chunks)
        qq = np.concatenate(qq_chunks)
        P = np.concatenate(p_chunks)

    r0, r1 = int(qq.min()), int(qq.max()) + 1
    node = (qq - r0) * nth + cc
    nrow = r1 - r0
    order = np.argsort(node, kind="stable")
    sorted_node = node[order]
    change = np.empty(len(sorted_node), dtype=bool)
    change[0] = True
    change[1:] = sorted_node[1:] != sorted_node[:-1]
    start = np.flatnonzero(change)
    unique = sorted_node[start]
    hits = np.diff(np.append(start, len(sorted_node)))
    multi_mask = hits > 1
    n_multi = int(multi_mask.sum())

    if n_multi == 0:
        stats.update(
            nodes=int(len(unique)),
            multi_hit_nodes=0,
            multi_hit_sep_lt10um=0,
            multi_hit_sep_10_80um=0,
            multi_hit_sep_gt80um=0,
            multi_hit_share=0.0,
        )
        xyz = np.full((nrow * nth, 3), np.nan)
        xyz[unique] = P[order[start]]
        return dict(rows=[r0, r1], xyz=xyz.reshape(nrow, nth, 3), stats=stats)

    px, py = _centre(recipe["umbilicus"], P[:, 2])
    radius = np.hypot(P[:, 0] - px, P[:, 1] - py)
    # Several triangles can hit one node (shared edges or folds). Build the smooth reference
    # radius from all unambiguous nodes (single-hit or radial spread < 25 um) without wrapping
    # across the open theta = 0 cut.
    sorted_radius = radius[order]
    min_r = np.minimum.reduceat(sorted_radius, start)
    max_r = np.maximum.reduceat(sorted_radius, start)
    all_spread_um = (max_r - min_r) * voxel_um
    ref = np.zeros(nrow * nth)
    weight = np.zeros(nrow * nth)
    unambiguous = all_spread_um < UNAMBIGUOUS_SPREAD_UM
    if unambiguous.any():
        u_vals = 0.5 * (min_r[unambiguous] + max_r[unambiguous])
        u_idx = unique[unambiguous]
        ref[u_idx] = u_vals
        weight[u_idx] = 1.0
    smooth = recipe["smoothing_um"] / voxel_um
    median = float(np.median(radius))
    sigma = (smooth / dz, smooth / max(2 * np.pi * median / nth, 1e-12))
    R = _gaussian_filter_2d_exact(ref.reshape(nrow, nth), sigma).ravel()
    S = _gaussian_filter_2d_exact(weight.reshape(nrow, nth), sigma).ravel()
    good_s = S > 1e-3
    if good_s.all():
        reference = R / S
    else:
        # Angular 1-D fallback profile so folded openings far from single-hit anchors still follow
        # the spiral's monotone radial ramp rather than a single turn-wide median.
        fallback_col = np.full(nth, median)
        if unambiguous.any():
            u_cols = u_idx % nth
            col_order = np.argsort(u_cols)
            c_sorted, v_sorted = u_cols[col_order], u_vals[col_order]
            c_change = np.empty(len(c_sorted), dtype=bool)
            c_change[0] = True
            c_change[1:] = c_sorted[1:] != c_sorted[:-1]
            c_start = np.flatnonzero(c_change)
            c_uniq = c_sorted[c_start]
            c_cnt = np.diff(np.append(c_start, len(c_sorted)))
            c_med = np.array(
                [np.median(v_sorted[s : s + n_c]) for s, n_c in zip(c_start, c_cnt)], np.float64
            )
            fallback_col = np.interp(np.arange(nth, dtype=np.float64), c_uniq, c_med)
        fallback = np.broadcast_to(fallback_col[None, :], (nrow, nth)).ravel()
        reference = np.where(good_s, R / np.maximum(S, 1e-9), fallback)
    spread = all_spread_um[multi_mask]
    total = max(len(unique), 1)
    stats.update(
        nodes=int(len(unique)),
        multi_hit_nodes=n_multi,
        multi_hit_sep_lt10um=int((spread < 10).sum()),
        multi_hit_sep_10_80um=int(((spread >= 10) & (spread <= 80)).sum()),
        multi_hit_sep_gt80um=int((spread > 80).sum()),
        multi_hit_share=round(float(n_multi / total), 6),
    )
    xyz = np.full((nrow * nth, 3), np.nan)
    single = hits == 1
    if single.any():
        xyz[unique[single]] = P[order[start[single]]]
    two = hits == 2
    if two.any():
        s2 = start[two]
        a = order[s2]
        b = order[s2 + 1]
        ra, rb = r_sub[tri[a]], r_sub[tri[b]]
        ref2 = reference[unique[two]]
        ea = np.abs(radius[a] - ref2)
        eb = np.abs(radius[b] - ref2)
        b_wins = (eb < ea) | ((eb == ea) & (rb > ra))
        xyz[unique[two]] = P[np.where(b_wins, b, a)]
    ge3 = hits >= 3
    if ge3.any():
        m_start = start[ge3]
        m_hits = hits[ge3]
        m_off = np.arange(int(m_hits.sum())) - np.repeat(np.cumsum(m_hits) - m_hits, m_hits)
        m_idx = order[np.repeat(m_start, m_hits) + m_off]
        m_node = node[m_idx]
        m_key = np.lexsort((-r_sub[tri[m_idx]], np.abs(radius[m_idx] - reference[m_node]), m_node))
        m_first_sel = m_key[np.r_[True, m_node[m_key][1:] != m_node[m_key][:-1]]]
        m_first = m_idx[m_first_sel]
        xyz[node[m_first]] = P[m_first]
    return dict(rows=[r0, r1], xyz=xyz.reshape(nrow, nth, 3), stats=stats)


def _rebase_key(key, z0):
    if z0 == 0:
        return key
    kind, rest = key.split(":", 1)
    if kind == "n":
        lz, y, x = rest.split(",")
        return f"n:{int(lz) + z0},{y},{x}"
    if kind == "e":
        axis, coords = rest.split(":", 1)
        lz, y, x = coords.split(",")
        return f"e:{axis}:{int(lz) + z0},{y},{x}"
    if kind == "p":
        lz, y, x = rest.split(",")
        return f"p:{(float.fromhex(lz) + z0).hex()},{y},{x}"
    return key


def _border_vertex_indices(vertices, faces, z_lo_world, z_hi_world, dz):
    """Indices of vertices on open boundary edges or slab Z-planes."""
    n = len(vertices)
    if not n or not len(faces):
        return np.empty(0, np.int32)
    tail = faces.ravel()
    head = np.roll(faces, -1, axis=1).ravel()
    lo, hi = np.minimum(tail, head), np.maximum(tail, head)
    edge_code = lo.astype(np.int64) * np.int64(n) + hi.astype(np.int64)
    order = np.argsort(edge_code)
    sorted_code = edge_code[order]
    same_prev = np.r_[False, sorted_code[1:] == sorted_code[:-1]]
    same_next = np.r_[sorted_code[:-1] == sorted_code[1:], False]
    regular = np.zeros(len(order), bool)
    pairs = np.flatnonzero(~same_prev & same_next)
    if len(pairs):
        two_only = ~same_next[pairs + 1]
        p = pairs[two_only]
        opp = tail[order[p]] != tail[order[p + 1]]
        p = p[opp]
        regular[p] = True
        regular[p + 1] = True
    open_corners = order[~regular]
    is_border = np.zeros(n, bool)
    is_border[tail[open_corners]] = True
    is_border[head[open_corners]] = True
    tol = 1e-7 * max(abs(dz), 1.0)
    is_border |= (np.abs(vertices[:, 2] - z_lo_world) <= tol) | (
        np.abs(vertices[:, 2] - z_hi_world) <= tol
    )
    return np.flatnonzero(is_border).astype(np.int32)


def _border_vertices(vertices, faces, raw_keys, z0, z_lo_world, z_hi_world, dz):
    """Indices and rebased global keys of vertices on open boundary edges or slab Z-planes."""
    idx = _border_vertex_indices(vertices, faces, z_lo_world, z_hi_world, dz)
    if not len(idx):
        return idx, np.empty(0, dtype="U1")
    bkeys = np.array([_rebase_key(raw_keys[int(i)], z0) for i in idx])
    return idx, bkeys


def _extract_slab_direct(source, levels, tile, z0, z_lo_world, z_hi_world, dz):
    """Extract per-level welded 3D meshes and border keys directly in memory without SQLite."""
    source.validate(hashes=False)
    grid = tuple((n - 2) // tile + 1 for n in source.shape)
    acc = [[] for _ in levels]
    shape_arr = np.asarray(source.shape, dtype=np.int64) - 1
    for key in itertools.product(*(range(n) for n in grid)):
        low = np.asarray(key, dtype=np.int64) * tile
        high = np.minimum(low + tile, shape_arr)
        values, valid = source.read(low, high + 1)
        prepared = _prepare_tile(values, valid)
        if prepared[0] is None:
            continue
        minimum, maximum = prepared[1], prepared[2]
        for j, level in enumerate(levels):
            if not (minimum <= level <= maximum):
                continue
            kind, coord, pos, world, faces = _tile_mesh_packed(
                values,
                valid,
                low,
                level,
                source.origin,
                source.spacing,
                prepared=prepared,
            )
            if len(faces):
                acc[j].append((kind, coord, pos, world, faces))
    source.validate()

    for j, level in sorted(enumerate(levels), key=lambda pair: pair[1]):
        chunks = acc[j]
        if not chunks:
            continue
        acc[j] = []
        if len(chunks) == 1:
            kind_all, coord_all, pos_all, world_all, faces_all = chunks[0]
        else:
            kinds, coords, poss, worlds, faces_list = [], [], [], [], []
            offset = 0
            for kd, c, p, w, f in chunks:
                kinds.append(kd)
                coords.append(c)
                poss.append(p)
                worlds.append(w)
                faces_list.append(f + offset)
                offset += len(w)
            kind_all = np.concatenate(kinds)
            coord_all = np.concatenate(coords)
            pos_all = np.concatenate(poss)
            world_all = np.concatenate(worlds)
            faces_all = np.concatenate(faces_list)
        packable = (
            (kind_all < 4) & (coord_all >= 0).all(axis=1) & (coord_all < (1 << 20)).all(axis=1)
        )
        if packable.all():
            packed_keys = (
                (kind_all.astype(np.int64) << 60)
                | (coord_all[:, 0] << 40)
                | (coord_all[:, 1] << 20)
                | coord_all[:, 2]
            )
            _, first_idx, inv = np.unique(packed_keys, return_index=True, return_inverse=True)
            order_verts = np.argsort(first_idx)
            keep_idx = first_idx[order_verts]
            inv_perm = np.empty(len(keep_idx), dtype=np.int32)
            inv_perm[order_verts] = np.arange(len(keep_idx), dtype=np.int32)
            remap = inv_perm[inv]
        elif packable.any():
            p_idx = np.flatnonzero(packable)
            u_idx = np.flatnonzero(~packable)
            p_coord = coord_all[p_idx]
            packed_keys = (
                (kind_all[p_idx].astype(np.int64) << 60)
                | (p_coord[:, 0] << 40)
                | (p_coord[:, 1] << 20)
                | p_coord[:, 2]
            )
            _, p_first, p_inv = np.unique(packed_keys, return_index=True, return_inverse=True)
            p_first_orig = p_idx[p_first]

            u_keys = _format_lattice_keys(kind_all[u_idx], coord_all[u_idx], pos_all[u_idx])
            key_to_uid = {}
            u_first_list = []
            u_inv = np.empty(len(u_idx), dtype=np.int64)
            for loc_i, kstr in enumerate(u_keys):
                uid = key_to_uid.get(kstr)
                if uid is None:
                    uid = len(u_first_list)
                    key_to_uid[kstr] = uid
                    u_first_list.append(int(u_idx[loc_i]))
                u_inv[loc_i] = uid
            u_first_orig = np.asarray(u_first_list, dtype=np.int64)

            all_first = np.concatenate((p_first_orig, u_first_orig))
            order_verts = np.argsort(all_first)
            keep_idx = all_first[order_verts]
            inv_perm = np.empty(len(keep_idx), dtype=np.int32)
            inv_perm[order_verts] = np.arange(len(keep_idx), dtype=np.int32)
            remap = np.empty(len(kind_all), dtype=np.int32)
            remap[p_idx] = inv_perm[p_inv]
            remap[u_idx] = inv_perm[len(p_first_orig) + u_inv]
        else:
            raw_keys = _format_lattice_keys(kind_all, coord_all, pos_all)
            key_to_uid = {}
            keep_idx_list = []
            remap = np.empty(len(raw_keys), dtype=np.int32)
            for i, kstr in enumerate(raw_keys):
                uid = key_to_uid.get(kstr)
                if uid is None:
                    uid = len(keep_idx_list)
                    key_to_uid[kstr] = uid
                    keep_idx_list.append(i)
                remap[i] = uid
            keep_idx = np.asarray(keep_idx_list, dtype=np.int64)
        verts_u = np.ascontiguousarray(world_all[keep_idx], dtype=np.float64)
        if not np.array_equal(world_all, verts_u[remap]):
            raise ValueError("shared lattice vertex coordinates differ")
        kind_u = kind_all[keep_idx]
        coord_u = coord_all[keep_idx]
        pos_u = pos_all[keep_idx]
        triangles = remap[faces_all]
        v0 = verts_u[triangles[:, 0]]
        areas = (
            np.linalg.norm(
                np.cross(verts_u[triangles[:, 1]] - v0, verts_u[triangles[:, 2]] - v0), axis=1
            )
            / 2
        )
        valid_f = (
            (triangles[:, 0] != triangles[:, 1])
            & (triangles[:, 0] != triangles[:, 2])
            & (triangles[:, 1] != triangles[:, 2])
            & (areas > 0)
        )
        triangles = triangles[valid_f]
        areas = areas[valid_f]
        if not np.isfinite(areas).all():
            raise ValueError("mesh area exceeds numerical capacity")
        if not len(triangles):
            continue
        border_idx = _border_vertex_indices(verts_u, triangles, z_lo_world, z_hi_world, dz)
        bkeys_list = _format_lattice_keys(
            kind_u[border_idx], coord_u[border_idx], pos_u[border_idx], z_offset=z0
        )
        border_key = np.array(bkeys_list) if bkeys_list else np.empty(0, dtype="U1")
        yield float(level), verts_u, triangles.astype(np.int32, copy=False), border_idx, border_key


def _read_store(path, z0, z_lo_world, z_hi_world, dz):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        for level, value in db.execute("SELECT id,value FROM levels ORDER BY value").fetchall():
            rows = db.execute(
                "SELECT id,key,x,y,z FROM vertices WHERE level=? ORDER BY id", (level,)
            ).fetchall()
            if not rows:
                continue
            ids = np.array([r[0] for r in rows], np.int64)
            raw_keys = [r[1] for r in rows]
            vertices = np.array([r[2:] for r in rows], np.float64)
            fa = np.array(
                db.execute(
                    "SELECT a,b,c FROM faces WHERE level=? ORDER BY id", (level,)
                ).fetchall(),
                np.int64,
            ).reshape(-1, 3)
            if not len(fa):
                continue
            faces = np.searchsorted(ids, fa).astype(np.int32)
            border_idx, border_key = _border_vertices(
                vertices, faces, raw_keys, z0, z_lo_world, z_hi_world, dz
            )
            yield float(value), vertices, faces, border_idx, border_key
    finally:
        db.close()


def _level(recipe, k):
    side = recipe.get("surface_side", "mid")
    offset = 0.0
    if side == "recto":
        offset = -0.5 * float(recipe["hv_offset_sheets"])
    elif side == "verso":
        offset = 0.5 * float(recipe["hv_offset_sheets"])
    return k + recipe["phase"] + offset


def run_job(field, geometry, recipe, job, output, correction=None, base_source=None):
    """Extract one slab x turn-group 3D mesh job; idempotent through its done marker."""
    output = Path(output)
    done = output / "jobs" / (_job_id(job) + ".json")
    if done.exists():
        previous = json.loads(done.read_text())
        # Pieces are removed after stitching; a job whose pieces are gone runs again.
        if all((output / p).exists() for p in previous["pieces"]):
            return previous
    z0, z1, k0, k1 = job
    started = time.monotonic()
    levels = [_level(recipe, k) for k in range(k0, k1 + 1)]
    turn_of = {lv: k for k, lv in zip(range(k0, k1 + 1), levels)}
    cache = max(256 << 20, chunk_cache_floor(field, geometry))
    ctx_src = (
        nullcontext(base_source)
        if base_source is not None
        else FieldSource(field, geometry, cache_bytes=cache)
    )
    with ctx_src as base:
        source = SpiralSource(_corrected(base, recipe, correction), recipe, z0, z1)
        z_origin, dz = float(base.origin[2]), float(base.spacing[2])
        z_lo_world = z_origin + z0 * dz
        z_hi_world = z_origin + (z1 - 1) * dz
        turns, written = {}, []
        for value, vertices, faces, border_idx, border_key in _extract_slab_direct(
            source, levels, recipe["tile"], z0, z_lo_world, z_hi_world, dz
        ):
            k = turn_of[min(turn_of, key=lambda lv: abs(lv - value))]
            target = output / "pieces" / f"turn_{k}" / f"rows_{z0:05d}-{z1:05d}_{_job_id(job)}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_deterministic_npz(
                target,
                dict(
                    vertices=vertices,
                    faces=faces,
                    border_idx=border_idx,
                    border_key=border_key,
                ),
                compressed=False,
            )
            written.append(str(target.relative_to(output)))
            turns[str(k)] = dict(
                z_nodes=[z0, z1], vertices=int(len(vertices)), faces=int(len(faces))
            )
    result = dict(
        job=list(job), turns=turns, pieces=written, wall_s=round(time.monotonic() - started, 2)
    )
    done.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(done, result)
    return result


def _fill_seam_rows(valid, xyz, occupied=None, max_jump=None):
    """Safety net: fill an isolated empty row between two non-empty rows by their 3D average."""
    if occupied is None:
        occupied = valid.any(axis=1)
    rows = (1 + np.flatnonzero(~occupied[1:-1] & occupied[:-2] & occupied[2:])).tolist()
    filled = np.zeros(valid.shape, bool)
    for i in rows:
        both = valid[i - 1] & valid[i + 1]
        if max_jump is not None and both.any():
            both = both.copy()
            jump = np.linalg.norm(xyz[i + 1, both] - xyz[i - 1, both], axis=-1)
            both[np.flatnonzero(both)[jump > max_jump]] = False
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
                (
                    int((stretch_theta > 5).sum())
                    + int((stretch_z > 5).sum())
                    + int((stretch_theta < 0.2).sum())
                    + int((stretch_z < 0.2).sum())
                )
                / (len(stretch_theta) + len(stretch_z))
            ),
            5,
        )
        if len(stretch_theta) + len(stretch_z)
        else None,
        flipped_quad_share=round(float(flipped), 5),
        empty_interior_rows=empty_interior,
    )


def _pieces(output, k):
    folder = output / "pieces" / f"turn_{k}"
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("rows_*.npz")):
        a, b = map(int, path.name.split("_")[1].split("-"))
        yield path, a, b


def _deduplicate_faces(faces):
    if len(faces) <= 1:
        return faces
    a = faces[:, 0].astype(np.int64)
    b = faces[:, 1].astype(np.int64)
    c = faces[:, 2].astype(np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    a, b = lo, hi
    lo, hi = np.minimum(b, c), np.maximum(b, c)
    b, c = lo, hi
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    a, b = lo, hi
    if int(a.min()) >= 0 and int(c.max()) < (1 << 21):
        packed = (a << 42) | (b << 21) | c
        _, unique_idx = np.unique(packed, return_index=True)
    else:
        _, unique_idx = np.unique(np.stack((a, b, c), axis=1), axis=0, return_index=True)
    return faces[np.sort(unique_idx)]


def _orient_outward(vertices, faces, umbilicus):
    """Canonicalize 3D turn winding so net radial normal points away from the umbilicus."""
    if not len(faces):
        return faces
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    normals = np.cross(b - a, c - a)
    mid = (a + b + c) / 3.0
    cx, cy = _centre(umbilicus, mid[:, 2])
    radial = (normals[:, 0] * (mid[:, 0] - cx) + normals[:, 1] * (mid[:, 1] - cy)).sum()
    return faces[:, [0, 2, 1]] if radial < 0 else faces


def _weld_turn_slabs(pieces):
    """Weld per-slab 3D meshes of one turn along shared Z-slab lattice keys."""
    key_to_global = {}
    vert_chunks, face_chunks = [], []
    next_id = 0
    for path, _, _ in pieces:
        with np.load(path) as data:
            verts = data["vertices"]
            faces = data["faces"]
            border_idx = data["border_idx"]
            border_key = data["border_key"]
        n = len(verts)
        if not n or not len(faces):
            continue
        remap = np.full(n, -1, dtype=np.int64)
        new_border_idx = []
        for local_i, k in zip(border_idx.tolist(), border_key.tolist()):
            gid = key_to_global.get(k)
            if gid is None:
                gid = next_id
                key_to_global[k] = gid
                next_id += 1
                new_border_idx.append(local_i)
            remap[local_i] = gid
        if new_border_idx:
            vert_chunks.append(verts[new_border_idx])
        interior = remap < 0
        n_int = int(interior.sum())
        if n_int:
            remap[interior] = np.arange(next_id, next_id + n_int, dtype=np.int64)
            next_id += n_int
            vert_chunks.append(verts[interior])
        mapped_f = remap[faces]
        valid_f = (
            (mapped_f[:, 0] != mapped_f[:, 1])
            & (mapped_f[:, 1] != mapped_f[:, 2])
            & (mapped_f[:, 0] != mapped_f[:, 2])
        )
        if valid_f.any():
            face_chunks.append(mapped_f[valid_f])
    if not face_chunks:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int32), {}
    vertices = np.concatenate(vert_chunks, axis=0).astype(np.float64, copy=False)
    faces = _deduplicate_faces(np.concatenate(face_chunks, axis=0).astype(np.int32, copy=False))
    return vertices, faces, key_to_global


def _append_bridge_patches(
    vertices, faces, seam_idx, seam_key, bridge_patches, *, return_seam_sides=False
):
    """Weld 3D seam-cut ribbon triangles onto the native full-scroll turn mesh."""
    if not bridge_patches:
        if return_seam_sides:
            return vertices, faces, {}, {}
        return vertices, faces
    key_to_global = {k: int(i) for i, k in zip(seam_idx.tolist(), seam_key.tolist())}
    minus_keys = {}
    plus_keys = {}
    next_id = len(vertices)
    vert_chunks = [vertices]
    face_chunks = [faces]
    for patch in bridge_patches:
        b_verts, b_faces, b_keys = patch[:3]
        side = int(patch[3]) if len(patch) > 3 else 0
        if not len(b_verts) or not len(b_faces):
            continue
        remap = np.empty(len(b_verts), dtype=np.int64)
        new_verts = []
        for local_i, k in enumerate(b_keys):
            gid = key_to_global.get(k)
            if gid is None:
                gid = next_id
                key_to_global[k] = gid
                next_id += 1
                new_verts.append(b_verts[local_i])
            remap[local_i] = gid
            if side < 0:
                minus_keys[k] = gid
            elif side > 0:
                plus_keys[k] = gid
        if new_verts:
            vert_chunks.append(np.asarray(new_verts, dtype=np.float64))
        mapped_f = remap[b_faces]
        valid_f = (
            (mapped_f[:, 0] != mapped_f[:, 1])
            & (mapped_f[:, 1] != mapped_f[:, 2])
            & (mapped_f[:, 0] != mapped_f[:, 2])
        )
        if valid_f.any():
            face_chunks.append(mapped_f[valid_f].astype(np.int32))
    out_v = np.concatenate(vert_chunks, axis=0).astype(np.float64, copy=False)
    out_f = _deduplicate_faces(np.concatenate(face_chunks, axis=0).astype(np.int32, copy=False))
    if return_seam_sides:
        return out_v, out_f, minus_keys, plus_keys
    return out_v, out_f


def _prepare_turn(output, recipe, k, rows_origin):
    """Weld full-scroll 3D turn mesh, filter 3D components, and rasterise once globally."""
    output = Path(output)
    pieces = list(_pieces(output, k))
    if not pieces:
        return dict(
            turn=k,
            empty=True,
            slabs=0,
            stats=dict(kept_area_mm2=0.0, dropped_components=0, dropped_area_mm2=0.0),
        )
    raw_v, raw_f, key_to_raw = _weld_turn_slabs(pieces)
    voxel_um = recipe["geometry"]["voxel_um"]
    kept_v, kept_f, kept_areas, kept_ranks, stats_3d, vmap = _filter_3d_components(
        raw_v, raw_f, recipe["min_area_mm2"], voxel_um, return_vertex_map=True
    )
    if not len(kept_f):
        return dict(turn=k, empty=True, slabs=len(pieces), stats=stats_3d)
    seam_idx_list, seam_key_list = [], []
    for key_str, rid in key_to_raw.items():
        nid = int(vmap[rid])
        if nid >= 0:
            seam_idx_list.append(nid)
            seam_key_list.append(key_str)
    seam_idx = np.asarray(seam_idx_list, dtype=np.int32)
    seam_key = np.asarray(seam_key_list) if seam_key_list else np.empty(0, dtype="U1")
    del raw_v, raw_f, key_to_raw, vmap
    raster = rasterise(
        kept_v,
        kept_f,
        kept_areas,
        dict(recipe, min_area_mm2=0.0),
        rows_origin,
        precomputed_ranks=kept_ranks,
    )
    if raster is None:
        return dict(turn=k, empty=True, slabs=len(pieces), stats=stats_3d)
    stats = dict(raster["stats"], **stats_3d)

    r0, r1 = raster["rows"]
    xyz = raster["xyz"].astype(np.float32)
    w = cut_width(recipe["nth"])
    edges = np.concatenate((xyz[:, :w], xyz[:, -w:]), axis=1)
    occupied = np.isfinite(xyz[..., 0]).any(axis=1)

    native_dir = output / "work" / "native"
    edges_dir = output / "work" / "edges"
    native_dir.mkdir(parents=True, exist_ok=True)
    edges_dir.mkdir(parents=True, exist_ok=True)
    _write_deterministic_npz(
        native_dir / f"turn_{k}.npz",
        dict(
            rows=np.array([r0, r1], dtype=np.int64),
            xyz=xyz,
            vertices_xyz=kept_v,
            faces=kept_f,
            seam_idx=seam_idx,
            seam_key=seam_key,
        ),
        compressed=False,
    )
    _write_deterministic_npz(
        edges_dir / f"turn_{k}.npz",
        dict(
            rows=np.array([r0, r1], dtype=np.int64),
            edges=edges,
            occupied=occupied,
        ),
        compressed=False,
    )
    return dict(turn=k, empty=False, slabs=len(pieces), rows=[r0, r1], stats=stats)


def _read_turn_edges(output, k, lo, hi, width):
    xyz = np.full((hi - lo, 2 * width, 3), np.nan)
    occupied = np.zeros(hi - lo, bool)
    path = Path(output) / "work" / "edges" / f"turn_{k}.npz"
    if not path.is_file():
        return xyz, occupied
    with np.load(path) as data:
        a, b = (int(v) for v in data["rows"])
        first, last = max(lo, a), min(hi, b)
        if first < last:
            src, dst = slice(first - a, last - a), slice(first - lo, last - lo)
            part = data["edges"][src]
            occupied[dst] = data["occupied"][src]
            np.copyto(xyz[dst], part, where=np.isfinite(part[..., :1]))
    return xyz, occupied


def _cut_slab(field, geometry, recipe, output, start, stop, correction=None, base_source=None):
    """Use the full-scroll native flanks to recover 2D cut columns and 3D seam-bridge ribbons."""
    nz = geometry["shape_zyx"][0]
    dz = float(geometry["spacing_xyz"][2])
    # One halo row for inter-row faces, one more for the legacy empty-row interpolation.
    lo, hi = max(0, start - 2), min(nz, stop + 2)
    w, h = cut_width(recipe["nth"]), recipe["h"]
    k0, k1 = recipe["turns"]
    order = range(k0, k1 + 1) if h == 1 else range(k1, k0 - 1, -1)
    pairs, grids, native = [], [], []
    previous = None
    max_jump = 8.0 * dz
    for k in order:
        edges, occupied = _read_turn_edges(output, k, lo, hi, w)
        # Include legacy interpolations in face checks; only occupied native rows can anchor a cut.
        _fill_seam_rows(np.isfinite(edges[..., 0]), edges, occupied, max_jump=max_jump)
        if previous is not None:
            tail, tail_native = previous
            both = tail_native & occupied & np.isfinite(edges[:, :w, 0]).any(axis=1)
            if both.any():
                pairs.append((k - h, k))
                grids.append(np.concatenate((tail, edges[:, :w]), axis=1))
                native.append(both)
        previous = edges[:, w:], occupied & np.isfinite(edges[:, w:, 0]).any(axis=1)
    if not pairs:
        return {}, {}
    cache = max(64 << 20, chunk_cache_floor(field, geometry))
    owned = (start - lo, min(stop, nz - 1) - lo)
    ctx_src = (
        nullcontext(base_source)
        if base_source is not None
        else FieldSource(field, geometry, cache_bytes=cache)
    )
    with ctx_src as raw:
        source = _corrected(raw, recipe, correction)
        z = source.origin[2] + np.arange(lo, hi) * source.spacing[2]
        centres = np.column_stack(_centre(recipe["umbilicus"], z))
        grids = np.stack(grids)
        added, pair_bridges = recover_cuts(
            source,
            recipe,
            lo,
            centres,
            [_level(recipe, k) for _, k in pairs],
            grids,
            np.stack(native),
            return_meshes=True,
            owned_cells=owned,
        )
    core = slice(start - lo, stop - lo)
    updates = {}
    bridges = {}
    for i, (left, right) in enumerate(pairs):
        for k, offset, base_col in ((left, 0, recipe["nth"] - w), (right, w, 0)):
            row, col = np.nonzero(added[i, core, offset : offset + w])
            if len(row):
                updates.setdefault(k, []).append(
                    (start + row, base_col + col, grids[i, start - lo + row, offset + col])
                )
        for left_patch, right_patch in pair_bridges[i]:
            if len(left_patch[1]):
                bridges.setdefault(left, []).append((*left_patch, -1))
            if len(right_patch[1]):
                bridges.setdefault(right, []).append((*right_patch, 1))
    return updates, bridges


def _grid_layout(recipe):
    if recipe.get("grid_layout") == "catalog":
        return GridLayout.from_metadata({METADATA_KEY: recipe["orientation"]})
    return GridLayout.spiral()


def stitch_turn(output, recipe, k, rows_origin, cut_updates=(), bridge_patches=(), slabs=1):
    """Finalize turns/turn_<k>/: true 3D surface.npz + tiled 2D cylindrical tifxyz."""
    output = Path(output)
    native_path = output / "work" / "native" / f"turn_{k}.npz"
    if not native_path.is_file():
        return None
    with np.load(native_path) as data:
        r0, r1 = (int(v) for v in data["rows"])
        xyz = data["xyz"].astype(np.float64)
        vertices_3d = data["vertices_xyz"].astype(np.float64)
        faces_3d = data["faces"].astype(np.int32)
        seam_idx = data["seam_idx"]
        seam_key = data["seam_key"]
    nth = recipe["nth"]
    valid = np.isfinite(xyz[..., 0])
    seam_rows, interpolated = _fill_seam_rows(valid, xyz, max_jump=8.0 * float(rows_origin[1]))
    recovered = np.zeros(valid.shape, bool)
    for rows, cols, points in cut_updates:
        indices = (rows - r0, cols)
        if np.isfinite(xyz[indices]).any():
            raise ValueError("cut repair would replace an existing XYZ")
        xyz[indices] = points
        recovered[indices] = True
    valid = np.isfinite(xyz[..., 0])
    qc = turn_qc(xyz, valid, recipe, rows_origin, recovered=recovered if cut_updates else None)

    minus_keys, plus_keys = {}, {}
    if bridge_patches:
        vertices_3d, faces_3d, minus_keys, plus_keys = _append_bridge_patches(
            vertices_3d,
            faces_3d,
            seam_idx,
            seam_key,
            bridge_patches,
            return_seam_sides=True,
        )
        vertices_3d, faces_3d, _, _, _, vmap = _filter_3d_components(
            vertices_3d,
            faces_3d,
            recipe["min_area_mm2"],
            recipe["geometry"]["voxel_um"],
            return_vertex_map=True,
        )
        minus_keys = {ks: int(vmap[idx]) for ks, idx in minus_keys.items() if vmap[idx] >= 0}
        plus_keys = {ks: int(vmap[idx]) for ks, idx in plus_keys.items() if vmap[idx] >= 0}
    faces_3d = _orient_outward(vertices_3d, faces_3d, recipe["umbilicus"])
    if recipe.get("turns_per_sheet", 1) > 1:
        m_items = sorted(minus_keys.items())
        p_items = sorted(plus_keys.items())
        _write_deterministic_npz(
            output / "work" / "native" / f"seam_{k}.npz",
            dict(
                minus_idx=np.array([v for _, v in m_items], dtype=np.int32),
                minus_key=np.array([ks for ks, _ in m_items]) if m_items else np.empty(0, "U1"),
                plus_idx=np.array([v for _, v in p_items], dtype=np.int32),
                plus_key=np.array([ks for ks, _ in p_items]) if p_items else np.empty(0, "U1"),
            ),
            compressed=False,
        )

    voxel_um = float(recipe["geometry"]["voxel_um"])
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)
    scale = voxel_um / out_um
    scaled = (xyz * voxel_um - origin_um) / out_um
    out = np.where(valid[..., None], scaled, -1.0).astype(np.float32)

    orient_meta = dict(recipe["orientation"]) if recipe.get("grid_layout") == "catalog" else None
    layout = _grid_layout(recipe)
    out_grid = layout.apply(out)
    valid_grid = layout.apply(valid)
    recovered_grid = layout.apply(recovered)
    interpolated_grid = layout.apply(interpolated)

    folder = output / "turns" / f"turn_{k}"
    folder.mkdir(parents=True, exist_ok=True)
    _write_deterministic_npz(
        folder / "surface.npz",
        dict(vertices_xyz=vertices_3d, faces=faces_3d),
        compressed=True,
    )
    for i, axis in enumerate("xyz"):
        _write_tiled_tiff(folder / f"{axis}.tif", out_grid[..., i], fill=-1.0)
    _write_tiled_tiff(folder / "mask.tif", np.where(valid_grid, 255, 0).astype(np.uint8), fill=0)
    _write_tiled_tiff(folder / "cut_recovered.tif", recovered_grid.astype(np.uint8), fill=0)
    if interpolated_grid.any():
        _write_tiled_tiff(folder / "interp_mask.tif", interpolated_grid.astype(np.uint8), fill=0)
    if valid_grid.any():
        pts_out = out_grid[valid_grid]
        bbox = [
            [float(v) for v in pts_out.min(0)],
            [float(v) for v in pts_out.max(0)],
        ]
    else:
        bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    row_pitch = rows_origin[1] * scale
    col_pitch = 2 * np.pi * (qc["pre_recovery_radius_um_p50"] or 0) / out_um / nth
    meta = dict(
        format="tifxyz",
        type="seg",
        uuid=f"spiral-turn-{k}",
        shape_yx=[int(out_grid.shape[0]), int(out_grid.shape[1])],
        dtype="float32",
        bbox=bbox,
        scale=[1 / col_pitch if col_pitch > 0 else 1.0, 1 / row_pitch],
        scale_convention="[column,row] grid cells per output voxel; columns at the pre-recovery median radius",
        coordinate_units=f"output voxels of {recipe['output_voxel_um']} um",
        output_origin_xyz_um=[float(v) for v in origin_um],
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
        surface_3d=dict(vertices=int(len(vertices_3d)), faces=int(len(faces_3d))),
        seam_rows_interpolated=[r0 + i for i in seam_rows],
        cut_recovered_nodes=int(recovered.sum()),
        slabs=int(slabs),
        qc=qc,
        physical_acceptance=False,
    )
    if orient_meta is not None:
        meta[METADATA_KEY] = orient_meta
    if recipe.get("surface_side", "mid") != "mid":
        meta["surface_side"] = recipe["surface_side"]
        meta["hv_offset_sheets"] = float(recipe["hv_offset_sheets"])
    atomic_json(folder / "meta.json", meta)
    tracked = (
        "x.tif",
        "y.tif",
        "z.tif",
        "mask.tif",
        "cut_recovered.tif",
        "surface.npz",
        "meta.json",
    )
    return dict(
        turn=k,
        rows=[r0, r1],
        files={n: file_sha(folder / n) for n in tracked},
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
    meta_a = json.loads((a / "meta.json").read_text())
    meta_b = json.loads((b / "meta.json").read_text())
    ma, mb = meta_a["grid"]["rows"], meta_b["grid"]["rows"]
    lo, hi = max(ma[0], mb[0]), min(ma[1], mb[1])
    if lo >= hi:
        return None
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)

    def radius(p, meta_p):
        rows = meta_p["grid"]["rows"]
        layout = GridLayout.from_metadata(meta_p)
        sl = slice(lo - rows[0], hi - rows[0])
        x, y, z = (
            layout.apply(tifffile.imread(p / f"{n}.tif"))[sl].astype(np.float64) for n in "xyz"
        )
        mask_path = p / "mask.tif"
        if mask_path.is_file():
            ok = layout.apply(tifffile.imread(mask_path))[sl] != 0
        else:
            ok = (x >= 0) & (y >= 0) & (z >= 0)
        wx = (x * out_um + origin_um[0]) / um
        wy = (y * out_um + origin_um[1]) / um
        wz = (z * out_um + origin_um[2]) / um
        cx, cy = _centre(recipe["umbilicus"], wz)
        return np.hypot(wx - cx, wy - cy), ok

    ra, oa = radius(a, meta_a)
    rb, ob = radius(b, meta_b)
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


def _weld_sheet_meshes(src_root, seam_dir, turns, umbilicus):
    """Weld per-turn 3D surface.npz meshes across internal theta=0 cut seams."""
    turn_verts = {}
    turn_faces = {}
    turn_minus = {}
    turn_plus = {}
    for t in turns:
        with np.load(src_root / f"turn_{t}" / "surface.npz") as z:
            turn_verts[t] = np.asarray(z["vertices_xyz"], np.float64)
            turn_faces[t] = np.asarray(z["faces"], np.int32)
        seam_path = seam_dir / f"seam_{t}.npz"
        if seam_path.is_file():
            with np.load(seam_path) as sz:
                turn_minus[t] = dict(zip(sz["minus_key"].tolist(), sz["minus_idx"].tolist()))
                turn_plus[t] = dict(zip(sz["plus_key"].tolist(), sz["plus_idx"].tolist()))
        else:
            turn_minus[t] = {}
            turn_plus[t] = {}

    global_v = []
    face_chunks = []
    coord_updates = []
    next_id = 0
    prev_minus = {}
    for j, t in enumerate(turns):
        v_t = turn_verts[t]
        f_t = turn_faces[t]
        remap = np.full(len(v_t), -1, dtype=np.int64)
        if j > 0 and prev_minus:
            for ks, li in turn_plus[t].items():
                gid = prev_minus.get(ks)
                if gid is not None and 0 <= li < len(v_t) and remap[li] < 0:
                    remap[li] = gid
                    coord_updates.append((gid, v_t[li]))
        unmatched = remap < 0
        n_new = int(unmatched.sum())
        if n_new:
            remap[unmatched] = np.arange(next_id, next_id + n_new, dtype=np.int64)
            next_id += n_new
            global_v.append(v_t[unmatched])
        if len(f_t):
            mapped = remap[f_t]
            ok_f = (
                (mapped[:, 0] != mapped[:, 1])
                & (mapped[:, 1] != mapped[:, 2])
                & (mapped[:, 0] != mapped[:, 2])
            )
            if ok_f.any():
                face_chunks.append(mapped[ok_f].astype(np.int32))
        prev_minus = {
            ks: int(remap[li])
            for ks, li in turn_minus[t].items()
            if 0 <= li < len(remap) and remap[li] >= 0
        }
    if not face_chunks or not global_v:
        return np.empty((0, 3), np.float64), np.empty((0, 3), np.int32), 0
    verts_out = np.concatenate(global_v, axis=0).astype(np.float64, copy=False)
    for gid, v_plus in coord_updates:
        verts_out[gid] = 0.5 * (verts_out[gid] + v_plus)
    faces_out = _deduplicate_faces(np.concatenate(face_chunks, axis=0).astype(np.int32, copy=False))
    faces_out = _orient_outward(verts_out, faces_out, umbilicus).astype(np.int32, copy=False)
    return verts_out, faces_out, len(coord_updates)


def _write_combined_sheets(
    output, recipe, stitched, rows_origin, *, src_dir="turns", dest_dir="sheets"
):
    """Combine contiguous turns into multi-turn sheets across theta=0 seams."""
    import tifffile

    output = Path(output)
    src_root = output / src_dir
    dest_root = output / dest_dir
    seam_dir = output / "work" / "native"
    is_spliced = src_dir == "turns_spliced"
    h = int(recipe["h"])
    nth = int(recipe["nth"])
    m = int(recipe["turns_per_sheet"])
    layout = _grid_layout(recipe)
    orient_meta = dict(recipe["orientation"]) if recipe.get("grid_layout") == "catalog" else None

    present = sorted(int(s["turn"]) for s in stitched)
    chain = present if h == 1 else list(reversed(present))
    runs = []
    for t in chain:
        if not runs or t - runs[-1][-1] != h:
            runs.append([t])
        else:
            runs[-1].append(t)

    run_list = list(reversed(runs)) if layout.reverse_columns else runs
    chunks = []
    for run_turns in run_list:
        if layout.reverse_columns:
            end = len(run_turns)
            while end > 0:
                start = max(0, end - m)
                chunks.append(run_turns[start:end])
                end = start
        else:
            for start in range(0, len(run_turns), m):
                chunks.append(run_turns[start : start + m])

    voxel_um = float(recipe["geometry"]["voxel_um"])
    out_um = float(recipe["output_voxel_um"])
    origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)
    scale = voxel_um / out_um

    dest_root.mkdir(parents=True, exist_ok=True)
    per_sheet = []
    for idx, chunk in enumerate(chunks):
        metas = {}
        turn_arrays = {}
        for t in chunk:
            t_dir = src_root / f"turn_{t}"
            meta_t = json.loads((t_dir / "meta.json").read_text())
            t_layout = GridLayout.from_metadata(meta_t)
            xyz_t = np.stack(
                [
                    t_layout.apply(tifffile.imread(t_dir / f"{ax}.tif").astype(np.float32))
                    for ax in "xyz"
                ],
                axis=-1,
            )
            mask_path = t_dir / "mask.tif"
            if mask_path.is_file():
                valid_t = t_layout.apply(tifffile.imread(mask_path)) != 0
            else:
                sentinel = float(meta_t.get("invalid_xyz_sentinel", -1.0))
                valid_t = (xyz_t != sentinel).any(-1) & np.isfinite(xyz_t).all(-1)
            rec_path = t_dir / "cut_recovered.tif"
            rec_t = (
                t_layout.apply(tifffile.imread(rec_path)) != 0
                if rec_path.is_file()
                else np.zeros(valid_t.shape, bool)
            )
            interp_path = t_dir / "interp_mask.tif"
            interp_t = (
                t_layout.apply(tifffile.imread(interp_path)) != 0
                if interp_path.is_file()
                else np.zeros(valid_t.shape, bool)
            )
            splice_path = t_dir / "splice_mask.tif"
            splice_t = (
                t_layout.apply(tifffile.imread(splice_path).astype(np.uint8))
                if splice_path.is_file()
                else np.zeros(valid_t.shape, np.uint8)
            )
            metas[t] = meta_t
            turn_arrays[t] = (xyz_t, valid_t, rec_t, interp_t, splice_t)

        r0_all = min(int(metas[t]["grid"]["rows"][0]) for t in chunk)
        r1_all = max(int(metas[t]["grid"]["rows"][1]) for t in chunk)
        nrows = r1_all - r0_all
        ncols = len(chunk) * nth
        combined_out = np.full((nrows, ncols, 3), -1.0, dtype=np.float32)
        combined_valid = np.zeros((nrows, ncols), dtype=bool)
        combined_rec = np.zeros((nrows, ncols), dtype=bool)
        combined_interp = np.zeros((nrows, ncols), dtype=bool)
        combined_splice = np.zeros((nrows, ncols), dtype=np.uint8)
        for j, t in enumerate(chunk):
            r0_t, r1_t = (int(v) for v in metas[t]["grid"]["rows"])
            r_sl = slice(r0_t - r0_all, r1_t - r0_all)
            c_sl = slice(j * nth, (j + 1) * nth)
            xyz_t, valid_t, rec_t, interp_t, splice_t = turn_arrays[t]
            combined_out[r_sl, c_sl] = xyz_t
            combined_valid[r_sl, c_sl] = valid_t
            combined_rec[r_sl, c_sl] = rec_t
            combined_interp[r_sl, c_sl] = interp_t
            combined_splice[r_sl, c_sl] = splice_t

        combined_world = (combined_out.astype(np.float64) * out_um + origin_um) / voxel_um
        combined_world[~combined_valid] = np.nan
        qc = turn_qc(
            combined_world,
            combined_valid,
            recipe,
            rows_origin,
            recovered=combined_rec if (not is_spliced and combined_rec.any()) else None,
        )

        any_spliced = is_spliced and any(
            (metas[t].get("splice") or {}).get("spliced_nodes", 0) > 0 for t in chunk
        )
        if any_spliced:
            from .spiral_sheets import grid_mesh

            verts_out, faces_out, _ = grid_mesh(combined_world)
            faces_out = _orient_outward(verts_out, faces_out, recipe["umbilicus"]).astype(
                np.int32, copy=False
            )
            welded_vertices = 0
        else:
            verts_out, faces_out, welded_vertices = _weld_sheet_meshes(
                src_root, seam_dir, chunk, recipe["umbilicus"]
            )

        ordered_turns = list(reversed(chunk)) if layout.reverse_columns else list(chunk)
        raw_ranges = [[j * nth, (j + 1) * nth] for j in range(len(chunk))]
        col_ranges = layout.column_ranges(raw_ranges, ncols)
        name = f"sheet_{idx:03d}_turns_{ordered_turns[0]}_{ordered_turns[-1]}"
        sheet_dir = dest_root / name
        sheet_dir.mkdir(parents=True, exist_ok=True)
        _write_deterministic_npz(
            sheet_dir / "surface.npz",
            dict(vertices_xyz=verts_out, faces=faces_out),
            compressed=True,
        )

        out_grid = layout.apply(combined_out)
        valid_grid = layout.apply(combined_valid)
        rec_grid = layout.apply(combined_rec)
        interp_grid = layout.apply(combined_interp)
        splice_grid = layout.apply(combined_splice)
        for i, axis in enumerate("xyz"):
            _write_tiled_tiff(sheet_dir / f"{axis}.tif", out_grid[..., i], fill=-1.0)
        _write_tiled_tiff(
            sheet_dir / "mask.tif", np.where(valid_grid, 255, 0).astype(np.uint8), fill=0
        )
        if is_spliced:
            _write_tiled_tiff(sheet_dir / "splice_mask.tif", splice_grid, fill=0)
        else:
            _write_tiled_tiff(sheet_dir / "cut_recovered.tif", rec_grid.astype(np.uint8), fill=0)
        if interp_grid.any():
            _write_tiled_tiff(sheet_dir / "interp_mask.tif", interp_grid.astype(np.uint8), fill=0)

        if valid_grid.any():
            pts_out = out_grid[valid_grid]
            bbox = [[float(v) for v in pts_out.min(0)], [float(v) for v in pts_out.max(0)]]
        else:
            bbox = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        row_pitch = rows_origin[1] * scale
        col_pitch = 2 * np.pi * (qc["pre_recovery_radius_um_p50"] or 0) / out_um / nth
        meta = dict(
            format="tifxyz",
            type="seg",
            uuid=f"spiral-sheet-{idx:03d}" + ("_spliced" if is_spliced else ""),
            shape_yx=[int(out_grid.shape[0]), int(out_grid.shape[1])],
            dtype="float32",
            bbox=bbox,
            scale=[1 / col_pitch if col_pitch > 0 else 1.0, 1 / row_pitch],
            scale_convention="[column,row] grid cells per output voxel; columns at the pre-recovery median radius",
            coordinate_units=f"output voxels of {recipe['output_voxel_um']} um",
            output_origin_xyz_um=[float(v) for v in origin_um],
            invalid_xyz_sentinel=-1.0,
            turn=int(ordered_turns[0]),
            sheet_index=int(idx),
            level_s=float(_level(recipe, ordered_turns[0])),
            h=recipe["h"],
            sheet_step=recipe["sheet_step"],
            turns_per_sheet=int(m),
            component_winding_ids=[int(t) for t in ordered_turns],
            component_levels_s=[float(_level(recipe, t)) for t in ordered_turns],
            turn_column_ranges=col_ranges,
            grid=dict(
                rows=[int(r0_all), int(r1_all)],
                rows_description="field Z node index (global), Z = origin_z + row * spacing_z",
                columns=int(ncols),
                nth=int(nth),
                columns_description="concatenated theta turns across theta = 0 seams",
            ),
            surface_3d=dict(vertices=int(len(verts_out)), faces=int(len(faces_out))),
            welded_seam_vertices=int(welded_vertices),
            qc=qc,
            physical_acceptance=False,
        )
        if orient_meta is not None:
            meta[METADATA_KEY] = orient_meta
        if recipe.get("surface_side", "mid") != "mid":
            meta["surface_side"] = recipe["surface_side"]
            meta["hv_offset_sheets"] = float(recipe["hv_offset_sheets"])
        atomic_json(sheet_dir / "meta.json", meta)
        tracked = ["x.tif", "y.tif", "z.tif", "mask.tif", "surface.npz", "meta.json"]
        tracked.append("splice_mask.tif" if is_spliced else "cut_recovered.tif")
        per_sheet.append(
            dict(
                sheet=int(idx),
                name=name,
                turns=[int(t) for t in ordered_turns],
                turn_column_ranges=col_ranges,
                rows=[int(r0_all), int(r1_all)],
                columns=int(ncols),
                welded_seam_vertices=int(welded_vertices),
                files={fn: file_sha(sheet_dir / fn) for fn in tracked},
                qc=qc,
            )
        )
    return per_sheet


def _splice_settings(settings):
    from .spiral_patches import SPLICE_DEFAULTS

    cfg = dict(SPLICE_DEFAULTS, **(settings or {}))
    unknown = set(cfg) - set(SPLICE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown splice settings: {sorted(unknown)}")
    for name in ("erosion_cells", "blend_cells"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"splice {name} must be a non-negative integer")
    cfg["max_distance_um"] = _positive(cfg["max_distance_um"], "splice_max_distance_um")
    frac = _positive(cfg["min_quad_fraction"], "splice_min_quad_fraction")
    if frac > 1.0:
        raise ValueError("splice_min_quad_fraction must be in (0, 1]")
    cfg["min_quad_fraction"] = frac
    return cfg


def extract_spiral(
    request,
    turns,
    output,
    *,
    workers=1,
    turn_workers=None,
    validate_hashes=True,
    resume=False,
    keep_pieces=False,
    correction=None,
    splice_patches=None,
    splice_settings=None,
    splice_frame=None,
    ct=None,
):
    """Extract turns K0..K1 (inclusive) as one 3D surface + cylindrical tifxyz per turn.

    ``correction`` is an optional loaded field correction (``correction_workflow.
    load_correction``): every read then returns ``W + sheet_step * c``, so the turn is the
    level set of ``S + c``. Its sha256 and evaluating code enter the recipe, so resume
    refuses an output written with another correction or without one.

    ``splice_patches`` optionally supplies verified ``tifxyz`` patch directories; after
    the turns are written, satisfied patches are snapped onto a parallel
    ``turns_spliced/`` variant while leaving ``turns/`` untouched.

    ``ct`` is an optional ``(ct_line, step_um, identity)`` tuple used when
    ``request['phase'] == 'auto'`` to estimate the sheet phase from CT before extraction.
    """
    if (
        type(resume) is not bool
        or type(validate_hashes) is not bool
        or type(workers) is not int
        or workers < 1
        or (turn_workers is not None and (type(turn_workers) is not int or turn_workers < 1))
    ):
        raise ValueError("invalid spiral run settings")
    if not isinstance(request, dict) or not {"field", "geometry"} <= request.keys():
        raise ValueError("spiral recipe requires field and geometry")
    output = Path(output)
    if output.is_symlink():
        raise ValueError("spiral output cannot be a symlink")
    loaded_splice = None
    splice_cfg = None
    phase_calibration = None
    init_cache = max(256 << 20, chunk_cache_floor(request["field"], request["geometry"]))
    source = FieldSource(request["field"], request["geometry"], cache_bytes=init_cache)
    try:
        source.validate()
        if request.get("phase") == "auto":
            if ct is None:
                raise ValueError("phase='auto' requires CT source (--source or --scroll)")
            from .spiral_calibration import DEFAULTS as CAL_DEFAULTS, phase_from_ct

            prelim = spiral_recipe(dict(request, phase=0.5), source, list(turns))
            eval_source = (
                _CorrectedView(source, correction, prelim["sheet_step"])
                if correction is not None
                else source
            )
            phase_val, phase_report = phase_from_ct(
                eval_source,
                prelim["umbilicus"],
                prelim["h"],
                prelim["sheet_step"],
                ct[0],
                ct[1],
                CAL_DEFAULTS,
            )
            if phase_val is None:
                raise ValueError(
                    "automatic CT phase calibration was unusable: "
                    + str(phase_report.get("reason", "low coherence"))
                )
            phase_calibration = dict(phase_report, ct=ct[2])
            request = dict(request, phase=phase_val)
        recipe = spiral_recipe(request, source, list(turns))
        if correction is not None:
            recipe["correction"] = _correction_entry(correction)
        if splice_patches is not None:
            from . import spiral_patches as sp

            splice_cfg = _splice_settings(splice_settings)
            frame = splice_frame or {}
            loaded_splice = sp.load_patches(
                splice_patches,
                recipe["geometry"]["voxel_um"],
                patch_voxel_um=frame.get("voxel_um"),
                patch_origin_xyz_um=frame.get("origin_xyz_um"),
                erosion_cells=splice_cfg["erosion_cells"],
            )
            recipe["splice"] = dict(
                patches=sp.patches_identity(loaded_splice),
                settings=splice_cfg,
                code_sha256=file_sha(Path(__file__).with_name("spiral_patches.py")),
            )
        nz = source.shape[0]
        rows_origin = (float(source.origin[2]), float(source.spacing[2]))
        source.validate(hashes=validate_hashes)
        if workers > 1:
            source.close()
            source = None

        recipe_path = output / "SPIRAL_RECIPE.json"
        if resume:
            if not recipe_path.exists() or json.loads(recipe_path.read_text()) != recipe:
                raise ValueError("resume requires the identical spiral recipe in the same output")
        else:
            output.mkdir(parents=False, exist_ok=False)
            atomic_json(recipe_path, recipe)
        (output / "SPIRAL.json").unlink(missing_ok=True)
        shutil.rmtree(output / "work", ignore_errors=True)
        started = time.monotonic()
        jobs = _jobs(recipe, nz)
        field, geometry = request["field"], request["geometry"]
        k0, k1 = recipe["turns"]
        um = recipe["geometry"]["voxel_um"]

        def run_all(slab_pool, turn_pool):
            nonlocal source

            def each(pool, function, items):
                if pool is None:
                    return [function(*item) for item in items]
                return [f.result() for f in [pool.submit(function, *item) for item in items]]

            base_src = source if slab_pool is None else None
            job_suffix = (base_src,) if base_src is not None else ()
            results = each(
                slab_pool,
                run_job,
                [(field, geometry, recipe, job, output, correction) + job_suffix for job in jobs],
            )
            prepared = {
                p["turn"]: p
                for p in each(
                    turn_pool,
                    _prepare_turn,
                    [(output, recipe, k, rows_origin) for k in range(k0, k1 + 1)],
                )
            }
            patches, bridges = {}, {}
            if k0 < k1 and field.get("support_policy") != "stored":
                slabs = [
                    (
                        field,
                        geometry,
                        recipe,
                        output,
                        z,
                        min(z + recipe["slab"], nz),
                        correction,
                    )
                    + job_suffix
                    for z in range(0, nz, recipe["slab"])
                ]
                for updates, slab_bridges in each(slab_pool, _cut_slab, slabs):
                    for k, parts in updates.items():
                        patches.setdefault(k, []).extend(parts)
                    for k, parts in slab_bridges.items():
                        bridges.setdefault(k, []).extend(parts)
            if source is not None:
                source.close()
                source = None
            turn_tasks = [
                (
                    output,
                    recipe,
                    k,
                    rows_origin,
                    patches.get(k, ()),
                    bridges.get(k, ()),
                    prepared[k]["slabs"],
                )
                for k in range(k0, k1 + 1)
                if not prepared[k]["empty"]
            ]
            stitched = [s for s in each(turn_pool, stitch_turn, turn_tasks) if s is not None]
            present = {s["turn"] for s in stitched}
            pairs = each(
                slab_pool,
                _pair_gap,
                [(output, recipe, k, um) for k in sorted(present) if k + 1 in present],
            )
            return results, prepared, stitched, pairs

        eff_turn_workers = workers if turn_workers is None else turn_workers
        if workers == 1 and eff_turn_workers == 1:
            _, prepared, stitched, pairs = run_all(None, None)
        else:
            import multiprocessing

            ctx = multiprocessing.get_context("spawn")
            with ExitStack() as stack:
                slab_pool = (
                    stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=ctx))
                    if workers > 1
                    else None
                )
                if eff_turn_workers == 1:
                    turn_pool = None
                elif eff_turn_workers == workers:
                    turn_pool = slab_pool
                else:
                    turn_pool = stack.enter_context(
                        ProcessPoolExecutor(max_workers=eff_turn_workers, mp_context=ctx)
                    )
                _, prepared, stitched, pairs = run_all(slab_pool, turn_pool)
    finally:
        if source is not None:
            source.close()
    if not keep_pieces:
        shutil.rmtree(output / "pieces", ignore_errors=True)
    spliced_report = None
    if loaded_splice is not None:
        from . import spiral_patches as sp

        if stitched:
            spliced_report = sp.splice_turns(
                output,
                recipe,
                loaded_splice,
                max_distance_um=splice_cfg["max_distance_um"],
                min_quad_fraction=splice_cfg["min_quad_fraction"],
                blend_cells=splice_cfg["blend_cells"],
            )
        else:
            spliced_report = dict(
                patches=[
                    dict(id=p["id"], status="NO_TURNS", accepted_components=0, components=[])
                    for p in loaded_splice
                ],
                spliced_nodes_total=0,
                blended_nodes_total=0,
                turns=[],
            )
    per_sheet = None
    if recipe.get("turns_per_sheet", 1) > 1:
        if stitched:
            per_sheet = _write_combined_sheets(
                output, recipe, stitched, rows_origin, src_dir="turns", dest_dir="sheets"
            )
            if loaded_splice is not None:
                spliced_sheets = _write_combined_sheets(
                    output,
                    recipe,
                    stitched,
                    rows_origin,
                    src_dir="turns_spliced",
                    dest_dir="sheets_spliced",
                )
                if isinstance(spliced_report, dict):
                    spliced_report["sheets"] = spliced_sheets
        else:
            per_sheet = []
            if isinstance(spliced_report, dict):
                spliced_report["sheets"] = []
    shutil.rmtree(output / "work", ignore_errors=True)
    all_stats = [p["stats"] for p in prepared.values()]
    folds = (
        "nodes",
        "multi_hit_nodes",
        "multi_hit_sep_lt10um",
        "multi_hit_sep_10_80um",
        "multi_hit_sep_gt80um",
    )
    for turn in stitched:
        st = prepared[turn["turn"]]["stats"]
        counts = {f: int(st.get(f, 0)) for f in folds}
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
        kept_area_mm2=round(sum(s["kept_area_mm2"] for s in all_stats), 3),
        dropped_components=sum(s["dropped_components"] for s in all_stats),
        dropped_area_mm2=round(sum(s["dropped_area_mm2"] for s in all_stats), 3),
        seam_rows_interpolated=sum(s["seam_rows"] for s in stitched),
        cut_recovered_nodes=sum(s["cut_recovered_nodes"] for s in stitched),
        per_turn=stitched,
        pairs=[p for p in pairs if p is not None],
        wall_s=round(time.monotonic() - started, 1),
        ignored_range_keys=sorted(set(request) & set(RANGE_ONLY_KEYS)),
        correction=None
        if correction is None
        else dict(sha256=correction.sha256, status=getattr(correction, "status", None)),
        **(dict(spliced=spliced_report) if spliced_report is not None else {}),
        **(dict(phase_calibration=phase_calibration) if phase_calibration is not None else {}),
        **(
            dict(
                turns_per_sheet=recipe["turns_per_sheet"],
                sheets_written=len(per_sheet or ()),
                per_sheet=per_sheet or [],
            )
            if recipe.get("turns_per_sheet", 1) > 1
            else {}
        ),
        physical_acceptance=False,
    )
    atomic_json(output / "SPIRAL.json", result)
    return result
