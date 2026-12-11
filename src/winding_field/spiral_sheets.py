"""Spiral turns as flattenable single-level bundles (``export-sheets`` on ``extract-spiral``).

An ``extract-spiral`` turn is a tifxyz on a cylindrical theta x Z grid: a usable image,
but not a flattening (on PHerc0175A most of its area is stretched or sheared by more
than 10 %). Here every turn becomes a single-level bundle, the way ``cut-range`` pieces
are, and ``export-sheets`` flattens it on the default route (Flatboi SLIM, sheet scope).

A turn is triangulated as its grid: every cell with four written corners gives two
triangles, oriented so that the normal points outward (theta x Z). Turns are open at
theta = 0, as ``extract-spiral`` writes them. Before import the triangles are collapsed
to ``1/decimate`` of their number (libigl qslim): a PHerc0175A turn has ~30 M grid
triangles, and importing them took over 40 minutes before flattening started; 1/9 kept
the surface within 2.5 um (p99). The receipt measures that deviation for every turn.

The bundle's level value 0.0 is a storage slot: the turn and its level ``s`` are in
``SPIRAL-PIECES.json``.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from .util import atomic_json, file_sha

SCHEMA = "winding-spiral-pieces-v1"
DEFAULT_DECIMATE = 9
# Same keys as range_pieces.GEOMETRY_KEYS / flattening/native_export.py:GEOMETRY_KEYS.
GEOMETRY_KEYS = ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step")


def _json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _spiral_source(path):
    """``(root, variant, selection)`` for a spiral output, variant directory, or piece folder."""
    path = Path(path)
    if (path / "SPIRAL_RECIPE.json").is_file():
        variant = "sheets" if _json(path / "SPIRAL.json").get("per_sheet") else "turns"
        return path, variant, None
    if (
        path.name in ("turns", "turns_spliced", "sheets", "sheets_spliced")
        and (path.parent / "SPIRAL_RECIPE.json").is_file()
    ):
        return path.parent, path.name, None
    meta = _json(path / "meta.json")
    root = path.parent.parent
    if (
        path.parent.name in ("turns", "turns_spliced")
        and (root / "SPIRAL_RECIPE.json").is_file()
        and isinstance(meta.get("turn"), int)
        and path.name == f"turn_{meta['turn']}"
    ):
        return root, path.parent.name, [meta["turn"]]
    if (
        path.parent.name in ("sheets", "sheets_spliced")
        and (root / "SPIRAL_RECIPE.json").is_file()
        and isinstance(meta.get("sheet_index"), int)
    ):
        return root, path.parent.name, [path.name]
    return None


def spiral_root(path):
    """``(root, selection)`` for an ``extract-spiral`` output or one of its turn/sheet folders, else None.

    ``selection`` is None for the whole output (or variant subdirectory) and ``[k]`` or
    ``[sheet_name]`` for a single turn/sheet folder, so one item can be exported on its own.
    """
    found = _spiral_source(path)
    return None if found is None else (found[0], found[2])


def _receipt(root):
    receipt = _json(root / "SPIRAL.json")
    if receipt.get("status") != "SPIRAL_READY":
        raise ValueError(
            f"{root} is not a finished extract-spiral output (SPIRAL.json status "
            f"{receipt.get('status')!r}); finish it with extract-spiral --resume first"
        )
    from .spiral_grid import _canonical

    recipe = _json(root / "SPIRAL_RECIPE.json")
    if hashlib.sha256(_canonical(recipe).encode()).hexdigest() != receipt.get("recipe_sha256"):
        raise ValueError("SPIRAL_RECIPE.json differs from the one its receipt was written for")
    return receipt, recipe


def read_turn(folder, *, spiral_order=False):
    """XYZ (rows, columns, 3; NaN where empty) and meta of one written turn or sheet."""
    import tifffile

    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    xyz = np.stack(
        [tifffile.imread(folder / f"{axis}.tif").astype(np.float64) for axis in "xyz"], -1
    )
    mask_path = folder / "mask.tif"
    if mask_path.is_file():
        empty = (tifffile.imread(mask_path) == 0) | ~np.isfinite(xyz).all(-1)
    else:
        sentinel = meta.get("invalid_xyz_sentinel", -1.0)
        empty = (xyz == sentinel).all(-1) | ~np.isfinite(xyz).all(-1) | (xyz < 0).any(-1)
    xyz[empty] = np.nan
    if spiral_order:
        from .spiral_orientation import GridLayout

        xyz = GridLayout.from_metadata(meta).apply(xyz)
    return xyz, meta


def grid_mesh(xyz, *, max_stretch=5.0):
    """Vertices and outward triangles of every smooth grid cell with four written corners.

    Vertex ``i`` is grid node ``nodes[i]`` (row, column); rows are Z and columns theta,
    so every emitted triangle has outward normal (theta x Z). Cells whose edges jump across
    a multi-branch fold cliff (> ``max_stretch`` times median axis spacing) are skipped,
    and each kept quad is split along its shorter 3D diagonal.
    """
    valid = np.isfinite(xyz).all(-1)
    cell = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    if max_stretch is not None and cell.any():
        e_top = np.linalg.norm(xyz[:-1, 1:] - xyz[:-1, :-1], axis=-1)
        e_bot = np.linalg.norm(xyz[1:, 1:] - xyz[1:, :-1], axis=-1)
        e_left = np.linalg.norm(xyz[1:, :-1] - xyz[:-1, :-1], axis=-1)
        e_right = np.linalg.norm(xyz[1:, 1:] - xyz[:-1, 1:], axis=-1)
        med_theta = max(float(np.median(np.r_[e_top[cell], e_bot[cell]])), 1e-9)
        med_z = max(float(np.median(np.r_[e_left[cell], e_right[cell]])), 1e-9)
        cell = (
            cell
            & (e_top <= max_stretch * med_theta)
            & (e_bot <= max_stretch * med_theta)
            & (e_left <= max_stretch * med_z)
            & (e_right <= max_stretch * med_z)
        )
    rows, cols = np.nonzero(cell)
    width = xyz.shape[1]
    if not len(rows):
        return (
            np.empty((0, 3), np.float64),
            np.empty((0, 3), np.int64),
            np.empty((0, 2), np.int64),
        )
    a = rows * width + cols
    b, c, d = a + 1, a + width, a + width + 1
    flat = xyz.reshape(-1, 3)
    diag_bc = np.linalg.norm(flat[b] - flat[c], axis=-1)
    diag_ad = np.linalg.norm(flat[a] - flat[d], axis=-1)
    use_bc = diag_bc <= diag_ad
    tri1 = np.where(use_bc[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1))
    tri2 = np.where(use_bc[:, None], np.stack([b, d, c], 1), np.stack([a, d, c], 1))
    corners = np.concatenate([tri1, tri2]).astype(np.int64)
    used, faces = np.unique(corners, return_inverse=True)
    nodes = np.column_stack(np.divmod(used, width)).astype(np.int64)
    return flat[used], faces.reshape(-1, 3), nodes


def _write_npz(path, arrays):
    from .range_pieces import _write_npz as write

    write(path, arrays)


def _bundle_piece(folder, meta, record_base, recipe, output, decimate, timings):
    """Build and import one turn or combined sheet bundle into ``output/<name>``."""
    from .native_mesh import import_mesh
    from .scroll import DecimationRefused, decimate_arrays

    surface_path = folder / "surface.npz"
    tracked = ["x.tif", "y.tif", "z.tif", "meta.json"]
    if (folder / "mask.tif").is_file():
        tracked.append("mask.tif")
    if surface_path.is_file():
        tracked.append("surface.npz")
        with np.load(surface_path) as data:
            vertices = np.asarray(data["vertices_xyz"], np.float64)
            faces = np.asarray(data["faces"], np.int64)
        mesh_source = "surface_3d"
    else:
        xyz, meta = read_turn(folder, spiral_order=True)
        out_um = float(recipe["output_voxel_um"])
        voxel_um = float(recipe["geometry"]["voxel_um"])
        origin_um = np.asarray(recipe.get("output_origin_xyz_um", [0.0, 0.0, 0.0]), float)
        world_xyz = (xyz * out_um + origin_um) / voxel_um
        vertices, faces, _ = grid_mesh(world_xyz)
        mesh_source = "grid"
    record = dict(
        record_base,
        mesh_source=mesh_source,
        turn_files={n: file_sha(folder / n) for n in tracked},
        grid_vertices=len(vertices),
        grid_faces=len(faces),
    )
    target = output / record["name"]
    target.mkdir(parents=True)
    if not len(faces):
        record.update(decimation=None, source=None, source_sha256=None, bundle=None)
        atomic_json(target / "PIECE.json", record)
        return record
    started = time.monotonic()
    if decimate > 1:
        try:
            vertices_um = vertices * recipe["geometry"]["voxel_um"]
            out_v, out_f, stats = decimate_arrays(vertices_um, faces, decimate)
            vertices, faces = out_v / recipe["geometry"]["voxel_um"], out_f
            record["decimation"] = dict(factor=decimate, **stats)
        except DecimationRefused as error:
            # Flatten the piece from its full surface rather than lose it.
            record["decimation"] = dict(factor=1, requested_factor=decimate, reason=str(error))
    else:
        record["decimation"] = dict(factor=1)
    timings["decimation_s"] = time.monotonic() - started
    started = time.monotonic()
    source = target / "turn.npz"
    _write_npz(source, dict(vertices_xyz=vertices, faces=faces))
    digest = file_sha(source)
    geometry = {key: recipe["geometry"][key] for key in GEOMETRY_KEYS}
    geometry["spiral"] = dict(
        turn=int(record["turn"]),
        level_s=float(meta["level_s"]),
        h=int(recipe["h"]),
        umbilicus_xyz=[[float(v) for v in p] for p in recipe["umbilicus"]],
    )
    result = import_mesh(
        {"path": str(source), "sha256": digest},
        target / "mesh",
        geometry,
        max_bytes=max(512 * 1024**2, source.stat().st_size),
    )
    timings["write_and_import_s"] = time.monotonic() - started
    level = result["levels"][0] if result.get("status") == "MESH_READY" else {}
    if level.get("faces") != len(faces) or level.get("vertices") != len(vertices):
        raise ValueError(f"{record['name']}: mesh import did not keep every vertex and face")
    record.update(
        vertices=len(vertices),
        faces=len(faces),
        source=f"{record['name']}/turn.npz",
        source_sha256=digest,
        bundle=f"{record['name']}/mesh",
    )
    atomic_json(target / "PIECE.json", record)
    return record


def _turn_piece(root, recipe, k, output, decimate, *, variant, timings):
    """One turn as a bundle under ``output/turn_<k>``; returns its record."""
    folder = root / variant / f"turn_{k}"
    meta = json.loads((folder / "meta.json").read_text())
    record_base = dict(
        name=f"turn_{k}",
        turn=k,
        level_s=meta["level_s"],
        grid_rows=meta["grid"]["rows"],
    )
    return _bundle_piece(folder, meta, record_base, recipe, output, decimate, timings)


def _sheet_piece(root, recipe, entry, output, decimate, *, variant, timings):
    """One combined sheet as a bundle under ``output/<name>``; returns its record."""
    name = entry["name"]
    folder = root / variant / name
    meta = json.loads((folder / "meta.json").read_text())
    record_base = dict(
        name=name,
        turn=int(meta["turn"]),
        turns=[int(t) for t in entry["turns"]],
        turn_column_ranges=entry["turn_column_ranges"],
        level_s=float(meta["level_s"]),
        grid_rows=meta["grid"]["rows"],
    )
    return _bundle_piece(folder, meta, record_base, recipe, output, decimate, timings)


@dataclass
class SpiralBatch:
    root: Path
    variant: str
    recipe: dict
    output: Path
    metadata: dict
    jobs: dict


@contextmanager
def spiral_batch(source, output, *, decimate, resume):
    """Fix the piece order and hold the preparation lock until publication."""
    if type(decimate) is not int or decimate < 1:
        raise ValueError("decimate must be a positive integer (1: no decimation)")
    found = _spiral_source(source)
    if found is None:
        raise ValueError(f"{source} is neither an extract-spiral output nor one of its turns")
    root, variant, selection = found
    receipt, recipe = _receipt(root)
    is_sheet_variant = variant in ("sheets", "sheets_spliced")
    if is_sheet_variant:
        if variant == "sheets_spliced":
            available = (receipt.get("spliced") or {}).get("sheets") or receipt.get("per_sheet")
        else:
            available = receipt.get("per_sheet")
        if not available:
            raise ValueError(f"{root} has no combined sheets in {variant}/")
        by_name = {e["name"]: e for e in available if e.get("files")}
        if selection is None:
            selected_entries = list(by_name.values())
        else:
            if selection[0] not in by_name:
                raise ValueError(f"sheet {selection[0]} has no written grid in {root}/{variant}")
            selected_entries = [by_name[selection[0]]]
        turns_covered = [int(t) for e in selected_entries for t in e["turns"]]
        identity = dict(
            schema=SCHEMA,
            spiral_receipt_sha256=file_sha(root / "SPIRAL.json"),
            recipe_sha256=file_sha(root / "SPIRAL_RECIPE.json"),
            turns=turns_covered,
            sheets=[e["name"] for e in selected_entries],
            variant=variant,
            decimate=decimate,
            code_sha256=file_sha(__file__),
        )
    else:
        written = [t["turn"] for t in receipt["per_turn"] if t.get("files")]
        turns = written if selection is None else selection
        if selection is not None and turns[0] not in written:
            raise ValueError(f"turn {turns[0]} has no written grid in {root}")
        identity = dict(
            schema=SCHEMA,
            spiral_receipt_sha256=file_sha(root / "SPIRAL.json"),
            recipe_sha256=file_sha(root / "SPIRAL_RECIPE.json"),
            turns=turns,
            decimate=decimate,
            code_sha256=file_sha(__file__),
        )
        if variant != "turns":
            identity["variant"] = variant

    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = _json(output / "IDENTITY.json")
        if saved and saved != identity:
            raise ValueError("these spiral pieces were made from another spiral or request")
        if not saved:
            atomic_json(output / "IDENTITY.json", identity)
        jobs = (
            {entry["name"]: entry for entry in selected_entries}
            if is_sheet_variant
            else {f"turn_{k}": k for k in turns}
        )
        if len(jobs) != (len(selected_entries) if is_sheet_variant else len(turns)):
            raise ValueError("duplicate spiral piece name")
        if any(not name or name in (".", "..") or Path(name).name != name for name in jobs):
            raise ValueError("invalid spiral piece name")
        metadata = dict(
            identity=identity,
            spiral=str(root),
            geometry={key: recipe["geometry"][key] for key in GEOMETRY_KEYS},
            output_voxel_um=recipe["output_voxel_um"],
        )
        yield SpiralBatch(root, variant, recipe, output, metadata, jobs), lock


def prepare_spiral_piece(batch, name, timings=None):
    """Prepare or reuse one independently committed piece under the batch lock."""
    if timings is None:
        timings = {}
    target = batch.output / name
    if target.is_symlink():
        raise ValueError(f"symlink in spiral piece output {name}")
    record = _json(target / "PIECE.json")
    if record:
        if record.get("name") != name or record.get("bundle") not in (None, f"{name}/mesh"):
            raise ValueError(f"invalid spiral piece receipt for {name}")
        folder = batch.root / batch.variant / name
        tracked = {
            path
            for path in ("x.tif", "y.tif", "z.tif", "mask.tif", "meta.json", "surface.npz")
            if (folder / path).is_file()
        }
        if record.get("turn_files") != {path: file_sha(folder / path) for path in tracked}:
            raise ValueError(f"{name}: input files changed since preparation")
        if record["bundle"] and file_sha(target / "turn.npz") != record["source_sha256"]:
            raise ValueError(f"{name}: prepared mesh source changed")
        timings["reused"] = True
        return record
    if target.exists():
        shutil.rmtree(target)
    job = batch.jobs[name]
    prepare = _sheet_piece if isinstance(job, dict) else _turn_piece
    return prepare(
        batch.root,
        batch.recipe,
        job,
        batch.output,
        batch.metadata["identity"]["decimate"],
        variant=batch.variant,
        timings=timings,
    )


def publish_spiral_pieces(batch, records):
    identity = batch.metadata["identity"]
    if (
        file_sha(batch.root / "SPIRAL.json") != identity["spiral_receipt_sha256"]
        or file_sha(batch.root / "SPIRAL_RECIPE.json") != identity["recipe_sha256"]
    ):
        raise ValueError("spiral source changed during preparation")
    result = dict(batch.metadata, pieces=[records[name] for name in batch.jobs])
    path = batch.output / "SPIRAL-PIECES.json"
    if path.exists():
        if _json(path) != result:
            raise ValueError("spiral pieces changed during the export")
    else:
        atomic_json(path, result)
    return result


def spiral_pieces(source, output, *, decimate=DEFAULT_DECIMATE, resume=False):
    """Bundle every turn or combined sheet, committing the ordered index last."""
    with spiral_batch(source, output, decimate=decimate, resume=resume) as (batch, _):
        records = {name: prepare_spiral_piece(batch, name) for name in batch.jobs}
        return publish_spiral_pieces(batch, records)


def fill_small_holes(xyz, max_nodes, *, max_jump_ratio=4.0):
    """Fill empty regions of at most ``max_nodes`` nodes enclosed by smooth written nodes.

    A hole is a 4-connected set of empty nodes that does not touch the grid border and
    whose 4-neighbour rim does not jump across a multi-sheet 3D cliff. Each accepted hole
    is solved locally in its bounding box by exact harmonic (Laplace) interpolation.
    Returns the filled XYZ and the boolean mask of filled nodes.
    """
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    xyz = np.array(xyz, np.float64)
    valid = np.isfinite(xyz).all(-1)
    empty = ~valid
    labels, count = ndimage.label(empty)
    if not count or max_nodes <= 0:
        return xyz, np.zeros(empty.shape, bool)
    sizes = np.bincount(labels.ravel())
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    small = (sizes <= max_nodes) & (np.arange(len(sizes)) > 0)
    small[border] = False
    candidate_ids = np.flatnonzero(small)
    if not len(candidate_ids):
        return xyz, np.zeros(empty.shape, bool)

    step_r = step_c = None
    if max_jump_ratio is not None:
        ok_r = valid[1:, :] & valid[:-1, :]
        ok_c = valid[:, 1:] & valid[:, :-1]
        if ok_r.any() and ok_c.any():
            step_r = float(np.median(np.linalg.norm(xyz[1:] - xyz[:-1], axis=-1)[ok_r]))
            step_c = float(np.median(np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)[ok_c]))

    slices = ndimage.find_objects(labels)
    filled = np.zeros(empty.shape, bool)
    h_grid, w_grid = empty.shape
    for lbl in candidate_ids.tolist():
        sl_r, sl_c = slices[lbl - 1]
        r0, r1 = max(0, sl_r.start - 1), min(h_grid, sl_r.stop + 1)
        c0, c1 = max(0, sl_c.start - 1), min(w_grid, sl_c.stop + 1)
        sub_lbl = labels[r0:r1, c0:c1] == lbl
        sub_xyz = xyz[r0:r1, c0:c1]
        rows, cols = np.nonzero(sub_lbl)
        if step_r is not None and step_c is not None:
            rim_pts = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = rows + dr, cols + dc
                on_rim = ~sub_lbl[nr, nc]
                if on_rim.any():
                    rim_pts.append(sub_xyz[nr[on_rim], nc[on_rim]])
            if rim_pts:
                pts = np.concatenate(rim_pts, axis=0)
                span = float(np.linalg.norm(pts.max(0) - pts.min(0)))
                h_hole = sl_r.stop - sl_r.start
                w_hole = sl_c.stop - sl_c.start
                expected = (h_hole + 1) * max(step_r, 1e-9) + (w_hole + 1) * max(step_c, 1e-9)
                if span > max_jump_ratio * expected:
                    continue
        n_unk = len(rows)
        if n_unk == 1:
            r, c = int(rows[0]), int(cols[0])
            xyz[r0 + r, c0 + c] = 0.25 * (
                sub_xyz[r - 1, c] + sub_xyz[r + 1, c] + sub_xyz[r, c - 1] + sub_xyz[r, c + 1]
            )
            filled[r0 + r, c0 + c] = True
            continue
        index = -np.ones(sub_lbl.shape, np.int64)
        index[rows, cols] = np.arange(n_unk)
        ii, jj, vv = [], [], []
        rhs = np.zeros((n_unk, 3))
        degree = np.zeros(n_unk)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = rows + dr, cols + dc
            degree += 1.0
            other = index[nr, nc]
            unknown = other >= 0
            if unknown.any():
                ii.append(np.flatnonzero(unknown))
                jj.append(other[unknown])
                vv.append(-np.ones(int(unknown.sum())))
            known = ~unknown
            if known.any():
                rhs[known] += sub_xyz[nr[known], nc[known]]
        ii.append(np.arange(n_unk))
        jj.append(np.arange(n_unk))
        vv.append(degree)
        matrix = coo_matrix(
            (np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))),
            shape=(n_unk, n_unk),
        ).tocsc()
        solved = np.asarray(spsolve(matrix, rhs)).reshape(-1, 3)
        xyz[r0 + rows, c0 + cols] = solved
        filled[r0 + rows, c0 + cols] = True
    return xyz, filled


def fill_tifxyz_holes(folder, output, max_nodes):
    """Copy of a tifxyz with holes of at most ``max_nodes`` nodes filled (256x256 tiled).

    The source is left as it is; ``output`` gets x/y/z.tif, its meta.json (with a
    ``holes_filled`` record), ``filled_mask.tif`` (1 where a node was filled) and updated
    ``mask.tif`` when the source had one.
    """
    import shutil

    import tifffile

    from .spiral_grid import _write_tiled_tiff

    folder, output = Path(folder), Path(output)
    meta = _json(folder / "meta.json")
    sentinel = float(meta.get("invalid_xyz_sentinel", -1.0))
    xyz = np.stack(
        [tifffile.imread(folder / f"{axis}.tif").astype(np.float64) for axis in "xyz"], -1
    )
    has_mask = (folder / "mask.tif").is_file()
    if has_mask:
        empty = (tifffile.imread(folder / "mask.tif") == 0) | ~np.isfinite(xyz).all(-1)
    else:
        empty = (xyz == sentinel).all(-1) | ~np.isfinite(xyz).all(-1) | (xyz < 0).any(-1)
    xyz[empty] = np.nan
    filled_xyz, filled = fill_small_holes(xyz, max_nodes)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    now_valid = np.isfinite(filled_xyz).all(-1)
    out = np.where(now_valid[..., None], filled_xyz, sentinel).astype(np.float32)
    for i, axis in enumerate("xyz"):
        _write_tiled_tiff(output / f"{axis}.tif", out[..., i], fill=sentinel)
    _write_tiled_tiff(output / "filled_mask.tif", filled.astype(np.uint8), fill=0)
    if has_mask:
        _write_tiled_tiff(output / "mask.tif", np.where(now_valid, 255, 0).astype(np.uint8), fill=0)
    record = dict(
        source={
            n: file_sha(folder / n) for n in ("x.tif", "y.tif", "z.tif") if (folder / n).is_file()
        },
        max_nodes=int(max_nodes),
        filled_nodes=int(filled.sum()),
        empty_nodes_before=int(empty.sum()),
    )
    out_meta = dict(meta, holes_filled=record)
    if "bbox" in out_meta and now_valid.any():
        pts = out[now_valid]
        out_meta["bbox"] = [[float(v) for v in pts.min(0)], [float(v) for v in pts.max(0)]]
    atomic_json(output / "meta.json", out_meta)
    return record


def pitch_um(pieces):
    """Default render pitch: the finest field spacing, in micrometres."""
    geometry = pieces["geometry"]
    pitch = float(min(geometry["spacing_xyz"])) * float(geometry["voxel_um"])
    if not (math.isfinite(pitch) and pitch > 0):
        raise ValueError("pitch_um must be a positive number")
    return pitch
