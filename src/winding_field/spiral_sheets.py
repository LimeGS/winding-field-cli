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

import fcntl
import hashlib
import json
import math
from pathlib import Path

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


def spiral_root(path):
    """``(root, turns)`` for an ``extract-spiral`` output or one of its turn folders, else None.

    ``turns`` is None for the whole output and ``[k]`` for a single turn folder
    (``<root>/turns/turn_<k>``), so one turn can be exported on its own.
    """
    path = Path(path)
    if (path / "SPIRAL_RECIPE.json").is_file():
        return path, None
    meta = _json(path / "meta.json")
    root = path.parent.parent
    if (
        path.parent.name == "turns"
        and (root / "SPIRAL_RECIPE.json").is_file()
        and isinstance(meta.get("turn"), int)
        and path.name == f"turn_{meta['turn']}"
    ):
        return root, [meta["turn"]]
    return None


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


def read_turn(folder):
    """XYZ (rows, columns, 3; NaN where empty) and meta of one written turn."""
    import tifffile

    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    xyz = np.stack(
        [tifffile.imread(folder / f"{axis}.tif").astype(np.float64) for axis in "xyz"], -1
    )
    empty = (xyz == meta.get("invalid_xyz_sentinel", -1.0)).all(-1) | ~np.isfinite(xyz).all(-1)
    xyz[empty] = np.nan
    return xyz, meta


def grid_mesh(xyz):
    """Vertices and outward triangles of every grid cell with four written corners.

    Vertex ``i`` is grid node ``nodes[i]`` (row, column); rows are Z and columns theta,
    so the triangle (r,c), (r,c+1), (r+1,c) has normal theta x Z: outward from the axis.
    """
    valid = np.isfinite(xyz).all(-1)
    cell = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    rows, cols = np.nonzero(cell)
    width = xyz.shape[1]
    a = rows * width + cols
    b, c, d = a + 1, a + width, a + width + 1
    corners = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)]).astype(np.int64)
    used, faces = np.unique(corners, return_inverse=True)
    nodes = np.column_stack(np.divmod(used, width)).astype(np.int64)
    return xyz.reshape(-1, 3)[used], faces.reshape(-1, 3), nodes


def _write_npz(path, arrays):
    from .range_pieces import _write_npz as write

    write(path, arrays)


def _turn_piece(root, recipe, k, output, decimate):
    """One turn as a bundle under ``output/turn_<k>``; returns its record."""
    from .scroll import DecimationRefused, decimate_arrays
    from .surface_mesh import import_mesh

    folder = root / "turns" / f"turn_{k}"
    xyz, meta = read_turn(folder)
    # Turn XYZ are output voxels; the bundle is in the field's world units, like the field.
    scale = recipe["output_voxel_um"] / recipe["geometry"]["voxel_um"]
    vertices, faces, nodes = grid_mesh(xyz * scale)
    record = dict(
        name=f"turn_{k}",
        turn=k,
        level_s=meta["level_s"],
        grid_rows=meta["grid"]["rows"],
        turn_files={n: file_sha(folder / n) for n in ("x.tif", "y.tif", "z.tif", "meta.json")},
        grid_vertices=len(vertices),
        grid_faces=len(faces),
    )
    if not len(faces):
        return dict(record, decimation=None, source=None, source_sha256=None, bundle=None)
    target = output / record["name"]
    target.mkdir(parents=True)
    if decimate > 1:
        try:
            vertices_um = vertices * recipe["geometry"]["voxel_um"]
            out_v, out_f, stats = decimate_arrays(vertices_um, faces, decimate)
            vertices, faces = out_v / recipe["geometry"]["voxel_um"], out_f
            record["decimation"] = dict(factor=decimate, **stats)
        except DecimationRefused as error:
            # Flatten the turn from its full grid rather than lose it.
            record["decimation"] = dict(factor=1, requested_factor=decimate, reason=str(error))
    else:
        record["decimation"] = dict(factor=1)
    arrays = dict(vertices_xyz=vertices, faces=faces)
    if record["decimation"]["factor"] == 1:
        arrays["nodes_row_column"] = nodes  # vertex i is grid node (row, column)
    source = target / "turn.npz"
    _write_npz(source, arrays)
    digest = file_sha(source)
    geometry = {key: recipe["geometry"][key] for key in GEOMETRY_KEYS}
    result = import_mesh(
        {"path": str(source), "sha256": digest},
        target / "mesh",
        geometry,
        max_bytes=max(512 * 1024**2, source.stat().st_size),
    )
    level = result["levels"][0] if result.get("status") == "MESH_READY" else {}
    if level.get("faces") != len(faces) or level.get("vertices") != len(vertices):
        raise ValueError(f"turn {k}: mesh import did not keep every vertex and face")
    record.update(
        vertices=len(vertices),
        faces=len(faces),
        source=f"{record['name']}/turn.npz",
        source_sha256=digest,
        bundle=f"{record['name']}/mesh",
    )
    atomic_json(target / "PIECE.json", record)
    return record


def spiral_pieces(source, output, *, decimate=DEFAULT_DECIMATE, resume=False):
    """Bundle every turn of an ``extract-spiral`` output (or one turn folder) for flattening.

    Writes ``output/turn_<k>/mesh`` and ``output/SPIRAL-PIECES.json`` (written last). A
    resumed call keeps the turns already bundled and refuses a different request.
    """
    if type(decimate) is not int or decimate < 1:
        raise ValueError("decimate must be a positive integer (1: no decimation)")
    found = spiral_root(source)
    if found is None:
        raise ValueError(f"{source} is neither an extract-spiral output nor one of its turns")
    root, turns = found
    receipt, recipe = _receipt(root)
    written = [t["turn"] for t in receipt["per_turn"] if t.get("files")]
    if turns is None:
        turns = written
    elif turns[0] not in written:
        raise ValueError(f"turn {turns[0]} has no written grid in {root}")
    identity = dict(
        schema=SCHEMA,
        spiral_receipt_sha256=file_sha(root / "SPIRAL.json"),
        recipe_sha256=file_sha(root / "SPIRAL_RECIPE.json"),
        turns=turns,
        decimate=decimate,
        code_sha256=file_sha(__file__),
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = _json(output / "IDENTITY.json")
        if saved and saved != identity:
            raise ValueError("these spiral pieces were made from another spiral or request")
        if not saved:
            atomic_json(output / "IDENTITY.json", identity)
        done = _json(output / "SPIRAL-PIECES.json")
        if done.get("identity") == identity:
            return done
        pieces = []
        for k in turns:
            target = output / f"turn_{k}"
            record = _json(target / "PIECE.json")
            if not record:
                if target.exists():
                    import shutil

                    shutil.rmtree(target)  # an interrupted bundle of this turn
                record = _turn_piece(root, recipe, k, output, decimate)
            pieces.append(record)
        result = dict(
            identity=identity,
            spiral=str(root),
            geometry={key: recipe["geometry"][key] for key in GEOMETRY_KEYS},
            output_voxel_um=recipe["output_voxel_um"],
            pieces=pieces,
        )
        atomic_json(output / "SPIRAL-PIECES.json", result)
        return result


def fill_small_holes(xyz, max_nodes):
    """Fill empty regions of at most ``max_nodes`` nodes enclosed by written nodes.

    A hole is a 4-connected set of empty nodes that does not touch the grid border. Its
    nodes get the harmonic (Laplace) interpolation of the written nodes around it, solved
    exactly. Returns the filled XYZ and the boolean mask of filled nodes.
    """
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    xyz = np.array(xyz, np.float64)
    empty = ~np.isfinite(xyz).all(-1)
    labels, count = ndimage.label(empty)
    if not count:
        return xyz, np.zeros(empty.shape, bool)
    sizes = np.bincount(labels.ravel())
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    small = (sizes <= max_nodes) & (np.arange(len(sizes)) > 0)
    small[border] = False
    filled = small[labels]
    if not filled.any():
        return xyz, filled
    rows, cols = np.nonzero(filled)
    index = -np.ones(empty.shape, np.int64)
    index[rows, cols] = np.arange(len(rows))
    i, j, value = [], [], []
    rhs = np.zeros((len(rows), 3))
    degree = np.zeros(len(rows))
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r, c = rows + dr, cols + dc
        inside = (r >= 0) & (r < empty.shape[0]) & (c >= 0) & (c < empty.shape[1])
        n = np.flatnonzero(inside)
        r, c = r[inside], c[inside]
        degree[n] += 1
        other = index[r, c]
        unknown = other >= 0
        i.append(n[unknown])
        j.append(other[unknown])
        value.append(-np.ones(int(unknown.sum())))
        rhs[n[~unknown]] += xyz[r[~unknown], c[~unknown]]
    i.append(np.arange(len(rows)))
    j.append(np.arange(len(rows)))
    value.append(degree)
    matrix = coo_matrix(
        (np.concatenate(value), (np.concatenate(i), np.concatenate(j))),
        shape=(len(rows), len(rows)),
    ).tocsc()
    solved = spsolve(matrix, rhs)
    xyz[rows, cols] = np.asarray(solved).reshape(-1, 3)
    return xyz, filled


def fill_tifxyz_holes(folder, output, max_nodes):
    """Copy of a tifxyz with holes of at most ``max_nodes`` nodes filled.

    The source is left as it is; ``output`` gets x/y/z.tif, its meta.json (with a
    ``holes_filled`` record) and ``filled_mask.tif`` (1 where a node was filled).
    """
    import shutil

    import tifffile

    folder, output = Path(folder), Path(output)
    meta = _json(folder / "meta.json")
    sentinel = meta.get("invalid_xyz_sentinel", -1.0)
    xyz = np.stack(
        [tifffile.imread(folder / f"{axis}.tif").astype(np.float64) for axis in "xyz"], -1
    )
    empty = (xyz == sentinel).all(-1) | ~np.isfinite(xyz).all(-1) | (xyz < 0).any(-1)
    xyz[empty] = np.nan
    filled_xyz, filled = fill_small_holes(xyz, max_nodes)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    out = np.where(np.isfinite(filled_xyz), filled_xyz, sentinel).astype(np.float32)
    for i, axis in enumerate("xyz"):
        tifffile.imwrite(output / f"{axis}.tif", out[..., i], compression="zlib")
    tifffile.imwrite(output / "filled_mask.tif", filled.astype(np.uint8), compression="zlib")
    record = dict(
        source={
            n: file_sha(folder / n) for n in ("x.tif", "y.tif", "z.tif") if (folder / n).is_file()
        },
        max_nodes=int(max_nodes),
        filled_nodes=int(filled.sum()),
        empty_nodes_before=int(empty.sum()),
    )
    atomic_json(output / "meta.json", dict(meta, holes_filled=record))
    return record


def pitch_um(pieces):
    """Default render pitch: the finest field spacing, in micrometres."""
    geometry = pieces["geometry"]
    pitch = float(min(geometry["spacing_xyz"])) * float(geometry["voxel_um"])
    if not (math.isfinite(pitch) and pitch > 0):
        raise ValueError("pitch_um must be a positive number")
    return pitch
