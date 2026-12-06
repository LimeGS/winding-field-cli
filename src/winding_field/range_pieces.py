"""``cut-range``: a complete continuous range cut into flattenable single-level bundles.

A range is one long spiral surface; the default flattening route has been measured on
pieces of at most three turns. A piece is a lattice window of the range: an interval of
W ticks times an interval of Z samples. Every accepted cell of the covered ticks is
owned by exactly one piece (its *core*); a piece may also carry ``overlap_ticks`` of
its neighbours' cells on each side, marked as not owned. Nothing is resampled: piece
vertices are range nodes with their stored XYZ, piece faces are the range's recorded
triangles in their recorded orientation.

Each piece is imported with :func:`winding_field.surface_mesh.import_mesh`, the way
``flattening/native_export.py:_level_bundle`` makes the single-level bundles the default
route renders. Its one level has value 0.0: a storage slot, not W = 0. ``piece.npz``
holds, next to ``vertices_xyz`` and ``faces``, ``nodes_tick_z`` (row i is the lattice node
of vertex i, bundle key ``input:i``) and ``cells_tick_z_index`` (row j is the range cell
and triangle index of face j); ``PIECES.json`` records its SHA-256.
"""

from decimal import Decimal, InvalidOperation
import fcntl
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np

from .util import atomic_json, file_sha

SCHEMA = "winding-range-pieces-v1"
# The only measured piece size on the default route: three turns.
MAX_TURNS = 3
# Same keys as flattening/native_export.py:GEOMETRY_KEYS (asserted in the tests).
GEOMETRY_KEYS = ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step")
_RANGE_KIND = "continuous_range"


def _record(path):
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def source_kind(path):
    """``"range"``, ``"pieces"`` or ``"bundle"`` for an ``export-sheets --mesh-bundle`` path.

    A detached inner mesh of a continuous range, and a range that is not complete, are
    refused here by name: read as a level bundle, the inner mesh would be flattened as
    if its storage slot 0 were the sheet W = 0.
    """
    path = Path(path)
    if (path / "RANGE.json").is_file():
        return "range"
    if (path / "PIECES.json").is_file():
        return "pieces"
    if _record(path / "mesh/RUN.json").get("identity", {}).get("kind") == _RANGE_KIND:
        raise ValueError(
            f"{path} is a continuous range without RANGE.json: it is not complete; finish it "
            "with extract-range --resume (or join-ranges) before cutting or flattening it"
        )
    for name in ("MESH.json", "RUN.json"):
        if _record(path / name).get("identity", {}).get("kind") == _RANGE_KIND:
            raise ValueError(
                f"{path} is the inner mesh of a continuous range (identity kind "
                f"{_RANGE_KIND}), not a level bundle: its slot 0 is a whole spiral range, not "
                "the sheet W = 0. Pass the RANGE wrapper (the directory holding RANGE.json, "
                f"here {path.parent}) or a cut-range output instead"
            )
    return "bundle"


def _ticks(value, samples, name):
    """``value`` turns as an exact whole number of lattice ticks."""
    try:
        ticks = Decimal(str(value)) * samples
    except InvalidOperation as error:
        raise ValueError(f"{name} must be a decimal number") from error
    if not ticks.is_finite() or ticks != ticks.to_integral_value() or not 1 <= ticks <= 2**50:
        raise ValueError(f"{name} must be a positive whole number of lattice ticks")
    return int(ticks)


def _split(low, high, limit):
    """Cell interval [low, high) in the fewest near-equal parts of at most ``limit`` cells."""
    count = max(1, math.ceil((high - low) / limit))
    edges = [low + (index * (high - low)) // count for index in range(count + 1)]
    return list(zip(edges[:-1], edges[1:]))


def read_columns(path):
    """``--columns FILE``: a JSON list of ``[w_min, w_max]``, numbers kept as text."""
    try:
        # Numbers stay text so a decimal W bound reaches the lattice check unrounded.
        value = json.loads(Path(path).read_text(), parse_float=str, parse_int=str)
    except ValueError as error:
        raise ValueError(f"columns file {path} is not JSON") from error
    if not isinstance(value, list) or not value:
        raise ValueError("columns file requires a non-empty JSON list of [w_min, w_max]")
    return value


def plan(ticks, nz, samples, *, max_turns=MAX_TURNS, z_samples=None, overlap_ticks=0, columns=None):
    """Windows of a range with node ticks ``ticks`` (inclusive) and ``nz`` Z samples.

    Returns ``(limits, windows)``. A window has ``core_ticks`` (the cells it owns),
    ``ticks`` (core plus overlap, clipped to the range) and ``z``; all three are
    inclusive node intervals, and an interval [a, b] holds the cells a .. b - 1. No
    window spans more than ``max_turns`` turns or ``z_samples`` Z samples.
    """
    low, high = ticks
    max_ticks = _ticks(max_turns, samples, "max_turns")
    if type(overlap_ticks) is not int or overlap_ticks < 0:
        raise ValueError("overlap_ticks must be a non-negative integer")
    stride = max_ticks - 2 * overlap_ticks
    if stride < 1:
        raise ValueError("overlap_ticks leaves no core: need 2 * overlap_ticks < max_turns ticks")
    if z_samples is not None and (type(z_samples) is not int or z_samples < 2):
        raise ValueError("z_samples must be an integer of at least 2")
    if columns is None:
        columns = [[low, high]]
    else:
        columns = [[int(a), int(b)] for a, b in columns]
        for index, (a, b) in enumerate(columns):
            if not low <= a < b <= high:
                raise ValueError(
                    f"column {index} is outside the range or empty: W ticks [{a}, {b}] "
                    f"against range ticks [{low}, {high}]"
                )
            if index and a < columns[index - 1][1]:
                raise ValueError("columns must be in increasing W order and must not overlap")
    z_windows = _split(0, nz - 1, nz - 1 if z_samples is None else z_samples - 1)
    windows = []
    for column, (a, b) in enumerate(columns):
        for first, last in _split(a, b, stride):
            for z_low, z_high in z_windows:
                windows.append(
                    dict(
                        column=column,
                        core_ticks=[first, last],
                        ticks=[max(low, first - overlap_ticks), min(high, last + overlap_ticks)],
                        z=[z_low, z_high],
                    )
                )
    limits = dict(
        max_turns=max_ticks / samples,
        max_ticks=max_ticks,
        z_samples=z_samples,
        overlap_ticks=overlap_ticks,
        columns=columns,
        columns_given=len(columns) != 1 or columns[0] != [low, high],
    )
    return limits, windows


def _write_npz(path, arrays):
    """A stored NPZ whose bytes depend on the arrays only (``np.savez`` stamps the time)."""
    with zipfile.ZipFile(path, "x", zipfile.ZIP_STORED) as archive:
        for name, array in arrays.items():
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            with archive.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(
                    member, np.ascontiguousarray(array), version=(1, 0), allow_pickle=False
                )


def _node(key, prefix):
    head, tick, z = key.rsplit(":", 2)
    if head != prefix:
        raise ValueError("range triangle key belongs to another recipe")
    return int(tick), int(z)


def _geometry(reader, window):
    """Vertices, faces and their lattice trace for one window, from the range's own rows."""
    (lo, hi), (z_lo, z_hi) = window["ticks"], window["z"]
    width = z_hi - z_lo + 1
    prefix = reader.receipt["recipe_sha256"] + ":n"
    cells, corners = [], []
    for tick, z, triangles in reader.db.execute(
        "SELECT tick_w,tick_z,triangles FROM range_cells WHERE state='accepted' AND "
        "tick_w>=? AND tick_w<? AND tick_z>=? AND tick_z<? ORDER BY tick_w,tick_z",
        (lo, hi, z_lo, z_hi),
    ):
        for index, keys in enumerate(json.loads(triangles)):
            cells.append((tick, z, index))
            corners.append([_node(key, prefix) for key in keys])
    cells = np.asarray(cells, np.int64).reshape(-1, 3)
    corners = np.asarray(corners, np.int64).reshape(-1, 3, 2)
    if (
        (corners[..., 0] < lo).any()
        or (corners[..., 0] > hi).any()
        or (corners[..., 1] < z_lo).any()
        or (corners[..., 1] > z_hi).any()
    ):
        raise ValueError("range triangle leaves its cell")
    # Ascending code is ascending (tick, z): the vertex order of the piece.
    codes = (corners[..., 0] - lo) * width + (corners[..., 1] - z_lo)
    used = np.unique(codes)
    xyz = np.empty((len(used), 3), np.float64)
    found = 0
    cursor = reader.db.execute(
        "SELECT tick_w,tick_z,x,y,z FROM range_nodes WHERE state='unique' AND "
        "tick_w>=? AND tick_w<=? AND tick_z>=? AND tick_z<=? ORDER BY tick_w,tick_z",
        (lo, hi, z_lo, z_hi),
    )
    while len(used) and (rows := cursor.fetchmany(65536)):
        ticks, zs, *world = zip(*rows)
        code = (np.asarray(ticks, np.int64) - lo) * width + (np.asarray(zs, np.int64) - z_lo)
        at = np.searchsorted(used, code)
        keep = (at < len(used)) & (used[np.minimum(at, len(used) - 1)] == code)
        count = int(keep.sum())
        if not np.array_equal(at[keep], np.arange(found, found + count)):
            raise ValueError("range node order differs")
        xyz[found : found + count] = np.column_stack(world)[keep]
        found += count
    if found != len(used):
        raise ValueError("accepted range face uses a node that is not unique")
    core = (cells[:, 0] >= window["core_ticks"][0]) & (cells[:, 0] < window["core_ticks"][1])
    return dict(
        vertices_xyz=xyz,
        faces=np.searchsorted(used, codes).astype(np.int64).reshape(-1, 3),
        nodes_tick_z=np.column_stack([used // width + lo, used % width + z_lo]).astype(np.int64),
        cells_tick_z_index=cells,
    ), int(core.sum())


def _piece(reader, window, name, output, geometry):
    from .surface_mesh import import_mesh

    samples = reader.receipt["recipe"]["samples_per_w"]
    record = dict(
        name=name,
        **window,
        w=[tick / samples for tick in window["ticks"]],
        core_w=[tick / samples for tick in window["core_ticks"]],
    )
    arrays, core_faces = _geometry(reader, window)
    record.update(
        vertices=len(arrays["vertices_xyz"]), faces=len(arrays["faces"]), core_faces=core_faces
    )
    if not len(arrays["faces"]):
        # Nothing accepted in this window (unsupported Z, rejected cells): no bundle.
        return dict(record, source=None, source_sha256=None, bundle=None)
    root = output / name
    root.mkdir()
    source = root / "piece.npz"
    _write_npz(source, arrays)
    digest = file_sha(source)
    result = import_mesh(
        {"path": str(source), "sha256": digest},
        root / "mesh",
        geometry,
        # The trace arrays ride in the same file; the import budget must hold all of it.
        max_bytes=max(512 * 1024**2, source.stat().st_size),
    )
    level = result["levels"][0] if result.get("status") == "MESH_READY" else {}
    if level.get("faces") != record["faces"] or level.get("vertices") != record["vertices"]:
        raise ValueError(f"{name}: mesh import did not keep every range vertex and face")
    record.update(source=f"{name}/piece.npz", source_sha256=digest, bundle=f"{name}/mesh")
    atomic_json(root / "PIECE.json", record)
    return record


def _check_piece(root, record):
    """A recorded piece is on disk as recorded; returns nothing, raises on a difference."""
    from .surface_mesh import MeshReader

    if record["bundle"] is None:
        return
    if file_sha(root / record["source"]) != record["source_sha256"]:
        raise ValueError(f"{record['name']}: piece.npz differs from PIECES.json")
    with MeshReader(root / record["bundle"]) as mesh:
        identity, level = mesh.manifest["identity"], mesh.manifest["levels"]
        if (
            identity.get("kind") != "imported_world_mesh"
            or identity.get("input", {}).get("sha256") != record["source_sha256"]
            or len(level) != 1
            or level[0]["level"] != 0.0
            or level[0]["faces"] != record["faces"]
            or level[0]["vertices"] != record["vertices"]
        ):
            raise ValueError(f"{record['name']}: mesh bundle differs from PIECES.json")


def open_pieces(path):
    """The verified ``PIECES.json`` of a ``cut-range`` output."""
    root = Path(path)
    record = _record(root / "PIECES.json")
    if (
        record.get("schema") != SCHEMA
        or record.get("status") not in ("PIECES_READY", "EMPTY")
        or record.get("code_sha256") != file_sha(__file__)
    ):
        raise ValueError(
            f"{root} is not a complete cut-range output of this version (PIECES.json); "
            "cut the range again"
        )
    for piece in record["pieces"]:
        _check_piece(root, piece)
    return record


def piece_trace(path, name):
    """``(nodes_tick_z, cells_tick_z_index)`` of one piece, checked against PIECES.json."""
    root = Path(path)
    record = next(
        (p for p in _record(root / "PIECES.json").get("pieces", ()) if p["name"] == name), None
    )
    if record is None or record["bundle"] is None:
        raise ValueError(f"{name} is not a piece with geometry in {root}")
    if file_sha(root / record["source"]) != record["source_sha256"]:
        raise ValueError(f"{name}: piece.npz differs from PIECES.json")
    with np.load(root / record["source"], allow_pickle=False) as arrays:
        return arrays["nodes_tick_z"], arrays["cells_tick_z_index"]


def cut_range(
    wrapper,
    output,
    *,
    max_turns=MAX_TURNS,
    z_samples=None,
    overlap_ticks=0,
    columns=None,
    resume=False,
):
    """Cut the complete range ``wrapper`` into piece bundles under ``output``.

    ``columns`` is a list of ``[w_min, w_max]`` (decimal numbers or text) or None for the
    whole range. Returns the ``PIECES.json`` document, whose bytes depend only on the
    range and the limits. ``resume`` keeps finished pieces of the same cut and remakes an
    unfinished one.
    """
    from .range_surface import RangeReader, _bounds

    wrapper, output = Path(wrapper).expanduser().resolve(), Path(output).expanduser().absolute()
    if source_kind(wrapper) != "range":
        raise ValueError(f"{wrapper} is not a continuous range wrapper (no RANGE.json)")
    if any(q.is_symlink() for q in (output, *output.parents)):
        raise ValueError("cut-range output symlink refused")
    if output == wrapper or output in wrapper.parents or wrapper in output.parents:
        raise ValueError("cut-range output must be separate from the range")
    with RangeReader(wrapper) as reader:
        receipt = reader.receipt
        recipe = receipt["recipe"]
        samples = recipe["samples_per_w"]
        geometry = {key: recipe["geometry"][key] for key in GEOMETRY_KEYS}
        if columns is not None:
            if not isinstance(columns, (list, tuple)) or not columns:
                raise ValueError("columns requires a non-empty list of [w_min, w_max]")
            columns = [_bounds(item, samples) for item in columns]
        limits, windows = plan(
            receipt["ticks"],
            geometry["shape_zyx"][0],
            samples,
            max_turns=max_turns,
            z_samples=z_samples,
            overlap_ticks=overlap_ticks,
            columns=columns,
        )
        identity = dict(
            schema=SCHEMA,
            kind="range_pieces",
            code_sha256=file_sha(__file__),
            range=dict(
                receipt_sha256=reader.receipt_sha,
                recipe_sha256=receipt["recipe_sha256"],
                mesh_manifest_sha256=receipt["mesh_manifest_sha256"],
                ticks=receipt["ticks"],
                samples_per_w=samples,
                faces=receipt["faces"],
                # The calibrated step of the recipe, when it has one; geometry keeps the
                # value embedded in the field.
                sheet_step=recipe.get("sheet_step", geometry["sheet_step"]),
            ),
            geometry=geometry,
            limits=limits,
        )
        output.mkdir(parents=True, exist_ok=bool(resume))
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (output / "CUT.json").exists():
                if _record(output / "CUT.json") != identity:
                    raise ValueError(
                        "cut identity changed: this output was cut from another range, with "
                        "other limits or by another version"
                    )
            elif any(p.name != ".lock" for p in output.iterdir()):
                raise ValueError("cut-range output is not empty and has no CUT.json")
            else:
                atomic_json(output / "CUT.json", identity)
            pieces = []
            for index, window in enumerate(windows):
                name = f"piece-{index:04d}"
                saved = _record(output / name / "PIECE.json")
                if saved and {k: saved.get(k) for k in window} == window:
                    _check_piece(output, saved)
                    pieces.append(saved)
                    continue
                if (output / name).exists():
                    # An unfinished piece of this cut: PIECE.json is written last.
                    shutil.rmtree(output / name)
                pieces.append(_piece(reader, window, name, output, geometry))
            covered = sum(
                reader.db.execute(
                    "SELECT COUNT(*) FROM range_cells WHERE state='accepted' AND "
                    "tick_w>=? AND tick_w<?",
                    (a, b),
                ).fetchone()[0]
                for a, b in limits["columns"]
            )
            owned = sum(piece["core_faces"] for piece in pieces)
            if owned != 2 * covered or (not limits["columns_given"] and owned != receipt["faces"]):
                raise ValueError("pieces do not partition the range's accepted faces")
            reader.validate()
            result = dict(
                identity,
                status="PIECES_READY" if owned else "EMPTY",
                pieces=pieces,
                faces=dict(
                    owned=owned,
                    with_overlap=sum(piece["faces"] for piece in pieces),
                    range=receipt["faces"],
                    largest_piece=max((piece["faces"] for piece in pieces), default=0),
                ),
                # Limits are lattice sizes; three turns is the only measured piece size.
                measured_limit=dict(max_turns=MAX_TURNS, z_samples="unmeasured"),
                physical_acceptance=False,
                self_intersection="UNMEASURED",
            )
            atomic_json(output / "PIECES.json", result)
            return result
