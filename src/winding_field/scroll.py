"""Whole-scroll fields from overlapping field-prior tiles, and full-resolution CT renders.

``winding-field scroll`` splits one scroll into overlapping ``run`` tiles on a single
global field grid, runs them, merges them into one chunk checkpoint that the existing
readers (``open_field``, ``prepared mesh``/``surfaces``) accept, and renders single
meshes against CT at a chosen pitch and level:

    counted-density  sheet density counted on Lasagna cos (October recipe) as a manifest
    plan      choose tile ROIs on one global grid and write TILES.json
    tiles     run/continue the planned tiles with bounded local concurrency
    merge     blend tiles into MERGED/field/CHECKPOINT.json, FIELD.json, LEVELS.json
    render-ct flatten and render one mesh bundle against CT at --render-pitch-um

Every tile is an ordinary ``winding-field run`` (imported fibres and Lasagna,
``--field-prior`` coarse field, ``--field-scope supported``); nothing here changes
how a tile is solved. The merge is not a global solve: tiles are first levelled against
each other on the nodes they share (one constant and one tilt per tile, all overlaps
solved together), then blended. Seams are measured and reported, never certified.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

import numpy as np

from .util import atomic_json, digest, file_sha

PLAN_SCHEMA = "winding-scroll-plan-v1"
INDEXED_PLAN_SCHEMA = "winding-scroll-indexed-plan-v1"
MERGE_SCHEMA = "winding-scroll-merge-v1"
JOINS = ("overlap", "coarse", "none")
FIELD_CHUNK = 64
# Overlaps need not fill whole chunks: the merge reads tiles at any node offset. 32 nodes
# per side (1.1 mm at 34.56 um) joined a 22 mm PHerc0175A box to 0.14 sheets (median)
# with only 32 shared nodes in all; 64 costs ~1.7x the node solves of 32.
OVERLAP_STEP = 16
DEFAULT_OVERLAP = 32
SEAM_BINS = np.concatenate([np.linspace(0.0, 1.0, 1001), [2.0, 4.0, np.inf]])


def _json(path):
    return json.loads(Path(path).read_bytes())


def _integer_ratio(field_um, level_um):
    ratio = field_um / level_um
    nearest = round(ratio)
    if nearest < 1 or abs(ratio - nearest) > 1e-9 * ratio:
        raise ValueError(
            f"field spacing {field_um} µm must be a whole multiple of the CT level spacing "
            f"{level_um} µm so tiles share one grid"
        )
    return int(nearest)


# --- plan -------------------------------------------------------------------------------


def tile_ranges(nodes, core, overlap):
    """Inclusive node ranges per axis: cores partition [0, nodes); tiles add overlap.

    ``core`` is the largest core. The axis takes as few tiles as that allows, and their
    cores share its 64-node chunks evenly, the larger ones last (the last chunk may be
    partial). A plain ``core`` + remainder split left a narrow tile beside a wide one:
    on the 2026-11-25 PHerc0175A dry-run box (256 nodes, overlap 32), cores 192 + 64
    (tile edges 224 / 96) put 9.31% of seam nodes over half a winding apart, and cores
    128 + 128 (edges 160 / 160) 1.77%.
    """
    if core % FIELD_CHUNK or core <= 0:
        raise ValueError(f"tile nodes must be positive multiples of {FIELD_CHUNK}")
    if overlap % OVERLAP_STEP or overlap < 0:
        raise ValueError(f"overlap nodes must be nonnegative multiples of {OVERLAP_STEP}")
    count = -(-nodes // core)
    base, extra = divmod(-(-nodes // FIELD_CHUNK), count)
    starts = [0]
    for k in range(count - 1):
        starts.append(starts[-1] + (base + (k >= count - extra)) * FIELD_CHUNK)
    out = []
    for k, start in enumerate(starts):
        end = (starts[k + 1] if k + 1 < count else nodes) - 1
        out.append(
            dict(
                core=(start, end),
                nodes=(max(0, start - overlap), min(nodes - 1, end + overlap)),
            )
        )
    if len(out) > 1 and out[-1]["nodes"][1] - out[-1]["nodes"][0] < 1:
        raise ValueError("last tile has fewer than two nodes; change --tile-nodes")
    return out


def global_grid(bounds, ratio, level_spacing_um, origin_xyz):
    """Global node grid over selected-level voxel bounds (ZYX, exclusive upper)."""
    lo = np.asarray(bounds[0::2], np.int64)
    hi = np.asarray(bounds[1::2], np.int64)
    if (hi <= lo).any():
        raise ValueError("bounds must be increasing z0 z1 y0 y1 x0 x1")
    shape = (hi - 1 - lo) // ratio + 1
    if (shape < 2).any():
        raise ValueError("bounds give fewer than two field nodes on an axis")
    spacing = float(level_spacing_um) * ratio
    origin = [float(origin_xyz[2 - i]) + int(lo[i]) * float(level_spacing_um) for i in range(3)]
    return dict(
        voxel_lo_zyx=lo.tolist(),
        ratio=int(ratio),
        shape_zyx=shape.tolist(),
        origin_zyx_um=origin,
        spacing_um=spacing,
    )


def _coarse_supported(coarse, grid, nodes_lo, nodes_hi, *, require_anchor=False):
    """True when the coarse field's observed support touches this tile's box."""
    if coarse is None:
        return True
    source, geometry = coarse
    spacing = np.asarray(geometry["spacing_xyz"], float)[::-1]
    origin = np.asarray(geometry["origin_xyz"], float)[::-1]
    lo_um = np.asarray(grid["origin_zyx_um"]) + np.asarray(nodes_lo) * grid["spacing_um"]
    hi_um = np.asarray(grid["origin_zyx_um"]) + np.asarray(nodes_hi) * grid["spacing_um"]
    if require_anchor:
        # FieldPrior.anchor needs eight observed corners around a fine node.
        bases = []
        for axis in range(3):
            start = nodes_lo[axis]
            points = lo_um[axis] + np.arange(nodes_hi[axis] - start + 1) * grid["spacing_um"]
            positions = (points - origin[axis]) / spacing[axis]
            n = source.shape[axis]
            inside = positions[(positions >= 0) & (positions <= n - 1)]
            if not inside.size or n < 2:
                return False
            bases.append(np.unique(np.minimum(np.floor(inside).astype(int), n - 2)))
        first = np.array([b[0] for b in bases])
        end = [int(b[-1]) + 2 for b in bases]
        _, valid = source.read(first.tolist(), end)
        cells = np.ones(np.array(valid.shape) - 1, dtype=bool)
        for corner in np.ndindex(2, 2, 2):
            cells &= valid[tuple(slice(c, c + n) for c, n in zip(corner, cells.shape))]
        return bool(cells[np.ix_(*(b - a for b, a in zip(bases, first)))].any())
    first = np.maximum(0, np.floor((lo_um - origin) / spacing).astype(np.int64))
    last = np.minimum(
        np.asarray(source.shape) - 1, np.ceil((hi_um - origin) / spacing).astype(np.int64)
    )
    if (last < first).any():
        return False
    _, valid = source.read(first.tolist(), (last + 1).tolist())
    return bool(valid.any())


# --- tile size from GPU memory ------------------------------------------------------------

# A tile solved as one block holds its whole system on one GPU. Model, in float64: 121 bytes
# per node and 419 per fibre constraint row (the one-block PHerc0175A coarse), 25 %
# allocator overhead, plus the CUDA context. Fibre rows per node grow with the square of
# the field spacing (rows ~ fibre length / spacing, nodes ~ volume / spacing^3); at 34.56 um
# the densest measured PHerc0175A tile had 0.045 (752,370 rows on 256^3 nodes, 3.1 GB peak
# on the GPU), taken here with 1.5x margin. The model predicts 3.6 GB for that tile.
BYTES_PER_NODE = 121.0
BYTES_PER_FIBRE_ROW = 419.0
FIBRE_ROWS_PER_NODE_34UM = 0.045 * 1.5
ALLOCATOR_OVERHEAD = 1.25
GPU_RESERVE_BYTES = 0.5e9
GPU_USABLE = 0.85
# One block per tile: the solver settings the 34.56 um tiles were measured with.
ONE_BLOCK_RUN_ARGS = ("--rtol", "1e-7", "--maxiter", "50000", "--nonconvergence-policy", "continue")
# AMG (smoothed aggregation, built on the solve device) adds its hierarchy to the Jacobi
# footprint. Measured on a real 192^3 PHerc0175A tile (fibre weight 1000, one block, rtol
# 1e-7, GTX 1660): AMG peaked at 620 bytes per node on the GPU and 1,386 on the host
# (Jacobi: 183 and 415), and needed 618 CG iterations against Jacobi's 5,586, but each
# V-cycle iteration costs ~12x a Jacobi one: 196 s of solve against 142 s. Strong fibre
# pairs weaken the aggregation (41 iterations on a 128^3 tile with weak fibres), so Jacobi
# is the default and AMG stays opt-in (--tile-preconditioner auto or amg).
AMG_HIERARCHY_BYTES_PER_NODE = 350.0
# Below this tile edge the AMG setup is not paid back: auto uses Jacobi for smaller tiles.
AMG_MIN_TILE_NODES = 192
TILE_PRECONDITIONERS = ("auto", "amg", "jacobi")
TILE_KERNELS = ("eager", "fused")


def tile_bytes_per_node(spacing_um, preconditioner="jacobi"):
    rows = FIBRE_ROWS_PER_NODE_34UM * (float(spacing_um) / 34.56) ** 2
    extra = AMG_HIERARCHY_BYTES_PER_NODE if preconditioner == "amg" else 0.0
    return ALLOCATOR_OVERHEAD * (BYTES_PER_NODE + extra + BYTES_PER_FIBRE_ROW * rows)


def auto_tile_nodes(memory_bytes, spacing_um, overlap, preconditioner="jacobi"):
    """Largest core (a multiple of 64 nodes) whose tile, core + 2*overlap nodes per axis,
    fits ``memory_bytes`` of GPU memory when solved as one block with ``preconditioner``."""
    per_node = tile_bytes_per_node(spacing_um, preconditioner)
    usable = GPU_USABLE * float(memory_bytes) - GPU_RESERVE_BYTES
    edge = int((max(usable, 0.0) / per_node) ** (1.0 / 3.0) + 1e-9)
    core = (edge - 2 * overlap) // FIELD_CHUNK * FIELD_CHUNK
    if core < FIELD_CHUNK:
        raise ValueError(
            f"{memory_bytes / 2**30:.1f} GiB per tile cannot hold a {FIELD_CHUNK}-node core "
            f"plus {overlap} overlap nodes per side as one block; use a larger GPU, fewer "
            "--jobs-per-gpu, a smaller --overlap-nodes or an explicit --tile-nodes"
        )
    tile = core + 2 * overlap
    return core, dict(
        preconditioner=preconditioner,
        bytes_per_node=per_node,
        tile_nodes_per_axis=tile,
        estimated_peak_bytes=tile**3 * per_node + GPU_RESERVE_BYTES,
    )


def auto_tile_size(memory_bytes, spacing_um, overlap, preconditioner="auto"):
    """Tile core and sizing for one GPU share. ``auto``: AMG with the largest tile that fits
    its memory model, as long as the tile is at least AMG_MIN_TILE_NODES per axis; below
    that, Jacobi with the largest tile that fits Jacobi's (smaller) footprint."""
    if preconditioner not in TILE_PRECONDITIONERS:
        raise ValueError(f"tile preconditioner must be one of {', '.join(TILE_PRECONDITIONERS)}")
    if preconditioner != "auto":
        return auto_tile_nodes(memory_bytes, spacing_um, overlap, preconditioner)
    try:
        core, sizing = auto_tile_nodes(memory_bytes, spacing_um, overlap, "amg")
    except ValueError:
        core, sizing = None, None
    if core is not None and sizing["tile_nodes_per_axis"] >= AMG_MIN_TILE_NODES:
        return core, sizing
    return auto_tile_nodes(memory_bytes, spacing_um, overlap, "jacobi")


def visible_gpus():
    """[(id, total memory bytes)] of the GPUs a child process may use.

    Queried in a short-lived interpreter so this process never holds a CUDA context.
    Ids follow CUDA_VISIBLE_DEVICES when it is set.
    """
    code = (
        "import json, torch\n"
        "n = torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
        "print(json.dumps([torch.cuda.get_device_properties(i).total_memory for i in range(n)]))"
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=True
        )
        memory = [int(v) for v in json.loads(done.stdout.strip().splitlines()[-1])]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = (
        [v.strip() for v in visible.split(",") if v.strip()]
        if visible
        else [str(i) for i in range(len(memory))]
    )
    return list(zip(ids, memory))


AFV_APPLICATION_ID = 1447249475


def _afv_geometry_and_bounds(afv, geometry_path=None, *, inventory=None):
    import sqlite3

    afv = Path(afv).resolve()
    source_sha = file_sha(afv) if inventory is None else inventory["sha"]
    uri = afv.as_uri() + "?mode=ro&immutable=1"
    src = sqlite3.connect(uri, uri=True)
    try:
        if src.execute("PRAGMA application_id").fetchone() != (AFV_APPLICATION_ID,):
            raise ValueError("not an AFV v1 file")
        header = {k: v for k, v in src.execute("SELECT key,value FROM metadata")}
        frame = json.loads(header.get("frame", "{}"))
        geometry_bytes = (
            Path(geometry_path).expanduser().resolve().read_bytes()
            if geometry_path is not None
            else None
        )
        geom = json.loads(geometry_bytes) if geometry_bytes is not None else None
        origin_raw = (
            frame["origin_xyz_um"]
            if "origin_xyz_um" in frame
            else (geom or {}).get("origin_xyz_um")
        )
        spacing_raw = (
            frame["spacing_xyz_um"]
            if "spacing_xyz_um" in frame
            else (geom or {}).get("spacing_xyz_um")
        )
        if origin_raw is None or spacing_raw is None:
            raise ValueError(
                "splitting needs an AFV with an embedded µm frame or --fibres-geometry"
            )
        origin = np.asarray(origin_raw, float)
        spacing = np.asarray(spacing_raw, float)
        if (
            origin.shape != (3,)
            or spacing.shape != (3,)
            or not (
                np.isfinite(origin).all() and np.isfinite(spacing).all() and (spacing > 0).all()
            )
        ):
            raise ValueError(
                "splitting needs an AFV with an embedded µm frame or --fibres-geometry"
            )
        if inventory is not None:
            return dict(
                afv=afv,
                origin=origin,
                spacing=spacing,
                geometry_sha=hashlib.sha256(geometry_bytes).hexdigest() if geometry_bytes else None,
            )
        schema = [
            sql
            for (name, sql) in src.execute(
                "SELECT name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"
            )
            if not name.startswith("block_bounds_")
        ]
        has_bounds = any("block_bounds" in s for s in schema)
        # Bounds come from the block points themselves, not the stored fibre columns.
        extent = {}
        for fid, raw in src.execute("SELECT fiber_id,points FROM blocks"):
            points = np.frombuffer(raw, dtype="<f8").reshape(-1, 3)
            low, high = points.min(0), points.max(0)
            if fid in extent:
                extent[fid] = (np.minimum(extent[fid][0], low), np.maximum(extent[fid][1], high))
            else:
                extent[fid] = (low, high)
        bounds = np.array(
            [
                (fid, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
                for fid, (lo, hi) in sorted(extent.items())
            ],
            dtype=np.float64,
        ).reshape(-1, 7)
        if not np.isfinite(bounds).all():
            raise ValueError("nonfinite AFV block points")
        page_size = src.execute("PRAGMA page_size").fetchone()[0]
    finally:
        src.close()
    return dict(
        afv=afv,
        uri=uri,
        source_sha=source_sha,
        origin=origin,
        spacing=spacing,
        schema=schema,
        has_bounds=has_bounds,
        bounds=bounds,
        page_size=page_size,
    )


def _afv_box_supported(info, lo_um, hi_um, margin_um):
    bounds = info["bounds"]
    if not len(bounds):
        return False
    origin, spacing = info["origin"], info["spacing"]
    lo = (np.asarray(lo_um) - margin_um - origin) / spacing
    hi = (np.asarray(hi_um) + margin_um - origin) / spacing
    pick = (
        (bounds[:, 2] >= lo[0]) & (bounds[:, 1] <= hi[0])
        & (bounds[:, 4] >= lo[1]) & (bounds[:, 3] <= hi[1])
        & (bounds[:, 6] >= lo[2]) & (bounds[:, 5] <= hi[2])
    )  # fmt: skip
    return bool(pick.any())


def split_afv(afv, boxes, out_dir, margin_um, *, geometry_path=None, precomputed=None):
    """Write one AFV per tile with every fibre whose stored bounds touch its µm box.

    ``boxes`` maps tile id to (lo_xyz_um, hi_xyz_um). Fibres are copied whole with their
    blocks, bounds index and original metadata, so ``run`` still clips them exactly to
    its ROI; only the per-tile scan of the full scroll AFV is avoided. Counts in the
    copied header are updated and a ``scroll_split`` provenance key is added.
    """
    import sqlite3

    info = (
        precomputed
        if precomputed is not None
        else _afv_geometry_and_bounds(afv, geometry_path=geometry_path)
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    origin, spacing = info["origin"], info["spacing"]
    bounds = info["bounds"]
    schema = info["schema"]
    has_bounds = info["has_bounds"]
    page_size = info["page_size"]
    source_sha = info["source_sha"]
    uri = info["uri"]
    counts = {}
    for tile_id, (lo_um, hi_um) in boxes.items():
        lo = (np.asarray(lo_um) - margin_um - origin) / spacing
        hi = (np.asarray(hi_um) + margin_um - origin) / spacing
        pick = (
            (bounds[:, 2] >= lo[0]) & (bounds[:, 1] <= hi[0])
            & (bounds[:, 4] >= lo[1]) & (bounds[:, 3] <= hi[1])
            & (bounds[:, 6] >= lo[2]) & (bounds[:, 5] <= hi[2])
        )  # fmt: skip
        ids = bounds[pick, 0].astype(np.int64)
        target = out_dir / f"{tile_id}.afv"
        partial = out_dir / f".{tile_id}.afv.partial"
        partial.unlink(missing_ok=True)
        dst = sqlite3.connect(str(partial), uri=True)
        try:
            dst.execute(f"PRAGMA page_size={int(page_size)}")
            dst.execute("PRAGMA journal_mode=OFF")
            dst.execute("ATTACH DATABASE ? AS src", (uri,))
            for sql in schema:
                dst.execute(sql)
            dst.execute("CREATE TEMP TABLE pick(id INTEGER PRIMARY KEY)")
            dst.executemany("INSERT INTO pick VALUES (?)", ((int(i),) for i in ids))
            dst.execute("INSERT INTO metadata SELECT * FROM src.metadata")
            dst.execute("INSERT INTO fibers SELECT f.* FROM src.fibers f JOIN pick USING(id)")
            dst.execute(
                "INSERT INTO blocks SELECT b.* FROM src.blocks b "
                "JOIN pick p ON p.id=b.fiber_id ORDER BY b.id"
            )
            if has_bounds:
                dst.execute(
                    "INSERT INTO block_bounds SELECT bb.* FROM src.block_bounds bb "
                    "JOIN blocks b ON b.id=bb.id"
                )
            fibres, points = dst.execute(
                "SELECT count(*),coalesce(sum(point_count),0) FROM fibers"
            ).fetchone()
            blocks = dst.execute("SELECT count(*) FROM blocks").fetchone()[0]
            for key, value in (
                ("fiber_count", fibres),
                ("point_count", points),
                ("block_count", blocks),
                (
                    "scroll_split",
                    dict(
                        parent_sha256=source_sha,
                        tile=tile_id,
                        box_xyz_um=[list(map(float, lo_um)), list(map(float, hi_um))],
                        margin_um=margin_um,
                        rule="whole fibres whose stored bounds intersect the box",
                    ),
                ),
            ):
                dst.execute(
                    "INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, json.dumps(value))
                )
            dst.commit()
            dst.execute("DETACH DATABASE src")
            dst.execute(f"PRAGMA application_id={AFV_APPLICATION_ID}")
            dst.execute("PRAGMA user_version=1")
            dst.commit()
        finally:
            dst.close()
        os.replace(partial, target)
        counts[tile_id] = dict(path=str(target), fibres=int(fibres), blocks=int(blocks))
    return counts


_WINDING_PLAN_FLAGS = (
    ("winding_model_path", "--winding-model-path", lambda v: str(Path(v).resolve())),
    ("winding_tiles", "--winding-tiles", lambda v: str(Path(v).resolve())),
    ("winding_tile_size", "--winding-tile-size", str),
    ("winding_tile_stride", "--winding-tile-stride", str),
    ("phase_pair_weight", "--phase-pair-weight", repr),
    ("max_phase_span_turns", "--max-phase-span-turns", repr),
    ("embedding_pair_weight", "--embedding-pair-weight", repr),
    ("embedding_min_cosine", "--embedding-min-cosine", repr),
    ("afv_cut_phase_turns", "--afv-cut-phase-turns", repr),
    ("afv_cut_min_cosine", "--afv-cut-min-cosine", repr),
)


def plan_indexed(argv, inventory):
    """Plan using the block extents that the notebook used to choose its CT bounds."""
    return plan(_parser().parse_args(["plan", "--index-fibres", *argv]), inventory=inventory)


def plan(args, *, inventory=None):
    from .surface_sources import FieldSource
    from .workflow import open_volume

    surface_model = getattr(args, "surface_model", "lasagna")
    if surface_model not in ("lasagna", "winding-surface"):
        raise ValueError("invalid --surface-model")
    winding_set = [
        attr for attr, _, _ in _WINDING_PLAN_FLAGS if getattr(args, attr, None) is not None
    ]
    if surface_model == "lasagna":
        if not getattr(args, "coarse", None) or not getattr(args, "lasagna_input", None):
            raise ValueError("lasagna scroll plans require --coarse and --lasagna-input")
        if winding_set:
            raise ValueError("--surface-model lasagna conflicts with winding-surface options")
    else:
        if getattr(args, "lasagna_input", None):
            raise ValueError("--surface-model winding-surface conflicts with --lasagna-input")
        if getattr(args, "winding_tiles", None) and any(
            getattr(args, k, None) is not None
            for k in ("winding_model_path", "winding_tile_size", "winding_tile_stride")
        ):
            raise ValueError(
                "--winding-tiles conflicts with --winding-model-path, --winding-tile-size and --winding-tile-stride"
            )

    indexed = getattr(args, "index_fibres", False)
    if indexed and (surface_model != "winding-surface" or not args.split_fibres):
        raise ValueError("--index-fibres requires winding-surface without --no-split-fibres")
    if indexed and any(
        arg.split("=")[0]
        in {
            "--fibres",
            "--fibres-geometry",
            "--roi",
            "--output",
            "--source",
            "--until",
            "--reuse-from",
            "--field-prior",
            "--field-prior-calibration",
            "--field-scope",
        }
        for arg in args.run_arg or []
    ):
        raise ValueError("Do not override indexed plan inputs with --run-arg")
    if inventory is not None and not indexed:
        raise ValueError("An AFV inventory requires --index-fibres")
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("plan output must be a new directory")
    volume = open_volume(
        dict(
            source=args.source,
            voxel_um=args.voxel_um,
            level=args.level,
            cache=str(output.parent / (output.name + ".ct-cache")),
        )
    )
    try:
        ct_frame = digest(volume.identity) if indexed and getattr(args, "coarse", None) else None
        spacing = np.asarray(volume.spacing_xyz, float)
        if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0):
            raise ValueError("scroll tiles require isotropic CT spacing")
        ratio = _integer_ratio(args.field_spacing_um, float(spacing[0]))
        stride = (
            args.stride
            if args.stride is not None
            else (1 if surface_model == "winding-surface" else ratio)
        )
        if stride < 1 or ratio % stride:
            raise ValueError("--stride must divide the field/CT spacing ratio")
        shape = list(volume.shape)
        bounds = args.bounds or [0, shape[0], 0, shape[1], 0, shape[2]]
        for i in range(3):
            if not 0 <= bounds[2 * i] < bounds[2 * i + 1] <= shape[i]:
                raise ValueError("bounds outside the selected CT level")
        grid = global_grid(bounds, ratio, float(spacing[0]), volume.origin_xyz)
        ct = dict(
            source=str(args.source),
            voxel_um=args.voxel_um,
            level=args.level,
            level_spacing_um=float(spacing[0]),
            shape_zyx=shape,
            identity_sha256=hashlib.sha256(
                json.dumps(volume.identity, sort_keys=True, default=str).encode()
            ).hexdigest(),
        )
    finally:
        close = getattr(volume, "close", None)
        if close:
            close()

    coarse_dir = Path(args.coarse).resolve() if getattr(args, "coarse", None) else None
    coarse_meta = _json(coarse_dir / "FIELD.json") if coarse_dir is not None else None
    if indexed and coarse_dir is not None:
        if coarse_meta["geometry"]["frame"] != ct_frame:
            raise ValueError("Coarse field and fine plan must use the same CT frame")
        if not (coarse_dir / "CALIBRATION.json").is_file():
            raise ValueError("Coarse field has no calibration")
    coarse = (
        FieldSource(
            dict(
                kind="chunks",
                path=str(coarse_dir / "field/CHECKPOINT.json"),
                sha256=coarse_meta["checkpoint_sha256"],
                support_policy="observed",
            ),
            coarse_meta["geometry"],
            # Hold the decoded coarse in memory across tiles: a one-block coarse is a single
            # chunk (PHerc0175A: 625 x 404 x 482 nodes, ~1.1 GB decoded); with a smaller budget
            # every tile decoded it again (336 tiles: 48 min of planning instead of seconds).
            cache_bytes=4 << 30,
        )
        if coarse_dir is not None
        else None
    )
    afv_geom = getattr(args, "fibres_geometry", None)
    if indexed and inventory is None:
        from .afv_index import inventory as read_inventory

        inventory = read_inventory(args.fibres)
    afv_precomputed = (
        _afv_geometry_and_bounds(args.fibres, geometry_path=afv_geom, inventory=inventory)
        if coarse is None or indexed
        else None
    )

    tile_memory = None
    tile_nodes = args.tile_nodes
    if str(tile_nodes) == "auto":
        if args.gpu_memory_gib:
            memory = float(args.gpu_memory_gib) * 2**30
            source = "--gpu-memory-gib"
        else:
            gpus = visible_gpus()
            if not gpus:
                raise ValueError(
                    "--tile-nodes auto needs a visible GPU or --gpu-memory-gib (the memory of "
                    "each GPU that will run the tiles)"
                )
            memory = min(m for _, m in gpus)
            source = f"smallest of {len(gpus)} visible GPUs"
        if args.jobs_per_gpu < 1:
            raise ValueError("--jobs-per-gpu must be at least 1")
        tile_nodes, sizing = auto_tile_size(
            memory / args.jobs_per_gpu,
            grid["spacing_um"],
            args.overlap_nodes,
            args.tile_preconditioner,
        )
        tile_memory = dict(
            mode="auto",
            gpu_memory_bytes=int(memory),
            source=source,
            jobs_per_gpu=int(args.jobs_per_gpu),
            core_nodes=int(tile_nodes),
            **sizing,
        )
    else:
        tile_nodes = int(tile_nodes)
    # Fixed-size tiles are solved in 64-node blocks, where the AMG setup does not pay off.
    preconditioner = (
        tile_memory["preconditioner"]
        if tile_memory
        else ("jacobi" if args.tile_preconditioner == "auto" else args.tile_preconditioner)
    )
    axes = [tile_ranges(n, tile_nodes, args.overlap_nodes) for n in grid["shape_zyx"]]
    grid_origin_xyz = np.asarray(grid["origin_zyx_um"])[::-1]
    margin_um = 2 * grid["spacing_um"]
    tiles = []
    if coarse is not None:
        with coarse:
            for key in itertools.product(*(range(len(a)) for a in axes)):
                nodes_lo = [axes[i][k]["nodes"][0] for i, k in enumerate(key)]
                nodes_hi = [axes[i][k]["nodes"][1] for i, k in enumerate(key)]
                core_lo = [axes[i][k]["core"][0] for i, k in enumerate(key)]
                core_hi = [axes[i][k]["core"][1] for i, k in enumerate(key)]
                roi = []
                for i in range(3):
                    start = grid["voxel_lo_zyx"][i] + nodes_lo[i] * ratio
                    roi += [start, grid["voxel_lo_zyx"][i] + nodes_hi[i] * ratio + 1]
                tiles.append(
                    dict(
                        id="-".join(f"{k:03d}" for k in key),
                        key=list(key),
                        nodes_lo=nodes_lo,
                        nodes_hi=nodes_hi,
                        core_lo=core_lo,
                        core_hi=core_hi,
                        roi=roi,
                        supported=_coarse_supported(
                            (coarse, coarse_meta["geometry"]),
                            grid,
                            nodes_lo,
                            nodes_hi,
                            require_anchor=indexed,
                        ),
                    )
                )
    else:
        for key in itertools.product(*(range(len(a)) for a in axes)):
            nodes_lo = [axes[i][k]["nodes"][0] for i, k in enumerate(key)]
            nodes_hi = [axes[i][k]["nodes"][1] for i, k in enumerate(key)]
            core_lo = [axes[i][k]["core"][0] for i, k in enumerate(key)]
            core_hi = [axes[i][k]["core"][1] for i, k in enumerate(key)]
            roi = []
            for i in range(3):
                start = grid["voxel_lo_zyx"][i] + nodes_lo[i] * ratio
                roi += [start, grid["voxel_lo_zyx"][i] + nodes_hi[i] * ratio + 1]
            t_lo_um = grid_origin_xyz + np.asarray(nodes_lo)[::-1] * grid["spacing_um"]
            t_hi_um = grid_origin_xyz + np.asarray(nodes_hi)[::-1] * grid["spacing_um"]
            tiles.append(
                dict(
                    id="-".join(f"{k:03d}" for k in key),
                    key=list(key),
                    nodes_lo=nodes_lo,
                    nodes_hi=nodes_hi,
                    core_lo=core_lo,
                    core_hi=core_hi,
                    roi=roi,
                    supported=not indexed
                    and _afv_box_supported(afv_precomputed, t_lo_um, t_hi_um, margin_um),
                )
            )
    if surface_model == "lasagna":
        run_args = [
            "--source", str(args.source),
            "--voxel-um", repr(args.voxel_um),
            "--level", str(args.level),
            "--stride", str(stride),
            "--field-spacing-um", repr(args.field_spacing_um),
            "--fibres", str(Path(args.fibres).resolve()),
            "--lasagna-input", str(Path(args.lasagna_input).resolve()),
            "--field-prior", str(coarse_dir),
            "--field-scope", "supported",
            # Tiles orient sheets from the scroll centre and use the coarse's spacing.
            "--field-prior-calibration", "inherit",
            "--sweeps", str(1 if tile_memory else args.sweeps),
            "--device", args.device,
            "--threads", str(args.threads),
            "--import-workers", str(args.import_workers),
            "--until", "field",
        ]  # fmt: skip
        if afv_geom:
            run_args += ["--fibres-geometry", str(Path(afv_geom).resolve())]
    else:
        run_args = [
            "--source", str(args.source),
            "--voxel-um", repr(args.voxel_um),
            "--level", str(args.level),
            "--stride", str(stride),
            "--field-spacing-um", repr(args.field_spacing_um),
            "--prediction", "winding-surface",
            "--field-orientation", "tile-sync",
            "--fibres", str(Path(args.fibres).resolve()),
        ]  # fmt: skip
        if afv_geom:
            run_args += ["--fibres-geometry", str(Path(afv_geom).resolve())]
        if coarse_dir is not None:
            run_args += [
                "--field-prior", str(coarse_dir),
                "--field-scope", "supported",
                "--field-prior-calibration", "inherit",
            ]  # fmt: skip
        for attr, flag, fmt in _WINDING_PLAN_FLAGS:
            val = getattr(args, attr, None)
            if val is not None:
                run_args += [flag, fmt(val)]
        run_args += [
            "--sweeps", str(1 if tile_memory else args.sweeps),
            "--device", args.device,
            "--threads", str(args.threads),
            "--import-workers", str(args.import_workers),
            "--until", "field",
        ]  # fmt: skip
    if tile_memory:
        # One block per tile: the largest tile edge is the solver block.
        edge = max(t["nodes_hi"][i] - t["nodes_lo"][i] + 1 for t in tiles for i in range(3))
        run_args += ["--field-chunk", str(edge), *ONE_BLOCK_RUN_ARGS]
    if preconditioner == "amg":
        run_args += ["--preconditioner", "amg"]
    if args.tile_kernel == "fused":
        run_args += ["--field-kernel", "fused"]
    run_args += list(args.run_arg or [])
    document = dict(
        schema=INDEXED_PLAN_SCHEMA if indexed else PLAN_SCHEMA,
        created_unix=time.time(),
        ct=ct,
        grid=grid,
        field_chunk=FIELD_CHUNK,
        tile_nodes=tile_nodes,
        overlap_nodes=args.overlap_nodes,
        tile_memory=tile_memory,
        coarse=(
            dict(path=str(coarse_dir), checkpoint_sha256=coarse_meta["checkpoint_sha256"])
            if coarse_dir is not None
            else None
        ),
        run_args=run_args,
        tiles=tiles,
    )
    if indexed and coarse_dir is not None:
        document["coarse"].update(
            field_sha256=file_sha(coarse_dir / "FIELD.json"),
            calibration_sha256=file_sha(coarse_dir / "CALIBRATION.json"),
        )
    if surface_model == "winding-surface":
        document["surface_model"] = "winding-surface"
    output.mkdir(parents=True)
    if indexed:
        from .afv_index import write_index

        write_index(output, document, inventory, axes, afv_precomputed, afv_geom)
    supported_tiles = [t for t in tiles if t["supported"]]
    if not indexed and args.split_fibres and supported_tiles:
        origin = np.asarray(grid["origin_zyx_um"])[::-1]
        boxes = {
            t["id"]: (
                origin + np.asarray(t["nodes_lo"])[::-1] * grid["spacing_um"],
                origin + np.asarray(t["nodes_hi"])[::-1] * grid["spacing_um"],
            )
            for t in supported_tiles
        }
        split = split_afv(
            args.fibres,
            boxes,
            output / "fibres",
            margin_um,
            geometry_path=afv_geom,
            precomputed=afv_precomputed,
        )
        for tile in supported_tiles:
            tile["fibres"] = split[tile["id"]]
    atomic_json(output / "TILES.json", document)
    supported = len(supported_tiles)
    return dict(
        status="PLANNED",
        plan=str(output / "TILES.json"),
        grid_shape_zyx=grid["shape_zyx"],
        spacing_um=grid["spacing_um"],
        tiles=len(tiles),
        supported_tiles=supported,
    )


# --- tiles ------------------------------------------------------------------------------


def _tile_done(run):
    try:
        state = _json(run / "RUN.json")
    except (OSError, ValueError):
        return False
    return "field" in state.get("stages", {}) and (run / "FIELD.json").is_file()


def _ready_for_merge(run):
    # A normal --until field stop is PAUSED because later mesh stages are optional.
    return _tile_done(run) and _json(run / "RUN.json").get("status") in {"PAUSED", "COMPLETE"}


def _run_until(run_args):
    """The stage a tile run stops after: the last --until wins, as in argparse."""
    until = "field"
    for k, arg in enumerate(run_args):
        if arg == "--until" and k + 1 < len(run_args):
            until = run_args[k + 1]
        elif arg.startswith("--until="):
            until = arg.split("=", 1)[1]
    return until


def _tile_prepared(run, until):
    """True when a plan that stops before the field (e.g. --run-arg=--until=fibres) left
    this tile at that stage: its inputs are ready for `scroll tiles` to solve later."""
    if until == "field":
        return False
    try:
        state = _json(run / "RUN.json")
    except (OSError, ValueError):
        return False
    return until in state.get("stages", {})


def _cleanup_tile_surface_cache(run):
    tiles_dir = Path(run) / "winding-surface-source" / "tiles"
    if not tiles_dir.is_dir():
        return
    for item in tiles_dir.glob("*.npz"):
        item.unlink(missing_ok=True)


def _read_plan(root):
    document = _json(root / "TILES.json")
    if document.get("schema") not in (PLAN_SCHEMA, INDEXED_PLAN_SCHEMA):
        raise ValueError("not a scroll tile plan")
    indexed = document["schema"] == INDEXED_PLAN_SCHEMA
    if ("fibre_index" in document) != indexed or any(
        ("fibre_range" in t) != indexed for t in document["tiles"]
    ):
        raise ValueError("Missing AFV index or tile range")
    if indexed:
        from .afv_index import check_plan

        check_plan(document)
        prior = document.get("coarse")
        if prior:
            path = Path(prior["path"])
            for name, key in (
                ("FIELD.json", "field_sha256"),
                ("CALIBRATION.json", "calibration_sha256"),
                ("field/CHECKPOINT.json", "checkpoint_sha256"),
            ):
                if file_sha(path / name) != prior[key]:
                    raise ValueError(f"Coarse field changed since planning: {name}")
    return document


def run_tiles(args):
    root = Path(args.plan).resolve()
    document = _read_plan(root)
    indexed = "fibre_index" in document
    wanted = set(args.ids or [])
    queue = [t for t in document["tiles"] if t["supported"] and (not wanted or t["id"] in wanted)]
    for name in ("tiles", "logs", "status", "cache"):
        (root / name).mkdir(exist_ok=True)
    executable = (
        list(args.executable) if args.executable else [sys.executable, "-m", "winding_field"]
    )
    run_args = list(document.get("run_args", []))
    cleanup_surface = bool(getattr(args, "cleanup_surface_cache", False))
    on_cpu = "--device" in run_args and run_args[run_args.index("--device") + 1].startswith("cpu")
    if args.gpus is not None:
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    else:
        gpus = [] if on_cpu else [g for g, _ in visible_gpus()]
    until = _run_until(run_args)
    per_gpu = int((document.get("tile_memory") or {}).get("jobs_per_gpu", 1))
    jobs = args.jobs or (len(gpus) * per_gpu if gpus else 1)
    work = root
    scratch = getattr(args, "surface_scratch", None)
    batch = getattr(args, "surface_batch", 1)
    settings = root / "LOCAL_SURFACE.json"
    if not scratch and settings.exists():
        raise ValueError("Resume this plan with --surface-scratch and its original batch limit")
    if batch != 1 and not scratch:
        raise ValueError("--surface-batch requires --surface-scratch")
    if scratch:
        from .scroll_checkpoint import local_root, publish

        if (
            not cleanup_surface
            or until != "field"
            or document.get("surface_model") != "winding-surface"
            or any(a.split("=")[0] == "--winding-tiles" for a in run_args)
        ):
            raise ValueError(
                "--surface-scratch requires inferred surfaces, --until field and --cleanup-surface-cache"
            )
        if args.jobs not in (None, 1):
            raise ValueError("--surface-scratch supports one tile at a time")
        jobs = 1
        work = local_root(scratch, root)
        if (
            work.is_symlink()
            or (work / "tiles").is_symlink()
            or work == root
            or work in root.parents
        ):
            raise ValueError("unsafe scratch directory")
        (work / "tiles").mkdir(parents=True, exist_ok=True)
        # Avoid thousands of remote stat calls on an empty Drive plan.
        existing = {p.name for p in (root / "tiles").iterdir()} if indexed else None
        for tile in queue:
            tid = tile["id"]
            if (
                not tid
                or Path(tid).name != tid
                or tid in (".", "..")
                or (work / "tiles" / tid).is_symlink()
            ):
                raise ValueError("unsafe scratch tile id")
            if existing is not None and tid not in existing:
                continue
            dest = root / "tiles" / tid
            if dest.exists() and (
                not _tile_done(dest) or not (dest / "MERGE_INPUT.json").is_file()
            ):
                raise ValueError(
                    "Finish the existing tile without --surface-scratch or use a new plan"
                )
        options = dict(batch=batch, root=str(work))
        if settings.exists() and _json(settings)["batch"] != batch:
            raise ValueError("surface batch changed; use a new plan")
        atomic_json(settings, options)

    if indexed:
        from .indexed_runner import run_indexed

        return run_indexed(args, root, document, queue, work, gpus, batch)

    # Each tile process sees one GPU; tiles go to the least loaded one.
    load = {g: 0 for g in gpus}
    running = {}
    results = {}
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        for tile_id in running:
            folder = work / "tiles" / tile_id
            if folder.is_dir():
                (folder / "STOP").touch()

    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        pending = list(queue)
        while pending or running:
            while pending and len(running) < jobs and not stopping:
                tile = pending.pop(0)
                run = root / "tiles" / tile["id"]
                if _tile_done(run):
                    if scratch:
                        status_path = root / "status" / (tile["id"] + ".json")
                        if not status_path.exists() or _json(status_path).get("status") != "DONE":
                            atomic_json(status_path, dict(status="DONE", exit_code=0, seconds=0))
                    if cleanup_surface:
                        _cleanup_tile_surface_cache(run)
                    results[tile["id"]] = "DONE"
                    continue
                if scratch:
                    run = work / "tiles" / tile["id"]
                    if _ready_for_merge(run):
                        publish(run, root / "tiles" / tile["id"])
                        atomic_json(
                            root / "status" / (tile["id"] + ".json"),
                            dict(status="DONE", exit_code=0, seconds=0),
                        )
                        results[tile["id"]] = "DONE"
                        shutil.rmtree(run)
                        continue
                if (run / "RUN.json").exists():
                    command = executable + ["field", str(run)]
                else:
                    roi = [str(v) for v in tile["roi"]]
                    run_args = list(document["run_args"])
                    if "fibres" in tile:
                        run_args[run_args.index("--fibres") + 1] = tile["fibres"]["path"]
                    command = executable + [
                        "run",
                        *run_args,
                        "--roi",
                        *roi,
                        "--cache",
                        str(
                            Path(args.cache).resolve()
                            if args.cache
                            else work / "cache"
                            if scratch
                            else root / "cache" / tile["id"]
                        ),
                        "--output",
                        str(run),
                    ]
                log = open(root / "logs" / f"{tile['id']}.log", "ab")
                log.write(f"\n# {time.strftime('%FT%T')} {' '.join(command)}\n".encode())
                log.flush()
                gpu, env = None, None
                if gpus:
                    gpu = min(gpus, key=lambda g: load[g])
                    load[gpu] += 1
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                    log.write(f"# GPU {gpu}\n".encode())
                    log.flush()
                if scratch:
                    env = dict(env or os.environ, WF_LOCAL_SURFACE_BATCH=str(batch))
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
                running[tile["id"]] = (process, log, time.time(), gpu)
            if not running:
                break
            time.sleep(1.0)
            for tile_id, (process, log, started, gpu) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[tile_id]
                if gpu is not None:
                    load[gpu] -= 1
                run = work / "tiles" / tile_id
                done = (code == 0 and _ready_for_merge(run)) if scratch else _tile_done(run)
                if done:
                    state = "DONE"
                    if scratch:
                        publish(run, root / "tiles" / tile_id)
                    elif cleanup_surface:
                        _cleanup_tile_surface_cache(run)
                elif code == 0 and _tile_prepared(run, until):
                    state = "PREPARED"
                else:
                    state = "STOPPED" if stopping else "FAILED"
                results[tile_id] = state
                atomic_json(
                    root / "status" / f"{tile_id}.json",
                    dict(status=state, exit_code=code, seconds=time.time() - started),
                )
                if scratch:
                    if state == "DONE":
                        shutil.rmtree(run)
                    else:
                        pending.clear()
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)
    counts = {
        s: sum(v == s for v in results.values()) for s in ("DONE", "PREPARED", "FAILED", "STOPPED")
    }
    if counts["DONE"] == len(queue):
        status = "TILES_DONE"
    elif counts["PREPARED"] and counts["DONE"] + counts["PREPARED"] == len(queue):
        # Every tile stopped where the plan asked (--until): rerun to solve them.
        status = "TILES_PREPARED"
    else:
        status = "INCOMPLETE"
    return dict(
        status=status,
        jobs=jobs,
        gpus=gpus,
        **counts,
    )


# --- merge ------------------------------------------------------------------------------


def _ramp(index, lo, hi, last, width):
    """Linear cross-fade weight over ``width`` nodes on interior tile faces only."""
    w = np.ones(index.shape, np.float64)
    if lo > 0:
        w = np.minimum(w, (index - lo + 0.5) / width)
    if hi < last:
        w = np.minimum(w, (hi - index + 0.5) / width)
    return np.clip(w, 0.0, 1.0)


def _encode(values, observed):
    """The core BlockStore payload codec: float32 delta + float64 offset + packed bits."""
    offset = np.float64(values.mean())
    delta = (values - offset).astype(np.float32)
    restored = delta.astype(np.float64) + offset
    error = float(np.max(np.abs(restored - values)))
    if not (np.isfinite(delta).all() and np.isfinite(restored).all() and math.isfinite(error)):
        raise ValueError("nonfinite merged chunk encoding")
    stream = io.BytesIO()
    np.savez_compressed(stream, delta=delta, offset=offset, observed=np.packbits(observed))
    return stream.getvalue(), error


class _Tile:
    def __init__(self, plan_root, tile, grid):
        from .artifacts import Tiles
        from .surface_sources import FieldSource

        self.tile = tile
        self.run = Path(plan_root) / "tiles" / tile["id"]
        meta = _json(self.run / "FIELD.json")
        self.geometry = meta["geometry"]
        self.prepared = _json(self.run / "PREPARED.json")
        expected = [tile["nodes_hi"][i] - tile["nodes_lo"][i] + 1 for i in range(3)]
        if list(self.geometry["shape_zyx"]) != expected:
            raise ValueError(f"tile {tile['id']} field shape differs from its plan")
        offset_um = np.asarray(self.geometry["origin_xyz"], float)[::-1] - grid["origin_zyx_um"]
        offset = offset_um / grid["spacing_um"]
        if not np.allclose(offset, tile["nodes_lo"], atol=1e-6) or not np.allclose(
            self.geometry["spacing_xyz"], grid["spacing_um"], rtol=1e-12, atol=0
        ):
            raise ValueError(f"tile {tile['id']} is not on the plan grid")
        descriptor = dict(
            kind="chunks",
            path=str(self.run / "field/CHECKPOINT.json"),
            sha256=meta["checkpoint_sha256"],
        )
        self.stored = FieldSource(
            dict(descriptor, support_policy="stored"), self.geometry, cache_bytes=64 << 20
        )
        self.observed = FieldSource(
            dict(descriptor, support_policy="observed"), self.geometry, cache_bytes=64 << 20
        )
        self.maps = (
            None
            if (self.run / "MERGE_INPUT.json").exists()
            else Tiles(self.run / "maps", readonly=True)
        )
        self.phase = None
        self.lo = np.asarray(tile["nodes_lo"])
        self.hi = np.asarray(tile["nodes_hi"])
        self.core_lo = np.asarray(tile["core_lo"])
        self.core_hi = np.asarray(tile["core_hi"])
        manifest = _json(self.run / "field/CHECKPOINT.json")
        self.chunk = int(manifest["chunk"])
        self.chunks = [tuple(map(int, k.split("-"))) for k in manifest["chunks"]]

    def close(self):
        self.stored.close()
        self.observed.close()
        if self.maps is not None:
            self.maps.close()
        self.phase = None

    def merge_phase(self, lo, hi):
        from .field import map_axes

        if self.maps is not None:
            channel = (
                "surface_phase"
                if self.prepared.get("surface_method") in ("lasagna", "winding-surface")
                else "presence"
            )
            return self.maps.sample((channel,), map_axes(self.prepared, self.geometry, lo, hi))[
                channel
            ]
        if self.phase is None:
            phase = self.run / "phase.npy"
            if file_sha(phase) != _json(self.run / "MERGE_INPUT.json")["phase_sha256"]:
                raise ValueError("corrupt merge phase grid")
            self.phase = np.load(phase, mmap_mode="r", allow_pickle=False)
            if list(self.phase.shape) != self.geometry["shape_zyx"]:
                raise ValueError("invalid merge phase grid shape")
        return self.phase[tuple(map(slice, lo, hi))]


CORRECTION_STEP = 4


def tile_correction(task):
    """Low-pass of (tile - coarse) on a CORRECTION_STEP-reduced grid.

    A tile is gauged by one prior node and relaxed for a few sweeps, so its low
    frequencies drift from the coarse field differently in every tile; neighbours then
    disagree by up to a winding in their overlap. Subtracting this smooth difference
    keeps the tile's detail below ``sigma`` and takes everything coarser from the one
    coarse solve that spans all tiles (a coarse-grid correction).
    """
    from scipy.ndimage import gaussian_filter

    from .field_prior import FieldPrior

    plan_root, tile_info, grid, coarse_dir, sigma_mm, out = task
    tile = _Tile(plan_root, tile_info, grid)
    step = CORRECTION_STEP
    try:
        if tile.chunk != FIELD_CHUNK:
            raise ValueError("--join coarse needs tiles solved with --field-chunk 64")
        prior = FieldPrior(coarse_dir, tile.geometry, tile.prepared.get("source"))
        shape = np.asarray(tile.geometry["shape_zyx"])
        reduced = (shape + step - 1) // step
        sums = np.zeros(reduced)
        counts = np.zeros(reduced)
        spacing = np.asarray(tile.geometry["spacing_xyz"], float)
        origin = np.asarray(tile.geometry["origin_xyz"], float)
        for key in tile.chunks:
            lo = np.asarray(key) * FIELD_CHUNK
            hi = np.minimum(lo + FIELD_CHUNK, shape)
            values, stored = tile.stored.read(lo.tolist(), hi.tolist())
            if not stored.any():
                continue
            index = np.stack(
                np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1
            )
            xyz = index[..., ::-1].reshape(-1, 3) * spacing + origin
            coarse, valid = prior.sample(xyz)
            coarse = np.asarray(coarse, float).reshape(values.shape)
            good = stored & np.asarray(valid, bool).reshape(values.shape) & np.isfinite(coarse)
            cells = tuple((index[..., i] // step)[good] for i in range(3))
            np.add.at(sums, cells, (values - coarse)[good])
            np.add.at(counts, cells, 1.0)
        prior.close()
        sigma = sigma_mm * 1000.0 / float(grid["spacing_um"]) / step
        weight = gaussian_filter(counts, sigma, mode="nearest")
        low = gaussian_filter(sums, sigma, mode="nearest") / np.maximum(weight, 1e-12)
        low[weight < 1e-9] = 0.0
        path = Path(out) / f"{tile_info['id']}.npz"
        np.savez(path, low=low, step=step)
        used = counts > 0
        return tile_info["id"], dict(
            path=str(path),
            sha256=file_sha(path),
            p95_abs_correction=float(np.percentile(np.abs(low[used]), 95)) if used.any() else 0.0,
        )
    finally:
        tile.close()


def _tile_sign(tile_id):
    return float(_WORKER["corrections"].get(tile_id, {}).get("affine", {}).get("sign", 1))


def _join_map(fn, tasks, workers):
    if not tasks:
        return []
    count = max(1, int(workers or 1))
    if count <= 1 or len(tasks) <= 1:
        return [fn(task) for task in tasks]
    import concurrent.futures
    import multiprocessing as mp

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(count, len(tasks)),
        mp_context=mp.get_context("spawn"),
    ) as pool:
        return list(pool.map(fn, tasks))


def _observed_gradient(values, seen, spacing_xyz):
    vals = np.asarray(values, dtype=np.float64)
    mask = np.asarray(seen, dtype=bool) & np.isfinite(vals)
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    grad_zyx = np.zeros(vals.shape + (3,), dtype=np.float64)
    ok = mask.copy()
    for axis in range(3):
        n = vals.shape[axis]
        step = float(spacing_zyx[axis])
        if n < 2 or step <= 0.0:
            ok.fill(False)
            break
        d = np.zeros_like(vals)
        axis_ok = np.zeros(vals.shape, dtype=bool)
        if n >= 3:
            c_mid = tuple(slice(1, n - 1) if k == axis else slice(None) for k in range(3))
            c_lo = tuple(slice(0, n - 2) if k == axis else slice(None) for k in range(3))
            c_hi = tuple(slice(2, n) if k == axis else slice(None) for k in range(3))
            both = mask[c_mid] & mask[c_lo] & mask[c_hi]
            d[c_mid] = np.where(both, (vals[c_hi] - vals[c_lo]) / (2.0 * step), 0.0)
            axis_ok[c_mid] = both
        f_lo = tuple(slice(0, n - 1) if k == axis else slice(None) for k in range(3))
        f_hi = tuple(slice(1, n) if k == axis else slice(None) for k in range(3))
        diff_fwd = vals[f_hi] - vals[f_lo]
        fwd = mask[f_lo] & mask[f_hi] & ~axis_ok[f_lo]
        d[f_lo] = np.where(fwd, diff_fwd / step, d[f_lo])
        axis_ok[f_lo] |= fwd
        bwd = mask[f_lo] & mask[f_hi] & ~axis_ok[f_hi]
        d[f_hi] = np.where(bwd, diff_fwd / step, d[f_hi])
        axis_ok[f_hi] |= bwd
        grad_zyx[..., axis] = d
        ok &= axis_ok
    return grad_zyx[..., ::-1], ok


def pair_sign_coupling(task):
    plan_root, first, second, grid = task
    overlap_lo = np.maximum(first["nodes_lo"], second["nodes_lo"])
    overlap_hi = np.minimum(first["nodes_hi"], second["nodes_hi"])
    ext = overlap_hi - overlap_lo + 1
    if (ext < 2).any():
        return None
    ta, tb = _Tile(plan_root, first, grid), _Tile(plan_root, second, grid)
    a_off = overlap_lo - ta.lo
    b_off = overlap_lo - tb.lo
    block = 128
    cos_sum = 0.0
    dot_sum = 0.0
    count = 0
    try:
        for z0 in range(0, int(ext[0]), block):
            for y0 in range(0, int(ext[1]), block):
                for x0 in range(0, int(ext[2]), block):
                    blk_lo = np.array([z0, y0, x0], dtype=np.int64)
                    blk_hi = np.minimum(blk_lo + block, ext)
                    pad_lo = np.maximum(blk_lo - 1, 0)
                    pad_hi = np.minimum(blk_hi + 1, ext)
                    va, sa = ta.observed.read((a_off + pad_lo).tolist(), (a_off + pad_hi).tolist())
                    if not sa.any():
                        continue
                    vb, sb = tb.observed.read((b_off + pad_lo).tolist(), (b_off + pad_hi).tolist())
                    if not (sa & sb).any():
                        continue
                    ga, oka = _observed_gradient(va, sa, ta.geometry["spacing_xyz"])
                    gb, okb = _observed_gradient(vb, sb, tb.geometry["spacing_xyz"])
                    sub = tuple(
                        slice(int(blk_lo[k] - pad_lo[k]), int(blk_hi[k] - pad_lo[k]))
                        for k in range(3)
                    )
                    valid = oka[sub] & okb[sub]
                    if not valid.any():
                        continue
                    ga_v = ga[sub][valid]
                    gb_v = gb[sub][valid]
                    na = np.linalg.norm(ga_v, axis=-1)
                    nb = np.linalg.norm(gb_v, axis=-1)
                    good = (na > 1e-9) & (nb > 1e-9)
                    if not good.any():
                        continue
                    dots = np.sum(ga_v[good] * gb_v[good], axis=-1)
                    cos = np.clip(dots / (na[good] * nb[good]), -1.0, 1.0)
                    cos_sum += float(cos.sum())
                    dot_sum += float(dots.sum())
                    count += int(good.sum())
    finally:
        ta.close()
        tb.close()
    if count == 0 or abs(cos_sum) <= 1e-9:
        return None
    return first["id"], second["id"], cos_sum, count, dot_sum


def _tile_anchor_stats(task):
    from .field_prior import FieldPrior

    plan_root, tile_info, grid, coarse_dir = task
    tile = _Tile(plan_root, tile_info, grid)
    prior = FieldPrior(coarse_dir, tile.geometry, tile.prepared.get("source"))
    cos_sum = 0.0
    count = 0
    try:
        shape = np.asarray(tile.geometry["shape_zyx"], dtype=np.int64)
        spacing = np.asarray(tile.geometry["spacing_xyz"], dtype=np.float64)
        origin = np.asarray(tile.geometry["origin_xyz"], dtype=np.float64)
        for key in tile.chunks:
            lo = np.asarray(key, dtype=np.int64) * tile.chunk
            hi = np.minimum(lo + tile.chunk, shape)
            pad_lo = np.maximum(lo - 1, 0)
            pad_hi = np.minimum(hi + 1, shape)
            values, seen = tile.observed.read(pad_lo.tolist(), pad_hi.tolist())
            if not seen.any():
                continue
            grad, ok = _observed_gradient(values, seen, spacing)
            sub = tuple(slice(int(lo[k] - pad_lo[k]), int(hi[k] - pad_lo[k])) for k in range(3))
            grad = grad[sub]
            ok = ok[sub]
            zyx = np.argwhere(ok)
            if len(zyx) == 0:
                continue
            stride = max(1, len(zyx) // 2048)
            zyx_s = zyx[::stride]
            g_s = grad[zyx_s[:, 0], zyx_s[:, 1], zyx_s[:, 2]]
            na = np.linalg.norm(g_s, axis=-1)
            nz = na > 1e-9
            if not nz.any():
                continue
            zyx_s = zyx_s[nz]
            g_s = g_s[nz]
            na = na[nz]
            xyz = (zyx_s[:, ::-1] + lo[::-1]) * spacing + origin
            g_prior, defined = prior.gradient(xyz)
            g_prior = np.asarray(g_prior, dtype=np.float64)
            mask = np.asarray(defined, dtype=bool) & np.all(np.isfinite(g_prior), axis=-1)
            if not mask.any():
                continue
            nb = np.linalg.norm(g_prior[mask], axis=-1)
            good = nb > 1e-9
            if not good.any():
                continue
            dots = np.sum(g_s[mask][good] * g_prior[mask][good], axis=-1)
            cos = np.clip(dots / (na[mask][good] * nb[good]), -1.0, 1.0)
            cos_sum += float(cos.sum()) * stride
            count += int(good.sum()) * stride
    finally:
        prior.close()
        tile.close()
    return tile_info["id"], cos_sum, count


def _tile_radial_flux(task):
    plan_root, tile_info, grid = task
    tile = _Tile(plan_root, tile_info, grid)
    count = 0
    sum_pos = np.zeros(3, dtype=np.float64)
    sum_u = np.zeros(3, dtype=np.float64)
    sum_u_dot_r_xy = 0.0
    sum_u_dot_r_xyz = 0.0
    try:
        shape = np.asarray(tile.geometry["shape_zyx"], dtype=np.int64)
        spacing = np.asarray(tile.geometry["spacing_xyz"], dtype=np.float64)
        origin = np.asarray(tile.geometry["origin_xyz"], dtype=np.float64)
        grid_center = np.asarray(grid["origin_zyx_um"], dtype=np.float64)[::-1] + 0.5 * (
            np.asarray(grid["shape_zyx"], dtype=np.float64)[::-1] - 1.0
        ) * float(grid["spacing_um"])
        for key in tile.chunks:
            lo = np.asarray(key, dtype=np.int64) * tile.chunk
            hi = np.minimum(lo + tile.chunk, shape)
            pad_lo = np.maximum(lo - 1, 0)
            pad_hi = np.minimum(hi + 1, shape)
            values, seen = tile.observed.read(pad_lo.tolist(), pad_hi.tolist())
            if not seen.any():
                continue
            grad, ok = _observed_gradient(values, seen, spacing)
            sub = tuple(slice(int(lo[k] - pad_lo[k]), int(hi[k] - pad_lo[k])) for k in range(3))
            grad = grad[sub]
            ok = ok[sub]
            zyx = np.argwhere(ok)
            if len(zyx) == 0:
                continue
            g = grad[zyx[:, 0], zyx[:, 1], zyx[:, 2]]
            norm = np.linalg.norm(g, axis=-1)
            nz = norm > 1e-9
            if not nz.any():
                continue
            zyx = zyx[nz]
            u = g[nz] / norm[nz, None]
            xyz = (zyx[:, ::-1] + lo[::-1]) * spacing + origin
            rel = xyz - grid_center
            count += len(rel)
            sum_pos += rel.sum(axis=0)
            sum_u += u.sum(axis=0)
            sum_u_dot_r_xy += float(np.sum(u[:, 0] * rel[:, 0] + u[:, 1] * rel[:, 1]))
            sum_u_dot_r_xyz += float(np.sum(u * rel))
    finally:
        tile.close()
    return (
        tile_info["id"],
        count,
        sum_pos.tolist(),
        sum_u.tolist(),
        sum_u_dot_r_xy,
        sum_u_dot_r_xyz,
    )


def _solve_component_z2_signs(count, edges):
    if count <= 1:
        return [1] * count, dict(solver="trivial", frustrated=0)
    from winding_surface_observations import synchronize_tile_signs

    from . import winding_surface

    couplings: dict[tuple[int, int], float] = {}
    for u, v, w, _cnt in edges:
        a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        if a != b and float(w) != 0.0:
            couplings[(a, b)] = couplings.get((a, b), 0.0) + float(w)
    if not couplings:
        return [1] * count, dict(solver="trivial")
    if count > 2048:
        signs = winding_surface._solve_large_component_z2(couplings, list(range(count)))
        return [1 if int(s) >= 0 else -1 for s in signs], dict(solver="sparse_spectral")
    stubs = [winding_surface._TileIdStub(str(i)) for i in range(count)]
    signs_raw, _audit = synchronize_tile_signs(
        stubs, mode="tile_sync", pairwise_couplings=couplings
    )
    return [1 if int(s) >= 0 else -1 for s in signs_raw], dict(solver="dense_spectral")


def _sync_join_signs(plan_root, tiles, grid, workers, coarse_dir):
    if not tiles:
        return {}, dict(
            enabled=True,
            tiles=0,
            pairs_tested=0,
            pairs_coupled=0,
            components=0,
            flipped_tiles=0,
            anchor_source="coarse" if coarse_dir is not None else "radial_flux",
            signs={},
        )
    index = {t["id"]: k for k, t in enumerate(tiles)}
    pair_tasks = [
        (str(plan_root), a, b, grid)
        for a, b in itertools.combinations(tiles, 2)
        if (np.asarray(a["nodes_lo"]) <= b["nodes_hi"]).all()
        and (np.asarray(b["nodes_lo"]) <= a["nodes_hi"]).all()
    ]
    raw_couplings = _join_map(pair_sign_coupling, pair_tasks, workers)
    couplings = [c for c in raw_couplings if c is not None]
    adj = [[] for _ in range(len(tiles))]
    edge_tuples = []
    for aid, bid, cos_sum, cnt, _dot_sum in couplings:
        u, v = index[aid], index[bid]
        adj[u].append(v)
        adj[v].append(u)
        edge_tuples.append((u, v, cos_sum, cnt))
    visited = [False] * len(tiles)
    components = []
    for start in range(len(tiles)):
        if visited[start]:
            continue
        comp = []
        stack = [start]
        visited[start] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        comp.sort()
        components.append(comp)
    comp_id = [0] * len(tiles)
    for cid, comp in enumerate(components):
        for g in comp:
            comp_id[g] = cid
    comp_edges = [[] for _ in components]
    for u, v, w, cnt in edge_tuples:
        cid = comp_id[u]
        comp_edges[cid].append((u, v, w, cnt))
    rel_signs = [1] * len(tiles)
    solver_modes = []
    for cid, comp in enumerate(components):
        loc = {g: i for i, g in enumerate(comp)}
        local_edges = [(loc[u], loc[v], w, cnt) for u, v, w, cnt in comp_edges[cid]]
        local_signs, meta = _solve_component_z2_signs(len(comp), local_edges)
        solver_modes.append(meta["solver"])
        for g, s in zip(comp, local_signs, strict=True):
            rel_signs[g] = s

    anchor_map = {}
    if coarse_dir is not None:
        anchor_tasks = [(str(plan_root), t, grid, str(coarse_dir)) for t in tiles]
        for tid, score, cnt in _join_map(_tile_anchor_stats, anchor_tasks, workers):
            anchor_map[tid] = (score, cnt)

    flux_map = None
    center_xy = np.zeros(2, dtype=np.float64)
    center_xyz = np.zeros(3, dtype=np.float64)

    def _ensure_flux():
        nonlocal flux_map, center_xy, center_xyz
        if flux_map is not None:
            return
        flux_map = {}
        tot_cnt = 0
        tot_pos = np.zeros(3, dtype=np.float64)
        for tid, cnt, pos, u, xy, xyz in _join_map(
            _tile_radial_flux, [(str(plan_root), t, grid) for t in tiles], workers
        ):
            flux_map[tid] = (
                cnt,
                np.asarray(u, dtype=np.float64),
                float(xy),
                float(xyz),
            )
            tot_cnt += cnt
            tot_pos += np.asarray(pos, dtype=np.float64)
        if tot_cnt > 0:
            center_xyz = tot_pos / float(tot_cnt)
            center_xy = center_xyz[:2]

    if coarse_dir is None:
        _ensure_flux()

    signs = {}
    component_details = []
    for cid, comp in enumerate(components):
        comp_flip = None
        anchor_used = "canonical"
        if coarse_dir is not None:
            c_score = sum(rel_signs[g] * anchor_map[tiles[g]["id"]][0] for g in comp)
            c_cnt = sum(anchor_map[tiles[g]["id"]][1] for g in comp)
            if c_cnt > 0 and abs(c_score) > 1e-9:
                comp_flip = 1 if c_score >= 0.0 else -1
                anchor_used = "coarse"
        if comp_flip is None:
            _ensure_flux()
            flux_xy = 0.0
            flux_3d = 0.0
            comp_cnt = 0
            comp_u = np.zeros(3, dtype=np.float64)
            for g in comp:
                cnt, sum_u, dot_xy, dot_xyz = flux_map[tiles[g]["id"]]
                comp_cnt += cnt
                comp_u += rel_signs[g] * sum_u
                flux_xy += rel_signs[g] * (dot_xy - float(np.dot(center_xy, sum_u[:2])))
                flux_3d += rel_signs[g] * (dot_xyz - float(np.dot(center_xyz, sum_u)))
            radial_tol = 1e-3 * comp_cnt * float(grid["spacing_um"])
            if abs(flux_xy) > radial_tol:
                comp_flip = 1 if flux_xy >= 0.0 else -1
                anchor_used = "radial_xy"
            elif abs(flux_3d) > radial_tol:
                comp_flip = 1 if flux_3d >= 0.0 else -1
                anchor_used = "radial_3d"
            elif comp_cnt > 0 and float(np.linalg.norm(comp_u)) > 1e-6 * comp_cnt:
                axis = int(np.argmax(np.abs(comp_u)))
                comp_flip = 1 if comp_u[axis] >= 0.0 else -1
                anchor_used = "planar_axis"
            else:
                comp_flip = rel_signs[comp[0]]
                anchor_used = "canonical"
        for g in comp:
            signs[tiles[g]["id"]] = int(comp_flip * rel_signs[g])
        component_details.append(
            dict(
                size=len(comp),
                anchor=anchor_used,
                solver=solver_modes[cid],
                flipped=int(sum(1 for g in comp if signs[tiles[g]["id"]] < 0)),
            )
        )
    frustrated = sum(
        1 for u, v, w, _cnt in edge_tuples if signs[tiles[u]["id"]] * signs[tiles[v]["id"]] * w < 0
    )
    return signs, dict(
        enabled=True,
        tiles=len(tiles),
        pairs_tested=len(pair_tasks),
        pairs_coupled=len(couplings),
        components=len(components),
        frustrated_pairs=int(frustrated),
        flipped_tiles=int(sum(1 for v in signs.values() if v < 0)),
        anchor_source="coarse" if coarse_dir is not None else "radial_flux",
        component_details=component_details,
        signs=signs,
    )


JOIN_STEP = 4
JOIN_MINIMUM = 16
JOIN_TILT_WEIGHT = 0.1


def pair_moments(task):
    """Normal equations of one tile pair for the overlap join.

    On the nodes both tiles observed, their fields may differ only by what the two
    corrections explain: ``C_a - C_b = W_a - W_b`` with ``C = constant + tilt · position``.
    Nodes are taken every JOIN_STEP on the global grid; positions are measured from each
    tile's centre in half-tiles, so the four unknowns of a tile have comparable scale.
    """
    if len(task) == 4:
        plan_root, first, second, grid = task
        sign_a = 1
        sign_b = 1
    else:
        plan_root, first, second, grid, sign_a, sign_b = task
    a, b = _Tile(plan_root, first, grid), _Tile(plan_root, second, grid)
    gram, rhs, count, square = np.zeros((8, 8)), np.zeros(8), 0, 0.0
    try:
        lo, hi = np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi) + 1
        blocks = [
            range(int(lo_) // FIELD_CHUNK * FIELD_CHUNK, int(h), FIELD_CHUNK)
            for lo_, h in zip(lo, hi)
        ]
        for corner in itertools.product(*blocks) if (hi > lo).all() else ():
            first_node = np.maximum(lo, corner)
            first_node += -first_node % JOIN_STEP
            last_node = np.minimum(hi, np.asarray(corner) + FIELD_CHUNK)
            if (last_node <= first_node).any():
                continue
            pick = (slice(None, None, JOIN_STEP),) * 3
            va, seen = a.observed.read((first_node - a.lo).tolist(), (last_node - a.lo).tolist())
            va, seen = va[pick], seen[pick]
            if not seen.any():
                continue
            vb, other = b.observed.read((first_node - b.lo).tolist(), (last_node - b.lo).tolist())
            seen = seen & other[pick]
            if not seen.any():
                continue
            nodes = np.stack(
                np.meshgrid(
                    *[np.arange(f, end, JOIN_STEP) for f, end in zip(first_node, last_node)],
                    indexing="ij",
                ),
                -1,
            )[seen].astype(np.float64)
            design = np.empty((len(nodes), 8))
            for column, tile, sign in ((0, a, 1.0), (4, b, -1.0)):
                centre = (tile.lo + tile.hi) / 2
                design[:, column] = sign
                design[:, column + 1 : column + 4] = sign * (
                    (nodes - centre) / np.maximum((tile.hi - tile.lo) / 2, 1.0)
                )
            difference = (float(sign_a) * va - float(sign_b) * vb[pick])[seen]
            gram += design.T @ design
            rhs += design.T @ difference
            count += len(difference)
            square += float(difference @ difference)
    finally:
        a.close()
        b.close()
    return first["id"], second["id"], gram, rhs, count, square


def join_tiles(
    plan_root,
    tiles,
    grid,
    workers,
    tilt_weight=JOIN_TILT_WEIGHT,
    allow_sign_flip=False,
    coarse_dir=None,
):
    """One constant and one tilt per tile, from every overlap at once.

    A tile solved on its own follows the sheets inside it, but its level and a gentle
    slope are set by its single gauge node and its boundaries, so neighbours disagree on
    the nodes they share. Pulling each tile to the coarse field removes that disagreement
    and also the tile's sheet-following, because the coarse grid is wider than the sheet
    spacing. Here the tiles are corrected against each other instead: the least-squares
    corrections that make all overlaps agree, the smallest ones among those (the mean
    level and slope the tiles took from their prior stay).
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    signs = {}
    sign_sync = None
    if allow_sign_flip:
        signs, sign_sync = _sync_join_signs(plan_root, tiles, grid, workers, coarse_dir)
    index = {t["id"]: k for k, t in enumerate(tiles)}
    jobs = [
        (
            (str(plan_root), a, b, grid, signs[a["id"]], signs[b["id"]])
            if allow_sign_flip
            else (str(plan_root), a, b, grid)
        )
        for a, b in itertools.combinations(tiles, 2)
        if (np.asarray(a["nodes_lo"]) <= b["nodes_hi"]).all()
        and (np.asarray(b["nodes_lo"]) <= a["nodes_hi"]).all()
    ]
    size = 4 * len(tiles)
    rows, cols, vals = [], [], []
    rhs = np.zeros(size)
    pairs = []
    if jobs:
        with ProcessPoolExecutor(max_workers=workers, mp_context=_spawn()) as pool:
            for a, b, gram, vector, count, square in pool.map(pair_moments, jobs):
                if count < JOIN_MINIMUM:
                    continue
                where = np.concatenate([np.arange(4) + 4 * index[a], np.arange(4) + 4 * index[b]])
                rows.append(np.repeat(where, 8))
                cols.append(np.tile(where, 8))
                vals.append(gram.ravel())
                rhs[where] += vector
                pairs.append((a, b, where, gram, vector, count, square))
    solution = np.zeros(size)
    if pairs:
        matrix = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (size, size)
        ).tocsc()
        # The same constant and slope added to every tile changes no overlap, and inside a
        # narrow overlap a tilt across it is almost a constant. Tilts are therefore charged
        # (tilt_weight per shared node and half-tile unit), so a step between tiles becomes
        # constants, not ramps; the tiny ridge on constants leaves the mean level alone.
        shared = matrix.diagonal()[0::4]
        penalty = np.repeat(1e-9 * shared.max(), size)
        for axis in (1, 2, 3):
            penalty[axis::4] += tilt_weight * shared
        solution = np.asarray(spsolve(matrix + diags(penalty, format="csc"), rhs))
    before, after = [], []
    for a, b, where, gram, vector, count, square in pairs:
        p = solution[where]
        before.append(math.sqrt(square / count))
        after.append(math.sqrt(max(0.0, square - 2 * p @ vector + p @ gram @ p) / count))
    corrections = {}
    for tile in tiles:
        constant, *tilt = solution[4 * index[tile["id"]] :][:4].tolist()
        extent = np.asarray(tile["nodes_hi"]) - tile["nodes_lo"]
        affine = dict(
            constant=constant,
            tilt=tilt,
            centre=(extent / 2).tolist(),
            scale=np.maximum(extent / 2, 1.0).tolist(),
        )
        if allow_sign_flip:
            affine["sign"] = int(signs[tile["id"]])
        corrections[tile["id"]] = dict(affine=affine)
    summary = dict(
        method="overlap",
        step=JOIN_STEP,
        pairs=len(pairs),
        pairs_without_shared_nodes=len(jobs) - len(pairs),
        rms_before=dict(median=float(np.median(before)), worst=float(np.max(before)))
        if pairs
        else None,
        rms_after=dict(median=float(np.median(after)), worst=float(np.max(after)))
        if pairs
        else None,
    )
    if allow_sign_flip:
        summary = dict(summary, sign_sync=sign_sync)
    return corrections, summary


_WORKER = {}


def _spawn():
    # Fresh interpreters: forking a parent that already holds threads/SQLite can deadlock.
    import multiprocessing

    return multiprocessing.get_context("spawn")


def _worker_init(plan_root, tiles, grid, overlap, out, corrections=None):
    _WORKER.update(plan_root=plan_root, grid=grid, overlap=overlap, out=Path(out), open={})
    _WORKER["tiles"] = {t["id"]: t for t in tiles}
    _WORKER["corrections"] = corrections or {}
    _WORKER["low"] = {}


def _worker_tile(tile_id):
    opened = _WORKER["open"]
    if tile_id not in opened:
        opened[tile_id] = _Tile(_WORKER["plan_root"], _WORKER["tiles"][tile_id], _WORKER["grid"])
    return opened[tile_id]


def _correction(tile_id, local_lo, local_hi):
    """A tile's correction on local nodes: its join constant and tilt, or the trilinear
    value of its reduced low-pass against the coarse field."""
    record = _WORKER["corrections"].get(tile_id)
    if record is None:
        return 0.0
    if "affine" in record:
        affine = record["affine"]
        value = np.full([b - a for a, b in zip(local_lo, local_hi)], affine["constant"])
        for axis in range(3):
            along = (np.arange(local_lo[axis], local_hi[axis]) - affine["centre"][axis]) / affine[
                "scale"
            ][axis]
            value += (affine["tilt"][axis] * along).reshape(
                [-1 if i == axis else 1 for i in range(3)]
            )
        return value
    if tile_id not in _WORKER["low"]:
        if file_sha(record["path"]) != record["sha256"]:
            raise ValueError("tile correction changed: " + tile_id)
        with np.load(record["path"], allow_pickle=False) as data:
            _WORKER["low"][tile_id] = (data["low"], int(data["step"]))
    from scipy.ndimage import map_coordinates

    low, step = _WORKER["low"][tile_id]
    axes = [(np.arange(a, b) - (step - 1) / 2) / step for a, b in zip(local_lo, local_hi)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), 0)
    return map_coordinates(low, coords, order=1, mode="nearest")


def _merge_chunk(task):
    key, tile_ids = task
    grid, overlap = _WORKER["grid"], _WORKER["overlap"]
    shape = np.asarray(grid["shape_zyx"])
    lo = np.asarray(key) * FIELD_CHUNK
    hi = np.minimum(lo + FIELD_CHUNK, shape)
    size = tuple((hi - lo).tolist())
    total = np.zeros(size)
    weight = np.zeros(size)
    observed = np.zeros(size, bool)
    layers = []
    owners = []
    phase, phase_weight = 0j, 0.0
    low, high = math.inf, -math.inf
    width = 2 * overlap + 1
    for tile_id in tile_ids:
        tile = _worker_tile(tile_id)
        first = np.maximum(lo, tile.lo)
        last = np.minimum(hi, tile.hi + 1)
        if (last <= first).any():
            continue
        local_lo, local_hi = first - tile.lo, last - tile.lo
        values, stored = tile.stored.read(local_lo.tolist(), local_hi.tolist())
        _, seen = tile.observed.read(local_lo.tolist(), local_hi.tolist())
        if not stored.any():
            continue
        values = _tile_sign(tile_id) * values - _correction(tile_id, local_lo, local_hi)
        axes = [np.arange(first[i], last[i]) for i in range(3)]
        w = (
            _ramp(axes[0], tile.lo[0], tile.hi[0], shape[0] - 1, width)[:, None, None]
            * _ramp(axes[1], tile.lo[1], tile.hi[1], shape[1] - 1, width)[None, :, None]
            * _ramp(axes[2], tile.lo[2], tile.hi[2], shape[2] - 1, width)[None, None, :]
        )
        w = np.where(stored, np.maximum(w, 1e-12), 0.0)
        region = tuple(slice(a - b, c - b) for a, b, c in zip(first, lo, last))
        total[region] += w * values
        weight[region] += w
        observed[region] |= seen & stored
        layer = np.full(size, np.nan)
        layer[region] = np.where(stored, values, np.nan)
        layers.append((tile_id, layer))
        # Sheet phase comes from the tile that owns these nodes (cores partition the grid).
        own_lo = np.maximum(first, tile.core_lo)
        own_hi = np.minimum(last, tile.core_hi + 1)
        if (own_hi > own_lo).all():
            presence = tile.merge_phase(own_lo - tile.lo, own_hi - tile.lo)
            own = tuple(slice(a - b, c - b) for a, b, c in zip(own_lo, lo, own_hi))
            own_tile = tuple(slice(a - b, c - b) for a, b, c in zip(own_lo, first, own_hi))
            owners.append((own, presence, seen[own_tile] & stored[own_tile]))
    seams = {}
    for (a, la), (b, lb) in itertools.combinations(layers, 2):
        both = np.isfinite(la) & np.isfinite(lb)
        if both.any():
            diff = np.abs(la[both] - lb[both])
            seams[f"{a}|{b}"] = np.histogram(diff, SEAM_BINS)[0]
    if not weight.any():
        return key, None, seams, (phase, phase_weight, low, high)
    values = np.where(weight > 0, total / np.where(weight > 0, weight, 1.0), 0.0)
    for own, presence, valid in owners:
        if valid.any():
            field = values[own][valid]
            wts = presence[valid]
            phase += complex(np.sum(wts * np.exp(2j * np.pi * field)))
            phase_weight += float(wts.sum())
            low, high = min(low, float(field.min())), max(high, float(field.max()))
    raw, error = _encode(values, observed)
    label = "-".join(map(str, key))
    name = f"{label}.g{uuid.uuid4().hex}.npz"
    path = _WORKER["out"] / name
    with open(path, "xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    record = dict(
        path=name,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        quantization_max=error,
    )
    return key, record, seams, (phase, phase_weight, low, high)


def _percentile(hist, q):
    total = hist.sum()
    if not total:
        return None
    index = int(np.searchsorted(np.cumsum(hist), q * total))
    edge = SEAM_BINS[min(index + 1, len(SEAM_BINS) - 1)]
    # The last bin is open-ended (>= 4 windings): report its finite lower edge, so receipts
    # stay valid JSON; over_four_windings counts those nodes.
    return float(edge if np.isfinite(edge) else SEAM_BINS[-2])


def merge(args):
    root = Path(args.plan).resolve()
    document = _read_plan(root)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("merge output must be a new directory")
    method = getattr(args, "join", "overlap")
    if method not in JOINS:
        raise ValueError("--join must be one of " + ", ".join(JOINS))
    if method == "coarse" and document.get("coarse") is None:
        raise ValueError("--join coarse requires a plan with --coarse")
    grid = document["grid"]
    tiles = [t for t in document["tiles"] if t["supported"]]
    missing = [t["id"] for t in tiles if not _tile_done(root / "tiles" / t["id"])]
    if missing and not args.allow_missing:
        raise ValueError(f"{len(missing)} tiles have no completed field, e.g. {missing[:5]}")
    tiles = [t for t in tiles if t["id"] not in missing]
    geometries = {}
    tasks = {}
    for tile in tiles:
        probe = _Tile(root, tile, grid)
        try:
            geometries[tile["id"]] = probe.geometry
            for key in probe.chunks:
                node_lo = probe.lo + np.asarray(key) * probe.chunk
                node_hi = np.minimum(node_lo + probe.chunk, probe.hi + 1) - 1
                for merged in itertools.product(
                    *(
                        range(a // FIELD_CHUNK, b // FIELD_CHUNK + 1)
                        for a, b in zip(node_lo, node_hi)
                    )
                ):
                    tasks.setdefault(merged, set()).add(tile["id"])
        finally:
            probe.close()
    frames = {g["frame"] for g in geometries.values()}
    steps = {g["sheet_step"] for g in geometries.values()}
    units = {g["voxel_um"] for g in geometries.values()}
    if len(frames) != 1 or len(steps) != 1 or len(units) != 1:
        raise ValueError("tiles differ in frame, sheet step or units")
    # Every stored tile chunk also contributes to neighbours' overlaps.
    for merged in list(tasks):
        lo = np.asarray(merged) * FIELD_CHUNK
        hi = lo + FIELD_CHUNK - 1
        for tile in tiles:
            if (np.asarray(tile["nodes_lo"]) <= hi).all() and (
                np.asarray(tile["nodes_hi"]) >= lo
            ).all():
                tasks[merged].add(tile["id"])
    field_dir = output / "field"
    field_dir.mkdir(parents=True)
    # The same writer lease as the core BlockStore: readers (prepared mesh) take it shared.
    import fcntl

    lease = os.open(
        field_dir / ".writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600
    )
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    corrections = {}
    join = None
    if method == "overlap":
        coarse_doc = document.get("coarse")
        if document.get("surface_model") == "winding-surface" and coarse_doc is not None:
            if (
                file_sha(Path(coarse_doc["path"]) / "field/CHECKPOINT.json")
                != coarse_doc["checkpoint_sha256"]
            ):
                raise ValueError("coarse field changed since the plan")
        corrections, join = join_tiles(
            root,
            tiles,
            grid,
            args.workers,
            allow_sign_flip=(document.get("surface_model") == "winding-surface"),
            coarse_dir=(coarse_doc["path"] if coarse_doc else None),
        )
    elif method == "coarse" and args.coarse_sigma_mm > 0:
        correction_dir = output / "corrections"
        correction_dir.mkdir()
        coarse = document["coarse"]
        if file_sha(Path(coarse["path"]) / "field/CHECKPOINT.json") != coarse["checkpoint_sha256"]:
            raise ValueError("coarse field changed since the plan")
        jobs = [
            (str(root), t, grid, coarse["path"], args.coarse_sigma_mm, str(correction_dir))
            for t in tiles
        ]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=_spawn()) as pool:
            corrections = dict(pool.map(tile_correction, jobs))
    chunks = {}
    seams = {}
    phase, phase_weight, low, high = 0j, 0.0, math.inf, -math.inf
    ordered = sorted(tasks.items())
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=_spawn(),
        initializer=_worker_init,
        initargs=(
            str(root),
            tiles,
            grid,
            document["overlap_nodes"],
            str(field_dir),
            corrections,
        ),
    ) as pool:
        for key, record, chunk_seams, stats in pool.map(
            _merge_chunk, [(k, sorted(v)) for k, v in ordered], chunksize=4
        ):
            if record is not None:
                chunks["-".join(map(str, key))] = record
            for pair, hist in chunk_seams.items():
                seams[pair] = seams.get(pair, 0) + hist
            phase += stats[0]
            phase_weight += stats[1]
            low, high = min(low, stats[2]), max(high, stats[3])
    frame = frames.pop()
    sheet_step = steps.pop()
    geometry = dict(
        frame=frame,
        voxel_um=units.pop(),
        origin_xyz=grid["origin_zyx_um"][::-1],
        spacing_xyz=[grid["spacing_um"]] * 3,
        shape_zyx=grid["shape_zyx"],
        sheet_step=sheet_step,
    )
    identity = dict(
        schema=MERGE_SCHEMA,
        geometry=geometry,
        plan_sha256=file_sha(root / "TILES.json"),
        tiles={
            tid: _json(root / "tiles" / tid / "FIELD.json")["checkpoint_sha256"]
            for tid in geometries
        },
        blend="linear cross-fade over 2*overlap+1 nodes on interior tile faces",
        join=dict(method="overlap", step=JOIN_STEP, tiles=corrections) if join else None,
        coarse_correction=dict(
            sigma_mm=args.coarse_sigma_mm,
            reduced_step=CORRECTION_STEP,
            coarse_checkpoint_sha256=document["coarse"]["checkpoint_sha256"],
            tiles={tid: c["sha256"] for tid, c in corrections.items()},
        )
        if corrections and not join
        else None,
    )
    manifest = dict(
        identity=identity,
        shape=grid["shape_zyx"],
        chunk=FIELD_CHUNK,
        chunks=chunks,
        progress=dict(merged_chunks=len(chunks), physical_acceptance=False),
        initialization="field-prior tiles joined on their overlaps and blended; not a global solve"
        if join
        else "weighted blend of field-prior tiles; not a global solve",
    )
    atomic_json(field_dir / "CHECKPOINT.json", manifest)
    os.close(lease)
    seam_report = {}
    for pair, hist in sorted(seams.items()):
        total = int(hist.sum())
        seam_report[pair] = dict(
            nodes=total,
            median_abs_dW=_percentile(hist, 0.5),
            p95_abs_dW=_percentile(hist, 0.95),
            over_half_winding=int(hist[SEAM_BINS[1:] > 0.5].sum()),
            over_four_windings=int(hist[-1]),
        )
    worst = max((v["p95_abs_dW"] or 0.0 for v in seam_report.values()), default=0.0)
    atomic_json(output / "SEAMS.json", dict(pairs=seam_report, worst_p95_abs_dW=worst))
    levels = []
    offset = None
    if phase_weight > 0 and math.isfinite(low) and high - low > 1e-6:
        offset = float(np.angle(phase) / (2 * np.pi) % 1)
        levels = (
            np.arange(math.ceil(low - offset + 1e-6), math.floor(high - offset - 1e-6) + 1) + offset
        ).tolist()
    atomic_json(
        output / "LEVELS.json",
        dict(
            levels=levels,
            phase_offset=offset,
            concentration=abs(phase) / max(phase_weight, 1e-12),
            raw_low=low if math.isfinite(low) else None,
            raw_high=high if math.isfinite(high) else None,
            sheet_step=sheet_step,
        ),
    )
    field_meta = dict(
        schema=MERGE_SCHEMA,
        status="FIELD_READY",
        geometry=geometry,
        checkpoint_sha256=file_sha(field_dir / "CHECKPOINT.json"),
        tiles=len(geometries),
        missing_tiles=missing,
        merged_chunks=len(chunks),
        worst_seam_p95_abs_dW=worst,
        join=join,
        coarse_correction=dict(
            sigma_mm=args.coarse_sigma_mm,
            p95_abs_correction={tid: c["p95_abs_correction"] for tid, c in corrections.items()},
        )
        if corrections and not join
        else None,
        global_converged=False,
        physical_acceptance=False,
        numerical_status="independently solved field-prior tiles, joined on their overlaps "
        "and blended; seams in SEAMS.json"
        if join
        else "blend of independently solved field-prior tiles; seams in SEAMS.json",
        seconds=time.time() - started,
    )
    atomic_json(output / "FIELD.json", field_meta)
    surface = dict(
        schema="winding-surfaces-v1",
        field=dict(
            kind="chunks",
            path=str(field_dir / "CHECKPOINT.json"),
            sha256=field_meta["checkpoint_sha256"],
            support_policy="observed",
        ),
        geometry=dict(
            geometry,
            calibration=f"raw field phi; W = phi / {sheet_step}; levels from Lasagna phase",
        ),
        levels=levels[:4096],
        execution=dict(tile=FIELD_CHUNK, level_batch=1, mesh_bytes=8 << 30),
    )
    atomic_json(output / "surface-run.json", surface)
    return dict(
        status="MERGED",
        output=str(output),
        merged_chunks=len(chunks),
        tiles=len(geometries),
        missing_tiles=len(missing),
        levels=len(levels),
        worst_seam_p95_abs_dW=worst,
    )


# --- render-ct --------------------------------------------------------------------------


def _indexed_mesh(reader):
    """(vertices_xyz, faces) of a single-level bundle, faces as 0-based vertex rows."""
    reader.validate()
    ids, vertices = [], []
    for row in reader.db.execute("SELECT id,x,y,z FROM vertices ORDER BY id"):
        ids.append(row[0])
        vertices.append(row[1:])
    ids = np.asarray(ids, np.int64)
    faces = np.asarray(
        reader.db.execute("SELECT a,b,c FROM faces ORDER BY id").fetchall(), np.int64
    )
    reader.validate()
    return np.asarray(vertices, np.float64), np.searchsorted(ids, faces)


class DecimationRefused(ValueError):
    """The edge collapse returned no mesh (e.g. non-manifold edges); render the source mesh."""


def _collapsible(vertices, faces):
    """Drop degenerate faces and give every fan of a vertex its own copy of that vertex.

    libigl's edge collapse closes the boundary with a vertex at infinity and refuses a mesh
    that is then not edge-manifold. One vertex where two sheets or two boundary loops touch
    is enough, and whole-scroll isosurfaces have a few (68 of 821,728 on a PHerc0175A
    level): the collapse then returns an empty mesh. Geometry is unchanged: copies share the
    position, and only faces of (near-)zero area are dropped.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first, second = (
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    area = 0.5 * np.linalg.norm(np.cross(first, second), axis=1)
    keep = area > 1e-6 * np.median(area) if len(area) else np.zeros(0, bool)
    faces = faces[keep]
    count = len(faces)
    # Corners (face, slot) of faces that share an edge belong to one fan at both endpoints.
    corner = np.arange(3 * count, dtype=np.int64).reshape(count, 3)
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    corner_a, corner_b = corner.ravel(), corner[:, [1, 2, 0]].ravel()
    low = np.where(a < b, corner_a, corner_b)
    high = np.where(a < b, corner_b, corner_a)
    key = np.minimum(a, b) * np.int64(len(vertices)) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    i, j = order[:-1][same], order[1:][same]
    # libigl does not return on an edge with three or more faces, and needs one orientation.
    if (len(same) > 1 and (same[1:] & same[:-1]).any()) or ((a[i] < b[i]) == (a[j] < b[j])).any():
        raise DecimationRefused("mesh has non-manifold or inconsistently oriented edges")
    rows, cols = np.concatenate([low[i], high[i]]), np.concatenate([low[j], high[j]])
    fans, label = connected_components(
        coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(3 * count, 3 * count)),
        directed=False,
    )
    pair, inverse = np.unique(faces.ravel() * np.int64(max(fans, 1)) + label, return_inverse=True)
    owner = pair // max(fans, 1)
    extra = np.flatnonzero(np.r_[False, owner[1:] == owner[:-1]])
    identifier = owner.copy()
    identifier[extra] = len(vertices) + np.arange(len(extra))
    vertices = np.concatenate([vertices, vertices[owner[extra]]])
    return vertices, identifier[inverse].reshape(-1, 3), int((~keep).sum()), len(extra)


def decimate_bundle(mesh, factor, output, *, sample=200_000, seed=0):
    """Edge-collapse (libigl qslim) a single-level bundle to 1/factor of its faces.

    Rendering samples CT at every pixel of the flattened surface, so triangles only need
    to follow the surface, not the field grid: on PHerc0175A 1/9 (95 um edges) moved the
    surface by at most 1.05 um while cutting flatten+assemble ~10x. The receipt reports
    the measured deviation of a sample of original vertices from the new surface.

    Raises DecimationRefused for a mesh the collapse cannot take (an edge with three or
    more faces, mixed orientation, or an empty result); an interrupted earlier attempt in
    ``output`` is replaced, a completed one for the same request is reused.
    """
    import shutil

    from .native_mesh import import_mesh
    from .surface_mesh import MeshReader

    with MeshReader(mesh) as reader:
        meta = reader.manifest["metadata"]
        levels = reader.manifest["levels"]
        vertices, faces = _indexed_mesh(reader)
    if len(levels) != 1:
        raise ValueError("decimation needs a single-level bundle")
    output = Path(output)
    if output.exists():
        done = output / "DECIMATION.json"
        if done.is_file() and (output / "mesh/MESH.json").is_file():
            receipt = _json(done)
            if (receipt.get("factor"), receipt.get("source_faces")) == (factor, len(faces)):
                return output / "mesh", receipt
        shutil.rmtree(output)
    out_v, out_f, stats = decimate_arrays(vertices, faces, factor, sample=sample, seed=seed)
    output.mkdir(parents=True, exist_ok=True)
    source = output / "decimated.npz"
    np.savez(source, vertices_xyz=out_v, faces=out_f)
    geometry = {
        k: meta[k]
        for k in ("frame", "voxel_um", "origin_xyz", "spacing_xyz", "shape_zyx", "sheet_step")
    }
    if "spiral" in meta:
        geometry["spiral"] = meta["spiral"]
    import_mesh({"path": str(source), "sha256": file_sha(source)}, output / "mesh", geometry)
    receipt = dict(factor=factor, source_level=levels[0]["level"], **stats)
    atomic_json(output / "DECIMATION.json", receipt)
    return output / "mesh", receipt


def decimate_arrays(vertices, faces, factor, *, sample=200_000, seed=0):
    """Edge-collapse (libigl qslim) ``faces`` to 1/factor; returns vertices, faces, stats.

    ``stats`` holds the source and kept face counts, the repairs :func:`_collapsible` made
    and the distance of a sample of source vertices from the new surface, in the units of
    ``vertices`` (``deviation_um`` when those are micrometres). Raises DecimationRefused
    for a mesh the collapse cannot take.
    """
    import igl

    target = max(1, len(faces) // factor)
    clean_v, clean_f, degenerate, copies = _collapsible(vertices, faces)
    out_v, out_f, _, _ = igl.qslim(
        np.asfortranarray(clean_v), np.asfortranarray(clean_f.astype(np.int32)), target
    )
    if not len(out_f):
        raise DecimationRefused("edge collapse returned no faces; the mesh is not collapsible")
    rng = np.random.default_rng(seed)
    probe = vertices[rng.choice(len(vertices), min(sample, len(vertices)), replace=False)]
    distance = np.sqrt(
        igl.point_mesh_squared_distance(probe, out_v, np.asarray(out_f, np.int32))[0]
    )
    stats = dict(
        source_faces=len(faces),
        faces=int(len(out_f)),
        dropped_degenerate_faces=degenerate,
        split_vertex_fans=copies,
        sampled_vertices=len(probe),
        deviation_um=dict(
            p50=float(np.median(distance)),
            p99=float(np.percentile(distance, 99)),
            max=float(distance.max()),
        ),
    )
    return np.asarray(out_v, np.float64), np.asarray(out_f, np.int64), stats


def micrometre_bundle(mesh, output):
    """The bundle ``mesh`` with its coordinates in micrometres, or ``mesh`` if they already are.

    Rendering samples the CT and writes TIFXYZ from micrometre world coordinates. A mesh
    from a published field stores voxels of ``voxel_um`` instead (PHerc Paris 4: 9.6 um);
    read as micrometres, it lands ``voxel_um`` times too close to the CT origin. The copy
    keeps the vertices, faces and frame and scales coordinates, origin and spacing by
    ``voxel_um``; a completed copy of the same source is reused.
    """
    import shutil

    from .native_mesh import import_mesh
    from .surface_mesh import MeshReader

    with MeshReader(mesh) as reader:
        meta = reader.manifest["metadata"]
        unit = float(meta["voxel_um"])
        if unit == 1.0:
            return mesh, None
        if len(reader.manifest["levels"]) != 1:
            raise ValueError("unit conversion needs a single-level bundle")
        receipt = dict(source_manifest_sha256=reader.manifest_sha, source_voxel_um=unit)
        output = Path(output)
        if output.exists():
            done = output / "MICROMETRES.json"
            if done.is_file() and (output / "mesh/MESH.json").is_file() and _json(done) == receipt:
                return output / "mesh", receipt
        vertices, faces = _indexed_mesh(reader)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    source = output / "micrometres.npz"
    np.savez(source, vertices_xyz=vertices * unit, faces=faces)
    geometry = dict(
        frame=meta["frame"],
        voxel_um=1.0,
        origin_xyz=[float(v) * unit for v in meta["origin_xyz"]],
        spacing_xyz=[float(v) * unit for v in meta["spacing_xyz"]],
        shape_zyx=meta["shape_zyx"],
        sheet_step=meta["sheet_step"],
    )
    if "spiral" in meta and isinstance(meta["spiral"], dict):
        sp = dict(meta["spiral"])
        if "umbilicus_xyz" in sp:
            sp["umbilicus_xyz"] = [[float(v) * unit for v in p] for p in sp["umbilicus_xyz"]]
        geometry["spiral"] = sp
    import_mesh({"path": str(source), "sha256": file_sha(source)}, output / "mesh", geometry)
    atomic_json(output / "MICROMETRES.json", receipt)
    return output / "mesh", receipt


def mesh_ct_chunks(reader, volume, margin=1):
    """CT chunk indices (ZYX) that rasterizing and trilinear sampling the mesh can touch."""
    origin = np.asarray(volume.origin_xyz, float)
    spacing = np.asarray(volume.spacing_xyz, float)
    chunks = np.asarray(volume.chunks, np.int64)
    last = np.asarray(volume.shape, np.int64) - 1
    keys = set()
    for triangles, _ in reader.triangles(batch_size=65536):
        grid = (triangles - origin) / spacing
        lo = np.clip(np.floor(grid.min(1)).astype(np.int64)[:, ::-1] - margin, 0, last)
        hi = np.clip(np.ceil(grid.max(1)).astype(np.int64)[:, ::-1] + margin, 0, last)
        klo, khi = lo // chunks, hi // chunks
        single = (klo == khi).all(1)
        keys.update(map(tuple, np.unique(klo[single], axis=0).tolist()))
        for a, b in zip(klo[~single].tolist(), khi[~single].tolist()):
            keys.update(itertools.product(*(range(x, y + 1) for x, y in zip(a, b))))
    return sorted(keys)


def prefetch_ct(volume, keys, workers):
    """Fill the CT cache with ``keys`` using parallel connections; returns bytes fetched."""
    from concurrent.futures import ThreadPoolExecutor

    separator = volume.metadata.get("dimension_separator", ".")
    prefix = volume.array_path + "/" if volume.array_path else ""

    names = [prefix + separator.join(map(str, key)) for key in keys]
    # Chunks of this set already in a shared cache are as old as the level that fetched
    # them: without this, fetching the rest evicts them and the offline render misses.
    volume.keep_cached(names)

    def fetch(name):
        raw = volume._native_bytes(name)
        return 0 if raw is None else len(raw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(fetch, names))


# Default time limit of one render-ct level, in active seconds (12 h). A whole-sheet solve
# of a 32 M-face PHerc0175A level, its small pieces and their publication took just over
# 4 h on one core; the 30 min default of `run` pauses such a level before it is flattened.
RENDER_TIME_LIMIT_S = 43200.0


def render_ct(args, *, turn_stage=None, handoff=None):
    import shutil

    from .native_pipeline import render_mesh
    from .surface_mesh import MeshReader
    from .workflow import open_volume

    scope = args.flattening_scope or ("sheet" if args.flattening_method == "slim" else "charts")
    config = dict(
        source=args.source,
        voxel_um=args.voxel_um,
        level=args.level,
        local=args.local,
        cache=args.cache,
        offline=args.offline,
        render_pitch_um=args.render_pitch_um,
        chart_faces=args.chart_faces,
        flattening_method=args.flattening_method,
        flattening_scope=None if scope == "charts" else scope,
        surface_time_limit_s=args.surface_time_limit,
        coverage_target=args.coverage_target,
        # Not part of the identity: workers change speed, not the result.
        flatten_workers=args.flatten_workers,
        # Not part of the identity either: recorded in the output it extends.
        extra_surface_seconds=args.extra_surface_seconds,
        # 2.0: TIFXYZ and per-pixel XYZ are always written.
        export_tifxyz=True,
        render_keep_xyz=True,
        render_tiled=not args.whole_png,
    )
    if args.no_ct_texture:
        # Opt-in key: absent by default so existing render identities are unchanged.
        config["ct_texture"] = False
    if args.main_sheet_only:
        # Opt-in key, like ct_texture.
        config["main_sheet_only"] = True
    if args.keep_layers and (args.no_ct_texture or not args.thickness_um):
        raise ValueError("--keep-layers needs CT texture and --thickness-um above 0")
    if args.thickness_um and not args.no_ct_texture:
        # Without CT texture there is nothing to sample, so the default slab does not apply.
        config.update(render_thickness_um=float(args.thickness_um), render_composite=args.composite)
        if args.keep_layers:
            config["render_keep_layers"] = True
    if args.cache_gib is not None:
        config["cache_bytes"] = int(args.cache_gib * (1 << 30))
    output = Path(args.output)
    mesh = Path(args.mesh)
    receipts = {}
    started = time.time()
    if turn_stage == "ct":
        mesh = Path(handoff["mesh"])
        receipts.update(handoff["receipts"])
        # An extension belongs to the invocation and was recorded by the UV worker.
        config["extra_surface_seconds"] = 0
    else:
        mesh, units = micrometre_bundle(mesh, output.parent / (output.name + ".micrometres"))
        if units is not None:
            receipts["micrometres"] = units
        source_levels = _json(mesh / "MESH.json")["levels"]
        source_faces = sum(level["faces"] for level in source_levels)
        if args.decimate > 1 and source_faces < args.decimate_min_faces:
            # Small meshes are cheap to flatten as they are, and collapsing a few thousand
            # faces to a few hundred left PHerc0175A edge levels with no mappable chart.
            receipts["decimation"] = dict(
                factor=1, requested_factor=args.decimate, source_faces=source_faces,
                source_level=source_levels[0]["level"],
                reason=f"fewer than {args.decimate_min_faces} faces",
            )  # fmt: skip
        elif args.decimate > 1:
            try:
                mesh, receipts["decimation"] = decimate_bundle(
                    mesh, args.decimate, output.parent / (output.name + ".decimated")
                )
            except DecimationRefused as error:
                # Render the level from its full mesh rather than lose it.
                receipts["decimation"] = dict(
                    factor=1, requested_factor=args.decimate, source_faces=source_faces,
                    source_level=source_levels[0]["level"], reason=str(error),
                )  # fmt: skip
            receipts["decimation"]["seconds"] = time.time() - started
    with MeshReader(mesh) as reader:
        volume = open_volume({k: v for k, v in config.items() if v is not None})
        if (
            turn_stage != "uv"
            and volume.remote
            and not args.offline
            and args.prefetch_workers > 0
            and not args.no_ct_texture
        ):
            # Prefetch every touched chunk over parallel connections, then render offline:
            # an online render re-verifies each chunk against the source per epoch, one
            # HTTPS connection at a time (53 of 77 s on a PHerc0175A winding).
            t = time.time()
            # The slab reaches half its thickness to each side of the mesh.
            reach = math.ceil(args.thickness_um / 2 / min(volume.spacing_xyz))
            keys = mesh_ct_chunks(reader, volume, margin=1 + reach)
            need = len(keys) * math.prod(volume.chunks) * volume.dtype.itemsize
            config["cache_bytes"] = max(config.get("cache_bytes", 2 << 30), int(need * 1.25))
            volume.close()
            volume = open_volume({k: v for k, v in config.items() if v is not None})
            free = shutil.disk_usage(volume.cache).free
            if need > free:
                raise ValueError(f"CT prefetch needs {need >> 30} GiB, {free >> 30} GiB free")
            fetched = prefetch_ct(volume, keys, args.prefetch_workers)
            volume.close()
            config["offline"] = True
            volume = open_volume({k: v for k, v in config.items() if v is not None})
            receipts["prefetch"] = dict(
                chunks=len(keys), fetched_bytes=fetched, seconds=time.time() - t
            )
        try:
            if "spiral" in reader.metadata and isinstance(reader.metadata["spiral"], dict):
                sp = reader.metadata["spiral"]
                receipts["spiral"] = dict(turn=sp.get("turn"), level_s=sp.get("level_s"))
            options = {}
            if turn_stage:
                options["turn_stage"] = turn_stage
            if handoff is not None:
                options["parameterizer"] = handoff["parameterizer"]
            result = render_mesh(reader, output, volume, config, **options)
            if result.get("status") == "UV_READY":
                return dict(result, mesh=str(mesh), receipts=receipts)
        finally:
            volume.close()
    if receipts:
        result["scroll_render"] = receipts
        atomic_json(output / "SCROLL-RENDER.json", receipts)
    return result


# --- site -------------------------------------------------------------------------------


def build_pyramid(component, output, name):
    """Deep Zoom (DZI) pyramid from a tiled render component's per-tile PNGs."""
    from PIL import Image

    component, output = Path(component), Path(output)
    grid = _json(component / "RENDER.json")["grid"]
    height, width = grid["shape_yx"]
    size = grid["tile_pixels"]
    top = max(0, math.ceil(math.log2(max(width, height))))
    files = output / f"{name}_files"
    level = files / str(top)
    level.mkdir(parents=True, exist_ok=True)
    for png in (component / "png").glob("*.png"):
        y, x = (int(v) for v in png.stem.split("-"))
        target = level / f"{x // size}_{y // size}.png"
        if not target.exists():
            target.write_bytes(png.read_bytes())
    w, h = width, height
    for index in range(top - 1, -1, -1):
        source, target_dir = files / str(index + 1), files / str(index)
        target_dir.mkdir(exist_ok=True)
        w, h = math.ceil(w / 2), math.ceil(h / 2)
        for col in range(math.ceil(w / size)):
            for row in range(math.ceil(h / size)):
                target = target_dir / f"{col}_{row}.png"
                if target.exists():
                    continue
                canvas = Image.new("LA", (2 * size, 2 * size))
                found = False
                for dc in (0, 1):
                    for dr in (0, 1):
                        child = source / f"{2 * col + dc}_{2 * row + dr}.png"
                        if child.exists():
                            with Image.open(child) as image:
                                canvas.paste(image, (dc * size, dr * size))
                            found = True
                if found:
                    tile = canvas.resize((size, size), Image.BOX).crop(
                        (0, 0, min(size, w - col * size), min(size, h - row * size))
                    )
                    tile.save(target)
    (output / f"{name}.dzi").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" TileSize="{size}" '
        f'Overlap="0" Format="png"><Size Width="{width}" Height="{height}"/></Image>\n'
    )
    return dict(dzi=f"{name}.dzi", width=width, height=height, tile=size)


SITE_HTML = """<!doctype html><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{{margin:0;font:14px system-ui,sans-serif;display:flex;height:100vh;background:#111;color:#ddd}}
#list{{width:220px;overflow:auto;border-right:1px solid #333}}
#list a{{display:block;padding:6px 10px;color:#ddd;text-decoration:none;font-variant-numeric:tabular-nums}}
#list a.on{{background:#2a4a7a}} #list a small{{color:#999}} #view{{flex:1}}
h1{{font-size:15px;margin:10px}}
</style>
<div id="list"><h1>{title}</h1></div><div id="view"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/openseadragon.min.js"></script>
<script>
const levels = {levels};
const viewer = OpenSeadragon({{id:"view", prefixUrl:
  "https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.0/images/", showNavigator:true,
  maxZoomPixelRatio:4}});
const list = document.getElementById("list");
function show(i){{
  document.querySelectorAll("#list a").forEach((a,j)=>a.classList.toggle("on",j===i));
  const l = levels[i];
  // Inline Deep Zoom description: no XHR for the .dzi (works from file:// too).
  viewer.open({{Image:{{xmlns:"http://schemas.microsoft.com/deepzoom/2008",
    Url:l.dzi.replace(/\\.dzi$/,"_files/"), Format:"png", Overlap:"0", TileSize:String(l.tile),
    Size:{{Width:String(l.width), Height:String(l.height)}}}}}});
  location.hash = i;
}}
levels.forEach((l,i)=>{{const a=document.createElement("a"); a.href="#"+i;
  const label = l.label || ("W " + l.w.toFixed(2));
  a.innerHTML=label+" <small>"+l.status+" "+(100*l.coverage).toFixed(1)+"%</small>";
  a.onclick=e=>{{e.preventDefault(); show(i);}}; list.appendChild(a);}});
if (levels.length) show(Math.min(levels.length-1, parseInt(location.hash.slice(1))||0));
</script>
"""


def site(args):
    """Pyramids for every rendered level/component and one viewer page for the scroll."""
    renders, output = Path(args.renders), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sheets_levels = _json(renders / "SHEETS.json").get("levels", {})
    levels = []
    for level_dir in sorted(p for p in renders.iterdir() if (p / "LEVEL.json").is_file()):
        record = _json(level_dir / "LEVEL.json")
        if not record.get("components"):
            continue
        extra_doc = _json(level_dir / "SCROLL-RENDER.json")
        sheet_entry = sheets_levels.get(level_dir.name, {})
        piece_info = sheet_entry.get("piece", {})
        spiral_info = extra_doc.get("spiral") or (
            dict(turn=piece_info.get("turn"), level_s=piece_info.get("level_s"))
            if "level_s" in piece_info
            else None
        )
        label = None
        if spiral_info and spiral_info.get("level_s") is not None:
            w = float(spiral_info["level_s"])
            turn_num = spiral_info.get("turn")
            label = f"Turn {turn_num} (s {w:.2f})" if turn_num is not None else f"s {w:.2f}"
        elif "decimation" in extra_doc and "source_level" in extra_doc["decimation"]:
            w = extra_doc["decimation"]["source_level"]
        else:
            w = record["components"][0]["grid"]["level"]
        for component in record["components"]:
            folder = level_dir / component["path"]
            if not (folder / "png").is_dir():
                continue
            name = f"{level_dir.name}-{component['path']}"
            pyramid = build_pyramid(folder, output / "dzi", name)
            entry = dict(
                w=float(w),
                status=record["status"],
                coverage=float(record.get("coverage_fraction", 0.0)),
                dzi="dzi/" + pyramid["dzi"],
                width=pyramid["width"],
                height=pyramid["height"],
                tile=pyramid["tile"],
                source=str(level_dir),
            )
            if label is not None:
                entry["label"] = label
            levels.append(entry)
    levels.sort(key=lambda item: item["w"])
    atomic_json(output / "levels.json", levels)
    (output / "index.html").write_text(
        SITE_HTML.format(title=args.title, levels=json.dumps(levels, allow_nan=False))
    )
    return dict(status="SITE_READY", output=str(output), levels=len(levels))


# --- CLI --------------------------------------------------------------------------------


def _parser():
    parser = argparse.ArgumentParser(prog="winding-field scroll", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p = sub.add_parser(
        "counted-density",
        help="count sheets on the Lasagna cos channel (October recipe) and write a manifest",
    )
    p.add_argument("--lasagna-input", required=True, help="Lasagna manifest with a cos group")
    p.add_argument("--output", required=True, help="directory (rerun to continue)")
    p.add_argument(
        "--bounds",
        type=int,
        nargs=6,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        help="level-0 (base grid) voxel bounds; default the whole cos array",
    )
    p.add_argument("--tile", type=int, default=192, help="cos voxels per tile edge (x64)")
    p.add_argument(
        "--device",
        default="cuda",
        help="torch device (default cuda); without CUDA it falls back to cpu with a warning",
    )
    p.add_argument(
        "--part",
        type=int,
        nargs=2,
        default=(0, 1),
        metavar=("K", "N"),
        help="compute every N-th tile starting at K (one process per GPU)",
    )
    p.add_argument(
        "--min-fill",
        type=float,
        default=0.01,
        help="skip tiles whose cos is nonzero on less than this fraction",
    )

    p = sub.add_parser("plan", help="choose overlapping tile ROIs on one global field grid")
    p.add_argument("--source", required=True)
    p.add_argument("--voxel-um", type=float, required=True)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--stride", type=int, help="observation stride (default: field/CT ratio)")
    p.add_argument("--field-spacing-um", type=float, required=True)
    p.add_argument("--bounds", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    p.add_argument(
        "--tile-nodes",
        default="auto",
        help="largest core nodes per axis (x64; an axis's cores share its 64-node chunks "
        "evenly), or auto (default): the largest tile that one GPU "
        "solves as one block (--gpu-memory-gib, else the smallest visible GPU); auto tiles "
        "run as one block with one sweep",
    )
    p.add_argument(
        "--gpu-memory-gib",
        type=float,
        help="with --tile-nodes auto: memory of each GPU that will run the tiles (default: "
        "detect on this machine)",
    )
    p.add_argument(
        "--jobs-per-gpu",
        type=int,
        default=1,
        help="with --tile-nodes auto: tiles solved at once on one GPU (memory is divided)",
    )
    p.add_argument(
        "--tile-preconditioner",
        choices=TILE_PRECONDITIONERS,
        default="jacobi",
        help="jacobi (default); auto: with --tile-nodes auto, AMG on the largest tile that "
        f"fits the GPU down to {AMG_MIN_TILE_NODES} nodes per axis, else Jacobi; amg forces "
        "AMG. AMG needs ~3.4x the GPU and host memory of Jacobi and was slower with strong "
        "fibres (docs/SCROLL.md)",
    )
    p.add_argument(
        "--tile-kernel",
        choices=TILE_KERNELS,
        default="eager",
        help="eager (default); fused: solve tiles with the fused Triton GPU kernels "
        "(run --field-kernel fused; CUDA only, same system and stopping rules)",
    )
    p.add_argument(
        "--overlap-nodes",
        type=int,
        default=DEFAULT_OVERLAP,
        help=f"extra nodes per side (x{OVERLAP_STEP}, default {DEFAULT_OVERLAP})",
    )
    p.add_argument(
        "--surface-model",
        choices=("lasagna", "winding-surface"),
        default="lasagna",
        help="surface prediction input for tiles: lasagna (default) or winding-surface",
    )
    p.add_argument("--coarse", default=None, help="completed coarse field run (the prior)")
    p.add_argument("--fibres", required=True)
    p.add_argument(
        "--fibres-geometry",
        default=None,
        help="optional geometry JSON for AFVs without header geometry (origin/spacing um)",
    )
    p.add_argument("--lasagna-input", default=None)
    p.add_argument("--winding-model-path", default=None)
    p.add_argument("--winding-tiles", default=None)
    p.add_argument("--winding-tile-size", type=int, default=None)
    p.add_argument("--winding-tile-stride", type=int, default=None)
    p.add_argument("--phase-pair-weight", type=float, default=None)
    p.add_argument("--max-phase-span-turns", type=float, default=None)
    p.add_argument("--embedding-pair-weight", type=float, default=None)
    p.add_argument("--embedding-min-cosine", type=float, default=None)
    p.add_argument("--afv-cut-phase-turns", type=float, default=None)
    p.add_argument("--afv-cut-min-cosine", type=float, default=None)
    p.add_argument("--sweeps", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--import-workers", type=int, default=0)
    p.add_argument("--run-arg", action="append", help="extra flag passed to every tile run")
    p.add_argument(
        "--index-fibres",
        action="store_true",
        help="index whole AFV fibres once for a single persistent winding-surface worker",
    )
    p.add_argument(
        "--no-split-fibres",
        dest="split_fibres",
        action="store_false",
        help="give every tile the full AFV instead of a per-tile copy of its fibres",
    )
    p.add_argument("--output", required=True)

    p = sub.add_parser("tiles", help="run or continue the planned tiles")
    p.add_argument("plan")
    p.add_argument(
        "--jobs",
        type=int,
        help="tiles at once (default: GPUs x the plan's jobs per GPU, or 1 without GPUs)",
    )
    p.add_argument(
        "--gpus",
        help="comma-separated GPU ids for the tiles, one per tile process (default: all "
        "visible GPUs; empty string: none)",
    )
    p.add_argument("--ids", nargs="*")
    p.add_argument(
        "--surface-scratch",
        help="local workspace for inferred windows and CT cache; publish merge checkpoints only",
    )
    p.add_argument(
        "--surface-batch",
        type=int,
        choices=[1, 2, 4],
        default=1,
        help="maximum CT windows per forward pass in local mode",
    )
    p.add_argument("--executable", nargs="+", help="command prefix (default: this Python)")
    p.add_argument(
        "--cache",
        help="one CT cache shared by every tile (e.g. a prefetched level, with --run-arg "
        "--offline at plan time); default: a private cache per tile",
    )
    p.add_argument(
        "--cleanup-surface-cache",
        action="store_true",
        help="remove each completed tile's inferred winding-surface cache after it finishes",
    )

    p = sub.add_parser("merge", help="blend completed tiles into one field checkpoint")
    p.add_argument("plan")
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument(
        "--join",
        choices=JOINS,
        default="overlap",
        help="how tiles are made to agree before blending: overlap (default) gives each "
        "tile one constant and one tilt from all the nodes tiles share and keeps their "
        "sheet-following; coarse pulls each tile to the coarse field above "
        "--coarse-sigma-mm (crosses sheets where the coarse grid is wider than the sheet "
        "spacing); none blends the raw tiles",
    )
    p.add_argument(
        "--coarse-sigma-mm",
        type=float,
        default=0.5,
        help="with --join coarse: replace each tile's (tile - coarse) content above this "
        "Gaussian scale by the coarse field before blending (0 disables)",
    )

    p = sub.add_parser("render-ct", help="flatten and render one mesh bundle against CT")
    p.add_argument("--mesh", required=True, help="single-level mesh bundle directory")
    p.add_argument("--source", required=True)
    p.add_argument("--voxel-um", type=float)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--local")
    p.add_argument("--cache")
    p.add_argument("--cache-gib", type=float)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--render-pitch-um", type=float, required=True)
    p.add_argument(
        "--thickness-um",
        type=float,
        default=70.0,
        help="render a slab this thick around the surface, one layer per render pitch along "
        "the normal (default 70: 9 layers at 8.64 um, about half the sheet spacing); "
        "0 renders the single surface layer",
    )
    p.add_argument(
        "--composite",
        default="max",
        choices=("max", "mean"),
        help="how the layers of the slab become the image (default: max)",
    )
    p.add_argument(
        "--keep-layers",
        action="store_true",
        help="also store every layer per tile (ct_layers); large",
    )
    p.add_argument("--chart-faces", type=int, default=1024)
    p.add_argument("--flattening-method", default="slim", choices=("slim", "default"))
    p.add_argument(
        "--flattening-scope",
        default=None,
        choices=("charts", "sheet"),
        help="sheet: one global LSCM+SLIM map per connected piece, no welded seams (default "
        "with --flattening-method slim); charts: weld ~1,000-face charts (default with "
        "--flattening-method default)",
    )
    p.add_argument(
        "--surface-time-limit",
        type=float,
        default=RENDER_TIME_LIMIT_S,
        help="cumulative active seconds for the level (default: 43200, 12 h). Part of the "
        "output identity: continue a paused output with the same value and "
        "--extra-surface-seconds",
    )
    p.add_argument(
        "--extra-surface-seconds",
        type=float,
        default=0.0,
        help="add this many seconds to the time limit of an output that paused at "
        "TIME_LIMIT and continue it; repeat the same command with this flag (each use "
        "adds, and is recorded in the output)",
    )
    p.add_argument(
        "--flatten-workers",
        type=int,
        default=1,
        help="with --flattening-scope sheet: cut and seed pieces in N processes "
        "(same result as 1; use 1 when running many levels at once)",
    )
    p.add_argument(
        "--main-sheet-only",
        action="store_true",
        help="with --flattening-scope sheet: flatten and render only the piece with the "
        "largest area; the other pieces (and the faces the main piece gives up) are left "
        "unflattened and counted in LEVEL.json (sheet_flatten.skipped). The mesh is unchanged",
    )
    p.add_argument("--coverage-target", type=float, default=1.0)
    p.add_argument(
        "--no-ct-texture",
        action="store_true",
        help="flatten and write TIFXYZ without sampling CT for the texture (skips the CT prefetch)",
    )
    p.add_argument(
        "--whole-png",
        action="store_true",
        help="write whole-canvas sheet/mask PNGs (100M-pixel bound) instead of per-tile PNGs",
    )
    p.add_argument(
        "--decimate",
        type=int,
        default=1,
        help="collapse the mesh to 1/N of its faces before flattening (9 is ~1 um on 175A)",
    )
    p.add_argument(
        "--decimate-min-faces",
        type=int,
        default=50000,
        help="render meshes with fewer faces without decimation",
    )
    p.add_argument(
        "--prefetch-workers",
        type=int,
        default=16,
        help="parallel CT downloads before an offline render (0: render online as before)",
    )
    p.add_argument("--output", required=True)

    p = sub.add_parser("site", help="Deep Zoom pyramids and one viewer page for a scroll")
    p.add_argument("renders", help="directory of render-ct outputs (one per level)")
    p.add_argument("--title", default="scroll")
    p.add_argument("--output", required=True)
    return parser


def main(argv=None):
    from .cli_settings import parse_options

    args = parse_options(
        _parser(),
        argv,
        paths=(
            "source",
            "coarse",
            "fibres",
            "fibres_geometry",
            "lasagna_input",
            "winding_model_path",
            "winding_tiles",
            "output",
            "plan",
            "mesh",
            "local",
            "cache",
            "renders",
            "surface_scratch",
        ),
    )
    try:
        if args.action == "counted-density":
            from .counted_density import build

            result = build(args)
        elif args.action == "plan":
            result = plan(args)
        elif args.action == "tiles":
            result = run_tiles(args)
        elif args.action == "merge":
            result = merge(args)
        elif args.action == "site":
            result = site(args)
        else:
            result = render_ct(args)
    except (ValueError, OSError) as error:
        print("scroll: " + str(error), file=sys.stderr)
        return 2
    print(json.dumps(result, allow_nan=False, default=float))
    if result.get("status") == "INCOMPLETE":
        return 3
    if args.action == "render-ct" and render_short(result):
        print("scroll: WARNING " + render_short(result), file=sys.stderr)
        return 4
    return 0


def render_short(result):
    """Why a render-ct result falls short of its coverage target, or None when it does not."""
    if result.get("status") == "PAUSED":
        reason = result.get("reason")
        text = (
            f"render paused ({reason}) before the level finished: no LEVEL.json; "
            "components already published are kept"
        )
        if reason == "TIME_LIMIT":
            limit = result.get("time_limit_s")
            used = "" if limit is None else f" (time limit {float(limit):.0f} s)"
            text += f"{used}. Repeat the same command with --extra-surface-seconds N to continue"
        return text
    if result.get("target_met") is False:
        # With --main-sheet-only the target is measured on the main piece alone.
        main = "selected_coverage_fraction" in result
        key = "selected_coverage_fraction" if main else "coverage_fraction"
        coverage = 100 * float(result.get(key, 0.0))
        target = 100 * float(result.get("coverage_target", 1.0))
        return (
            f"only {coverage:.1f}% of the {'main sheet' if main else 'mesh'} area was flattened "
            f"(target {target:.1f}%) after "
            f"{float(result.get('elapsed_s', 0.0)):.0f} s; raise --surface-time-limit or use "
            "--flattening-scope sheet"
        )
    return None


if __name__ == "__main__":
    raise SystemExit(main())
