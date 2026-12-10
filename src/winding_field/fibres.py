"""Bounded streamline fragments and durable physical-coordinate fibre constraints."""

import io
import itertools
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.ndimage import map_coordinates

from .artifacts import Tiles
from .util import atomic_json


def streamlines(
    presence, tangents, support, *, seeds, origin_xyz, spacing_xyz, threshold=0.5, max_steps=128
):
    spacing = np.asarray(spacing_xyz, float)
    curves = []

    def sample(array, p, order=1):
        return float(
            map_coordinates(array, np.asarray(p)[:, None], order=order, mode="constant", cval=0)[0]
        )

    for seed in seeds:
        seed = np.asarray(seed, float)
        if sample(presence, seed) < threshold or not sample(support, seed, 0):
            continue
        halves = []
        for sign in (-1, 1):
            points = []
            p = seed.copy()
            previous = None
            for _ in range(max_steps):
                if (
                    np.any(p < 0)
                    or np.any(p > np.array(support.shape) - 1)
                    or not sample(support, p, 0)
                    or sample(presence, p) < threshold
                ):
                    break
                t = np.array([sample(tangents[..., i], p) for i in range(3)])[::-1] / spacing[::-1]
                norm = np.linalg.norm(t)
                if norm < 1e-6:
                    break
                t = t / norm
                if previous is None:
                    t *= sign
                elif np.dot(t, previous) < 0:
                    t = -t
                if previous is not None and np.dot(t, previous) < 0.5:
                    break
                points.append(p.copy())
                previous = t
                p = p + t * 0.75
            halves.append(points)
        points = halves[0][:0:-1] + halves[1]
        if len(points) >= 4:
            curves.append(np.asarray(points)[:, ::-1] * spacing + origin_xyz)
    return curves


def trace(run, config, stop=None, *, verified_source=None):
    if config.get("fibres"):
        from .afv import import_fibres

        return import_fibres(run, config, stop, verified_source=verified_source)
    run = Path(run)
    prepared = json.loads((run / "PREPARED.json").read_bytes())
    if prepared["prediction"] == "qual-v2":
        from .splines import trace_qual

        return trace_qual(run, config, stop)
    from .util import file_sha

    if prepared["prediction"] == "winding-surface":
        maps = Tiles(run / "maps")
        if maps.identity() != prepared["tiles_sha256"]:
            maps.close()
            raise ValueError("prepared maps changed")
        maps.close()
        root = run / "fibres"
        root.mkdir(exist_ok=True)
        identity = dict(
            maps=prepared["tiles_sha256"],
            method="winding-surface-none-v1",
        )
        path = root / "IDENTITY.json"
        if path.exists() and json.loads(path.read_bytes()) != identity:
            raise ValueError("fibre trace identity changed")
        atomic_json(path, identity)
        db = sqlite3.connect(root / "fibres.sqlite")
        db.executescript(
            "CREATE TABLE IF NOT EXISTS done (tile TEXT PRIMARY KEY);"
            "CREATE TABLE IF NOT EXISTS curves (id INTEGER PRIMARY KEY, tile TEXT, points BLOB);"
            "CREATE INDEX IF NOT EXISTS curves_tile ON curves(tile);"
        )
        db.commit()
        total = db.execute("SELECT count(*) FROM curves").fetchone()[0]
        db.close()
        receipt = dict(
            status="FIBRES_READY",
            count=total,
            method="winding-surface",
            identity=identity,
            sha256=file_sha(root / "fibres.sqlite"),
            coordinates="XYZ micrometres",
            boundary_policy="none; phase and embedding constraints from winding-surface tiles",
            physical_accuracy="UNVALIDATED",
        )
        atomic_json(run / "FIBRES.json", receipt)
        return receipt
    maps = Tiles(run / "maps")
    if maps.identity() != prepared["tiles_sha256"]:
        raise ValueError("prepared maps changed")
    root = run / "fibres"
    root.mkdir(exist_ok=True)
    cut_enabled = prepared.get("surface_method") == "winding-surface"
    identity = dict(
        maps=prepared["tiles_sha256"],
        seed_stride=config.get("seed_stride", 8),
        threshold=config.get("fibre_threshold", 0.5),
        method="bounded-streamlines-v1",
    )
    if cut_enabled:
        from . import winding_surface

        afv_cut_phase_turns = float(config.get("afv_cut_phase_turns", 0.45))
        afv_cut_min_cosine = float(config.get("afv_cut_min_cosine", 0.25))
        identity["winding_surface_cut"] = dict(
            winding_surface_sha256=file_sha(run / "WINDING_SURFACE.json"),
            afv_cut_phase_turns=afv_cut_phase_turns,
            afv_cut_min_cosine=afv_cut_min_cosine,
        )
        synced_tiles = winding_surface.synced_tile_views(run)
    path = root / "IDENTITY.json"
    if path.exists() and json.loads(path.read_bytes()) != identity:
        raise ValueError("fibre trace identity changed")
    atomic_json(path, identity)
    cuts_path = root / "AFV_CUTS.json"
    tile_cuts = json.loads(cuts_path.read_bytes()) if cut_enabled and cuts_path.exists() else {}
    db = sqlite3.connect(root / "fibres.sqlite")
    db.executescript(
        "CREATE TABLE IF NOT EXISTS done (tile TEXT PRIMARY KEY);"
        "CREATE TABLE IF NOT EXISTS curves (id INTEGER PRIMARY KEY, tile TEXT, points BLOB);"
        "CREATE INDEX IF NOT EXISTS curves_tile ON curves(tile);"
    )
    seed_stride = identity["seed_stride"]
    if type(seed_stride) is not int or seed_stride < 1:
        raise ValueError("seed stride must be positive integer")
    for key in maps.keys():
        tag = "_".join(map(str, key))
        if db.execute("SELECT 1 FROM done WHERE tile=?", (tag,)).fetchone():
            continue
        data = maps.load(key)
        lo, hi = maps.box(key)
        seeds = itertools.product(*(range(seed_stride // 2, int(n), seed_stride) for n in hi - lo))
        curves = streamlines(
            data["presence"],
            data["tangents"],
            data.get("fibre_support", data["support"]),
            seeds=seeds,
            origin_xyz=(np.array(prepared["origin_xyz"]) + lo[::-1] * prepared["spacing_xyz"]),
            spacing_xyz=prepared["spacing_xyz"],
            threshold=identity["threshold"],
        )
        if cut_enabled:
            broken_curves = []
            cut_fibres = 0
            cuts_here = 0
            for pts in curves:
                pieces, n_cuts = winding_surface.split_polyline_on_winding_jumps(
                    pts,
                    synced_tiles,
                    afv_cut_phase_turns=afv_cut_phase_turns,
                    afv_cut_min_cosine=afv_cut_min_cosine,
                )
                if n_cuts:
                    cut_fibres += 1
                    cuts_here += n_cuts
                broken_curves.extend(pieces)
            curves = broken_curves
            tile_cuts[tag] = dict(fibres_cut=cut_fibres, cuts_inserted=cuts_here)
        with db:
            for points in curves:
                buffer = io.BytesIO()
                np.save(buffer, points, allow_pickle=False)
                db.execute("INSERT INTO curves(tile,points) VALUES (?,?)", (tag, buffer.getvalue()))
            db.execute("INSERT INTO done VALUES (?)", (tag,))
        if cut_enabled:
            atomic_json(cuts_path, tile_cuts)
        if stop and stop():
            db.close()
            maps.close()
            return dict(status="PAUSED")
    total = db.execute("SELECT count(*) FROM curves").fetchone()[0]
    db.close()
    maps.close()

    receipt = dict(
        status="FIBRES_READY",
        count=total,
        identity=identity,
        sha256=file_sha(root / "fibres.sqlite"),
        coordinates="XYZ micrometres",
        boundary_policy="fragments stop at tile bounds or unsupported gaps",
        physical_accuracy="UNVALIDATED",
    )
    if cut_enabled:
        receipt["afv_cut_audit"] = dict(
            fibres_cut=sum(int(v["fibres_cut"]) for v in tile_cuts.values()),
            cuts_inserted=sum(int(v["cuts_inserted"]) for v in tile_cuts.values()),
            afv_cut_phase_turns=afv_cut_phase_turns,
            afv_cut_min_cosine=afv_cut_min_cosine,
        )
    atomic_json(run / "FIBRES.json", receipt)
    return receipt
