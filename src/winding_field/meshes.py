"""All-component extraction from an immutable supported field."""

import itertools
import json
import math
from pathlib import Path

import numpy as np

from .surface_mesh import extract_mesh
from .artifacts import Tiles
from .field import open_field, map_axes
from .util import atomic_json


def select_levels(run, config, source, stop=None):
    """The same explicit/CT-phase selection, reusable by per-level native work."""
    run = Path(run)
    levels = config.get("levels")
    phase = complex(0)
    total = 0.0
    low = math.inf
    high = -math.inf
    if not levels:
        meta = json.loads((run / "PREPARED.json").read_bytes())
        maps = Tiles(run / ("coarse/maps" if meta.get("bounded_preparation") else "maps"))
        try:
            geometry = json.loads((run / "FIELD.json").read_bytes())["geometry"]
            tile = config.get("mesh_tile", 64)
            for key in itertools.product(*(range((n - 1) // tile + 1) for n in source.shape)):
                if stop and stop():
                    return None, 0.0
                lo = np.array(key) * tile
                hi = np.minimum(lo + tile, source.shape)
                field, valid = source.read(lo, hi)
                if not valid.any():
                    continue
                low = min(low, float(field[valid].min()))
                high = max(high, float(field[valid].max()))
                channel = (
                    "surface_phase"
                    if meta.get("surface_method") in ("lasagna", "winding-surface")
                    else "presence"
                )
                presence = maps.sample((channel,), map_axes(meta, geometry, lo, hi))[channel]
                weight = presence[valid]
                phase += np.sum(weight * np.exp(2j * np.pi * field[valid]))
                total += float(weight.sum())
        finally:
            maps.close()
        if not math.isfinite(low) or high - low < 1e-6:
            raise ValueError("no nonconstant supported field to mesh")
        offset = float(np.angle(phase) / (2 * np.pi) % 1)
        levels = (
            np.arange(math.ceil(low - offset + 1e-6), math.floor(high - offset - 1e-6) + 1) + offset
        )
        if len(levels) == 0:
            levels = np.array([(low + high) / 2])
        if len(levels) > 4096:
            raise ValueError("more than 4096 levels; select an explicit level range")
        levels = levels.tolist()
    return levels, abs(phase) / max(total, 1e-12)


def mesh(run, config, stop=None):
    run = Path(run)
    with open_field(run) as source:
        levels, concentration = select_levels(run, config, source, stop)
        if levels is None:
            return dict(status="PAUSED")
        result = extract_mesh(
            source,
            run / "meshes",
            levels,
            tile=config.get("mesh_tile", 64),
            resume=(run / "meshes/RUN.json").exists(),
            stop=stop,
            reserve_bytes=config.get("reserve_bytes", 0),
        )
    if result["status"] != "MESH_READY":
        return dict(status="PAUSED", mesh=result)
    if not sum(item["faces"] for item in result["levels"]):
        raise ValueError("requested levels contain no supported mesh cells")
    surface_method = json.loads((run / "PREPARED.json").read_bytes()).get("surface_method")
    atomic_json(
        run / "MESHES.json",
        dict(
            result,
            phase_concentration=concentration,
            level_selection="explicit"
            if config.get("levels")
            else (
                "Lasagna cos circular phase"
                if surface_method == "lasagna"
                else "winding-surface band circular phase"
                if surface_method == "winding-surface"
                else "CT-presence circular phase"
            ),
        ),
    )
    return result
