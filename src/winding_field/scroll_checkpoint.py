"""Publish only the field and the phase samples needed by scroll merge."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .util import atomic_json, file_sha, digest


def local_root(scratch, root):
    return Path(scratch).resolve() / (
        "wf-" + digest([str(root.resolve()), file_sha(root / "TILES.json")])[:24]
    )


def phase_grid(run, path, geometry):
    from .artifacts import Tiles
    from .field import map_axes

    meta = json.loads((run / "PREPARED.json").read_bytes())
    if meta.get("surface_method") != "winding-surface":
        raise ValueError("expected winding-surface maps")
    shape = geometry["shape_zyx"]
    maps = Tiles(run / "maps", readonly=True)
    try:
        # Sample exactly as merge does. Keep the original interpolation dtype.
        for z in range(0, shape[0], 16):
            hi = [min(z + 16, shape[0]), *shape[1:]]
            axes = map_axes(meta, geometry, [z, 0, 0], hi)
            slab = maps.sample(("surface_phase",), axes)["surface_phase"]
            if z == 0:
                data = np.lib.format.open_memmap(
                    path, mode="w+", shape=tuple(shape), dtype=slab.dtype
                )
            data[z : hi[0]] = slab
        data.flush()
    finally:
        maps.close()


def publish(run, dest):
    field = json.loads((run / "FIELD.json").read_bytes())
    checkpoint = run / "field/CHECKPOINT.json"
    manifest = json.loads(checkpoint.read_bytes())
    required = sum(rec["bytes"] for rec in manifest["chunks"].values()) + 8 * int(
        np.prod(field["geometry"]["shape_zyx"])
    )
    if shutil.disk_usage(dest.parent).free < required + (64 << 20):
        raise OSError("insufficient space to publish the field checkpoint")
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        phase = Path(tmp) / "phase.npy"
        phase_grid(run, phase, field["geometry"])
        # Keep incomplete copies out of plan/tiles. A retry uses the local field.
        staging = Path(tempfile.mkdtemp(dir=dest.parent.parent, prefix=".publish-"))
        try:
            (staging / "field").mkdir()

            def copy(path, sha):
                out = staging / path.name if path == phase else staging / path.relative_to(run)
                shutil.copyfile(path, out)
                if file_sha(out) != sha:
                    raise ValueError(f"checkpoint copy mismatch: {path.name}")

            copy(checkpoint, field["checkpoint_sha256"])
            for rec in manifest["chunks"].values():
                name = rec["path"]
                if Path(name).name != name or name in ("", ".", ".."):
                    raise ValueError("invalid checkpoint chunk path")
                copy(run / "field" / name, rec["sha256"])
            for name in (
                "FIELD.json",
                "CALIBRATION.json",
                "PREPARED.json",
                "RUN.json",
                "WINDING_SURFACE.json",
                "winding-surface-source/TIMING.json",
            ):
                path = run / name
                if path.is_file():
                    (staging / name).parent.mkdir(exist_ok=True)
                    copy(path, file_sha(path))
            phase_sha = file_sha(phase)
            copy(phase, phase_sha)
            atomic_json(staging / "MERGE_INPUT.json", dict(phase_sha256=phase_sha))
            if dest.exists():
                raise FileExistsError(dest)
            staging.rename(dest)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
