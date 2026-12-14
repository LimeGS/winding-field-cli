"""One coarse field over the selected CT region, reused by the indexed fine pass."""

import json
import math
from pathlib import Path

import numpy as np

from . import scroll
from .util import file_sha
from .winding_surface import _axis_windows


def grid(bounds, fine_ratio, factor, pitch):
    if type(factor) is not int or factor < 2:
        raise ValueError("Set COARSE_FACTOR to an integer of at least 2.")
    ratio = fine_ratio * factor
    shape = [(b - a - 1) // ratio + 1 for a, b in zip(bounds[::2], bounds[1::2])]
    if min(shape) < 2:
        raise ValueError(f"Use at least {ratio + 1} CT voxels per axis or reduce COARSE_FACTOR.")
    return ratio, shape, pitch * ratio


def sampling(shape, ratio, *, imported, size, step, afv_bytes, free, reserve, requested):
    """Use the densest CT lattice that fits. Never change the pitch of either field."""
    allowed = (*range(1, 9), 16, 32)
    choices = allowed if requested == "Auto" else (int(requested),)
    need = None
    for stride in choices:
        if stride not in allowed or ratio % stride:
            continue
        obs = [(n - 1) * (ratio // stride) + 1 for n in shape]
        voxels = math.prod(obs)
        # Keep enough space even for uncompressed local predictions.
        surface = (
            16 * voxels
            if imported
            else 88 * math.prod(sum(b - a for a, b in _axis_windows(n, size, step)) for n in obs)
        )
        need = 60 * voxels + 40 * math.prod(shape) + surface + 4 * afv_bytes + reserve
        if need <= free:
            return stride, need
    if need is None:
        raise ValueError(f"Choose a coarse sample step that divides {ratio} or select Auto.")
    raise OSError(
        f"Coarse needs about {need / 2**30:.1f} GiB. Free space is {free / 2**30:.1f} GiB. Select a smaller region or a larger disk."
    )


def plan(folder, common, inventory, *, shape, spacing, stride, reserve_gib):
    """A single indexed tile and one solver block. Never merge a set of local priors."""
    chunk = max(4, max(shape))
    edge = math.ceil(chunk / scroll.FIELD_CHUNK) * scroll.FIELD_CHUNK
    scroll.plan_indexed(
        [
            *common,
            "--field-spacing-um",
            repr(spacing),
            "--stride",
            str(stride),
            "--tile-nodes",
            str(edge),
            "--overlap-nodes",
            "0",
            "--sweeps",
            "1",
            f"--run-arg=--field-chunk={chunk}",
            "--run-arg=--rtol=1e-7",
            "--run-arg=--maxiter=50000",
            "--run-arg=--nonconvergence-policy=fail",
            f"--run-arg=--reserve-gib={reserve_gib}",
            "--output",
            str(folder),
        ],
        inventory,
    )


def verify(folder, document):
    """Reject incomplete, mismatched or unconverged fields before creating fine work."""
    (tile,) = document["tiles"]
    run = Path(folder) / "tiles" / tile["id"]
    meta = json.loads((run / "FIELD.json").read_bytes())
    checkpoint = run / "field/CHECKPOINT.json"
    if meta["status"] != "FIELD_READY" or not meta["solver"]["local_solves_converged"]:
        raise ValueError("The coarse solve did not converge. Check the tile log.")
    if (
        file_sha(checkpoint) != meta["checkpoint_sha256"]
        or meta["geometry"]["shape_zyx"] != document["grid"]["shape_zyx"]
        or json.loads((run / "CALIBRATION.json").read_bytes()) != meta["calibration"]
    ):
        raise ValueError("The coarse checkpoint or calibration changed. Check the run folder.")
    manifest = json.loads(checkpoint.read_bytes())
    identity = manifest["identity"]["source_identity"]
    if identity["geometry"] != meta["geometry"] or identity["calibration"] != meta["calibration"]:
        raise ValueError("The coarse checkpoint does not match the field metadata.")
    if len(manifest["chunks"]) != 1:
        raise ValueError("The coarse field must contain one global block.")
    for record in manifest["chunks"].values():
        name = record["path"]
        if Path(name).name != name or file_sha(run / "field" / name) != record["sha256"]:
            raise ValueError("The coarse field data changed. Check the run folder.")
        with np.load(run / "field" / name, allow_pickle=False) as payload:
            if not payload["observed"].any():
                raise ValueError(
                    "No observed coarse nodes. Reduce COARSE_FACTOR or change the ROI."
                )
    return run, meta
