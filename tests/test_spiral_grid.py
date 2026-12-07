"""Whole-turn spiral extraction on an analytic field: geometry, seams, resume, parallel."""

import json
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from winding_field.spiral_grid import extract_spiral
from winding_field.util import file_sha

PITCH = 6.0  # world units between turns
STEP = 2.0  # raw field units per turn
UMB = [[31.7, 32.3, -1.0], [31.2, 32.9, 30.0]]


def centre(z):
    u = np.asarray(UMB)
    return np.interp(z, u[:, 2], u[:, 0]), np.interp(z, u[:, 2], u[:, 1])


def recipe(tmp_path, h=1, **extra):
    # Ring field W = STEP * r / PITCH about a tilted axis. The spiral turn k is then
    # the Archimedean spiral r = PITCH * (k + phase + h * theta / 2pi).
    z, y, x = np.indices((20, 64, 64)).astype(float)
    cx, cy = centre(z)
    values = STEP * np.hypot(x - cx, y - cy) / PITCH
    path = tmp_path / "field.npy"
    np.save(path, values)
    return dict(
        field=dict(kind="npy", path=str(path), sha256=file_sha(path)),
        geometry=dict(
            frame="test/world",
            voxel_um=4.0,
            sheet_step=STEP,
            origin_xyz=[0.0, 0.0, 0.0],
            spacing_xyz=[1.0, 1.0, 1.0],
            shape_zyx=[20, 64, 64],
        ),
        umbilicus=UMB,
        h=h,
        nth=256,
        slab=7,
        turns_per_job=2,
        min_area_mm2=0.0,
        **extra,
    )


def load(turn):
    xyz = np.stack([tifffile.imread(turn / f"{a}.tif") for a in "xyz"], -1).astype(float)
    return xyz, xyz[..., 0] >= 0, json.loads((turn / "meta.json").read_text())


@pytest.mark.parametrize("h", [1, -1])
def test_turns_follow_the_analytic_spiral(tmp_path, h):
    result = extract_spiral(recipe(tmp_path, h=h), [2, 4], tmp_path / "out")
    assert result["status"] == "SPIRAL_READY" and result["turns_written"] == 3
    assert result["seam_rows_interpolated"] == 0
    for k in (2, 3, 4):
        xyz, valid, meta = load(tmp_path / f"out/turns/turn_{k}")
        r0, r1 = meta["grid"]["rows"]
        assert (r0, r1) == (0, 20) and meta["level_s"] == k + 0.5
        # Every node away from the masked theta = 0 seam is filled, across slab boundaries.
        column_theta = (np.arange(256) + 0.5) * 2 * np.pi / 256
        assert valid[:, (column_theta > 0.7) & (column_theta < 2 * np.pi - 0.7)].all()
        assert meta["qc"]["empty_interior_rows"] == 0 and meta["qc"]["flipped_quad_share"] == 0
        rows, cols = np.nonzero(valid)
        p = xyz[rows, cols]
        np.testing.assert_allclose(p[:, 2], rows + r0, atol=1e-4)  # rows are field Z nodes
        theta = (cols + 0.5) * 2 * np.pi / 256
        cx, cy = centre(p[:, 2])
        np.testing.assert_allclose(
            np.mod(np.arctan2(p[:, 1] - cy, p[:, 0] - cx), 2 * np.pi), theta, atol=1e-3
        )
        expected = PITCH * (k + 0.5 + h * theta / (2 * np.pi))
        np.testing.assert_allclose(np.hypot(p[:, 0] - cx, p[:, 1] - cy), expected, atol=0.05)
    for turn in result["per_turn"]:
        # A single analytic sheet: hits on shared edges only, never far apart.
        assert turn["multi_hit"]["multi_hit_sep_gt80um"] == 0
    for pair in result["pairs"]:
        assert pair["crossing_share"] == 0
        np.testing.assert_allclose(pair["gap_um_p10_p50_p90"], [PITCH * 4.0] * 3, atol=0.5)


def test_resume_parallel_and_output_units_are_consistent(tmp_path):
    r = recipe(tmp_path, output_voxel_um=2.0)
    serial = extract_spiral(r, [1, 3], tmp_path / "serial", keep_pieces=True)
    parallel = extract_spiral(r, [1, 3], tmp_path / "parallel", workers=3)
    assert [t["files"] for t in serial["per_turn"]] == [t["files"] for t in parallel["per_turn"]]
    # A run interrupted after some jobs resumes to the same files.
    done = sorted((tmp_path / "serial/jobs").glob("*.json"))
    for marker in done[::2]:
        marker.unlink()
    (tmp_path / "serial/SPIRAL.json").unlink()
    resumed = extract_spiral(r, [1, 3], tmp_path / "serial", resume=True)
    assert [t["files"] for t in resumed["per_turn"]] == [t["files"] for t in serial["per_turn"]]
    # Resuming a finished run whose pieces were removed re-extracts them.
    again = extract_spiral(r, [1, 3], tmp_path / "serial", resume=True)
    assert [t["files"] for t in again["per_turn"]] == [t["files"] for t in serial["per_turn"]]
    # XYZ are written in output voxels: world (4 um) / output voxel (2 um) = 2.
    xyz, valid, meta = load(tmp_path / "serial/turns/turn_2")
    np.testing.assert_allclose(xyz[valid][:, 2] / 2, np.nonzero(valid)[0], atol=1e-4)
    assert meta["coordinate_units"] == "output voxels of 2.0 um"
    with pytest.raises(ValueError, match="identical spiral recipe"):
        extract_spiral(dict(r, phase=0.25), [1, 3], tmp_path / "serial", resume=True)
    with pytest.raises(FileExistsError):
        extract_spiral(r, [1, 3], tmp_path / "serial")


def test_cli_extract_spiral(tmp_path):
    r = recipe(tmp_path)
    for key in ("nth", "slab", "turns_per_job", "min_area_mm2"):
        r.pop(key)
    (tmp_path / "recipe.json").write_text(json.dumps(r))
    command = [sys.executable, "-m", "winding_field", "extract-spiral"]
    command += ["--config", str(tmp_path / "recipe.json"), "--turns", "2", "2"]
    command += ["--nth", "128", "--slab", "9", "--min-area-mm2", "0", "--phase", "0.25"]
    command += ["--output", str(tmp_path / "cli")]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    report = json.loads((tmp_path / "cli/SPIRAL.json").read_text())
    assert report["status"] == "SPIRAL_READY" and report["turns_written"] == 1
    _, valid, meta = load(tmp_path / "cli/turns/turn_2")
    assert valid.shape == (20, 128) and meta["level_s"] == 2.25
