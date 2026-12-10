"""End-to-end verification of winding_surface_model CLI inference, sync, AFV cuts, and reuse."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from ct_fixture import write_ct
from winding_field import cli, models, winding_surface
from winding_field.config import validate_config
from winding_field.io import Volume
from winding_field.util import atomic_json, file_sha


def _write_npz_manifest_tile(path: Path, tile_id: str, origin_xyz, spacing_xyz, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return dict(
        id=tile_id,
        path=str(path.resolve()),
        sha256=file_sha(path),
        origin_xyz=list(map(float, origin_xyz)),
        spacing_xyz=list(map(float, spacing_xyz)),
        shape_zyx=list(arrays["surface_prob"].shape),
    )


def _synthetic_tile_fields(shape_zyx, x_offset: int, spacing: float, *, flip_sign: bool = False):
    z, y, x = np.indices(shape_zyx, dtype=np.float64)
    xg = x + x_offset
    # Sheet frequency ~1 wrap every 4 voxels so multi-wrap span (<= 5 turns) covers the box cleanly.
    phi = (xg - 2.0) / 4.0
    surface_prob = (0.1 + 0.85 * (0.5 + 0.5 * np.cos(2.0 * np.pi * phi))).astype(np.float32)
    sign = -1.0 if flip_sign else 1.0
    normal_xyz = np.zeros((*shape_zyx, 3), dtype=np.float32)
    normal_xyz[..., 0] = sign
    phase = (sign * phi).astype(np.float32)
    emb = np.zeros((*shape_zyx, 8), dtype=np.float32)
    wrap_idx = np.mod(np.rint(phi).astype(np.int64), 8)
    z_i, y_i, x_i = np.indices(shape_zyx)
    emb[z_i, y_i, x_i, wrap_idx] = 1.0
    feather = winding_surface.tile_feather_weights(shape_zyx)
    return dict(
        surface_prob=surface_prob,
        normal_xyz=normal_xyz,
        phase=phase,
        embedding=emb,
        feather=feather,
    )


def test_vendored_winding_surface_provenance_and_encoder(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    prov = json.loads((repo_root / "provenance/winding-surface.json").read_bytes())
    vendor_root = repo_root / "src/winding_field/_vendor"
    for rel_path, expected_sha in prov["source_sha256"].items():
        vendored = vendor_root / rel_path
        assert vendored.is_file(), f"missing vendored file {rel_path}"
        assert hashlib.sha256(vendored.read_bytes()).hexdigest() == expected_sha
    assert (repo_root / "licenses/dinovol-Apache-2.0.txt").is_file()
    assert (repo_root / "licenses/dinovol-DINOv3-LICENSE.txt").is_file()

    from winding_field._vendor.vesuvius.neural_tracing.winding_models.atlas_winding.model import (
        AtlasWindingModel,
    )

    model = AtlasWindingModel(
        embed_dim=8,
        trainable_blocks=0,
        grad_checkpointing=False,
        pretrained=False,
        token_refine_dilations=(),
        half_res_winding_heads=False,
    )
    wrapped_sd = {f"_orig_mod.winding.{k}": v.clone() for k, v in model.state_dict().items()}
    wrapped_sd["_orig_mod.mesh_decoder.unused_bias"] = torch.zeros(4)
    first_param_name, first_param_tensor = next(model.named_parameters())
    ema_tensor = torch.full_like(first_param_tensor, 0.125)
    ckpt_path = tmp_path / "synthetic_winding_ckpt.pt"
    torch.save(
        dict(
            args=dict(embed_dim=8),
            cfg=dict(half_res_winding_heads=False, token_refine_dilations=()),
            model=wrapped_sd,
            ema={f"_orig_mod.winding.{first_param_name}": ema_tensor},
        ),
        ckpt_path,
    )
    monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", file_sha(ckpt_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    encoder = models.WindingSurfaceEncoder(path=ckpt_path, device="cpu", offline=True)
    loaded_param = dict(encoder.model.named_parameters())[first_param_name]
    assert torch.allclose(loaded_param, ema_tensor)

    ct = (np.arange(10 * 12 * 14, dtype=np.uint8).reshape(10, 12, 14) * 3) % 251
    pred = encoder.predict(ct)
    assert pred["surface_prob"].shape == (10, 12, 14)
    assert pred["phase"].shape == (10, 12, 14)
    assert pred["normal_xyz"].shape == (10, 12, 14, 3)
    assert pred["embedding"].shape == (10, 12, 14, 8)
    for arr in pred.values():
        assert np.isfinite(arr).all()
    assert 0.0 <= float(pred["surface_prob"].min()) <= float(pred["surface_prob"].max()) <= 1.0
    np.testing.assert_allclose(np.linalg.norm(pred["normal_xyz"], axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(pred["embedding"], axis=-1), 1.0, atol=1e-5)

    isolated_check = "\n".join(
        [
            "import sys",
            "class _BlockTimmTorchvision:",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname == 'torchvision' or fullname.startswith('torchvision.') or fullname == 'timm' or fullname.startswith('timm.'):",
            "            raise RuntimeError('operator torchvision::nms does not exist')",
            "sys.meta_path.insert(0, _BlockTimmTorchvision())",
            "import torch",
            "from winding_field._vendor.dinovol_2.model._timm_layers import DropPath, GluMlp, Mlp, SwiGLU, trunc_normal_, use_fused_attn",
            "from winding_field._vendor.vesuvius.neural_tracing.winding_models.atlas_winding.model import AtlasWindingModel",
            "assert 'torchvision' not in sys.modules and 'timm' not in sys.modules",
            "_ = use_fused_attn()",
            "trunc_normal_(torch.empty(2, 2))",
            "x = torch.randn(2, 8)",
            "assert SwiGLU(8, 16)(x).shape == (2, 8)",
            "assert GluMlp(8, 16, gate_last=False)(x).shape == (2, 8)",
            "assert Mlp(8, 16)(x).shape == (2, 8)",
            "assert DropPath(0.0)(x).shape == (2, 8)",
            "m = AtlasWindingModel(embed_dim=8, trainable_blocks=0, grad_checkpointing=False, pretrained=False, token_refine_dilations=(), half_res_winding_heads=False).eval()",
            "out = m.forward_with_features(torch.zeros(1, 1, 16, 16, 16), allow_grad=False)",
            "assert set(out) >= {'band', 'normal', 'phase', 'embedding'}",
            "assert 'torchvision' not in sys.modules and 'timm' not in sys.modules",
        ]
    )
    subprocess.run([sys.executable, "-c", isolated_check], check=True)


def test_winding_surface_single_command_e2e_and_resume(tmp_path, monkeypatch, capsys):
    shape = (20, 20, 24)
    z, y, x = np.indices(shape, dtype=np.uint8)
    # Encode X index inside CT voxel intensity % 256 so the stub derives true world X per tile.
    ct = np.broadcast_to(x, shape).astype(np.uint8)
    source = write_ct(tmp_path / "ct.zarr", ct, spacing=(9.6, 9.6, 9.6), chunk=16)

    ckpt_path = tmp_path / "winding_ckpt.pt"
    ckpt_path.write_bytes(b"synthetic-winding-surface-checkpoint")
    monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", file_sha(ckpt_path))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    calls = 0

    class StubEncoder:
        def __init__(self, path=None, device="cpu", offline=False):
            assert Path(path) == ckpt_path.resolve()

        def predict(self, ct_tile):
            nonlocal calls
            x_offset = int(ct_tile[0, 0, 0])
            flip_sign = (calls % 2) == 1
            calls += 1
            fields = _synthetic_tile_fields(
                ct_tile.shape, x_offset=x_offset, spacing=9.6, flip_sign=flip_sign
            )
            return {k: fields[k] for k in ("surface_prob", "normal_xyz", "phase", "embedding")}

    monkeypatch.setattr(winding_surface, "WindingSurfaceEncoder", StubEncoder)

    out = tmp_path / "run"
    code = cli.main(
        [
            "run",
            "--source",
            str(source),
            "--output",
            str(out),
            "--cache",
            str(tmp_path / "cache"),
            "--reserve-gib",
            "0",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--prediction",
            "winding-surface",
            "--winding-model-path",
            str(ckpt_path),
            "--winding-tile-size",
            "16",
            "--winding-tile-stride",
            "8",
            "--chunk",
            "16",
            "--field-chunk",
            "16",
            "--sweeps",
            "2",
            "--maxiter",
            "200",
            "--surface-output",
            "atlas",
            "--flattening-method",
            "default",
            "--no-previews",
            "--seed-stride",
            "4",
            "--chart-faces",
            "1024",
        ]
    )
    capsys.readouterr()
    assert code == 0

    run_state = json.loads((out / "RUN.json").read_bytes())
    assert run_state["status"] == "COMPLETE"
    assert run_state["plan"]["surface_method"] == "winding-surface"

    ws_receipt = json.loads((out / "WINDING_SURFACE.json").read_bytes())
    assert ws_receipt["mode"] == "inferred"
    # Overlapping 16x16x16 tiles at stride 8 on (20,20,24) cover 2x2x2 = 8 tiles alternating Z2 sign.
    assert len(ws_receipt["signs"]) == 8
    assert ws_receipt["signs"][0] == -ws_receipt["signs"][1]
    assert set(ws_receipt["signs"]) == {-1, 1}

    fibres_receipt = json.loads((out / "FIBRES.json").read_bytes())
    assert fibres_receipt["method"] == "winding-surface"
    assert fibres_receipt["count"] == 0

    field_receipt = json.loads((out / "FIELD.json").read_bytes())
    assert field_receipt["status"] == "FIELD_READY"
    assert field_receipt["orientation"]["rule"] == "tile-sync-v1"
    assert field_receipt["winding_model_constraints"]["phase_pairs"] > 0

    meshes_receipt = json.loads((out / "MESHES.json").read_bytes())
    assert meshes_receipt["status"] == "MESH_READY"
    assert meshes_receipt["level_selection"] == "winding-surface band circular phase"
    assert json.loads((out / "FLAT.json").read_bytes())["status"] == "FLAT_READY"

    assert cli.main(["resume", str(out)]) == 0
    capsys.readouterr()


def test_external_winding_tiles_afv_cuts_two_level_schwarz_and_reuse(tmp_path, monkeypatch, capsys):
    from avf_spline_generator.afv import export_afv

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    shape = (16, 16, 20)
    spacing = (9.6, 9.6, 9.6)
    ct = np.full(shape, 120, dtype=np.uint8)
    source = write_ct(tmp_path / "ct.zarr", ct, spacing=spacing, chunk=16)

    volume = Volume(str(source))
    frame = hashlib.sha256(
        json.dumps(volume.identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    volume.close()

    tiles_dir = tmp_path / "ext_tiles"
    tile_entries = []
    # Two overlapping tiles across X, with tile 1 sign-flipped.
    for idx, x0 in enumerate((0, 8)):
        sub_shape = (16, 16, 12)
        fields = _synthetic_tile_fields(sub_shape, x_offset=x0, spacing=9.6, flip_sign=(idx == 1))
        # Use sharp orthogonal embeddings across phi >= 1.5 vs phi < 1.5 to verify AFV cut triggers.
        phi = (np.indices(sub_shape, dtype=np.float64)[2] + x0 - 2.0) / 4.0
        emb = np.zeros((*sub_shape, 8), dtype=np.float32)
        emb[..., 0] = np.where(phi < 1.5, 1.0, 0.0)
        emb[..., 1] = np.where(phi >= 1.5, 1.0, 0.0)
        fields["embedding"] = emb
        tile_entries.append(
            _write_npz_manifest_tile(
                tiles_dir / f"tile_{idx}.npz",
                f"tile_{idx}",
                origin_xyz=[x0 * 9.6, 0.0, 0.0],
                spacing_xyz=spacing,
                arrays=fields,
            )
        )

    manifest_path = tiles_dir / "winding_tiles.json"
    atomic_json(
        manifest_path,
        dict(
            schema="winding-tiles-v1",
            frame=frame,
            voxel_um=9.6,
            spacing_xyz=list(spacing),
            tiles=tile_entries,
        ),
    )

    # One AFV polyline along the sheet at x=2.0 that spuriously jumps across 2 wraps to x=10.0.
    jumped_pts = np.array(
        [
            [2.0, 4.0, 8.0],
            [2.0, 6.0, 8.0],
            [2.0, 8.0, 8.0],
            [10.0, 8.0, 8.0],
            [10.0, 10.0, 8.0],
            [10.0, 12.0, 8.0],
        ],
        dtype=np.float64,
    )
    afv_path = tmp_path / "jumped.afv"
    export_afv(
        [(1, (jumped_pts - 0.5) / 2.0)],
        afv_path,
        voxel_um=9.6,
        origin_xyz=[0.0, 0.0, 0.0],
        volume_shape=shape,
    )

    donor_dir = tmp_path / "donor"
    common_args = [
        "--source",
        str(source),
        "--cache",
        str(tmp_path / "cache"),
        "--reserve-gib",
        "0",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--prediction",
        "winding-surface",
        "--winding-tiles",
        str(manifest_path),
        "--fibres",
        str(afv_path),
        "--fibres-source",
        str(source),
        "--fibres-origin-xyz-um",
        "0",
        "0",
        "0",
        "--fibres-spacing-xyz-um",
        "9.6",
        "9.6",
        "9.6",
        "--chunk",
        "8",
        "--field-chunk",
        "8",
        "--field-halo",
        "2",
        "--field-coarse-factor",
        "2",
        "--field-kernel",
        "eager",
        "--sweeps",
        "2",
        "--maxiter",
        "200",
        "--until",
        "field",
    ]
    assert cli.main(["run", *common_args, "--output", str(donor_dir)]) == 0
    capsys.readouterr()

    donor_fibres = json.loads((donor_dir / "FIBRES.json").read_bytes())
    assert donor_fibres["method"] == "external-afv"
    assert donor_fibres["afv_cut_audit"]["cuts_inserted"] >= 1
    assert (donor_dir / "fibres/AFV_CUTS.json").is_file()
    donor_field = json.loads((donor_dir / "FIELD.json").read_bytes())
    assert donor_field["status"] == "FIELD_READY"
    assert donor_field["solver"]["coarse"]["factor"] == 2
    assert donor_field["winding_model_constraints"]["phase_pairs"] > 0

    reused_dir = tmp_path / "reused"
    donor_sha = file_sha(donor_dir / "RUN.json")
    assert (
        cli.main(
            [
                "run",
                *common_args,
                "--output",
                str(reused_dir),
                "--reuse-from",
                str(donor_dir),
                "--reuse-from-sha256",
                donor_sha,
                "--phase-pair-weight",
                "2.0",
            ]
        )
        == 0
    )
    capsys.readouterr()
    reused_run = json.loads((reused_dir / "RUN.json").read_bytes())
    assert reused_run["stages"]["prepare"]["mode"] == "reused"
    assert reused_run["stages"]["fibres"]["mode"] == "reused"
    reused_field = json.loads((reused_dir / "FIELD.json").read_bytes())
    assert reused_field["winding_model_constraints"]["phase_pair_weight"] == 2.0

    # Changing prepare/fibres cut thresholds under --reuse-from must be refused.
    assert (
        cli.main(
            [
                "run",
                *common_args,
                "--output",
                str(tmp_path / "reused-bad"),
                "--reuse-from",
                str(donor_dir),
                "--reuse-from-sha256",
                donor_sha,
                "--afv-cut-phase-turns",
                "0.9",
            ]
        )
        == 1
    )
    capsys.readouterr()


def test_doctor_plan_and_winding_surface_validation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    legacy_preflight = cli.dependency_preflight(dict(prediction="qual-v2"))
    assert set(legacy_preflight["checks"]) == {
        "lasagna_runtime",
        "lasagna_checkpoint",
        "fibre_checkpoint",
    }

    ckpt = tmp_path / "ws.pt"
    ckpt.write_bytes(b"pinned-ws")
    monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", file_sha(ckpt))
    ws_preflight = cli.dependency_preflight(
        dict(prediction="winding-surface", winding_model_path=str(ckpt))
    )
    assert ws_preflight["ready"] is True
    assert set(ws_preflight["checks"]) == {
        "lasagna_runtime",
        "lasagna_checkpoint",
        "fibre_checkpoint",
        "winding_surface_checkpoint",
    }
    assert ws_preflight["checks"]["lasagna_runtime"]["status"] == "NOT_REQUIRED"
    assert ws_preflight["checks"]["lasagna_checkpoint"]["status"] == "NOT_REQUIRED"
    assert ws_preflight["checks"]["fibre_checkpoint"]["status"] == "NOT_REQUIRED"
    assert ws_preflight["checks"]["winding_surface_checkpoint"]["status"] == "READY"

    source = write_ct(
        tmp_path / "ct.zarr", np.full((16, 16, 16), 80, dtype=np.uint8), spacing=(9.6, 9.6, 9.6)
    )
    not_created = tmp_path / "plan-only"
    assert (
        cli.main(
            [
                "plan",
                "--source",
                str(source),
                "--output",
                str(not_created),
                "--cache",
                str(tmp_path / "cache"),
                "--prediction",
                "winding-surface",
            ]
        )
        == 0
    )
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["surface_method"] == "winding-surface"
    assert not not_created.exists()

    with pytest.raises(ValueError):
        validate_config(dict(prediction="winding-surface", lasagna_input="foo.json"))
    with pytest.raises(ValueError):
        validate_config(
            dict(
                prediction="winding-surface",
                winding_tiles="tiles.json",
                winding_tile_size=64,
            )
        )
    with pytest.raises(ValueError):
        validate_config(dict(prediction="winding-surface", max_phase_span_turns=7.0))
    with pytest.raises(ValueError):
        validate_config(dict(prediction="classical", field_orientation="tile-sync"))
    with pytest.raises(ValueError):
        validate_config(dict(surface_model="lasagna", phase_pair_weight=0.5))
