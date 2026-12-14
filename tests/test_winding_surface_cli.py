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

    torch.manual_seed(7)
    model = AtlasWindingModel(
        embed_dim=8,
        trainable_blocks=0,
        grad_checkpointing=False,
        pretrained=False,
        token_refine_dilations=(),
        half_res_winding_heads=False,
    )
    wrapped_sd = {f"_orig_mod.winding.{k}": v for k, v in model.state_dict().items()}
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

    del model, wrapped_sd, first_param_tensor
    encoder = models.WindingSurfaceEncoder(path=ckpt_path, device="cpu", offline=True)
    loaded_param = dict(encoder.model.named_parameters())[first_param_name]
    assert torch.allclose(loaded_param, ema_tensor)

    ct = (np.arange(10 * 12 * 14, dtype=np.uint8).reshape(10, 12, 14) * 3) % 251
    pred = encoder.predict(ct)
    batch = encoder.predict_batch([ct, ct[::-1].copy()])
    for item, single in zip(batch, [pred, encoder.predict(ct[::-1].copy())]):
        for name in single:
            np.testing.assert_allclose(item[name], single[name], atol=2e-4, rtol=2e-4)
    assert pred["surface_prob"].shape == (10, 12, 14)
    assert pred["phase"].shape == (10, 12, 14)
    assert pred["normal_xyz"].shape == (10, 12, 14, 3)
    assert pred["embedding"].shape == (10, 12, 14, 8)
    for arr in pred.values():
        assert np.isfinite(arr).all()
    assert 0.0 <= float(pred["surface_prob"].min()) <= float(pred["surface_prob"].max()) <= 1.0
    np.testing.assert_allclose(np.linalg.norm(pred["normal_xyz"], axis=-1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(pred["embedding"], axis=-1), 1.0, atol=1e-5)

    del encoder, loaded_param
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


def test_winding_tile_store_bounded_lru_and_streaming_equivalence(tmp_path, monkeypatch):
    from winding_field import scroll

    spacing = (8.0, 8.0, 8.0)
    shape = (8, 16, 20)
    z, y, x = np.indices(shape, dtype=np.uint8)
    ct = np.broadcast_to(x, shape).astype(np.uint8)
    source = write_ct(tmp_path / "ct.zarr", ct, spacing=spacing, chunk=16)

    volume = Volume(str(source))
    frame = hashlib.sha256(
        json.dumps(volume.identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    geom = dict(
        frame=frame,
        voxel_um=8.0,
        origin_xyz=[0.0, 0.0, 0.0],
        spacing_xyz=list(spacing),
        shape_zyx=list(shape),
        roi_lo_zyx=[0, 0, 0],
        stride=1,
        sheet_step=1.0,
    )
    tiles_dir = tmp_path / "tiles"
    entries = []
    for idx, x0 in enumerate((0, 4, 8, 12)):
        sub_shape = (8, 16, 8)
        arrs = _synthetic_tile_fields(
            sub_shape, x_offset=x0, spacing=8.0, flip_sign=(idx in (1, 3))
        )
        arrs["embedding"] = arrs["embedding"].astype(np.float16)
        entries.append(
            _write_npz_manifest_tile(
                tiles_dir / f"t_{idx}.npz",
                f"t_{idx}",
                origin_xyz=[x0 * 8.0, 0.0, 0.0],
                spacing_xyz=spacing,
                arrays=arrs,
            )
        )
    manifest_path = tiles_dir / "winding_tiles.json"
    atomic_json(
        manifest_path,
        dict(
            schema="winding-tiles-v1",
            frame=frame,
            voxel_um=8.0,
            spacing_xyz=list(spacing),
            tiles=entries,
        ),
    )

    dense_signs, _dense_audit = winding_surface._synchronize_store(entries, large_threshold=100)
    sparse_signs, _sparse_audit = winding_surface._synchronize_store(entries, large_threshold=1)
    assert np.array_equal(dense_signs, sparse_signs)

    sample_full = winding_surface._load_tile_arrays(entries[0], include_embedding=True)
    sample_no_emb = winding_surface._load_tile_arrays(entries[0], include_embedding=False)
    assert sample_full.embedding is not None
    assert sample_no_emb.embedding is None

    single_bytes = winding_surface._tile_nbytes(sample_full)
    store = winding_surface.WindingTileStore(
        entries, dense_signs, {}, max_bytes=int(1.6 * single_bytes)
    )
    for i in range(4):
        tile = store.get_tile(i, include_embedding=False, oriented=False)
        assert tile.embedding is None
    for _pass in range(2):
        for i in range(4):
            tile = store.get_tile(i, include_embedding=True, oriented=True)
            assert tile.embedding is not None
    stats = store.stats
    assert stats["evictions"] > 0
    assert stats["peak_bytes"] <= store.max_bytes

    small_hits = store.query_box([0.0, 0.0, 0.0], [35.0, 20.0, 20.0])
    big_hits = store.query_box([-1e6, -1e6, -1e6], [1e6, 1e6, 1e6])
    assert small_hits == [0, 1]
    assert big_hits == [0, 1, 2, 3]

    idx_view = winding_surface.SyncedTileIndex(store)
    assert len(idx_view) == 4
    assert idx_view[-1].tile_id == "t_3"
    assert [t.tile_id for t in idx_view.query_points(np.array([[35.0, 5.0, 5.0]]))] == [
        "t_0",
        "t_1",
    ]

    run_dense = tmp_path / "run_dense"
    run_sparse = tmp_path / "run_sparse"
    run_dense.mkdir()
    run_sparse.mkdir()
    cfg = dict(winding_tiles=str(manifest_path), phase_pair_weight=1.0, embedding_pair_weight=0.5)
    winding_surface.prepare(volume, run_dense, cfg, geom)
    monkeypatch.setattr(winding_surface, "_LARGE_Z2_THRESHOLD", 1)
    winding_surface._STORE_CACHE.clear()
    winding_surface.prepare(volume, run_sparse, cfg, geom)
    try:
        obs_d = winding_surface.read_observations(run_dense, geom, [0, 0, 0], list(shape))
        obs_s = winding_surface.read_observations(run_sparse, geom, [0, 0, 0], list(shape))
        np.testing.assert_allclose(obs_d["normals"], obs_s["normals"], atol=1e-6)
        st_d, ad_d = winding_surface.model_constraints(run_dense, geom, cfg)
        st_s, ad_s = winding_surface.model_constraints(run_sparse, geom, cfg)
        assert st_d is not None and st_s is not None
        assert ad_d["stencil_digest"] == ad_s["stencil_digest"]

        poly = np.array(
            [
                [10.0, 10.0, 10.0],
                [20.0, 10.0, 10.0],
                [50.0, 10.0, 10.0],
                [60.0, 10.0, 10.0],
            ],
            dtype=np.float64,
        )
        views = winding_surface.synced_tile_views(run_dense)
        full_tiles = [
            views.store.get_tile(i, include_embedding=True, oriented=True)
            for i in range(len(views))
        ]
        pieces_lazy, cuts_lazy = winding_surface.split_polyline_on_winding_jumps(poly, views)
        pieces_full, cuts_full = winding_surface.split_polyline_on_winding_jumps(poly, full_tiles)
        assert cuts_lazy == cuts_full
        assert len(pieces_lazy) == len(pieces_full)
        for p_l, p_f in zip(pieces_lazy, pieces_full):
            np.testing.assert_allclose(p_l, p_f)
        assert scroll
    finally:
        winding_surface._STORE_CACHE.clear()
        volume.close()


@pytest.mark.parametrize("local", [False, True])
def test_scroll_winding_surface_plan_tiles_sign_sync_merge_and_spiral(tmp_path, local, monkeypatch):
    import sqlite3
    from avf_spline_generator.afv import export_afv
    from field_store import BlockStore

    from winding_field import scroll
    from winding_field.field import open_field

    shape = (8, 16, 128)
    spacing = (9.6, 9.6, 9.6)
    _, _, gx = np.indices(shape, dtype=np.uint8)
    ct = gx.astype(np.uint8)
    source = write_ct(tmp_path / "scroll.zarr", ct, spacing=spacing, chunk=64)

    afv_path = tmp_path / "fibres.afv"
    fibres = []
    for x_k in (16.0, 32.0, 48.0, 80.0, 96.0, 112.0):
        pts = np.array([[x_k, 8.0, 1.5], [x_k, 8.0, 3.5], [x_k, 8.0, 5.5]], dtype=np.float64)
        fibres.append((2, (pts - 0.5) / 2.0))
    export_afv(
        fibres,
        afv_path,
        voxel_um=9.6,
        origin_xyz=[0.0, 0.0, 0.0],
        volume_shape=shape,
    )
    conn = sqlite3.connect(str(afv_path))
    try:
        conn.execute("DELETE FROM metadata WHERE key='frame'")
        conn.commit()
    finally:
        conn.close()
    geom_path = tmp_path / "fibres_geometry.json"
    geom_path.write_text(
        json.dumps(
            dict(
                source=str(source),
                origin_xyz_um=[0.0, 0.0, 0.0],
                spacing_xyz_um=list(spacing),
            )
        )
    )

    ckpt_path = tmp_path / "ws_ckpt.pt"
    ckpt_path.write_bytes(b"scroll-ws-checkpoint")
    ckpt_sha = file_sha(ckpt_path)

    wrapper = tmp_path / "ws_cli_wrapper.py"
    wrapper.write_text(
        "\n".join(
            [
                "import sys",
                "import numpy as np",
                "from winding_field import cli, models, winding_surface",
                f"models.WINDING_SURFACE_MODEL_SHA = {ckpt_sha!r}",
                "class StubScrollEncoder:",
                "    def __init__(self, path=None, device='cpu', offline=False):",
                "        pass",
                "    def predict(self, ct_tile):",
                "        x0 = int(ct_tile[0, 0, 0])",
                "        z, y, x = np.indices(ct_tile.shape, dtype=np.float64)",
                "        dx = (x + x0) - 64.0",
                "        dy = y - 8.0",
                "        r = np.hypot(dx, dy)",
                "        phi = r / 4.0",
                "        prob = (0.15 + 0.80 * (0.5 + 0.5 * np.cos(2.0 * np.pi * phi))).astype(np.float32)",
                "        inv = 1.0 / np.maximum(r, 1e-6)",
                "        nxyz = np.zeros((*ct_tile.shape, 3), dtype=np.float32)",
                "        nxyz[..., 0] = np.where(r > 1e-6, dx * inv, 1.0)",
                "        nxyz[..., 1] = np.where(r > 1e-6, dy * inv, 0.0)",
                "        emb = np.zeros((*ct_tile.shape, 8), dtype=np.float32)",
                "        widx = np.mod(np.rint(phi).astype(np.int64), 8)",
                "        zi, yi, xi = np.indices(ct_tile.shape)",
                "        emb[zi, yi, xi, widx] = 1.0",
                "        return dict(surface_prob=prob, normal_xyz=nxyz, phase=phi.astype(np.float32), embedding=emb)",
                "winding_surface.WindingSurfaceEncoder = StubScrollEncoder",
                "if __name__ == '__main__':",
                "    raise SystemExit(cli.main(sys.argv[1:]))",
            ]
        )
    )

    plan_dir = tmp_path / "plan"
    plan_args = scroll._parser().parse_args(
        [
            "plan",
            "--surface-model",
            "winding-surface",
            "--source",
            str(source),
            "--voxel-um",
            "9.6",
            "--level",
            "0",
            "--field-spacing-um",
            "9.6",
            "--tile-nodes",
            "64",
            "--overlap-nodes",
            "16",
            "--fibres",
            str(afv_path),
            "--fibres-geometry",
            str(geom_path),
            "--winding-model-path",
            str(ckpt_path),
            "--winding-tile-size",
            "32",
            "--winding-tile-stride",
            "16",
            "--sweeps",
            "1",
            "--device",
            "cpu",
            "--threads",
            "1",
            "--run-arg=--reserve-gib",
            "--run-arg=0",
            "--run-arg=--maxiter",
            "--run-arg=300",
            "--output",
            str(plan_dir),
        ]
    )
    plan_res = scroll.plan(plan_args)
    assert plan_res["status"] == "PLANNED"
    assert plan_res["supported_tiles"] == 2
    plan_doc = json.loads((plan_dir / "TILES.json").read_text())
    assert plan_doc["surface_model"] == "winding-surface"
    assert plan_doc["coarse"] is None
    assert "--fibres-geometry" in plan_doc["run_args"]
    assert "--field-prior" not in plan_doc["run_args"]

    tiles_res = scroll.run_tiles(
        scroll._parser().parse_args(
            [
                "tiles",
                str(plan_dir),
                "--gpus",
                "",
                "--jobs",
                "1",
                "--cleanup-surface-cache",
                *(["--surface-scratch", str(tmp_path / "scratch")] if local else []),
                "--executable",
                sys.executable,
                str(wrapper),
            ]
        )
    )
    assert tiles_res["status"] == "TILES_DONE"
    for tid in ("000-000-000", "000-000-001"):
        cache_dir = plan_dir / "tiles" / tid / "winding-surface-source" / "tiles"
        assert list(cache_dir.glob("*.npz")) == []
        assert (plan_dir / "tiles" / tid / "FIELD.json").is_file()

    merged_dir = tmp_path / "merged"
    merge_res = scroll.merge(
        scroll._parser().parse_args(
            [
                "merge",
                str(plan_dir),
                "--workers",
                "1",
                "--join",
                "overlap",
                "--output",
                str(merged_dir),
            ]
        )
    )
    assert merge_res["status"] == "MERGED"
    field_meta = json.loads((merged_dir / "FIELD.json").read_text())
    assert field_meta["status"] == "FIELD_READY"
    sign_sync = field_meta["join"]["sign_sync"]
    assert sign_sync["tiles"] == 2
    assert sign_sync["flipped_tiles"] == 1
    assert sign_sync["frustrated_pairs"] == 0
    assert sign_sync["anchor_source"] == "radial_flux"
    assert field_meta["worst_seam_p95_abs_dW"] < 0.8

    with open_field(merged_dir) as fsrc:
        vals, obs = fsrc.read([0, 0, 0], list(fsrc.shape))
        assert obs.mean() > 0.5
        assert np.isfinite(vals).all()
        assert vals[4, 8, 120] > vals[4, 8, 70]
        assert vals[4, 8, 8] > vals[4, 8, 58]

    if local:
        import runpy
        from winding_field import models, winding_surface

        # Use the same synthetic encoder as the two legacy subprocesses.
        monkeypatch.setattr(models, "WINDING_SURFACE_MODEL_SHA", ckpt_sha)
        monkeypatch.setattr(winding_surface, "WindingSurfaceEncoder", None)
        stub = runpy.run_path(str(wrapper))["StubScrollEncoder"]
        calls = []

        class Counted(stub):
            def __init__(self, **kw):
                calls.append("encoder")

        monkeypatch.setattr(winding_surface, "WindingSurfaceEncoder", Counted)
        indexed = tmp_path / "indexed"
        plan_args.output = str(indexed)
        plan_args.index_fibres = True
        scroll.plan(plan_args)
        assert not (indexed / "fibres").exists()
        assert (indexed / "FIBRES.i64").is_file()
        options = scroll._parser().parse_args(
            [
                "tiles",
                str(indexed),
                "--cleanup-surface-cache",
                "--surface-scratch",
                str(tmp_path / "scratch"),
            ]
        )
        from winding_field import indexed_runner

        # An interrupted upload keeps the verified local field for the retry.
        with monkeypatch.context() as patch:
            original_publish = indexed_runner.publish

            def disconnect(run, dest):
                if dest.name == "000-000-001":
                    raise OSError("Drive disconnected")
                original_publish(run, dest)

            patch.setattr(indexed_runner, "publish", disconnect)
            with pytest.raises(OSError, match="Drive disconnected"):
                scroll.run_tiles(options)
        local_root = Path(json.loads((indexed / "LOCAL_SURFACE.json").read_text())["root"])
        assert (local_root / "tiles/000-000-001/FIELD.json").is_file()
        assert not (indexed / "tiles/000-000-001").exists()
        assert scroll.run_tiles(options)["DONE"] == 2
        assert scroll.run_tiles(options)["DONE"] == 2
        assert calls == ["encoder"]
        for tid in ("000-000-000", "000-000-001"):
            np.testing.assert_array_equal(
                np.load(indexed / "tiles" / tid / "phase.npy"),
                np.load(plan_dir / "tiles" / tid / "phase.npy"),
            )
        merged = tmp_path / "indexed-merged"
        scroll.merge(
            scroll._parser().parse_args(
                [
                    "merge",
                    str(indexed),
                    "--workers",
                    "1",
                    "--join",
                    "overlap",
                    "--output",
                    str(merged),
                ]
            )
        )
        with open_field(merged) as result:
            actual, mask = result.read([0, 0, 0], list(result.shape))
            np.testing.assert_array_equal(obs, mask)
            np.testing.assert_array_equal(vals, actual)

    # Verify --coarse anchoring overrides radial flux orientation cleanly.
    coarse_dir = tmp_path / "coarse_inward"
    coarse_geom = dict(field_meta["geometry"])
    coarse_dir.mkdir()
    _, cy, cx = np.indices(shape, dtype=np.float64)
    inward_w = -np.hypot(cx - 64.0, cy - 8.0) / 4.0
    with BlockStore(coarse_dir / "field", list(shape), 64, dict(geometry=coarse_geom)) as store:
        for key in np.ndindex(*[(n - 1) // 64 + 1 for n in shape]):
            lo = np.asarray(key) * 64
            hi = np.minimum(lo + 64, shape)
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            store.commit(key, inward_w[sl].copy(), {}, observed=np.ones(tuple(hi - lo), bool))
    coarse_sha = file_sha(coarse_dir / "field" / "CHECKPOINT.json")
    atomic_json(coarse_dir / "FIELD.json", dict(geometry=coarse_geom, checkpoint_sha256=coarse_sha))
    supported_tiles = [t for t in plan_doc["tiles"] if t["supported"]]
    coarse_corr, coarse_join = scroll.join_tiles(
        plan_dir,
        supported_tiles,
        plan_doc["grid"],
        1,
        allow_sign_flip=True,
        coarse_dir=str(coarse_dir),
    )
    csync = coarse_join["sign_sync"]
    assert csync["anchor_source"] == "coarse"
    assert csync["component_details"][0]["anchor"] == "coarse"
    for tid in ("000-000-000", "000-000-001"):
        assert coarse_corr[tid]["affine"]["sign"] == -sign_sync["signs"][tid]


def test_colab_notebook_structure_and_syntax():
    import ast

    nb_path = (
        Path(__file__).resolve().parents[1] / "notebooks" / "scroll_winding_surface_to_spiral.ipynb"
    )
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 25
    header = "".join(nb["cells"][0]["source"])
    assert header.startswith("# Winding Field · CT to flattened meshes")
    assert all(stage in header for stage in ("1–3", "4–6", "7–8", "**9**"))
    assert "https://" not in header and "Default" not in header
    readme = (nb_path.parents[1] / "README.md").read_text()
    assert f"notebooks/{nb_path.name}" in readme

    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(md_cells) == 13
    assert len(code_cells) == 12

    md_source = "\n".join("".join(c["source"]) for c in md_cells)
    for stage in range(1, 10):
        assert f"Stage {stage}" in md_source

    joined = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert idx > 0 and nb["cells"][idx - 1]["cell_type"] == "markdown"
        instructions = "".join(nb["cells"][idx - 1]["source"]).strip()
        if cell["id"] == "run-check":
            assert instructions.startswith("### Check settings")
        sections = instructions.split("\n\n")[1:]
        labels = ("**Task** · ", "**Check** · ", "**Output** · ")
        assert len(sections) == len(labels), cell["id"]
        for section, label in zip(sections, labels):
            assert section.startswith(label) and section[len(label) :].strip(), cell["id"]
        code = "".join(cell["source"])
        for line in code.splitlines():
            assert not line.lstrip().startswith(("!", "%"))
        ast.parse(code)
        joined.append(code)

    full_source = "\n".join(joined)
    expected_scrolls = (
        "PHerc0125",
        "PHerc0175A",
        "PHerc0175B",
        "PHerc0191",
        "PHerc0211",
        "PHerc0257",
        "PHerc0268",
        "PHerc0358",
        "PHerc0483A",
        "PHerc0483B",
        "PHerc0490A",
        "PHerc0490B",
        "PHerc0800",
        "PHerc0813",
        "PHerc0826",
        "PHerc0846A",
        "PHerc0846B",
        "PHerc1203",
        "PHerc1218",
        "PHerc1545",
    )
    for scroll_id in expected_scrolls:
        assert scroll_id in full_source
    for token in (
        "winding-surface",
        "--surface-model",
        "--cleanup-surface-cache",
        "calibrate-spiral",
        "correct-field",
        "extract-spiral",
        "export-sheets",
        "resolve_source",
        "praveenperera/afv-v2-fibers",
    ):
        assert token in full_source
