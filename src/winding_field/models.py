"""Pinned public inference and verified checkpoint acquisition."""

from contextlib import nullcontext
import json
import math
from pathlib import Path
import os
import tempfile
from urllib.request import urlopen

import numpy as np
import torch

from .util import file_sha

MODEL_SHA = "2528a46e38844c06e591084f1dc1af9442ccb45a17aae9b2a68441e6028bbdd6"
MODEL_REV = "a9aaf89cc504206f4dda0f0398a4f3e263fee25f"
MODEL_FILE = "s1a_128_2_single_8x8_20260728_094259_best_25_9k.pt"
MODEL_URL = f"https://huggingface.co/scrollprize/lasagna-fiber/resolve/{MODEL_REV}/{MODEL_FILE}"
QUAL_MODEL_SHA = "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967"
QUAL_MODEL_REV = "2a8a26a70754a5d90aeca91f9ef8e7130e6e4f81"
QUAL_MODEL_URL = f"https://huggingface.co/Qualzz20/afv_fiber_9um_v2/resolve/{QUAL_MODEL_REV}/checkpoint_final.pth"
LASAGNA_MODEL_SHA = "4cc0c40a846b296769b9f7982470559078662a1a0b0e1f74ff41ed9341c0d600"
LASAGNA_MODEL_REV = "de45f01147adea9f4ad0f621b1ccd885a1f03760"
LASAGNA_MODEL_URL = (
    f"https://huggingface.co/scrollprize/lasagna/resolve/{LASAGNA_MODEL_REV}/model_current.pt"
)
WINDING_SURFACE_MODEL_SHA = "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9"
WINDING_SURFACE_MODEL_REV = "dcd02fe36a8dcc9bdda35c8b0b70106681e73992"
WINDING_SURFACE_MODEL_FILE = "atlas_joint_192_v4_step9000.pt"
WINDING_SURFACE_MODEL_URL = (
    f"https://huggingface.co/scrollprize/winding_surface_model/resolve/"
    f"{WINDING_SURFACE_MODEL_REV}/{WINDING_SURFACE_MODEL_FILE}"
)
CONV_WORKSPACE_BYTES = 256 << 20


def model_sha(prediction):
    return {
        "sd2": MODEL_SHA,
        "qual-v2": QUAL_MODEL_SHA,
        "lasagna": LASAGNA_MODEL_SHA,
        "winding-surface": WINDING_SURFACE_MODEL_SHA,
        "classical": None,
    }[prediction]


def verify_checkpoint(path, *, prediction="sd2"):
    if file_sha(path) != model_sha(prediction):
        raise ValueError("checkpoint SHA-256 mismatch; refusing to load")


def checkpoint(path=None, offline=False, *, prediction="sd2"):
    if prediction not in ("sd2", "qual-v2", "lasagna", "winding-surface"):
        raise ValueError("checkpoint requires sd2, qual-v2, lasagna or winding-surface")
    path = Path(path or f"~/.cache/winding-field/models/{prediction}.pt").expanduser()
    if not path.exists():
        if offline:
            raise FileNotFoundError(
                f"{prediction} model not cached; run winding-field models --prediction {prediction} first"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix="." + path.name + "-", suffix=".download", dir=path.parent
        )
        temporary = Path(name)
        try:
            url = {
                "sd2": MODEL_URL,
                "qual-v2": QUAL_MODEL_URL,
                "lasagna": LASAGNA_MODEL_URL,
                "winding-surface": WINDING_SURFACE_MODEL_URL,
            }[prediction]
            limit = 2 << 30 if prediction == "winding-surface" else 1 << 30
            with os.fdopen(fd, "wb") as out, urlopen(url, timeout=120) as response:
                total = 0
                while block := response.read(1 << 20):
                    total += len(block)
                    if total > limit:
                        raise ValueError(
                            "checkpoint exceeds "
                            + ("2 GiB" if limit == 2 << 30 else "1 GiB")
                            + " budget"
                        )
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            verify_checkpoint(temporary, prediction=prediction)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    verify_checkpoint(path, prediction=prediction)
    return path


class SD2:
    def __init__(self, path=None, device="cpu", offline=False):
        from ._vendor.vesuvius.neural_tracing.fiber_trace_3d.model import build_fiber_trace_3d_model
        from ._vendor.vesuvius.neural_tracing.fiber_trace_3d.direction import (
            decode_lasagna_direction_3x2_analytic,
        )

        path = checkpoint(path, offline)
        payload = torch.load(
            path, map_location="cpu", weights_only=False
        )  # hash-verified public checkpoint only
        self.config = payload["config"]
        self.model = build_fiber_trace_3d_model(self.config)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.to(device).eval()
        self.device = device
        self.decode = decode_lasagna_direction_3x2_analytic

    @torch.inference_mode()
    def predict(self, ct):
        if ct.dtype != np.uint8:
            raise ValueError(
                "pinned SD2 expects uint8 CT; use explicit acquisition normalization before inference"
            )
        shape = ct.shape
        # Upstream architecture uses powers-of-two strides; pad only input, then trim.
        pad = [(0, (-n) % 32) for n in shape]
        values = ct.astype(np.float32)
        mode = self.config.get("image_normalization", "zscore")
        if mode != "zscore":
            raise ValueError("unexpected pinned model normalization")
        array = np.pad((values - values.mean()) / max(float(values.std()), 1e-6), pad, mode="edge")
        output = self.model(torch.from_numpy(array)[None, None].to(self.device))
        if output.shape[1] != 7:
            raise ValueError("unexpected SD2 branch count")
        tangent = self.decode(output[:, :6].permute(0, 2, 3, 4, 1))[0].cpu().numpy()
        presence = output[0, 6].cpu().numpy()
        core = tuple(slice(0, n) for n in shape)
        return presence[core].copy(), tangent[core].copy()


class BoundedConv3d(torch.nn.Module):
    """Avoid multi-GiB im2col workspaces on CPUs without oneDNN."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        if conv.padding_mode != "zeros":
            raise ValueError("bounded convolution requires zero padding")

    def forward(self, x):
        c = self.conv
        shape = [
            (n + 2 * p - d * (k - 1) - 1) // s + 1
            for n, p, d, k, s in zip(x.shape[2:], c.padding, c.dilation, c.kernel_size, c.stride)
        ]
        plane = (
            x.shape[0]
            * (c.in_channels // c.groups)
            * math.prod(c.kernel_size)
            * math.prod(shape[1:])
            * x.element_size()
        )
        step = max(1, CONV_WORKSPACE_BYTES // plane)
        if shape[0] <= step:
            return c(x)
        padded = torch.nn.functional.pad(x, (0, 0, 0, 0, c.padding[0], c.padding[0]))
        outputs = []
        for first in range(0, shape[0], step):
            count = min(step, shape[0] - first)
            start = first * c.stride[0]
            end = start + (count - 1) * c.stride[0] + c.dilation[0] * (c.kernel_size[0] - 1) + 1
            outputs.append(
                torch.nn.functional.conv3d(
                    padded[:, :, start:end],
                    c.weight,
                    c.bias,
                    c.stride,
                    (0, *c.padding[1:]),
                    c.dilation,
                    c.groups,
                )
            )
        return torch.cat(outputs, dim=2)


class QualV2:
    def __init__(self, path=None, device="cpu", offline=False):
        from ._vendor.qual_model import FiberDetector

        path = checkpoint(path, offline, prediction="qual-v2")
        plans = json.loads((Path(__file__).parent / "_vendor/qual_plans.json").read_bytes())
        self.model = FiberDetector(plans)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state = {"backbone." + k: v for k, v in payload["network_weights"].items()}
        state.update(payload["auxiliary_weights"])
        self.model.load_state_dict(state, strict=True)
        if torch.device(device).type == "cpu" and not (
            torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled
        ):
            for parent in list(self.model.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, torch.nn.Conv3d):
                        setattr(parent, name, BoundedConv3d(child))
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, ct):
        from ._vendor.qual_model import normalize_ct

        if ct.dtype != np.uint8 or ct.shape != (128,) * 3:
            raise ValueError("Qual V2 expects uint8 CT in fixed 128³ windows")
        image = torch.from_numpy(ct.astype(np.float32))[None, None].to(self.device)
        output = self.model(normalize_ct(image))
        probabilities = output["seg"].softmax(1)[0]
        tangent = torch.nn.functional.normalize(output["direction"], dim=1)[0].permute(1, 2, 3, 0)
        if not torch.isfinite(probabilities).all() or not torch.isfinite(tangent).all():
            raise ValueError("Qual V2 returned nonfinite predictions")
        return (
            (1 - probabilities[0]).cpu().numpy().copy(),
            tangent.cpu().numpy().copy(),
            probabilities[1:3].permute(1, 2, 3, 0).cpu().numpy().copy(),
        )


class WindingSurfaceEncoder:
    """Pinned AtlasWindingModel encoder predicting surface_prob, normal_xyz, phase and embedding."""

    def __init__(self, path=None, device="cpu", offline=False):
        from ._vendor.vesuvius.neural_tracing.winding_models.atlas_winding.model import (
            AtlasWindingModel,
        )

        path = checkpoint(path, offline, prediction="winding-surface")
        payload = torch.load(
            path, map_location="cpu", weights_only=False
        )  # hash-verified public checkpoint only
        meta = {}
        if isinstance(payload.get("args"), dict):
            meta.update(payload["args"])
        if isinstance(payload.get("cfg"), dict):
            meta.update(payload["cfg"])
        raw_sd = {k.replace("_orig_mod.", ""): v for k, v in payload["model"].items()}
        has_prefix = any(k.startswith("winding.") for k in raw_sd)
        winding_sd = (
            {k[len("winding.") :]: v for k, v in raw_sd.items() if k.startswith("winding.")}
            if has_prefix
            else raw_sd
        )
        embed_dim = int(
            meta.get(
                "embed_dim",
                winding_sd["embed_head.1.weight"].shape[0]
                if "embed_head.1.weight" in winding_sd
                else 32,
            )
        )
        half_res_heads = bool(meta.get("half_res_winding_heads", False))
        raw_tok_dils = meta.get("token_refine_dilations")
        token_refine_dilations = tuple(int(d) for d in raw_tok_dils) if raw_tok_dils else ()
        self.model = AtlasWindingModel(
            embed_dim=embed_dim,
            trainable_blocks=0,
            grad_checkpointing=False,
            pretrained=False,
            token_refine_dilations=token_refine_dilations,
            half_res_winding_heads=half_res_heads,
        )
        self.model.load_state_dict(winding_sd, strict=True)
        ema = payload.get("ema")
        if isinstance(ema, dict):
            pmap = dict(self.model.named_parameters())
            with torch.no_grad():
                for k, v in ema.items():
                    kc = k.replace("_orig_mod.", "")
                    if has_prefix:
                        if not kc.startswith("winding."):
                            continue
                        kc = kc[len("winding.") :]
                    if kc in pmap and pmap[kc].shape == v.shape:
                        pmap[kc].data.copy_(v)
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def predict(self, ct):
        return self.predict_batch([ct])[0]

    @torch.inference_mode()
    def predict_batch(self, windows):
        """Run one model pass on equally sized CT windows."""
        from ._vendor.vesuvius.neural_tracing.winding_models.triton_kernels import (
            trilinear_upsample_3d,
        )

        array = np.asarray(windows, dtype=np.float32)
        if array.ndim != 4 or not len(array) or not np.isfinite(array).all():
            raise ValueError("finite 3D CT required for winding-surface inference")
        shape = array.shape[1:]
        pad = [(0, (-n) % 8) for n in shape]
        padded = np.ascontiguousarray(np.pad(array, [(0, 0), *pad], mode="edge"))
        tensor = torch.from_numpy(padded).to(self.device)
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with ctx:
            out = self.model.forward_with_features(tensor, allow_grad=False)
        emb = out["embedding"].float()
        if emb.shape[2:] != padded.shape[1:]:
            emb = torch.nn.functional.normalize(
                trilinear_upsample_3d(emb, padded.shape[1:]), dim=1, eps=1e-6
            )
        results = []
        for index in range(len(array)):
            surface_prob = torch.sigmoid(out["band"][index, 0].float())
            phase = out["phase"][index, 0].float()
            # AtlasWindingModel outputs normal in (nx, ny, nz) channel order.
            normal_xyz = torch.nn.functional.normalize(
                out["normal"][index].float(), dim=0, eps=1e-6
            ).permute(1, 2, 3, 0)
            embedding = emb[index].permute(1, 2, 3, 0)
            core = tuple(slice(0, n) for n in shape)
            result = dict(
                surface_prob=surface_prob[core].cpu().numpy().astype(np.float32, copy=True),
                normal_xyz=normal_xyz[core].cpu().numpy().astype(np.float32, copy=True),
                phase=phase[core].cpu().numpy().astype(np.float32, copy=True),
                embedding=embedding[core].cpu().numpy().astype(np.float32, copy=True),
            )
            for name, value in result.items():
                if not np.isfinite(value).all():
                    raise ValueError(f"winding-surface returned nonfinite {name}")
            results.append(result)
        return results
