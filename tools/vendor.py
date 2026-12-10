"""Reproduce the pinned Villa model imports and provenance.

Run: python tools/vendor.py
Generated source files are checked in; installation never runs this tool.
"""

import ast
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PIN = "b29f310957c7b29e7d332f9876e0e487819cfaa3"


WINDING_SURFACE_PIN = "514d256b8c73e4bf6f6ac8037245ec8237ae6d71"
WINDING_SURFACE_MODEL = {
    "model_repository": "https://huggingface.co/scrollprize/winding_surface_model",
    "model_revision": "dcd02fe36a8dcc9bdda35c8b0b70106681e73992",
    "model_file": "atlas_joint_192_v4_step9000.pt",
    "model_sha256": "812916b7b79d3755b71c7185bc6e80f5b454dcc01baed17cad4da55a0db8afb9",
    "model_bytes": 1945523111,
}


def write_package(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if path.suffix == ".py":
        ast.parse(data)
        parent = path.parent
        while parent != ROOT / "src":
            init = parent / "__init__.py"
            if not init.exists():
                init.write_text("")
            parent = parent.parent


_TIMM_LAYERS_IMPORT = (
    "from timm.layers import trunc_normal_, use_fused_attn, DropPath, SwiGLU, GluMlp, Mlp"
)
_TIMM_SHIM_IMPORT = "\n".join(
    [
        "from winding_field._vendor.dinovol_2.model._timm_layers import (",
        "    DropPath,",
        "    GluMlp,",
        "    Mlp,",
        "    SwiGLU,",
        "    trunc_normal_,",
        "    use_fused_attn,",
        ")",
    ]
)


def _rewrite_vendor_imports(text):
    for pkg in ("vesuvius", "dinovol_2"):
        text = text.replace(f"from {pkg}.", f"from winding_field._vendor.{pkg}.")
        text = text.replace(f"from {pkg} ", f"from winding_field._vendor.{pkg} ")
        text = text.replace(f"import {pkg}.", f"import winding_field._vendor.{pkg}.")
    text = text.replace(_TIMM_LAYERS_IMPORT, _TIMM_SHIM_IMPORT)
    return text


def vendor_winding_surface():
    files = {
        "vesuvius/src/vesuvius/neural_tracing/winding_models/triton_kernels.py": "vesuvius/neural_tracing/winding_models/triton_kernels.py",
        "vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_winding/atlas_mini_h.py": "vesuvius/neural_tracing/winding_models/atlas_winding/atlas_mini_h.py",
        "vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_winding/model.py": "vesuvius/neural_tracing/winding_models/atlas_winding/model.py",
        "dinovol/dinovol_2/training/checkpoint.py": "dinovol_2/training/checkpoint.py",
        "dinovol/dinovol_2/model/rope.py": "dinovol_2/model/rope.py",
        "dinovol/dinovol_2/model/patch_encode_decode.py": "dinovol_2/model/patch_encode_decode.py",
        "dinovol/dinovol_2/model/dinov2_eva.py": "dinovol_2/model/dinov2_eva.py",
        "dinovol/dinovol_2/model/backbone.py": "dinovol_2/model/backbone.py",
        "dinovol/dinovol_2/ops/channel_norm.py": "dinovol_2/ops/channel_norm.py",
        "dinovol/dinovol_2/ops/point_embeddings.py": "dinovol_2/ops/point_embeddings.py",
    }
    upstream_sha256 = {}
    vendored_sha256 = {}
    for upstream, rel_dst in files.items():
        url = (
            f"https://raw.githubusercontent.com/ScrollPrize/villa/{WINDING_SURFACE_PIN}/{upstream}"
        )
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
        data = _rewrite_vendor_imports(raw.decode()).encode()
        write_package(ROOT / "src/winding_field/_vendor" / rel_dst, data)
        upstream_sha256[upstream] = hashlib.sha256(raw).hexdigest()
        vendored_sha256[rel_dst] = hashlib.sha256(data).hexdigest()
    timm_shim = ROOT / "src/winding_field/_vendor/dinovol_2/model/_timm_layers.py"
    vendored_sha256["dinovol_2/model/_timm_layers.py"] = hashlib.sha256(
        timm_shim.read_bytes()
    ).hexdigest()
    for upstream, dst_name in (
        ("dinovol/LICENSES/Apache-2.0.txt", "dinovol-Apache-2.0.txt"),
        ("dinovol/LICENSES/DINOv3-LICENSE.md", "dinovol-DINOv3-LICENSE.txt"),
    ):
        url = (
            f"https://raw.githubusercontent.com/ScrollPrize/villa/{WINDING_SURFACE_PIN}/{upstream}"
        )
        with urllib.request.urlopen(url, timeout=60) as response:
            write_package(ROOT / "licenses" / dst_name, response.read())
    write_package(
        ROOT / "provenance/winding-surface.json",
        (
            json.dumps(
                {
                    "origin": "https://github.com/ScrollPrize/villa",
                    "revision": WINDING_SURFACE_PIN,
                    "license": "MIT (villa/dinovol), Apache-2.0 (DINOv2/dynamic-network-architectures), and DINOv3 License Agreement",
                    "changes": "namespace imports, pure-PyTorch _timm_layers shim avoiding torchvision, and empty package initializers",
                    "files": sorted(files),
                    "upstream_sha256": upstream_sha256,
                    "source_sha256": vendored_sha256,
                    **WINDING_SURFACE_MODEL,
                },
                indent=2,
            )
            + "\n"
        ).encode(),
    )
    assert len(upstream_sha256) == 10


def main():
    modules = [
        "neural_tracing/fiber_trace_3d/model.py",
        "neural_tracing/fiber_trace_3d/direction.py",
        "neural_tracing/fiber_trace/model.py",
        "neural_tracing/nets/vesuvius_unet3d.py",
        "models/utilities/utils.py",
    ]
    provenance = {}
    for module in modules:
        url = f"https://raw.githubusercontent.com/ScrollPrize/villa/{PIN}/vesuvius/src/vesuvius/{module}"
        with urllib.request.urlopen(url, timeout=60) as response:
            raw = response.read()
        text = raw.decode().replace("from vesuvius.", "from winding_field._vendor.vesuvius.")
        write_package(ROOT / "src/winding_field/_vendor/vesuvius" / module, text.encode())
        provenance[module] = hashlib.sha256(raw).hexdigest()
    with urllib.request.urlopen(
        f"https://raw.githubusercontent.com/ScrollPrize/villa/{PIN}/LICENSE", timeout=60
    ) as r:
        write_package(ROOT / "licenses/villa-MIT.txt", r.read())
    write_package(
        ROOT / "provenance/villa.json",
        json.dumps(
            {
                "revision": PIN,
                "url": "https://github.com/ScrollPrize/villa",
                "changes": "namespace imports only; empty namespace initializers",
                "source_sha256": provenance,
            },
            indent=2,
        ).encode(),
    )
    assert len(provenance) == 5
    vendor_winding_surface()


if __name__ == "__main__":
    main()
