import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import pytest
from ct_fixture import write_ct
from test_native_geometry import plane_bundle
from test_native_slim import flatboi_app  # noqa: F401


@pytest.mark.parametrize("scope", ["sheet", "charts"])
def test_preview64_keeps_rendered_geometry_and_changes_resume_identity(
    tmp_path,
    monkeypatch,
    flatboi_app,
    scope,  # noqa: F811
):
    from winding_field import scroll
    from winding_field.flattening.patches import NATIVE_RECIPES
    from winding_field.util import file_sha

    script = Path(__file__).resolve().parents[1] / "tools/flatboi-recovery/make_preview64.py"
    sidecar = runpy.run_path(str(script))["build"](Path(flatboi_app), tmp_path / "sidecar")
    mesh = plane_bundle(tmp_path, nx=9, ny=7)
    z, y, x = np.indices((14, 14, 14))
    ct = write_ct(tmp_path / "ct.zarr", (x + 2 * y + 3 * z).astype(np.uint8))
    monkeypatch.setenv("WINDING_FLATBOI_APP_RUN", str(flatboi_app))
    monkeypatch.delenv("WINDING_FLATBOI_PREVIEW64", raising=False)
    outputs = []
    for recipe in ("historical", "historical-preview64"):
        if recipe == "historical-preview64":
            monkeypatch.setenv("WINDING_FLATBOI_PREVIEW64", str(sidecar))
        out = tmp_path / recipe
        args = scroll._parser().parse_args(
            [
                "render-ct",
                "--mesh",
                str(mesh),
                "--source",
                str(ct),
                "--render-pitch-um",
                "0.5",
                "--chart-faces",
                "16",
                "--flattening-scope",
                scope,
                "--output",
                str(out),
            ]
        )
        report = scroll.render_ct(args)
        assert report["status"] == "COMPLETE"
        identity = json.loads((out / "IDENTITY.json").read_text())["settings"]["parameterizer"]
        assert identity["recipe"] == recipe
        assert identity["binary_sha256"] == NATIVE_RECIPES[recipe]
        fingerprints = {
            str(p.relative_to(out)): file_sha(p)
            for p in out.rglob("*")
            if p.suffix in {".png", ".tif", ".bin", ".npy"}
        }
        for path in out.rglob("*.npz"):
            with np.load(path, allow_pickle=False) as arrays:
                for key in arrays.files:
                    value = np.ascontiguousarray(arrays[key])
                    fingerprints[str(path.relative_to(out)) + "/" + key] = (
                        value.shape,
                        value.dtype.str,
                        hashlib.sha256(value.tobytes()).hexdigest(),
                    )
        assert any(n.endswith("x.tif") for n in fingerprints)
        assert any(n.endswith(".png") for n in fingerprints)
        outputs.append(fingerprints)
    assert outputs[0] == outputs[1]
    args.output = str(tmp_path / "historical")
    with pytest.raises(ValueError, match="identity"):
        scroll.render_ct(args)
