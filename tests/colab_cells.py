"""Run the saved Colab cells in display order without relying on notebook offsets."""

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/scroll_winding_surface_to_spiral.ipynb"


def stage(number, scope, *, skip_options=False, **params):
    active = False
    executed = []
    unused = set(params)
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            if source.startswith("## Stage "):
                active = source.startswith(f"## Stage {number} ")
            continue
        if not active or (skip_options and cell["id"] == "run-options"):
            continue
        for line in source.splitlines():
            name = line.partition(" = ")[0]
            if ("# @param" in line or "# input" in line) and name in params:
                unused.remove(name)
                source = source.replace(line, f"{name} = {params[name]!r}")
        executed.append(cell["id"])
        exec(compile(source, f"{NOTEBOOK}:{cell['id']}", "exec"), scope)
    assert executed, f"No cells for stage {number}"
    assert not unused, f"Unknown form controls: {unused}"
