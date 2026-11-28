"""Settings that say how a run executes, not what it computes.

A run's saved configuration is its identity: a resume must present it unchanged, so two
numerical problems are never mixed in one output. The keys below are the exception. They
choose memory, caches, parallelism, disk headroom and progress reporting; changing them
changes speed and memory, never a stored number. ``resume --set KEY=VALUE`` may change
them, and every change is recorded in ``RUN.json["execution_changes"]``.

``EXECUTION`` maps each key to the stages whose outputs it has not been shown to leave
unchanged. A key may change only while none of those stages is still to run. An empty
tuple means every stage is covered: the field knobs are pinned byte for byte by
``tests/test_perf_equivalence.py`` and the others never reach the numbers. A new key is
added here only with such a test (REVIEW.md R6); anything not listed stays part of the
identity. The device and the PCG kernel are not listed: they round differently and enter
the field checkpoint identity (``resume --device`` covers the device before the field).
"""

import json
import time

EXECUTION = {
    # Field memory and caches (test_perf_equivalence.py: field bytes unchanged).
    "field_memory": (),
    "prepared_cache_bytes": (),
    "constraint_cache_bytes": (),
    "observation_cache_bytes": (),
    "field_cache_bytes": (),
    "field_observation_disk": (),
    # Field CPU preparation pool (test_perf_equivalence.py).
    "field_cpu_workers": (),
    "field_cpu_buffer_bytes": (),
    # Parallel local solves of a colour batch; the colouring itself stays in the identity.
    "field_local_workers": (),
    # Status publication only (STATUS.json fsyncs at checkpoints).
    "field_status_policy": (),
    # Disk admission and CT byte cache: how much room is kept, not what is written.
    "reserve_bytes": (),
    "disk_estimate_fraction": (),
    "cache_bytes": (),
    # Tile and AFV import workers: their row order is not pinned for an interrupted stage.
    "import_workers": ("prepare", "fibres"),
}


def parse_assignments(items):
    """``["KEY=VALUE", ...]`` from the command line as a dict; VALUE is JSON or a string."""
    out = {}
    for item in items or ():
        key, sep, raw = item.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or not key:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        if key in out:
            raise ValueError(f"--set names {key} twice")
        out[key] = value
    return out


def apply(state, config, changes, pending):
    """The configuration with the execution ``changes`` applied, recorded in ``state``.

    ``pending`` lists the stages still to run. Raises ValueError, before anything is
    written, for a key that is part of the identity or that could still alter a pending
    stage. Values equal to the saved ones are not changes.
    """
    from .config import validate_config

    unknown = sorted(k for k in changes if k not in EXECUTION)
    if unknown:
        raise ValueError(
            "part of the run identity: "
            + ", ".join(unknown)
            + " (use a new output, with --reuse-from to keep prepare and fibres; "
            "--field-sweeps extends the sweep budget). Changeable on resume: "
            + ", ".join(sorted(EXECUTION))
        )
    changed = {k: v for k, v in changes.items() if config.get(k) != v}
    for key in changed:
        open_stages = [s for s in EXECUTION[key] if s in pending]
        if open_stages:
            raise ValueError(
                f"{key} can change only after these stages complete: " + ", ".join(open_stages)
            )
    if not changed:
        return config
    updated = dict(config, **changed)
    validate_config(updated)
    record = state.setdefault("execution_changes", [])
    record.append(
        {
            "at": time.time(),
            "changes": {k: {"from": config.get(k), "to": v} for k, v in sorted(changed.items())},
        }
    )
    state["config"] = updated
    return updated
