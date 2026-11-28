"""Execution settings change on resume (resume --set); the numerical problem never does."""

import json
from pathlib import Path

import pytest

from winding_field import execution
from winding_field.execution import EXECUTION, apply, parse_assignments


def test_assignments_parse_json_values_and_refuse_malformed_items():
    assert parse_assignments(["field_memory=field", "observation-cache-bytes=1024"]) == {
        "field_memory": "field",
        "observation_cache_bytes": 1024,
    }
    for bad in (["field_memory"], ["=1"], ["a=1", "a=2"]):
        with pytest.raises(ValueError):
            parse_assignments(bad)


def test_identity_settings_are_refused_before_anything_changes():
    state = dict(config=dict(rtol=1e-6))
    with pytest.raises(ValueError, match="part of the run identity: rtol, sweeps"):
        apply(state, state["config"], dict(rtol=1e-3, sweeps=9), pending=["field"])
    assert state == dict(config=dict(rtol=1e-6))
    # The device and the PCG kernel round differently: not execution settings.
    assert not {"device", "field_kernel", "field_local_devices", "threads"} & set(EXECUTION)


def test_execution_change_is_recorded_and_equal_values_are_not_changes():
    config = dict(field_memory="disk", observation_cache_bytes=0)
    state = dict(config=config)
    same = apply(state, config, dict(field_memory="disk"), pending=["field"])
    assert same is config and "execution_changes" not in state
    updated = apply(state, config, dict(field_memory="field"), pending=["field"])
    assert updated == dict(config, field_memory="field") and state["config"] is updated
    assert state["execution_changes"][0]["changes"] == {
        "field_memory": {"from": "disk", "to": "field"}
    }


def test_settings_not_shown_equivalent_for_a_pending_stage_wait_for_it():
    state = dict(config={})
    with pytest.raises(ValueError, match="after these stages complete: fibres"):
        apply(state, {}, dict(import_workers=4), pending=["fibres", "field"])
    assert apply(state, {}, dict(import_workers=4), pending=["field"]) == dict(import_workers=4)


def test_changed_config_is_validated_before_it_is_recorded():
    state = dict(config={})
    # CPU workers need an explicit buffer budget (config.validate_field_cpu).
    with pytest.raises(ValueError, match="CPU workers"):
        apply(state, {}, dict(field_cpu_workers=4), pending=["field"])
    assert state == dict(config={})


def test_reuse_accepts_every_execution_setting():
    from winding_field.reuse import VARIABLE

    assert set(EXECUTION) <= VARIABLE


def _config(tmp_path, source, name, sweeps):
    return dict(
        source=source,
        output=str(tmp_path / name),
        prediction="classical",
        reserve_bytes=0,
        cache=str(tmp_path / "cache"),
        device="cpu",
        field_chunk=8,
        field_memory="disk",
        sweeps=sweeps,
        seed_stride=4,
        chart_faces=1024,
    )


def _field(root):
    checkpoint = json.loads((Path(root) / "field/CHECKPOINT.json").read_bytes())
    return checkpoint["identity"], {k: r["sha256"] for k, r in checkpoint["chunks"].items()}


def test_field_continued_with_other_execution_settings_matches_one_run(tmp_path):
    from winding_field.demo import synthetic
    from winding_field.workflow import run

    source = synthetic(tmp_path / "ct.zarr")
    run(_config(tmp_path, source, "once", 2), until="field")
    config = _config(tmp_path, source, "split", 1)
    run(config, until="field")
    knobs = dict(
        field_memory="field",
        observation_cache_bytes=64 << 20,
        constraint_cache_bytes=16 << 20,
        field_cache_bytes=64 << 20,
        reserve_bytes=1 << 20,
    )
    state = run(config, resume=True, until="field", field_sweeps=2, execution=knobs)
    assert state["config"] == dict(config, **knobs)
    assert list(state["execution_changes"][0]["changes"]) == sorted(knobs)
    saved = json.loads((tmp_path / "split/RUN.json").read_bytes())
    assert saved["config"] == dict(config, **knobs)
    once, split = _field(tmp_path / "once"), _field(tmp_path / "split")
    assert {k: v for k, v in split[0].items() if k != "sweeps"} == {
        k: v for k, v in once[0].items() if k != "sweeps"
    }
    assert split[1] == once[1]
    # A later resume presents the changed configuration; it is not a new change.
    again = run(saved["config"], resume=True, until="field")
    assert len(again["execution_changes"]) == 1


def test_cli_refuses_an_identity_change_and_leaves_the_run(tmp_path):
    from test_resume_device import invoke
    from winding_field.demo import synthetic
    from winding_field.workflow import run

    config = _config(tmp_path, synthetic(tmp_path / "ct.zarr"), "run", 1)
    run(config, until="fibres")
    before = (tmp_path / "run/RUN.json").read_bytes()
    done = invoke("resume", tmp_path / "run", "--set", "rtol=0.001", cwd=tmp_path)
    assert done.returncode != 0 and "part of the run identity: rtol" in done.stderr
    assert "Traceback" not in done.stderr
    assert (tmp_path / "run/RUN.json").read_bytes() == before
    assert execution.EXECUTION  # module imported by the CLI path too
