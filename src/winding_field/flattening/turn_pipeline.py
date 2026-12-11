"""Bounded CPU preparation, sheet UV and CT stages for a local spiral export."""

import atexit
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import resource
import time
from threading import Thread

from ..spiral_sheets import prepare_spiral_piece, publish_spiral_pieces


def _exit_with_coordinator():
    multiprocessing.parent_process().join()
    os._exit(1)


def _hold_locks(leases):
    # Keep the coordinator's original flock open even if it dies during a write.
    # multiprocessing duplicates Connection handles for each spawned worker.
    for lease in leases:
        atexit.register(lease.close)
    # A SIGKILL on the coordinator must not leave idle pools holding both leases.
    Thread(target=_exit_with_coordinator, daemon=True).start()


def _measure(function, *args):
    start = time.monotonic()
    result = function(*args)
    return result, dict(
        start=start,
        end=time.monotonic(),
        pid=os.getpid(),
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _prepare_turn(batch, name):
    timings = {}
    record, event = _measure(prepare_spiral_piece, batch, name, timings)
    return record, dict(event, **timings)


def _render_turn(argv, stage, handoff, piece, fill):
    from ..scroll import _parser, render_ct
    from .native_export import _fill_holes

    args = _parser().parse_args(argv)
    options = dict(turn_stage=stage, handoff=handoff) if stage else {}
    result = render_ct(args, **options)
    if result.get("status") == "UV_READY":
        return result
    keys = ("turn", "level_s", "grid_rows", "grid_faces", "faces", "decimation")
    entry = dict(result, piece={k: piece[k] for k in keys})
    if fill and result.get("status") != "PAUSED":
        entry["holes_filled"] = _fill_holes(Path(args.output), result, fill)
    return entry


def export_turns(batch, render_argv, fill, *, parallel, workers, locks, trace):
    """Keep at most workers + 2 turns in flight, including queued work and handoffs."""
    records, levels = {}, {}
    if not parallel:
        # Preserve the default execution order and single-turn path.
        for name in batch.jobs:
            records[name], event = _prepare_turn(batch, name)
            trace[name] = {"prepare": event}
        pieces = publish_spiral_pieces(batch, records)
        for name, piece in records.items():
            if piece["bundle"]:
                levels[name], trace[name]["flatten_and_render"] = _measure(
                    _render_turn, render_argv(piece), None, None, piece, fill
                )
        return pieces, levels, 1

    jobs = iter(batch.jobs)
    with ExitStack() as stack:
        leases = [
            stack.enter_context(Connection(os.dup(lock.fileno()), writable=False)) for lock in locks
        ]

        def pool(n):
            return stack.enter_context(
                ProcessPoolExecutor(
                    n,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_hold_locks,
                    initargs=(leases,),
                )
            )

        # Calibrate automatic concurrency on an actual preparation before starting
        # two large qslim jobs. An operator may supply a measured width explicitly.
        width = min(workers or 2, len(batch.jobs))
        calibrating = workers is None
        prep, uv, ct = pool(1 if calibrating else width), pool(1), pool(1)
        pending = {}
        argv = {}

        def enqueue():
            name = next(jobs, None)
            if name is not None:
                trace[name] = {}
                future = prep.submit(_prepare_turn, batch, name)
                pending[future] = (name, "prepare")

        for _ in range(1 if calibrating else width + 2):
            enqueue()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                name, stage = pending.pop(future)
                result, trace[name][stage] = future.result()
                if stage == "prepare":
                    records[name] = result
                    if len(records) == len(batch.jobs):
                        pieces = publish_spiral_pieces(batch, records)
                    if calibrating:
                        from ..tifxyz_runtime import memory_report

                        memory = memory_report()
                        peak = max(1, trace[name][stage]["process_peak_rss_kib"] * 1024)
                        # Reserve one observed preparation footprint for each of UV and CT.
                        slots = memory["effective_headroom_bytes"] // peak - 2
                        measured = result["bundle"] and not trace[name][stage].get("reused")
                        width = min(width, max(1, slots)) if memory["known"] and measured else 1
                        if width > 1:
                            prep.shutdown()
                            prep = pool(width)
                        calibrating = False
                        for _ in range(width + 1):
                            enqueue()
                    if result["bundle"]:
                        argv[name] = render_argv(result)
                        task = uv.submit(
                            _measure, _render_turn, argv[name], "uv", None, result, fill
                        )
                        pending[task] = (name, "uv")
                        continue
                elif stage == "uv" and result.get("status") == "UV_READY":
                    task = ct.submit(
                        _measure, _render_turn, argv.pop(name), "ct", result, records[name], fill
                    )
                    pending[task] = (name, "ct")
                    continue
                else:
                    levels[name] = result
                enqueue()
    return pieces, {name: levels[name] for name in batch.jobs if name in levels}, width
