"""Single-device indexed scroll execution. The original multi-process route stays separate."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
import time
import traceback

from .afv_index import Index
from .scroll_checkpoint import publish
from .util import atomic_json


def _prefetch(ct, tile, cache, size):
    """Warm the shared encoded cache. The solver still reads and pins its own CT chunks."""
    from .workflow import open_volume

    try:
        with closing(
            open_volume(
                dict(
                    source=ct["source"],
                    level=ct["level"],
                    voxel_um=ct["voxel_um"],
                    cache=str(cache),
                )
            )
        ) as volume:
            lo = tile["roi"][::2]
            hi = [min(a + size, b) for a, b in zip(lo, tile["roi"][1::2])]
            volume.read(lo, hi)
    except Exception as error:
        # Speculative reads never replace the authoritative read in workflow.run.
        return str(error)


def run_indexed(args, root, document, queue, work, gpus, batch):
    from . import cli, scroll, winding_surface
    from .surface_pipeline import Session

    plan_args = document["run_args"]
    local = work != root
    if args.executable or args.jobs not in (None, 1) or scroll._run_until(plan_args) != "field":
        raise ValueError("Indexed plans require one built-in worker through field")
    if args.gpus and gpus != [g for g, _ in scroll.visible_gpus()[:1]]:
        raise ValueError("Select the indexed GPU with CUDA_VISIBLE_DEVICES before starting")
    index = Index(root, document)
    cache = Path(args.cache).resolve() if args.cache else work / "cache"
    done = failed = stopped = 0
    pending = []
    existing = {p.name for p in (root / "tiles").iterdir()}
    for tile in queue:
        tid = tile["id"]
        if not tid or tid in (".", "..") or Path(tid).name != tid:
            raise ValueError("Invalid tile ID")
        dest = root / "tiles" / tid
        if tid in existing and scroll._tile_done(dest):
            receipt = root / "status" / (tid + ".json")
            if not receipt.exists() or scroll._json(receipt).get("status") != "DONE":
                atomic_json(
                    root / "status" / (tid + ".json"), dict(status="DONE", seconds=0, exit_code=0)
                )
            done += 1
        else:
            pending.append(tile)

    if not pending:
        return dict(
            status="TILES_DONE", jobs=1, gpus=gpus[:1], DONE=done, PREPARED=0, FAILED=0, STOPPED=0
        )

    def finish(run, dest, status, start):
        if local:
            publish(run, dest)
        atomic_json(status, dict(status="DONE", seconds=time.monotonic() - start, exit_code=0))
        if local:
            shutil.rmtree(run)

    # One outstanding upload. Drop only reproducible windows after field completion.
    # If a copy fails, keep the local field and retry publication on the next invocation.
    upload = None
    session = Session(batch if local else 0)
    size = (
        int(plan_args[plan_args.index("--winding-tile-size") + 1])
        if "--winding-tile-size" in plan_args
        else 192
    )
    with ThreadPoolExecutor(1) as writer, ThreadPoolExecutor(1) as reader:
        for i, tile in enumerate(pending):
            tid = tile["id"]
            status = root / "status" / (tid + ".json")
            run = work / "tiles" / tid
            dest = root / "tiles" / tid
            start = time.monotonic()
            if upload and upload.done():
                upload.result()
                upload = None
                done += 1
            next_tile = pending[i + 1] if i + 1 < len(pending) else None
            future = None

            def prefetch(tile=next_tile):
                nonlocal future
                # Wait for the current inference reads to finish. Otherwise a large
                # tile can evict the next window before it reaches the solver.
                if (
                    local
                    and tile
                    and future is None
                    and "--offline" not in plan_args
                    and str(document["ct"]["source"]).startswith(("s3://", "https://"))
                ):
                    future = reader.submit(_prefetch, document["ct"], tile, cache, size)

            if not scroll._ready_for_merge(run):
                command = [
                    "run",
                    *plan_args,
                    "--roi",
                    *map(str, tile["roi"]),
                    "--cache",
                    str(cache),
                    "--output",
                    str(run),
                ]
                if (run / "RUN.json").exists():
                    command = ["field", str(run)]
                with (
                    (root / "logs" / (tid + ".log")).open("a") as log,
                    redirect_stdout(log),
                    redirect_stderr(log),
                    index.select(tile),
                    session.activate(next_tile, prefetch, upload, run),
                ):
                    print(f"\n# {time.strftime('%FT%T')} {command}", flush=True)
                    try:
                        code = cli.main(command)
                    except Exception:
                        traceback.print_exc()
                        code = 1
                    finally:
                        with winding_surface._CACHE_LOCK:
                            winding_surface._STORE_CACHE.clear()
                if code or not scroll._ready_for_merge(run):
                    failed = int(bool(code))
                    stopped = 1 - failed
                    atomic_json(
                        status,
                        dict(
                            status="FAILED" if code else "STOPPED",
                            exit_code=code,
                            seconds=time.monotonic() - start,
                        ),
                    )
                    break
            if future:
                error = future.result()
                if error:
                    print(f"Skipped CT prefetch: {error}", file=sys.stderr)
            if args.cleanup_surface_cache:
                scroll._cleanup_tile_surface_cache(run)
            if upload:
                upload.result()
                done += 1
            upload = writer.submit(finish, run, dest, status, start)
        if upload:
            upload.result()
            done += 1
    return dict(
        status="TILES_DONE" if done == len(queue) else "INCOMPLETE",
        jobs=1,
        gpus=gpus[:1],
        DONE=done,
        PREPARED=0,
        FAILED=failed,
        STOPPED=stopped,
    )
