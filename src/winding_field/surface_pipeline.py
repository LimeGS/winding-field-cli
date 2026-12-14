"""Bounded CT reader, single inference owner and ordered window commits."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import io
import math
import os
from pathlib import Path
import shutil
import tempfile
from time import monotonic

import numpy as np

from .util import atomic_json, file_sha


class _HashStream(io.BufferedIOBase):
    """Keep ZIP in streaming mode. Seeking back to edit headers would invalidate SHA."""

    def __init__(self, stream):
        self.stream = stream
        self.sha = hashlib.sha256()

    def write(self, data):
        n = self.stream.write(data)
        if n != len(data):
            raise OSError("short surface archive write")
        self.sha.update(data)
        return n

    def flush(self):
        if not self.stream.closed:
            self.stream.flush()


def store_window(path, arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            stream = _HashStream(tmp)
            np.savez(stream, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            name.replace(path)
            return stream.sha.hexdigest()
        finally:
            name.unlink(missing_ok=True)


def capacity(voxels, requested):
    # Leave half the available host RAM for the model, CT reader, maps and OS.
    budget = 8 << 30
    try:
        line = next(
            x
            for x in Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemAvailable:")
        )
        budget = min(16 << 30, int(line.split()[1]) * 512)
    except (OSError, StopIteration):
        pass
    # Float predictions, alignment temporaries and half precision archive buffers.
    slots = budget // (voxels * 448)
    if requested not in (1, 2, 4):
        raise ValueError("invalid surface batch limit")
    if slots < 2:
        raise MemoryError("Insufficient host RAM. Reduce the winding tile size.")
    batch = min(requested, 4 if slots >= 5 else 2 if slots >= 3 else 1)
    return batch, min(4, slots - batch, max(1, (os.cpu_count() or 2) // 2))


def predict(encoder, inputs, limit):
    import torch

    try:
        values = [encoder.predict(inputs[0])] if len(inputs) == 1 else encoder.predict_batch(inputs)
        return values, limit
    except torch.cuda.OutOfMemoryError:
        if len(inputs) == 1:
            raise
    # Release the failed call's traceback before retrying.
    torch.cuda.empty_cache()
    limit = max(1, len(inputs) // 2)
    parts = []
    i = 0
    while i < len(inputs):
        result, smaller = predict(encoder, inputs[i : i + limit], limit)
        i += len(result)
        parts.extend(result)
        limit = min(limit, smaller)
    return parts, limit


def pipeline(entries, root, work, sample, encode, make_encoder, spacing, reserve, requested, stop):
    from .winding_surface import tile_feather_weights

    work_path = root / "WORK.json"
    voxels = math.prod(entries[0]["shape_zyx"])
    batch, writers = capacity(voxels, requested)
    feather = tile_feather_weights(entries[0]["shape_zyx"]).astype(np.float32)
    metrics = dict(
        read_s=0.0, predict_s=0.0, post_s=0.0, write_s=0.0, reused=0, windows=0, writers=writers
    )
    pending = deque()
    known = {}
    encoder = None
    start = monotonic()

    def path(entry):
        return root / "tiles" / (entry["id"] + ".npz")

    def read(entry):
        t = monotonic()
        ct = np.ascontiguousarray(sample(entry))
        sha = hashlib.sha256(memoryview(ct).cast("B")).hexdigest()
        rec = work.get(entry["id"])
        if rec is not None and (
            not path(entry).is_file()
            or rec.get("ct_sha256") != sha
            or rec.get("lo_zyx") != entry["lo_zyx"]
            or rec.get("hi_zyx") != entry["hi_zyx"]
            or file_sha(path(entry)) != rec["sha256"]
        ):
            raise ValueError("retained winding-surface tile changed or corrupt: " + entry["id"])
        return entry, ct, sha, rec, monotonic() - t

    def write(entry, ct, pred):
        t = monotonic()
        arrays = encode(ct, pred, spacing, feather)
        post = monotonic() - t
        t = monotonic()
        sha = store_window(path(entry), arrays)
        return sha, post, monotonic() - t

    def commit():
        entry, ct_sha, future = pending.popleft()
        sha, post, write_time = future.result()
        metrics["post_s"] += post
        metrics["write_s"] += write_time
        metrics["windows"] += 1
        tid = entry["id"]
        work[tid] = dict(
            sha256=sha, ct_sha256=ct_sha, lo_zyx=entry["lo_zyx"], hi_zyx=entry["hi_zyx"]
        )
        known[ct_sha] = entry
        atomic_json(work_path, work)
        atomic_json(
            root / "TIMING.json", dict(metrics, elapsed_s=monotonic() - start, batch_limit=batch)
        )

    # Volume owns a single ledger. Only the reader thread calls sample().
    with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(writers) as pool:
        todo = iter(entries)
        reads = deque()

        def refill():
            while len(reads) < 8:
                item = next(todo, None)
                if item is None:
                    break
                reads.append(reader.submit(read, item))

        refill()
        while reads:
            if stop and stop():
                for future in reads:
                    future.cancel()
                while pending:
                    commit()
                return False
            group = []
            while reads and len(group) < batch:
                entry, ct, sha, rec, elapsed = reads.popleft().result()
                refill()
                metrics["read_s"] += elapsed
                if rec is not None:
                    known[sha] = entry
                    continue
                # Reuse only exact CT matches on the same geometry/model. Even a blank
                # window must be inferred once, since the network can have nonzero bias.
                if requested == 1 and sha in known:
                    original = known[sha]
                    try:
                        os.link(path(original), path(entry))
                    except OSError:
                        pass
                    else:
                        linked = Future()
                        linked.set_result((work[original["id"]]["sha256"], 0.0, 0.0))
                        metrics["reused"] += 1
                        pending.append((entry, sha, linked))
                        commit()
                        continue
                group.append((entry, ct, sha))
            if not group:
                continue
            if encoder is None:
                encoder = make_encoder()
            if shutil.disk_usage(root).free < reserve + (len(pending) + len(group)) * (
                88 * voxels + 65536
            ):
                raise OSError("insufficient free space for winding-surface tiles and reserve")
            t = monotonic()
            predictions, batch = predict(encoder, [x[1] for x in group], batch)
            metrics["predict_s"] += monotonic() - t
            for (entry, ct, sha), pred in zip(group, predictions, strict=True):
                while len(pending) >= writers:
                    commit()
                pending.append((entry, sha, pool.submit(write, entry, ct, pred)))
            del predictions, pred
            while pending and pending[0][2].done():
                commit()
        while pending:
            commit()
    return True
