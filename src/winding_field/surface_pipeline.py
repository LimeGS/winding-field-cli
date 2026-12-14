"""Bounded CT reader, single inference owner and ordered window commits."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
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


ACTIVE = ContextVar("scroll_surface_session", default=None)


def local_batch():
    """Use the same storage format for disk estimation and prediction."""
    session = ACTIVE.get()
    return session.batch if session else int(os.environ.get("WF_LOCAL_SURFACE_BATCH") or 0)


class Session:
    """Keep a single encoder and a bounded set of exact, adjacent single-window predictions."""

    def __init__(self, batch):
        self.batch = batch
        self.model = None
        self.signature = None
        self.cache = {}
        self.used = 0
        try:
            available = next(
                line
                for line in Path("/proc/meminfo").read_text().splitlines()
                if line.startswith("MemAvailable:")
            )
            self.limit = min(4 << 30, int(available.split()[1]) * 1024 // 16)
        except (OSError, StopIteration, ValueError):
            self.limit = 0

    @contextmanager
    def activate(self, next_tile, prefetch=None, upload=None, run=None):
        from .surface_cache import LocalWindows

        self.windows = LocalWindows(run) if self.batch and run is not None else None
        self.upload = upload
        self.prefetch = prefetch
        self.next_roi = next_tile["roi"] if next_tile else None
        token = ACTIVE.set(self)
        try:
            yield
        finally:
            ACTIVE.reset(token)
            self.prefetch = None
            self.upload = None
            self.windows = None
            for key in list(self.cache):
                if not self._fits_next(key):
                    self.take(key)

    def prepare(self, signature):
        if self.signature != signature:
            self.model = None
            self.cache.clear()
            self.used = 0
            self.signature = signature

    def _fits_next(self, key):
        lo, shape, _, _ = key
        return self.next_roi is not None and all(
            a <= p and p + n <= b
            for a, p, n, b in zip(self.next_roi[::2], lo, shape, self.next_roi[1::2])
        )

    def remember(self, key, pred):
        if key in self.cache or not self._fits_next(key):
            return
        charge = sum(v.nbytes for v in pred.values())
        if self.used + charge <= self.limit:
            self.cache[key] = pred
            self.used += charge

    def take(self, key):
        pred = self.cache.pop(key, None)
        if pred is not None:
            self.used -= sum(v.nbytes for v in pred.values())
        return pred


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


def pipeline(
    entries,
    root,
    work,
    sample,
    encode,
    make_encoder,
    spacing,
    reserve,
    requested,
    stop,
    *,
    origin=None,
):
    from .winding_surface import tile_feather_weights

    session = ACTIVE.get()
    cache = session.windows if session else None
    work_path = root / "WORK.json"
    voxels = math.prod(entries[0]["shape_zyx"])
    batch, writers = capacity(voxels, requested)
    feather = tile_feather_weights(entries[0]["shape_zyx"]).astype(np.float32)
    metrics = dict(
        read_s=0.0, predict_s=0.0, post_s=0.0, write_s=0.0, reused=0, windows=0, writers=writers
    )
    checked = 0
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
            or (
                not (cache and cache.check(path(entry), rec["sha256"]))
                and file_sha(path(entry)) != rec["sha256"]
            )
        ):
            raise ValueError("retained winding-surface tile changed or corrupt: " + entry["id"])
        return entry, ct, sha, rec, monotonic() - t

    def write(entry, ct, pred):
        t = monotonic()
        arrays = encode(ct, pred, spacing, feather)
        retained = arrays.pop("_decoded", None)
        post = monotonic() - t
        t = monotonic()
        sha = store_window(path(entry), arrays)
        return sha, post, monotonic() - t, retained

    def commit():
        entry, ct_sha, future = pending.popleft()
        sha, post, write_time, retained = future.result()
        if cache:
            cache.remaining = max(0, cache.remaining - 88 * math.prod(entry["shape_zyx"]) - 65536)
            cache.report("Inference", len(work) + 1, len(entries))
        if retained is not None:
            cache.keep(path(entry), sha, retained)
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
                    checked += 1
                    if cache:
                        cache.report("Check windows", checked, len(entries))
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
                        linked.set_result((work[original["id"]]["sha256"], 0.0, 0.0, None))
                        metrics["reused"] += 1
                        pending.append((entry, sha, linked))
                        commit()
                        continue
                group.append((entry, ct, sha))
            if not group:
                continue
            cached = None
            key = None
            # Regrouping batched inference can change rounding. Reuse only singleton runs.
            if session and requested == 1 and origin is not None:
                entry, ct, sha = group[0]
                key = (
                    tuple(int(a) + b for a, b in zip(origin, entry["lo_zyx"])),
                    ct.shape,
                    ct.dtype.str,
                    sha,
                )
                cached = session.take(key)
            if cached is None and encoder is None:
                if session and session.model is not None:
                    encoder = session.model
                else:
                    encoder = make_encoder()
                    if session:
                        session.model = encoder
            if shutil.disk_usage(root).free < reserve + (len(pending) + len(group)) * (
                88 * voxels + 65536
            ):
                raise OSError("insufficient free space for winding-surface tiles and reserve")
            t = monotonic()
            if cached is not None:
                predictions = [cached]
                metrics["reused"] += 1
                metrics["adjacent_hits"] = metrics.get("adjacent_hits", 0) + 1
            else:
                predictions, batch = predict(encoder, [x[1] for x in group], batch)
            if key is not None:
                session.remember(key, predictions[0])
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
