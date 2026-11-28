"""Field observations kept on disk between processes, so a resume does not rebuild them.

A field solve samples static observations (target, weights, support) for every solve box,
and every sweep reads them twice. In RAM they are retained up to ``observation_cache_bytes``
(``field_memory``); before this store, everything else was recomputed by each sweep and
everything was recomputed by each new process (PHerc0175A at 34.56 um: 187 GB, about an
hour of sweep 1). With ``field_observation_disk`` ``auto`` (default) each box computed is
also written here, while the disk keeps its headroom, and is read back instead of being
sampled again: RAM first, then RAM and disk, then disk.

The store is a cache. Its ``KEY.json`` names everything the observations depend on (the
field identity, the solve boxes' chunk and halo, the field stage epoch and the numerical
core); a store whose key differs is emptied, never read. Each box is one ``.npz`` with its
SHA-256 next to it, checked on every read; a damaged box is removed and sampled again, so
the store can never change a field, only how long it takes. Removing the directory is
always safe.
"""

import hashlib
import io
import json
import os
from pathlib import Path
import shutil

import numpy as np

SCHEMA = "winding-field-observations-v1"
MODES = ("auto", "off")
DIRECTORY = "field-observations"


def key_document(identity, chunk, halo):
    from . import compat

    return dict(
        schema=SCHEMA,
        identity=identity,
        chunk=int(chunk),
        halo=int(halo),
        field_epoch=compat.STAGE_EPOCHS["field"],
        core_numerics=compat._core_numerics(compat.core_major()),
    )


def _name(key):
    return "_".join(str(int(v)) for v in key)


class ObservationStore:
    """Boxes of observations under ``run/field-observations``, keyed by ``key``.

    ``floor_bytes`` is the free disk space a write must leave; below it the store stops
    writing for the rest of the process (reads continue). ``stats`` reports what it did.
    """

    def __init__(self, run, key, *, floor_bytes):
        self.root = Path(run) / DIRECTORY
        self.floor_bytes = int(floor_bytes)
        self.stats = dict(mode="auto", hits=0, writes=0, bytes_written=0, corrupt=0, full=False)
        text = json.dumps(key, sort_keys=True, allow_nan=False)
        self.sha256 = hashlib.sha256(text.encode()).hexdigest()
        path = self.root / "KEY.json"
        if self.root.is_symlink():
            raise ValueError("observation store must not be a symlink")
        if self.root.exists():
            try:
                same = json.loads(path.read_bytes()).get("sha256") == self.sha256
            except (OSError, ValueError, AttributeError):
                same = False
            if not same:
                shutil.rmtree(self.root)
                self.stats["discarded_stale_store"] = True
        self.root.mkdir(exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(sha256=self.sha256, key=key), sort_keys=True))
            os.replace(tmp, path)
        self.keys = {p.name[: -len(".sha256")] for p in self.root.glob("*.sha256")}
        self.stats.update(boxes_on_open=len(self.keys))

    def has(self, key):
        return _name(key) in self.keys

    def get(self, key):
        """``(target, weights, valid, counts)`` of a stored box, or None."""
        name = _name(key)
        if name not in self.keys:
            return None
        try:
            expected = (self.root / (name + ".sha256")).read_text().strip()
            raw = (self.root / (name + ".npz")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("observation box digest differs")
            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                values = (data["target"], data["weights"], data["valid"])
                counts = json.loads(bytes(data["counts"]).decode())
        except (OSError, ValueError, KeyError):
            self.stats["corrupt"] += 1
            self._drop(name)
            return None
        self.stats["hits"] += 1
        return (*values, counts)

    def put(self, key, target, weights, valid, counts):
        name = _name(key)
        if self.stats["full"] or name in self.keys:
            return
        buffer = io.BytesIO()
        np.savez(
            buffer,
            target=target,
            weights=weights,
            valid=valid,
            counts=np.frombuffer(json.dumps(counts, sort_keys=True).encode(), np.uint8),
        )
        raw = buffer.getvalue()
        if shutil.disk_usage(self.root).free - len(raw) < self.floor_bytes:
            self.stats["full"] = True
            return
        tmp = self.root / (name + ".npz.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, self.root / (name + ".npz"))
        tmp = self.root / (name + ".sha256.tmp")
        tmp.write_text(hashlib.sha256(raw).hexdigest())
        os.replace(tmp, self.root / (name + ".sha256"))
        self.keys.add(name)
        self.stats["writes"] += 1
        self.stats["bytes_written"] += len(raw)

    def _drop(self, name):
        self.keys.discard(name)
        for suffix in (".sha256", ".npz"):
            (self.root / (name + suffix)).unlink(missing_ok=True)
