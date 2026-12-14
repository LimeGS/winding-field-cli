"""Whole-fibre membership on the exact overlapping scroll grid."""

from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json
import os
import time
import sys

import numpy as np

from .util import digest, file_sha

ACTIVE = ContextVar("scroll_fibre_selection", default=None)
SCHEMA = "scroll-afv-index-v1"


def stamp(path):
    path = Path(path).resolve()
    for suffix in ("-wal", "-journal"):
        journal = Path(str(path) + suffix)
        if journal.exists() and journal.stat().st_size:
            raise ValueError("AFV has an uncheckpointed journal")
    s = path.stat()
    return path, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def progress(label, n, total, start):
    elapsed = time.monotonic() - start
    left = f"{elapsed * (total - n) / n:.0f} s left" if n else "measuring rate"
    print(
        f"{label} · {n:,}/{total:,} · {n / max(1, total):.0%} · {left}", flush=True, file=sys.stderr
    )


def inventory(path, *, expected_sha=None):
    """Read the points once. Preserve individual block extents for Colab's quantile ROI."""
    from .afv import _open

    before = stamp(path)
    sha = file_sha(path)
    if expected_sha and sha != expected_sha:
        raise ValueError("AFV checksum mismatch")
    with closing(_open(path)) as db:
        if db.execute("PRAGMA application_id").fetchone() != (1447249475,) or db.execute(
            "PRAGMA user_version"
        ).fetchone() != (1,):
            raise ValueError("not an AFV v1 file")
        n = db.execute("SELECT count(*) FROM blocks").fetchone()[0]
        if not n:
            raise ValueError("Empty AFV")
        ids = np.empty(n, np.int64)
        lo = np.empty((n, 3), np.float64)
        hi = np.empty_like(lo)
        cursor = db.execute("SELECT fiber_id,points FROM blocks")
        started = last = time.monotonic()
        for i in range(0, n, 2048):
            rows = cursor.fetchmany(2048)
            lengths = np.array([len(raw) for _, raw in rows])
            if np.any((lengths < 48) | (lengths > 6168) | (lengths % 24 != 0)):
                raise ValueError("Invalid AFV block length")
            points = np.frombuffer(b"".join(raw for _, raw in rows), dtype="<f8").reshape(-1, 3)
            if not np.isfinite(points).all():
                raise ValueError("Nonfinite AFV points")
            starts = np.r_[0, np.cumsum(lengths[:-1] // 24)]
            ids[i : i + len(rows)] = [fid for fid, _ in rows]
            lo[i : i + len(rows)] = np.minimum.reduceat(points, starts, axis=0)
            hi[i : i + len(rows)] = np.maximum.reduceat(points, starts, axis=0)
            if time.monotonic() - last >= 2 or i + len(rows) == n:
                progress("Read fiber blocks", i + len(rows), n, started)
                last = time.monotonic()
    if stamp(path) != before:
        raise ValueError("AFV changed during indexing")
    for array in (ids, lo, hi):
        array.flags.writeable = False
    return dict(stamp=before, sha=sha, ids=ids, lo=lo, hi=hi)


def membership(data, axes, grid, origin, spacing):
    """Invert the legacy inclusive box test. Sort by int64 fibre ID, then tile."""
    order = np.argsort(data["ids"], kind="stable")
    ids, starts, blocks = np.unique(data["ids"][order], return_index=True, return_counts=True)
    lo = np.minimum.reduceat(data["lo"][order], starts, axis=0)
    hi = np.maximum.reduceat(data["hi"][order], starts, axis=0)
    step = grid["spacing_um"]
    counts = [len(axis) for axis in axes]
    first, widths = [], []
    for j, axis in enumerate(axes):
        k = 2 - j
        edges = np.array([r["nodes"] for r in axis]) * step + grid["origin_zyx_um"][j]
        lower = (edges[:, 0] - 2 * step - origin[k]) / spacing[k]
        upper = (edges[:, 1] + 2 * step - origin[k]) / spacing[k]
        a = np.searchsorted(upper, lo[:, k], side="left")
        b = np.searchsorted(lower, hi[:, k], side="right")
        first.append(a)
        widths.append(b - a)
    reps = widths[0] * widths[1] * widths[2]
    ends = reps.cumsum()
    # Bound temporary expansion even when a single fibre spans many tiles.
    parts = [[] for _ in range(int(np.prod(counts)))]
    totals = np.zeros(len(parts), np.int64)
    start = time.monotonic()
    for i in range(0, int(ends[-1]), 1 << 20):
        positions = np.arange(i, min(i + (1 << 20), ends[-1]))
        rows = np.searchsorted(ends, positions, side="right")
        offset = positions - (ends[rows] - reps[rows])
        keys = np.zeros(len(rows), np.int64)
        scale = 1
        for j in (2, 1, 0):
            keys += scale * (first[j][rows] + offset % widths[j][rows])
            offset //= widths[j][rows]
            scale *= counts[j]
        by_tile = np.argsort(keys, kind="stable")
        rows = rows[by_tile]
        boundaries = np.r_[0, np.bincount(keys, minlength=len(parts)).cumsum()]
        for key in np.flatnonzero(np.diff(boundaries)):
            selected = rows[boundaries[key] : boundaries[key + 1]]
            parts[key].append(ids[selected])
            totals[key] += blocks[selected].sum()
        progress("Index fiber assignments", i + len(rows), int(ends[-1]), start)
    return parts, totals


def write_index(root, document, data, axes, info, geometry):
    if stamp(info["afv"]) != data["stamp"]:
        raise ValueError("AFV changed since the extent scan")
    parts, counts = membership(data, axes, document["grid"], info["origin"], info["spacing"])
    offset = 0
    sha = hashlib.sha256()
    path = root / "FIBRES.i64"
    with path.open("xb") as stream:
        for tile, pieces, count in zip(document["tiles"], parts, counts, strict=True):
            start = offset
            # A fine tile also needs an interpolation anchor in the coarse prior.
            if document.get("coarse") and not tile["supported"]:
                pieces, count = (), 0
            for ids in pieces:
                raw = ids.astype("<i8", copy=False).tobytes()
                stream.write(raw)
                sha.update(raw)
                offset += len(ids)
            tile.update(supported=offset > start, fibre_range=[start, offset, int(count)])
        stream.flush()
        os.fsync(stream.fileno())
    if (
        stamp(info["afv"]) != data["stamp"]
        or (file_sha(geometry) if geometry else None) != info["geometry_sha"]
    ):
        raise ValueError("AFV or geometry changed while building the index")
    document["fibre_index"] = dict(
        schema=SCHEMA,
        sha256=sha.hexdigest(),
        afv_sha256=data["sha"],
        geometry_sha256=info["geometry_sha"],
        plan_sha256=digest(document),
    )


def check_plan(document):
    meta = document["fibre_index"]
    if (
        meta["schema"] != SCHEMA
        or digest({k: v for k, v in document.items() if k != "fibre_index"}) != meta["plan_sha256"]
    ):
        raise ValueError("Indexed scroll plan changed")


class Index:
    """One checked, in-memory index per scroll tiles invocation."""

    def __init__(self, root, document):
        check_plan(document)
        meta = document["fibre_index"]
        raw = (root / "FIBRES.i64").read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("AFV index checksum mismatch")
        self.ids = np.frombuffer(raw, dtype="<i8")
        offset = 0
        for t in document["tiles"]:
            a, b, count = t["fibre_range"]
            if (
                a != offset
                or not a <= b <= len(self.ids)
                or count < b - a
                or bool(b - a) != t["supported"]
            ):
                raise ValueError("Invalid AFV index range")
            offset = b
        if offset != len(self.ids):
            raise ValueError("Unclaimed AFV index entries")
        args = document["run_args"]
        self.file = stamp(args[args.index("--fibres") + 1])
        self.geometry = (
            args[args.index("--fibres-geometry") + 1] if "--fibres-geometry" in args else None
        )
        self.ct_sha = document["ct"]["identity_sha256"]
        self.meta = meta
        self.base = None

    def check_inputs(self):
        if (
            stamp(self.file[0]) != self.file
            or (file_sha(self.geometry) if self.geometry else None) != self.meta["geometry_sha256"]
        ):
            raise ValueError("Indexed AFV source or geometry changed")

    @contextmanager
    def select(self, tile):
        a, b, count = tile["fibre_range"]
        self.selected = self.ids[a:b]
        self.tile = tile["id"]
        self.blocks = count
        token = ACTIVE.set(self)
        try:
            yield
            self.check_inputs()
        finally:
            ACTIVE.reset(token)

    def identity(self, path, geometry, source, validate):
        if stamp(path) != self.file:
            raise ValueError("Indexed AFV changed")
        if self.base is None:
            if (
                hashlib.sha256(json.dumps(source, sort_keys=True, default=str).encode()).hexdigest()
                != self.ct_sha
            ):
                raise ValueError("Indexed CT source changed")
            self.base = validate(path, geometry, source, checked_stamp=self.file)
            self.frame = digest(source)
        if (
            self.base["sha256"] != self.meta["afv_sha256"]
            or stamp(path) != self.file
            or digest(source) != self.frame
            or self.base["geometry_sha256"] != self.meta["geometry_sha256"]
            or (file_sha(geometry) if geometry else None) != self.meta["geometry_sha256"]
            or (str(Path(geometry).resolve()) if geometry else None) != self.base["geometry_path"]
        ):
            raise ValueError("Indexed AFV source or geometry changed")
        return dict(
            self.base,
            input_count=len(self.selected),
            block_count=self.blocks,
            selection=dict(
                tile=self.tile,
                index=self.meta["sha256"],
                ids=hashlib.sha256(self.selected).hexdigest(),
            ),
        )

    def fibres(self, db, query):
        for i in range(0, len(self.selected), 512):
            batch = self.selected[i : i + 512].tolist()
            marks = ",".join("?" for _ in batch)
            rows = db.execute(f"{query} WHERE id IN ({marks}) ORDER BY id", batch)
            for fid, row in zip(batch, rows, strict=True):
                if row[0] != fid:
                    raise ValueError("Indexed AFV fibre missing")
                yield row
