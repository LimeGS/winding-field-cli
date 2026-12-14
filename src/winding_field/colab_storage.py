"""Stage immutable inputs on the runtime disk and select a local tile workspace."""

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time

from .afv_index import progress, stamp
from .util import file_sha


def scratch_directory(fallback, mountinfo=Path("/proc/self/mountinfo")):
    """Prefer free space on local data mounts. Exclude Drive, system and network mounts."""
    fallback = Path(fallback)
    choices = [fallback]
    try:
        lines = mountinfo.read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        fields, _, kind = line.partition(" - ")
        if len(fields.split()) < 5 or kind.split()[:1] not in (["ext4"], ["xfs"], ["btrfs"]):
            continue
        mount = Path(fields.split()[4])
        if not mount.is_absolute() or not (
            mount in (Path("/local-scratch"), Path("/scratch"))
            or mount.is_relative_to("/mnt")
            or mount.is_relative_to(fallback.parent)
        ):
            continue
        if mount.is_relative_to(fallback.parent / "drive") or mount.resolve() != mount:
            continue
        choices.append(mount / fallback.name)
    usable = {}
    for target in choices:
        try:
            if target.is_symlink() or (target.exists() and not target.is_dir()):
                continue
            parent = target if target.exists() else target.parent
            if os.access(parent, os.W_OK | os.X_OK):
                usable[target] = shutil.disk_usage(parent).free
        except OSError:
            continue
    for target in sorted(usable, key=usable.get, reverse=True):
        try:
            target.mkdir(exist_ok=True)
            with tempfile.TemporaryFile(dir=target):
                return target
        except OSError:
            continue
    raise OSError("No writable local tile workspace")


class InputChecksumError(ValueError):
    """A cached copy of a pinned input needs a fresh download."""


def stage_input(source, expected=None, *, cache=Path("/content/winding-field-inputs")):
    """Publish an immutable local copy only after hashing the incoming stream."""
    source = Path(source).resolve(strict=True)
    before = stamp(source)
    if expected and (len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected)):
        raise ValueError("Invalid input checksum")
    if expected:
        cached = cache / expected / source.name
        if cached.is_file() and file_sha(cached) == expected:
            return cached
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < before[3] + (1 << 30):
        raise OSError(f"Insufficient local space to stage {source.name}")
    sha = hashlib.sha256()
    start = last = time.monotonic()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        partial = Path(tmp) / "input"
        with source.open("rb") as src, partial.open("xb") as out:
            while chunk := src.read(8 << 20):
                sha.update(chunk)
                out.write(chunk)
                if time.monotonic() - last > 2 or out.tell() == before[3]:
                    progress(f"Copy {source.name} (bytes)", out.tell(), before[3], start)
                    last = time.monotonic()
            if out.tell() != before[3] or stamp(source) != before:
                raise ValueError("Input changed during local copy")
        if expected and sha.hexdigest() != expected:
            raise InputChecksumError(f"Checksum mismatch for {source.name}")
        dest = cache / sha.hexdigest() / source.name
        dest.parent.mkdir(exist_ok=True)
        if not dest.is_file() or file_sha(dest) != sha.hexdigest():
            partial.replace(dest)
        return dest
