"""Create a side-by-side Flatboi install with 64-pixel diagnostic maps.

Only for the pinned x86-64 Vesuvius AppImage. The numerical code and its
original dynamic libraries are reused. The original extraction must remain in
place for the sidecar to resolve those libraries.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

LAUNCHER = "c1e0ca2ea1616967f6da5907c60ea3fe114e840834154ccde758856f85510517"
ORIGINAL = "d724cf0cc6940d7c959e36c73ed1a9a977d3b90bab60fc97d519fe370cc63f38"
PREVIEW = "8314a0a2c50de54a20255d408e67e71fb76e3b87e9a514647860f4f4767f17ad"
# In this build .rodata at file offset 0x17f80 is .LC238. Its sole reference
# is main's initialization of HeatCfg immediately before save_uv_heatmaps.
HEAT_CFG = 0x17F80


def build(app_run, dest):
    src = app_run.resolve().parent
    if sha256((src / "AppRun").read_bytes()).hexdigest() != LAUNCHER:
        raise ValueError("unexpected AppRun")
    binary = bytearray((src / "usr/bin/flatboi").read_bytes())
    if sha256(binary).hexdigest() != ORIGINAL:
        raise ValueError("unexpected Flatboi build")
    if struct.unpack_from("<4I", binary, HEAT_CFG) != (2048, 8, 1, 9):
        raise ValueError("unexpected HeatCfg defaults")
    struct.pack_into("<I", binary, HEAT_CFG, 64)
    if sha256(binary).hexdigest() != PREVIEW:
        raise ValueError("unexpected generated binary")
    lib = src / "usr/lib"
    if not (lib / "ld-linux-x86-64.so.2").is_file():
        raise ValueError("bundled runtime loader missing")
    dest = dest.absolute()
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "install"
        (stage / "usr/bin").mkdir(parents=True)
        shutil.copy2(src / "AppRun", stage / "AppRun")
        target = stage / "usr/bin/flatboi"
        target.write_bytes(binary)
        target.chmod(0o755)
        (stage / "usr/lib").symlink_to(lib, target_is_directory=True)
        stage.rename(dest)
    return dest / "AppRun"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app_run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(build(args.app_run, args.destination))
