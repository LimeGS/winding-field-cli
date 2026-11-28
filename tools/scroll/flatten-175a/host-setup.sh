#!/usr/bin/env bash
# Rented CPU host for the 175A main-sheet run (Ubuntu 22.04/24.04, root, no GPU needed).
# Installs the CLI at one commit with the repository's own recipe (tools/install-runtime.sh cpu,
# the one used on the Hetzner for W -66), provisions Flatboi, downloads the converged field
# (public HF dataset, no token), and writes the 98 level configs (the published requests; no tile-ranges index, as on the Hetzner).
# The field download runs in the background while the CLI builds.
# Idempotent: after a failure, run the same command again; finished steps are skipped.
#
#   COMMIT=<winding-field-cli main sha, 40 hex> bash host-setup.sh      # root dir: R=/workspace/175a
# Next: bash host-run.sh (calibration and launch). Log: $R/setup.log
set -euo pipefail
: "${COMMIT:?set COMMIT to the CLI main commit (40 hex)}"
R=${R:-/workspace/175a}
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FIELD_SHA=28ba38d31b2acd114d3df4ae26a7db4b97e0c565adbb219a250240862f0cfab7   # CHECKPOINT.json, run2 sweep 10
FIELD_BYTES=40850286126; FIELD_FILES=4172                                    # the Hetzner download of 2026-11-28
export DEBIAN_FRONTEND=noninteractive
mkdir -p "$R/marks" "$R/wheels"; cd "$R"
exec > >(tee -a "$R/setup.log") 2>&1
step() { echo "=== $(date -u +%FT%TZ) $*"; }
done_() { [ -f "$R/marks/$1" ]; }
mark() { date -u +%FT%TZ > "$R/marks/$1"; }

step "facts"
. /etc/os-release; echo "os: $PRETTY_NAME"
[[ "$ID" == ubuntu && ( "$VERSION_ID" == 24.04 || "$VERSION_ID" == 22.04 ) ]] || { echo "needs Ubuntu 22.04 or 24.04" >&2; exit 1; }
echo "nproc: $(nproc)   cgroup v2 cpu.max: $(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo -)   v1 quota/period: $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null || echo -)/$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2>/dev/null || echo -)"
lscpu | grep -E 'Model name|Socket|Core\(s\)|Thread|NUMA node' || true
echo "memory limit: $(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo -)"
free -g | sed -n 1,2p; df -h "$R" | tail -1

if ! done_ apt; then
  step "apt packages (build headers for vc_reader; libraries the Flatboi AppImage loads from the host)"
  apt-get update
  apt-get install -y --no-install-recommends ca-certificates git rsync python3 python3-venv util-linux
  mark apt
fi

if ! done_ clone; then
  step "CLI checkout at $COMMIT"
  [ -d "$R/cli/.git" ] || git clone https://github.com/LimeGS/winding-field-cli.git "$R/cli"
  git -C "$R/cli" fetch origin "$COMMIT" 2>/dev/null || git -C "$R/cli" fetch origin
  git -C "$R/cli" checkout --detach "$COMMIT"
  [ "$(git -C "$R/cli" rev-parse HEAD)" = "$COMMIT" ] || { echo "checkout is not $COMMIT" >&2; exit 1; }
  mark clone
fi

if ! done_ apt2; then
  step "apt packages of the repository + Flatboi host libraries"
  # shellcheck disable=SC2046
  apt-get install -y --no-install-recommends $(grep -v '^python3.12' "$R/cli/tools/ubuntu-packages.txt") \
    libglx0 libglvnd0 libx11-6 libxcb1 libfreetype6 libfontconfig1 libgmp10 libexpat1 zlib1g libuuid1 \
    libcom-err2 libgpg-error0
  mark apt2
fi

if [[ ! -x "$R/boot/bin/uv" ]]; then
  step "bootstrap venv: uv and huggingface_hub"
  python3 -m venv "$R/boot"
  "$R/boot/bin/python" -m pip install --quiet --upgrade pip 'uv==0.13.9' 'huggingface_hub>=1.0'
fi
export UV="$R/boot/bin/uv" UV_PYTHON_INSTALL_DIR="$R/boot/python" UV_CACHE_DIR="$R/boot/uv-cache"

# Field download in the background (network bound), while the CLI builds (CPU bound).
if ! done_ field; then
  step "field download starts in the background (log: $R/field-download.log)"
  cat > "$R/dl.py" <<PY
import sys, time
from huggingface_hub import snapshot_download
t = time.time()
for attempt in range(6):   # resumes: finished files are kept
    try:
        snapshot_download("LimeGS/175A-fine-winding-field", repo_type="dataset",
                          allow_patterns=["field-run2-final/*"], local_dir="$R/field", max_workers=32,
                          token=False)   # anonymous on purpose: the dataset is public
        break
    except Exception as error:
        print(f"download attempt {attempt + 1} failed: {type(error).__name__}: {error}", flush=True)
        time.sleep(20)
else:
    sys.exit(1)
print(f"download ok in {time.time() - t:.0f} s", flush=True)
PY
  # One download at a time: a rerun of this script waits for the one already running.
  if ! pgrep -f "$R/dl.py" >/dev/null && ! done_ field-downloaded; then
    ( HF_HOME="$R/hf-home" setsid nohup "$R/boot/bin/python" "$R/dl.py" >> "$R/field-download.log" 2>&1 < /dev/null \
        && date -u +%FT%TZ > "$R/marks/field-downloaded" ) &
  fi
fi

if ! done_ install; then
  step "install-runtime.sh cpu (builds vc_reader; several minutes)"
  ( cd "$R/cli" && bash tools/install-runtime.sh cpu "$R/venv" "$R/lasagna-venv" all "$R/wheels" )
  mark install
fi
export PATH="$R/venv/bin:$PATH" WINDING_FLATBOI_CACHE="$R/flatboi-cache" HF_HOME="$R/hf-home"
if ! done_ flatboi; then
  step "Flatboi provision"
  "$R/venv/bin/python" -m winding_field.flattening.flatboi --provision
  mark flatboi
fi
step "doctor and flags"
winding-field doctor
HELP=$(winding-field scroll render-ct --help)
for flag in --main-sheet-only --extra-surface-seconds --surface-time-limit --no-ct-texture; do
  grep -q -- "$flag" <<<"$HELP" || { echo "this CLI has no render-ct $flag" >&2; exit 1; }
done
APP=$("$R/venv/bin/python" -c "
from winding_field.flattening import flatboi
from winding_field.flattening.patches import check_flatboi
print(check_flatboi(str(flatboi.resolve_app_run(offline=True)), 'historical')['app_run'])")   # fails here if a host library is missing
echo "flatboi runtime: $APP"

if ! done_ field; then
  step "waiting for the field download"
  sleep 2; while pgrep -f "$R/dl.py" >/dev/null; do sleep 5; done; sleep 1
  done_ field-downloaded || { tail -5 "$R/field-download.log"; echo "field download failed; rerun this script" >&2; exit 1; }
  tail -1 "$R/field-download.log"
  F="$R/field/field-run2-final"
  got=$(sha256sum "$F/field/CHECKPOINT.json" | cut -d' ' -f1)
  [ "$got" = "$FIELD_SHA" ] || { echo "CHECKPOINT.json sha256 $got is not the converged field $FIELD_SHA" >&2; exit 1; }
  python3 - "$F" "$FIELD_BYTES" "$FIELD_FILES" <<'PY'
import json, sys
from pathlib import Path
root, want_bytes, want_files = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
files = [p for p in root.rglob("*") if p.is_file() and ".cache" not in p.parts and p.name != ".writer.lock"]
size = sum(p.stat().st_size for p in files)
chunks = json.loads((root / "field" / "CHECKPOINT.json").read_bytes())["chunks"]
bad = [
    label
    for label, chunk in chunks.items()
    if not (root / "field" / chunk["path"]).is_file()
    or (root / "field" / chunk["path"]).stat().st_size != chunk["bytes"]
]
print(f"field: {len(files)} files, {size} bytes, {len(chunks)} chunks in CHECKPOINT.json, {len(bad)} missing or short")
if bad:
    sys.exit(f"incomplete download: chunks {bad[:5]} are missing or have the wrong size")
if (len(files), size) != (want_files, want_bytes):
    print(f"WARNING: expected {want_files} files and {want_bytes} bytes (the Hetzner download); check before trusting this copy")
PY
  : > "$F/field/.writer.lock"     # the HF upload has no lock file; extraction needs it (empty)
  mark field
fi

if ! done_ levels; then
  step "level configs (98 levels, W -127..-30) and the sha256 of the published OBJs"
  "$R/venv/bin/python" -I "$PKG/configs_175a.py" "$R/field/field-run2-final/field/CHECKPOINT.json" "$R/levels"
  # Public tree API, no token. If it fails the run goes on without the comparison.
  "$R/boot/bin/python" "$PKG/published_obj.py" "$R/levels/published-obj.json" || echo "WARNING: no published OBJ hashes; the OBJ comparison is skipped"
  mark levels
fi
step "setup complete: $(ls "$R/levels/configs" | wc -l) configs; next: bash $PKG/host-run.sh"
