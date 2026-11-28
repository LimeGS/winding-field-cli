#!/usr/bin/env bash
# This host's share of the 175A main-sheet run, after host-setup.sh. Everything is detached
# (setsid nohup): it survives the ssh session.
#
#   bash host-run.sh plan                      levels of this host for SHARD, cores, RAM, suggested J
#   SHARD=0-1/5 J=40 bash host-run.sh start    extract + flatten (resumable: run it again)
#   bash host-run.sh status                    one line per level, load, memory, disk
#   bash host-run.sh stop                      no new levels start; running ones finish
#   bash host-run.sh upload                    rolling upload of finished levels to HF; needs the
#                                              token in $R/hf-token (mode 600; never printed)
# R=/workspace/175a by default. SHARD=i/n as in extract-flatten.sh (0-1/5 = 2 of every 5 levels),
# or LIST=file with this host's W values instead of a shard.
set -euo pipefail
R=${R:-/workspace/175a}
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT="$R/out"
export PATH="$R/venv/bin:$PATH" WINDING_FLATBOI_CACHE="$R/flatboi-cache" HF_HOME="$R/hf-home"
SHARD=${SHARD:-0/1}
REPO=${REPO:-LimeGS/175A-fine-winding-field}; PREFIX=${PREFIX:-flattened}

facts() {
  python3 - <<'PY'
import os, subprocess
allowed = os.sched_getaffinity(0)
cores = set()
for line in subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], capture_output=True, text=True).stdout.splitlines():
    if not line.startswith("#"):
        cpu, core, socket, node = line.split(",")[:4]
        if int(cpu) in allowed:
            cores.add((socket, core))
mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
print(f"cpus allowed {len(allowed)}, physical cores {len(cores)}, MemTotal {mem['MemTotal'] / 1048576:.0f} GiB, "
      f"MemAvailable {mem['MemAvailable'] / 1048576:.0f} GiB")
print(f"limits: one level per physical core -> {len(cores)}; 20 GiB per level -> {int(mem['MemAvailable'] / 1048576 / 20)}")
PY
  df -h "$R" | tail -1
}

case "${1:-}" in
  plan)
    facts
    DRY=1 J=1 SHARD="$SHARD" LIST="${LIST:-}" bash "$PKG/extract-flatten.sh" "$R/levels" "$OUT" | head -4
    echo "suggested J: the smaller of the levels of this host and the two limits above; pass it as J=..."
    ;;
  start)
    : "${J:?set J (see: bash host-run.sh plan)}"
    [ -f "$R/marks/levels" ] || { echo "host-setup.sh has not finished" >&2; exit 1; }
    mkdir -p "$OUT"
    if pgrep -f "extract-flatten.sh $R/levels" >/dev/null; then echo "already running" >&2; exit 1; fi
    echo "$(date -u +%FT%TZ) start SHARD=$SHARD LIST=${LIST:-} J=$J commit $(git -C "$R/cli" rev-parse HEAD)" >> "$R/launches.log"
    PUBLISHED="$R/levels/published-obj.json" J="$J" SHARD="$SHARD" LIST="${LIST:-}" PITCH_UM=34.56 \
      setsid nohup bash "$PKG/extract-flatten.sh" "$R/levels" "$OUT" >> "$R/run.log" 2>&1 < /dev/null &
    # Metrics once a minute (read-only): load, memory, disk, processes. For the timing report.
    if ! pgrep -f "175a-metrics-loop" >/dev/null; then
      setsid nohup bash -c 'while :; do : 175a-metrics-loop
        echo "$(date -u +%FT%TZ) load $(cut -d" " -f1-3 /proc/loadavg) avail_gib $(awk "/MemAvailable/ {printf \"%d\", \$2 / 1048576}" /proc/meminfo) disk_free_gib $(df -BG --output=avail "'"$R"'" | tail -1 | tr -dc 0-9) slim_procs $(pgrep -c -f "[f]latboi " || true) cli_procs $(pgrep -c -f "[w]inding-field " || true)"
        sleep 60; done' >> "$R/metrics.log" 2>&1 < /dev/null &
    fi
    sleep 3; tail -5 "$R/run.log"
    ;;
  status)
    python3 "$PKG/summary.py" "$OUT" || true
    tail -3 "$OUT/progress.log" 2>/dev/null || true
    tail -1 "$R/metrics.log" 2>/dev/null || true
    [ -f "$OUT/STOP" ] && echo "STOP is set"; [ -f "$OUT/ALL_DONE" ] && echo "ALL_DONE $(cat "$OUT/ALL_DONE")"
    pgrep -f "upload_levels.py" >/dev/null && echo "uploader running" || echo "uploader not running"
    ;;
  stop)
    mkdir -p "$OUT"; date -u +%FT%TZ > "$OUT/STOP"; echo "STOP set: no new levels start (remove $OUT/STOP to allow them again)"
    ;;
  upload)
    [ -s "$R/hf-token" ] || { echo "put the HF write token in $R/hf-token (chmod 600)" >&2; exit 1; }
    chmod 600 "$R/hf-token"
    if pgrep -f "upload_levels.py" >/dev/null; then echo "uploader already running" >&2; exit 1; fi
    HF_TOKEN="$(cat "$R/hf-token")" setsid nohup "$R/boot/bin/python" "$PKG/upload_levels.py" "$OUT" \
      --repo "$REPO" --prefix "$PREFIX" >> "$R/upload.log" 2>&1 < /dev/null &
    sleep 2; echo "uploader started (log: $R/upload.log)"
    ;;
  *) sed -n 2,13p "${BASH_SOURCE[0]}"; exit 2 ;;
esac
