#!/usr/bin/env bash
# Extract + flatten every W level of a finished 175A field: TIFXYZ of the MAIN SHEET only
# (--main-sheet-only: the small islands stay in the extracted mesh, unflattened), no CT texture.
# One process per level (each uses one core), J levels in flight on this host, split evenly
# over the NUMA nodes and pinned to their node's CPUs (memory then comes from that node by
# first touch; no numactl or extra privileges needed in a container).
# Resumable: rerun the same command. A level that fails leaves W<w>/FAILED and its log; the
# others go on.
#
# Usage:
#   J=98 [SHARD=0/2] [W_FROM=-127 W_TO=-30] [PITCH_UM=34.56] [LIMIT_S=43200] [RANGES=field-ranges.json] \
#     [PUBLISHED=published-obj.json] \
#     ./extract-flatten.sh LEVELDIR OUT
#   LEVELDIR = output of levels_175a.py (LEVELS.json, configs/W*.json)
#   SHARD=i/n  this host takes every n-th level (by W order, offset i): hosts get an even mix.
#              i may be a list or range for uneven hosts: SHARD=0-3/11 takes 4 of every 11
#              levels (e.g. three hosts with 16, 16 and 12 memory channels: 0-3/11, 4-7/11, 8-10/11)
#   W_FROM/W_TO  inclusive W range, applied before the shard
#   LIST=file  this host takes exactly the W values in the file (whitespace separated), in
#              that order, instead of a shard: for hosts of different speed (small levels to
#              the slow one)
#   DRY=1  print the level list and the node plan, run nothing
# Needs CLI >= the commit with `render-ct --main-sheet-only` (and the 12 h default limit).
# Per level: wf prepared mesh (single level) -> wf scroll render-ct --no-ct-texture --main-sheet-only
#            -> delete mesh.sqlite (keep OBJ, MESH.json, decimated mesh, TIFXYZ, receipts) -> DONE.
set -euo pipefail
LEVELDIR=$(realpath "$1"); OUT=$(realpath -m "$2")
: "${J:?set J explicitly (rule: no default worker counts)}"
PITCH_UM=${PITCH_UM:-34.56}
DECIMATE=${DECIMATE:-9}
LIMIT_S=${LIMIT_S:-43200}
SHARD=${SHARD:-0/1}
W_FROM=${W_FROM:--1000000}; W_TO=${W_TO:-1000000}
CT=${CT:-https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0175A/volumes/20250521115057-8.640um-1.2m-116keV-masked.zarr}
mkdir -p "$OUT/logs"
export LEVELDIR OUT PITCH_UM DECIMATE LIMIT_S CT RANGES="${RANGES:-}" PUBLISHED="${PUBLISHED:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

one() {
  set -uo pipefail
  W=$1; D="$OUT/W$W"; L="$OUT/logs/W$W.log"
  [ -f "$D/DONE" ] && exit 0
  [ -f "$OUT/STOP" ] && exit 0      # touch OUT/STOP: no new levels start; running ones finish
  mkdir -p "$D"; rm -f "$D/FAILED"
  t0=$(date +%s)
  if [ ! -f "$D/mesh/MESH.json" ]; then
    if [ -d "$D/mesh" ]; then R=--resume; else R=; fi
    T=; [ -n "$RANGES" ] && T="--tile-ranges $RANGES"   # CLI >= #134
    winding-field prepared mesh --config "$LEVELDIR/configs/W$W.json" --output "$D/mesh" $R $T >>"$L" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "extract exit $rc" > "$D/FAILED"; echo "W$W FAILED extract (exit $rc) $(date -u +%T)"; exit 0
    fi
    # The re-extracted OBJ must be the published one (surfaces/W<w>/level.obj). A difference
    # does not stop the level: it leaves MESHDIFF, and that level's OBJ must then be kept.
    if [ -n "$PUBLISHED" ] && [ -f "$PUBLISHED" ]; then
      sha256sum "$D/mesh/level-0000.obj" | cut -d' ' -f1 > "$D/OBJ_SHA256"
      want=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], {}).get('sha256', ''))" "$PUBLISHED" "W$W")
      if [ "$(cat "$D/OBJ_SHA256")" != "$want" ]; then
        echo "published $want" > "$D/MESHDIFF"; echo "W$W MESHDIFF: the OBJ is not the published one $(date -u +%T)"
      fi
    fi
  fi
  t1=$(date +%s)
  # Same command on a rerun: a level paused at its limit is refused a larger one (identity);
  # continue it by hand with --extra-surface-seconds.
  winding-field scroll render-ct --mesh "$D/mesh" --source "$CT" --voxel-um 8.64 --level 0 \
    --render-pitch-um "$PITCH_UM" --no-ct-texture --decimate "$DECIMATE" \
    --flattening-method slim --flattening-scope sheet --main-sheet-only \
    --surface-time-limit "$LIMIT_S" --output "$D/flat" >>"$L" 2>&1
  rc=$?
  t2=$(date +%s)
  echo "extract_s=$((t1 - t0)) flatten_s=$((t2 - t1)) exit=$rc cpus=$(taskset -cp $$ | sed 's/.*: //')" > "$D/TIMES"
  if [ ! -f "$D/flat/LEVEL.json" ]; then   # paused or crashed: nothing to publish yet
    echo "render-ct exit $rc" > "$D/FAILED"; echo "W$W FAILED flatten (exit $rc) $(date -u +%T)"; exit 0
  fi
  # Exit 4 with a LEVEL.json: the level finished but under its coverage target. Its TIFXYZ
  # is written; keep it, and leave a SHORT marker so the level gets a look.
  [ $rc -eq 0 ] || echo "render-ct exit $rc (see LEVEL.json: selected_coverage_fraction)" > "$D/SHORT"
  rm -f "$D/mesh/mesh.sqlite" "$D/mesh/mesh.sqlite-journal"
  date -u +%FT%TZ > "$D/DONE"
  echo "W$W done $(date -u +%T) extract $(((t1 - t0) / 60)) min, flatten $(((t2 - t1) / 60)) min, $(du -sh "$D" | cut -f1)"
}
export -f one

# Levels of this host, then one list per NUMA node (round robin), with that node's allowed CPUs.
PLAN=$(python3 - "$LEVELDIR/LEVELS.json" "$SHARD" "$W_FROM" "$W_TO" "${LIST:-}" <<'PY'
import glob, json, os, sys
levels = sorted(json.load(open(sys.argv[1]))["W"])
part, _, n = sys.argv[2].partition("/")
n, offsets = int(n), set()
for piece in part.split(","):
    a, _, b = piece.partition("-")
    offsets.update(range(int(a), int(b or a) + 1))
lo, hi = int(sys.argv[3]), int(sys.argv[4])
assert offsets and all(0 <= i < n for i in offsets), "SHARD=i/n needs 0 <= i < n (i: 2, 0-3 or 0,5)"
mine = [w for k, w in enumerate(w for w in levels if lo <= w <= hi) if k % n in offsets]
if sys.argv[5]:
    assert sys.argv[2] == "0/1", "LIST and SHARD are alternatives"
    listed = [int(v) for v in open(sys.argv[5]).read().split()]
    unknown = sorted(set(listed) - set(levels))
    assert not unknown and len(set(listed)) == len(listed), f"LIST: unknown or repeated levels {unknown}"
    mine = [w for w in listed if lo <= w <= hi]
allowed = os.sched_getaffinity(0)
nodes = []
for path in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")):
    cpus = set()
    for part in open(path).read().strip().split(","):
        if part:
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
    cpus &= allowed
    if cpus:
        nodes.append(sorted(cpus))
if not nodes:
    nodes = [sorted(allowed)]
for k, cpus in enumerate(nodes):
    print(",".join(map(str, cpus)), " ".join(str(w) for w in mine[k::len(nodes)]))
PY
)
NODES=$(printf '%s\n' "$PLAN" | wc -l)
PER=$(((J + NODES - 1) / NODES))
echo "host plan: $(printf '%s\n' "$PLAN" | awk '{n += NF - 1} END {print n}') levels, $NODES NUMA node(s), up to $PER in flight per node (J=$J), shard $SHARD" | tee -a "$OUT/progress.log"
printf '%s\n' "$PLAN" | awk '{printf "  node %d: %d cpus, %d levels\n", NR - 1, split($1, c, ","), NF - 1}' | tee -a "$OUT/progress.log"
if [ "${DRY:-0}" = 1 ]; then printf '%s\n' "$PLAN" | cut -d' ' -f2-; exit 0; fi

pids=()
while read -r cpus levels; do
  [ -n "$levels" ] || continue
  # shellcheck disable=SC2086
  (printf '%s\n' $levels | taskset -c "$cpus" xargs -P "$PER" -I{} bash -c 'one {}' 2>&1 | tee -a "$OUT/progress.log") &
  pids+=($!)
done <<<"$PLAN"
for pid in "${pids[@]}"; do wait "$pid" || true; done

WANT=$(printf '%s\n' "$PLAN" | awk '{n += NF - 1} END {print n}')
N=0; F=0
for w in $(printf '%s\n' "$PLAN" | cut -d' ' -f2-); do
  [ -f "$OUT/W$w/DONE" ] && N=$((N + 1))
  [ -f "$OUT/W$w/FAILED" ] && F=$((F + 1))
done
echo "FINISHED: $N of $WANT levels done, $F failed" | tee -a "$OUT/progress.log"
# ALL_DONE lets upload_levels.py exit after the last batch; only when nothing is left to redo.
if [ "$WANT" -gt 0 ] && [ "$N" = "$WANT" ] && [ ! -f "$OUT/STOP" ]; then date -u +%FT%TZ > "$OUT/ALL_DONE"; fi
