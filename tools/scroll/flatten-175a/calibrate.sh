#!/usr/bin/env bash
# Memory-bandwidth calibration with the W -66 main-sheet SLIM solve (the Hetzner benchmark):
# K solves at once, one per physical core, spread evenly over the NUMA nodes, N iterations.
# Hetzner reference (2 channels DDR4): alone 15.2 s/iteration; 4 at once 19.6; 6 at once 23.
#
#   bash calibrate.sh K [N]        e.g. 1, then half the levels of this host, then all of them
# Needs $R/bw-test/{inputmesh.obj,kpinned.sh,stamp.py} (copied from the Hetzner) and the
# Flatboi runtime of host-setup.sh. About 17 GiB of RAM and 0.7 GB of disk per solve.
# Prints the run log (median/min/max s per iteration and peak RSS per solve).
set -euo pipefail
R=${R:-/workspace/175a}
K=${1:?K}; N=${2:-6}
APP=$(ls -d "$R"/flatboi-cache/*/squashfs-root/AppRun | head -1)
CPUS=$(python3 - "$K" <<'PY'
import os, subprocess, sys
want, allowed = int(sys.argv[1]), os.sched_getaffinity(0)
nodes, seen = {}, set()
for line in subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET,NODE"], capture_output=True, text=True).stdout.splitlines():
    if line.startswith("#"):
        continue
    cpu, core, socket, node = line.split(",")[:4]
    if int(cpu) in allowed and (socket, core) not in seen:   # first thread of each physical core
        seen.add((socket, core))
        nodes.setdefault(node, []).append(int(cpu))
order, lists = [], list(nodes.values())
for i in range(max(map(len, lists))):
    order += [cpus[i] for cpus in lists if i < len(cpus)]
if want > len(order):
    sys.exit(f"K={want} is more than the {len(order)} physical cores allowed here")
print(",".join(map(str, order[:want])))
PY
)
OUTDIR="$R/calibration/K$K-$(date -u +%H%M%S)"; mkdir -p "$OUTDIR"
echo "K=$K N=$N cpus=$CPUS out=$OUTDIR"
( cd "$R/bw-test" && bash ./kpinned.sh "$APP" "$CPUS" "$N" "$OUTDIR" )
cat "$OUTDIR/run.log"
