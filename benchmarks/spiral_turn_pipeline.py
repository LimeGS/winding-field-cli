"""Paired wall-clock throughput and sampled process-tree memory on a spiral lot."""

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import psutil

from winding_field.util import atomic_json


def gpu_mib(pids):
    try:
        reply = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        rows = [line.split(",") for line in reply.stdout.splitlines()]
        return sum(int(mib) for pid, mib in rows if int(pid) in pids)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def run(out, mode, args):
    out.mkdir()
    target = out / "sheets"
    cmd = [
        sys.executable,
        "-m",
        "winding_field",
        "export-sheets",
        "--mesh-bundle",
        args.spiral,
        "--source",
        args.ct,
        "--output",
        str(target),
        *args.export_args,
        "--turn-timings",
    ]
    if mode == "pipeline":
        cmd += ["--turn-pipeline"]
        if args.prep_workers is not None:
            cmd += ["--turn-prep-workers", str(args.prep_workers)]
    has_gpu = shutil.which("nvidia-smi")
    rss_peak, vram_peak = 0, None
    started = time.monotonic()
    with (out / "cli.log").open("w") as log, subprocess.Popen(cmd, stdout=log, stderr=log) as child:
        root = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                procs = [root, *root.children(recursive=True)]
                rss = 0
                for proc in procs:
                    try:
                        rss += proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                rss_peak = max(rss_peak, rss)
                vram = gpu_mib({p.pid for p in procs}) if has_gpu else None
                if vram is not None:
                    vram_peak = max(vram_peak or 0, vram)
            except psutil.NoSuchProcess:
                pass
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        if child.returncode:
            raise RuntimeError(f"{cmd[3]} exited {child.returncode}; see {log.name}")
    wall = time.monotonic() - started
    sheets = json.loads((target / "SHEETS.json").read_bytes())
    if sheets["status"] != "SHEETS_READY" or not all(
        level["usable_render"] for level in sheets["levels"].values()
    ):
        raise ValueError(f"incomplete CT export in {target}")
    trace = json.loads((target / "TURN-TIMINGS.json").read_bytes())
    if trace["mode"] != mode:
        raise ValueError(f"expected {mode}, observed {trace['mode']}; select a multi-turn input")
    first = min(
        trace["turns"][name]["ct" if mode == "pipeline" else "flatten_and_render"]["end"]
        for name in sheets["levels"]
    )
    return dict(
        mode=mode,
        wall_s=wall,
        first_sheet_from_export_start_s=first,
        turns_per_hour=3600 * len(sheets["levels"]) / wall,
        turns=list(sheets["levels"]),
        process_tree_peak_rss_bytes=rss_peak,
        process_tree_peak_gpu_mib=vram_peak,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spiral", required=True)
    parser.add_argument("--ct", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--prep-workers", type=int)
    parser.add_argument("export_args", nargs=argparse.REMAINDER, help="after --, e.g. --level 2")
    args = parser.parse_args()
    if args.pairs < 1 or (args.prep_workers is not None and args.prep_workers < 1):
        parser.error("positive pair and worker counts required")
    if args.export_args[:1] == ["--"]:
        args.export_args = args.export_args[1:]
    args.output.mkdir(parents=True, exist_ok=False)
    runs = []
    for pair in range(args.pairs):
        modes = ["sequential", "pipeline"]
        if pair % 2:
            modes.reverse()
        for mode in modes:
            row = run(args.output / f"{pair + 1}-{mode}", mode, args)
            if runs and runs[0]["turns"] != row["turns"]:
                raise ValueError("turn selection changed between runs")
            runs.append(row)
            atomic_json(args.output / "results.json", {"runs": runs})
    medians = {
        mode: statistics.median(r["wall_s"] for r in runs if r["mode"] == mode) for mode in modes
    }
    result = dict(
        runs=runs, median_wall_s=medians, speedup=medians["sequential"] / medians["pipeline"]
    )
    atomic_json(args.output / "results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
