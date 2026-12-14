"""Read a running Colab plan from the terminal. No GPU or CLI process is started."""

import json
import math
import shutil
from pathlib import Path
from time import monotonic


class SolverProgress:
    """Track one Colab GPU. Only use completed work and measured intervals."""

    def __init__(self, root):
        self.root = root
        plan = json.loads((root / "TILES.json").read_text())
        self.tiles = {t["id"]: t for t in plan["tiles"] if t["supported"]}
        args = plan["run_args"]
        self.windows = {}
        if "--winding-tile-size" in args and "--winding-tile-stride" in args:
            size = int(args[args.index("--winding-tile-size") + 1])
            stride = int(args[args.index("--winding-tile-stride") + 1])
            sample = int(args[args.index("--stride") + 1]) if "--stride" in args else 1
            for tid, tile in self.tiles.items():
                roi = tile["roi"]
                self.windows[tid] = math.prod(
                    1 + math.ceil(max(0, (hi - lo - 1) // sample + 1 - size) / stride)
                    for lo, hi in zip(roi[::2], roi[1::2])
                )
        self.done = {}
        self.samples = {}
        self.started = monotonic()

    @staticmethod
    def read(path):
        try:
            return json.loads(path.read_bytes())
        except (OSError, ValueError):
            return {}

    @staticmethod
    def duration(seconds):
        h, rest = divmod(int(max(0, seconds)), 3600)
        return f"{h:02d}:{rest // 60:02d}:{rest % 60:02d}"

    def snapshot(self):
        now = monotonic()
        failed, active = 0, []
        local_settings = self.read(self.root / "LOCAL_SURFACE.json")
        workspace = Path(local_settings["root"]) if local_settings else self.root
        folders = {p.name: p for p in (self.root / "tiles").glob("*")}
        if local_settings:
            folders.update({p.name: p for p in (workspace / "tiles").glob("*")})
        for tid, folder in folders.items():
            if tid not in self.tiles or tid in self.done:
                continue
            status = self.read(self.root / "status" / f"{tid}.json")
            if status.get("status") == "DONE":
                self.done[tid] = status["seconds"]
                continue
            state = self.read(folder / "RUN.json")
            if state.get("status") != "RUNNING":
                failed += status.get("status") == "FAILED"
                continue
            stage = state.get("active_stage", "starting")
            active.append(("Active tile", f"{tid} · {stage}"))
            info = self.read(folder / "winding-surface-source" / "PROGRESS.json")
            phase = info.get("phase")
            if stage == "fibres":
                data = self.read(folder / "fibres" / "STATUS.json")
                if data.get("blocks_total"):
                    active.append(
                        (
                            "Fiber blocks saved",
                            f"{data.get('blocks_committed', 0):,} / {data['blocks_total']:,}",
                        )
                    )
                continue
            if stage == "field":
                data = self.read(folder / "field" / "STATUS.json")
                if data.get("total_blocks"):
                    active.append(("Solver", data.get("phase", data.get("status", "Starting"))))
                    active.append(("Sweep", data.get("active_sweep", data.get("sweep", 0))))
                    active.append(
                        ("Blocks in sweep", f"{data.get('next_block', 0)} / {data['total_blocks']}")
                    )
                    continue
                if phase != "Field constraints":
                    active.append(("Solver", "Prepare the field"))
                    continue
            if stage not in ("field", "prepare") or tid not in self.windows:
                continue
            if phase and phase != "Inference":
                count, limit = info["done"], info["total"]
                label = phase if phase != "Build maps" or count < limit else "Maps ready"
                if phase == "Verify archives":
                    active.append(("Verify archives", f"{limit} files"))
                else:
                    active.append((label, f"{count:,} / {limit:,} · {count / max(1, limit):.1%}"))
                if info.get("budget_bytes"):
                    active.append(
                        (
                            "Window cache (RAM)",
                            f"{info['ram_bytes'] / 2**30:.1f} / {info['budget_bytes'] / 2**30:.1f} GiB",
                        )
                    )
                if info.get("spill_bytes"):
                    active.append(("Window cache (disk)", f"{info['spill_bytes'] / 2**30:.1f} GiB"))
                continue
            work = self.read(folder / "winding-surface-source" / "WORK.json")
            if not work:
                continue
            n, total = len(work), self.windows[tid]
            active.append(("Surface windows", f"{n} / {total} · {n / total:.1%}"))
            timing = self.read(folder / "winding-surface-source" / "TIMING.json")
            if timing.get("adjacent_hits"):
                active.append(("Windows from the previous tile", timing["adjacent_hits"]))
            if timing.get("windows"):
                means = [
                    f"{timing[k] / timing['windows']:.2f}"
                    for k in ("read_s", "predict_s", "post_s", "write_s")
                ]
                active.append(("Read / predict / process / save (s per window)", " / ".join(means)))
                active.append(
                    ("Batch limit / writers", f"{timing['batch_limit']} / {timing['writers']}")
                )
            if n == total:
                continue
            start, initial = self.samples.setdefault(tid, (now, n))
            if n > initial and now - start >= 30 and n < total:
                pace = (now - start) / (n - initial)
                active.append(("Seconds per window", f"{pace:.1f}"))
                active.append(("Inference left on tile", self.duration((total - n) * pace)))
                if not self.done and not failed and len(self.tiles) > 1:
                    left = sum(self.windows.values()) - n
                    active.append(("All inference left (approx.)", self.duration(left * pace)))
        done, total = len(self.done), len(self.tiles)
        rows = [
            ("Tiles complete", f"{done} / {total} · {done / total:.1%}"),
            ("Failed", str(failed)),
            *active,
            ("Monitor time", self.duration(now - self.started)),
        ]
        if done and not failed and sum(self.done.values()) > 0:
            weights = self.windows or dict.fromkeys(self.tiles, 1)
            timed = sum(weights[t] for t in self.done if self.done[t] > 0)
            completed = sum(weights[t] for t in self.done)
            estimate = sum(self.done.values()) * (sum(weights.values()) - completed) / timed
            rows.append(("Stage 5 left (approx.)", self.duration(estimate)))
        elif not failed:
            rows.append(("Stage 5 left", "Wait for one complete tile."))
        rows.append(("Free disk", f"{shutil.disk_usage(self.root).free / 2**30:.1f} GiB"))
        if local_settings and workspace.is_dir():
            rows.append(("Local disk free", f"{shutil.disk_usage(workspace).free / 2**30:.1f} GiB"))
        return done, total, rows


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Folder that contains TILES.json")
    args = parser.parse_args()
    monitor = SolverProgress(args.plan)
    try:
        while True:
            done, total, rows = monitor.snapshot()
            print("\033[2J\033[H", end="")
            for label, value in rows:
                print(f"{label:28} {value}", flush=True)
            if done == total:
                break
            time.sleep(15)
    except KeyboardInterrupt:
        pass
