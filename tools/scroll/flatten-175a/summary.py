"""One line per level of an extract-flatten.sh output folder. Read-only.

Usage: python3 summary.py OUT [--json]
Columns: W, state (DONE/SHORT/FAILED/running), status and coverage of the main sheet from
LEVEL.json, what was skipped, TIFXYZ shape and scale, minutes (extract, flatten), uploaded.
"""

import json
import re
import sys
from pathlib import Path


def level(d):
    row = dict(W=int(d.name[1:]), state="running", uploaded=(d / "UPLOADED").exists())
    for name in ("FAILED", "SHORT", "DONE"):
        if (d / name).exists():
            row["state"] = name if name != "DONE" or not (d / "SHORT").exists() else "SHORT"
    if (d / "FAILED").exists():
        row["state"], row["why"] = "FAILED", (d / "FAILED").read_text().strip()
    row["meshdiff"] = (d / "MESHDIFF").exists()
    if (d / "TIMES").exists():
        times = dict(part.split("=", 1) for part in (d / "TIMES").read_text().split())
        row["extract_min"] = round(int(times["extract_s"]) / 60, 1)
        row["flatten_min"] = round(int(times["flatten_s"]) / 60, 1)
        row["exit"] = int(times["exit"])
    path = d / "flat" / "LEVEL.json"
    if path.exists():
        doc = json.loads(path.read_text())
        row["status"] = doc.get("status")
        row["coverage"] = doc.get("coverage_fraction")
        row["main_coverage"] = doc.get("selected_coverage_fraction")
        skipped = (doc.get("sheet_flatten") or {}).get("skipped") or {}
        row["skipped_pieces"], row["skipped_faces"] = skipped.get("pieces"), skipped.get("faces")
    for meta in sorted((d / "flat").glob("component-*/tifxyz/meta.json")):
        doc = json.loads(meta.read_text())
        row["shape_yx"], row["scale"] = doc.get("shape_yx"), doc.get("scale")
        row["tifxyz_mb"] = round(sum(p.stat().st_size for p in meta.parent.iterdir()) / 1e6)
    return row


def main(out, as_json=False):
    levels = [d for d in Path(out).iterdir() if d.is_dir() and re.fullmatch(r"W-?\d+", d.name)]
    rows = [level(d) for d in sorted(levels, key=lambda d: int(d.name[1:]))]
    if as_json:
        print(json.dumps(rows, indent=1))
        return
    count = {}
    for row in rows:
        count[row["state"]] = count.get(row["state"], 0) + 1
        fmt = lambda v: "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
        print(
            f"W{row['W']:>5} {row['state']:<8} {fmt(row.get('status')):<9} main {fmt(row.get('main_coverage')):<7} "
            f"all {fmt(row.get('coverage')):<7} skipped {fmt(row.get('skipped_pieces')):>6} "
            f"shape {fmt(row.get('shape_yx')):<14} scale {fmt(row.get('scale')):<12} "
            f"ext {fmt(row.get('extract_min')):>6} flat {fmt(row.get('flatten_min')):>6} min "
            f"{'uploaded' if row['uploaded'] else ''} {'MESHDIFF' if row['meshdiff'] else ''} {row.get('why', '')}"
        )
    print(
        " ".join(f"{k}={v}" for k, v in sorted(count.items())),
        f"total={len(rows)}",
        f"uploaded={sum(r['uploaded'] for r in rows)}",
        f"meshdiff={sum(r['meshdiff'] for r in rows)}",
    )


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--json"]
    if len(args) != 1:
        raise SystemExit(__doc__)
    main(args[0], "--json" in sys.argv)
