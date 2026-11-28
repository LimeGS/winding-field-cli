"""Split the 98 levels between a slow host and a fast one by mesh size.

The slow host takes the smallest levels up to SHARE of all faces; the fast host takes the
rest. Both lists are written for `LIST=`: the slow one largest first, the fast one alternating
large and small, so the levels in flight at any time are a mix (steadier memory use).

Usage: python3 assign.py SHARE SLOW.txt FAST.txt        e.g. python3 assign.py 0.32 slow.txt fast.txt
Prints, per host: levels, share of the faces, W -66 units and the sum of peak memory if all
its levels were in flight at once (16.8 GiB for W -66, in proportion to the faces).
"""

import json
import sys
from pathlib import Path

UNIT = 32150024  # faces of W -66, the measured level


def main(share, slow_path, fast_path):
    faces = json.loads((Path(__file__).parent / "lists" / "level-faces.json").read_text())
    faces = {int(w): n for w, n in faces.items()}
    total, slow, taken = sum(faces.values()), [], 0
    for w in sorted(faces, key=faces.get):
        if taken + faces[w] > float(share) * total:
            break
        slow.append(w)
        taken += faces[w]
    slow.reverse()
    rest = sorted((w for w in faces if w not in slow), key=faces.get, reverse=True)
    fast = []
    while rest:
        fast.append(rest.pop(0))
        if rest:
            fast.append(rest.pop())
    for path, levels in ((slow_path, slow), (fast_path, fast)):
        Path(path).write_text(" ".join(map(str, levels)) + "\n")
        n = sum(faces[w] for w in levels)
        print(
            f"{path}: {len(levels)} levels, {n / total:.1%} of the faces, {n / UNIT:.1f} units, "
            f"{n / UNIT * 16.8:.0f} GiB if all in flight"
        )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
