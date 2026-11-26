"""Check that F2 method folders follow the data standard (format only; quality is qc_report.py).

Checks: folder name; meta.csv columns; every image exists and is a 512 x 512 RGB PNG; full pilot grid
(scenes x symbols x seeds x 7 levels; symbols = 3 letters + 3 digits) with no duplicates; difficulty values increase with level and
are the same for every group at a given level; level-0 value is the smallest; base images exist.
Usage: python check_data.py overlay_sd15 [more names ...]     (exit code 1 if anything fails)
"""
import argparse
import csv
import sys
from collections import defaultdict
from itertools import product

from PIL import Image

from common import (DATA, META_COLS, N_LEVELS, PILOT_SYMBOLS, SCENES, SEEDS, SIZE, check_name,
                    read_meta)


def check(name):
    problems = []
    try:
        check_name(name)
    except ValueError as e:
        problems.append(str(e))
    meta = DATA / name / "meta.csv"
    if not meta.exists():
        return problems + [f"{meta} not found"]
    cols = next(csv.reader(open(meta)))
    if cols != META_COLS:
        return problems + [f"meta.csv columns {cols} != {META_COLS}"]
    rows = read_meta(DATA / name)

    bad_img = []
    for r in rows:
        if r["method"] != name:
            problems.append(f"row {r['file']}: method column {r['method']!r} != folder name")
            break
    for r in rows:
        p = r["path"]
        if not p.exists():
            bad_img.append(f"missing {p.name}")
            continue
        with Image.open(p) as im:
            if im.format != "PNG" or im.size != (SIZE, SIZE) or im.mode != "RGB":
                bad_img.append(f"{p.name}: {im.format} {im.size} {im.mode}")
    if bad_img:
        problems.append(f"{len(bad_img)} bad images, e.g. " + "; ".join(bad_img[:3]))

    cells = defaultdict(list)
    for r in rows:
        cells[(r["scene"], r["letter"], r["seed"], r["level"])].append(r)
    dup = [k for k, v in cells.items() if len(v) > 1]
    if dup:
        problems.append(f"{len(dup)} duplicate cells, e.g. {dup[0]}")
    want = set(product(SCENES, PILOT_SYMBOLS, SEEDS, range(N_LEVELS)))
    missing, extra = want - set(cells), set(cells) - want
    if missing:
        sc = sorted({m[0] for m in missing})
        problems.append(f"{len(missing)} of {len(want)} grid cells missing (scenes involved: {sc})")
    if extra:
        problems.append(f"{len(extra)} cells outside the pilot spec, e.g. {sorted(extra)[0]}")

    by_level = defaultdict(set)
    for r in rows:
        by_level[r["level"]].add(r["param"])
    uneven = [lv for lv, ps in by_level.items() if len(ps) > 1]
    if uneven:
        problems.append(f"levels {sorted(uneven)} use different difficulty values in different groups")
    else:
        vals = [next(iter(by_level[lv])) for lv in sorted(by_level)]
        if any(b <= a for a, b in zip(vals, vals[1:])):
            problems.append(f"difficulty values do not increase with level: {vals}")
    if len({r["param_name"] for r in rows}) > 1:
        problems.append("param_name differs between rows")

    no_base = sorted({str(r["base_path"]) for r in rows if not r["base_path"].exists()})
    if no_base:
        problems.append(f"{len(no_base)} base images missing, e.g. {no_base[0]}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    failed = False
    for name in ap.parse_args().names:
        problems = check(name)
        failed |= bool(problems)
        print(f"[{'FAIL' if problems else 'PASS'}] {name}")
        for p in problems:
            print(f"    - {p}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
