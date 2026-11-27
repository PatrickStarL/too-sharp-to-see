"""Control for the formal F2 run: does the illusion effect come from the letter region, or from the
whole-image redraw changing the rest of the scene?

2 x 2 built from images that already exist (formal_camo.py), no new diffusion:

                           rest of scene original        rest of scene redrawn
  letter region painted    formal-paint_sd15             formal-mix-paintin_sd15   (new)
  letter region redrawn    formal-mix-camoin_sd15 (new)  formal-i2i0.7_sd15

Each new image mixes the paint and illusion image of the same scene, letter, seed and level:
  out = R * inner + (1 - R) * outer
R is one fixed region: the union of all 10 letter masks (blurred as in the overlay), grown by GROW and
feathered by FEATHER. It is the same for every letter and level, level 0 included, so the seam
between the two sources carries no letter identity.

Steps (from f2/):
  python formal_mix.py make        # CPU; -> data/f2/formal-mix-*_sd15, out/formal_mix/region.png, sheet.jpg
  python formal_camo.py check formal-mix-camoin_sd15 formal-mix-paintin_sd15
  python eval_f2.py <name>; python qc_report.py <name>; python semantic.py <name>    (both names)
  python formal_mix.py analyze     # -> out/formal_mix/report.txt, levels.png
"""
import argparse
import sys
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from common import DATA, LETTERS, QC_OUT, SIZE, mask, read_meta, write_meta
from formal_camo import AMP_ILLUSION, F_SCENES, NAMES, load_cond
from method_overlay import BLUR

MIX = {  # name: (inner source, outer source)
    "formal-mix-camoin_sd15": ("illusion", "paint"),
    "formal-mix-paintin_sd15": ("paint", "illusion"),
}
# 2 x 2 cells: condition label -> (method folder, letter region, rest of scene)
CELLS = {
    "paint": (NAMES["paint"], "painted", "original"),
    "camo-in": ("formal-mix-camoin_sd15", "redrawn", "original"),
    "paint-in": ("formal-mix-paintin_sd15", "painted", "redrawn"),
    "illusion": (NAMES["illusion"], "redrawn", "redrawn"),
}
GROW = 0.04      # fraction of image size added around the union of letter halos
FEATHER = 0.02   # Gaussian sigma of the seam, fraction of image size
HALO = 0.05      # mask value that counts as "inside the letter halo"
OUT = QC_OUT / "formal_mix"


def region():
    u = np.max([mask(L, blur=BLUR) for L in LETTERS], axis=0) > HALO
    grown = distance_transform_edt(~u) <= GROW * SIZE
    return np.clip(gaussian_filter(grown.astype(np.float32), FEATHER * SIZE), 0, 1)


def make():
    R = region()[..., None]
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray((R[..., 0] * 255).round().astype(np.uint8)).save(OUT / "region.png")
    src = {c: {r["file"]: r for r in read_meta(DATA / NAMES[c])} for c in NAMES}
    for name, (inner, outer) in MIX.items():
        out, rows = DATA / name, []
        out.mkdir(parents=True, exist_ok=True)
        for f, r in sorted(src["paint"].items()):
            if r["scene"] not in F_SCENES:
                continue
            a = np.asarray(Image.open(src[inner][f]["path"]).convert("RGB"), np.float32)
            b = np.asarray(Image.open(src[outer][f]["path"]).convert("RGB"), np.float32)
            Image.fromarray((R * a + (1 - R) * b).round().clip(0, 255).astype(np.uint8)).save(out / f)
            rows.append(dict(file=f, method=name, scene=r["scene"], letter=r["letter"], seed=r["seed"],
                             level=r["level"], param=r["param"], param_name=r["param_name"], base=r["base"]))
        write_meta(rows, out)
        print(f"{name}: {len(rows)} images", flush=True)
    sheet()


def sheet(groups=(("forest", "R", 0), ("forest", "S", 3), ("snow", "A", 1)), levels=(0, 3, 4, 5), t=180):
    """Rows: the 4 cells for each example group; columns: levels. For an eye check of the seams."""
    from PIL import ImageDraw
    pad, lab = 4, 120
    rows = [(g, c) for g in groups for c in CELLS]
    im = Image.new("RGB", (lab + len(levels) * (t + pad), len(rows) * (t + pad) + 24), "white")
    d = ImageDraw.Draw(im)
    for j, L in enumerate(levels):
        d.text((lab + j * (t + pad) + 4, 4), f"level {L}", fill="black")
    for i, ((scene, letter, seed), c) in enumerate(rows):
        y = 24 + i * (t + pad)
        d.text((4, y + 4), f"{scene} {letter} k{seed}\n{c}", fill="black")
        for j, L in enumerate(levels):
            p = DATA / CELLS[c][0] / f"{scene}_{letter}_k{seed}_L{L}.png"
            im.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (lab + j * (t + pad), y))
    im.save(OUT / "sheet.jpg", quality=85)


def mcnemar(a, b):
    from scipy.stats import binomtest
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    return n10, n01, (binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0)


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for c, (name, _, _) in CELLS.items() for r in load_cond(name, c)]
    key = lambda r: (r["scene"], r["letter"], r["seed"], r["level"])  # noqa: E731
    by = {c: {key(r): r for r in rows if r["cond"] == c} for c in CELLS}
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Letter region R: union of all letter halos (mask > {HALO}), grown {GROW} and feathered {FEATHER} "
        f"of the image size; mean R = {region().mean():.2f}")
    say("Cells: " + "; ".join(f"{c} = letter region {lr}, rest {rest} ({n})" for c, (n, lr, rest) in CELLS.items()))

    say("\n1. Accuracy by level (both scenes; median ideal v in brackets)")
    for view in ("native", "px32"):
        say(f"   {view}")
        for c in CELLS:
            cells = []
            for L in range(7):
                s = [r for r in by[c].values() if r["level"] == L]
                cells.append(f"{np.mean([r[view] for r in s]):.2f} [{np.median([r['v'] for r in s]):+.2f}]")
            say(f"     {c:9s} " + "  ".join(cells))

    def block(title, keep):
        ks = sorted(k for k in by["paint"] if keep(k) and all(k in by[c] for c in CELLS))
        say(f"\n{title}: {len(ks)} images per cell")
        for view in ("native", "px32"):
            acc = {c: np.array([by[c][k][view] for k in ks], bool) for c in CELLS}
            say(f"   {view:6s} letter painted: original {acc['paint'].mean():.2f}  redrawn rest "
                f"{acc['paint-in'].mean():.2f}   |   letter redrawn: original {acc['camo-in'].mean():.2f}  "
                f"redrawn rest {acc['illusion'].mean():.2f}")
            for lab, x, y in (("letter region, rest original ", "paint", "camo-in"),
                              ("letter region, rest redrawn  ", "paint-in", "illusion"),
                              ("rest of scene, letter painted", "paint", "paint-in"),
                              ("rest of scene, letter redrawn", "camo-in", "illusion")):
                n10, n01, p = mcnemar(acc[x], acc[y])
                say(f"        effect of {lab}: {x} {acc[x].mean():.2f} -> {y} {acc[y].mean():.2f}  "
                    f"({n10} vs {n01} discordant, McNemar p = {p:.2g})")

    lvl = {r["level"]: r["amp"] for r in rows}
    strong = [L for L, a in lvl.items() if AMP_ILLUSION[0] <= a <= AMP_ILLUSION[1]]
    block(f"2. 2 x 2 at the illusion amplitudes (levels {strong}), both scenes", lambda k: k[3] in strong)
    block("3. Same, forest only", lambda k: k[3] in strong and k[0] == "forest")
    block("4. Same, snow only", lambda k: k[3] in strong and k[0] == "snow")

    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    plot(by)


def plot(by):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"paint": ("#2a78d6", "-", "o"), "paint-in": ("#2a78d6", "--", "s"),
             "camo-in": ("#d6338a", "-", "o"), "illusion": ("#d6338a", "--", "s")}
    label = {c: f"letter {lr}, rest {rest}" for c, (_, lr, rest) in CELLS.items()}
    amps = sorted({r["amp"] for r in by["paint"].values()})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, view in zip(axes, ("native", "px32")):
        for c, (col, ls, mk) in style.items():
            acc = defaultdict(list)
            for r in by[c].values():
                acc[r["amp"]].append(r[view])
            ax.plot(amps, [np.mean(acc[a]) for a in amps], ls, color=col, marker=mk, ms=6, lw=2, label=label[c])
        ax.axhline(0.25, ls=":", c="gray", lw=1)
        ax.axvspan(*AMP_ILLUSION, color="0.92", zorder=0)
        ax.set(xlabel="overlay amplitude", title=f"Qwen2-VL-2B, {'native' if view == 'native' else '32 px'} view",
               ylim=(0, 1.03))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("accuracy (4-way, calibrated)")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "levels.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "sheet", "analyze"])
    args = ap.parse_args()
    {"make": make, "sheet": sheet, "analyze": analyze}[args.cmd]()


if __name__ == "__main__":
    sys.exit(main())
