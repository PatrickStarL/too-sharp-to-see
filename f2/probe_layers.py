"""Layer probes in Qwen2-VL-2B: at which layer is the letter evidence still there, where does it get lost, and
where do the letter kinds (painted / disguised) and the views (native / 32 px) part ways?

  extract [--sets ...] [--limit N]   GPU: one forward pass per image and view with a neutral prompt (no answer
                                     options); keeps, pooled to a 4 x 4 grid of the image, the patch embedding,
                                     vision blocks 3, 7, ..., 31, the merger output and LLM layers 0, 4, ..., 28
                                     at the image tokens, plus the last token of the LLM layers.
                                     -> out/probe/feats/<set>_<view>.npz (float16; large, not for git)
  probe                              CPU: linear probe per (set, view, layer), 5-fold cross-validation grouped by
                                     base image (scene, seed): standardise -> PCA 256 -> logistic regression.
                                       painted, disguised   letter identity, levels 1-6 (10-way; also scored 4-way
                                                            on each image's own answer options, chance 0.25, to sit
                                                            next to the model's answers); shuffled-label control
                                       structure (E8)       letter present or not, L1 vs L0 twin (chance 0.5)
                                     Baseline "pixels": the 32 x 32 grayscale image itself.
                                     -> out/probe/probe.csv, report.txt
  fig                                CPU -> out/probe/fig_probe.png (+ numbers in probe.csv)
  gap                                CPU: probe vs the model's own answer, level by level, on all letter images
                                     -> out/probe/gap.csv, report_gap.txt, fig_gap.png

Views are those of eval_views.py (native, px32: 448 x 448, 256 visual tokens). The image tokens come before the
question in the chat template, so their states do not depend on the prompt; the last token does.
"""
import argparse
import csv
import time

import numpy as np

from common import DATA, LETTERS, QC_OUT, image_name, load_rgb, options_for, read_meta

OUT = QC_OUT / "probe"
SETS = {"painted": "formal-paint_sd15", "disguised": "formal-i2i0.7_sd15", "structure": "curated_gpt"}
VIEWS = ["native", "px32"]
VBLOCKS = [3, 7, 11, 15, 19, 23, 27, 31]
LLAYERS = [0, 4, 8, 12, 16, 20, 24, 28]
PROMPT = ("This image may contain a large capital letter formed by the overall pattern of the scene. "
          "Which letter is it? Answer with one letter only.")
GRID = 4


def layer_names():
    return (["pixels", "v_embed"] + [f"v{b:02d}" for b in VBLOCKS] + ["merger"]
            + [f"l{i:02d}" for i in LLAYERS] + [f"l{i:02d}_last" for i in LLAYERS])


# ------------------------------------------------------------------ GPU: features
def pool_vision(x, side):
    """Vision tokens come in 2 x 2 merge windows: (h2, w2, dh, dw). -> (GRID * GRID * D,) mean-pooled."""
    D, h2 = x.shape[-1], side // 2
    g = x.reshape(h2, h2, 2, 2, D).permute(0, 2, 1, 3, 4).reshape(side, side, D)
    k = side // GRID
    return g.reshape(GRID, k, GRID, k, D).mean((1, 3)).reshape(-1)


def pool_merged(x, side):
    D, k = x.shape[-1], side // GRID
    return x.reshape(side, side, D).reshape(GRID, k, GRID, k, D).mean((1, 3)).reshape(-1)


def extract(sets, limit):
    import torch
    from PIL import Image

    import eval_f2
    import eval_views as ev
    q = eval_f2.Qwen()
    model, proc = q.model, q.proc
    core = getattr(model, "model", model)
    visual = core.visual
    grab = {}
    hooks = [visual.blocks[0].register_forward_pre_hook(lambda m, a: grab.__setitem__("v_embed", a[0]))]
    for b in VBLOCKS:
        hooks.append(visual.blocks[b].register_forward_hook(
            lambda m, a, o, b=b: grab.__setitem__(f"v{b:02d}", o[0] if isinstance(o, tuple) else o)))
    hooks.append(visual.merger.register_forward_hook(lambda m, a, o: grab.__setitem__("merger", o)))
    img_id = model.config.image_token_id
    names = [n for n in layer_names() if n != "pixels"]
    OUT.joinpath("feats").mkdir(parents=True, exist_ok=True)
    for key in sets:
        rows = read_meta(DATA / SETS[key])
        if limit:
            rows = rows[:limit]
        for view in VIEWS:
            feats, meta, t0 = {n: [] for n in names + ["pixels"]}, [], time.time()
            for r in rows:
                img = ev.make_view(load_rgb(r["path"]), view)
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
                text = proc.apply_chat_template(msgs, add_generation_prompt=True)
                inp = proc(text=[text], images=[img], return_tensors="pt").to("cuda")
                _, gh, gw = [int(x) for x in inp["image_grid_thw"][0]]
                assert gh == gw == 32, (gh, gw)
                with torch.no_grad():
                    out = model(**inp, output_hidden_states=True)
                pos = (inp["input_ids"][0] == img_id).nonzero()[:, 0]
                assert len(pos) == 256, len(pos)
                vec = {"v_embed": pool_vision(grab["v_embed"].float(), gh)}
                for b in VBLOCKS:
                    vec[f"v{b:02d}"] = pool_vision(grab[f"v{b:02d}"].float(), gh)
                vec["merger"] = pool_merged(grab["merger"].float(), gh // 2)
                for i in LLAYERS:
                    hs = out.hidden_states[i][0].float()
                    vec[f"l{i:02d}"] = pool_merged(hs[pos], gh // 2)
                    vec[f"l{i:02d}_last"] = hs[-1]
                for n in names:
                    feats[n].append(vec[n].cpu().numpy().astype(np.float16))
                small = np.asarray(img.convert("L").resize((32, 32), Image.BOX), np.float16).reshape(-1) / 255
                feats["pixels"].append(small)
                meta.append((r["file"], r["scene"], r["letter"], r["seed"], r["level"]))
            f = OUT / "feats" / f"{key}_{view}.npz"
            np.savez(f, meta=np.array(meta, dtype=object), **{n: np.stack(v) for n, v in feats.items()})
            print(f"{key} {view}: {len(rows)} images in {time.time() - t0:.0f}s -> {f}", flush=True)
    for h in hooks:
        h.remove()


# ------------------------------------------------------------------ CPU: probes
def fit_cv(X, y, groups, n_comp=256, seed=0):
    """Out-of-fold class probabilities from standardise -> PCA -> logistic regression, 5 grouped folds."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    classes = np.unique(y)
    P = np.zeros((len(y), len(classes)))
    for tr, te in GroupKFold(5).split(X, y, groups):
        k = min(n_comp, len(tr) - 1, X.shape[1])
        m = make_pipeline(StandardScaler(), PCA(k, random_state=seed),
                          LogisticRegression(C=0.5, max_iter=3000))
        m.fit(X[tr], y[tr])
        P[te] = m.predict_proba(X[te])
    return classes, P


def probe():
    pairs = list(csv.DictReader(open(QC_OUT / "formal" / "strict_pairs.csv")))
    pair_files = {"painted": {p["paint_file"] for p in pairs}, "disguised": {p["illusion_file"] for p in pairs}}
    rows, lines, rng = [], [], np.random.default_rng(0)

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    for key in SETS:
        for view in VIEWS:
            f = OUT / "feats" / f"{key}_{view}.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            meta = z["meta"]
            file, scene, letter, seed, level = (np.array([m[i] for m in meta]) for i in range(5))
            level, seed = level.astype(int), seed.astype(int)
            if key == "structure":
                sel = np.arange(len(meta))
                y = (level > 0).astype(int)
                groups = scene
                task = "present (L1 vs L0), chance 0.50"
            else:
                sel = np.where(level > 0)[0]
                y = np.array([LETTERS.index(L) for L in letter[sel]])
                groups = np.array([f"{s}_{k}" for s, k in zip(scene[sel], seed[sel])])
                task = "letter 10-way (chance 0.10) / 4-way on its options (chance 0.25)"
            say(f"\n{key} ({SETS[key]}), {view}: n = {len(sel)}, {task}")
            for name in layer_names():
                X = z[name][sel].astype(np.float32)
                t0 = time.time()
                classes, P = fit_cv(X, y, groups)
                acc = float(np.mean(classes[P.argmax(1)] == y))
                row = dict(set=key, view=view, layer=name, n=len(sel), acc=round(acc, 4))
                if key != "structure":
                    acc4, ok_pair = [], []
                    for j, i in enumerate(sel):
                        opts, _ = options_for(image_name(scene[i], letter[i], seed[i], level[i]), letter[i])
                        cols = [int(np.where(classes == LETTERS.index(o))[0][0]) for o in opts]
                        hit = opts[int(np.argmax(P[j, cols]))] == letter[i]
                        acc4.append(hit)
                        if file[i] in pair_files[key]:
                            ok_pair.append(hit)
                    row.update(acc4=round(float(np.mean(acc4)), 4),
                               acc4_pairs=round(float(np.mean(ok_pair)), 4) if ok_pair else "",
                               n_pairs=len(ok_pair))
                    for L in range(1, 7):
                        m = level[sel] == L
                        row[f"acc4_L{L}"] = round(float(np.mean(np.array(acc4)[m])), 4)
                if name in ("pixels", "merger", "l28_last"):
                    _, Ps = fit_cv(X, rng.permutation(y), groups)
                    row["shuffled"] = round(float(np.mean(np.unique(y)[Ps.argmax(1)] == y)), 4)
                rows.append(row)
                say(f"  {name:9s} acc {acc:.2f}" + (f"  4-way {row['acc4']:.2f}  pairs {row['acc4_pairs']}"
                                                     if key != "structure" else "")
                    + (f"  shuffled {row['shuffled']:.2f}" if "shuffled" in row else "")
                    + f"  ({time.time() - t0:.0f}s)")
    if not rows:
        raise SystemExit("no features in out/probe/feats/ yet: run `probe_layers.py extract` on the GPU first")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(OUT / "probe.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(OUT / "probe.csv", OUT / "report.txt")


# ------------------------------------------------------------------ CPU: figure
def fig():
    """Left: letter identity on the strict pairs (the files the behaviour bars use), stage by stage, ending
    at the prompt's last token and the model's own calibrated answer. Right: E8 present vs absent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import eval_views as ev
    rows = list(csv.DictReader(open(OUT / "probe.csv")))
    ans = {(r["set"], r["view"]): float(r["acc"]) for r in csv.DictReader(open(ev.OUT / "fig_numbers.csv"))
           if r["figure"] == "bars" and r["model"] == "qwen2vl2b"}
    order = [n for n in layer_names() if not n.endswith("_last")] + [f"l{LLAYERS[-1]:02d}_last"]
    lab = (["pixels", "embed"] + [f"V{b}" for b in VBLOCKS] + ["merger"] + [f"L{i}" for i in LLAYERS]
           + ["last token", "answer"])
    nv, nl = len(VBLOCKS), len(LLAYERS)
    col = {k: ev.SET_COL[k] for k in ("painted", "disguised", "structure")}
    fig_, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    for key in ("painted", "disguised"):
        for view, ls, mk in [("native", "-", "o"), ("px32", "--", "s")]:
            d = {r["layer"]: float(r["acc4_pairs"]) for r in rows if r["set"] == key and r["view"] == view}
            if not d:
                continue
            ys = [d.get(n, np.nan) for n in order]
            ax.plot(range(len(order)), ys, ls=ls, marker=mk, ms=6, color=col[key], lw=2, mec="white",
                    label=f"{key}, {'native' if view == 'native' else '32 px'}")
            if (key, view) in ans:
                x = len(order)
                ax.plot([x - 1, x], [ys[-1], ans[key, view]], ls=":", color=col[key], lw=1.5)
                ax.plot(x, ans[key, view], marker=mk, ms=8, mfc="white", mec=col[key], mew=2, ls="")
    ax.axhline(0.25, color=ev.MUTED, ls=":", lw=1)
    ax.axvspan(1.5, 1.5 + nv, color=ev.GRID, alpha=0.35, lw=0)
    ax.axvspan(2.5 + nv + nl, len(order) + 0.5, color=ev.GRID, alpha=0.35, lw=0)
    ax.text(1.5 + nv / 2, 0.03, "vision encoder", ha="center", color=ev.MUTED, fontsize=9)
    ax.text(2.5 + nv + nl / 2, 0.03, "language model, image tokens", ha="center", color=ev.MUTED, fontsize=9)
    ax.text(len(order) - 0.5, 0.03, "readout", ha="center", color=ev.MUTED, fontsize=9)
    ax.set_xticks(range(len(lab)), lab, rotation=45, fontsize=9, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("4-way accuracy on the strict pairs")
    ax.set_title("Letter identity: linear probe at each stage, then the model's own answer (hollow)",
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 0.07))
    ax = axs[1]
    order2 = [n for n in layer_names() if not n.endswith("_last")]
    for view, ls, mk in [("native", "-", "o"), ("px32", "--", "s")]:
        d = {r["layer"]: float(r["acc"]) for r in rows if r["set"] == "structure" and r["view"] == view}
        if d:
            ax.plot(range(len(order2)), [d.get(n, np.nan) for n in order2], ls=ls, marker=mk, ms=6,
                    color=col["structure"], lw=2, mec="white", label=f"E8, {'native' if view == 'native' else '32 px'}")
    ax.axhline(0.5, color=ev.MUTED, ls=":", lw=1)
    ax.axvspan(1.5, 1.5 + nv, color=ev.GRID, alpha=0.35, lw=0)
    ax.set_xticks(range(len(order2)), lab[:len(order2)], rotation=45, fontsize=8, ha="right",
                  rotation_mode="anchor")
    ax.set_ylim(0.3, 1.03)
    ax.set_ylabel("accuracy, present vs absent")
    ax.set_title("E8: is a letter there? (L1 vs L0)", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    for a in axs:
        a.grid(axis="y", color=ev.GRID, lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    fig_.suptitle("Qwen2-VL-2B: painted letters fade in the deep vision blocks unless the image is shrunk; "
                  "disguised letters are weak from the first block", fontsize=12.5)
    fig_.tight_layout()
    fig_.savefig(OUT / "fig_probe.png", dpi=200, bbox_inches="tight")
    print(OUT / "fig_probe.png")


# ------------------------------------------------------------------ CPU: probe vs answer, by level
GAP_LAYERS = [("pixels", "pixels (32 x 32)"), ("v07", "vision block 7"), ("merger", "merger output"),
              ("l28_last", "last token, LLM layer 28")]


def fig_gap():
    """Decoding gap on all letter images (levels 1-6, n = 200 per level), not only the strict pairs: the probe's
    4-way accuracy at four stages next to the model's own 4-way answer (calibrated and raw), level by level.
    The probe and the answer are scored on the same images and the same four options.
    -> out/probe/gap.csv, fig_gap.png, report_gap.txt"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import coco_screen as cs
    import eval_views as ev
    probe_rows = [r for r in csv.DictReader(open(OUT / "probe.csv")) if r["set"] in ("painted", "disguised")]
    levels = range(1, 7)
    out, lines = [], []
    views = {"native": "native", "px32": "32px"}           # probe view name -> eval view name
    for key in ("painted", "disguised"):
        evs = cs.load_eval(SETS[key], "qwen2vl2b")
        for pv, evv in views.items():
            d = {r["layer"]: r for r in probe_rows if r["set"] == key and r["view"] == pv}
            for L in levels:
                sel = [e for e in evs if e["view"] == evv and e["level"] == L]
                row = dict(set=key, view=pv, level=L, n=len(sel),
                           answer=round(float(np.mean([e["correct"] for e in sel])), 4),
                           answer_raw=round(float(np.mean([max(e["lp4"], key=e["lp4"].get) == e["letter"]
                                                           for e in sel])), 4))
                for name, _ in GAP_LAYERS:
                    row[name] = float(d[name][f"acc4_L{L}"])
                out.append(row)
    with open(OUT / "gap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)

    lines.append("Qwen2-VL-2B, decoding gap: linear-probe 4-way accuracy vs the model's own 4-way answer on the same "
                 "images and options (levels 1-6, n = 200 per level; probes: 5-fold CV grouped by scene x seed)")
    lines.append("columns: pixels / V7 / merger / last token = probe; answer = calibrated, raw = uncalibrated")
    for key in ("painted", "disguised"):
        for pv in views:
            rs = [r for r in out if r["set"] == key and r["view"] == pv]
            lines.append(f"\n{key}, {'native' if pv == 'native' else '32 px'}")
            lines.append("  level  pixels    V7  merger  last-tok  answer   raw   V7-merger  last-tok-answer")
            for r in rs:
                lines.append(f"  L{r['level']}     {r['pixels']:6.2f} {r['v07']:5.2f}  {r['merger']:6.2f}  "
                             f"{r['l28_last']:8.2f}  {r['answer']:6.2f} {r['answer_raw']:5.2f}   "
                             f"{r['v07'] - r['merger']:+9.2f}  {r['l28_last'] - r['answer']:+15.2f}")
            m = {k: np.mean([r[k] for r in rs]) for k in ("v07", "merger", "l28_last", "answer")}
            lines.append(f"  mean   loss in the vision encoder (V7 -> merger) {m['v07'] - m['merger']:+.2f}; "
                         f"gap last token -> answer {m['l28_last'] - m['answer']:+.2f}")
    (OUT / "report_gap.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig_, axs = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True, sharey=True)
    shade = {"pixels": "#b0b0b0", "v07": "#7fa7d9", "merger": "#2f6fbf", "l28_last": "#173f73"}
    for i, key in enumerate(("painted", "disguised")):
        for j, pv in enumerate(views):
            ax = axs[i, j]
            rs = [r for r in out if r["set"] == key and r["view"] == pv]
            x = [r["level"] for r in rs]
            for name, lab in GAP_LAYERS:
                ax.plot(x, [r[name] for r in rs], marker="o", ms=4, lw=1.6, color=shade[name], label=f"probe: {lab}")
            ax.plot(x, [r["answer"] for r in rs], marker="s", ms=6, lw=2.6, color=ev.SET_COL[key],
                    label="model's answer (calibrated)")
            ax.plot(x, [r["answer_raw"] for r in rs], ls="--", lw=1.4, color=ev.SET_COL[key],
                    label="model's answer (raw)")
            ax.fill_between(x, [r["answer"] for r in rs], [r["l28_last"] for r in rs], color=ev.SET_COL[key],
                            alpha=0.12, lw=0)
            ax.axhline(0.25, color=ev.MUTED, ls=":", lw=1)
            ax.set_title(f"{key}, {'native view' if pv == 'native' else '32 px view'}", fontsize=11)
            ax.grid(axis="y", color=ev.GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0.1, 1.03)
            if i == 1:
                ax.set_xlabel("level (letter strength)")
            if j == 0:
                ax.set_ylabel("4-way accuracy")
    axs[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
    fig_.suptitle("Qwen2-VL-2B: in the native view painted letters stop being linearly decodable between vision block 7 "
                  "and the merger,\nnot at the readout; in the 32 px view they stay decodable. Shaded: last-token probe "
                  "minus the model's answer (same images and options)", fontsize=11.5)
    fig_.tight_layout()
    fig_.savefig(OUT / "fig_gap.png", dpi=200, bbox_inches="tight")
    print(OUT / "fig_gap.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["extract", "probe", "fig", "gap"])
    ap.add_argument("--sets", nargs="*", default=list(SETS), choices=list(SETS))
    ap.add_argument("--limit", type=int, default=0, help="extract: only the first N images of each set (smoke test)")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.sets, a.limit)
    else:
        {"probe": probe, "fig": fig, "gap": fig_gap}[a.cmd]()


if __name__ == "__main__":
    main()
