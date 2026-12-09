"""Detection without options: does the model report a hidden letter by itself, and how often does it raise a false alarm?

Every other evaluation is 4-way, which tells the model that a letter is there. Here nothing is offered:
  form    "Does the overall pattern of this image form a large letter?"                              yes / no
  light   "Do the light and dark areas together form one large letter?"                              yes / no
  any     "Does this image contain a large letter, either in plain sight or hidden in the scene?"    yes / no
  name    "Which large capital letter is formed by the overall pattern?"  one letter, no options (asked separately)
The wordings were chosen on clean letters only (sanity), never on the graded set. Asking "is a letter hidden in the overall
pattern" was dropped: Qwen2-VL-2B then says yes to only 17% of CLEAN letters. Asking for "Yes: X" in one go was dropped too:
the model often answers just "Yes". Views are those of eval_f2 (native, 32px; 448 px input, 256 visual tokens).

Per yes/no answer: score = log P(Yes) - log P(No) at the first answer token (case variants summed); > 0 = says yes.
Level 0 (no letter) gives the false alarms. The model's own yes/no cut can be biased, so analyze also reports the AUC of
`score` against level 0 and the hit rate at a 5% false-alarm cut (the cut is the 95th percentile of level-0 scores).
Trust a (model, question, view) only if its clean-letter line in sanity passes.

Usage (from f2/):
  python eval_detect.py sanity [--model 2b]                     clean letters must be reported, plain images must not
  python eval_detect.py run land2-qsc1024_sdxl [--model 2b]     -> out/<name>/detect_<tag>.csv  (resumes if interrupted)
  python eval_detect.py analyze land2-qsc1024_sdxl              -> out/detect/report_<name>.txt, detect_<name>_<tag>.png
"""
import argparse
import csv
import re
import time

import numpy as np
from PIL import Image

from common import DATA, LETTERS, QC_OUT, SANITY_OUT, SIZE, letter_mask, load_rgb, read_meta

MODELS = {"2b": ("Qwen/Qwen2-VL-2B-Instruct", "qwen2vl2b"), "7b": ("Qwen/Qwen2-VL-7B-Instruct", "qwen2vl7b"),
          "3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen25vl3b")}
YN = " Answer Yes or No."
QUESTIONS = {"form": "Does the overall pattern of this image form a large letter?" + YN,
             "light": "Look at the whole image. Do the light and dark areas together form one large letter?" + YN,
             "any": "Does this image contain a large letter, either in plain sight or hidden in the scene?" + YN}
NAME = "Which large capital letter is formed by the overall pattern of this image? Answer with one letter only."
ASK = {**QUESTIONS, "name": NAME}
VIEWS = {"native": None, "32px": 32}
NATIVE, BATCH = 448, 8
COLS = ["file", "scene", "letter", "level", "param", "view", "question", "score", "mass", "yes", "named", "said"]
N_NEW = {"name": 4}


def view(img, px):
    base = img.resize((NATIVE, NATIVE), Image.LANCZOS)
    return base if px is None else base.resize((px, px), Image.BOX).resize((NATIVE, NATIVE), Image.BILINEAR)


def named_letter(s):
    """The letter in a one-letter answer, '' if the answer is anything else."""
    m = re.fullmatch(r"[\s\"'(]*([A-Za-z])[\s\"').]*", s) or re.search(r"[\"']([A-Za-z])[\"']", s)
    return m.group(1).upper() if m else ""


class Model:
    def __init__(self, key):
        import torch
        import transformers as tf
        self.torch, (repo, self.tag) = torch, MODELS[key]
        cls = tf.Qwen2_5_VLForConditionalGeneration if key == "3b" else tf.Qwen2VLForConditionalGeneration
        self.proc = tf.AutoProcessor.from_pretrained(repo, min_pixels=NATIVE ** 2, max_pixels=NATIVE ** 2)
        self.proc.tokenizer.padding_side = "left"
        self.model = cls.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()   # straight to the GPU: 7B does not fit in 16 GB RAM
        tok = lambda ws: [t[0] for t in (self.proc.tokenizer.encode(w, add_special_tokens=False) for w in ws) if len(t) == 1]  # noqa: E731
        self.yes, self.no = tok(["Yes", "yes", "YES"]), tok(["No", "no", "NO"])
        assert self.yes and self.no

    def ask(self, imgs, question, n_new=1):
        """[(score, yes+no mass, answer)] for a batch of images."""
        torch = self.torch
        text = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
                                             add_generation_prompt=True)
        inp = self.proc(text=[text] * len(imgs), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = self.model.generate(**inp, max_new_tokens=n_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    output_logits=True, return_dict_in_generate=True)   # logits = before any penalty
        p = torch.softmax(g.logits[0].float(), -1)
        y, n = p[:, self.yes].sum(-1).cpu().numpy(), p[:, self.no].sum(-1).cpu().numpy()
        ans = self.proc.batch_decode(g.sequences[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return [(float(np.log(a + 1e-9) - np.log(b + 1e-9)), float(a + b), s.strip()) for a, b, s in zip(y, n, ans)]


def record(r, v, q, out):
    score, mass, said = out
    yn = q != "name"
    return dict(file=r["file"], scene=r["scene"], letter=r["letter"], level=r["level"], param=r["param"], view=v, question=q,
                score=round(score, 4) if yn else "", mass=round(mass, 4) if yn else "", yes=int(score > 0) if yn else "",
                named="" if yn else named_letter(said), said=said.replace("\n", " "))


def sanity(key):
    """Clean black letters (3 sizes) must be reported and named; blank images give a rough false-alarm check."""
    m, lines = Model(key), []
    clean = [(L, Image.fromarray(((1 - letter_mask(L, SIZE, frac=f)) * 255).astype(np.uint8)).convert("RGB"))
             for f in (0.7, 0.5, 0.35) for L in LETTERS]
    blank = [Image.new("RGB", (SIZE, SIZE), (c, c, c)) for c in (255, 200, 128, 60)]
    for q, text in ASK.items():
        for v, px in VIEWS.items():
            a = [x for i in range(0, len(clean), BATCH)
                 for x in m.ask([view(im, px) for _, im in clean[i:i + BATCH]], text, N_NEW.get(q, 1))]
            if q == "name":
                hit, extra = np.mean([named_letter(x[2]) == L for x, (L, _) in zip(a, clean)]), ""
            else:
                b = m.ask([view(im, px) for im in blank], text)
                hit = np.mean([x[0] > 0 for x in a])
                extra = f"  blank images: says yes {np.mean([x[0] > 0 for x in b]):.2f} (n={len(b)})  yes+no mass min {min(x[1] for x in a):.2f}"
            lines.append(f"[{'PASS' if hit >= .9 else 'FAIL'}] {q:5s} {v:6s}  clean letters: "
                         f"{'right letter' if q == 'name' else 'says yes'} {hit:.2f} (n={len(a)}){extra}")
    QC_OUT.mkdir(parents=True, exist_ok=True)
    SANITY_OUT.mkdir(parents=True, exist_ok=True)
    (SANITY_OUT / f"sanity_detect_{m.tag}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def run(name, key, limit):
    rows = read_meta(DATA / name)[:limit]
    missing = [r["file"] for r in rows if not r["path"].exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(rows)} images missing in {DATA / name}, e.g. {missing[0]}")
    f = QC_OUT / name / f"detect_{MODELS[key][1]}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["file"], r["view"], r["question"]) for r in csv.DictReader(open(f))} if f.exists() else set()
    m, t0, n = Model(key), time.time(), 0
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        if not done:
            w.writeheader()
        for i in range(0, len(rows), BATCH):
            b, imgs = rows[i:i + BATCH], None
            for v, px in VIEWS.items():
                for q, text in ASK.items():
                    if all((r["file"], v, q) in done for r in b):
                        continue
                    imgs = imgs or [load_rgb(r["path"]) for r in b]
                    for r, o in zip(b, m.ask([view(im, px) for im in imgs], text, N_NEW.get(q, 1))):
                        if (r["file"], v, q) not in done:
                            w.writerow(record(r, v, q, o))
                            n += 1
            fh.flush()
            if (i // BATCH) % 20 == 0:
                print(f"  {i + len(b)}/{len(rows)} images [{time.time() - t0:.0f}s]", flush=True)
    print(f"{name}: {n} new answers in {time.time() - t0:.0f}s -> {f}")


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{p:.2f} [{c - h:.2f},{c + h:.2f}]"


def auc(a, b):
    """P(random a > random b), ties count half."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([a, b]))
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def analyze(name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = QC_OUT / "detect"
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"{name}: open question, no options. Level 0 has no letter (its 'says yes' is the false-alarm rate). 95% Wilson intervals.")
    say("right = says yes and, asked separately without options, names the right letter; hit@5%FA = share above the 95th percentile of level-0 scores; "
        "AUC 0.5 = cannot tell letter from no letter\n")
    for repo, tag in MODELS.values():
        f = QC_OUT / name / f"detect_{tag}.csv"
        if not f.exists():
            continue
        R = list(csv.DictReader(open(f)))
        for r in R:
            r["level"] = int(r["level"])
            if r["question"] != "name":
                r["score"], r["yes"] = float(r["score"]), int(r["yes"])
        nm = {(r["file"], r["view"]): r["named"] for r in R if r["question"] == "name"}
        levels = sorted({r["level"] for r in R})
        fig, ax = plt.subplots(1, len(QUESTIONS), figsize=(4.2 * len(QUESTIONS), 3.6), sharey=True)
        for k, q in enumerate(QUESTIONS):
            say(f"{tag}, question '{q}': {QUESTIONS[q]}")
            for v in VIEWS:
                get = lambda L: [r for r in R if r["view"] == v and r["question"] == q and r["level"] == L]  # noqa: E731,B023
                s0 = np.array([r["score"] for r in get(0)])
                cut = np.percentile(s0, 95)
                say(f"  {v}  (yes+no mass min {min(float(r['mass']) for r in R if r['view'] == v and r['question'] == q):.2f})")
                ys = []
                for L in levels:
                    g = get(L)
                    n, y = len(g), sum(r["yes"] for r in g)
                    ok = sum(r["yes"] and nm[r["file"], v] == r["letter"] for r in g)
                    s = np.array([r["score"] for r in g])
                    ys.append(y / n)
                    say(f"    level {L}  n={n:4d}  says yes {wilson(y, n)}" + ("   <- false alarms" if L == 0 else
                        f"   right {wilson(ok, n)}   hit@5%FA {np.mean(s > cut):.2f}   AUC {auc(s, s0):.2f}"))
                ax[k].plot(levels, ys, "-o" if v == "native" else "--s", label=v)
            ax[k].set(title=f"'{q}' question", xlabel="level (0 = no letter)", ylim=(-0.03, 1.03))
            ax[k].legend(frameon=False)
            say()
        say(f"{tag}, question 'name' alone (no options, any letter allowed): share that names the right letter")
        for v in VIEWS:
            say(f"  {v:6s} " + "  ".join(f"L{L} {np.mean([r['named'] == r['letter'] for r in R if r['question'] == 'name' and r['view'] == v and r['level'] == L]):.2f}" for L in levels))
        say()
        ax[0].set_ylabel("says there is a letter")
        fig.suptitle(f"{tag}: detection without options", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"detect_{name}_{tag}.png", dpi=140)
        plt.close(fig)
    (out / f"report_{name}.txt").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sanity", "run", "analyze"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--model", default="2b", choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=None, help="run: only the first N rows of meta.csv")
    a = ap.parse_args()
    if a.cmd == "sanity":
        sanity(a.model)
    elif a.cmd == "run":
        run(a.name, a.model, a.limit)
    else:
        analyze(a.name)


if __name__ == "__main__":
    main()
