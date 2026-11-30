"""Detection without options (eval_detect.py) through an OpenAI-compatible API, e.g. Qwen4-Max on Alibaba Cloud Model Studio.

Subset of the graded set, fixed by seed: all level-0 images (false alarms) plus levels 1-6 of --scenes random (scene, seed) groups.
Images are prepared here (448 px; the 32 px view is shrunk and enlarged back) and sent as PNG, so the API sees what our models
saw. What the API does to them afterwards (its own resizing, its token count) is not under our control; usage.prompt_tokens is
logged. There are no token probabilities, so there is no score, AUC or 5% cut: only the answer. Same wordings as eval_detect
('light' = yes/no, 'name' = which letter). temperature 0, thinking off when the API accepts enable_thinking.

  export DASHSCOPE_API_KEY=...            # in your own terminal; never in a file or in git
  python eval_api.py run --dry            # counts calls and sends nothing
  python eval_api.py run --limit 10       # a 10-call smoke test
  python eval_api.py run                  # resumes if interrupted
  python eval_api.py analyze              # vs 2B and 7B on the same images
"""
import argparse
import base64
import csv
import io
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import DATA, QC_OUT, load_rgb, read_meta
from eval_detect import ASK, VIEWS, named_letter, view, wilson

NAME = "land2-qsc1024_sdxl"
COLS = ["file", "scene", "letter", "level", "view", "question", "yes", "named", "said", "prompt_tokens", "completion_tokens"]


def subset(scenes):
    rows = read_meta(DATA / NAME)
    keys = sorted({(r["scene"], r["seed"]) for r in rows})
    pick = {keys[i] for i in np.random.default_rng(1201).choice(len(keys), scenes, replace=False)}
    return [r for r in rows if r["level"] == 0 or (r["scene"], r["seed"]) in pick]


def jobs(scenes):
    return [(r, v, q) for r in subset(scenes) for v in VIEWS for q in ("light", "name") if not (q == "name" and r["level"] == 0)]


def png64(r, v):
    b = io.BytesIO()
    view(load_rgb(r["path"]), VIEWS[v]).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def call(a, key, r, v, q):
    body = dict(model=a.model, temperature=0, max_tokens=a.max_tokens, messages=[dict(role="user", content=[
        dict(type="image_url", image_url=dict(url="data:image/png;base64," + png64(r, v))), dict(type="text", text=ASK[q])])])
    if not a.thinking:
        body["enable_thinking"] = False
    for k in range(6):
        try:
            req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            o = json.load(urllib.request.urlopen(req, timeout=120))
            s, u = (o["choices"][0]["message"].get("content") or "").strip(), o.get("usage", {})
            w = s.lower().lstrip("*\"' ")
            yes = "" if q == "name" else 1 if w.startswith("yes") else 0 if w.startswith("no") else "?"
            return dict(file=r["file"], scene=r["scene"], letter=r["letter"], level=r["level"], view=v, question=q, yes=yes,
                        named=named_letter(s) if q == "name" else "", said=s.replace("\n", " ")[:120],
                        prompt_tokens=u.get("prompt_tokens", ""), completion_tokens=u.get("completion_tokens", ""))
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code not in (429, 500, 502, 503, 504):
                raise SystemExit(f"HTTP {e.code}: {msg}")
            time.sleep(2 ** k)
        except (urllib.error.URLError, TimeoutError, KeyError):
            time.sleep(2 ** k)
    return None


def out_file(model):
    return QC_OUT / NAME / f"detect_api_{model.replace('/', '-')}.csv"


def run(a):
    f = out_file(a.model)
    done = {(r["file"], r["view"], r["question"]) for r in csv.DictReader(open(f))} if f.exists() else set()
    todo = [j for j in jobs(a.scenes) if (j[0]["file"], j[1], j[2]) not in done][:a.limit]
    print(f"{len(todo)} calls to send, {len(done)} already done -> {f}")
    if a.dry:
        n = sum(len(png64(r, v)) for r, v, _ in todo[:20]) / max(1, len(todo[:20])) / 1024
        print(f"dry run: nothing sent; about {n:.0f} KB per call")
        return
    key = os.environ.get("DASHSCOPE_API_KEY") or raise_key()
    f.parent.mkdir(parents=True, exist_ok=True)
    ok = fail = tin = tout = 0
    with open(f, "a", newline="") as fh, ThreadPoolExecutor(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        if not done:
            w.writeheader()
        for i in range(0, len(todo), 20):
            for res in pool.map(lambda j: call(a, key, *j), todo[i:i + 20]):
                if res is None:
                    fail += 1
                    continue
                ok += 1
                tin, tout = tin + (res["prompt_tokens"] or 0), tout + (res["completion_tokens"] or 0)
                w.writerow(res)
            fh.flush()
            print(f"  {ok} ok, {fail} failed; tokens so far in {tin}, out {tout}", flush=True)


def raise_key():
    raise SystemExit("set DASHSCOPE_API_KEY in this terminal first")


def analyze(a):
    R = list(csv.DictReader(open(out_file(a.model))))
    files = {r["file"] for r in R}
    src = {a.model: R}
    for tag in ("qwen2vl2b", "qwen2vl7b"):
        g = QC_OUT / NAME / f"detect_{tag}.csv"
        if g.exists():
            src[tag] = [r for r in csv.DictReader(open(g)) if r["file"] in files]
    L = [f"{NAME} subset, question 'light' (yes/no) and 'name' (no options); same images for every model; 95% Wilson intervals"]
    amb = sum(r["yes"] == "?" for r in R)
    L.append(f"{a.model}: {len(R)} answers, {amb} yes/no answers could not be read (counted as no)")
    for m, rows in src.items():
        nm = {(r["file"], r["view"]): r["named"] for r in rows if r["question"] == "name"}
        for v in VIEWS:
            L.append(f"\n{m}  {v}")
            for lv in sorted({int(r["level"]) for r in rows}):
                g = [r for r in rows if r["question"] == "light" and r["view"] == v and int(r["level"]) == lv]
                if not g:
                    continue
                y = [r["yes"] in ("1", 1) for r in g]
                ok = [b and nm.get((r["file"], v)) == r["letter"] for b, r in zip(y, g)]
                L.append(f"  level {lv}  n={len(g):3d}  says yes {wilson(sum(y), len(g))}" +
                         ("   <- false alarms" if lv == 0 else f"   right letter too {wilson(sum(ok), len(g))}"))
    o = QC_OUT / "detect" / f"report_api_{a.model.replace('/', '-')}.txt"
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "analyze"])
    p.add_argument("--model", default="qwen4-max")
    p.add_argument("--base-url", default="https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    p.add_argument("--scenes", type=int, default=50)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--thinking", action="store_true", help="leave the model's thinking on (raise --max-tokens too)")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
