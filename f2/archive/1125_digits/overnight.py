"""Overnight F2 pilot run: generate, format-check, evaluate (Qwen2-VL-2B) and QC (incl. CLIP realism)
every candidate method in priority order, and rebuild f2/out/overnight/REPORT.md after each method.

Each step runs in its own process, so GPU memory is freed between steps. A failed step is logged and
the run goes on. Generation scripts skip existing images, so a stopped run can simply be restarted.
Keeps Windows from sleeping while it runs (closing the laptop lid may still suspend it).

Usage (from f2/):
  python overnight.py --dry-run       list the steps
  python overnight.py                 run everything
  python overnight.py --start 20      resume from step 20
  python overnight.py --report-only   rebuild REPORT.md and the comparison sheets from what exists
Outputs: f2/out/overnight/  log.txt, status.txt, steps.csv, REPORT.md, compare_R.jpg, compare_8.jpg
"""
import argparse
import csv
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

from common import DATA, QC_OUT, SCENES, image_name
from stimuli import _font

OUT = QC_OUT / "overnight"
PY = sys.executable

# candidate methods in priority order: (folder name, generation command)
METHODS = [
    # direct overlay (fills in the new digits for the existing letter images)
    ("overlay_sd15", ["method_overlay.py", "--model", "sd15"]),
    ("overlay_rv51", ["method_overlay.py", "--model", "rv51"]),
    # overlay + img2img redraw, on the original base
    ("overlay-i2i0.3_sd15", ["method_overlay.py", "--model", "sd15", "--i2i", "0.3"]),
    ("overlay-i2i0.2_sd15", ["method_overlay.py", "--model", "sd15", "--i2i", "0.2"]),
    ("overlay-i2i0.4_sd15", ["method_overlay.py", "--model", "sd15", "--i2i", "0.4"]),
    # idea 1: keep half of the coarse structure (not fully flattened), then redraw 0.4-0.5
    ("overlay-coarse0.5-mid0.5-i2i0.4_sd15",
     ["method_overlay.py", "--model", "sd15", "--keep-coarse", "0.5", "--center", "0.5", "--i2i", "0.4"]),
    ("overlay-coarse0.5-mid0.5-i2i0.5_sd15",
     ["method_overlay.py", "--model", "sd15", "--keep-coarse", "0.5", "--center", "0.5", "--i2i", "0.5"]),
    # idea 2 (= planned controlnet-v1): img2img redraw guided by QR Code Monster
    ("cnredraw-s0.5_sd15", ["method_cn_redraw.py", "--model", "sd15", "--strength", "0.5"]),
    ("cnredraw-s0.7_sd15", ["method_cn_redraw.py", "--model", "sd15", "--strength", "0.7"]),
    ("cnredraw-s0.7-e0.6_sd15", ["method_cn_redraw.py", "--model", "sd15", "--strength", "0.7", "--end", "0.6"]),
    # idea 3: photoreal model (Realistic Vision 5.1)
    ("overlay-i2i0.3_rv51", ["method_overlay.py", "--model", "rv51", "--i2i", "0.3"]),
    ("overlay-coarse0.5-mid0.5-i2i0.5_rv51",
     ["method_overlay.py", "--model", "rv51", "--keep-coarse", "0.5", "--center", "0.5", "--i2i", "0.5"]),
    ("cnredraw-s0.7_rv51", ["method_cn_redraw.py", "--model", "rv51", "--strength", "0.7"]),
    # planned inpainting
    ("inpaint-s0.5_sd15", ["method_inpaint.py", "--model", "sd15", "--strength", "0.5"]),
    ("inpaint-s0.75_sd15", ["method_inpaint.py", "--model", "sd15", "--strength", "0.75"]),
    # last, slow (CPU offload, ~7 GB download): SDXL
    ("overlay-i2i0.3_sdxl", ["method_overlay.py", "--model", "sdxl", "--i2i", "0.3"]),
]
REFERENCES = ["controlnet-v0_sd15"]                 # old images, re-scored for comparison (letters only)
DIAGNOSTIC = ["overlay-coarse0-mid0.5_sd15"]       # fine texture only: not data, shown for reference
H = 3600


def build_steps():
    steps = [("Qwen sanity check (clean letters and digits)", ["eval_f2.py", "--sanity"], H),
             ("bases sd15", ["gen_bases.py", "--model", "sd15"], H),
             ("bases rv51", ["gen_bases.py", "--model", "rv51"], H)]
    for ref in REFERENCES:
        steps += [(f"eval {ref}", ["eval_f2.py", ref], H), (f"qc {ref}", ["qc_report.py", ref], H), ("REPORT", None, 0)]
    for name, gen in METHODS:
        if name.endswith("_sdxl") and not any(s[0] == "bases sdxl" for s in steps):
            steps.append(("bases sdxl", ["gen_bases.py", "--model", "sdxl"], 2 * H))
        steps += [(f"generate {name}", gen, 4 * H),
                  (f"check {name}", ["check_data.py", name], 600),
                  (f"eval {name}", ["eval_f2.py", name], H),
                  (f"qc {name}", ["qc_report.py", name], H),
                  ("REPORT", None, 0)]
    return steps


def log(msg):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def keep_awake():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def run_step(i, n, title, argv, timeout):
    (OUT / "status.txt").write_text(f"step {i}/{n}: {title}\nstarted {datetime.datetime.now():%m-%d %H:%M}\n")
    log(f"--- step {i}/{n}: {title}  ({' '.join(argv)})")
    t0 = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(OUT / "log.txt", "a", encoding="utf-8", errors="replace") as fh:
        try:
            rc = subprocess.run([PY, *argv], cwd=str(Path(__file__).resolve().parent), stdout=fh, stderr=subprocess.STDOUT,
                                env=env, timeout=timeout).returncode
            status = "ok" if rc == 0 else f"exit {rc}"
        except subprocess.TimeoutExpired:
            status = f"timeout {timeout // 60} min"
    mins = (time.time() - t0) / 60
    log(f"    {status} in {mins:.1f} min")
    new = not (OUT / "steps.csv").exists()
    with open(OUT / "steps.csv", "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "step", "title", "status", "minutes"])
        w.writerow([f"{datetime.datetime.now():%m-%d %H:%M}", i, title, status, f"{mins:.1f}"])


# ---------------- report ----------------

def compare_sheet(methods, symbol, path, levels=(0, 3, 6), cell=160):
    rows = [m for m in methods if (DATA / m / image_name("forest", symbol, 0, 0)).exists()]
    if not rows:
        return False
    label_w, head_h, gap = 360, 30, 4
    cols = [(s, lv) for s in SCENES for lv in levels]
    G = Image.new("RGB", (label_w + len(cols) * (cell + gap), head_h + len(rows) * (cell + gap)), "white")
    d = ImageDraw.Draw(G)
    f = _font(15)
    for c, (s, lv) in enumerate(cols):
        d.text((label_w + c * (cell + gap) + 4, 6), f"{s} L{lv}", fill=(60, 60, 60), font=f)
    for r, m in enumerate(rows):
        y = head_h + r * (cell + gap)
        d.text((6, y + cell // 2 - 8), m, fill=(0, 0, 0), font=f)
        for c, (s, lv) in enumerate(cols):
            p = DATA / m / image_name(s, symbol, 0, lv)
            if p.exists():
                G.paste(Image.open(p).convert("RGB").resize((cell, cell)), (label_w + c * (cell + gap), y))
    G.save(path, quality=88)   # JPEG: the PNG version is ~10 MB
    return True


def fmt(v):
    if v in (None, ""):
        return "–"
    try:
        x = float(v)
    except ValueError:
        return str(v)
    return f"{x:.0f}" if x.is_integer() else f"{x:.2f}"


def write_report():
    summ = {r["method"]: r for r in csv.DictReader(open(QC_OUT / "summary.csv"))} if (QC_OUT / "summary.csv").exists() else {}
    names = [m for m, _ in METHODS] + REFERENCES + DIAGNOSTIC
    have = [m for m in names if m in summ]
    steps = list(csv.DictReader(open(OUT / "steps.csv", encoding="utf-8"))) if (OUT / "steps.csv").exists() else []
    failed = [s for s in steps if s["status"] != "ok"]

    L = [f"# 过夜实验报告", "", f"更新时间：{datetime.datetime.now():%Y-%m-%d %H:%M}。"
         f"已完成 {len(steps)} 步，其中 {len(failed)} 步失败。日志：`log.txt`；步骤记录：`steps.csv`。", ""]
    if failed:
        L += ["## 失败的步骤", "", "| 时间 | 步骤 | 状态 |", "|---|---|---|"]
        L += [f"| {s['time']} | {s['title']} | {s['status']} |" for s in failed] + [""]

    L += ["## 质量检查", "",
          "每种方法 252 张：3 场景 × 6 个符号（A、K、R、3、5、8）× 2 种子 × 7 档。旧 ControlNet 只有字母和两个场景。",
          "合格线是 11-24 提的，还没在组会上确认；CLIP 那条（< 0.02）是 11-25 新加的。", "",
          "| 方法 | 只改一个变量 | 单调 | 细节轮廓 | 32px 模板 | 中间档 | 真实感（CLIP） |",
          "|---|---|---|---|---|---|---|"]
    rules = ["one_variable", "monotonic", "hidden_edges", "visible_far", "smooth", "realistic"]
    keys = ["hp_drift_median", "monotonic_rho", "edge_corr_top", "tm_acc_top", "n_mid_levels", "clip_drop_top"]
    for m in have:
        r = summ[m]
        cells = [f"{fmt(r.get(k))} {'✓' if r.get('pass_' + rule) == 'PASS' else '✗' if r.get('pass_' + rule) else ''}"
                 for k, rule in zip(keys, rules)]
        tag = "（参考）" if m in REFERENCES else "（诊断，不是数据）" if m in DIAGNOSTIC else ""
        L.append(f"| `{m}`{tag} | " + " | ".join(cells) + " |")
    L += ["", "合格线：细节变化 < 0.1；单调 ≥ 0.9；细节轮廓 < 0.05；32px 模板 ≥ 0.9；中间档 ≥ 3；"
          "CLIP 下降 < 0.02（和未修改的底图比，越小越像原场景）。", ""]

    L += ["## Qwen2-VL-2B（4 选 1，随机 0.25，最高 3 档，校准后）", "",
          "| 方法 | 原尺寸 | 32px | 差距 | 字母 原/32 | 数字 原/32 | 第 0 档未校准 原/32 | 选项概率最小值 |",
          "|---|---|---|---|---|---|---|---|"]
    for m in have:
        r = summ[m]
        L.append(f"| `{m}` | {fmt(r.get('qwen_native_top3'))} | {fmt(r.get('qwen_32px_top3'))} | {fmt(r.get('qwen_gap'))} | "
                 f"{fmt(r.get('qwen_letter_native_top3'))} / {fmt(r.get('qwen_letter_32px_top3'))} | "
                 f"{fmt(r.get('qwen_digit_native_top3'))} / {fmt(r.get('qwen_digit_32px_top3'))} | "
                 f"{fmt(r.get('qwen_raw_level0_native'))} / {fmt(r.get('qwen_raw_level0_32px'))} | {fmt(r.get('qwen_mass_min'))} |")
    L += ["", "- 每种视图最高 3 档约 108 张（字母、数字各一半），误差约 ±0.09。",
          "- 第 0 档没有字母，未校准准确率应接近 0.25；明显更高说明\"无字母\"的图里已经能看出字母，比如 inpainting 留下了字母形状的痕迹。",
          "- 选项概率最小值应 ≥ 0.9，否则 Qwen 的结果不可信。", ""]

    L += ["## 看图", ""]
    for sym, label in (("R", "字母 R"), ("8", "数字 8")):
        if compare_sheet(have, sym, OUT / f"compare_{sym}.jpg"):
            L.append(f"- `compare_{sym}.jpg`：{label}，每行一种方法，每个场景放第 0、3、6 档（种子 0）。先看第 0 档像不像真实场景，再看第 6 档符号藏得怎样。")
    L += ["- 每种方法的细图：`f2/out/<方法>/sheet.png`（字母 R）、`sheet_digit.png`（数字 8）、`metrics.png`（指标随档位的变化）。",
          "- 汇总数字都在 `f2/out/summary.csv`。", ""]
    (OUT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--start", type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    steps = build_steps()
    if args.dry_run:
        for i, (title, argv, _) in enumerate(steps, 1):
            if argv:
                print(f"{i:3d}  {title:55s} python {' '.join(argv)}")
        return
    if args.report_only:
        write_report()
        print(f"wrote {OUT / 'REPORT.md'}")
        return
    keep_awake()
    log(f"=== overnight run, {len(steps)} steps, starting at {args.start}; HF_HOME={os.environ.get('HF_HOME')}")
    for i, (title, argv, timeout) in enumerate(steps, 1):
        if i < args.start:
            continue
        if argv is None:
            try:
                write_report()
            except Exception as e:  # the report must never stop the run
                log(f"    report failed: {e!r}")
            continue
        run_step(i, len(steps), title, argv, timeout)
    write_report()
    (OUT / "status.txt").write_text(f"finished {datetime.datetime.now():%m-%d %H:%M}\n")
    log("=== done")


if __name__ == "__main__":
    main()
