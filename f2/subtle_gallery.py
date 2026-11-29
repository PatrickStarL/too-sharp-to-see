"""Local HTML gallery of every image of the F2 subtle direction -> data/f2/subtle_gallery/index.html.

The page lives under data/ (not in git): the bases are Unsplash Lite photos, which may not be redistributed.
Folders: subtle_screen.folders_present() (the 9 subtle folders and the 5 11-27 land folders), 20 bases x 4 levels.
Each image is shown at the native view and at the 32 px view made exactly as eval_f2.view makes it (448 px; box
down to 32 px, bilinear back up), with eye.py visibility, ideal-observer survival and Qwen2-VL-2B / 7B correctness
(per-letter calibrated on level 0, as in the reports). 7B was not run on c_sd15 and a0.85_sdxl.
  python subtle_gallery.py          (in f2/, CPU, about a minute; open the printed path in a browser)
"""
import json
import re

from PIL import Image

import coco_screen as cs
import subtle_screen as ss
from common import DATA

OUT = DATA / "subtle_gallery"
NATIVE = 448
ORDER = ["lo_sd15", "li0.3_sd15", "li0.5_sd15", "li0.6_sdxl", "li0.75_sdxl", "qs1.1_sd15", "qs1.5_sd15",
         "qs1.1_sdxl", "qs1.5_sdxl", "paint_sd15", "b_sd15", "c_sd15", "a0.85_sdxl", "qr_sdxl"]
OLD = {
    "paint_sd15": "11-27 overlay only (no model), darken 0.4 / 0.55 / 0.75, edge blur 0.03",
    "b_sd15": "11-27 overlay + SD1.5 img2img 0.7, negative prompt without text words",
    "c_sd15": "11-27 as b, caption + SHADOW",
    "a0.85_sdxl": "11-27 overlay + SDXL img2img 0.85",
    "qr_sdxl": "11-27 SDXL ControlNet QR, sharp black-letter control, scale 0.8 / 1.1 / 1.4 (ignores the photo)",
}


def describe(cid):
    if cid in OLD:
        return OLD[cid]
    cfg, model = cid.split("_")
    m = {"sd15": "SD1.5", "sdxl": "SDXL"}[model]
    if cfg == "lo":
        return "soft overlay only (no model), darken 0.1 / 0.2 / 0.3, edge blur 0.05"
    if cfg.startswith("li"):
        return f"soft overlay (0.1 / 0.2 / 0.3) + {m} img2img {cfg[2:]}"
    return f"{m} ControlNet QR, soft control (letter 32 / 64 / 128 gray levels darker), scale {cfg[2:]}"


def squint(src, dst):
    if dst.exists():
        return
    x = Image.open(src).convert("RGB").resize((NATIVE, NATIVE), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    x.resize((32, 32), Image.BOX).resize((NATIVE, NATIVE), Image.BILINEAR).save(dst, quality=92)


def main():
    cs.VLM = "qwen2vl2b"
    _, data = ss.load_subtle()
    names = sorted(data, key=lambda n: ORDER.index(n[5:]) if n[5:] in ORDER else len(ORDER))
    bases = ss.bases()
    bi = {b["scene"]: i for i, b in enumerate(bases)}
    conds, imgs = [], []
    for ci, name in enumerate(names):
        cid = name[len("land-"):]
        opts = {e["file"]: e["options"] for e in cs.load_eval(name, "qwen2vl2b")}
        c7 = {(e["file"], e["view"]): e["correct"] for e in cs.load_eval(name, "qwen2vl7b") or []}
        params = {}
        for r in sorted(data[name], key=lambda r: (bi[r["scene"]], r["level"])):
            f = r["file"]
            params[r["level"]] = r["amp"]
            squint(DATA / name / f, OUT / "sq" / name / f.replace(".png", ".jpg"))
            imgs.append([ci, bi[r["scene"]], r["level"], round(r["eye"], 2), round(r["eye_contrast"], 4),
                         int(r["surv"]), round(r["v"], 4), round(r["sem_gap"], 2), opts[f],
                         r["native"], r["px32"], c7.get((f, "native")), c7.get((f, "32px"))])
        conds.append(dict(id=cid, folder=name, era="new" if re.fullmatch(rf"({ss.CFG_RE})_\w+", cid) else "1127",
                          desc=describe(cid), kind="dark" if cid.startswith("qs") else
                          "scale" if cid.startswith("qr") else "amp", params=[params[L] for L in range(4)]))
        print(f"{name}: {len(data[name])} images", flush=True)
    payload = dict(conds=conds, bases=[dict(scene=b["scene"], group=b["group"], letter=b["letter"]) for b in bases],
                   imgs=imgs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    print(OUT / "index.html")


PAGE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F2 Subtle Gallery</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1b;--muted:#6a6a64;--line:#e2e2dc;--ok:#17734a;--okbg:#ddf1e5;
--no:#a23a2c;--nobg:#f7e3df;--na:#9a9a94;--t:200px}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151514;--panel:#1e1e1c;--ink:#ecece7;
--muted:#9c9c95;--line:#34342f;--ok:#74d4a0;--okbg:#17352a;--no:#f2a294;--nobg:#3e231f;--na:#6d6d67}}
:root[data-theme="dark"]{--bg:#151514;--panel:#1e1e1c;--ink:#ecece7;--muted:#9c9c95;--line:#34342f;--ok:#74d4a0;
--okbg:#17352a;--no:#f2a294;--nobg:#3e231f;--na:#6d6d67}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif}
header{padding:16px 16px 4px}
h1{font-size:19px;margin:0 0 4px}
h2{font-size:15px;margin:0 0 6px}
.sub{color:var(--muted);font-size:13px;max-width:1100px}
.controls{display:flex;flex-direction:column;gap:6px;padding:10px 16px;border-bottom:1px solid var(--line)}
.row{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.row>b{font-size:12px;color:var(--muted);font-weight:600;min-width:56px}
.chip{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:999px;padding:2px 10px;
font:inherit;font-size:12px;cursor:pointer}
.chip[aria-pressed="true"]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.chip.link{border-style:dashed}
.sep{width:12px}
details{padding:8px 16px}
summary{cursor:pointer;font-weight:600}
.tables{display:flex;flex-wrap:wrap;gap:24px;margin-top:8px}
table.sum{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
table.sum th,table.sum td{padding:2px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
table.sum th:first-child,table.sum td:first-child{text-align:left}
table.sum th{color:var(--muted);font-weight:600}
table.sum tr.sel td{background:var(--okbg)}
.note{font-size:12px;color:var(--muted);margin-top:6px;max-width:900px}
main{padding:8px 16px 32px}
.scroll{overflow:auto;max-height:88vh;border:1px solid var(--line);background:var(--panel)}
table.grid{border-collapse:separate;border-spacing:0}
table.grid th{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);
padding:6px;text-align:left;vertical-align:top;font-size:12px;font-weight:600}
table.grid th.corner{left:0;z-index:3}
table.grid td{padding:4px 6px;vertical-align:top;border-bottom:1px solid var(--line)}
table.grid td.rh{position:sticky;left:0;z-index:1;background:var(--panel);font-size:12px;min-width:84px}
.stat{font-weight:400;color:var(--muted);font-variant-numeric:tabular-nums;margin-top:2px}
.pair{display:flex;gap:3px}
.pair img{width:var(--t);height:var(--t);display:block;background:var(--line)}
.meta{font-size:11px;color:var(--muted);margin-top:2px;font-variant-numeric:tabular-nums;white-space:nowrap}
.r{display:inline-block;min-width:15px;text-align:center;border-radius:3px;font-style:normal;font-weight:700;margin-left:1px}
.r.y{color:var(--ok);background:var(--okbg)}.r.n{color:var(--no);background:var(--nobg)}.r.x{color:var(--na)}
.cards{display:flex;flex-wrap:wrap;gap:10px}
.card{background:var(--panel);border:1px solid var(--line);padding:5px;border-radius:4px}
.card .cap{font-size:11px;margin-top:2px}
body.blind .ans{visibility:hidden}
.empty{padding:24px;color:var(--muted)}
@media (max-width:600px){:root{--t:120px}}
</style>
</head>
<body>
<header>
<h1>F2 柔和方向：全部图片</h1>
<div class="sub">20 张风景底图（10 类各 2 张，每个字母 2 次）× 每个条件 4 档（第 0 档 = 同一种子、没有字母的对照）。
每张图左边是原图（点开看 512 原尺寸），右边是 VLM 看到的 32px 视图（448 → 32 → 448）。
eye = 肉眼分数（eye.py；≤ 2 很难看出，3–5 仔细看能看到，≥ 6 明显）。
2B / 7B 后面两格：原图 | 32px，✓ 答对 ✗ 答错 – 没跑（四选一，随机 0.25）。</div>
<div class="sub" style="margin-top:4px"><b>注意：</b>eye 只对"明暗阴影"式字母可靠（lo、li、qs、paint、b、c、a）。
qr_sdxl 的字母由纹理、颜色和物体边界本身构成，eye 把纹理当成遮蔽，严重低估（例：u099 岩石里的 X，eye 1.0，一眼就能看出）。</div>
</header>
<div class="controls">
  <div class="row" id="conds"><b>条件</b></div>
  <div class="row" id="levels"><b>档位</b></div>
  <div class="row"><b>显示</b>
    <span id="mode"></span><span class="sep"></span><span id="view"></span><span class="sep"></span>
    <span id="size"></span><span class="sep"></span><span id="blind"></span></div>
</div>
<details><summary>汇总（随上面的条件选择更新）</summary>
<div class="tables"><div><h2>每个条件 × 档位（20 张的中位数 / 准确率）</h2><table class="sum" id="sumtab"></table></div>
<div><h2>按肉眼分数分组（所选条件，第 1–3 档，有 7B 结果的图）</h2><table class="sum" id="bintab"></table>
<div class="note">每组的准确率误差约 ±√(0.25·0.75/n)。不同方法的字母形状完整程度不同，混在一起分组只是粗看。
v✓ = 理想观察者能在图里找到字母（v 高于无字母图的第 99 百分位）。</div></div></div>
</details>
<main id="main"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById("data").textContent);
const I = {c:0,b:1,L:2,eye:3,con:4,surv:5,v:6,sem:7,opt:8,n2:9,p2:10,n7:11,p7:12};
const DEF = {conds:["lo_sd15","li0.5_sd15","li0.75_sdxl","qs1.5_sd15","qs1.5_sdxl","qr_sdxl"], levels:[3],
  mode:"grid", view:"both", size:200, blind:false};
let S;
try { S = Object.assign({}, DEF, JSON.parse(localStorage.getItem("f2gallery") || "{}")); } catch (e) { S = {...DEF}; }
const save = () => { try { localStorage.setItem("f2gallery", JSON.stringify(S)); } catch (e) {} };
const key = (c,b,L) => c + "|" + b + "|" + L;
const byKey = new Map(D.imgs.map(r => [key(r[I.c], r[I.b], r[I.L]), r]));
const fileOf = r => { const b = D.bases[r[I.b]]; return `${b.scene}_${b.letter}_k0_L${r[I.L]}`; };
const nat = r => `../${D.conds[r[I.c]].folder}/${fileOf(r)}.png`;
const sq = r => `sq/${D.conds[r[I.c]].folder}/${fileOf(r)}.jpg`;
const pLabel = (c, L) => { const p = c.params[L];
  return L === 0 ? "无字母" : c.kind === "dark" ? `暗 ${p} 级` : c.kind === "scale" ? `强度 ${p}` : `变暗 ${p}`; };
const med = a => { if (!a.length) return NaN; const s = [...a].sort((x,y)=>x-y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m-1] + s[m]) / 2; };
const mean = a => a.length ? a.reduce((x,y)=>x+y,0) / a.length : NaN;
const f2 = x => isNaN(x) ? "–" : x.toFixed(2);
const mark = (x, what) => x === null ? `<i class="r x" title="${what}: 没跑">–</i>`
  : x ? `<i class="r y" title="${what}: 对">✓</i>` : `<i class="r n" title="${what}: 错">✗</i>`;
const marks = r => `2B ${mark(r[I.n2],"2B 原图")}${mark(r[I.p2],"2B 32px")} · 7B ${mark(r[I.n7],"7B 原图")}${mark(r[I.p7],"7B 32px")}`;
const selConds = () => D.conds.map((c,i) => i).filter(i => S.conds.includes(D.conds[i].id));
const selLevels = () => [0,1,2,3].filter(L => S.levels.includes(L));

function chips(el, items, isOn, onClick) {
  for (const it of items) {
    const b = document.createElement("button");
    b.className = "chip" + (it.link ? " link" : ""); b.textContent = it.label; if (it.title) b.title = it.title;
    b.setAttribute("aria-pressed", it.link ? "false" : String(isOn(it.v)));
    b.onclick = () => { onClick(it); save(); build(); };
    el.appendChild(b);
  }
}
function toggle(arr, v) { const i = arr.indexOf(v); i < 0 ? arr.push(v) : arr.splice(i, 1); }
function controls() {
  const cs = document.getElementById("conds"); cs.querySelectorAll("button").forEach(b => b.remove());
  chips(cs, [...D.conds.map(c => ({v:c.id, label:c.id, title:c.desc})),
    {link:1, v:"new", label:"只看柔和"}, {link:1, v:"old", label:"只看 11-27"}, {link:1, v:"all", label:"全部"}],
    v => S.conds.includes(v), it => {
      if (!it.link) toggle(S.conds, it.v);
      else S.conds = D.conds.filter(c => it.v === "all" || (it.v === "new") === (c.era === "new")).map(c => c.id); });
  const lv = document.getElementById("levels"); lv.querySelectorAll("button").forEach(b => b.remove());
  chips(lv, [0,1,2,3].map(L => ({v:L, label:L ? `第 ${L} 档` : "第 0 档（无字母）"})), v => S.levels.includes(v),
    it => toggle(S.levels, it.v));
  const one = (id, items, k) => { const el = document.getElementById(id); el.innerHTML = "";
    chips(el, items, v => S[k] === v, it => { S[k] = it.v; }); };
  one("mode", [{v:"grid", label:"底图 × 条件"}, {v:"sorted", label:"按肉眼分数排序"}], "mode");
  one("view", [{v:"both", label:"原图 + 32px"}, {v:"native", label:"只看原图"}, {v:"sq", label:"只看 32px"}], "view");
  one("size", [{v:140, label:"小"}, {v:200, label:"中"}, {v:300, label:"大"}, {v:448, label:"原大"}], "size");
  one("blind", [{v:false, label:"显示答案"}, {v:true, label:"盲测：藏答案"}], "blind");
}
function pics(r) {
  const a = [];
  if (S.view !== "sq") a.push(`<a href="${nat(r)}" target="_blank"><img loading="lazy" src="${nat(r)}" alt="原图"></a>`);
  if (S.view !== "native") a.push(`<a href="${sq(r)}" target="_blank"><img loading="lazy" src="${sq(r)}" alt="32px 视图"></a>`);
  return `<div class="pair">${a.join("")}</div>`;
}
const meta = r => `<div class="meta">选项 ${r[I.opt].split("").join(" ")}<span class="ans"> · eye ${r[I.eye].toFixed(1)}`
  + ` · ${marks(r)}${r[I.L] ? " · v" + (r[I.surv] ? "✓" : "✗") : ""}</span></div>`;
function colStat(rs) {
  const l = rs.filter(r => r[I.L] > 0); if (!l.length) return "";
  const a = k => f2(mean(l.filter(r => r[k] !== null).map(r => r[k])));
  return `<div class="stat ans">eye ${med(l.map(r => r[I.eye])).toFixed(1)}<br>2B ${a(I.n2)} | ${a(I.p2)}<br>7B ${a(I.n7)} | ${a(I.p7)}</div>`;
}
function grid() {
  const cols = []; for (const c of selConds()) for (const L of selLevels()) cols.push([c, L]);
  if (!cols.length) return `<div class="empty">选至少一个条件和一个档位。</div>`;
  let h = `<div class="scroll"><table class="grid"><thead><tr><th class="corner">底图</th>`;
  for (const [c, L] of cols) {
    const rs = D.bases.map((b, i) => byKey.get(key(c, i, L))).filter(Boolean);
    h += `<th title="${D.conds[c].desc}">${D.conds[c].id} · L${L}<div class="stat">${pLabel(D.conds[c], L)}</div>${colStat(rs)}</th>`;
  }
  h += `</tr></thead><tbody>`;
  D.bases.forEach((b, i) => {
    h += `<tr><td class="rh">${b.scene}<br>${b.group}<br><span class="ans">字母 <b>${b.letter}</b></span></td>`;
    for (const [c, L] of cols) { const r = byKey.get(key(c, i, L)); h += `<td>${r ? pics(r) + meta(r) : ""}</td>`; }
    h += `</tr>`;
  });
  return h + `</tbody></table></div>`;
}
function sorted() {
  const cs = new Set(selConds()), ls = new Set(selLevels());
  const rs = D.imgs.filter(r => cs.has(r[I.c]) && ls.has(r[I.L])).sort((a, b) => a[I.eye] - b[I.eye]);
  if (!rs.length) return `<div class="empty">选至少一个条件和一个档位。</div>`;
  return `<div class="note">${rs.length} 张，肉眼分数从低到高。</div><div class="cards">` + rs.map(r => {
    const c = D.conds[r[I.c]], b = D.bases[r[I.b]];
    return `<div class="card">${pics(r)}<div class="cap">${c.id} · L${r[I.L]} · ${b.scene} ${b.group}`
      + `<span class="ans"> · 字母 <b>${b.letter}</b></span></div>${meta(r)}</div>`; }).join("") + `</div>`;
}
function summary() {
  const cs = new Set(selConds());
  let h = `<tr><th>条件</th><th>档</th><th>参数</th><th>eye</th><th>v✓</th><th>2B 原图</th><th>2B 32px</th><th>7B 原图</th><th>7B 32px</th></tr>`;
  D.conds.forEach((c, ci) => { for (const L of [1,2,3]) {
    const rs = D.imgs.filter(r => r[I.c] === ci && r[I.L] === L);
    const a = k => f2(mean(rs.filter(r => r[k] !== null).map(r => r[k])));
    h += `<tr class="${cs.has(ci) ? "sel" : ""}"><td>${L === 1 ? c.id : ""}</td><td>${L}</td><td>${pLabel(c, L)}</td>`
      + `<td>${med(rs.map(r => r[I.eye])).toFixed(1)}</td><td>${f2(mean(rs.map(r => r[I.surv])))}</td>`
      + `<td>${a(I.n2)}</td><td>${a(I.p2)}</td><td>${a(I.n7)}</td><td>${a(I.p7)}</td></tr>`; } });
  document.getElementById("sumtab").innerHTML = h;
  const bins = [[0,2,"< 2"],[2,3,"2–3"],[3,4.5,"3–4.5"],[4.5,9,"4.5–9"],[9,13,"9–13"],[13,1e9,"≥ 13"]];
  const pool = D.imgs.filter(r => cs.has(r[I.c]) && r[I.L] > 0 && r[I.n7] !== null);
  let g = `<tr><th>eye</th><th>n</th><th>2B 原图</th><th>2B 32px</th><th>7B 原图</th><th>7B 32px</th></tr>`;
  for (const [lo, hi, lab] of bins) {
    const rs = pool.filter(r => r[I.eye] >= lo && r[I.eye] < hi), a = k => f2(mean(rs.map(r => r[k])));
    g += `<tr><td>${lab}</td><td>${rs.length}</td><td>${a(I.n2)}</td><td>${a(I.p2)}</td><td>${a(I.n7)}</td><td>${a(I.p7)}</td></tr>`;
  }
  document.getElementById("bintab").innerHTML = g;
}
function build() {
  controls(); summary();
  document.documentElement.style.setProperty("--t", S.size + "px");
  document.body.classList.toggle("blind", S.blind);
  document.getElementById("main").innerHTML = S.mode === "grid" ? grid() : sorted();
}
build();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
