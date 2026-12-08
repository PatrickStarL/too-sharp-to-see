"""One self-contained HTML page with the F2 results so far (for the group meeting).

Reads f2/out/summary.csv and the overnight comparison sheets, embeds downsized images as base64,
and writes f2/out/overnight/site.html (open it in any browser, no server needed).
Teammates' figures are read from data/branch_preview/ (extracted from their branches with git show);
missing ones are shown as a placeholder.
Usage: python make_site.py
"""
import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image

from common import QC_OUT, REPO
from overnight import DIAGNOSTIC, METHODS, REFERENCES

OUT = QC_OUT / "overnight" / "site.html"
PREVIEW = REPO / "data" / "branch_preview"   # teammates' figures, extracted from their branches

GROUPS = [  # (label, idea, methods)
    ("直接叠加", "只把字母压暗，不重绘", ["overlay_sd15", "overlay_rv51"]),
    ("叠加后重绘", "叠加后 img2img 0.2–0.4", ["overlay-i2i0.2_sd15", "overlay-i2i0.3_sd15", "overlay-i2i0.4_sd15",
                                           "overlay-i2i0.3_rv51", "overlay-i2i0.3_sdxl"]),
    ("大块明暗留一半再重绘", "想法 1", ["overlay-coarse0.5-mid0.5-i2i0.4_sd15", "overlay-coarse0.5-mid0.5-i2i0.5_sd15",
                                  "overlay-coarse0.5-mid0.5-i2i0.5_rv51"]),
    ("ControlNet 引导重绘", "想法 2", ["cnredraw-s0.5_sd15", "cnredraw-s0.7_sd15", "cnredraw-s0.7-e0.6_sd15",
                                   "cnredraw-s0.7_rv51"]),
    ("局部重绘", "inpainting", ["inpaint-s0.5_sd15", "inpaint-s0.75_sd15"]),
]
RULES = [("pass_one_variable", "只改一个变量", "hp_drift_median"), ("pass_monotonic", "单调", "monotonic_rho"),
         ("pass_hidden_edges", "细节轮廓", "edge_corr_top"), ("pass_visible_far", "32px 模板", "tm_acc_top"),
         ("pass_smooth", "中间档", "n_mid_levels"), ("pass_realistic", "真实感 CLIP", "clip_drop_top")]


def img64(path, width, fmt="JPEG", quality=82):
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, fmt, quality=quality)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def figure(path, width, caption):
    if not Path(path).exists():
        return f'<p class="muted">（缺图：{Path(path).name}）</p>'
    return f'<figure><img src="{img64(path, width)}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'


def main():
    summ = {r["method"]: r for r in csv.DictReader(open(QC_OUT / "summary.csv"))}
    names = [m for _, _, ms in GROUPS for m in ms]
    names += [m for m, _ in METHODS if m not in names] + REFERENCES + DIAGNOSTIC
    group_of = {m: g for g, _, ms in GROUPS for m in ms}
    rows = []
    for m in names:
        if m not in summ:
            continue
        r = summ[m]
        f = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
        rows.append(dict(method=m, group=group_of.get(m, "参考" if m in REFERENCES else "诊断"),
                         native=f("qwen_native_top3"), px32=f("qwen_32px_top3"),
                         letter=[f("qwen_letter_native_top3"), f("qwen_letter_32px_top3")],
                         digit=[f("qwen_digit_native_top3"), f("qwen_digit_32px_top3")],
                         rules=[[lab, r.get(p, ""), f(k)] for p, lab, k in RULES]))
    data = json.dumps(rows, ensure_ascii=False)

    ov = QC_OUT / "overnight"
    html = TEMPLATE.replace("__DATA__", data).replace("__FIGS__", "\n".join([
        '<h2 id="imgs">看图</h2>',
        '<p>每行一种方法；每个场景放第 0、3、6 档（种子 0）。先看第 0 档像不像真实场景，再看第 6 档符号藏得怎样。</p>',
        '<div class="tabs"><button class="on" data-t="cR">字母 R</button><button data-t="c8">数字 8</button></div>',
        f'<div id="cR" class="tab">{figure(ov / "compare_R.jpg", 1400, "16 种方法 × 3 场景，字母 R")}</div>',
        f'<div id="c8" class="tab" hidden>{figure(ov / "compare_8.jpg", 1400, "16 种方法 × 3 场景，数字 8")}</div>',
    ])).replace("__DIAG__", figure(QC_OUT / "diag" / "gray_sheet.png", 900,
                                     "灰底上的模糊字母 R：上两行模糊 0.03（原尺寸 / 32px），下两行模糊 0.01；从左到右幅度 0–0.25")
                ).replace("__QY__", figure(PREVIEW / "qy_psy.png", 1100,
                                           "qingyang：Qwen 准确率随理想观察者信号的变化（paint 蓝，illusion 粉）")
                          ).replace("__QYPAIRS__", figure(PREVIEW / "qy_pairs_top.png", 1000,
                                                          "qingyang：信号相同的配对，左 paint（涂黑），右 illusion（重绘 0.7 伪装）")
                                    ).replace("__ANDY__", figure(PREVIEW / "andy_sheet.png", 1000,
                                                                 "Andy：inpaint-calibrated_sd15，字母 R，原尺寸和 32px"))
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F2 进展 · 11-26 组会</title>
<style>
:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;
 --native:#2a78d6;--px32:#eb6834;--good:#1baf7a;--bad:#d03b3b;--card:#ffffff}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--ink:#f2f1ec;--ink2:#bdbcb5;--muted:#8d8c86;--grid:#2e2d2a;
 --axis:#4a4944;--native:#4b93e8;--px32:#f07f4f;--good:#2bc48c;--bad:#ef6363;--card:#1e1e1c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:42px 0 10px;padding-top:8px;border-top:1px solid var(--grid)}
h3{font-size:16px;margin:20px 0 6px}.muted{color:var(--muted)}p{margin:6px 0}
nav{position:sticky;top:0;background:var(--bg);padding:8px 0;z-index:5;border-bottom:1px solid var(--grid)}
nav a{color:var(--ink2);text-decoration:none;margin-right:16px;font-size:14px}nav a:hover{color:var(--ink)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--grid);border-radius:10px;padding:14px 16px}
.card b{display:block;font-size:15px;margin-bottom:4px}.card .big{font-size:28px;font-weight:650;line-height:1.2}
.card.key{border-left:4px solid var(--native)}
figure{margin:12px 0}figure img{max-width:100%;border:1px solid var(--grid);border-radius:6px}
figcaption{color:var(--muted);font-size:13px}
.legend{display:flex;gap:18px;font-size:13px;color:var(--ink2);margin:6px 0 2px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:6px}
svg text{fill:var(--ink2);font-size:12px}svg .gl{stroke:var(--grid)}svg .ax{stroke:var(--axis)}
.tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--axis);border-radius:6px;
 padding:6px 9px;font-size:13px;box-shadow:0 2px 8px #0002;display:none;z-index:9}
table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{padding:5px 7px;border-bottom:1px solid var(--grid);text-align:left}
th{color:var(--ink2);font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums}
.ok{color:var(--good)}.no{color:var(--bad)}.grp td{background:transparent;color:var(--muted);font-weight:600;padding-top:12px}
.tabs button{border:1px solid var(--axis);background:var(--card);color:var(--ink2);padding:5px 12px;border-radius:6px;margin-right:6px;cursor:pointer}
.tabs button.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
ol li,ul li{margin:4px 0}code{font-size:13px;background:var(--grid);padding:1px 5px;border-radius:4px}
.toggle{font-size:13px;color:var(--ink2);margin:4px 0}
</style></head><body><main>
<h1>F2：藏在自然场景里的字母和数字</h1>
<p class="muted">16-824 期末项目 · 11-26 组会进展 · 模型 Qwen2-VL-2B，4 选 1，随机水平 0.25</p>
<nav><a href="#sum">结论</a><a href="#diag">诊断</a><a href="#qwen">Qwen 准确率</a><a href="#qc">质量检查</a><a href="#imgs">看图</a><a href="#team">组员分支</a><a href="#todo">要决定的事</a></nav>

<h2 id="sum">一句话结论</h2>
<div class="cards">
 <div class="card key"><b>字母本身没问题</b>灰底上最淡一档 Qwen 就 100% 认对；放进场景就认不出。挡住字母的是场景的大块明暗。</div>
 <div class="card"><b>过夜试了 16 种生成方法</b><span class="big">4032</span> 张图：每种 252 张 = 3 场景 × 6 符号（A K R 3 5 8）× 2 种子 × 7 档。</div>
 <div class="card"><b>还没有一种方法全部合格</b>"只改字母"和"缩小后认得出"做不到同时满足；只要重绘，字母以外也会变。</div>
 <div class="card key"><b>RQ2 最有希望的路线</b>qingyang：信号相同时，涂上去的字母缩小后 0.89 认对，伪装进场景的只有 0.41（p ≈ 1e-37）。</div>
</div>

<h2 id="diag">诊断：是字母的问题还是场景的问题？</h2>
<p>把同样的模糊字母放在纯灰底上，用和叠加法一样的幅度。从最淡的第 1 档（幅度 0.02）开始，Qwen 在原尺寸和 32px 下都 100% 认对；放进场景后，最高档也只有 0.3–0.4。</p>
__DIAG__

<h2 id="qwen">Qwen 准确率：原尺寸 vs 缩到 32px</h2>
<p>每种方法取最高 3 档（约 108 张），校准后的准确率。误差约 ±0.09。<b>如果"缩小有用"，橙色条应该明显比蓝色长。</b></p>
<div class="toggle">看：<span class="tabs"><button class="on" data-k="all">全部</button><button data-k="letter">只看字母</button><button data-k="digit">只看数字</button></span></div>
<div class="legend"><span><span class="sw" style="background:var(--native)"></span>原尺寸</span><span><span class="sw" style="background:var(--px32)"></span>32px 视图</span><span class="muted">虚线 = 随机 0.25；* 只有细纹理的诊断图，画面不真实，不是数据</span></div>
<div id="chart"></div>

<h2 id="qc">质量检查（每条规则是否通过）</h2>
<p class="muted">合格线：细节变化 &lt; 0.1；单调 ≥ 0.9；细节轮廓 &lt; 0.05；32px 模板 ≥ 0.9；中间档 ≥ 3；CLIP 下降 &lt; 0.02。前五条 11-24 提出，CLIP 那条 11-25 新加，都还没在组会上确认。</p>
<div id="qctable"></div>
<p class="muted">CLIP 那一列所有方法都通过，连阴影明显的叠加图也过了，说明它分不出真假，真实感还要靠人眼。</p>

__FIGS__

<h2 id="team">组员分支</h2>
<h3>qingyang：涂黑（paint）vs 伪装（illusion）</h3>
<p>先用很强的幅度（最高 1.0）把字母压暗，分两组：paint 只涂，illusion 再用 img2img 0.7 重绘，让字母变成森林里的空地。森林和雪山 × 10 字母 × 10 种子 × 7 档，每组 1400 张。</p>
<table><tr><th>信号相同的配对（n = 311）</th><th class="n">原尺寸</th><th class="n">32px</th></tr>
<tr><td>paint（涂上去）</td><td class="n">0.59</td><td class="n">0.89</td></tr>
<tr><td>illusion（伪装进场景）</td><td class="n">0.32</td><td class="n">0.41</td></tr></table>
<p class="muted">注意：重绘改的是整张图（细节变化约 1.0）；illusion 组选项概率最小值 0.82，低于 0.9；村庄场景失败，只用了森林和雪山。</p>
__QY__
__QYPAIRS__
<h3>Andy：校准过的局部重绘</h3>
<p>每组只重绘一次得到"终点图"，7 档是原图和终点图按比例混合。<code>inpaint-calibrated_sd15</code> 通过了前五条规则，细节变化只有 0.06。但第 6 档看起来仍是一块压暗的字母，Qwen 原尺寸 0.32、32px 0.35，缩小基本没帮上忙。</p>
__ANDY__

<h2 id="todo">需要组会决定</h2>
<ol>
 <li>RQ2 主实验要不要用 qingyang 的 paint vs illusion 对比？</li>
 <li>"只改一个变量"（细节变化 &lt; 0.1）要不要放宽？带重绘的方法基本都在 0.15 以上。</li>
 <li>三个分支都有 <code>f2/method_inpaint.py</code>，内容不同，合并前要统一命名。</li>
 <li>下一轮生成：只继续 SDXL（重绘 0.2 / 0.4、留一半明暗），放弃 ControlNet 重绘和 rv51？</li>
</ol>
</main><div class="tip" id="tip"></div>
<script>
const D=__DATA__;
const tip=document.getElementById('tip');
function showTip(e,h){tip.innerHTML=h;tip.style.display='block';tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px'}
function hideTip(){tip.style.display='none'}
const f2=v=>v==null?'–':Number.isInteger(v)?String(v):v.toFixed(2);
function val(r,k,i){return k==='all'?(i?r.px32:r.native):r[k][i]}
function chart(k){
 const rows=D.filter(r=>val(r,k,0)!=null),L=300,W=Math.min(1100,document.querySelector('main').clientWidth),
  bh=9,gap=2,rh=bh*2+gap+10,H=rows.length*rh+34,x=v=>L+v*(W-L-20);
 let s=`<svg width="${W}" height="${H}" role="img" aria-label="Qwen accuracy per method">`;
 for(const t of [0,.25,.5,.75,1]){s+=`<line class="gl" x1="${x(t)}" x2="${x(t)}" y1="0" y2="${H-24}"/><text x="${x(t)}" y="${H-8}" text-anchor="middle">${t}</text>`}
 s+=`<line x1="${x(.25)}" x2="${x(.25)}" y1="0" y2="${H-24}" stroke="var(--muted)" stroke-dasharray="4 3"/>`;
 rows.forEach((r,i)=>{const y=i*rh+4,a=val(r,k,0),b=val(r,k,1);
  s+=`<text x="${L-8}" y="${y+bh+4}" text-anchor="end">${r.method}${r.group==='诊断'?' *':''}</text>`;
  [[a,'var(--native)','原尺寸'],[b,'var(--px32)','32px']].forEach(([v,c,lab],j)=>{if(v==null)return;
   const yy=y+j*(bh+gap);
   s+=`<rect x="${L}" y="${yy}" width="${Math.max(2,x(v)-L)}" height="${bh}" rx="3" fill="${c}"/>`});
  s+=`<rect x="0" y="${y-3}" width="${W}" height="${rh-2}" fill="transparent" data-i="${i}"/>`});
 s+='</svg>';const el=document.getElementById('chart');el.innerHTML=s;
 el.querySelectorAll('rect[data-i]').forEach(h=>{const r=rows[+h.dataset.i];
  h.addEventListener('mousemove',e=>showTip(e,`<b>${r.method}</b><br>原尺寸 ${f2(val(r,k,0))}<br>32px ${f2(val(r,k,1))}<br>差距 ${f2(val(r,k,1)-val(r,k,0))}`));
  h.addEventListener('mouseleave',hideTip)})}
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-k]').forEach(x=>x.classList.toggle('on',x===b));chart(b.dataset.k)});
chart('all');addEventListener('resize',()=>chart(document.querySelector('[data-k].on').dataset.k));
let t='<table><tr><th>方法</th>'+D[0].rules.map(r=>`<th class="n">${r[0]}</th>`).join('')+'</tr>',g='';
for(const r of D){if(r.group!==g){g=r.group;t+=`<tr class="grp"><td colspan="7">${g}</td></tr>`}
 t+=`<tr><td>${r.method}${r.group==='诊断'?'（只有细纹理，不是数据）':''}</td>`+r.rules.map(([l,p,v])=>`<td class="n">${f2(v)} ${p==='PASS'?'<span class="ok">✓</span>':p==='FAIL'?'<span class="no">✗</span>':''}</td>`).join('')+'</tr>'}
document.getElementById('qctable').innerHTML=t+'</table>';
document.querySelectorAll('[data-t]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-t]').forEach(x=>{x.classList.toggle('on',x===b);document.getElementById(x.dataset.t).hidden=x!==b})});
</script></body></html>"""

if __name__ == "__main__":
    main()
