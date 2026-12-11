"""Build an inline chat widget (HTML) from bench_irrigation/analysis.json."""
import json, os
import bench_irrigation as B

A = json.load(open(os.path.join(B.OUTDIR, "analysis.json")))
NICE = {"claude-opus-5-5": "Opus 5.5", "claude-sonnet-5-5": "Sonnet 5.5", "claude-haiku-5-5": "Haiku 5.5",
        "qwen3.5:4b-mlx": "Qwen3.5 4B (local)", "mlx:mlx-community/Qwen3.5-9B-4bit": "Qwen3.5 9B 4-bit (local)"}
MODES = {"code_profile": "Code + masked profile", "code_basic": "Code + headers only", "direct": "Read table, no code"}
summary = [{**s, "label": NICE.get(s["model"], s["model"])} for s in A["summary"]]
matrix = A["matrix"]
cols = [f"{s['model']}|{s['mode']}" for s in A["summary"]]
data = {"summary": summary, "modes": MODES, "matrix": matrix, "cols": cols,
        "colLabels": {c: f"{NICE.get(c.split('|')[0], c)} · {MODES[c.split('|')[1]]}" for c in cols}}

html = """<!doctype html><meta charset="utf-8"><style>
 body{color:var(--foreground)} .h{font-weight:600;margin:4px 0 6px} .sub{color:var(--muted-foreground);font-size:12px;margin-bottom:10px}
 .legend span{display:inline-flex;align-items:center;gap:5px;margin-right:14px;font-size:12px;color:var(--muted-foreground)}
 .legend i{width:10px;height:10px;border-radius:2px;display:inline-block}
 table{border-collapse:collapse;font-size:11px;margin-top:6px} td,th{padding:2px 3px;text-align:center;border-bottom:1px solid var(--border)}
 th{font-weight:500;color:var(--muted-foreground)} td.q{text-align:left;white-space:nowrap;padding-right:8px}
 .ok{color:#22a06b} .xx{color:#e5484d;font-weight:700} .tag{color:var(--muted-foreground)}
 .wrap{overflow-x:auto}
</style>
<div class="h">Correctness on irrigation_grant_impact_2026.xlsx (31 questions)</div>
<div class="sub">All models see masked data only. "Code" modes run the model's pandas on the real file locally.</div>
<div class="legend" id="lg"></div><svg id="c"></svg>
<div class="h" style="margin-top:14px">Per question (✓ correct · ✗ wrong)</div><div class="wrap"><table id="t"></table></div>
<script>
const D = __DATA__;
const COLORS = {code_profile:"var(--accent)", code_basic:"#8e8ef0", direct:"#f0a35e"};
const models = [...new Set(D.summary.map(s=>s.label))];
document.getElementById("lg").innerHTML = Object.entries(D.modes).map(([k,v])=>`<span><i style="background:${COLORS[k]}"></i>${v}</span>`).join("");
function draw(){
  const svg = document.getElementById("c"), W = svg.parentElement.clientWidth || 700;
  const rowH = 54, left = Math.min(190, W*0.3), H = models.length*rowH + 24, bw = 13;
  svg.setAttribute("width", W); svg.setAttribute("height", H);
  const x = v => left + (W-left-60) * v/31;
  let s = "";
  [0,10,20,31].forEach(v=>{ s += `<line x1="${x(v)}" x2="${x(v)}" y1="0" y2="${H-18}" stroke="var(--border)"/><text x="${x(v)}" y="${H-4}" font-size="10" text-anchor="middle" fill="var(--muted-foreground)">${v}</text>`; });
  models.forEach((m,i)=>{
    const y0 = i*rowH + 6;
    s += `<text x="${left-8}" y="${y0+bw*1.6}" font-size="12" text-anchor="end" fill="var(--foreground)">${m}</text>`;
    Object.keys(D.modes).forEach((mode,j)=>{
      const r = D.summary.find(z=>z.label===m && z.mode===mode); if(!r) return;
      const y = y0 + j*(bw+2);
      s += `<rect x="${left}" y="${y}" width="${Math.max(1,x(r.correct)-left)}" height="${bw}" rx="2" fill="${COLORS[mode]}"/>`;
      s += `<text x="${x(r.correct)+5}" y="${y+bw-3}" font-size="10" fill="var(--muted-foreground)">${r.correct}/${r.n} · ${r.avg_s}s</text>`;
    });
  });
  svg.innerHTML = s;
}
draw(); new ResizeObserver(draw).observe(document.body);
const t = document.getElementById("t");
t.innerHTML = `<tr><th></th>${D.cols.map(c=>`<th title="${D.colLabels[c]}">${D.colLabels[c].replace(" · ","<br>").replace("Code + masked profile","code+profile").replace("Code + headers only","code+headers").replace("Read table, no code","read table")}</th>`).join("")}</tr>` +
  D.matrix.map(r=>`<tr><td class="q" title="${r.question}">${r.qid} <span class="tag">${r.tags||""}</span></td>${D.cols.map(c=> c in r ? (r[c]?'<td class="ok">✓</td>':'<td class="xx">✗</td>') : '<td>·</td>').join("")}</tr>`).join("");
</script>"""
out = os.path.join(B.OUTDIR, "benchmark_widget.html")
open(out, "w").write(html.replace("__DATA__", json.dumps(data)))
print(out)
