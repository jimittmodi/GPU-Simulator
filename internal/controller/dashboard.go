package controller

import "net/http"

func serveDashboard(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Write([]byte(dashboardHTML))
}

const dashboardHTML = `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>gpusim · GPU cluster</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0d1117;--panel:#161b22;--line:#30363d;--fg:#e6edf3;--mute:#8b949e;--g:#76b900;--b:#4493f8;--o:#d29922;--r:#f85149}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;align-items:baseline;gap:16px;padding:16px 24px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0}h1 b{color:var(--g)}.mute{color:var(--mute)}
main{padding:16px 24px;display:grid;gap:16px}
.tot{display:flex;gap:12px;flex-wrap:wrap}.tile{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:150px}
.tile .v{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.node{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
.nh{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap;margin-bottom:10px}.nh h2{margin:0;font-size:15px}
.pill{border:1px solid var(--line);border-radius:999px;padding:1px 8px;font-size:11px;color:var(--mute)}
.pill.ok{color:var(--g);border-color:#2f4f0f}.pill.warn{color:var(--o)}
.gpus{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px}
.gpu{border:1px solid var(--line);border-radius:8px;padding:9px;background:#0f141a}
.gpu .t{display:flex;justify-content:space-between;font-weight:600;margin-bottom:6px}
.bar{height:8px;background:#21262d;border-radius:4px;overflow:hidden;margin:3px 0 6px}
.bar i{display:block;height:100%}.mem i{background:var(--b)}.util i{background:var(--g)}
.row{display:flex;justify-content:space-between;color:var(--mute);font-size:11px;font-variant-numeric:tabular-nums}
.mig{display:flex;gap:3px;margin-top:6px}.mig div{flex:1;border:1px solid var(--line);border-radius:4px;padding:3px;font-size:10px;text-align:center;position:relative;overflow:hidden}
.mig div span{position:relative}.mig div i{position:absolute;left:0;bottom:0;top:0;background:rgba(68,147,248,.25)}
.pods{margin-top:6px;font-size:11px;color:var(--fg)}.pods div{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
svg{display:block;width:100%;height:26px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}th{color:var(--mute);font-weight:500}
.ph-ready,.ph-training{color:var(--g)}.ph-loading{color:var(--o)}.ph-failed{color:var(--r)}
</style></head><body>
<header><h1><b>gpusim</b> · simulated GPU cluster</h1><span class="mute" id="ts"></span>
<span class="mute" style="margin-left:auto"><a style="color:var(--b)" href="/metrics">/metrics</a> · <a style="color:var(--b)" href="/api/v1/nodes">/api/v1/nodes</a></span></header>
<main><div class="tot" id="tot"></div><div id="nodes"></div>
<div class="node"><div class="nh"><h2>Workloads</h2><span class="mute">reported by the gpusim workload emulator</span></div>
<table><thead><tr><th>Pod</th><th>Node</th><th>Engine</th><th>Model</th><th>Phase</th><th>GPUs</th><th>Mem/GPU</th><th>Util</th><th>Metrics</th></tr></thead><tbody id="wl"></tbody></table></div></main>
<script>
const hist={};
const f=(n,d=0)=>Number(n).toLocaleString(undefined,{maximumFractionDigits:d});
const gib=m=>(m/1024).toFixed(1);
function spark(id,v){const h=(hist[id]=(hist[id]||[]).concat([v]).slice(-60));const w=200,ht=26;
 const pts=h.map((x,i)=>((i/(59))*w).toFixed(1)+','+(ht-(x/100)*ht).toFixed(1)).join(' ');
 return '<svg viewBox="0 0 '+w+' '+ht+'" preserveAspectRatio="none"><polyline fill="none" stroke="#76b900" stroke-width="1.5" points="'+pts+'"/></svg>'}
function esc(s){return String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function tick(){
 try{const [nodes,wl]=await Promise.all([fetch('/api/v1/nodes').then(r=>r.json()),fetch('/api/v1/workloads').then(r=>r.json())]);
 let G=0,mem=0,used=0,pw=0,u=0;(nodes||[]).forEach(n=>n.gpus.forEach(g=>{G++;mem+=g.board.memoryMiB;used+=g.board.memoryUsedMiB;pw+=g.board.powerW;u+=g.board.util}));
 document.getElementById('tot').innerHTML=[['Nodes',(nodes||[]).length],['GPUs',G],['Memory used',gib(used)+' / '+gib(mem)+' GiB'],['Avg util',f(G?u/G:0)+'%'],['Power',f(pw/1000,1)+' kW'],['Workloads',(wl||[]).length]]
  .map(([k,v])=>'<div class="tile"><div class="mute">'+k+'</div><div class="v">'+v+'</div></div>').join('');
 document.getElementById('nodes').innerHTML=(nodes||[]).map(n=>{const L=n.labels||{},A=n.allocatable||{};
  const res=Object.entries(A).map(([k,v])=>'<span class="pill ok">'+esc(k)+': '+esc(v)+'</span>').join(' ')||'<span class="pill warn">no GPU resources advertised</span>';
  const drv=n.driver?'<span class="pill ok">driver '+esc(n.driver.version)+' · CUDA '+esc(n.driver.cuda)+'</span>':'<span class="pill warn">driver not loaded</span>';
  const share=L['nvidia.com/gpu.sharing-strategy']&&L['nvidia.com/gpu.sharing-strategy']!='none'?'<span class="pill">'+esc(L['nvidia.com/gpu.sharing-strategy'])+' ×'+esc(L['nvidia.com/gpu.replicas'])+'</span>':'';
  const mig=n.migConfig?'<span class="pill">mig.config='+esc(n.migConfig)+(L['nvidia.com/mig.config.state']?' ('+esc(L['nvidia.com/mig.config.state'])+')':'')+'</span>':'';
  return '<div class="node"><div class="nh"><h2>'+esc(n.node)+'</h2><span class="mute">'+n.gpus.length+'× '+esc(n.model.name)+'</span>'+drv+share+mig+res+'</div><div class="gpus">'+
  n.gpus.map(g=>{const b=g.board,mp=100*b.memoryUsedMiB/b.memoryMiB;
   const migs=g.migEnabled?'<div class="mig">'+(g.migDevices||[]).map(d=>'<div style="flex:'+d.computeSlices+'" title="'+esc(d.uuid)+'"><i style="width:'+(100*d.memoryUsedMiB/d.memoryMiB)+'%"></i><span>'+esc(d.profile)+'</span></div>').join('')+'</div>':'';
   const pods=(b.pods||[]).map(p=>'<div title="'+esc(p.namespace+'/'+p.pod)+'">▸ '+esc(p.namespace+'/'+p.pod)+(p.fraction?' ('+Math.round(p.fraction*100)+'%)':'')+'</div>').join('');
   return '<div class="gpu"><div class="t"><span>GPU '+g.index+'</span><span class="mute">'+f(b.tempC)+'°C · '+f(b.powerW)+' W</span></div>'+
   '<div class="row"><span>Memory</span><span>'+gib(b.memoryUsedMiB)+' / '+gib(b.memoryMiB)+' GiB</span></div><div class="bar mem"><i style="width:'+mp+'%"></i></div>'+
   '<div class="row"><span>Utilization</span><span>'+f(b.util)+'%</span></div><div class="bar util"><i style="width:'+b.util+'%"></i></div>'+spark(g.uuid,b.util)+migs+'<div class="pods">'+pods+'</div></div>'}).join('')+'</div></div>'}).join('');
 document.getElementById('wl').innerHTML=(wl||[]).map(w=>{const m=w.metrics||{};const d=w.devices||[];
  const met=Object.entries(m).slice(0,4).map(([k,v])=>esc(k)+'='+f(v,1)).join(' · ');
  return '<tr><td>'+esc(w.namespace+'/'+w.pod)+'</td><td>'+esc(w.node)+'</td><td>'+esc(w.engine)+'</td><td>'+esc(w.model)+'</td><td class="ph-'+esc(w.phase)+'">'+esc(w.phase)+(w.stale?' (stale)':'')+'</td><td>'+d.length+'</td><td>'+(d[0]?gib(d[0].memoryMiB)+' GiB':'-')+'</td><td>'+(d[0]?f(d[0].util)+'%':'-')+'</td><td class="mute">'+met+'</td></tr>'}).join('')||'<tr><td colspan="9" class="mute">No emulated workloads yet. Try examples/inference/vllm-llama3-8b.yaml</td></tr>';
 document.getElementById('ts').textContent='updated '+new Date().toLocaleTimeString();
 }catch(e){document.getElementById('ts').textContent='controller unreachable: '+e}
}
tick();setInterval(tick,2000);
</script></body></html>`
