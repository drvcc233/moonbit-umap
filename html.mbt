///|
/// Zero-dependency interactive HTML5 Canvas manifold explorer exporter for 2D/3D embeddings.
fn html_escape(s : String) -> String {
  let sb = StringBuilder()
  for ch in s {
    if ch == '&' {
      sb.write_string("&amp;")
    } else if ch == '<' {
      sb.write_string("&lt;")
    } else if ch == '>' {
      sb.write_string("&gt;")
    } else if ch == '"' {
      sb.write_string("&quot;")
    } else if ch == '\'' {
      sb.write_string("&#39;")
    } else {
      sb.write_char(ch)
    }
  }
  sb.to_string()
}

///|
fn round4(x : Double) -> Double {
  (x * 10000.0).round() / 10000.0
}

///|
/// Exports a 2D or 3D embedding (`emb.cols >= 2`) with optional integer cluster labels and
/// `EmbeddingReport` metrics as a standalone interactive HTML5 Canvas explorer page.
pub fn export_embedding_html(
  emb : Matrix,
  labels~ : Array[Int32]? = None,
  report~ : EmbeddingReport? = None,
  title~ : String = "Manifold Explorer",
) -> String raise ManifoldError {
  emb.validate_finite()
  if emb.rows < 1 || emb.cols < 2 {
    raise ManifoldError::InvalidShape(
      "HTML export requires at least 1 sample and 2 columns, got (\{emb.rows}, \{emb.cols})",
    )
  }
  match labels {
    Some(lbls) =>
      if lbls.length() != emb.rows {
        raise ManifoldError::InvalidShape(
          "labels length \{lbls.length()} != emb.rows \{emb.rows}",
        )
      }
    None => ()
  }
  let safe_title = html_escape(title)
  let pts = StringBuilder()
  pts.write_string("[")
  let is_3d = emb.cols >= 3
  for i = 0; i < emb.rows; i = i + 1 {
    if i > 0 {
      pts.write_string(",")
    }
    let lbl = match labels {
      Some(ls) => ls[i]
      None => 0
    }
    let x = round4(emb.get(i, 0))
    let y = round4(emb.get(i, 1))
    let z = if is_3d { round4(emb.get(i, 2)) } else { 0.0 }
    pts.write_string("[\{x},\{y},\{z},\{lbl},\{i}]")
  }
  pts.write_string("]")
  let rep_json = match report {
    Some(r) => report_to_json(r)
    None => "null"
  }
  let sb = StringBuilder()
  sb.write_string(
    "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">",
  )
  sb.write_string(
    "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
  )
  sb.write_string("<title>\{safe_title}</title><style>")
  sb.write_string(
    "body{margin:0;background:#0f172a;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;height:100vh;overflow:hidden}",
  )
  sb.write_string(
    "header{padding:12px 18px;background:#1e293b;border-bottom:1px solid #334155;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}",
  )
  sb.write_string(
    "h1{font-size:16px;margin:0;font-weight:600}.badges{display:flex;flex-wrap:wrap;gap:8px;font-size:12px}",
  )
  sb.write_string(
    ".badge{background:#0f172a;border:1px solid #475569;border-radius:999px;padding:4px 10px}",
  )
  sb.write_string(
    ".main{flex:1;display:flex;min-height:0}.canvas-wrap{flex:1;position:relative}canvas{width:100%;height:100%;display:block;cursor:grab}",
  )
  sb.write_string(
    "aside{width:220px;background:#1e293b;border-left:1px solid #334155;padding:12px;overflow:auto;font-size:13px}",
  )
  sb.write_string(
    ".leg{display:flex;align-items:center;gap:8px;padding:5px 8px;border-radius:6px;cursor:pointer;margin-bottom:4px;user-select:none}",
  )
  sb.write_string(
    ".leg:hover{background:#334155}.leg.off{opacity:0.35}.dot{width:10px;height:10px;border-radius:50%;display:inline-block}",
  )
  sb.write_string(
    "button{background:#3b82f6;color:#fff;border:none;border-radius:6px;padding:6px 10px;cursor:pointer;font-size:12px;width:100%;margin-bottom:10px}",
  )
  sb.write_string(
    "#tip{position:fixed;pointer-events:none;background:rgba(15,23,42,.95);border:1px solid #475569;border-radius:6px;padding:6px 9px;font-size:12px;display:none}",
  )
  sb.write_string(
    "</style></head><body><header><h1>\{safe_title}</h1><div class=\"badges\" id=\"badges\"></div></header>",
  )
  sb.write_string(
    "<div class=\"main\"><div class=\"canvas-wrap\"><canvas id=\"cv\"></canvas></div>",
  )
  sb.write_string(
    "<aside><button id=\"resetBtn\">Reset View</button><div id=\"legend\"></div></aside></div><div id=\"tip\"></div>",
  )
  sb.write_string(
    "<script>const DATA=\{pts.to_string()};const REPORT=\{rep_json};const IS3D=\{is_3d};",
  )
  sb.write_string(
    "const PAL=['#38bdf8','#fb923c','#4ade80','#f87171','#a78bfa','#fbbf24','#f472b6','#94a3b8','#a3e635','#2dd4bf'];",
  )
  sb.write_string(
    "const cv=document.getElementById('cv'),ctx=cv.getContext('2d'),tip=document.getElementById('tip');",
  )
  sb.write_string(
    "let zoom=1,px=0,py=0,yaw=0.45,pitch=0.3,drag=false,lx=0,ly=0,alt=false;const hidden=new Set();",
  )
  sb.write_string(
    "const bEl=document.getElementById('badges');if(REPORT){[['Algo',REPORT.algorithm],['N',REPORT.n_samples],['Trust',REPORT.trustworthiness.toFixed(4)],['Cont',REPORT.continuity.toFixed(4)],['Recall',REPORT.knn_recall.toFixed(4)],['Sil',REPORT.silhouette==null?'n/a':REPORT.silhouette.toFixed(4)],['KL',REPORT.kl_divergence==null?'n/a':REPORT.kl_divergence.toFixed(4)]].forEach(([k,v])=>{const s=document.createElement('span');s.className='badge';s.textContent=k+': '+v;bEl.appendChild(s);});}",
  )
  sb.write_string(
    "const uniq=[...new Set(DATA.map(p=>p[3]))].sort((a,b)=>a-b);const leg=document.getElementById('legend');",
  )
  sb.write_string(
    "uniq.forEach(c=>{const d=document.createElement('div');d.className='leg';d.innerHTML='<span class=\"dot\" style=\"background:'+PAL[Math.abs(c)%PAL.length]+'\"></span><span>Cluster '+c+'</span>';d.onclick=()=>{hidden.has(c)?hidden.delete(c):hidden.add(c);d.classList.toggle('off');draw();};leg.appendChild(d);});",
  )
  sb.write_string(
    "let mx=0,my=0,mz=0,span=1;(()=>{let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9,z0=1e9,z1=-1e9;DATA.forEach(([x,y,z])=>{x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);z0=Math.min(z0,z);z1=Math.max(z1,z);});mx=(x0+x1)/2;my=(y0+y1)/2;mz=(z0+z1)/2;span=Math.max(x1-x0,y1-y0,IS3D?z1-z0:0,1e-6);})();",
  )
  sb.write_string(
    "function proj(p){let x=(p[0]-mx)/span,y=(p[1]-my)/span,z=(p[2]-mz)/span;if(IS3D){const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);const x1=x*cy-z*sy,z1=x*sy+z*cy,y2=y*cp-z1*sp;x=x1;y=y2;}const W=cv.width,H=cv.height,sc=Math.min(W,H)*0.78*zoom;return [W/2+px+x*sc,H/2+py-y*sc];}",
  )
  sb.write_string(
    "let screenPts=[];function draw(){const r=cv.parentElement.getBoundingClientRect();cv.width=r.width;cv.height=r.height;ctx.clearRect(0,0,cv.width,cv.height);screenPts=[];for(const p of DATA){if(hidden.has(p[3]))continue;const [sx,sy]=proj(p);screenPts.push([sx,sy,p]);ctx.fillStyle=PAL[Math.abs(p[3])%PAL.length];ctx.beginPath();ctx.arc(sx,sy,4.2,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#0f172a';ctx.lineWidth=1;ctx.stroke();}}",
  )
  sb.write_string(
    "document.getElementById('resetBtn').onclick=()=>{zoom=1;px=0;py=0;yaw=0.45;pitch=0.3;draw();};",
  )
  sb.write_string(
    "cv.onmousedown=e=>{drag=true;alt=e.shiftKey||e.button===2;lx=e.clientX;ly=e.clientY;};window.onmouseup=()=>drag=false;",
  )
  sb.write_string(
    "window.onmousemove=e=>{if(drag){const dx=e.clientX-lx,dy=e.clientY-ly;lx=e.clientX;ly=e.clientY;if(IS3D&&alt){yaw+=dx*0.01;pitch+=dy*0.01;}else{px+=dx;py+=dy;}draw();return;}const rect=cv.getBoundingClientRect();const mxp=e.clientX-rect.left,myp=e.clientY-rect.top;let best=null,bd=100;for(const s of screenPts){const d=(s[0]-mxp)**2+(s[1]-myp)**2;if(d<bd){bd=d;best=s[2];}}if(best){tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';tip.textContent='#'+best[4]+' | C'+best[3]+' | ('+best[0]+', '+best[1]+(IS3D?', '+best[2]:'')+')';}else tip.style.display='none';};",
  )
  sb.write_string(
    "cv.onwheel=e=>{e.preventDefault();zoom*=e.deltaY<0?1.12:0.89;draw();};window.onresize=draw;draw();</script></body></html>",
  )
  sb.to_string()
}
