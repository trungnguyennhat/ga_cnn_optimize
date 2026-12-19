"use strict";
const $ = id => document.getElementById(id);
const colors = ["#1964d4","#b85005","#008064","#7940ce"];
const pages = ["Phát lại","Thuật toán","Phần cứng","Pareto & Test"];
const titles = ["Cuộc đua tìm kiếm kiến trúc","Cơ chế & Mô phỏng theo thế hệ","Chọn mô hình theo ngân sách","Kết quả test trên Pareto front"];
const tags = ["SEARCH REPLAY","ALGORITHM LAB","HARDWARE-AWARE NAS","FINAL EVALUATION"];
const all = runs.flatMap((r,i) => r.rows.map(x => Object.assign(x,{i, id:i+"-"+x.n})));
const tests = all.filter(x=>x.test);
const byId = id => all.find(x=>x.id===id);
const fmt = v => v==null ? "—" : v.toFixed(5);
const fmt4 = v => v==null ? "—" : v.toFixed(4);
const mil = v => +(v/1e6).toFixed(3)+"M";
const badge = i => '<b style="--c:'+colors[i]+'"><i class="dot"></i>'+runs[i].name+'</b>';
const options = (list,value) => list.map(([k,label])=>`<option value="${k}" ${k==value?"selected":""}>${label}</option>`).join("");
const methods = runs.map((r,i)=>[i,r.name]);
const best = xs => xs.reduce((a,b)=>!a||b.auc>a.auc?b:a,null);
const testAuc = x=>x.test.test_macro_auc_ovr;
let page=0, step=20, limit=60, focus=0, timer, stepTimer, picked, axis="p", pareto=false;
let testFilter=-1, showTest=true, algoStep=0;
const home={angle:.62,tilt:.36,zoom:1};
const camera={...home};
let drag=null;
const hidden = new Set();
const limits = {p:2,m:300,auc:.93};
const current = i => runs[i].rows[Math.min(step,runs[i].rows.length)-1];
const visible = () => runs.map((r,i)=>i).filter(i=>!hidden.has(i));
const frontOf = i => current(i)?.front || [];
const activeRows = () => all.filter(x=>!hidden.has(x.i)&&x.n<=step);
const group = (items,fn) => items.map(fn).join("");
const panel = html=>'<section class="panel">'+html+'</section>';
const stats = items=>'<div class="stats">'+group(items,([label,v])=>`<div><small>${label}</small><b>${v}</b></div>`)+'</div>';
const methodSelect = (id,v,extra=[])=>`<select id="${id}" aria-label="Thuật toán">${options([...extra,...methods],v)}</select>`;

function cards(){
  $("cards").hidden=![0,1,3].includes(page);
  $("cards").innerHTML=group(runs,(r,i)=>{
    const final=page===3, rows=final?r.rows.filter(x=>x.test):r.rows.slice(0,step);
    const value=final?Math.max(...rows.map(testAuc)):current(i)?.best;
    const spark=rows.map((x,j)=>[2+96*j/(final?rows.length-1:limit-1),31-27*((final?testAuc(x):x.best)-.92)/.028].join(",")).join(" ");
    const state=final?testFilter===i:focus===i;
    return `<button style="--c:${colors[i]}" data-focus="${i}" class="${state?"focus":""} ${!final&&page===0&&hidden.has(i)?"off":""}">
      <div class="spread">${badge(i)}<small>${final?rows.length+" mẫu":rows.length+"/"+r.rows.length}</small></div>
      <div class="spread"><strong>${fmt(value)}</strong><svg viewBox="0 0 100 34"><polyline points="${spark}" stroke="var(--c)" stroke-width="2" fill="none"/></svg></div>
      <small>${final?"Test AUC cao nhất":"Val AUC tốt nhất · "+frontOf(i).length+" Pareto"}</small></button>`;
  });
}

function architecture(x){
  if(!x)return '<p>Nhấn Phát để xem kiến trúc đầu tiên.</p>';
  const a=x.architecture;
  return `<div style="--c:${colors[x.i]}"><div class="spread">${badge(x.i)}<small>Evaluation #${x.n}</small></div>
    ${stats([["Val AUC",fmt(x.auc)],["Tham số",mil(x.p)],["MACs",mil(x.m)]])}
    <div class="spread"><small>64 × 64 × 3 → Conv 3×3</small><small>ReLU · ResNet</small></div>
    <div class="stages">${group(a.stage_blocks,(n,j)=>{
      const c=a.stage_channels[j], k=a.kernel_sizes[j];
      return `<div class="stage"><small>Stage ${j+1}</small>
       <div class="blocks">${('<i style="height:'+(22+10*Math.log2(c/16))+'px"></i>').repeat(n)}</div>
       <b>${n} block</b><br>${c} kênh<br><small>${k} × ${k}</small></div>`;
    })}</div>
    <p>AvgPool → Dropout ${a.dropout} → FC · 7 lớp</p></div>`;
}

function detail(x){
  const t=x.test;
  return architecture(x)+(t?`<h3 style="margin-top:16px">Huấn luyện lại · epoch tốt nhất ${t.epoch}/60</h3>
  ${stats([["Val AUC mới",fmt(t.val)],["Test AUC",fmt(testAuc(x))],["Accuracy",fmt(t.test_accuracy)],["Precision",fmt(t.test_macro_precision)],["Recall",fmt(t.test_macro_recall)],["Macro F1",fmt(t.test_macro_f1)]])}
  <small>Test loss ${fmt(t.test_loss)} · AUC, precision, recall và F1 tính theo macro.</small>`:"<p>Kiến trúc này nằm ngoài Pareto front cuối của lượt chạy.</p>");
}

function project(p,m,a){
  const {angle,tilt,zoom}=camera;
  const depth=p*Math.sin(angle)+m*Math.cos(angle);
  return [310+zoom*214*(p*Math.cos(angle)-m*Math.sin(angle)),
          200+zoom*214*(depth*Math.sin(tilt)-a*Math.cos(tilt))];
}

// Keep the SVG and its pointer target mounted throughout a gesture.
function orbit(svg){
  let frame,moved=false;
  svg.onpointerdown=e=>{
    if(!e.isPrimary||e.button!==0||drag)return;
    moved=false;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,...camera};
    e.target.setPointerCapture(e.pointerId);
  };
  svg.onpointermove=e=>{
    if(drag?.id!==e.pointerId)return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(!moved&&Math.hypot(dx,dy)<4)return;
    moved=true;
    svg.classList.add("dragging");
    const unit=2*Math.PI/svg.clientWidth;
    camera.angle=drag.angle+dx*unit;
    camera.tilt=Math.max(-1.4,Math.min(1.4,drag.tilt+dy*unit));
    if(!frame)frame=requestAnimationFrame(()=>{
      frame=null;
      for(const el of svg.querySelectorAll("[data-xyz]")){
        const [x,y]=project(...el.dataset.xyz.split(",").map(Number));
        el.setAttribute("cx",x);
        el.setAttribute("cy",y);
      }
      svg.querySelector(".grid3d").innerHTML=grid3d();
    });
  };
  svg.onlostpointercapture=e=>{
    if(drag?.id!==e.pointerId)return;
    drag=null;
    svg.classList.remove("dragging");
  };
  svg.addEventListener("click",e=>{
    if(moved&&e.detail)e.stopPropagation();
  },true);

}

const line=(x1,y1,x2,y2)=>`<line x1="${x1}" x2="${x2}" y1="${y1}" y2="${y2}" stroke="var(--line)"/>`;
const label=(x,y,t,anchor="middle")=>`<text x="${x}" y="${y}" text-anchor="${anchor}">${t}</text>`;
function grid3d(){
  let grid="";
  for(let k=-.5;k<=.5;k+=.25)grid+=line(...project(k,-.5,-.5),...project(k,.5,-.5))+line(...project(-.5,k,-.5),...project(.5,k,-.5));
  const origin=project(-.5,-.5,-.5);
  for(const [p,m,a,t] of [[.5,-.5,-.5,"Params"],[-.5,.5,-.5,"MACs"],[-.5,-.5,.5,"AUC"]]){
    const end=project(p,m,a);
    grid+=line(...origin,...end)+label(end[0],end[1]+(a>0?-6:17),t);
  }
  return grid;
}

function scatter(rows,final=false){
  const three=axis==="3", score=x=>final&&showTest?testAuc(x):x.auc;
  const onFront=x=>final||frontOf(x.i).includes(x.n);
  const dots=rows.filter(x=>!pareto||onFront(x)).sort((a,b)=>Number(onFront(a))-Number(onFront(b)));
  const scale=(v,k)=>Math.log10(v/(k==="p"?250000:50000000))/2.25;
  const y=v=>300-(v-.92)*10000;
  let grid="";
  if(three){
    grid='<g class="grid3d">'+grid3d()+'</g>';
  }else{
    for(let j=0;j<=5;j++){
      const v=.92+.005*j;
      grid+=line(65,y(v),737,y(v))+label(55,y(v)+4,v.toFixed(3),"end");
    }
    for(const tick of (axis==="p"?[.3,1,3,10,30]:[60,200,600,2000,6000])){
      const x=65+672*scale(tick*1e6,axis);
      grid+=line(x,18,x,300)+label(x,323,tick+"M");
    }
  }
  const points=group(dots,x=>{
    const xyz=[scale(x.p,"p")-.5,scale(x.m,"m")-.5,(score(x)-.934)/.028];
    const [cx,cy]=three?project(...xyz):[65+672*scale(x[axis],axis),y(score(x))];
    const r=three?6:4+6*scale(axis==="p"?x.m:x.p,axis==="p"?"m":"p");
    const fresh=!final&&x.n===step, sel=picked===x.id;
    return `<circle ${three?`data-xyz="${xyz}"`:""} tabindex="0" role="button" class="point ${fresh?"fresh":""}" data-point="${x.id}" cx="${cx}" cy="${cy}" r="${r}" fill="${colors[x.i]}" opacity="${onFront(x)||sel?1:fresh?.76:.28}" stroke="${sel||fresh?"var(--ink)":"var(--bg)"}" stroke-width="${sel?3:1.3}"><title>${runs[x.i].name} #${x.n} · AUC ${fmt(score(x))} · ${mil(x.p)} params · ${mil(x.m)} MACs</title></circle>`;
  });
  return `<div class="spread"><h2>${final&&showTest?"Test":"Validation"} AUC ↑</h2><div class="bar">
    ${final?`<select id="score" aria-label="AUC">${options([[1,"Test"],[0,"Validation"]],+showTest)}</select>`:`<label><input type="checkbox" id="only" ${pareto?"checked":""}> Chỉ Pareto</label>`}
    <select id="axis" aria-label="Trục biểu đồ">${options([["p","Tham số ↓"],["m","MACs ↓"],["3","3D"]],axis)}</select></div></div>
    <svg class="plot ${three?"orbit":""}" viewBox="0 0 ${three?"620 400":"760 340"}">${grid}${points}</svg>
    ${three?'<div class="bar"><button data-rotate="-1">↶ Xoay</button><button data-rotate="1">Xoay ↷</button><button data-zoom="-1">−</button><button data-zoom="1">+</button><button id="home3d">Góc ban đầu</button><small>Kéo ngang để xoay, kéo dọc để nghiêng. Bấm vào điểm để xem chi tiết.</small></div>':`<small>Trục X theo thang log · Kích thước điểm theo ${axis==="p"?"MACs":"tham số"} · Chọn điểm để xem chi tiết.</small>`}`;
}

function events(){
  const log=[];
  for(let n=step;n>0&&log.length<7;n--)for(const i of visible()){
    const x=runs[i].rows[n-1];
    if(!x)continue;
    const old=runs[i].rows[n-2];
    let message=x.best>(old?.best??0)?"★ Kỷ lục "+fmt(x.best):x.front.includes(n)?"Vào Pareto · "+x.front.length+" điểm":"";
    if(message)log.push(`<div class="spread"><small>#${n} ${badge(i)}</small><span>${message}</span></div>`);
  }
  return '<h2>Nhật ký tìm kiếm</h2><div class="stack">'+log.slice(0,7).join("")+'</div>';
}

function race(){
  const x=byId(picked)||current(focus);
  return '<div class="grid">'+panel(scatter(activeRows())+`<div class="keys">${group(runs,(r,i)=>`<label><input type="checkbox" data-toggle="${i}" ${hidden.has(i)?"":"checked"}>${badge(i)}</label>`)}</div>
    <div class="note">Điểm đậm thuộc Pareto của từng thuật toán theo cả ba mục tiêu. Viền đậm đánh dấu lượt mới hoặc điểm đang chọn. Các điểm trùng nhau có thể che nhau.</div>`)+
    panel('<div class="spread"><h2>Kiến trúc đang xem</h2><button data-page="1">Cơ chế →</button></div><br>'+architecture(x))+'</div>'+
    panel(events());
}

const labInfo=[
  ["Chọn đấu 3 cá thể","Lai ghép 80%","Đột biến 15%","Xếp hạng Pareto","Crowding distance"],
  ["Lấy mẫu đều","Bỏ kiến trúc đã thử","Đánh giá","Cập nhật Pareto"],
  ["10 bài toán con","4 láng giềng","Tạo cá thể","Tchebycheff chuẩn hóa","Cập nhật lân cận"],
  ["Quần thể + kho lưu trữ","Tính sức mạnh","Ước lượng mật độ","Chọn tối đa 10 cá thể","Sinh thế hệ mới"]
];
const labText=[
  "NSGA-II ưu tiên các lớp không bị áp đảo. Khi một lớp vượt số chỗ còn lại, khoảng cách crowding giúp giữ các nghiệm phân bố thưa.",
  "Random Search lấy mẫu không hoàn lại. Kết quả trước đó không định hướng lượt thử kế tiếp.",
  "MOEA/D phân rã ba mục tiêu bằng các vector trọng số. Một nghiệm mới có thể cải thiện nhiều bài toán con lân cận.",
  "SPEA2 đánh giá sức mạnh theo số nghiệm bị áp đảo và xét thêm mật độ. Kho chọn lọc có thể khác tập Pareto tích lũy."
];
function genes(x){
  const a=x.architecture;
  return [...a.stage_blocks,...a.stage_channels,...a.kernel_sizes,a.dropout];
}

const idBtn = n => `<button class="idBtn" data-jump="${n}">#${n}</button>`;
const deltaFmt = (a,b) => {const d=b-a;return (d>=0?"+":"")+d.toFixed(5);};
const srcTag = s => s==="init"?'<span class="tag new">Khởi tạo</span>':s==="child"?'<span class="tag new">Con mới</span>':s==="archive"?'<span class="tag old">Kho cũ</span>':'<span class="tag old">Cha mẹ cũ</span>';

function genStepDefs(i,g){
  if(i===0)return [
    g===0?"1 · Khởi tạo P₀":"1 · Sinh quần thể con Q"+g,
    g===0?"2 · Xếp hạng không áp đảo":"2 · Hợp nhất R"+g+" & Xếp hạng",
    "3 · Tính Crowding Distance",
    "4 · Chọn lọc sinh tồn P"+g
  ];
  if(i===3)return [
    g===0?"1 · Khởi tạo P₀":"1 · Sinh Q"+g+" & Hợp nhất U"+g,
    "2 · Sức mạnh S(i) & Raw R(i)",
    "3 · Mật độ D(i) & Fitness F(i)",
    "4 · Cập nhật kho lưu trữ A"+g
  ];
  if(i===2)return g===0
    ? ["1 · Khởi tạo 10 bài toán con","2 · Điểm biên & Tchebycheff"]
    : ["1 · Thứ tự duyệt & Điểm biên","2 · So sánh Tchebycheff lân cận","3 · Kết quả 10 bài toán con"];
  return ["1 · Lấy mẫu ngẫu nhiên (10 mẫu)","2 · Cập nhật Pareto & Hypervolume"];
}

function simTable(heads,rowsHtml){
  return `<div class="simTable"><table><thead><tr>${group(heads,h=>"<th>"+h+"</th>")}</tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
}

function offspringRows(r,ids,curN,hasFamily){
  return group(ids,n=>{
    const x=r.rows[n-1], f=x.family;
    const cols=[idBtn(n)];
    if(hasFamily){
      const p=f?`#${f.parents[0]} × #${f.parents[1]}`:"—";
      const mut=f?genes(x).filter((v,j)=>{const pair=f.parents.map(id=>genes(r.rows[id-1]));return v!==pair[f.mask[j]??0][j];}).length:0;
      const op=f?(f.mask.length?"Lai ghép":"Sao chép")+" · "+mut+" ĐB":"—";
      cols.push(p,op);
    }
    cols.push(fmt(x.auc),mil(x.p),mil(x.m));
    return `<tr class="${n===curN?"curRow":""}">${group(cols,c=>"<td>"+c+"</td>")}</tr>`;
  });
}

function renderNsga2Step(r,gen,s,curN){
  const g=gen.g;
  if(s===0){
    const explain=g===0
      ?"Lấy mẫu ngẫu nhiên 10 kiến trúc duy nhất trong không gian ResNet 13 gene, huấn luyện 20 epoch để đo <code>(Val AUC ↑, Params ↓, MACs ↓)</code>."
      :`Từ quần thể bố mẹ <b>P${g-1}</b> (10 cá thể), lặp 10 lần: chọn đấu 3 cá thể theo <code>(rank ↑, CD ↓)</code> lấy Bố & Mẹ → lai ghép đồng đều (80%) → đột biến từng gene (15%) → loại trùng lặp.`;
    const heads=g===0?["Cá thể","Val AUC ↑","Params ↓","MACs ↓"]:["Con mới","Bố × Mẹ","Toán tử","Val AUC ↑","Params ↓","MACs ↓"];
    return `<div class="formula">${explain}</div>
      ${stats([["Thế hệ",g===0?"Khởi tạo G0":"Thế hệ "+g],["Số cá thể mới",gen.offspring.length],["Khoảng lượt","#"+gen.range[0]+"–#"+gen.range[1]]])}
      ${simTable(heads,offspringRows(r,gen.offspring,curN,g>0))}`;
  }
  if(s===1){
    const explain=`Hợp nhất <b>${g===0?"P₀ (10 cá thể)":"R"+g+" = P"+(g-1)+" ∪ Q"+g+" ("+gen.combined.length+" cá thể)"}</b>. Cá thể A áp đảo B (<code>A ≻ B</code>) khi <code>AUC_A ≥ AUC_B</code>, <code>Params_A ≤ Params_B</code>, <code>MACs_A ≤ MACs_B</code> và tốt hơn ít nhất 1 mục tiêu. Đếm <code>n_p</code> (bị áp đảo) và <code>|S_p|</code> (áp đảo) để phân tầng Front.`;
    const chips=`<div class="frontChips">${group(gen.fronts,f=>`<div class="frontGroup"><b>F${f.rank}</b> (${f.members.length}): ${group(f.members,idBtn)}</div>`)}</div>`;
    const rowsHtml=group(gen.combined,e=>{
      const x=r.rows[e.n-1];
      return `<tr class="${e.n===curN?"curRow":""}"><td>${idBtn(e.n)}</td><td>${srcTag(e.src)}</td><td>${fmt(x.auc)}</td><td>${mil(x.p)}</td><td>${mil(x.m)}</td><td>${e.dominates}</td><td>${e.domCount}</td><td><span class="tag ${e.rank===0?"keep":"old"}">Front ${e.rank}</span></td></tr>`;
    });
    return `<div class="formula">${explain}</div>
      ${stats([["Ứng viên",gen.combined.length],["Số tầng Front",gen.fronts.length],["Front 0 (Pareto)",gen.fronts[0].members.length]])}
      ${chips}${simTable(["Cá thể","Nguồn","Val AUC","Params","MACs","Áp đảo |S_p|","Bị áp đảo n_p","Hạng"],rowsHtml)}`;
  }
  if(s===2){
    const explain=`Trong từng Front, sắp xếp theo từng mục tiêu <code>m ∈ {AUC, Params, MACs}</code>. Hai điểm biên nhận <code>∞</code>; các điểm giữa cộng <code>d_m = (f_m(i+1) − f_m(i−1)) / (f_m^max − f_m^min)</code>. Tổng <code>CD = d_AUC + d_Params + d_MACs</code>.`;
    const fmtPart=v=>v==null?"∞":v.toFixed(4);
    const rowsHtml=group(gen.combined,e=>{
      return `<tr class="${e.n===curN?"curRow":""}"><td><span class="tag ${e.rank===0?"keep":"old"}">F${e.rank}</span></td><td>${idBtn(e.n)}</td><td>${fmtPart(e.cdParts[0])}</td><td>${fmtPart(e.cdParts[1])}</td><td>${fmtPart(e.cdParts[2])}</td><td><b>${e.cd==null?"∞":e.cd.toFixed(4)}</b></td></tr>`;
    });
    return `<div class="formula">${explain}</div>
      ${simTable(["Front","Cá thể","d_AUC","d_Params","d_MACs","Tổng CD"],rowsHtml)}`;
  }
  const split=gen.fronts.find(f=>f.split);
  const newKept=gen.combined.filter(e=>e.kept&&e.src==="child").length;
  const explain=g===0
    ?"Ở thế hệ khởi tạo, cả 10 cá thể đều được giữ vào <b>P₀</b> cùng với <code>(rank, CD)</code> để làm quần thể bố mẹ cho Thế hệ 1."
    :split
      ?`Lấy lần lượt từ F₀. Tại tầng cắt <b>F${split.rank}</b> (${split.members.length} cá thể, còn ${split.taken} chỗ), sắp xếp theo <code>CD giảm dần</code> và chọn ${split.taken} cá thể phân bố thưa nhất vào <b>P${g}</b>.`
      :`Các tầng đầu vừa khít đúng 10 chỗ cho <b>P${g}</b>, không cần cắt giữa tầng bằng Crowding Distance.`;
  const rowsHtml=group(gen.combined,(e,idx)=>{
    return `<tr class="${e.kept?"keptRow":""} ${e.n===curN?"curRow":""}"><td>${idx+1}</td><td>${idBtn(e.n)}</td><td>${srcTag(e.src)}</td><td>F${e.rank}</td><td>${e.cd==null?"∞":e.cd.toFixed(4)}</td><td>${e.kept?'<span class="tag keep">Giữ vào P'+g+' ✓</span>':'<span class="tag drop">Loại ✗</span>'}</td></tr>`;
  });
  return `<div class="formula">${explain}</div>
    ${stats([["Giữ vào P"+g,"10 / "+gen.combined.length],[g===0?"Khởi tạo":"Con mới được giữ",g===0?"10 / 10":newKept+" / 10"],["Hypervolume",fmt4(gen.hv_before)+" → "+fmt4(gen.hv_after)+" ("+deltaFmt(gen.hv_before,gen.hv_after)+")"]])}
    ${simTable(["Thứ tự","Cá thể","Nguồn","Front","CD","Quyết định"],rowsHtml)}`;
}

function renderSpea2Step(r,gen,s,curN){
  const g=gen.g;
  if(s===0){
    const explain=g===0
      ?"Khởi tạo ngẫu nhiên 10 cá thể duy nhất <b>P₀</b> và đánh giá <code>(Val AUC ↑, Params ↓, MACs ↓)</code>."
      :`Từ kho lưu trữ <b>A${g-1}</b> (10 cá thể), chọn đấu nhị phân (k=2, Fitness <code>F</code> nhỏ thắng) để sinh 10 con <b>Q${g}</b>, sau đó hợp nhất thành tập ứng viên <b>U${g} = Q${g} ∪ A${g-1}</b> (${gen.candidates.length} cá thể).`;
    const heads=g===0?["Cá thể","Val AUC ↑","Params ↓","MACs ↓"]:["Con mới","Bố × Mẹ","Toán tử","Val AUC ↑","Params ↓","MACs ↓"];
    return `<div class="formula">${explain}</div>
      ${stats([["Kho cũ A"+(g>0?g-1:"—"),gen.archive_prev.length],["Con mới",gen.offspring.length],["Tổng ứng viên U"+g,gen.candidates.length]])}
      ${simTable(heads,offspringRows(r,gen.offspring,curN,g>0))}`;
  }
  if(s===1){
    const explain=`Với mỗi cá thể trong <b>U${g}</b>: Sức mạnh <code>S(i) = |{j : i ≻ j}|</code> (số cá thể bị i áp đảo). Raw Fitness <code>R(i) = ∑_{j ≻ i} S(j)</code> (tổng sức mạnh của các cá thể áp đảo i). <code>R(i) = 0</code> nghĩa là không bị áp đảo.`;
    const rowsHtml=group(gen.candidates,e=>{
      const x=r.rows[e.n-1];
      return `<tr class="${e.n===curN?"curRow":""}"><td>${idBtn(e.n)}</td><td>${srcTag(e.src)}</td><td>${fmt(x.auc)}</td><td>${mil(x.p)}</td><td>${mil(x.m)}</td><td><b>${e.strength}</b></td><td><span class="tag ${e.raw===0?"keep":"drop"}">${e.raw}</span></td></tr>`;
    });
    return `<div class="formula">${explain}</div>
      ${stats([["Tổng U"+g,gen.candidates.length],["Không bị áp đảo (R=0)",gen.nd_count],["Bị áp đảo (R>0)",gen.candidates.length-gen.nd_count]])}
      ${simTable(["Cá thể","Nguồn","Val AUC","Params","MACs","Sức mạnh S(i)","Raw R(i)"],rowsHtml)}`;
  }
  if(s===2){
    const explain=`Chuẩn hóa min-max 3 mục tiêu về <code>[0, 1]</code> trên <b>U${g}</b>. Chọn <code>k = ⌊√${gen.candidates.length}⌋ = ${gen.k}</code>. Tính khoảng cách Euclidean <code>σ_i^k</code> tới láng giềng thứ ${gen.k}, suy ra <code>D(i) = 1 / (σ_i^k + 2)</code> và <code>F(i) = R(i) + D(i)</code> (nhỏ hơn là tốt hơn).`;
    const rowsHtml=group(gen.candidates,e=>{
      return `<tr class="${e.n===curN?"curRow":""}"><td>${idBtn(e.n)}</td><td>${srcTag(e.src)}</td><td>${e.raw}</td><td>${e.kdist.toFixed(4)}</td><td>${e.density.toFixed(5)}</td><td><b>${e.fitness.toFixed(5)}</b></td></tr>`;
    });
    return `<div class="formula">${explain}</div>
      ${simTable(["Cá thể","Nguồn","Raw R(i)","Khoảng cách σ^"+gen.k,"Mật độ D(i)","Fitness F(i)"],rowsHtml)}`;
  }
  const newKept=gen.candidates.filter(e=>(e.status==="nd_kept"||e.status==="dom_fill")&&e.src==="child").length;
  const modeText=gen.selection_mode==="fill"
    ?`Có <b>${gen.nd_count} &lt; 10</b> nghiệm R=0 → giữ toàn bộ ${gen.nd_count} nghiệm R=0 và <b>bổ sung ${10-gen.nd_count} nghiệm</b> bị áp đảo có Fitness <code>F(i)</code> nhỏ nhất.`
    :gen.selection_mode==="truncate"
      ?`Có <b>${gen.nd_count} &gt; 10</b> nghiệm R=0 → thực hiện <b>cắt tỉa (truncation)</b>: lặp loại ${gen.nd_count-10} nghiệm có khoảng cách tới láng giềng gần nhất nhỏ nhất.`
      :`Có đúng <b>10 nghiệm R=0</b> → đưa toàn bộ vào kho lưu trữ <b>A${g}</b>.`;
  const badgeFor=e=>e.status==="nd_kept"?'<span class="tag keep">Giữ (R=0) ✓</span>':e.status==="dom_fill"?'<span class="tag warn">Bổ sung (F thấp) ✓</span>':e.status==="truncated"?`<span class="tag trunc">Cắt tỉa #${e.truncOrder} ✗</span>`:'<span class="tag drop">Loại ✗</span>';
  const rowsHtml=group(gen.candidates,e=>{
    const keep=e.status==="nd_kept"||e.status==="dom_fill";
    return `<tr class="${keep?"keptRow":""} ${e.n===curN?"curRow":""}"><td>${idBtn(e.n)}</td><td>${srcTag(e.src)}</td><td>${e.raw}</td><td>${e.density.toFixed(5)}</td><td><b>${e.fitness.toFixed(5)}</b></td><td>${badgeFor(e)}</td></tr>`;
  });
  return `<div class="formula">${modeText}</div>
    ${stats([["Chế độ chọn",gen.selection_mode==="fill"?"Bổ sung (R<10)":gen.selection_mode==="truncate"?"Cắt tỉa (R>10)":"Khớp đủ 10"],[g===0?"Khởi tạo":"Con mới vào A"+g,g===0?"10 / 10":newKept+" / 10"],["Hypervolume",fmt4(gen.hv_before)+" → "+fmt4(gen.hv_after)+" ("+deltaFmt(gen.hv_before,gen.hv_after)+")"]])}
    ${simTable(["Cá thể","Nguồn","R(i)","D(i)","Fitness F(i)","Kết quả"],rowsHtml)}`;
}

function renderMoeadStep(r,gen,s,curN){
  const g=gen.g, W=r.weights, NB=r.neighborhoods;
  const wStr=w=>`(${w[0].toFixed(2)}, ${w[1].toFixed(2)}, ${w[2].toFixed(2)})`;
  const idealStr=`(1−AUC: ${gen.ideal[0].toFixed(5)}, P: ${mil(gen.ideal[1])}, M: ${mil(gen.ideal[2])})`;
  if(g===0){
    if(s===0){
      const rowsHtml=group(gen.slots,sl=>{
        const x=r.rows[sl.n-1];
        return `<tr class="${sl.n===curN?"curRow":""}"><td><b>BT ${sl.slot}</b></td><td><code>${wStr(W[sl.slot-1])}</code></td><td>${NB[sl.slot-1].map(k=>"BT"+k).join(", ")}</td><td>${idBtn(sl.n)}</td><td>${fmt(x.auc)}</td><td>${mil(x.p)}</td><td>${mil(x.m)}</td></tr>`;
      });
      return `<div class="formula">Khởi tạo 10 vector trọng số <code>w_i = (w_AUC, w_P, w_M)</code> trải đều trên simplex 3 mục tiêu, xác định 4 láng giềng gần nhất <code>B(i)</code> theo khoảng cách Euclidean trên trọng số, và gán ngẫu nhiên 10 cá thể đầu <code>#1–#10</code>.</div>
        ${simTable(["Bài toán","Trọng số w_i","Láng giềng B(i)","Cá thể","Val AUC","Params","MACs"],rowsHtml)}`;
    }
    const rowsHtml=group(gen.slots,sl=>{
      const x=r.rows[sl.n-1];
      return `<tr class="${sl.n===curN?"curRow":""}"><td><b>BT ${sl.slot}</b></td><td><code>${wStr(W[sl.slot-1])}</code></td><td>${idBtn(sl.n)}</td><td>${fmt(x.auc)}</td><td>${mil(x.p)}</td><td>${mil(x.m)}</td><td><b>${sl.score.toFixed(5)}</b></td></tr>`;
    });
    return `<div class="formula">Thiết lập điểm lý tưởng <code>z* = ${idealStr}</code>. Tính khoảng cách Tchebycheff chuẩn hóa: <code>g^te(x | w_i) = max_m [ max(w_{i,m}, 10⁻⁶) · (f_m(x) − z*_m) / (z^nad_m − z*_m) ]</code> (càng nhỏ càng tốt).</div>
      ${simTable(["Bài toán","Trọng số w_i","Cá thể","Val AUC","Params","MACs","Điểm g^te ↓"],rowsHtml)}`;
  }
  if(s===0){
    const orderChips=gen.order.map((k,idx)=>`<span class="entrant">${idx+1}. BT${k}</span>`).join("");
    return `<div class="formula">Mỗi thế hệ MOEA/D duyệt 10 bài toán con theo một <b>hoán vị ngẫu nhiên</b>. Sau mỗi lần đánh giá con mới, điểm lý tưởng <code>z*</code> và biên trên <code>z^nad</code> được cập nhật ngay lập tức trước khi so sánh lân cận.</div>
      ${stats([["Thế hệ","Thế hệ "+g],["Lượt đánh giá","#"+gen.range[0]+"–#"+gen.range[1]],["Biên lý tưởng z* cuối",idealStr]])}
      <p><b>Thứ tự duyệt 10 bài toán con trong Thế hệ ${g}:</b></p><div class="draw">${orderChips}</div>`;
  }
  if(s===1){
    const rowsHtml=group(gen.updates,u=>{
      const checksHtml=group(u.checks,c=>`<span class="tag ${c.replaced?"keep":"drop"}">BT${c.slot} (#${c.old_n}): ${c.old_score.toFixed(4)} → ${c.new_score.toFixed(4)} ${c.replaced?"✓ Thay":"✗"}</span>`);
      return `<tr class="${u.n===curN?"curRow":""}"><td>${idBtn(u.n)}</td><td><b>BT ${u.subproblem}</b></td><td>#${u.parents[0]} × #${u.parents[1]}</td><td><div class="checks">${checksHtml}</div></td></tr>`;
    });
    return `<div class="formula">Với mỗi bài toán con <code>i</code>, rút 2 bố mẹ có hoàn lại từ 4 láng giềng <code>B(i)</code> để sinh con mới <code>y</code>. Duyệt ngẫu nhiên các vị trí <code>j ∈ B(i)</code>: nếu <code>g^te(y | w_j) &lt; g^te(x_j | w_j)</code> thì thay thế (tối đa <b>2 lần thay</b> mỗi con).</div>
      ${simTable(["Con mới","Bài toán","Bố × Mẹ","So sánh g^te trên lân cận B(i)"],rowsHtml)}`;
  }
  const changed=gen.slots.filter(sl=>sl.n!==sl.prev_n).length;
  const totalRep=gen.updates.reduce((acc,u)=>acc+u.checks.filter(c=>c.replaced).length,0);
  const rowsHtml=group(gen.slots,sl=>{
    const ch=sl.n!==sl.prev_n;
    return `<tr class="${ch?"keptRow":""} ${sl.n===curN?"curRow":""}"><td><b>BT ${sl.slot}</b></td><td><code>${wStr(W[sl.slot-1])}</code></td><td>${sl.prev_n?idBtn(sl.prev_n):"—"}</td><td>${idBtn(sl.n)}</td><td>${ch?'<span class="tag keep">Cập nhật ✓</span>':'<span class="tag drop">Giữ nguyên</span>'}</td><td><b>${sl.score.toFixed(5)}</b></td></tr>`;
  });
  return `<div class="formula">Tổng hợp trạng thái 10 bài toán con sau khi hoàn tất 10 lượt cập nhật của <b>Thế hệ ${g}</b>. Một cá thể tốt có thể đồng thời giữ nhiều bài toán con lân cận.</div>
    ${stats([["Vị trí đổi nghiệm",changed+" / 10"],["Tổng lượt thay thế",totalRep],["Hypervolume",fmt4(gen.hv_before)+" → "+fmt4(gen.hv_after)+" ("+deltaFmt(gen.hv_before,gen.hv_after)+")"]])}
    ${simTable(["Bài toán","Trọng số w_i","Đầu thế hệ","Cuối thế hệ","Trạng thái","g^te cuối ↓"],rowsHtml)}`;
}

function renderRandomStep(r,gen,s,curN){
  const g=gen.g;
  if(s===0){
    const rowsHtml=group(gen.samples,n=>{
      const x=r.rows[n-1];
      const rec=gen.best_before!=null&&x.auc>gen.best_before;
      return `<tr class="${n===curN?"curRow":""}"><td>${idBtn(n)}</td><td>${fmt(x.auc)}</td><td>${mil(x.p)}</td><td>${mil(x.m)}</td><td>${rec?'<span class="tag keep">Vượt kỷ lục cũ ★</span>':gen.pareto_added.includes(n)?'<span class="tag new">Vào Pareto</span>':'<span class="tag drop">Bình thường</span>'}</td></tr>`;
    });
    return `<div class="formula">Random Search lấy mẫu đồng đều <b>không hoàn lại</b> 10 kiến trúc mới, hoàn toàn độc lập với các đợt trước (không chọn lọc, không lai ghép, không đột biến).</div>
      ${stats([["Đợt lấy mẫu","Đợt "+(g+1)+" / 6"],["Khoảng lượt","#"+gen.range[0]+"–#"+gen.range[1]],["AUC cao nhất đợt",fmt(Math.max(...gen.samples.map(n=>r.rows[n-1].auc)))]])}
      ${simTable(["Cá thể","Val AUC ↑","Params ↓","MACs ↓","Ghi chú"],rowsHtml)}`;
  }
  return `<div class="formula">Sau khi đánh giá 10 mẫu mới, cập nhật tập <b>Pareto tích lũy</b> bằng cách loại bỏ các nghiệm bị áp đảo và tính lại <b>Hypervolume 3D</b>.</div>
    ${stats([["Val AUC tốt nhất",(gen.best_before==null?"—":fmt(gen.best_before))+" → "+fmt(gen.best_after)],["Vào / Rời Pareto","+"+gen.pareto_added.length+" / −"+gen.pareto_removed.length],["Hypervolume",fmt4(gen.hv_before)+" → "+fmt4(gen.hv_after)+" ("+deltaFmt(gen.hv_before,gen.hv_after)+")"]])}
    <div class="frontChips">
      <div class="frontGroup"><b>Vào Pareto trong đợt:</b> ${gen.pareto_added.length?group(gen.pareto_added,idBtn):"<small>Không có</small>"}</div>
      <div class="frontGroup"><b>Bị áp đảo loại ra:</b> ${gen.pareto_removed.length?group(gen.pareto_removed,idBtn):"<small>Không có</small>"}</div>
      <div class="frontGroup"><b>Pareto cuối đợt (${gen.pareto_end.length}):</b> ${group(gen.pareto_end,idBtn)}</div>
    </div>`;
}

function generationSim(i,g,curN){
  const r=runs[i], gen=r.generations[g];
  const defs=genStepDefs(i,g);
  const s=Math.min(algoStep,defs.length-1);
  algoStep=s;
  const genLabel=k=>i===1?`Đợt ${k+1}`:(k===0?"Khởi tạo G0":`Thế hệ ${k}`);
  const body=i===0?renderNsga2Step(r,gen,s,curN):i===3?renderSpea2Step(r,gen,s,curN):i===2?renderMoeadStep(r,gen,s,curN):renderRandomStep(r,gen,s,curN);
  return `<div class="genBar" role="tablist" aria-label="Chọn thế hệ">${group(r.generations,(item,k)=>`<button data-gen="${k}" class="${k===g?"active":""}">${genLabel(k)} <small style="color:inherit;opacity:.8">(#${item.range[0]}–${item.range[1]})</small></button>`)}</div>
    <section class="simBox">
      <div class="spread">
        <h3>Mô phỏng &amp; Tính toán · ${genLabel(g)} (#${gen.range[0]}–#${gen.range[1]})</h3>
        <div class="bar">
          <button id="prevStep" ${s===0&&g===0?"disabled":""}>← Bước trước</button>
          <button id="playGenSteps">${stepTimer?"Ⅱ Dừng":"▶ Chạy từng bước"}</button>
          <button id="nextStep" ${s===defs.length-1&&g===5?"disabled":""}>Bước tiếp →</button>
        </div>
      </div>
      <div class="stepBar">${group(defs,(label,idx)=>`<button data-algostep="${idx}" class="${idx===s?"active":""}">${label}</button>`)}</div>
      <div class="stepBody">${body}</div>
    </section>`;
}

function familyView(x,i){
  const f=x?.family;
  if(!f){
    return i===1?'<div class="note">Random Search lấy mẫu độc lập nên không có bố mẹ, lai ghép hay đột biến.</div>':
      `<div class="note">Lượt 1–10 lấy mẫu khởi tạo độc lập.</div><button data-jump="11">Xem con đầu tiên · #11 →</button>`;
  }
  const parents=f.parents.map(n=>runs[i].rows[n-1]);
  const names=["Bố","Mẹ"], sources=["father","mother"];
  const pair=parents.map(genes), child=genes(x);
  const cross=f.mask.length>0;
  const from=j=>f.mask[j]??0;
  const before=child.map((_,j)=>pair[from(j)][j]);
  const changed=child.map((v,j)=>v!==before[j]);
  const rules=[
    "Hai lần chọn 3 cá thể. Ưu tiên rank thấp, sau đó crowding cao. Nếu hòa, lấy cá thể xuất hiện trước. ∞ là điểm biên.",
    "",
    `Bài toán con ${f.subproblem} · Rút hai lần có hoàn lại từ 4 vị trí lân cận. Một kiến trúc có thể chiếm nhiều vị trí.`,
    "Mỗi lượt rút 2 cá thể có hoàn lại từ kho lưu trữ. Fitness thấp hơn thắng, nếu hòa lấy cá thể đầu tiên."
  ];
  const draw=f.rounds?group(f.rounds,(round,k)=>`<div><b>${names[k]}</b> ${group(round,c=>{
    const score=i===0?`rank ${c.rank} · CD ${c.crowd==null?"∞":c.crowd.toFixed(4)}`:`F ${c.fitness.toFixed(5)}`;
    return `<span class="entrant ${c.n===f.parents[k]?sources[k]:""}">#${c.n} · ${score}</span>`;
  })}</div>`):`<div>${group(f.pool,n=>`<span class="entrant ${sources[f.parents.indexOf(n)]||""}">#${n}</span>`)}</div>`;
  const row=(label,values,style,stage)=>`<tr class="${stage}"><th>${label}</th>${group(values,(v,j)=>`<td class="${style(j)}" style="--j:${j}">${v}</td>`)}</tr>`;
  return `<section class="family">
    <div class="spread"><h3>Chi tiết sinh con #${x.n} · Tái dựng từ seed 42</h3><button id="animateGenes">▶ Xem từng bước</button></div>
    <h3>1 · Chọn bố mẹ</h3><small>${rules[i]}</small>
    <div class="draw">${draw}</div>
    <div class="bar">${group(parents,(p,k)=>`<button class="${sources[k]}" data-jump="${p.n}">${names[k]} #${p.n} · AUC ${fmt(p.auc)} ↗</button>`)}</div>
    <h3>2 · ${cross?"Lai ghép đồng đều":"Bỏ qua lai ghép · sao chép bố"}</h3>
    <small>Xác suất lai 80% mỗi lần sinh. Xanh dương lấy từ bố, tím lấy từ mẹ.</small>
    <div class="geneScroll"><table class="genes">
      <thead><tr><th>13 gene</th><th colspan="4">Số block</th><th colspan="4">Số kênh</th><th colspan="4">Kernel</th><th>Drop</th></tr></thead>
      <tbody>${group(pair,(values,k)=>row(names[k]+" #"+f.parents[k],values,j=>from(j)===k?sources[k]:"unused","parent"))}
      ${row("Trước đột biến",before,j=>sources[from(j)],"mix")}
      ${row("Con #"+x.n,child,j=>changed[j]?"mutant":sources[from(j)],"child")}</tbody>
    </table></div>
    <div class="mutation"><h3>3 · Đột biến · ${changed.filter(Boolean).length}/13 gene</h3>
    <small>Xác suất 15% trên từng gene. ${changed.some(Boolean)?group(child,(v,j)=>changed[j]?`<span class="entrant mutant">${j===12?"Dropout":["Block","Kênh","Kernel"][Math.floor(j/4)]+" S"+(j%4+1)} · ${before[j]} → ${v}</span>`:""):"Không có gene thay đổi."}</small>
    <div class="note">✓ Khớp 13 gene trong log #${x.n}. ${f.skipped?`Đã bỏ qua ${f.skipped} lần sinh trùng trước đó. `:""}Quan hệ bố mẹ được suy ra từ mã nguồn, seed và fitness đã lưu.</div></div>
  </section>`;
}

function lab(){
  const i=focus, r=runs[i], n=Math.min(step,r.rows.length);
  const g=n>0?Math.min(5,Math.floor((n-1)/10)):0;
  const phase=i===1?`Đợt ${g+1} / 6`:g===0?"Quần thể đầu (G0)":`Thế hệ ${g} / 5`;
  return '<div class="grid">'+panel(`<div style="--c:${colors[i]}"><div class="spread"><h2>${badge(i)}</h2><b>${phase} · Lượt #${n||"—"}</b></div>
    ${generationSim(i,g,n)}
    ${familyView(current(i),i)}
    <details><summary>Tóm tắt chu trình thuật toán</summary><p>${labText[i]}</p><div class="flow">${group(labInfo[i],(s,j)=>`<span style="animation-delay:${j*.8}s">${j+1} · ${s}</span>`)}</div></details>
    <br><br><h3>Lịch sử 60 lượt đánh giá (mỗi hàng = 1 thế hệ)</h3>
    <div class="tiles">${group(r.rows,x=>`<button data-jump="${x.n}" class="${x.n===n?"current":frontOf(i).includes(x.n)?"front":""}" style="opacity:${x.n>n?.4:1}">${x.n}</button>`)}</div>
    <small>Viền màu = thuộc Pareto tại lượt đang xem · Chọn số để tua đến lượt đó.</small>
    ${stats([["Đã đánh giá",n],["Pareto",frontOf(i).length],["Hypervolume",fmt(current(i)?.hv)]])}</div>`)+panel(architecture(current(i)))+'</div>';
}

const fits=x=>x.p<=limits.p*1e6&&x.m<=limits.m*1e6&&x.auc>=limits.auc;
function table(rows,final){
  const heads=["Phương pháp","Lượt","Params","MACs","Val AUC",...(final?["Val sau train","Test AUC","Accuracy","Macro F1","Precision","Recall"]:[]),""];
  return `<div class="scroll"><table><thead><tr>${group(heads,h=>"<th>"+h+"</th>")}</tr></thead><tbody>${group(rows,x=>{
    const t=x.test;
    const values=[badge(x.i),"#"+x.n,mil(x.p),mil(x.m),fmt(x.auc)];
    if(final)values.push(fmt(t.val),"<b class='accent'>"+fmt(testAuc(x))+"</b>",...[t.test_accuracy,t.test_macro_f1,t.test_macro_precision,t.test_macro_recall].map(fmt));
    return `<tr class="${picked===x.id?"picked":""}">${group(values,v=>"<td>"+v+"</td>")}<td><button data-detail="${x.id}">Chi tiết</button></td></tr>`;
  })}</tbody></table></div>`;
}
function hardware(){
  const eligible=all.filter(x=>x.n<=limit&&fits(x));
  const top=runs.map((r,i)=>best(eligible.filter(x=>x.i===i))).filter(Boolean).sort((a,b)=>b.auc-a.auc);
  return '<div class="grid">'+panel(`<h2>Giới hạn tài nguyên</h2><p>Chọn theo AUC validation trên toàn bộ ${limit} lượt của mỗi phương pháp. MACs tính cho một ảnh, không biểu diễn độ trễ đo trên thiết bị.</p>
    ${group([["p","Tham số tối đa (triệu)",0,40,.1],["m","MACs tối đa (triệu)",0,6500,5],["auc","Val AUC tối thiểu",.92,.947,.0001]],([k,title,min,max,inc])=>`<label class="bar">${title}<input style="flex:1" type="range" data-limit="${k}" min="${min}" max="${max}" step="${inc}" value="${limits[k]}"><b id="v${k}">${limits[k]}</b></label><br>`)}
    <button id="defaults">Khôi phục giới hạn</button><div class="note">${eligible.length} lượt phù hợp · ${top.length}/${runs.length} phương pháp có nghiệm.</div>`)+panel("<h2>Đề xuất theo validation</h2><br>"+(top.length?architecture(top[0]):"Hãy nới giới hạn để có nghiệm phù hợp."))+'</div>'+
    panel("<h2>Tốt nhất từng phương pháp</h2>"+table(top,false));
}
function results(){
  const rows=tests.filter(x=>testFilter===-1||x.i===testFilter);
  return '<div class="grid">'+panel(scatter(rows,true))+panel(`<h2>${rows.length} nghiệm trên Pareto cuối</h2>
    <p>Giữ nguyên tập nghiệm chọn bằng validation của từng phương pháp sau toàn bộ 60 lượt tìm kiếm. Đổi trục AUC chỉ thay đổi cách hiển thị.</p>
    <div class="note">Val AUC lấy từ tìm kiếm 20 epoch. Val sau train và Test AUC lấy từ checkpoint được chọn bằng validation trong 60 epoch huấn luyện lại.</div>
    <p>Thẻ phía trên hiển thị giá trị test cao nhất để mô tả kết quả. Bộ chọn phần cứng chỉ dùng validation.</p>
    <div class="keys">${group(methods.filter(([i])=>testFilter<0||i===testFilter),([i])=>badge(i))}</div>`)+'</div>'+
    panel(`<div class="spread"><h2>Toàn bộ kết quả · ${rows.length} dòng</h2><button id="export">Tải CSV ↓</button></div>
    <small>Precision, recall, F1 và ROC AUC là trung bình macro. Chọn Chi tiết để xem gene và epoch tốt nhất.</small>${table(rows,true)}`);
}

function render(){
  $("nav").innerHTML=group(pages,(s,i)=>`<button data-page="${i}" class="${i===page?"active":""}">${s}</button>`);
  $("tag").textContent=tags[page];
  $("title").textContent=titles[page];
  const max=page===1?runs[focus].rows.length:limit;
  $("actions").innerHTML=page===3?methodSelect("filter",testFilter,[[-1,"Tất cả phương pháp"]]):page===1?methodSelect("method",focus):"";
  $("player").hidden=page>1;
  $("time").max=max;
  $("time").value=step;
  $("step").textContent=step+" / "+max;
  $("play").textContent=timer?"Ⅱ Dừng":"▶ Phát";
  cards();
  const flow=$("content").querySelector(".flow");
  const started=flow?.dataset.method===String(focus)?Number(flow.dataset.started):performance.now();
  drag=null;
  $("content").innerHTML=[race,lab,hardware,results][page]();
  const svg=document.querySelector(".orbit");
  if(svg)orbit(svg);
  if(page===1){
    const cycle=$("content").querySelector(".flow");
    if(cycle){
      cycle.dataset.started=started;
      cycle.dataset.method=focus;
      const elapsed=(performance.now()-started)/1000;
      Array.from(cycle.children).forEach((node,i)=>{
        node.style.animationDelay=(i*.8-elapsed)+"s";
      });
    }
  }
}

function stop(){
  clearInterval(timer);
  timer=null;
  clearInterval(stepTimer);
  stepTimer=null;
}
function seek(n){
  stop();
  step=Math.max(0,Math.min(n,+$("time").max));
  picked=null;
  render();
}
function play(){
  if(timer){stop();render();return;}
  stop();
  if(step>=+$("time").max)step=0;
  picked=null;
  timer=setInterval(()=>{
    if(drag)return;
    step++;
    const record=(page===1?[focus]:visible()).some(i=>{
      const x=runs[i].rows[step-1];
      return x&&x.best>(runs[i].rows[step-2]?.best??0);
    });
    if(step>=+$("time").max||($("pauseBest").checked&&record))stop();
    render();
  },1000/parseFloat($("speed").value));
  render();
}
function playGenSteps(){
  if(stepTimer){stop();render();return;}
  stop();
  const n=Math.min(step,runs[focus].rows.length);
  const g=n>0?Math.min(5,Math.floor((n-1)/10)):0;
  const maxS=genStepDefs(focus,g).length-1;
  if(algoStep>=maxS)algoStep=0;
  stepTimer=setInterval(()=>{
    if(algoStep<maxS){algoStep++;render();}
    else{stop();render();}
  },1800);
  render();
}
function openDetail(x){
  $("modal").innerHTML='<div class="spread"><h2>Chi tiết kiến trúc</h2><button id="close">Đóng ×</button></div><br>'+detail(x);
  $("modal").showModal();
}
function download(){
  const rows=tests.filter(x=>testFilter<0||x.i===testFilter);
  const fields=Object.keys(rows[0].test);
  const csv=[["method","evaluation","params","macs","search_val_auc",...fields],...rows.map(x=>[runs[x.i].name,x.n,x.p,x.m,x.auc,...fields.map(k=>x.test[k])])].map(r=>r.join(",")).join("\r\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
  a.download="pareto-"+(runs[testFilter]?.name.replace("/","-")||"all")+".csv";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}

$("time").oninput=e=>seek(+e.target.value);
$("play").onclick=play;
$("prev").onclick=()=>seek(step-1);
$("next").onclick=()=>seek(step+1);
$("reset").onclick=()=>seek(0);
$("speed").onchange=()=>{if(timer){stop();play();}};
document.addEventListener("keydown",e=>{
  if(e.target.matches("[data-point]")&&e.key==="Enter")e.target.dispatchEvent(new MouseEvent("click",{bubbles:true}));
});
document.addEventListener("click",e=>{
  const el=e.target.closest("button,[data-point]");
  if(!el||el.closest("#player"))return;
  const d=el.dataset;
  if(el.id==="close")return $("modal").close();
  if(el.id==="export")return download();
  if(el.id==="playGenSteps")return playGenSteps();
  if(el.id==="prevStep"){
    stop();
    const n=Math.min(step,runs[focus].rows.length), g=n>0?Math.min(5,Math.floor((n-1)/10)):0;
    if(algoStep>0)algoStep--;
    else if(g>0){step=g*10;algoStep=genStepDefs(focus,g-1).length-1;}
    return render();
  }
  if(el.id==="nextStep"){
    stop();
    const n=Math.min(step,runs[focus].rows.length), g=n>0?Math.min(5,Math.floor((n-1)/10)):0;
    const maxS=genStepDefs(focus,g).length-1;
    if(algoStep<maxS)algoStep++;
    else if(g<5){step=(g+2)*10;algoStep=0;}
    return render();
  }
  if(d.gen!==undefined){
    algoStep=0;
    return seek((+d.gen+1)*10);
  }
  if(d.algostep!==undefined){
    stop();
    algoStep=+d.algostep;
    return render();
  }
  if(el.id==="animateGenes"){
    stop();
    $("play").textContent="▶ Phát";
    const view=el.closest(".family");
    view.classList.remove("illustrate");
    void view.offsetWidth;
    view.classList.add("illustrate");
    return;
  }
  if(d.detail)return openDetail(byId(d.detail));
  if(d.jump)return seek(+d.jump);
  stop();
  if(d.page!==undefined){
    $("modal").close();
    page=+d.page;
    picked=null;
    hidden.delete(focus);
    step=Math.min(step,page===1?runs[focus].rows.length:limit);
  }
  if(d.focus!==undefined){
    if(page===3)testFilter=testFilter===+d.focus?-1:+d.focus;
    else{
      focus=+d.focus;
      hidden.delete(focus);
      algoStep=0;
      if(page===1)step=Math.min(step,runs[focus].rows.length);
    }
    picked=null;
  }
  if(d.point){
    picked=d.point;
    if(page===3)openDetail(byId(picked));
    else focus=byId(picked).i;
  }
  if(d.rotate)camera.angle+=+d.rotate*.32;
  if(d.zoom)camera.zoom=Math.min(1.45,Math.max(.6,camera.zoom+.1*d.zoom));
  if(el.id==="home3d")Object.assign(camera,home);
  if(el.id==="defaults")Object.assign(limits,{p:2,m:300,auc:.93});
  render();
});
document.addEventListener("input",e=>{
  const key=e.target.dataset.limit;
  if(!key)return;
  limits[key]=+e.target.value;
  $("v"+key).textContent=limits[key];
  // Preserve the active slider while refreshing the recommendation and table.
  const temp=document.createElement("div");
  temp.innerHTML=hardware();
  const target=$("content");
  for(const selector of [".note",".grid > :last-child",":scope > section"])
    target.querySelector(selector).replaceWith(temp.querySelector(selector));
});
document.addEventListener("change",e=>{
  const {id,value,checked,dataset:d}=e.target;
  if(d.toggle!==undefined){
    const i=+d.toggle;
    if(checked)hidden.delete(i);
    else if(visible().length>1)hidden.add(i);
    if(hidden.has(focus))focus=visible()[0];
    picked=null;
  }else if(id==="method"){focus=+value;algoStep=0;step=Math.min(step,runs[focus].rows.length);}
  else if(id==="filter"){testFilter=+value;picked=null;}
  else if(id==="axis")axis=value;
  else if(id==="only"){pareto=checked;picked=null;}
  else if(id==="score")showTest=!!+value;
  else return;
  stop();
  render();
});
render();
