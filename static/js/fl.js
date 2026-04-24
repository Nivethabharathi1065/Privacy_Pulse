/* ── PrivacyPulse — FL Dashboard JS ─────────────────────────────────── */
let flTask='fraud', roundChart=null, cmpChart=null, symChart=null, clientChart=null;
let totalRounds=0, allRoundsData=[];

const TASK_DESCS={
  fraud:"Detect fraudulent transactions across all connected regional clients.",
  return:"Predict product return risk — combines category, amount, device signals.",
};

const FL_REGIONS = ["North","South","East","West","Central","NorthEast","SouthWest","NorthWest"];
const FL_CITIES  = ["Delhi · Jaipur · Lucknow","Chennai · Tiruppur · BLR","Kolkata · BBSR · Patna","Mumbai · Pune · Amd.","Bhopal · Indore · Raipur","Guwahati · Shillong · Imphal","Goa · Mangalore · Kozhikode","Jodhpur · Udaipur · Srinagar"];

// Auto-load on page open
window.addEventListener("DOMContentLoaded",()=>{
  fetch("/api/info").catch(()=>{});
  syncRanges();
  buildArchClients(parseInt(document.getElementById("fl-nc").value || "8"));
});

function syncRanges(){
  const ncEl=document.getElementById("fl-nc");
  const nrEl=document.getElementById("fl-nr");
  if(ncEl) document.getElementById("nc-val").textContent = ncEl.value;
  if(nrEl) document.getElementById("nr-val").textContent = nrEl.value;
}

function buildArchClients(nc){
  const wrap=document.getElementById("arch-clients");
  if(!wrap) return;
  wrap.innerHTML="";
  for(let i=0;i<nc;i++){
    wrap.innerHTML += `<div class="ac-node" id="ac-${i}">
      <div class="ac-dot"></div>
      <div class="ac-region">${FL_REGIONS[i]||("Client "+(i+1))}</div>
      <div class="ac-cities">${FL_CITIES[i]||"—"}</div>
      <div class="ac-stat" id="acs-${i}">Waiting…</div>
    </div>`;
  }
}

function selTask(t,btn){
  flTask=t;
  document.querySelectorAll(".fl-nbtn").forEach(b=>b.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById("task-desc").textContent=TASK_DESCS[t]||"";
}

document.getElementById("fl-dp-tog").addEventListener("change",function(){
  document.getElementById("fl-eps-row").classList.toggle("hidden",!this.checked);
});

function sleep(ms){return new Promise(r=>setTimeout(r,ms));}

function flLog(msg,cls="tl-info"){
  const log=document.getElementById("fl-terminal-log");
  const ts=new Date().toLocaleTimeString("en",{hour12:false});
  log.innerHTML+=`<div class="tl"><span class="tl-ts">[${ts}]</span><span class="${cls}">${msg}</span></div>`;
  log.scrollTop=log.scrollHeight;
}

async function trainFL(){
  const btn=document.getElementById("btn-fl");
  const st=document.getElementById("fl-status");
  const nc=parseInt(document.getElementById("fl-nc").value);
  const nr=parseInt(document.getElementById("fl-nr").value);
  const adp=document.getElementById("fl-dp-tog").checked;
  const eps=parseFloat(document.getElementById("fl-eps").value);
  totalRounds=nr;

  btn.disabled=true;
  document.getElementById("fl-terminal").classList.remove("hidden");
  document.getElementById("fl-terminal-log").innerHTML="";

  // Step 1: connect clients
  flLog("Initialising federated learning system…");
  flLog(`Task: ${flTask.toUpperCase()} | Clients: ${nc} | Rounds: ${nr} | Local DP: ${adp}`, "tl-data");
  await sleep(300);

  const srvNode=document.getElementById("server-node");
  document.getElementById("srv-status").textContent="Waiting for clients…";
  document.getElementById("srv-status").className="server-status";

  buildArchClients(nc);
  for(let i=0;i<nc;i++){
    await sleep(280);
    const el=document.getElementById("ac-"+i);
    if(el){ el.classList.add("live"); document.getElementById("acs-"+i).textContent="Connected ✓"; }
    flLog(`Client ${i+1} (${FL_REGIONS[i]||("Client "+(i+1))}) connected → Ready`, "tl-ok");
  }

  await sleep(400);
  document.getElementById("srv-status").textContent="Aggregating…";
  document.getElementById("srv-status").className="server-status active";
  flLog("All clients connected. Starting FedAvg training…","tl-warn");

  // Show live clients section early
  document.getElementById("s-live").classList.remove("hidden");
  initLiveClients(nc);

  st.textContent="⏳ Running "+nr+" rounds…";

  // Call backend
  try{
    const r=await fetch("/api/fl/train",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({task:flTask,n_clients:nc,n_rounds:nr,add_local_dp:adp,epsilon:eps}),
    });
    const d=await r.json();
    if(!d.ok) throw new Error(d.error);

    allRoundsData=d.rounds;

    // Animate rounds display
    let totalSent=0, totalRecv=0;
    const roundsSoFar=[];
    // Show charts section early so the line "moves" while training
    document.getElementById("s-cmp").classList.remove("hidden");
    renderRoundProgress([], nr);
    for(let ri=0;ri<d.rounds.length;ri++){
      const rnd=d.rounds[ri];
      await sleep(400);
      flLog(`Round ${rnd.round} — FedAvg aggregation…`,"tl-warn");
      await sleep(200);

      // Update live client cards
      rnd.clients.forEach((c,ci)=>{
        flLog(`  Client ${c.region}: local acc=${c.local_acc}% | sent ${c.weight_kb} KB → server`,"tl-data");
        updateLiveClient(ci,c,rnd.round,"training");
      });
      await sleep(200);
      flLog(`  Server: received weights from ${rnd.clients.length} clients → FedAvg → broadcast`);
      flLog(`  Global accuracy after round ${rnd.round}: ${rnd.global_accuracy}% | F1: ${rnd.global_f1}%`,"tl-ok");

      roundsSoFar.push(rnd);
      renderRoundProgress(roundsSoFar, nr);

      totalSent  += rnd.total_weight_kb;
      totalRecv  += rnd.total_weight_kb; // symmetric — sent = received
      document.getElementById("srb-sent").textContent  = totalSent.toFixed(1)+" KB";
      document.getElementById("srb-recv").textContent  = totalRecv.toFixed(1)+" KB";
      document.getElementById("srb-round").textContent = rnd.round+"/"+nr;

      rnd.clients.forEach((_,ci)=>updateLiveClient(ci,rnd.clients[ci],rnd.round,"done"));
    }

    const lastRnd=d.rounds[d.rounds.length-1];
    lastRnd.clients.forEach((_,ci)=>updateLiveClient(ci,lastRnd.clients[ci],nr,"done"));

    document.getElementById("srv-status").textContent="Training Complete ✓";
    document.getElementById("srv-status").className="server-status done";

    flLog("━━━ Federated training complete ━━━","tl-ok");
    flLog(`Final global accuracy: ${d.summary.fl_accuracy}%  |  Centralised: ${d.summary.central_acc}%`,"tl-data");
    flLog(`Total weights transferred: ${d.summary.total_weight_kb} KB  |  Raw data: 0 bytes`,"tl-ok");

    st.textContent="✓ Done — "+nr+" rounds, "+nc+" clients";
    btn.disabled=false;

    renderRoundTable(d.rounds);
    renderComparison(d.summary, d.rounds);
    document.getElementById("fp-rounds").textContent=nr+" rounds";

    ["s-rounds","s-cmp","s-risk","s-fl-pred"].forEach(id=>
      document.getElementById(id).classList.remove("hidden"));

  }catch(e){
    flLog("✗ Error: "+e.message,"tl-warn");
    st.textContent="✗ "+e.message; btn.disabled=false;
  }
}

function renderRoundProgress(roundsSoFar, nr){
  const canvas=document.getElementById("chart-rounds");
  if(!canvas) return;
  const ctx=canvas.getContext("2d");
  const labels = roundsSoFar.map(r=>"R"+r.round);
  const dataGlobal = roundsSoFar.map(r=>r.global_accuracy);
  const dataAvg = roundsSoFar.map(r=>r.avg_client_acc);

  if(!roundChart){
    roundChart=new Chart(ctx,{type:"line",data:{labels,datasets:[
      {label:"FL Global Acc",data:dataGlobal,borderColor:"rgba(245,158,11,1)",backgroundColor:"rgba(245,158,11,0.07)",fill:true,tension:0.4,pointRadius:4},
      {label:"Avg Client",data:dataAvg,borderColor:"rgba(245,158,11,0.38)",backgroundColor:"transparent",borderDash:[2,3],tension:0.4,pointRadius:3},
    ]},options:flChartOpts()});
  } else {
    roundChart.data.labels = labels;
    roundChart.data.datasets[0].data = dataGlobal;
    roundChart.data.datasets[1].data = dataAvg;
    roundChart.update();
  }

  const st = document.getElementById("fl-status");
  if(st){
    const cur = roundsSoFar.length;
    st.textContent = cur===0 ? `⏳ Running ${nr} rounds…` : `⏳ Round ${cur}/${nr}…`;
  }
}

function initLiveClients(nc){
  const cc=document.getElementById("live-clients");
  cc.innerHTML="";
  const regions=FL_REGIONS;
  for(let i=0;i<nc;i++){
    cc.innerHTML+=`<div class="lc-card" id="lc-${i}">
      <div class="lc-pulse" id="lcp-${i}"></div>
      <div class="lc-region">${regions[i]||("Client "+(i+1))}</div>
      <div class="lc-status" id="lcs-${i}">Waiting…</div>
      <div class="lc-acc" id="lca-${i}">—</div>
      <div class="lc-sent" id="lcst-${i}">Weights: —</div>
    </div>`;
  }
}

function updateLiveClient(ci,c,round,state){
  const card=document.getElementById("lc-"+ci);
  if(!card)return;
  if(state==="training"){
    card.classList.add("lc-training"); card.classList.remove("lc-done");
    document.getElementById("lcs-"+ci).textContent=`Round ${round} — Training…`;
    document.getElementById("lca-"+ci).textContent="Computing…";
    document.getElementById("lcst-"+ci).textContent=`Sending ${c.weight_kb} KB →`;
  } else {
    card.classList.remove("lc-training"); card.classList.add("lc-done");
    document.getElementById("lcs-"+ci).textContent=`Round ${round} complete ✓`;
    document.getElementById("lca-"+ci).textContent=`Acc: ${c.local_acc}% | F1: ${c.local_f1}%`;
    document.getElementById("lcst-"+ci).textContent=`Sent: ${c.weight_kb} KB | Raw: 0 bytes`;
  }
}

function renderRoundTable(rounds){
  const tb=document.getElementById("round-tbody");
  tb.innerHTML="";
  rounds.forEach((r,i)=>{
    const last=i===rounds.length-1;
    tb.innerHTML+=`<tr${last?' style="background:rgba(245,158,11,0.04)"':''}>
      <td style="color:var(--fl);font-weight:${last?700:400}">Round ${r.round}</td>
      <td class="rtd-acc">${r.global_accuracy}%</td>
      <td>${r.global_f1}%</td>
      <td>${r.global_precision}%</td>
      <td>${r.global_recall}%</td>
      <td style="color:var(--text2)">${r.avg_client_acc}%</td>
      <td style="color:var(--text2)">${r.total_weight_kb} KB</td>
      <td class="rtd-zero">0 bytes ✓</td>
      <td style="color:var(--text3)">${r.elapsed_s}s</td>
    </tr>`;
  });
}

function renderComparison(s,rounds){
  document.getElementById("cmp-fl-acc").textContent  = s.fl_accuracy+"%";
  document.getElementById("cmp-fl-f1").textContent   = s.fl_f1+"%";
  document.getElementById("cmp-fl-prec").textContent = rounds[rounds.length-1].global_precision+"%";
  document.getElementById("cmp-fl-rec").textContent  = rounds[rounds.length-1].global_recall+"%";
  document.getElementById("cmp-fl-wt").textContent   = s.total_weight_kb+" KB";
  document.getElementById("cmp-c-acc").textContent   = s.central_acc+"%";
  document.getElementById("cmp-c-f1").textContent    = s.central_f1+"%";
  document.getElementById("cmp-c-prec").textContent  = s.central_prec+"%";
  document.getElementById("cmp-c-rec").textContent   = s.central_rec+"%";
  document.getElementById("acc-gap").textContent     = s.accuracy_gap;
  document.getElementById("f1-gap").textContent      = s.f1_gap;

  // Rounds chart
  const ctx1=document.getElementById("chart-rounds").getContext("2d");
  if(roundChart)roundChart.destroy();
  roundChart=new Chart(ctx1,{type:"line",data:{labels:rounds.map(r=>"R"+r.round),datasets:[
    {label:"FL Global Acc",data:rounds.map(r=>r.global_accuracy),borderColor:"rgba(245,158,11,1)",backgroundColor:"rgba(245,158,11,0.07)",fill:true,tension:0.4,pointRadius:5},
    {label:"Centralised",  data:rounds.map(()=>s.central_acc),   borderColor:"rgba(239,68,68,0.65)",backgroundColor:"transparent",borderDash:[5,4],tension:0,pointRadius:0},
    {label:"Avg Client",   data:rounds.map(r=>r.avg_client_acc), borderColor:"rgba(245,158,11,0.38)",backgroundColor:"transparent",borderDash:[2,3],tension:0.4,pointRadius:3},
  ]},options:flChartOpts()});

  // Comparison bar
  const ctx2=document.getElementById("chart-cmp").getContext("2d");
  if(cmpChart)cmpChart.destroy();
  const lr=rounds[rounds.length-1];
  cmpChart=new Chart(ctx2,{type:"bar",data:{labels:["Accuracy","F1","Precision","Recall"],datasets:[
    {label:"FL",data:[s.fl_accuracy,s.fl_f1,lr.global_precision,lr.global_recall],backgroundColor:"rgba(245,158,11,0.7)",borderColor:"rgba(245,158,11,1)",borderWidth:1,borderRadius:4},
    {label:"Centralised",data:[s.central_acc,s.central_f1,s.central_prec,s.central_rec],backgroundColor:"rgba(239,68,68,0.5)",borderColor:"rgba(239,68,68,0.8)",borderWidth:1,borderRadius:4},
  ]},options:flChartOpts()});

  // Symmetry chart — sent == received proof
  const ctx3=document.getElementById("chart-sym").getContext("2d");
  if(symChart)symChart.destroy();
  const sentPerRound=rounds.map(r=>r.total_weight_kb);
  const recvPerRound=rounds.map(r=>r.total_weight_kb); // equal by design
  symChart=new Chart(ctx3,{type:"bar",data:{labels:rounds.map(r=>"R"+r.round),datasets:[
    {label:"Weights Sent (KB)",    data:sentPerRound, backgroundColor:"rgba(245,158,11,0.7)",borderRadius:4},
    {label:"Weights Received (KB)",data:recvPerRound, backgroundColor:"rgba(0,229,195,0.4)", borderRadius:4, borderDash:[4,3]},
  ]},options:{...flChartOpts(),scales:{
    x:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{display:false}},
    y:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"},title:{display:true,text:"KB",color:"#4a5568",font:{size:10}}},
  }}});

  // Per-client accuracy chart
  const ctx4=document.getElementById("chart-clients").getContext("2d");
  if(clientChart)clientChart.destroy();
  const regions = (typeof FL_REGIONS !== "undefined" ? FL_REGIONS : ["Client 1","Client 2","Client 3","Client 4","Client 5","Client 6","Client 7","Client 8"]);
  const clientColors=["rgba(245,158,11,0.8)","rgba(0,229,195,0.8)","rgba(239,68,68,0.8)","rgba(139,92,246,0.8)","rgba(16,185,129,0.8)"];
  const clientDatasets=[];
  for(let ci=0;ci<(rounds[0].clients.length);ci++){
    clientDatasets.push({
      label:regions[ci] || ("Client "+(ci+1)),
      data:rounds.map(r=>r.clients[ci]?r.clients[ci].local_acc:0),
      borderColor:clientColors[ci],backgroundColor:"transparent",tension:0.4,pointRadius:4,
    });
  }
  clientChart=new Chart(ctx4,{type:"line",data:{labels:rounds.map(r=>"R"+r.round),datasets:clientDatasets},options:flChartOpts()});
}

function flChartOpts(){return{responsive:true,maintainAspectRatio:false,
  plugins:{legend:{labels:{color:"#8892a4",font:{family:"JetBrains Mono",size:11}}}},
  scales:{x:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"}},
          y:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"},suggestedMin:40,suggestedMax:100}}};}

async function predictFL(task){
  const body={
    task,
    amount:+document.getElementById("fp-amt").value,
    age:+document.getElementById("fp-age").value,
    quantity:+document.getElementById("fp-qty").value,
    account_age:+document.getElementById("fp-accage").value,
    category_enc:+document.getElementById("fp-cat").value,
    payment_enc:+document.getElementById("fp-pay").value,
    device_enc:+document.getElementById("fp-dev").value,
    location_enc:+document.getElementById("fp-loc").value,
  };
  try{
    const r=await fetch("/api/fl/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const d=await r.json();if(!d.ok)throw new Error(d.error);
    document.getElementById("fp-task-lbl").textContent=d.task==="fraud"?"Fraud Detection":"Return Risk";
    const col=d.prediction?(d.task==="fraud"?"var(--danger)":"var(--warn)"):"var(--safe)";
    document.getElementById("fp-verdict").textContent=d.label;
    document.getElementById("fp-verdict").style.color=col;
    document.getElementById("fp-prob").textContent=d.probability;
    document.getElementById("fp-bar").style.width=d.probability+"%";
    const dc=d.decision_color;
    document.getElementById("fp-dec-v").textContent=d.decision;
    document.getElementById("fp-dec-v").style.color=dc;
    document.getElementById("fp-dec").style.borderColor=dc;
    document.getElementById("fp-main").style.borderColor=col;
    document.getElementById("fl-pred-out").classList.remove("hidden");
  }catch(e){alert("Error: "+e.message);}
}

// ── Cloud (Colab + ngrok) helpers ─────────────────────────────────────
function setCloudStatus(msg, good=false){
  const el=document.getElementById("cloud-status");
  if(!el) return;
  el.textContent = msg;
  el.style.color = good ? "rgba(0,229,195,0.9)" : "var(--text2)";
}

async function cloudConnect(){
  const url=(document.getElementById("cloud-url").value||"").trim();
  if(!url){ setCloudStatus("Paste your ngrok https URL first."); return; }
  try{
    setCloudStatus("Connecting…");
    const r=await fetch("/api/fl/cloud/set_url",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({cloud_url:url})});
    const d=await r.json(); if(!d.ok) throw new Error(d.error);
    await cloudRefresh();
    setCloudStatus("Connected ✓", true);
    flLog(`Cloud connected: ${url}`,"tl-ok");
  }catch(e){
    setCloudStatus("Connect failed: "+e.message);
    flLog("Cloud connect failed: "+e.message,"tl-warn");
  }
}

async function cloudRefresh(){
  try{
    setCloudStatus("Fetching global stats…");
    const r=await fetch("/api/fl/cloud/status");
    const d=await r.json(); if(!d.ok) throw new Error(d.error);
    const g=d.cloud;
    const m=g.global_metrics||{};
    setCloudStatus(`Global round ${g.round} | Acc ${m.accuracy||0}% | F1 ${m.f1||0}% | updates ${g.updates}`, true);
    flLog(`Cloud global — Round ${g.round} | Acc=${m.accuracy||0}% | F1=${m.f1||0}% | Total samples=${g.total_samples}`,"tl-data");
    return g;
  }catch(e){
    setCloudStatus("Refresh failed: "+e.message);
    flLog("Cloud refresh failed: "+e.message,"tl-warn");
  }
}

async function cloudPushUpdate(){
  try{
    setCloudStatus("Training locally + pushing update…");
    const adp=document.getElementById("fl-dp-tog").checked;
    const eps=parseFloat(document.getElementById("fl-eps").value);
    const payload={task:flTask, local_epochs:1, add_local_dp:adp, epsilon:eps, max_samples:25000};
    const r=await fetch("/api/fl/cloud/push_update",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const d=await r.json(); if(!d.ok) throw new Error(d.error);
    const cm=d.client_metrics||{};
    const g=d.cloud_global||{};
    const gm=g.global_metrics||{};
    setCloudStatus(`Pushed ✓ | Client Acc ${cm.accuracy}% | Global Acc ${gm.accuracy||0}% (round ${g.round})`, true);
    flLog(`Local client update sent (train ${d.train_ms} ms) — client acc=${cm.accuracy}% f1=${cm.f1}%`,"tl-ok");
    flLog(`Cloud updated — global acc=${gm.accuracy||0}% f1=${gm.f1||0}% round=${g.round}`,"tl-data");
  }catch(e){
    setCloudStatus("Push failed: "+e.message);
    flLog("Cloud push failed: "+e.message,"tl-warn");
  }
}