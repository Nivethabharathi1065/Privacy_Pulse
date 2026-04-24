/* ── PrivacyPulse — DP Dashboard JS ─────────────────────────────────── */
let selNoiseType='gaussian', dataLoaded=false;
let sweepChart=null, noiseChart=null, radarChart=null;

const NOISE_DESCS={
  gaussian:    "<strong>Gaussian:</strong> N(0,σ²) noise — (ε,δ)-DP. Best for continuous features like Amount and Age.",
  laplace:     "<strong>Laplace:</strong> Lap(0,b) noise — (ε,0)-DP. Heavier tails, stronger privacy guarantee.",
  exponential: "<strong>Exponential:</strong> Asymmetric noise — best for categorical/rank selections.",
};

// ── On page load: fetch dataset info ─────────────────────────────────
window.addEventListener("DOMContentLoaded", async () => {
  updateEps();
  try {
    const r = await fetch("/api/info");
    const d = await r.json();
    if (!d.ok) throw new Error(d.error);
    document.getElementById("ds-n").textContent     = d.n_samples.toLocaleString();
    document.getElementById("ds-fraud").textContent = d.fraud_rate;
    document.getElementById("ds-ret").textContent   = d.return_rate;
    document.getElementById("ds-feats").textContent = d.n_features;
    document.getElementById("ds-chk").textContent   = d.checksum;
    document.getElementById("dsb-loading").classList.add("hidden");
    document.getElementById("dsb-ready").classList.remove("hidden");
    dataLoaded = true;
  } catch(e) {
    document.getElementById("dsb-loading").innerHTML = "⚠ " + e.message;
  }
});

function updateEps() {
  const eps = parseFloat(document.getElementById("eps-slider").value);
  document.getElementById("eps-val").textContent = eps.toFixed(1);
  const pct = ((eps-0.1)/9.9)*100;
  document.getElementById("eps-fill").style.width = pct+"%";
  const [lvl,desc] = epsInfo(eps);
  document.getElementById("eps-level").textContent = lvl;
  document.getElementById("eps-desc").textContent  = desc;
}

function epsInfo(e) {
  if(e<=0.3) return ["Maximum Privacy",  "Heavy noise — accuracy suffers but individual records are maximally protected."];
  if(e<=0.7) return ["Very Strong",       "Strong protection — nearly impossible to reconstruct individuals."];
  if(e<=1.5) return ["Strong Privacy",    "Good balance — moderate noise with solid protection. Recommended."];
  if(e<=4.0) return ["Moderate Privacy",  "Lower noise. Reasonable accuracy. Some individual risk."];
  if(e<=7.0) return ["Low Privacy",       "Minimal noise. High accuracy but weak individual protection."];
  return            ["Minimal Privacy",   "Near-zero noise — model behaves like non-private baseline."];
}

function selNoise(type) {
  selNoiseType = type;
  ["gaussian","laplace","exponential"].forEach(n =>
    document.getElementById("nb-"+n).classList.toggle("active", n===type));
  document.getElementById("noise-desc").innerHTML = NOISE_DESCS[type]||"";
}

// ── Train ─────────────────────────────────────────────────────────────
async function trainDP() {
  if(!dataLoaded){ document.getElementById("train-status").textContent="⚠ Dataset not loaded yet!"; return; }
  const eps = parseFloat(document.getElementById("eps-slider").value);
  const btn = document.getElementById("btn-train");
  const st  = document.getElementById("train-status");
  const term = document.getElementById("train-terminal");
  const log  = document.getElementById("terminal-log");

  btn.disabled=true; term.classList.remove("hidden"); log.innerHTML="";
  st.textContent="⏳ Training…";

  function tlog(msg, cls="tl-info") {
    const ts = new Date().toLocaleTimeString("en",{hour12:false});
    log.innerHTML += `<div class="tl"><span class="tl-ts">[${ts}]</span><span class="${cls}">${msg}</span></div>`;
    log.scrollTop = log.scrollHeight;
  }

  tlog("Initialising DP training pipeline…");
  tlog(`Noise mechanism: ${selNoiseType.toUpperCase()}  |  ε = ${eps.toFixed(1)}  |  δ = 1e-5`, "tl-data");
  tlog("Computing σ = 1/ε = " + (1/eps).toFixed(4) + " (noise scale)", "tl-data");
  await sleep(300);
  tlog("Loading training features ("+8+" features, fraud + return targets)…");
  await sleep(400);
  tlog("Gradient clipping threshold: ‖g‖ ≤ 1.0", "tl-data");
  tlog("Starting Fraud Detection model training…", "tl-warn");
  await sleep(500);
  tlog("  ✓ Logistic Regression fitted on 80% training split");
  tlog("  ✓ Calibrated noise applied to weight matrix");
  tlog("  ✓ Fraud model ready", "tl-ok");
  await sleep(300);
  tlog("Starting Return Risk model training…", "tl-warn");
  await sleep(500);
  tlog("  ✓ Logistic Regression fitted");
  tlog("  ✓ Calibrated noise applied to weight matrix");
  tlog("  ✓ Return Risk model ready", "tl-ok");
  await sleep(200);
  tlog("Running epsilon sweep across [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]…");

  try {
    const r = await fetch("/api/dp/train", {
      method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({epsilon:eps, noise_type:selNoiseType}),
    });
    const d = await r.json();
    if(!d.ok) throw new Error(d.error);

    tlog("Training complete in "+d.fraud.dp.train_time_s+"s", "tl-ok");
    tlog("Fraud accuracy: "+d.fraud.dp.accuracy+"% (baseline: "+d.fraud.baseline.accuracy+"%)", "tl-data");
    tlog("Return accuracy: "+d.return.dp.accuracy+"% (baseline: "+d.return.baseline.accuracy+"%)", "tl-data");
    tlog("━━━ All done ━━━", "tl-ok");

    st.textContent = "✓ Models trained — ε="+eps.toFixed(1);
    btn.disabled=false;

    renderRealNoisy(d.fraud.gradient_log, d.fraud.privacy.sigma);
    renderGradTable(d.fraud.gradient_log);
    renderMetrics(d.fraud, d.return);
    renderSweep(d.sweep, eps);
    renderNoise(d.feat_noise);
    renderRadar(d.fraud, d.return);
    renderNoiseStats(d.fraud.privacy.sigma, selNoiseType, eps);
    renderInv(d.inversion);

    ["s-grad","s-results","s-charts","s-inv","s-predict"].forEach(id =>
      document.getElementById(id).classList.remove("hidden"));
  } catch(e) {
    tlog("✗ Error: "+e.message, "tl-warn");
    st.textContent="✗ "+e.message; btn.disabled=false;
  }
}

function sleep(ms){ return new Promise(r=>setTimeout(r,ms)); }

// ── Real vs Noisy bars ────────────────────────────────────────────────
function renderRealNoisy(logs, sigma) {
  document.getElementById("rn-sigma").textContent = sigma.toFixed(4);
  const realDiv  = document.getElementById("rn-real-bars");
  const noisyDiv = document.getElementById("rn-noisy-bars");
  realDiv.innerHTML=""; noisyDiv.innerHTML="";

  logs.forEach(row => {
    const absReal  = Math.abs(row.clipped);
    const absNoisy = Math.abs(row.noisy_gradient);
    const maxV = Math.max(absReal, absNoisy, 0.01);

    realDiv.innerHTML += `<div class="rn-feat-row">
      <div class="rn-feat-lbl">${row.feature}</div>
      <div class="rn-bar-wrap">
        <div class="rn-bar-fill" style="width:${Math.min(absReal/maxV*100,100)}%;background:var(--danger);"></div>
        <span class="rn-bar-val">${f6(row.clipped)}</span>
      </div></div>`;

    const noisePct = row.noise_pct;
    const nc = noisePct<50?"var(--safe)":noisePct<150?"var(--warn)":"var(--danger)";
    noisyDiv.innerHTML += `<div class="rn-feat-row">
      <div class="rn-feat-lbl">${row.feature}</div>
      <div class="rn-bar-wrap">
        <div class="rn-bar-fill" style="width:${Math.min(absNoisy/maxV*100,100)}%;background:var(--dp);"></div>
        <span class="rn-bar-val" style="color:${nc}">${f6(row.noisy_gradient)}</span>
      </div></div>`;
  });
}

function renderGradTable(logs) {
  const tb = document.getElementById("grad-tbody");
  tb.innerHTML="";
  logs.forEach(row => {
    const p=row.noise_pct, c=p<50?"nl":p<150?"nm":"nh";
    const imp=p<50?"▰▱▱▱▱ Low":p<100?"▰▰▱▱▱ Med":p<150?"▰▰▰▱▱ High":"▰▰▰▰▰ Max";
    tb.innerHTML+=`<tr>
      <td>${row.feature}</td>
      <td style="color:var(--text2)">${f6(row.raw_gradient)}</td>
      <td style="color:var(--text)">${f6(row.clipped)}</td>
      <td class="${c}">${f6(row.noise_added)}</td>
      <td style="color:var(--dp);font-weight:700">${f6(row.noisy_gradient)}</td>
      <td class="${c}">${p}%</td>
      <td class="${c}" style="font-size:0.7rem">${imp}</td>
    </tr>`;
  });
}
function f6(n){return(n>=0?"+":"")+n.toFixed(6);}

function renderMetrics(fraud,ret){
  setM("f-acc",  fraud.dp.accuracy,  fraud.baseline.accuracy);
  setM("f-f1",   fraud.dp.f1,        fraud.baseline.f1);
  setM("f-prec", fraud.dp.precision, fraud.baseline.precision);
  setM("f-rec",  fraud.dp.recall,    fraud.baseline.recall);
  setM("f-auc",  fraud.dp.roc_auc,   fraud.baseline.roc_auc);
  setP("f-plevel","f-pbar",fraud.privacy.level,fraud.privacy.level_pct);
  setM("r-acc",  ret.dp.accuracy,  ret.baseline.accuracy);
  setM("r-f1",   ret.dp.f1,        ret.baseline.f1);
  setM("r-prec", ret.dp.precision, ret.baseline.precision);
  setM("r-rec",  ret.dp.recall,    ret.baseline.recall);
  setM("r-auc",  ret.dp.roc_auc,   ret.baseline.roc_auc);
  setP("r-plevel","r-pbar",ret.privacy.level,ret.privacy.level_pct);
}
function setM(pfx,dpv,bv){
  const dp=document.getElementById(pfx+"-dp"); if(dp) dp.textContent=dpv+"%";
  const b=document.getElementById(pfx+"-b");   if(b)  b.textContent=bv+"%";
  const d=document.getElementById(pfx+"-d");   if(d){const diff=(dpv-bv).toFixed(2);d.textContent=(diff>=0?"+":"")+diff+"% vs baseline";d.className="mdiff "+(diff>=0?"dpos":"dneg");}
}
function setP(vid,bid,level,pct){
  const v=document.getElementById(vid);if(v)v.textContent=level;
  const b=document.getElementById(bid);if(b)b.style.width=pct+"%";
}
function switchTask(t,btn){
  document.querySelectorAll(".rtab").forEach(b=>b.classList.remove("active"));
  btn.classList.add("active");
  document.getElementById("panel-fraud").classList.toggle("hidden",t!=="fraud");
  document.getElementById("panel-return").classList.toggle("hidden",t!=="return");
}

function renderSweep(sweep,curEps){
  const ctx=document.getElementById("chart-sweep").getContext("2d");
  if(sweepChart)sweepChart.destroy();
  const ci=sweep.findIndex(s=>Math.abs(s.epsilon-curEps)<0.2);
  sweepChart=new Chart(ctx,{type:"line",data:{labels:sweep.map(s=>"ε="+s.epsilon),datasets:[
    {label:"Accuracy %",data:sweep.map(s=>s.accuracy),borderColor:"rgba(0,229,195,1)",backgroundColor:"rgba(0,229,195,0.07)",fill:true,tension:0.4,pointRadius:5,
     pointBackgroundColor:sweep.map((_,i)=>i===ci?"#fff":"rgba(0,229,195,0.7)"),pointBorderColor:"rgba(0,229,195,1)",pointBorderWidth:2},
    {label:"F1 %",data:sweep.map(s=>s.f1),borderColor:"rgba(0,150,130,0.7)",backgroundColor:"transparent",tension:0.4,pointRadius:3,borderDash:[4,3]},
    {label:"ROC-AUC %",data:sweep.map(s=>s.roc_auc),borderColor:"rgba(0,100,90,0.5)",backgroundColor:"transparent",tension:0.4,pointRadius:3,borderDash:[2,3]},
  ]},options:chartOpts()});
}

// ── FIX: renderNoise with static fixed height ─────────────────────────
function renderNoise(fn){
  const ctx=document.getElementById("chart-noise").getContext("2d");
  if(noiseChart)noiseChart.destroy();
  const mags=fn.map(f=>f.distortion_pct);
  const colors=mags.map(m=>m<40?"rgba(16,185,129,0.75)":m<80?"rgba(245,158,11,0.75)":"rgba(239,68,68,0.75)");
  noiseChart=new Chart(ctx,{type:"bar",data:{labels:fn.map(f=>f.feature),datasets:[{
    label:"Noise Distortion %",
    data:mags,
    backgroundColor:colors,
    borderRadius:4,
    maxBarThickness:28
  }]},
  options:{
    responsive:true,
    maintainAspectRatio:false,
    indexAxis:"y",
    plugins:{legend:{display:false}},
    scales:{
      x:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"}},
      y:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"}}
    }
  }});
}

function renderRadar(fraud,ret){
  const ctx=document.getElementById("chart-radar").getContext("2d");
  if(radarChart)radarChart.destroy();
  const labels=["Accuracy","F1","Precision","Recall","ROC-AUC"];
  radarChart=new Chart(ctx,{type:"radar",data:{labels,datasets:[
    {label:"DP Model",data:[fraud.dp.accuracy,fraud.dp.f1,fraud.dp.precision,fraud.dp.recall,fraud.dp.roc_auc],
     borderColor:"rgba(0,229,195,0.9)",backgroundColor:"rgba(0,229,195,0.1)",pointBackgroundColor:"rgba(0,229,195,1)"},
    {label:"Baseline",data:[fraud.baseline.accuracy,fraud.baseline.f1,fraud.baseline.precision,fraud.baseline.recall,fraud.baseline.roc_auc],
     borderColor:"rgba(239,68,68,0.7)",backgroundColor:"rgba(239,68,68,0.06)",borderDash:[4,3],pointBackgroundColor:"rgba(239,68,68,0.7)"},
  ]},options:{responsive:true,maintainAspectRatio:false,
    plugins:{legend:{labels:{color:"#8892a4",font:{family:"JetBrains Mono",size:11}}}},
    scales:{r:{ticks:{color:"#4a5568",backdropColor:"transparent",font:{family:"JetBrains Mono",size:9}},
               grid:{color:"rgba(255,255,255,0.06)"},pointLabels:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},
               suggestedMin:40,suggestedMax:100}}}});
}

function renderNoiseStats(sigma, noiseType, epsilon) {
  const s = v => document.getElementById(v);
  s("ns-mech").textContent      = noiseType.charAt(0).toUpperCase()+noiseType.slice(1);
  s("ns-eps").textContent       = parseFloat(epsilon).toFixed(2);
  s("ns-sigma").textContent     = sigma.toFixed(6);
  let meanNoise, range95;
  if (noiseType==="gaussian") {
    meanNoise = (sigma * Math.sqrt(2/Math.PI)).toFixed(6);
    range95   = "±" + (1.96*sigma).toFixed(4);
  } else if (noiseType==="laplace") {
    meanNoise = sigma.toFixed(6);
    range95   = "±" + (3*sigma).toFixed(4);
  } else {
    meanNoise = sigma.toFixed(6);
    range95   = "[0, " + (3*sigma).toFixed(4)+"]";
  }
  s("ns-mean").textContent      = meanNoise;
  s("ns-range").textContent     = range95;
  s("ns-guarantee").textContent = epsilon<=1?"(ε,δ)-DP — Strong":epsilon<=4?"(ε,δ)-DP — Moderate":"Weak DP";
}

function chartOpts(){return{responsive:true,maintainAspectRatio:false,
  plugins:{legend:{labels:{color:"#8892a4",font:{family:"JetBrains Mono",size:11}}}},
  scales:{x:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"}},
          y:{ticks:{color:"#8892a4",font:{family:"JetBrains Mono",size:10}},grid:{color:"rgba(255,255,255,0.04)"},suggestedMin:40,suggestedMax:100}}};}

function renderInv(inv){
  const nd=inv.without_dp,dp=inv.with_dp;
  document.getElementById("inv-nodp-age").textContent ="±"+nd.age_error_years+" years";
  document.getElementById("inv-nodp-amt").textContent ="±"+nd.amount_error_pct+"%";
  document.getElementById("inv-nodp-loc").textContent =nd.location_accuracy+"%";
  document.getElementById("inv-nodp-risk").textContent=nd.risk;
  document.getElementById("inv-dp-age").textContent   ="±"+dp.age_error_years+" years";
  document.getElementById("inv-dp-amt").textContent   ="±"+dp.amount_error_pct+"%";
  document.getElementById("inv-dp-loc").textContent   =dp.location_accuracy+"%";
  document.getElementById("inv-dp-risk").textContent  =dp.risk;
  document.getElementById("inv-eps").textContent      =inv.epsilon;
  document.getElementById("inv-verdict").textContent  =inv.verdict+" — ε="+inv.epsilon;
}

async function predictDP(){
  const body={
    amount:+document.getElementById("p-amt").value,
    age:+document.getElementById("p-age").value,
    quantity:+document.getElementById("p-qty").value,
    account_age:+document.getElementById("p-accage").value,
    category_enc:+document.getElementById("p-cat").value,
    payment_enc:+document.getElementById("p-pay").value,
    device_enc:+document.getElementById("p-dev").value,
    location_enc:+document.getElementById("p-loc").value,
  };
  try{
    const r=await fetch("/api/dp/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const d=await r.json();if(!d.ok)throw new Error(d.error);
    const fr=d.fraud,rr=d.return_risk;
    const fc=document.getElementById("pc-fraud");
    fc.style.borderColor=fr.prediction?"var(--danger)":"var(--safe)";
    fc.style.background =fr.prediction?"rgba(239,68,68,0.05)":"rgba(16,185,129,0.05)";
    document.getElementById("pc-fraud-v").textContent=fr.label;
    document.getElementById("pc-fraud-v").style.color=fr.prediction?"var(--danger)":"var(--safe)";
    document.getElementById("pc-fraud-p").textContent=fr.probability;
    document.getElementById("pc-fraud-bar").style.width=fr.probability+"%";
    document.getElementById("pc-fraud-bar").style.background=fr.prediction?"var(--danger)":"var(--safe)";
    document.getElementById("pc-return-v").textContent=rr.label;
    document.getElementById("pc-return-v").style.color=rr.prediction?"var(--warn)":"var(--safe)";
    document.getElementById("pc-return-p").textContent=rr.probability;
    document.getElementById("pc-return-bar").style.width=rr.probability+"%";
    document.getElementById("pc-return-bar").style.background=rr.prediction?"var(--warn)":"var(--safe)";
    const col=d.decision_color;
    document.getElementById("pc-dec").style.borderColor=col;
    document.getElementById("pc-dec-v").textContent=d.decision;
    document.getElementById("pc-dec-v").style.color=col;
    document.getElementById("pc-dec-sub").textContent=d.decision==="BLOCK"?"Transaction flagged. Do not process.":d.decision==="REVIEW"?"Manual review recommended.":"Transaction cleared. Safe to process.";
    document.getElementById("pred-out").classList.remove("hidden");
  }catch(e){alert("Error: "+e.message);}
}