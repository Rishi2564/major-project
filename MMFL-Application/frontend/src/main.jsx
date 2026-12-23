import React, {useEffect, useMemo, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';

// Vite proxies this path in local development. Set VITE_API_BASE_URL when the
// frontend is deployed behind a separately hosted API.
const API = import.meta.env.VITE_API_BASE_URL || '/api';
function parseCsvLine(line) {
 const values=[]; let value=''; let quoted=false;
 for(let index=0; index<line.length; index++) {
  const char=line[index];
  if(char==='"') {
   if(quoted && line[index+1]==='"') { value+='"'; index++; }
   else quoted=!quoted;
  } else if(char===',' && !quoted) { values.push(value); value=''; }
  else value+=char;
 }
 values.push(value);
 return values;
}
function App(){
 const [info,setInfo]=useState(null), [active,setActive]=useState('Overview'), [values,setValues]=useState({}), [result,setResult]=useState(null), [error,setError]=useState(''), [busy,setBusy]=useState(false);
 useEffect(()=>{fetch(`${API}/model-info`).then(r=>r.json()).then(setInfo).catch(()=>setError('Backend unavailable. Start the FastAPI server.'))},[]);
 const allFeatures=info?.schema?.features||[]; const mods=info?.schema?.modalities||{};
 const csv=(file)=>{const reader=new FileReader(); reader.onload=e=>{const [head,row]=e.target.result.trim().split(/\r?\n/); const keys=parseCsvLine(head);const data=parseCsvLine(row);if(keys.length!==data.length){setError('The CSV header and patient row have different numbers of fields.');return}setValues(Object.fromEntries(keys.map((k,i)=>[k,data[i]])));setError('')};reader.readAsText(file)};
 const submit=async e=>{e.preventDefault(); setBusy(true);setError('');setResult(null);try{const features=Object.fromEntries(allFeatures.map(k=>[k,values[k]===''?null:Number(values[k])]));const r=await fetch(`${API}/predict`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});const d=await r.json();if(!r.ok)throw Error(d.detail||'Prediction failed');setResult(d)}catch(e){setError(e.message)}finally{setBusy(false)}};
 if(!info)return <main className="shell"><h1>MMFL</h1><p>Loading research model information…</p>{error&&<p className="error">{error}</p>}</main>;
 return <main className="shell"><header><div><p className="eyebrow">RESEARCH DASHBOARD</p><h1>MMFL <span>— Alzheimer’s Disease Classification</span></h1></div><nav>{['Overview','New prediction','About'].map(x=><button key={x} className={active===x?'selected':''} onClick={()=>setActive(x)}>{x}</button>)}</nav></header>
 {active==='Overview'&&<section className="hero"><div><p className="eyebrow">MULTIMODAL GRAPH LEARNING</p><h2>Decision support grounded in multimodal patient relationships.</h2><p>MMFL uses clinical, cognitive, CSF, structural MRI and ROI-average features to classify AD, CN, and SMCI. It is a research system, not a diagnostic device.</p><button className="cta" onClick={()=>setActive('New prediction')}>Start a prediction</button></div><div className="metrics"><article><b>90.59% <small>± 1.70%</small></b><span>Historical 10-fold accuracy</span></article><article><b>94.86% <small>± 1.91%</small></b><span>Historical 10-fold AUC</span></article></div><div className="cards">{[['AD','Alzheimer’s Disease'],['CN','Cognitively Normal'],['SMCI','Stable Mild Cognitive Impairment']].map(x=><article key={x[0]}><b>{x[0]}</b><span>{x[1]}</span></article>)}</div></section>}
 {active==='New prediction'&&<section><h2>New patient input</h2><p className="muted">Upload a one-row CSV with the exact processed feature headers, or enter all 193 processed values below. The processed dataset contains no PET modality.</p><label className="upload">Upload exact-schema CSV <input type="file" accept=".csv" onChange={e=>e.target.files[0]&&csv(e.target.files[0])}/></label><form onSubmit={submit}>{Object.entries(mods).map(([name, fields])=><details key={name} open={name==='RISK_FACTOR'||name==='COGNITIVE_TEST'}><summary>{name.replaceAll('_',' ')} <em>{fields.length} features</em></summary><div className="grid">{fields.map(f=><label key={f} title={f}>{f}<input required type="number" step="any" value={values[f]??''} onChange={e=>setValues({...values,[f]:e.target.value})}/></label>)}</div></details>)}<button className="cta" disabled={busy}>{busy?'Running MMFL graph inference…':'Run prediction'}</button></form>{error&&<p className="error">{error}</p>}{result&&<Result result={result}/>}</section>}
 {active==='About'&&<section><h2>How MMFL works</h2><div className="diagram">Multimodal features → linear projections → Mamba blocks → M-GSL + decoder → M-GF → Chebyshev GCN → three-class logits</div><p>Nodes are patients, not visits. M-GSL learns a graph for each modality; M-GF fuses them; the GCN classifies every connected patient node. New submissions are appended to the saved 988-patient reference cohort and their modality KNN relations are constructed using the original K=7/common-neighbour=2 procedure.</p><p className="warning">Important limitation: supplied checkpoints use node-specific graph parameters, so this is a defensible architecture-preserving extension, not a validated inductive model nor a substitute for clinical diagnosis.</p></section>}
 </main>}
function Result({result}){return <section className="result"><p className="eyebrow">RESEARCH PREDICTION</p><h2>{result.predicted_class}</h2><div className="bars">{Object.entries(result.probabilities).map(([k,v])=><div key={k}><span>{k} <b>{(v*100).toFixed(1)}%</b></span><i><i style={{width:`${v*100}%`}}/></i></div>)}</div><p className="muted">{result.checkpoint} · {result.inference_method}</p><p className="warning">{result.warning}</p></section>}
const container = document.getElementById('root');
const root = window.__mmflRoot || createRoot(container);
window.__mmflRoot = root;
root.render(<App/>);
