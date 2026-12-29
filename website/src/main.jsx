import React, {useEffect, useRef, useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';
import EmotionGraphs from './EmotionGraphs';
import LabCover from './LabCover';
import './lab.css';
import TokenDemo from './TokenDemo';

const example = 'كورونا .. 43 حالة تقاست بالفيروس فالداخلة وحالة وفاة';
const emotionNames = ['Anger','Disgust','Fear','Joy','Sadness','Surprise'];
const modelNames = {majority:'Majority', tfidf_logreg:'TF-IDF + LR', bilstm_best_dev_seed:'BiLSTM · selected run'};
async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The request failed.');
  return data;
}
function Seed({value,onChange,disabled=false}) {
  return <label>Checkpoint<select disabled={disabled} value={value} onChange={e=>onChange(Number(e.target.value))}>{[42,43,44].map(n=><option key={n} value={n}>Seed {n}</option>)}</select></label>;
}
function Frieze() {
  return <div className="frieze" aria-hidden="true">{emotionNames.map((name,i)=><div key={name} className={'tile tile'+i}><i/><i/><b/></div>)}</div>;
}
function Lab() {
  const [guided,setGuided]=useState(true), [text,setText]=useState(example);
  const [engine,setEngine]=useState('darija'), [seed,setSeed]=useState(42);
  const [rows,setRows]=useState([]), [busy,setBusy]=useState(false), [error,setError]=useState('');
  const [trace,setTrace]=useState(null);
  const current=useRef(0);
  const draft=useRef('');
  function clear() { current.current++; setRows([]); setError(''); setBusy(false); }
  async function predict(input,model,checkpoint) {
    const id=++current.current;
    setRows([]); setBusy(true); setError('');
    try {
      const data=await api('./api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:input,engine:model,seed:checkpoint})});
      if(current.current===id) {setRows(data.rows);setTrace({...data.trace,normalized:data.normalized_preview,context:data.context});}
    } catch(e) { if(current.current===id) setError(e.message); }
    finally { if(current.current===id) setBusy(false); }
  }
  useEffect(()=>{predict(example,'darija',42);return ()=>{current.current++}},[]);
  function switchMode(demo) {
    clear();setGuided(demo);setText(demo?example:draft.current);setEngine('darija');setSeed(42);
    if(demo) predict(example,'darija',42);
  }
  const active=rows.filter(r=>r[4]==='Activated').map(r=>r[1]);
  return <><LabCover rows={rows} busy={busy}/>
  <div className="workbench studio"><section className="editor">
    <div className="modes">{[[true,'Guided demo'],[false,'Your text']].map(([mode,label])=><button key={label} aria-pressed={guided===mode} onClick={()=>{if(mode!==guided)switchMode(mode)}}><span aria-hidden="true" className="modeicon">{mode?'▷':'✎'}</span>{label}</button>)}</div>
    <h2>{guided?'A message from Dakhla':'Analyze a message'}</h2>
    <div className="inputmeta"><label htmlFor="sentence">Moroccan Darija</label><small>{guided?'BRIGHTER · test example':text.length+' / 1000'}</small></div><textarea id="sentence" dir="auto" lang="ary" maxLength={1000} readOnly={guided} value={text} onChange={e=>{clear();draft.current=e.target.value;setText(e.target.value)}} placeholder="كتب شي جملة بالدارجة…"/>
    <p className="note">{guided?'This test message reports infections and a death in Dakhla. Its human annotations are fear and sadness.':'Enter up to 1,000 characters in Arabic or Latin script.'}</p>
    <div className="controls"><label>Live model<select disabled={guided} value={engine} onChange={e=>{clear();setEngine(e.target.value)}}><option value="darija">DarijaBERT</option><option value="tfidf">Character TF-IDF + LR</option><option value="majority">Training majority</option></select></label>
    {engine==='darija'&&<Seed value={seed} disabled={guided} onChange={n=>{clear();setSeed(n)}}/>}</div>
    <button className="primary" disabled={busy||!text.trim()} onClick={()=>predict(text,engine,seed)}>{busy?'Running inference…':guided?'Replay prediction':'Predict emotions'}</button>
  </section><section className="output"><h2>Emotion scores</h2><p role="status">{error || (busy?'Reading the message…':rows.length?(active.length?'Detected · '+active.join(' + '):'No emotion reached its cutoff.'):'Ready for your message.')}</p>
    {emotionNames.map((label,i)=>{const r=rows.find(x=>x[1]===label);return <div className="score" key={label}><span className="emotionlabel"><i className={'color'+i}/>{label}</span><div className="track">{r&&<><i className={'fill color'+i} style={{width:r[2]*100+'%'}}/><b style={{left:r[3]*100+'%'}}/></>}</div><small>{r?r[2].toFixed(3)+' / '+r[3].toFixed(2):'—'}</small></div>})}
    <p className="legend">Bar = model score · Marker = activation threshold</p></section></div>
    {rows.length>0 && trace?.context && <EmotionGraphs rows={rows} context={trace.context}/>}
    {rows.length>0 && trace && <section className="panel explanation"><h2>Inside this prediction</h2>
      {engine==='darija' && <><TokenDemo text={text.trim()} trace={trace} rows={rows}/><p>The tokenizer produced {trace.mask.filter(Boolean).length} active positions in a sequence of {trace.ids.length}. The encoder uses the attention mask to ignore padding. The classifier reads the first token’s contextual vector and produces six logits. Each sigmoid score is compared with its seed-specific threshold.</p>
      <details><summary>Inspect token IDs and attention mask</summary><div className="tokens">{trace.tokens.map((token,i)=><span key={i} className={trace.mask[i]?'':'pad'}><b>{token}</b><small>ID {trace.ids[i]} · mask {trace.mask[i]}</small></span>)}</div></details><p className="note">{trace.model} · seed {seed} · {trace.device}</p></>}
      {engine==='tfidf' && <><p>The team’s character vectorizer matched {trace.feature_count} features in this message. Six one-vs-rest logistic regressions use their weights to score the emotions. The decision cutoff is 0.5.</p><details><summary>Highest TF-IDF feature weights</summary><ul>{trace.features.map(([f,w])=><li key={f}><code>{JSON.stringify(f)}</code> · {w.toFixed(4)}</li>)}</ul>{!trace.features.length&&<p>No training-vocabulary features matched. The classifiers use their intercepts.</p>}</details></>}
      {engine==='majority' && <p>{trace.rule} Each bar shows how often the emotion occurs in the training split. Every message receives the same six baseline decisions.</p>}
      <details><summary>Preview Ilham’s text normalization</summary><p dir="auto">{trace.normalized}</p><p className="note">Preview from the project’s normalization function. The live model above received your original trimmed text.</p></details>
    </section>}</>;
}
function Results() {
  const [query,setQuery]=useState({sample:1,seed:42}), [number,setNumber]=useState('1');
  const [data,setData]=useState(null),[error,setError]=useState('');
  useEffect(()=>{let live=true;setData(null);setError('');
    api('./api/results?'+new URLSearchParams(query)).then(d=>{if(live)setData(d)}).catch(e=>{if(live)setError(e.message)});
    return ()=>{live=false};
  },[query]);
  function move(n){setNumber(String(n));setQuery(q=>({...q,sample:n}));}
  return <><div className="intro"><div><h1>Team results<span>.</span></h1><p>Compare five systems on the same Moroccan Arabic test split, then inspect their decisions sentence by sentence.</p></div><Frieze/></div>
    <section className="panel"><h2>Test performance</h2>{data&&<><table><thead><tr><th>System</th><th>Target macro-F1</th><th>Micro-F1</th></tr></thead><tbody>{data.scores.map(r=><tr key={r.Model}><th>{r.Model}</th><td>{Number(r['Macro-F1']).toFixed(4)}</td><td>{Number(r['Micro-F1']).toFixed(4)}</td></tr>)}</tbody></table><p className="note">Target macro-F1 averages anger, fear, joy and sadness equally. Micro-F1 pools all six labels. Neural system scores average three seeds.</p></>}</section>
    <section className="panel"><h2>Test message explorer</h2><form onSubmit={e=>{e.preventDefault();move(Number(number))}}><label>Example number<input required type="number" min="1" max={data?.count??812} value={number} onChange={e=>setNumber(e.target.value)}/></label><Seed value={query.seed} onChange={seed=>setQuery({...query,seed})}/><button>Load example</button></form>
    {data?<><p>{data.sample} of {data.count}</p><blockquote lang="ary" dir="auto">{data.record.text}</blockquote><p><strong>Human annotations</strong> · {data.record.gold.join(', ')||'None'}</p>
    <table><thead><tr><th>System</th><th>Archived prediction</th></tr></thead><tbody>{Object.entries(data.record.models).map(([name,pred])=><tr key={name}><th>{modelNames[name]||name}</th><td>{pred.join(', ')||'None'}</td></tr>)}</tbody></table><details><summary>Inspect both transformers’ archived scores · seed {data.seed}</summary><div className="tablewrap"><table><thead><tr><th>Emotion</th>{Object.keys(data.record.evidence).map(m=><th key={m}>{m} score / cutoff</th>)}</tr></thead><tbody>{emotionNames.map(name=><tr key={name}><th>{name}</th>{Object.entries(data.record.evidence).map(([m,values])=>{const [p,t]=values[name.toLowerCase()];return <td key={m}>{p.toFixed(4)} / {t.toFixed(2)} · {p>=t?'active':'inactive'}</td>})}</tr>)}</tbody></table></div></details><EmotionGraphs key={data.record.id+data.seed} context={data.context} archive={data.record.evidence} seed={data.seed}/><div className="paging"><button disabled={query.sample===1} onClick={()=>move(query.sample-1)}>Previous</button><button disabled={query.sample===data.count} onClick={()=>move(query.sample+1)}>Next example</button></div></>:<p role="status">{error||'Loading saved results…'}</p>}</section></>;
}
function App() {
  const results=location.pathname.endsWith('/results');
  return <><header><div className="shell mast"><strong>Beyond Sentiment</strong><nav aria-label="Main navigation"><a aria-current={!results?'page':undefined} href="./">Live lab</a><a aria-current={results?'page':undefined} href="./results">Team results</a></nav></div></header>
  <main className="shell">{results?<Results/>:<Lab/>}</main><footer className="shell"><strong>Beyond Sentiment</strong><div>Soulaymane Boulaich · Ilham Fares · Tasnim Touil<br/>Supervised by Pr. Anass Belcaid · ENSA Tétouan</div></footer></>;
}
createRoot(document.getElementById('root')).render(<App/>);
