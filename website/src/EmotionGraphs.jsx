import React, {useState} from 'react';

function Bars({entries,format}) {
  return <div className="graphbars">{entries.map(([name,ratio,caption])=><div key={name}>
    <span>{name}</span><i aria-hidden="true"><b style={{width:ratio*100+'%'}}/></i><strong>{caption??format(ratio)}</strong>
  </div>)}</div>;
}

export default function EmotionGraphs({rows,archive,context,seed}) {
  const [system,setSystem]=useState('DarijaBERT');
  const decisions=rows || Object.entries(archive[system]).map(([name,[p,t]])=>
    [seed,name[0].toUpperCase()+name.slice(1),p,t,p>=t?'Activated':'Not activated']);
  const [selected,setSelected]=useState(()=>decisions.reduce((best,r)=>r[2]>best[2]?r:best)[1]);
  const record=decisions.find(r=>r[1]===selected);
  const current=context[selected.toLowerCase()];
  return <section className="panel graphsection" aria-label="Linked emotion graphs">
    <h2>Follow an emotion</h2>
    {archive&&<label>Archived model · seed {seed}<select value={system} onChange={e=>setSystem(e.target.value)}>{Object.keys(archive).map(name=><option key={name}>{name}</option>)}</select></label>}
    <p>Choose an emotion in the first plot to see its decision, its annotated companions, and how well each team system recognized it.</p>
    <figure><figcaption>How far did each score land from its cutoff?</figcaption>
      <p className="note">The center line is the cutoff. Left means below, right means above. Both sides span one score unit.</p>
      <div className="margins">{decisions.map(r=>{
        const delta=r[2]-r[3];
        return <button key={r[1]} aria-pressed={r[1]===selected} onClick={()=>setSelected(r[1])}>
          <span>{r[1]}</span><i aria-hidden="true"><b style={{left:(50+Math.min(0,delta)*50)+'%',width:Math.abs(delta)*50+'%'}}/></i>
          <strong>{delta>=0?'+':''}{delta.toFixed(3)}</strong>
        </button>;
      })}</div>
      <p aria-live="polite"><strong>{selected}</strong> · score {record[2].toFixed(4)} · cutoff {record[3].toFixed(2)} · {record[4]}</p>
    </figure>
    <div className="graphpair"><figure><figcaption>Which labels accompany {selected.toLowerCase()}?</figcaption>
      <p className="note">{current.support} of {current.total} test messages carry this annotation. Each bar shows the share of those {current.support} also labeled with another emotion.</p>
      <Bars entries={Object.entries(current.overlap).map(([name,n])=>[name,current.support?n/current.support:0,n+' / '+current.support])}/>
    </figure><figure><figcaption>Who recognized {selected.toLowerCase()} best?</figcaption>
      <p className="note">Per-emotion F1 on the test split, from 0 to 1. Neural scores average the archived runs across three seeds.</p>
      <Bars entries={Object.entries(current.f1).sort((a,b)=>b[1]-a[1])} format={n=>n.toFixed(3)}/>
    </figure></div></section>;
}
