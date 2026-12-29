import React, {useEffect, useRef, useState} from 'react';
import './sculpture.css';

const chapters = [
  ['Message','A message from Dakhla','One Darija sentence can carry more than one emotion.'],
  ['Encoder','Reading in context','DarijaBERT combines the token representations and reads the first position to score the sentence.'],
  ['Scores','Six independent scores','The model tests each emotion against its own cutoff. These are saved predictions from seed 42.'],
  ['Decision','Into the live lab','Now try your own message and follow its path through the same classifier.']
];
const colors=['#ff996d','#a9cf83','#c7abed','#ffcf65','#99c5ec','#87d3c2'];

export default function SculptureIntro({onEnter}) {
  const [record,setRecord]=useState(null),[error,setError]=useState('');
  const [step,setStep]=useState(0),[started,setStarted]=useState(false);
  const [playing,setPlaying]=useState(false),[music,setMusic]=useState(false);
  const player=useRef(null), finish=useRef(onEnter);
  finish.current=onEnter;
  useEffect(()=>{
    const ctrl=new AbortController();
    fetch('./api/results?sample=22&seed=42',{signal:ctrl.signal})
      .then(r=>{if(!r.ok)throw Error();return r.json()})
      .then(d=>setRecord(d.record))
      .catch(e=>{if(e.name!=='AbortError')setError('The archived example could not load. You can still enter the lab.')});
    return ()=>ctrl.abort();
  },[]);
  useEffect(()=>{
    if(!playing)return;
    const timer=setTimeout(()=>step===3?finish.current():setStep(step+1),6000);
    return ()=>clearTimeout(timer);
  },[playing,step]);
  function sound(on) {
    if(!on){player.current.pause();setMusic(false);return;}
    player.current.volume=.45;
    player.current.play().then(()=>setMusic(true)).catch(()=>setError('Music could not play in this browser. The visual tour is available.'));
  }
  function start(withMusic) {
    setStarted(true);setPlaying(true);setStep(0);
    if(withMusic)sound(true);
  }
  const evidence=Object.entries(record?.evidence?.DarijaBERT??{});
  return <main className="exhibition">
    <audio ref={player} src="./assets/gallery-theme.mp3" preload="none" loop/>
    <div className="exhibitbar"><strong className="wordmark">Beyond Sentiment</strong><button onClick={onEnter}>Enter lab ↗</button></div>
    <section className="exhibitgrid">
      <div className="exhibitcopy"><small>Moroccan Darija · Emotion detection</small>
        <h1>{started?chapters[step][1]:'Inside an emotion.'}</h1>
        <p>{started?chapters[step][2]:'Turn one sentence through four sides of the model, from a Darija message to its predicted emotions.'}</p>
        {!started?<div className="exhibitactions"><button disabled={!record} onClick={()=>start(true)}>Start with music ♪</button><button disabled={!record} onClick={()=>start(false)}>Play silently</button></div>:
        <div className="exhibitactions"><button onClick={()=>{if(playing)player.current.pause();else if(music)sound(true);setPlaying(!playing)}}>{playing?'Pause tour':'Resume tour'}</button><button onClick={()=>sound(!music)}>{music?'Mute music':'Play music'}</button></div>}
        {error&&<p role="status">{error}</p>}
      </div>
      <div className={'scene scene'+step} aria-label={chapters[step][0]}>
        <div className="plinth"/><div className="perspective"><div className="artifact" style={{'--turn':(-90*step)+'deg'}}>
          <div className="facet front" aria-hidden={step!==0}><small>Message · Dakhla</small><b dir="rtl" lang="ary">{record?.text??'الدارجة المغربية'}</b></div>
          <div className="facet right" aria-hidden={step!==1}><small>Contextual encoding</small><div className="layers" aria-hidden="true">{[0,1,2,3,4].map(i=><i key={i}/>)}</div><b>DarijaBERT</b></div>
          <div className="facet back" aria-hidden={step!==2}><small>Seed 42 · Scores</small>{evidence.map(([name,[p]],i)=><div className="miniscore" key={name}><span>{name}</span><i><b style={{width:p*100+'%',background:colors[i]}}/></i><span>{p.toFixed(2)}</span></div>)}</div>
          <div className="facet left" aria-hidden={step!==3}><small>Activated emotions</small><b>{record?.models.DarijaBERT.join(' + ')}</b><span>Score ≥ cutoff</span></div><div className="lid"/>
        </div></div>
      </div>
    </section>
    <nav className="exhibitsteps" aria-label="Tour chapters">{chapters.map(([name],i)=><button key={name} disabled={!record} aria-current={step===i?'step':undefined} onClick={()=>{setStarted(true);setStep(i)}}>{name}</button>)}</nav>
  </main>;
}
