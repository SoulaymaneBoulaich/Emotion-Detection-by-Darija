import React, {useEffect, useRef, useState} from 'react';

const stages = ['Input', 'Tokens', 'IDs & mask', 'Encoder', 'Scores', 'Decisions'];
const format = value => Number(value).toFixed(3);

export default function TokenDemo({text,trace,rows}) {
  const [step,setStep] = useState(0);
  const [playing,setPlaying] = useState(() => !window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const [visible,setVisible] = useState(false);
  const panel = useRef(null);
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting));
    observer.observe(panel.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!playing || !visible) return;
    const timer = setTimeout(() => {
      if (step === stages.length-2) setPlaying(false);
      setStep(Math.min(step+1,stages.length-1));
    }, 3600);
    return () => clearTimeout(timer);
  }, [playing,visible,step]);
  function go(n) {setPlaying(false);setStep(n);}
  function toggle() {
    if (step===stages.length-1) setStep(0);
    setPlaying(!playing);
  }
  return <section ref={panel} className="walk" aria-label="Animated prediction walkthrough">
    <div className="walkhead"><h3>Follow this sentence</h3><button onClick={toggle}>{playing?'Pause':step===5?'Replay':'Play'}</button></div>
    <div className="steps" aria-label="Prediction stages">{stages.map((name,i)=><button key={name} aria-current={i===step?'step':undefined} onClick={()=>go(i)}>{i+1}. {name}</button>)}</div>
    <div className="frame" key={step}>
      {step===0&&<><h4>Start with your message</h4><blockquote dir="auto">{text}</blockquote><p>This is the trimmed text passed to the checkpoint’s tokenizer.</p></>}
      {(step===1||step===2)&&<><h4>{step===1?'Split into model tokens':'Turn tokens into model inputs'}</h4><p>{step===1?'Read in sequence order. Boundary tokens occupy positions too. The project limits the input to 64 positions including these boundaries.':'Each position carries a vocabulary ID and a mask. A mask of 1 keeps the position visible to the encoder. Padding positions would carry 0.'}</p><div className="tokens" dir="ltr">{trace.tokens.map((t,i)=><span key={i} style={{animationDelay:Math.min(i,30)*25+'ms'}}><small>#{i}</small><b dir="auto">{t}</b>{step===2&&<small>ID {trace.ids[i]} · mask {trace.mask[i]}</small>}</span>)}</div></>}
      {step===3&&<><h4>Read the sentence through its first position</h4><p>Self-attention mixes information across the visible positions. The classifier receives the contextual vector at position 0. These are its first eight coordinates out of {trace.cls_width}.</p><div className="tokens">{trace.cls_preview.map((v,i)=><span key={i}><small>h[{i}]</small><b>{format(v)}</b></span>)}</div></>}
      {step===4&&<><h4>Convert six logits into scores</h4><p>The classification head projects the same sentence vector onto six learned outputs. Sigmoid maps each logit independently into the range 0–1.</p><table><thead><tr><th>Emotion</th><th>Logit</th><th>Sigmoid score</th></tr></thead><tbody>{rows.map((r,i)=><tr key={r[1]}><th>{r[1]}</th><td>{format(trace.logits[i])}</td><td>{format(r[2])}</td></tr>)}</tbody></table></>}
      {step===5&&<><h4>Apply the selected seed’s cutoffs</h4><p>Each emotion activates when its full-precision score reaches its own threshold. The display rounds values for readability.</p><table><thead><tr><th>Emotion</th><th>Score / cutoff</th><th>Decision</th></tr></thead><tbody>{rows.map(r=><tr key={r[1]}><th>{r[1]}</th><td>{format(r[2])} / {format(r[3])}</td><td>{r[4]}</td></tr>)}</tbody></table></>}
    </div>
    <div className="paging"><button disabled={!step} onClick={()=>go(step-1)}>Back</button><span>Step {step+1} of 6</span><button disabled={step===5} onClick={()=>go(step+1)}>Next step</button></div>
  </section>;
}
