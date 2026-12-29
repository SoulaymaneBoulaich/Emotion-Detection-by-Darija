import React from 'react';

// Each concentric gauge spans the same 270 degrees, from zero to one.
const tones = ['#ff8d82','#b5d98b','#c7a9ff','#ffd776','#87bcff','#70decd'];
function point(radius, fraction) {
  const angle=(135+270*fraction)*Math.PI/180;
  return [150+radius*Math.cos(angle),137+radius*Math.sin(angle)];
}
function arc(radius, value) {
  const [x,y]=point(radius,0), [endX,endY]=point(radius,value);
  return `M ${x} ${y} A ${radius} ${radius} 0 ${value>2/3?1:0} 1 ${endX} ${endY}`;
}
export default function LabCover({rows,busy}) {
  const active=rows.filter(r=>r[4]==='Activated').length;
  return <section className="labcover" aria-label="Live prediction overview">
    <div className="covercopy"><div className="arabicprint" lang="ary" aria-hidden="true">إحساس</div><h1>Emotion<br/>in Darija<span>.</span></h1><p>One message. Six possible emotions.<br/>Explore what the model hears in Moroccan Arabic.</p></div>
    <figure className="dial"><svg viewBox="0 0 300 262" aria-hidden="true">
      {Array.from({length:37},(_,i)=>{
        const a=point(117,i/36),b=point(i%3===0?124:120,i/36);
        return <line key={i} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]} stroke="#7881ad"/>;
      })}
      {tones.map((color,i)=>{
        const r=106-i*9, row=rows[i];
        const tick=row&&point(r,row[3]);
        return <g key={color}><path d={arc(r,1)} stroke="#444a74" strokeWidth="5" fill="none"/>
          {row&&<><path className="dialstroke" pathLength="1" d={arc(r,row[2])} stroke={color} strokeWidth="5" fill="none" strokeLinecap="round"/>
          <circle cx={tick[0]} cy={tick[1]} r="2" fill="white"/></>}</g>;
      })}
      <text x="150" y="142" textAnchor="middle" className="dialcount">{rows.length?active:'—'}</text>
      <text x="150" y="159" textAnchor="middle" className="dialunit">ACTIVE / 6</text>
    </svg><figcaption>{busy?'Computing emotion scores…':rows.length?'Score arcs · white dots mark cutoffs':'Awaiting a prediction'}</figcaption></figure>
  </section>;
}
