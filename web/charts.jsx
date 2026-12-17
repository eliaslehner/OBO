import { Button } from "./ui"

export function Select({label, choices, option, onChange}) {
  return <div className="select" role="group" aria-label={label}>
    {choices.map((name,i) => <Button variant="ghost" key={name}
        aria-pressed={option === i} onClick={() => onChange(i)}>{name}</Button>)}
  </div>
}

export function Outcomes({option, choose}) {
  // Disjoint end states, in aggregate order, from results/experiment6/summary.csv.
  const [complete,damage] = option ? [3522,322] : [3141,562]
  const totals = [complete,damage,4000-complete-damage]
  const labels = ["Completed", "Damaged", "Limit reached"]
  let offset = 0
  return <div className="chart outcomes">
    <Select label="Target placement" choices={["Original Y","Shifted Y"]} option={option} onChange={choose}/>
    <svg role="img" aria-label={"4,000 simulated builds, one dot per trial. " + labels.map((key,i)=>totals[i]+" "+key).join(", ")} viewBox="0 0 800 320">
      <defs>
        {labels.map((label,i)=><pattern id={"dots"+i} key={label} width="8" height="8" patternUnits="userSpaceOnUse">
          <circle className={"dot"+i} r="2.85" cx="4" cy="4"/>
        </pattern>)}
      </defs>
      {totals.map((total,i)=>{
        const start = offset
        offset += total
        const rects = []
        for (let k = start; k < offset;) {
          const count = Math.min(100 - k%100, offset-k)
          rects.push(<rect key={k} x={8*(k%100)} y={8*Math.floor(k/100)} width={count*8} height="8"/>)
          k+=count
        }
        return <g fill={"url(#dots"+i+")"} key={i}>{rects}</g>
      })}
    </svg>
    <div className="outcome-key">{labels.map((label,i)=><div key={label}>
      <strong>{totals[i].toLocaleString("en-US")}</strong><span><i className={"dot"+i}/>{label}</span>
    </div>)}</div>
    <p>Each dot represents one of 4,000 simulated builds.</p>
  </div>
}

export function Rates({groups,option,choose}){
  const [name,values,unit,max,note] = groups[option]
  return <div className="chart rates">
    <Select choices={groups.map(g=>g[0])} label="Comparison" option={option} onChange={choose}/>
    <div className="rates-list" key={name}>
      {values.map(([key,value,emphasis],index)=><div key={key} className={emphasis ? "emphasis" : ""}>
        <div className="rate-label">{key}<b>{value.toFixed(2)+unit}</b></div>
        <div className="track"><div style={{width:100*value/max+"%",animationDelay:index*55+"ms"}}/></div>
      </div>)}
    </div>
    <p>{note}</p>
  </div>
}

export function DwellCurve({n,seek}){
  const {multiple} = window.ATOMFAB
  const x = t=>84+73*t, y = rate=>372-11*rate
  return <svg className="curve" role="img" data-control="" aria-label={"Probability of multiple events. "+multiple[n]+" percent at "+(n+1)+" seconds."} viewBox="0 0 800 480">
    <defs>
      <linearGradient id="tint" x2="0" y2="1">
        <stop stopColor="#ea8044" stopOpacity=".24"/><stop offset="1" stopColor="#ea8044" stopOpacity="0"/>
      </linearGradient>
    </defs>
    {[0,10,20,30].map(v=><g key={v}><path d={"M84 "+y(v)+"h657"} stroke="#454442" strokeDasharray={v ? "4 6" : "none"}/>
      <text x="0" y={y(v)+8}>{v}%</text></g>)}
    <polygon points={"84,372 "+multiple.slice(0,n+1).map((v,i)=>x(i)+","+y(v)).join(" ")+" "+x(n)+",372"} fill="url(#tint)"/>
    {multiple.map((v,i)=><g key={i}>
      {i>0 && <line x1={x(i-1)} x2={x(i)} y1={y(multiple[i-1])} y2={y(v)}
        stroke={i<=n ? "#ff995e" : "#6e6c6b"} strokeWidth="3.5"/>}
      {n===i && <path d={"M"+x(i)+" "+y(v)+"V372"} stroke="#ff995e" strokeWidth="2" strokeDasharray="4 6"/>}
      <circle cx={x(i)} cy={y(v)} r={i===n?11:6} stroke="#101011" strokeWidth={i===n ? 3 : 1}
        fill={i<=n?"#ffa769":"#888"}/>
      <text className={i===n?"chosen":""} x={x(i)} y="416" textAnchor="middle">{i+1}</text>
      <rect x={x(i)-36} y="14" width="72" height="410" fill="transparent" cursor="pointer" onClick={()=>seek(i)}/>
    </g>)}
    <text x="413" y="469" textAnchor="middle">Pulse length (s)</text>
  </svg>
}
