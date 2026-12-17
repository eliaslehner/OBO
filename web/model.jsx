import { useLayoutEffect, useRef } from "react"

const data = window.ATOMFAB
const bond = 1.4606
// Angles in the diagram are orthographic. Each replay keeps a fixed field of view.
const cameras = {
  win: [3.795,4.382,87], loss: [3.795,4.382,87],
  y: [4.42, 4.34, 116], original: [3.795, 4.382, 123],
  trimer: [3.795, 5.08, 116], ring: [3.162, 3.286, 125],
  reversal: [4.1, 2.556, 125],
}

export function snapshot(id, n, option) {
  const d = id === "original" ? data.y : data[id]
  const target = id === "original" && !option ? data.original : d.target
  const sites = new Set(id === "original" ? target : d.start)
  for (const step of d.steps.slice(0,n)) {
    if (step.land == null) continue
    sites.delete(step.from)
    sites.add(step.land)
  }
  return {d, target, sites, filled: target.filter(s => sites.has(s)).length, event: d.steps[n-1]}
}

function Rod({a:[x,y], b:[u,v], lit}) {
  const width = Math.hypot(u-x,v-y)
  const angle = Math.atan2(v-y,u-x)*180/Math.PI
  return <g transform={"translate("+x+" "+y+") rotate("+angle+")"}>
    <rect width={width} height="11" y="-5.5" fill={lit ? "url(#bronze)" : "url(#steel)"}/>
    <rect width={width} height="12" y="-6" fill="url(#shadow)"/>
  </g>
}
function Mark({type}) {
  return type === "target" ? <circle r="42" stroke="#fff4e5" strokeWidth="1.6" opacity=".8" fill="none"/> :
    <g className="reticle" fill="none" stroke="#ff985b" strokeWidth="2.4">
      <circle r="48" strokeDasharray="12.57 6.28"/>
      <path d="M0 -56v16 M0 40v16 M-56 0h16 M40 0h16"/>
    </g>
}

function Bead({si, radius}) {
  return <image href={si ? "silicon.png" : "carbon.png"} width={radius*2} height={radius*2} x={-radius} y={-radius}/>
}

function Definitions(){
  return <defs>
    <linearGradient id="steel" x2="0" y2="1">
      <stop stopColor="#383739"/><stop offset=".23" stopColor="#b9bbbc"/><stop offset=".5" stopColor="#5c5b5e"/>
      <stop offset=".87" stopColor="#222123"/><stop offset="1" stopColor="#4a4745"/>
    </linearGradient>
    <linearGradient id="bronze" x2="0" y2="1">
      <stop stopColor="#643421"/><stop offset=".22" stopColor="#e9b08a"/><stop offset=".46" stopColor="#9b5b39"/><stop offset="1" stopColor="#301911"/>
    </linearGradient>
    <linearGradient id="shadow">
      <stop stopColor="#000" stopOpacity="1"/><stop offset=".45" stopOpacity="0"/><stop offset=".54" stopOpacity="0"/><stop offset="1" stopOpacity="1"/>
    </linearGradient>
    <radialGradient id="vignette"><stop offset=".42" stopColor="white"/><stop offset=".72" stopColor="#999"/><stop offset="1" stopColor="black"/></radialGradient>
    <radialGradient id="contrast"><stop offset=".15" stopColor="#190a03" stopOpacity=".55"/><stop offset="1" stopOpacity="0"/></radialGradient>
    <mask maskUnits="userSpaceOnUse" id="rim" x="0" y="0" width="800" height="530"><rect width="800" height="530" fill="url(#vignette)"/></mask>
  </defs>
}

export function Lattice({id, n, option, model, labels}) {
  const {d, target, sites, event} = model
  const [cx,cy,spacing] = cameras[id]
  const xy = d.xy.map(([x,y])=>[400+(x-cx)*spacing/bond,265-(y-cy)*spacing/bond])
  const aim = event?.aim
  const important = i=>sites.has(i) || target.includes(i) || i===aim || i===event?.from
  const previous = useRef(n)
  const previousOption = useRef(option)
  const svg = useRef(null)
  const exchange = event && event.land != null
  useLayoutEffect(()=>{
    if (id !== "original" || previousOption.current === option) return
    previousOption.current = option
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return
    // These are alternative target definitions, not a recorded hop.
    for (const site of target) {
      if (site === 12 || site === 11) continue
      svg.current.querySelector('[data-site="'+site+'"]').animate(
        [{transform:"scale(.75)",opacity:.4}, {transform:"scale(1)",opacity:1}],
        {duration:360, easing:"cubic-bezier(.2,0,0,1)"})
    }
  },[option])
  useLayoutEffect(()=>{
    const from = previous.current
    previous.current = n
    if (Math.abs(n-from)!==1 || matchMedia("(prefers-reduced-motion: reduce)").matches) return
    const step = d.steps[Math.max(n,from)-1]
    if (step.land == null) return
    // Carbon and silicon swap positions in one exchange. A short arc separates their paths.
    const moves = []
    for (const [site, origin] of [[step.land,step.from],[step.from,step.land]]) {
      const dx = xy[origin][0]-xy[site][0], dy = xy[origin][1]-xy[site][1]
      moves.push(svg.current.querySelector('[data-site="'+site+'"]').animate([
        {transform:"translate("+dx+"px,"+dy+"px)"},
        {transform:"translate("+(dx*.5-dy*.27)+"px,"+(dy*.5+dx*.27)+"px)"},
        {transform:"translate(0,0)"}
      ],{duration:480,easing:"cubic-bezier(.4,0,.2,1)"}))
    }
    return () => moves.forEach(move => move.cancel())
  },[n])

  function bead(i) {
    const si = sites.has(i)
    return <g key={i} transform={"translate("+xy[i]+")"}>
      <title>{"Site " + i + " · " + (si?"Silicon":"Carbon") + (target.includes(i)?" · Target":"")}</title>
      <g data-site={i}>
        <Bead si={si} radius={si?36:28}/>
      </g>
      {target.includes(i) && <Mark type="target"/>}
      {aim===i && <Mark type="aim"/>}
      {labels && important(i) && <>
        <circle r={si ? 36 : 28} fill="url(#contrast)"/>
        <text className="site-id" y="9">{i}</text>
      </>}
    </g>
  }
  const pos = exchange && xy[event.from], dest = exchange && xy[event.land]
  const desc = "Silicon at sites "+[...sites].join(", ")+". Target sites "+target.join(", ")+"."
    + (event ? " Beam aimed at "+aim+". "+(exchange ? "Silicon moved from "+event.from+" to "+event.land+"." : "No exchange.") : "")
  return <svg ref={svg} role="img" aria-label={desc} className="model" viewBox={id==="win" || id==="loss" ? "70 45 625 440" : "0 0 800 530"}>
    <Definitions/>
    <g mask="url(#rim)">
      {d.edges.map(([a,b])=><Rod key={a+"-"+b} a={xy[a]} b={xy[b]} lit={sites.has(a)&&sites.has(b)}/>)}
      {xy.map((_,i)=>!important(i) && bead(i))}
    </g>
    {exchange && <g transform={"translate("+pos+") rotate("+Math.atan2(dest[1]-pos[1],dest[0]-pos[0])*180/Math.PI+")"}>
      <path className="exchange" d="M42 0H67 M58-8L67 0L58 8" stroke="#fff5df" strokeWidth="3" fill="none" strokeLinejoin="round" strokeLinecap="round"/>
    </g>}
    {xy.map((_,i)=>important(i)&&bead(i))}
  </svg>
}

export function Focus(){
  const center = [400,243], neighbors = [[211,134],[589,134],[400,461]]
  return <svg className="model" viewBox="0 0 800 550" role="img" aria-label="Silicon with three neighboring carbon atoms. The beam is focused on the upper right carbon.">
    <Definitions/>
    {neighbors.map((pt,i)=><Rod key={i} a={center} b={pt}/>)}
    <g transform={"translate("+center+")"}><Bead si radius={67}/></g>
    {neighbors.map((pt,i)=><g key={i} transform={"translate("+pt+")"}>
      <Bead radius={43}/>
      {i===1 && <g transform="scale(1.42)"><Mark type="aim"/></g>}
      <text className="focus-text" y={i===2?78:-93} fill={i===1?"#ffab72":"#e7e2da"}>{i===1?"Beam focus":"Spillover"}</text>
    </g>)}
  </svg>
}
