import { useState, useEffect } from "react"
import { Play, Pause, ChevronLeft, ChevronRight, RotateCcw, Hash } from "lucide-react"
import { Button, Slider } from "./ui"
import { Select, Outcomes, Rates, DwellCurve } from "./charts"
import { Lattice, Focus, snapshot } from "./model"

import c1 from "./c1.json"
const data = window.ATOMFAB
for (const [key,record] of Object.entries(c1.examples)) {
  data[key] = {...c1.cell, ...record}
}
const percent = v => v.toFixed(2) + "%"
const {completion:c, damage:d} = data
const comparisons = {
  training: [
    ["Damage", [["Completion reward only",15.75],["Combined reward",8.50,true]], "%",100,
      "Mean damage rate on four validation targets across five training runs."],
    ["Completion", [["Completion reward only",75.20],["Combined reward",76.75,true]], "%",100,
      "Mean completion rate on the same four validation targets. C1 was held out."],
  ],
  transfer: [
    ["Controllers", [["Per-target planner",84.23],["Dose-aware baseline",77.03],["Graph policy",68.72,true]], "%", 100,
      "Exact completion on two new shapes. All controllers saw the same 4,000 scenarios per shape."],
    ["Shapes", [["Shape C1",84.10,true],["Shape C2",53.35,true]], "%", 100,
      "Exact completion by shape across five independently trained models."],
  ],
  benchmark: [
    ["Completion", [["Physical planner",c.planner,true],["Dose-aware baseline",c.baseline],["Learned policy",c.learned]], "%",100,
      "The paired 95% interval for the gain over the baseline spans 2.22 to 7.56 percentage points."],
    ["Knock-on", [["Physical planner",d.planner,true],["Dose-aware baseline",d.baseline],["Learned policy",28.70]], "%",35,
      "A modeled knock-on ends the attempt. The model does not resolve the vacancy."],
    ["Beam time", [["Physical planner",53.64,true],["Dose-aware baseline",66.35],["Learned policy",74.17]]," s",80,
      "Mean time under the beam excludes imaging and feedback delays."],
  ],
  research: [
    ["Selectivity", [["55 keV",149.75,true],["60 keV",42.53]], "",160,
      "Predicted exchanges per knock-on using Tripathi and Meyer cross sections in AtomFab Gym."],
    ["Exchange time", [["55 keV",14.76,true],["60 keV",1]], "×",16,
      "Relative time per exchange at the same electron flux, using 60 keV as the reference."],
  ],
}

export function Legend({simple, targetOnly, labels, toggle}) {
  return <div className="legend">
    <span><img src="carbon.png" alt=""/>Carbon</span>
    <span><img src="silicon.png" alt=""/>Silicon</span>
    {!simple && <>
      <span><i/>Target</span>
      {!targetOnly && <span><i className="aim"/>Beam aim</span>}
      <Button variant="ghost" size="icon" className="label-toggle" aria-pressed={labels} aria-label="Site numbers" title="Toggle site numbers" onClick={toggle}><Hash/></Button>
    </>}
  </div>
}

function Transport({n,max,seek,play,playing,beam,curve}) {
  const name = curve ? (n+1)+" s" : n===0 ? "Start" : (beam?"Hop ":"Shot ")+n
  const label = playing ? "Pause" : n===max ? "Replay" : "Play"
  return <div className="transport" data-control="">
    <Button size="icon" id="play" aria-label={label} title={label+" (Space)"} onClick={play}>
      {playing ? <Pause fill="currentColor"/> : n===max ? <RotateCcw/> : <Play fill="currentColor"/>}
    </Button>
    <Button variant="ghost" size="icon" disabled={n===0} aria-label="Previous step" onClick={()=>seek(n-1)}><ChevronLeft/></Button>
    <Slider aria-label={curve?"Pulse length":"Replay step"} min={0} max={max} step={1} value={[n]} aria-valuetext={name} onValueChange={([step])=>seek(step)}/>
    <Button variant="ghost" size="icon" disabled={n===max} aria-label="Next step" onClick={()=>seek(n+1)}><ChevronRight/></Button>
    <output>{name}</output>
  </div>
}

function Reading({value,children}) {
  return <div className="reading"><strong>{value}</strong><span>{children}</span></div>
}

function Details({rows}){
  return <dl>{rows.map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
}

const shots = [
  "The rings mark the four target sites. Silicon already occupies two of them. The controller has 18 shots and 32 exposure units.",
  "A shot at site 19 moves silicon out of a target at 20. Only site 12 remains occupied on the target.",
  "The atom returns to site 20. The next shot will aim at 19 again.",
  "The beam targets carbon at site 19. Silicon at site 20 swaps places with carbon at 11 instead, filling the center of the Y.",
  "A direct exchange from site 9 fills the lower arm of the Y at 10.",
  "The controller aims at 20, but the atom at 21 jumps to 14. The right arm of the Y is still empty.",
  "The silicon atom moves back to 21, one bond from the last empty site.",
  "The seventh shot fills site 20. The planner builds the Y using 12 of its 32 exposure units.",
]
const hops = [
  "The beam holds at site 13 for five seconds. The controller gets no feedback until the pulse ends.",
  "Silicon moves from 12 to 13. It has reached the target, but the beam is still on.",
  "Silicon reaches site 13 and jumps back to 12 in the same pulse. The controller sees the arrangement it started with.",
]
function narrative(id, n, option, model) {
  if (model) {
    const {filled, event, target} = model
    const path = event ? event.land == null ? "No exchange" : event.from+" → "+event.land : "Initial state"
    if (id==="win" || id==="loss") {
      const success = model.d.steps.at(-1).event !== "damage"
      const title = success ? <>Four sites in <br/><em>three shots.</em></> :
        <>Damage on <br/><em>shot {model.d.steps.length}.</em></>
      const start = id==="win" ?
        (option ? "The baseline fills site 1 first. Its next shot at site 22 damages the sheet." :
          "Fill all four rings with silicon. The graph policy aims at site 22 first, one bond from the target at 5.") :
        (option ? "The baseline fills sites 3, 1 and 5 in order. Site 9 is already full." :
          "This time the graph policy misses site 3 three times. The baseline fills all four rings in three shots.")
      const action = !event ? start : event.event==="damage" ?
        "The shot at site "+event.aim+" damages the sheet. The attempt ends here." :
        event.event==="miss" ? "The beam aims at site "+event.aim+". Silicon stays at "+event.from+"." :
        event.event==="unintended" ? "The beam aims at site "+event.aim+", but silicon moves from "+event.from+" to "+event.land+"." :
        "Silicon moves from "+event.from+" to "+event.land+". "+(filled===4 ?
          "All four rings are full." : event.land===22 ? "It is now one bond from site 5." : "The beam hit its mark.")
      return {
        title, body: action,
        extra: <Details rows={[["Sites filled",filled+" of 4"],["Total exposure",(event?.cost ?? 0)+" units"]]}/>,
        source:"Episode "+(id==="win"?5:4)+" · "+(option?"Dose-aware baseline":"Graph policy, fit 7103"),
      }
    }
    if (id==="y") return {
      title: n===3 ? <>Aim at 19.<br/><em>Land on 11.</em></> : n===7 ? <>Four atoms<br/><em>in place.</em></> : <>Building<br/><em>a silicon Y.</em></>,
      body: shots[n],
      extra: <Details rows={[["Sites filled",filled+" of 4"],["Total exposure",(event?.cost ?? 0)+" units"]]}/>,
      source:"Scenario 91 · Discrete model",
    }
    if (id==="reversal") return {
      title: <>Two hops,<br/><em>one pulse.</em></>, body:hops[n],
      extra: <Details rows={[["Beam","60 keV · 5 s"],["Silicon",path]]}/>,
      source:"Trimer · Episode 3 · Event order only",
    }
    if (id==="original") return {
      title: <>One bond<br/><em>over.</em></>,
      body: option ?
        "Moving the center to site 11 changes how the simulator samples starting positions. This sensitive site is now more likely to start occupied." :
        "With the Y centered at 12 and damage capped at 10%, even an ideal planner can complete at most 62.76% of builds on average in the discrete model.",
      extra: <Reading value={option?"69.44%":"41.40%"}>Chance that site 11 starts filled</Reading>,
      source: option ? "Shifted Y · Center at 11" : "Original Y · Center at 12",
    }
    return {
      title: id==="trimer" ? <>Trained on four.<br/><em>Tested on three.</em></> : <>Six atoms,<br/><em>one ring.</em></>,
      body: id==="trimer" ? "A graph network trained on 50 four-atom designs builds a trimer without retraining." :
        "The same network can build a six-atom ring. Both the ring and the trimer avoid the two sensitive sites.",
      extra: <Reading value={percent(c[id])}>Exact builds across 500 scenarios and five trained models</Reading>,
      source: "Fit 7103 · Episode 6 · "+filled+" of "+target.length+" sites filled · "+path+" · "+(event?.cost ?? 0)+" exposure units",
    }
  }

  if (id==="training") return {
    title: <>Learning where<br/><em>to aim.</em></>,
    body: "A graph network picks the atom, neighboring carbon and dose. The combined reward favors progress and completion and penalizes damage and exposure.",
    extra: <Reading value="50">training designs in AtomFab Gym, all different from C1</Reading>,
    source: "Masked Double DQN · 8,192 transitions per fit",
  }
  if (id==="score") return {
    title: <>Ten more builds<br/><em>out of 4,000.</em></>,
    body: "All four controllers faced the same starts and seeds. The small lead over the dose-aware baseline is inconclusive.",
    extra: <Reading value="+0.25">percentage points in completion, with a 95% interval from −0.80 to +1.28</Reading>,
  }
  if (id==="tradeoff") return {
    title: <>Less damage,<br/><em>more exposure.</em></>,
    body: "The graph policy damaged 99 fewer sheets than the baseline, but used 2.08 more exposure units per attempt. These units do not measure real beam time.",
    extra: <a className="pdf" href="../submission/AtomFab-Hackathon-Summary.pdf" target="_blank" rel="noopener">Read the two-page summary ↗</a>,
    source: "C1 · Accuracy is mean target occupancy. Units and shots are averages per attempt.",
  }
  if (id==="shifted") return {
    title: option ? <>The shifted Y<br/><em>meets both goals.</em></> : <>The original Y<br/><em>falls short.</em></>,
    body: "Our Y study aimed to complete at least 85% of builds while damaging fewer than 10% of sheets. Both placements used the same damage penalty.",
    extra: <Details rows={[["Completion",percent(option?c.y:c.original)],["Damage",percent(option?d.y:d.original)],["Mean exposure",option?"9.89 units":"14.56 units"]]}/>,
  }
  if (id==="transfer") return {
    title: <>New shapes,<br/><em>mixed results.</em></>,
    body:"The network learned to place four atoms. On two unfamiliar four-atom shapes, it trails a planner built for each target.",
    extra:<Reading value="68.72%">Mean completion on the two new shapes</Reading>,
  }
  if (id==="focus") return {
    title: <>Most hops follow<br/><em>the beam.</em></>,
    body: "The probe illuminates three carbon neighbors. At 60 keV, the model predicts 35.76 direct exchanges and 6.76 indirect ones per knock-on.",
    extra:<Reading value="5.3×">As many direct hops as both spillover paths combined</Reading>,
    source:"Single silicon atom · Fixed focus",
  }
  if (id==="dwell") return {
    title: <>How long is<br/><em>too long?</em></>,
    body: "At one second, multiple events are rare. At ten seconds, more than a quarter of pulses trigger at least two events.",
    extra:<Reading value={percent(data.multiple[n])}>Chance of multiple events in {n+1} {n?"seconds":"second"}</Reading>,
    source:"Single silicon atom · 60 keV · 35 pA",
  }
  if (id==="benchmark") return {
    title: <>More decisions,<br/><em>less beam time.</em></>,
    body: option===2 ? "The planner averages 43.88 decisions per attempt versus 23.50 for the baseline. Its shorter pulses cut total beam time." : "The physical planner accounts for repeated events and assembly order. It completes 940 builds against 852 for the baseline in 1,800 paired scenarios.",
    extra:<Reading value="+4.89">Percentage points in exact completion</Reading>,
  }
  if (id==="research") return {
    title: <>More selective,<br/><em>but slower.</em></>,
    body:"Valency MCP helped us find studies on electron beam control. At 55 keV, the model predicts 3.52 times as many exchanges per knock-on as at 60 keV.",
    extra:<Reading value="14.76×">Time per exchange at 55 versus 60 keV</Reading>,
  }
  return {
    title: <>Where simulation<br/><em>ends.</em></>,
    body:"An initial evaluation used different assumptions from training. I restored the training settings and repeated the physical comparison with fresh seeds and five unchanged checkpoints.",
    extra: <p className="limit">Microscope tests still need to measure interaction rates and feedback delays.</p>,
  }
}

export function Study({id,blocked,evidence}) {
  const [state,setState] = useState({})
  const update = patch => setState(old => ({...old, ...patch}))
  const option = state.option ?? Number(id==="shifted")
  const paired = id==="win" || id==="loss"
  const key = paired ? (option?"dose_aware":"policy")+(id==="win"?5:4) : id
  const max = id==="dwell" ? 9 : data[key]?.steps?.length ?? 0
  const n = state.n ?? (id==="y" ? 3 : paired ? 0 : max)
  const labels = state.labels ?? true
  const [playing,setPlaying] = useState(false)
  const model = data[key]?.steps || id==="original" ? snapshot(key,n,option) : null
  const view = narrative(id,n,option,model)
  const choose = i => {
    if (i===option) return
    if (paired) {
      setPlaying(false)
      update({option:i,n:0})
    } else update({option:i})
  }

  useEffect(()=>{
    if (blocked || n===max) setPlaying(false)
    if (!playing || blocked || n===max) return
    const handle = setTimeout(()=>update({n:n+1}),id==="dwell"?720:1800)
    const stop = ()=>{ if (document.hidden) {setPlaying(false)} }
    document.addEventListener("visibilitychange", stop)
    return ()=>{ clearTimeout(handle); document.removeEventListener("visibilitychange",stop) }
  },[n,playing,blocked,max,id])
  function play(){
    if (playing) { setPlaying(false); return }
    if (n===max) update({n:0})
    setPlaying(true)
  }
  function seek(step) {
    setPlaying(false)
    update({n:step})
  }
  return <>
    <article className={paired ? "paired" : id==="y" || id==="reversal" ? "narrated" : undefined}>
      <h1>{view.title}</h1>
      <div aria-live="polite" aria-atomic="true">
        <p className="intro">{view.body}</p>
        {view.extra}
      </div>
    </article>
    <figure>
      {model && <>
        {paired && <Select label="Controller" choices={["Graph policy", "Dose-aware"]} option={option} onChange={choose}/>}
        <Lattice key={key} {...{id,n,option,model,labels}}/>
        <Legend labels={labels} toggle={()=>update({labels:!labels})} targetOnly={id==="original"}/>
      </>}
      {id==="score" && <div className="chart rates">
        <h2>Exact builds</h2>
        <div className="rates-list">{c1.results.map(([name,count],i)=>
          <div className={i===0?"emphasis":""} key={name}>
            <div className="rate-label">{i===0?"Graph policy":name}<b>{Number(count).toLocaleString("en-US")}</b></div>
            <div className="track"><div style={{width:100*count/4000+"%"}}/></div>
          </div>)}</div>
        <p>All four sites filled · 200 distinct starts · Fit 7103</p>
      </div>}
      {id==="tradeoff" && <table className="placement results">
        <thead><tr>{["Controller","Builds","Accuracy","Damage","Units","Shots"].map(k=><th key={k}>{k}</th>)}</tr></thead>
        <tbody>{c1.results.map(row=><tr key={row[0]}>{row.map((v,i)=>i===0?<th scope="row" key={i}>{v}</th>:<td key={i}>{v}</td>)}</tr>)}</tbody>
      </table>}
      {id==="focus" && <Focus/>}
      {id==="dwell" && <DwellCurve n={n} seek={seek}/>}
      {id==="shifted" && <Outcomes {...{option,choose}}/>}
      {comparisons[id] && <Rates groups={comparisons[id]} {...{option,choose}}/>}
      {id==="validation" && <section className="archive"><h2>Check the evidence</h2>{evidence}
        <a className="pdf" href="../submission/AtomFab-Hackathon-Summary.pdf" target="_blank" rel="noopener">Read the research summary ↗</a></section>}
      {id==="original" && <Select label="Target placement" choices={["Original Y","Shifted Y"]} option={option} onChange={choose}/>}
      {max>0 && <Transport {...{n,max,play,seek,playing}} beam={id==="reversal"} curve={id==="dwell"}/>}
      {view.source && <figcaption>{view.source}</figcaption>}
    </figure>
  </>
}
