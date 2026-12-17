import { useState, useRef, useEffect, useLayoutEffect } from "react"
import { createRoot } from "react-dom/client"
import { ArrowLeft, ArrowRight, ArrowUpRight, Play, Maximize, Minimize, X, Menu,
  FileText, Film, Box } from "lucide-react"
import { Button, Dialog, DialogContent, DialogTitle, DialogDescription, DialogClose,
  Tabs, TabsList, TabsTrigger, TabsContent } from "./ui"
import { Study, Legend } from "./studies"
import captions from "./AtomFab-Overview.srt"

const chapters = [
  ["Overview", ["overview", "Overview"]],
  ["C1", ["win", "Episode 5"], ["loss", "Episode 4"], ["score", "Results"]],
  ["Placement", ["y", "Indirect shot"], ["original", "Target shift"], ["shifted", "Outcomes"]],
  ["Transfer", ["trimer", "Trimer"], ["ring", "Ring"], ["transfer", "New shapes"]],
  ["Beam timing", ["reversal", "Two hops"], ["focus", "Beam focus"], ["dwell", "Duration"], ["benchmark", "Planner"]],
  ["Evidence", ["research", "Energy"], ["validation", "Validation"]],
]
const topics = chapters.flatMap(([section, ...links]) => links.map(([id, title]) => ({section, id, title, links})))
const indexOf = hash => Math.max(0, topics.findIndex(t => t.id === hash.slice(1)))
const resources = [
  ["Two-minute film", "AtomFab-Overview.mp4", Film],
  ["Research summary", "AtomFab-Hackathon-Summary.pdf", FileText],
  ["English captions", "AtomFab-Overview.srt", FileText],
  ["Policy and C1 replay", "../submission/fabrication.zip", Box],
  ["Demo notebook", "../submission/OBO.ipynb", FileText],
  ["C1 measurements", "../evaluation/c1.csv", FileText],
  ["Evidence guide", "../evaluation/README.md", FileText],
]
const resultPath = document.documentElement.dataset.results
const movie = resultPath + "AtomFab-Overview.mp4"
const subtitles = "data:text/vtt;charset=utf-8," + encodeURIComponent("WEBVTT\n\n" +
  captions.trim().replace(/(\d\d:\d\d:\d\d),(\d{3})/g, "$1.$2"))

function Resources({subset = resources}) {
  return <div className="resources">{subset.map(([label, path, Icon]) =>
    <a key={path} href={resultPath + path} download={/srt|zip|ipynb|csv/.test(path) ? true : undefined} target="_blank" rel="noopener">
      <Icon/><span>{label}</span><small>{path.endsWith("html") ? "Full replay" : path.split(".").pop().toUpperCase()}</small><ArrowUpRight/>
    </a>)}</div>
}

function Cover({start, watch}) {
  return <section className="cover" aria-labelledby="headline">
    <div className="cover-art"><img fetchPriority="high" src="graphene.webp" alt="Model of four copper-colored silicon atoms forming a Y in a graphite-colored carbon lattice"/></div>
    <div className="cover-copy">
      <p className="eyebrow">Microscopy Hackathon 3 · Challenge 3.18</p>
      <h1 id="headline">One Bond<br/><em>Over</em></h1>
      <p className="intro">Can a graph policy place four silicon atoms on a new target? On C1 it succeeded in 3,541 of 4,000 attempts, with fewer damaged sheets and more exposure than the dose-aware baseline.</p>
      <div className="actions">
        <Button className="cta" onClick={start}>Replay C1 <ArrowRight/></Button>
        <Button variant="ghost" className="watch" onClick={watch}><span><Play fill="currentColor"/></span>Watch film <small>2:00</small></Button>
      </div>
    </div>
  </section>
}

function App() {
  const [page, setPage] = useState(() => indexOf(location.hash))
  const [direction, setDirection] = useState(1)
  const [panel, setPanel] = useState(null)
  const [full, setFull] = useState(false)
  const [notes, setNotes] = useState({})
  const focusReturn = useRef(null)
  const current = topics[page]
  const {id, section, links} = current
  const previous = topics[page - 1]
  const next = topics[page + 1]
  const home = page === 0

  function go(to) {
    if (!to || to === current) return
    location.hash = to.id
  }
  function show(view) {
    focusReturn.current = document.activeElement
    setPanel(view)
  }
  function fullscreen() {
    if (document.fullscreenElement) document.exitFullscreen()
    else if (document.fullscreenEnabled) document.documentElement.requestFullscreen().catch(() => {})
  }
  useEffect(() => {
    const changed = () => setFull(!!document.fullscreenElement)
    const route = () => {
      const index = indexOf(location.hash)
      setDirection(index > page ? 1 : -1)
      setPanel(null)
      setPage(index)
    }
    function key(e) {
      if (e.altKey || e.ctrlKey || e.metaKey || panel || e.defaultPrevented) return
      const k = e.key.toLowerCase(), target = e.target
      if (target.closest('video,input,textarea,select,[role=slider]')) return
      if (k === "f") fullscreen()
      else if (k === "c") show("files")
      else if (k === "home") go(topics[0])
      else if (k === "end") go(topics.at(-1))
      else if (k === "arrowleft" || k === "pageup") go(previous)
      else if (k === "arrowright" || k === "pagedown") go(next)
      else if (target.closest("button,a")) return
      else if (k === "enter") go(next)
      else if (k === " ") document.getElementById("play")?.click()
      else return
      e.preventDefault()
    }
    window.addEventListener("hashchange", route)
    window.addEventListener("keydown", key)
    document.addEventListener("fullscreenchange", changed)
    return () => {
      window.removeEventListener("hashchange", route)
      window.removeEventListener("keydown", key)
      document.removeEventListener("fullscreenchange", changed)
    }
  }, [page, panel])

  useLayoutEffect(() => {
    document.title = "One Bond Over · " + (home ? "Silicon placement in graphene" : section + " / " + current.title)
    window.scrollTo(0,0)
  }, [page])
  const menu = chapters.map(([name, [key]]) =>
    <a key={name} href={"#" + key} aria-current={section === name ? "location" : undefined}
      onClick={e => { setPanel(null); if (e.detail) e.currentTarget.blur() }}>{name}</a>)

  function advance(e) {
    if (e.target.closest("button, a, [role=slider], [data-slot=slider], [role=tablist], [data-control], video, label, input") ||
      window.getSelection()?.toString() || e.detail > 1 || panel) return
    go(next)
  }
  const adjacent = topic => topic?.section === section ? topic.title : topic?.section

  return <div id="site" className={home ? "home" : "chapter"} style={{"--dir": direction}}>
    <header>
      <a href="#overview" className="identity">One Bond Over</a>
      <nav aria-label="Studies">{menu}</nav>
      <div className="head-tools">
        <Button className="files" variant="outline" aria-haspopup="dialog" onClick={()=>show("files")}>Project files <ArrowUpRight/></Button>
        <Button className="mobile-menu" size="icon" aria-label="Open menu" onClick={()=>show("menu")}><Menu/></Button>
      </div>
    </header>
    <main onClick={advance} aria-label={section} key={section}>
      {home ? <Cover start={()=>go(next)} watch={()=>show("film")}/> :
        <Tabs value={id} onValueChange={value => go(topics.find(t => t.id === value))}>
          <TabsList aria-label={section + " topics"} loop={false}
            onKeyDownCapture={e => {
              // Keep native tab navigation within a chapter, then cross the chapter boundary.
              const edgeRight = e.key === "ArrowRight" && next?.section !== section
              const edgeLeft = e.key === "ArrowLeft" && previous?.section !== section
              if (!edgeRight && !edgeLeft && e.key !== "Enter") return
              e.preventDefault()
              e.stopPropagation()
              go(edgeLeft ? previous : next)
            }}>
            {links.map(([key,title]) => <TabsTrigger key={key} value={key}>{title}</TabsTrigger>)}
          </TabsList>
          {links.map(([key]) => <TabsContent key={key} value={key} tabIndex={-1}>
            {key === id && <Study id={id} state={notes[id] || {}} blocked={!!panel}
              update={patch => setNotes(old => ({...old, [id]: {...old[id], ...patch}}))}
              evidence={<Resources subset={resources.slice(3)}/>}/>}
          </TabsContent>)}
        </Tabs>}
    </main>
    <footer>
      {home ? <>
        <span className="byline">Elias Lehner <span/> TU Wien</span>
        <span className="byline">Y model</span><Legend simple/>
      </> : <>
        <a className="prev" href={"#" + previous.id} rel="prev"><ArrowLeft/>{adjacent(previous)}</a>
        <span className="provenance">{section === "Placement" ? "Experiment 6" : (section === "Transfer" || section === "C1") ? "Experiment 7" : "Experiment 8"}<span/> Simulation</span>
        <a className="next" href={"#" + (next || topics[0]).id} rel="next">{adjacent(next) || "Overview"}<ArrowRight/></a>
      </>}
      {document.fullscreenEnabled && <Button className="fullscreen" size="icon" onClick={fullscreen}
        title={full ? "Exit full screen (F)" : "Full screen (F)"} aria-label={full ? "Exit full screen" : "Full screen"}>
        {full ? <Minimize/> : <Maximize/>}
      </Button>}
    </footer>
    <Dialog open={!!panel} onOpenChange={open => {if (!open) setPanel(null)}}>
      <DialogContent className={panel} onCloseAutoFocus={e => {
        e.preventDefault()
        focusReturn.current?.focus({preventScroll:true})
      }}>
        <div className="modal-title">
          <DialogTitle>{panel === "film" ? "One Bond Over" : panel === "files" ? "Project files" : "Explore"}</DialogTitle>
          <DialogClose aria-label="Close dialog"><X/></DialogClose>
        </div>
        <DialogDescription>{panel === "film" ? "Silicon placement in simulated graphene" : "Elias Lehner · TU Wien · Microscopy Hackathon 3"}</DialogDescription>
        {panel === "film" ? <><video src={movie} controls autoPlay playsInline>
          <track kind="captions" label="English" srcLang="en" src={subtitles} default/>
        </video>
          <details className="transcript">
            <summary>English transcript</summary>
            {captions.trim().split(/\r?\n\r?\n/).map((cue,i) => {
              const [,time,...lines] = cue.split(/\r?\n/)
              return <p key={i}><time>{time.slice(3,8)}</time>{lines.join(" ")}</p>
            })}
          </details>
          <p className="credit">Narration by hexgrad/Kokoro-82M · <a href="./AtomFab-Overview.srt" download>English captions</a> · <a href={movie} download>Download film</a></p>
          </> : panel === "menu" ? <nav className="mobile-links">{menu}</nav> :
          <><Resources/><p className="credit">Simulation by AtomFab Gym · Literature via Valency MCP · Codex assistance · Kokoro-82M narration</p>
            <p className="tip">Use ← and → to browse or F for full screen. Open report.html in the extracted ZIP for all four controllers.</p>
          </>}
      </DialogContent>
    </Dialog>
  </div>
}

if (window.ATOMFAB) createRoot(document.getElementById("root")).render(<App/>)
