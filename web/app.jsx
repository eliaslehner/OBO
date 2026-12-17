import { useState, useRef, useEffect, useLayoutEffect } from "react"
import { createRoot } from "react-dom/client"
import { ArrowLeft, ArrowRight, ArrowUpRight, Play, Maximize, Minimize, X, Menu,
  FileText, Film, Box } from "lucide-react"
import { Button, Dialog, DialogContent, DialogTitle, DialogDescription, DialogClose } from "./ui"
import { Study, Legend } from "./studies"
import captions from "../submission/AtomFab-Overview.srt"

const talk = [
  ["overview", "Overview"], ["win", "Episode 5"], ["loss", "Episode 4"],
  ["training", "Training"], ["score", "Results"], ["tradeoff", "Trade-off"],
]
// Keep the original deep links accessible outside the six-slide talk.
const studies = [
  ["Placement", ["y", "Indirect shot"], ["original", "Target shift"], ["shifted", "Outcomes"]],
  ["Transfer", ["trimer", "Trimer"], ["ring", "Ring"], ["transfer", "New shapes"]],
  ["Beam timing", ["reversal", "Two hops"], ["focus", "Beam focus"], ["dwell", "Duration"], ["benchmark", "Planner"]],
  ["Evidence", ["research", "Energy"], ["validation", "Validation"]],
]
const supplement = studies.flatMap(([, ...items]) => items)
const routes = [...talk, ...supplement]
const currentRoute = () => routes.find(([id]) => "#" + id === location.hash) ?? talk[0]
const movie = "../submission/AtomFab-Overview.mp4"
const srt = "../submission/AtomFab-Overview.srt"
const resources = [
  ["Film (1:49)", movie, Film],
  ["Two-page summary", "../submission/AtomFab-Hackathon-Summary.pdf", FileText],
  ["English captions", srt, FileText],
  ["Policy and C1 replay", "../submission/fabrication.zip", Box],
  ["Demo notebook", "../submission/OBO.ipynb", FileText],
  ["C1 measurements", "../evaluation/c1.csv", FileText],
  ["Evidence guide", "../evaluation/README.md", FileText],
]
const subtitles = "data:text/vtt;charset=utf-8," + encodeURIComponent("WEBVTT\n\n" +
  captions.trim().replace(/(\d\d:\d\d:\d\d),(\d{3})/g, "$1.$2"))

function Resources({subset = resources}) {
  return <div className="resources">{subset.map(([label, path, Icon]) =>
    <a key={path} href={path} download={/srt|zip|ipynb|csv/.test(path) ? true : undefined} target="_blank" rel="noopener">
      <Icon/><span>{label}</span><small>{path.split(".").pop().toUpperCase()}</small><ArrowUpRight/>
    </a>)}</div>
}

function Cover({watch}) {
  return <section className="cover" aria-labelledby="headline">
    <div className="cover-art"><img fetchPriority="high" src="graphene.webp" alt="Four copper-colored silicon atoms in a carbon lattice"/></div>
    <div className="cover-copy">
      <p className="eyebrow">Microscopy Hackathon 3 · Challenge 3.18</p>
      <h1 id="headline">One Bond<br/><em>Over</em></h1>
      <p className="intro">Can a learned beam controller place four silicon atoms in simulated graphene? We tested it on a target it had never seen.</p>
      <div className="actions">
        <a className="cta" href="#win" rel="next">Replay C1 <ArrowRight/></a>
        <Button variant="ghost" className="watch" onClick={watch}><span><Play fill="currentColor"/></span>Watch film <small>1:49</small></Button>
      </div>
    </div>
  </section>
}

function FilmPlayer() {
  return <><video src={movie} controls autoPlay playsInline>
    <track kind="captions" label="English" srcLang="en" src={subtitles} default/>
  </video>
    <details className="transcript">
      <summary>English transcript</summary>
      {captions.trim().split(/\r?\n\r?\n/).map((cue,i) => {
        const [,time,...lines] = cue.split(/\r?\n/)
        return <p key={i}><time>{time.slice(3,8)}</time>{lines.join(" ")}</p>
      })}
    </details>
    <p className="credit">Narration by hexgrad/Kokoro-82M · <a href={srt} download>English captions</a> · <a href={movie} download>Download film</a></p>
  </>
}

function fullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
  else if (document.fullscreenEnabled) document.documentElement.requestFullscreen().catch(() => {})
}

function App() {
  const [route, setRoute] = useState(currentRoute)
  const [panel, setPanel] = useState(null)
  const [full, setFull] = useState(false)
  const focusReturn = useRef(null)
  const [id, title] = route
  const home = route === talk[0]
  const extra = supplement.includes(route)
  const pages = extra ? supplement : talk
  const index = pages.indexOf(route)
  const previous = pages[index - 1] ?? talk.at(-1)
  const next = pages[index + 1] ?? talk[0]
  const group = studies.find(([, ...links]) => links.includes(route))

  function show(view) {
    focusReturn.current = document.activeElement
    setPanel(view)
  }

  useEffect(() => {
    const changed = () => setFull(!!document.fullscreenElement)
    const sync = () => { setPanel(null); setRoute(currentRoute()) }
    window.addEventListener("hashchange", sync)
    document.addEventListener("fullscreenchange", changed)
    return () => {
      window.removeEventListener("hashchange", sync)
      document.removeEventListener("fullscreenchange", changed)
    }
  }, [])

  useEffect(() => {
    function key(e) {
      if (e.altKey || e.ctrlKey || e.metaKey || panel || e.defaultPrevented ||
          e.target.closest('video,input,textarea,select,[role=slider],[contenteditable]')) return
      const k = e.key.toLowerCase()
      const control = e.target.closest("button,a,summary")
      if (k === "f") fullscreen()
      else if (k === "c") show("files")
      else if (k === "home") location.hash = pages[0][0]
      else if (k === "end") location.hash = pages.at(-1)[0]
      else if (k === "arrowleft" || k === "pageup") {
        if (!home) location.hash = previous[0]
      } else if (k === "arrowright" || k === "pagedown" || (k === "enter" && !control)) {
        location.hash = next[0]
      } else if (k === " " && !control) {
        const play = document.getElementById("play")
        if (play) play.click()
        else location.hash = next[0]
      } else return
      e.preventDefault()
    }
    window.addEventListener("keydown", key)
    return () => window.removeEventListener("keydown", key)
  }, [route, panel])

  useLayoutEffect(() => {
    document.title = "One Bond Over · " + (home ? "Silicon placement in graphene" : title)
    window.scrollTo(0,0)
    // A previous slide's focused link must not hijack Enter on the new slide.
    document.querySelector("main").focus({preventScroll:true})
  }, [route])

  function menu(items) {
    return items.map(([key,label]) =>
      <a key={key} href={"#" + key} aria-current={key === id ? "page" : undefined}
        onClick={() => setPanel(null)}>{label}</a>)
  }
  function advance(e) {
    if (e.target.closest("button,a,figure,nav,[data-control],video,input") ||
      window.getSelection()?.toString() || e.detail > 1 || panel) return
    location.hash = next[0]
  }

  return <div id="site" className={home ? "home" : "chapter"}>
    <header>
      <a href="#overview" className="identity">One Bond Over</a>
      <nav aria-label="Presentation">{menu(talk)}</nav>
      <div className="head-tools">
        <Button className="files" variant="outline" aria-haspopup="dialog" onClick={()=>show("files")}>Project files <ArrowUpRight/></Button>
        <Button className="mobile-menu" size="icon" aria-label="Open menu" onClick={()=>show("menu")}><Menu/></Button>
      </div>
    </header>
    <main onClick={advance} aria-label={title} tabIndex={-1} key={id}>
      {home ? <Cover watch={()=>show("film")}/> : <div className="slide">
        {extra ? <nav className="topics" aria-label={group[0]}>{menu(group.slice(1))}</nav>
          : <p className="eyebrow">{title} · {id==="training" ? "Validation" : "Target C1"}</p>}
        <Study id={id} blocked={!!panel} evidence={<Resources subset={resources.slice(3)}/>}/>
      </div>}
    </main>
    <footer>
      {home ? <>
        <span className="byline">Elias Lehner <span/> TU Wien</span>
        <span className="byline">Y model</span><Legend simple/>
      </> : <>
        <a className="prev" href={"#" + previous[0]} rel="prev"><ArrowLeft/>{previous[1]}</a>
        <span className="provenance" aria-live="polite">{extra ? "Supplement" : "Slide"} {index+1} / {pages.length}</span>
        <a className="next" href={"#" + next[0]} rel="next">{next[1]}<ArrowRight/></a>
      </>}
      {document.fullscreenEnabled && <Button className="fullscreen" size="icon" onClick={fullscreen}
        title={full ? "Exit full screen (F)" : "Full screen (F)"} aria-label={full ? "Exit full screen" : "Full screen"}>
        {full ? <Minimize/> : <Maximize/>}
      </Button>}
    </footer>
    <Dialog open={!!panel} onOpenChange={open => {if (!open) setPanel(null)}}>
      <DialogContent className={panel} onCloseAutoFocus={e => {
        e.preventDefault()
        if (currentRoute() === route) focusReturn.current?.focus({preventScroll:true})
      }}>
        <div className="modal-title">
          <DialogTitle>{panel === "film" ? "One Bond Over" : panel === "files" ? "Project files" : "Presentation"}</DialogTitle>
          <DialogClose aria-label="Close dialog"><X/></DialogClose>
        </div>
        <DialogDescription>{panel === "film" ? "Silicon placement in simulated graphene" : "Elias Lehner · TU Wien · Microscopy Hackathon 3"}</DialogDescription>
        {panel === "film" ? <FilmPlayer/> : panel === "menu" ? <nav className="mobile-links">{menu(talk)}</nav> :
          <><Resources/>
            <p className="credit">Supplementary studies</p>
            <nav className="study-links" aria-label="Supplementary studies">{menu(studies.map(([name, [key]])=>[key,name]))}</nav>
            <p className="credit">Simulation by AtomFab Gym · Literature via Valency MCP · Codex assistance · Kokoro-82M narration</p>
            <p className="tip">Use ← and → to browse or F for full screen. Open report.html in the extracted ZIP for all four controllers.</p>
          </>}
      </DialogContent>
    </Dialog>
  </div>
}

if (window.ATOMFAB) createRoot(document.getElementById("root")).render(<App/>)
