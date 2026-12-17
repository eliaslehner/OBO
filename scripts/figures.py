"""Static C1 artwork. Regenerate web/c1.json with scripts/c1.py first."""
import json
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
PAPER, HOT, QUIET = "#faf5eb", "#ff9a5d", "#c5c1bd"
samples = json.loads((ROOT / "web/c1.json").read_bytes())


def svg(name, title, height, parts, width=1200):
    body = "\n".join(parts)
    path = ASSETS / (name + ".svg")
    path.write_text(f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">
<title>{title}</title>
<rect width="{width}" height="{height}" rx="14" fill="#101011"/>
{body}
</svg>
""", encoding="utf-8", newline="\n")


def text(x,y,s,size=21,fill=PAPER,center=False,mono=False):
    family = "monospace" if mono else "Arial, sans-serif"
    anchor = "middle" if center else "start"
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{fill}" font-family="{family}" font-size="{size}">{s}</text>'


def serif(x,y,s,size,fill=PAPER):
    font = TTFont(ROOT / "web/fonts/instrument-serif-latin-400-normal.woff2")
    scale = size / font["head"].unitsPerEm
    glyphs = font.getGlyphSet()
    pen = SVGPathPen(glyphs)
    from fontTools.pens.transformPen import TransformPen
    offset = 0
    for char in s:
        glyph = glyphs[font.getBestCmap()[ord(char)]]
        glyph.draw(TransformPen(pen,(1,0,0,1,offset,0)))
        offset += glyph.width
    return f'<path transform="translate({x} {y}) scale({scale} -{scale})" fill="{fill}" d="{pen.getCommands()}"/>'


def wordmark():
    yield '<g fill="none" stroke="#f6f3eb" stroke-width="8">'
    yield '<circle cx="87" cy="82" r="37"/><circle cx="247" cy="82" r="37"/>'
    yield '<path d="M145 82v-37h25a18.5 18.5 0 0 1 0 37h-25v37h27a18.5 18.5 0 0 0 0-37h-2"/>'
    yield '</g><circle cx="247" cy="82" r="13" fill="#ff9a5d"/>'
    yield serif(345,108,"One Bond Over",78)
    yield text(860,76,"MICROSCOPY HACKATHON 3",21,HOT,mono=True)
    yield text(860,108,"Challenge 3.18   /   TU Wien",19,QUIET)


def board(cx,sites,aim):
    cell = samples["cell"]
    target = cell["target"]
    pts = [(round(cx+(x-3.795)*43,2),round(260-(y-4.38)*43,2)) for x,y in cell["xy"]]
    for a,b in cell["edges"]:
        x,y = pts[a]
        u,v = pts[b]
        yield f'<path d="M{x} {y}L{u} {v}" stroke="#58585a" stroke-width="5"/>'
    for i,(x,y) in enumerate(pts):
        yield f'<g transform="translate({x} {y})">'
        if i in target:
            yield f'<circle r="26" fill="#101011" stroke="{PAPER}" stroke-width="2.4"/>'
        if i==aim:
            yield f'<circle r="31" fill="none" stroke="{HOT}" stroke-width="3" stroke-dasharray="6.09 6.09"/>'
        active = i in sites or i in target or i==aim
        r = 21 if i in sites else 19 if active else 11
        paint = "si" if i in sites else "c"
        yield f'<circle r="{r}" fill="url(#{paint})"/>'
        if active:
            yield text(0,7,i,20,"#21140a" if i in sites else PAPER,True)
        yield '</g>'


def plate(n):
    yield """<defs>
<radialGradient id="si" cx=".35" cy=".2" r=".9"><stop stop-color="#ffe2c9"/><stop offset=".7" stop-color="#f8975b"/><stop offset="1" stop-color="#a44d28"/></radialGradient>
<radialGradient id="c" cx=".35" cy=".2" r=".9"><stop stop-color="#79797b"/><stop offset=".7" stop-color="#3d3d40"/><stop offset="1" stop-color="#242427"/></radialGradient>
</defs>"""
    examples = samples["examples"]
    graph, dose = (examples[f"{k}{n}"] for k in ("policy","dose_aware"))
    assert graph["start"]==dose["start"]
    yield text(200,58,f"C1   /   Episode {n}",28,HOT,True)
    yield text(600,58,"Graph Double DQN",28,PAPER,True)
    yield text(1000,58,"Dose-aware",28,PAPER,True)
    yield '<path d="M400 35V501 M800 35V501 M48 518H1152" stroke="#454546"/>'
    yield from board(200,graph["start"],graph["steps"][0]["aim"])
    yield text(200,475,"First aim at site "+str(graph["steps"][0]["aim"]),24,QUIET,True)
    for x,row in ((600,graph),(1000,dose)):
        sites = set(row["start"])
        for f in row["steps"]:
            if f["land"] is not None:
                sites.remove(f["from"])
                sites.add(f["land"])
        yield from board(x,sites,None)
        label = "Complete" if sites==set(samples["cell"]["target"]) else "Damage"
        assert (label=="Damage") == (f["event"]=="damage")
        yield text(x,475,f"{label} after {len(row['steps'])} shots",24,PAPER,True)
    yield '<circle cx="162" cy="559" r="13" fill="url(#si)"/><circle cx="482" cy="559" r="14" fill="none" stroke="#faf5eb" stroke-width="2"/><circle cx="840" cy="559" r="16" stroke="#ff9a5d" stroke-width="3" stroke-dasharray="5 5" fill="none"/>'
    yield text(190,567,"Silicon",23)
    yield text(509,567,"Target site",23)
    yield text(871,567,"First graph action",23)



def narrow():
    yield next(plate(5))  # gradient definitions
    rows = samples["examples"]
    yield text(200,49,"Episode 5",38,HOT,True)
    yield from board(200,rows["policy5"]["start"],22)
    yield text(410,172,"Shared start",34)
    yield text(410,245,"Orange: silicon",28,QUIET)
    yield text(410,298,"Rings: target",28,QUIET)
    yield text(410,351,"First aim: 22",28,HOT)
    yield '<path d="M48 457H752 M400 490V975" stroke="#525255"/>'
    yield '<g transform="translate(0 455)">'
    for x,name,desc in ((200,"policy","Graph policy"),(600,"dose_aware","Dose-aware")):
        row = rows[name+"5"]
        sites = set(row["start"])
        for f in row["steps"]:
            if f["land"] is not None:
                sites.remove(f["from"])
                sites.add(f["land"])
        yield text(x,57,desc,33,PAPER,True)
        yield from board(x,sites,None)
        label = "Complete" if sites==set(samples["cell"]["target"]) else "Damage"
        yield text(x,480,f"{label} in {len(row['steps'])} shots",28,QUIET,True)
    yield '</g>'


if __name__=="__main__":
    svg("episode-5-mobile","Episode 5. Graph policy finishes, dose-aware damages the sheet.",990,narrow(),800)
    svg("obo","One Bond Over",164,wordmark())
    for episode in (4,5):
        svg(f"episode-{episode}",f"Episode {episode}, initial state and two final states",598,plate(episode))
