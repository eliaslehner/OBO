"""Build the two-page submission from the C1 scorecard and replay plates."""
from pathlib import Path
import tempfile
import json
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "web/c1.json").read_bytes())["results"]
rows = "".join("<tr>"+"".join(f"<td>{value}</td>" for value in row)+"</tr>" for row in rows)
header = '<header><b>OBO</b> MICROSCOPY HACKATHON 3 &nbsp; / &nbsp; 3.18 <span>Elias Lehner &nbsp; / &nbsp; TU Wien</span></header>'
html = """<!doctype html><html lang="en"><meta charset="UTF-8"><title>One Bond Over | Elias Lehner</title>
<style>
@page{size:A4;margin:0}
@font-face{font-family:Geist;src:url(web/fonts/geist-latin-wght-normal.woff2)}
@font-face{font-family:Instrument;src:url(web/fonts/instrument-serif-latin-400-normal.woff2)}
@font-face{font-family:Mono;src:url(web/fonts/ibm-plex-mono-latin-400-normal.woff2)}
*{box-sizing:border-box}
body{margin:0;color:#201f1d;background:#fcfbf7;font:14.25px/1.49 Geist,sans-serif}
section{padding:42px 54px 0;position:relative;width:210mm;height:296.8mm;break-after:page}
section:last-of-type{break-after:auto}
header,footer{display:flex;align-items:center;font:12px Mono;letter-spacing:.03em}
header{border-bottom:1px solid #d5d0c9;padding-bottom:13px}
header b{font:650 22px Geist;letter-spacing:-.06em;color:#994117;margin-right:22px}
header span,footer span{margin-left:auto}
footer{position:absolute;bottom:35px;left:54px;right:54px;padding-top:12px;border-top:1px solid #d5d0c9;font-size:11.5px}
h1,h2,p{margin:0}
h1,h2{font-family:Instrument;font-weight:400;letter-spacing:-.025em;line-height:1.04}
h1{font-size:66px;margin:16px 0 11px}
h2{font-size:32px;margin:16px 0 10px}
.lead{font-size:17px;line-height:1.38;letter-spacing:-.01em}
strong{font-weight:620;color:#913b14}
img{width:85%;margin:14px auto 8px;display:block}
small{display:block;color:#544f47;font-size:12.9px;line-height:1.44}
table{width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #ddd7ce;padding:6px 6px}
th{font-size:12px;font-weight:540;color:#524b40}
td:first-child,th:first-child{text-align:left;padding-left:0}
tbody tr:first-child{color:#8f3713;font-weight:600}
table+small{margin-top:9px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:26px}
.grid p{font-size:14.1px}
.note{border-top:1px solid #d5d0c9;padding-top:11px;margin-top:18px}
.second h1{font-size:55px}
</style><body>
<section>HEADER
<h1>One Bond Over</h1>
<p class="lead">Can a learned beam controller place four silicon atoms in a new arrangement on simulated graphene? On target C1, it completed <strong>3,541 of 4,000 builds</strong>. It damaged 99 fewer sheets than the dose-aware baseline, at a cost of 2.08 extra exposure units per attempt.</p>
<img src="assets/episode-5.svg" alt="Start, first graph aim and final states for episode 5">
<small><b>Episode 5.</b> The graph policy moves silicon from 21 to 22, then 2 to 1 and 22 to 5. The baseline fills site 1 first. Its next shot at 22 damages the sheet. Circles mark the four required sites in one periodic cell.</small>
<h2>One target, four controllers</h2>
<table><thead><tr><th>Controller</th><th>Exact builds</th><th>Accuracy</th><th>Damage</th><th>Exposure</th><th>Shots</th></tr></thead>
<tbody>ROWS</tbody></table>
<small>Graph = masked Double DQN, fit 7103. Each row covers the same 4,000 scenarios with 200 distinct starts. Accuracy is mean target occupancy. Exposure and shot counts are means over all attempts.</small>
<h2>How much does the difference mean?</h2>
<p>Both finished 3,312 builds. The graph policy alone finished 229, the baseline alone 219. The completion gap was +0.25 percentage points (paired 95% bootstrap interval, -0.80 to +1.28). The damage gap was clearer at -2.48 points (-3.48 to -1.48). The baseline used fewer shots and filled more target sites on average.</p>
<footer>Sources &nbsp; / &nbsp; evaluation/c1.csv &nbsp; + &nbsp; research/tables/paired.csv<span>01 / 02</span></footer>
</section>
<section class="second">HEADER
<h1>What the controller learned</h1>
<p class="lead">Each decision chooses a silicon atom, a neighboring carbon and one to three synthetic exposure units. The simulator can exchange the intended pair, move silicon elsewhere, leave it in place or damage the sheet.</p>
<div class="grid">
<div><h2>Training</h2><p>We collected 8,192 transitions per fit across 50 four-site targets using the hybrid AtomFab Gym environment. A network scores each legal move from 48 graph and budget features. Each fit used 2,048 Double DQN updates, batches of 256 and a target copy every 64 updates.</p></div>
<div><h2>Reward</h2><p>A build earns 1, each unit of progress earns 0.20, damage costs 1 and exposure costs 0.015 per unit. Across five fits and four validation targets, adding these terms to a success-only reward changed damage from 15.75% to 8.50% and completion from 75.20% to 76.75%.</p></div>
</div>
<img src="assets/episode-4.svg" alt="In episode 4 the graph policy fails and the baseline succeeds">
<small><b>Episode 4.</b> The first shot aims at 1 but moves silicon from 18 to 19. After recovering, the policy misses three times at site 3. A fourth attempt there damages the sheet. Dose-aware finishes in three shots.</small>
<div class="grid">
<div><h2>Fresh evaluation</h2><p>C1 requires sites 1, 3, 5 and 9. Each start is three exchanges away, with 18 shots and 32 units available. The evaluation seed was 7342332798894398940. Exposure here has no conversion to seconds.</p></div>
<div><h2>Limits</h2><p>Across five fits, C1 averaged 84.10% completion and C2 averaged 53.35%. Fit 7103 reached just 30.83% on C2. A planner tailored to C1 reached 93.03%. No microscope experiment was performed.</p></div>
</div>
<small class="note">Evidence in submission/fabrication.zip, research/tables/validation.csv and transfer.csv. Simulation by Gregory Lorenz’s AtomFab Gym 0.6.3. Literature via Valency MCP. Codex assisted with code, checks and writing. Film narration uses hexgrad/Kokoro-82M.</small>
<footer>One Bond Over &nbsp; / &nbsp; github.com/eliaslehner/OBO<span>02 / 02</span></footer>
</section></body></html>""".replace("HEADER",header).replace("ROWS",rows)

with tempfile.TemporaryDirectory() as work, sync_playwright() as pw:
    path = Path(work) / "summary.html"
    path.write_text(html.replace("<style>",f'<base href="{root.as_uri()}/"><style>'), encoding="utf-8")
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page()
    page.goto(path.as_uri())
    page.emulate_media(media="print")
    page.evaluate("document.fonts.ready")
    assert page.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)")
    gaps = page.locator("footer").evaluate_all(
        "fs=>fs.map(f=>f.getBoundingClientRect().top-f.previousElementSibling.getBoundingClientRect().bottom)")
    print("Gaps before footers (CSS pixels)",gaps)
    assert min(gaps)>8
    page.pdf(path=root / "submission/AtomFab-Hackathon-Summary.pdf", print_background=True, prefer_css_page_size=True)
    browser.close()
