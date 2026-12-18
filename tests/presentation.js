// With web/index.html already open in Chrome, pass this function to playwright-cli run-code.
async page => {
  const errors = []
  page.on("pageerror", error => errors.push(error.message))
  const check = (ok, message) => { if (!ok) throw new Error(message) }
  const click = selector => page.locator(selector).click({ timeout: 3500 })
  const press = key => page.keyboard.press(key)
  const slide = async id => {
    await page.locator('nav [aria-current][href="#'+id+'"]').waitFor({state:"attached",timeout:3000})
    check(await page.locator("main h1").count() === 1, "Missing or duplicate slide on "+id)
    check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Overflow on "+id)
    check(await page.locator('[rel=next]').evaluate(el => {
      const r = el.getBoundingClientRect()
      return r.bottom <= innerHeight+1 && el.contains(document.elementFromPoint(r.x+r.width/2,r.y+r.height/2))
    }), "Forward link obscured on "+id)
  }
  await page.goto(page.url().split("#")[0]+"#overview")
  await page.reload()
  const slides = ["overview","win","loss","training","score","tradeoff"]
  for (const [width,height] of [[1280,720],[390,844],[320,568],[844,390]]) {
    await page.setViewportSize({width,height})
    await page.evaluate(() => document.fonts.ready)
    for (const id of slides) {
      await slide(id)
      await click("[rel=next]")
    }
    await slide("overview")
  }

  await page.setViewportSize({width:390,height:844})
  await click(".mobile-menu")
  await click('.mobile-links [href="#training"]')
  await slide("training")
  await click(".select button:last-child")
  check((await page.locator(".rates-list").innerText()).includes("76.75%"),"Wrong validation metric")
  await click(".prev")
  await slide("loss")
  await page.goBack()
  await slide("training")
  await page.goForward()
  await slide("loss")
  await press("ArrowLeft")
  for (const [id, steps, totals] of [["win",[3,2],[6,4]],["loss",[7,3],[9,6]]]) {
    await slide(id)
    for (let i=0; i<2; i++) {
      if (i) await click(".select button:last-child")
      check(await page.locator("output").innerText()==="Start", "Stale replay "+id)
      const slider = page.getByRole("slider")
      await slider.press("ArrowRight")
      check(await page.locator("output").innerText()==="Shot 1","Slider escaped replay")
      await click('[aria-label="Previous step"]')
      for (let shot=1; shot<=steps[i]; shot++) await click('[aria-label="Next step"]')
      check(await page.locator("output").innerText()==="Shot "+steps[i],"Wrong step count")
      check(await page.locator("dd").last().innerText()===totals[i]+" units","Wrong dose")
      await click("#play")
      await click(".files")
      await press("ArrowRight")
      await press("Escape")
      check(await page.locator("#play").getAttribute("aria-label")==="Play","Replay did not pause")
      await slide(id)
    }
    await click(".next")
  }
  await slide("training")
  await press("End")
  await slide("tradeoff")
  await press("Enter")
  await slide("overview")
  await click(".watch")
  await page.waitForFunction(() => {
    const v=document.querySelector("video")
    return v && v.duration===120 && v.currentTime>0 && v.textTracks[0]?.cues?.length===37
  }, null, {timeout:6000})
  const film = page.locator("video")
  await film.evaluate(v => v.pause())
  for (const [seconds, text] of [[43, "episode four"], [89, "3,541 builds"], [116, "lower risk of damage"]]) {
    await film.evaluate((v, time) => { v.currentTime = time }, seconds)
    await page.waitForFunction(expected => {
      const v = document.querySelector("video")
      return !v.seeking && v.textTracks[0].activeCues?.[0]?.text.includes(expected)
    }, text, { timeout: 3500 })
  }
  await press("Escape")
  check(!await page.locator("video").count(),"Video still mounted")
  await press("c")
  check(await page.locator(".resources a").count()===7,"Missing project files")
  await click('.study-links [href="#y"]')
  for (const id of ["y","original","shifted","trimer","ring","transfer","reversal","focus","dwell","benchmark","research","validation"]) {
    await slide(id)
    await click(".next")
  }
  await slide("overview")
  check(!errors.length,errors.join("\n"))
  return "Six slides, four viewports, history, keyboard, all four replays, captions and supplemental navigation passed."
}
