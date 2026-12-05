// Render check (test helper): replay a saved model answer through the page (mocked stream) and screenshot it.
//   NODE_PATH=<selenium node_modules> STUDIO_URL=http://127.0.0.1:18823 ANSWER=<file> node render-browser.cjs
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const { Builder, Key } = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");
(async () => {
  const answer = fs.readFileSync(process.env.ANSWER, "utf8");
  const driver = await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().addArguments("-headless", "--width=1100", "--height=1400").setBinary("/Applications/Firefox.app/Contents/MacOS/firefox"))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js = (fn, ...a) => driver.executeScript(fn, ...a);
  try {
    await driver.get(process.env.STUDIO_URL || "http://127.0.0.1:18823");
    await driver.wait(() => js(() => !document.querySelector("#bootCover")), 150000);
    await js((text) => {
      const orig = window.fetch;
      window.fetch = (url, o) => {
        if (url === "/v1/chat/completions" && JSON.parse(o.body).stream && !JSON.parse(o.body)._splash_prefill_only) {
          const enc = new TextEncoder();
          const body = new ReadableStream({ start(c) { c.enqueue(enc.encode("data: " + JSON.stringify({ choices: [{ delta: { content: text } }] }) + "\n\ndata: [DONE]\n\n")); c.close(); } });
          return Promise.resolve(new Response(body, { headers: { "Content-Type": "text/event-stream" } }));
        }
        return orig(url, o);
      };
    }, answer);
    await driver.findElement({ css: "textarea" }).sendKeys("Solutions chapter answer key", Key.ENTER);
    await driver.wait(() => js(() => document.querySelectorAll(".katex").length > 3), 15000);
    await driver.sleep(800);
    const r = await js(() => ({ promoted: document.querySelectorAll(".mi.md").length, promotedDisplay: document.querySelectorAll(".mi.md .katex-display").length,
      inlineLeft: [...document.querySelectorAll(".mi:not(.md)")].map((e) => e.dataset.tex).filter((t) => /=/.test(t)).length,
      rawStars: /\*\*/.test(document.querySelector(".msg:last-child, .ai:last-child")?.innerText || "") }));
    console.log(r);
    assert.ok(r.promoted > 0 && r.promoted === r.promotedDisplay, "inline equations rendered as display");
    assert.equal(r.inlineLeft, 0);
    fs.writeFileSync(path.join(__dirname, "results/c35-render.png"), await driver.takeScreenshot(), "base64");
    console.log("RENDER OK");
  } finally { await driver.quit(); }
})().catch((e) => { console.error(e); process.exit(1); });
