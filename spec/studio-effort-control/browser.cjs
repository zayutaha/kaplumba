// Browser check for spec/studio-effort-control (test helper). Headless Firefox against a Studio gateway.
//   NODE_PATH=/tmp/studio-model-picker-selenium/node_modules STUDIO_URL=http://127.0.0.1:18823 node browser.cjs
// Sends no chat message: request bodies are built with the page's own requestBody().
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { Builder, Key } = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");

const base = process.env.STUDIO_URL || "http://127.0.0.1:18823";
const shots = path.join(__dirname, "results");
async function main() {
  fs.mkdirSync(shots, { recursive: true });
  const driver = await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().addArguments("-headless", "--width=1100", "--height=760")
      .setBinary("/Applications/Firefox.app/Contents/MacOS/firefox"))
    .setFirefoxService(new firefox.ServiceBuilder("/opt/homebrew/bin/geckodriver")).build();
  const js = (fn, ...a) => driver.executeScript(fn, ...a);
  const shot = async (name) => fs.writeFileSync(path.join(shots, name), await driver.takeScreenshot(), "base64");
  // Page globals (S, requestBody…) are script-scope consts: evaluate inside the page via a script tag.
  const page = (expr) => js((code) => { const t = document.createElement("script"); t.textContent = "window.__t = JSON.stringify((() => (" + code + "))());"; document.head.append(t); t.remove(); return JSON.parse(window.__t); }, expr);
  const body = () => page("(() => { const b = requestBody(toolSchemas(), { msgs: [] }, \"hi\"); return { k: b.chat_template_kwargs, e: b.reasoning_effort }; })()");
  const effortIs = (id) => async () => (await page("S.effort")) === id;
  try {
    await driver.get(base);
    await driver.wait(() => js(() => document.querySelector("#dot")?.classList.contains("ok")), 30000);
    await driver.wait(() => js(() => !document.querySelector("#effortPill").hidden), 10000);
    const start = await js(() => ({ label: document.querySelector("#effortPillName").textContent,
      model: !document.querySelector("#modelBtn").hidden, chev: !!document.querySelector("#effortPill svg.chev") }));
    console.log("start", start);
    assert.ok(start.model, "model button visible next to the effort pill");
    assert.ok(start.chev, "pill has a chevron");
    await shot("composer.png");

    await driver.findElement({ css: "#effortPill" }).click();
    const pop = await js(() => ({ open: !!document.querySelector(".pop.ep"), dots: document.querySelectorAll(".pop.ep .ep-dot").length,
      name: document.querySelector("#epName")?.textContent, note: !!document.querySelector(".pop.ep .ep-note"), model: !!document.querySelector("#epModel") }));
    console.log("popover", pop);
    assert.ok(pop.open); assert.equal(pop.dots, 6); assert.equal(pop.name, start.label);
    assert.ok(!pop.note, "no re-read note"); assert.ok(!pop.model, "no model picker inside the popover");
    await shot("popover.png");

    const sl = await driver.findElement({ css: "#epSl" });
    await sl.sendKeys(Key.HOME);
    await driver.wait(effortIs("instant"), 3000);
    const inst = await js(() => ({ pill: document.querySelector("#effortPillName").textContent, name: document.querySelector("#epName").textContent, set: document.querySelector("#effortSl").value }));
    console.log("instant", inst, await body());
    assert.equal(inst.pill, "Instant"); assert.equal(inst.name, "Instant"); assert.equal(inst.set, "0");
    assert.deepEqual(await body(), { k: { enable_thinking: false }, e: "none" });
    await shot("popover-instant.png");

    await sl.sendKeys(Key.ARROW_RIGHT, Key.ARROW_RIGHT, Key.ARROW_RIGHT);
    await driver.wait(effortIs("medium"), 3000);
    console.log("medium", await body());
    assert.deepEqual(await body(), { k: { enable_thinking: true }, e: "medium" });
    await shot("popover-medium.png");

    await sl.sendKeys(Key.END);
    await driver.wait(effortIs("max"), 3000);
    assert.deepEqual(await body(), { k: { enable_thinking: true }, e: "max" });

    await sl.sendKeys(Key.ESCAPE);
    await driver.wait(() => js(() => !document.querySelector(".pop.ep")), 3000);
    await driver.findElement({ css: "#modelBtn" }).click();
    const picker = await js(() => !!document.querySelector(".pop") && !document.querySelector(".pop.ep"));
    console.log("model picker opens from its own button:", picker);
    assert.ok(picker);
    await shot("model-picker.png");
    // R7: thinking streams visibly even when S.think is false (mocked SSE; no model request)
    await driver.findElement({ css: "body" }).sendKeys(Key.ESCAPE);
    await page("(() => { S.think = false; return 1; })()");
    await js(() => {
      const orig = window.fetch;
      window.fetch = (url, o) => {
        if (url === "/v1/chat/completions" && JSON.parse(o.body).stream) {
          const enc = new TextEncoder(), ev = (d) => enc.encode("data: " + JSON.stringify(d) + "\n\n");
          const body = new ReadableStream({ async start(c) {
            c.enqueue(ev({ choices: [{ delta: { reasoning_content: "Let me think about tides. " } }] }));
            await new Promise((r) => setTimeout(r, 1500));
            c.enqueue(ev({ choices: [{ delta: { content: "Tides come from the Moon." } }] }));
            c.enqueue(enc.encode("data: [DONE]\n\n")); c.close();
          } });
          return Promise.resolve(new Response(body, { headers: { "Content-Type": "text/event-stream" } }));
        }
        return orig(url, o);
      };
    });
    const input = await driver.findElement({ css: "textarea" });
    await input.sendKeys("Explain tides", Key.ENTER);
    await driver.wait(() => js(() => [...document.querySelectorAll(".live")].some((n) => n.textContent.includes("Let me think about tides"))), 8000);
    const mid = await js(() => ({ live: [...document.querySelectorAll(".live")].map((n) => n.textContent.slice(0, 60)), placeholder: [...document.querySelectorAll(".dots")].map((d) => d.textContent) }));
    console.log("while thinking:", mid);
    assert.ok(!mid.placeholder.some((t) => /Thinking|Preparing/.test(t)), "no placeholder while thinking streams");
    await shot("thinking-visible.png");
    await driver.wait(() => js(() => document.body.innerText.includes("Tides come from the Moon")), 8000);
    const done = await js(() => document.body.textContent.includes("Let me think about tides"));
    assert.ok(done, "thinking kept (collapsible) after the answer");
    console.log("BROWSER OK");
  } finally {
    await driver.quit();
  }
}
main().catch((e) => { console.error(e); process.exit(1); });
