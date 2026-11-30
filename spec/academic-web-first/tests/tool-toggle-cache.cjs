// Live browser regression. Uses the already running Studio and Inkling model.
// Run: NODE_PATH=<selenium node_modules> node spec/academic-web-first/tests/tool-toggle-cache.cjs
const assert = require("node:assert/strict");
const {Builder} = require("selenium-webdriver");
const firefox = require("selenium-webdriver/firefox");

const base = process.env.STUDIO_URL || "http://127.0.0.1:18821";
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const pill = "#quickAnswerPill";

async function waitFor(check, label, timeoutMs = 60000) {
  const deadline = Date.now() + timeoutMs;
  do {
    const value = await check();
    if (value) return value;
    await sleep(150);
  } while (Date.now() < deadline);
  throw new Error(label);
}

async function main() {
  const driver = await new Builder().forBrowser("firefox")
    .setFirefoxOptions(new firefox.Options().addArguments("-headless").setBinary(
      process.env.FIREFOX_BINARY || "/Applications/Firefox.app/Contents/MacOS/firefox"))
    .setFirefoxService(new firefox.ServiceBuilder(process.env.GECKODRIVER || "/opt/homebrew/bin/geckodriver"))
    .build();
  const js = (fn, ...args) => driver.executeScript(fn, ...args);
  const calls = () => js(() => window.cacheProbe);
  const click = selector => js(sel => document.querySelector(sel).click(), selector);

  async function ask(text) {
    const before = (await calls()).length;
    await js(value => {
      const input = document.querySelector("#input");
      input.value = value;
      input.dispatchEvent(new Event("input"));
      document.querySelector("#send").click();
    }, text);
    const request = await waitFor(async () => {
      const entry = (await calls()).slice(before).find(call => call.stream);
      if (entry?.status >= 400) throw new Error(`Completion failed with HTTP ${entry.status}`);
      return entry?.usage ? entry : null;
    }, "No streaming completion usage");
    await waitFor(() => js(() => !document.querySelector(".msg.asst.busy")), "Reply did not finish");
    return request;
  }

  function assertReuse(earlier, later, label) {
    assert.ok(later.schemas === earlier.schemas, `${label}: tool framing changed`);
    assert.equal(later.effort, earlier.effort, `${label}: effort prefix changed`);
    const cached = later.usage.prompt_tokens_details?.cached_tokens;
    const prior = earlier.usage.prompt_tokens;
    assert.ok(prior >= 2000, `${label}: fixture was too small (${prior} tokens)`);
    assert.ok(cached >= prior - 192, `${label}: reused ${cached}/${prior}; prior context was reprocessed`);
    console.log(`${label}: reused ${cached}/${prior} prior prompt tokens`);
  }

  try {
    await driver.get(base + "/");
    await waitFor(() => js(sel => document.querySelector("#dot")?.classList.contains("ok")
      && !document.querySelector(sel)?.hidden, pill), "Inkling Studio not ready");
    await js(() => {
      window.cacheProbe = [];
      const originalFetch = window.fetch;
      window.fetch = async function (url, options) {
        // Keep the test deterministic and never send fixture text to a real search provider.
        if (url === "/studio/tool") {
          const {name} = JSON.parse(options.body);
          if (name === "web_search" || name === "read_page") {
            return new Response(JSON.stringify({ok:true,
              output:"Fixture source: https://example.com/fixture confirms that the test marker is blue.",
              sources:[{title:"Fixture source",url:"https://example.com/fixture"}]}),
              {headers:{"Content-Type":"application/json"}});
          }
          throw new Error(`Unexpected tool executed: ${name}`);
        }
        if (url !== "/v1/chat/completions") return originalFetch(url, options);
        const body = JSON.parse(options.body);
        const entry = {stream:body.stream, effort:body.reasoning_effort,
          mediaPrefix:JSON.stringify(body.messages.at(-1)?.content?.filter?.(part=>part.type!=="text")||[]),
          schemas:JSON.stringify(body.tools), budget:body.thinking_token_budget};
        window.cacheProbe.push(entry);
        const res = await originalFetch(url, options);
        entry.status = res.status;
        res.clone().text().then(text => {
          if (!body.stream) {
            entry.usage = JSON.parse(text).usage;
            return;
          }
          for (const line of text.split("\n")) {
            if (line.startsWith("data: {")) {
              const event = JSON.parse(line.slice(6));
              if (event.usage) entry.usage = event.usage;
            }
          }
        });
        return res;
      };
    });

    const ledger = Array.from({length:240}, (_, i) => `Row ${i + 1}: the fictional marker is blue.`).join("\n");
    const first = await ask(`Keep this synthetic ledger in context. Reply only "Ready".\n${ledger}`);
    const beforeQuick = (await calls()).length;
    await click(pill);
    await sleep(1000);
    assert.equal((await calls()).length, beforeQuick, "Quick answer toggle triggered a completion");
    const quick = await ask("What colour is the test marker? Keep the answer to one sentence.");
    assert.equal(quick.budget, 32, "Quick answer budget missing");
    assertReuse(first, quick, "Quick answer off → on");

    async function prepareImage(variant) {
      const from = (await calls()).length;
      await driver.executeAsyncScript((id, done) => {
      const page = document.createElement("canvas");
      page.width = 800; page.height = 1100;
      const context = page.getContext("2d");
      context.fillStyle = "white"; context.fillRect(0, 0, page.width, page.height);
      context.fillStyle = "black"; context.font = "19px serif";
      for (let i = 0; i < 36; ++i) context.fillText(`Fixture ${id} row ${i + 1}: marker is blue.`, 30, 30 * (i + 1));
      page.toBlob(async blob => {
        await addFiles([new File([blob], "cache-fixture.png", {type:"image/png"})]);
        done();
      });
      }, variant);
      await waitFor(() => js(() => !document.querySelector("#send").disabled), "Attachment never became ready");
      const request = (await calls()).slice(from).findLast(call => !call.stream && call.usage);
      assert.ok(request, "Missing attachment prefill usage");
      return request;
    }

    // Compare against an attachment sent without any setting change. Some Splash
    // runs keep text history hot but do not retain a state after the image span.
    const baselinePrep = await prepareImage("A");
    const baselineReply = await ask('Which colour is the marker? Keep the sourced answer to one sentence.');
    const baselineReplay = baselinePrep.usage.prompt_tokens - baselineReply.usage.prompt_tokens_details.cached_tokens;

    const prepared = await prepareImage("B");
    const beforeToggle = (await calls()).length;
    await click(pill);
    await click("#searchPill");
    await click("#toolsPill");
    await sleep(1500);
    assert.equal((await calls()).length, beforeToggle, "Toggle restarted attachment prefill");
    const followup = await ask('Reply only "Ready" after reviewing the attached image.');
    assert.ok(followup.budget == null, "Quick answer budget remained active");
    assert.ok(followup.schemas === prepared.schemas, "Attachment: tool framing changed");
    assert.equal(followup.effort, prepared.effort, "Attachment: effort prefix changed");
    assert.ok(prepared.mediaPrefix.length > 100, "No image captured in the prefill");
    assert.ok(prepared.mediaPrefix === followup.mediaPrefix, "Attachment pixels or order changed");
    const cached = followup.usage.prompt_tokens_details.cached_tokens;
    const replay = prepared.usage.prompt_tokens - cached;
    assert.ok(replay <= baselineReplay + 192,
      `Toggles added attachment replay: ${replay} tokens vs ${baselineReplay} with no toggle`);
    console.log(`Attachment reused ${cached}/${prepared.usage.prompt_tokens} prefilled tokens; replay ${replay} vs ${baselineReplay} with no toggle`);
  } finally {
    await driver.quit();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
