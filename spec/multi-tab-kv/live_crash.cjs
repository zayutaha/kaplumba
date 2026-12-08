// Live: a tab whose browser is SIGKILLed (no pagehide, no release beacon) loses its
// protection after the 30 s grace. Usage as live_tabs.cjs.
const { chromium } = require(process.env.PW || "playwright-core");
const URL = process.env.STUDIO || "http://127.0.0.1:18821/";
const BACKEND = process.env.BACKEND || "http://127.0.0.1:9321";
const purges = async () => (await (await fetch(BACKEND + "/status")).json()).cache.purge;

(async () => {
  const launch = () => chromium.launch({ headless: true, executablePath: process.env.CHROME });
  const settings = () => localStorage.setItem("studio.settings", JSON.stringify({ effort: "low", search: false, tools: false, quickAnswer: false, vals: { max_tokens: 96 } }));
  async function tab(browser) {
    const ctx = await browser.newContext();
    await ctx.addInitScript(settings);
    const page = await ctx.newPage();
    await page.goto(URL);
    await page.waitForFunction(() => typeof ready !== "undefined" && ready && model && kvLeaseOn(), null, { timeout: 120000 });
    return page;
  }
  async function say(page, text) {
    await page.evaluate((t) => { input.value = t; input.dispatchEvent(new Event("input")); }, text);
    await page.evaluate(() => send());
    await page.waitForFunction(() => !busy && !sending, null, { timeout: 600000 });
    await page.waitForTimeout(1500);
  }
  const keeper = await launch();
  const server = await chromium.launchServer({ headless: true, executablePath: process.env.CHROME });
  const doomed = await chromium.connect(server.wsEndpoint());
  const A = await tab(keeper), D = await tab(doomed);
  await say(A, "Keeper tab: name a river. One line.");
  await say(D, "Doomed tab: name a mountain. One line.");
  await new Promise((r) => setTimeout(r, 5000));
  const before = await purges();
  const killedAt = Date.now();
  server.process().kill("SIGKILL");
  let after = before;
  while (Date.now() - killedAt < 90000) {
    await new Promise((r) => setTimeout(r, 500));
    after = await purges();
    if (after.purges > before.purges) break;
  }
  const ms = Date.now() - killedAt;
  const ok = after.purges > before.purges && after.erased_blocks > 0 && ms >= 25000 && ms <= 50000;
  console.log(ok ? "PASS" : "FAIL", JSON.stringify({ freed_after_ms: ms, before: before.purges, after }));
  await keeper.close();
  process.exit(ok ? 0 : 1);
})().catch((e) => { console.error(e); process.exit(2); });
