// Live acceptance for spec/multi-tab-kv: several Studio tabs in one isolated
// headless Chrome profile against the running Studio (default :18821).
// Usage: CHROME=<chrome binary> PW=<playwright-core dir> node live_tabs.cjs
const { chromium } = require(process.env.PW || "playwright-core");
const URL = process.env.STUDIO || "http://127.0.0.1:18821/";
const BACKEND = process.env.BACKEND || "http://127.0.0.1:9321";
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);

async function status() {
  const s = await (await fetch(BACKEND + "/status")).json();
  return { purge: s.cache.purge, pages_cache: s.kv.pages_cache, allocated: s.kv.allocated_bytes };
}

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME });
  const ctx = await browser.newContext();
  await ctx.addInitScript(() => {
    if (!localStorage.getItem("studio.settings"))
      localStorage.setItem("studio.settings", JSON.stringify({ effort: "low", search: false, tools: false, quickAnswer: false, vals: { max_tokens: 160 } }));
  });
  const usage = new Map();   // page name -> [{t0, t1, usage}]
  async function open(name) {
    const page = await ctx.newPage();
    page.on("pageerror", (e) => log(name, "PAGEERROR", e.message));
    usage.set(name, []);
    page.on("request", (r) => {
      if (r.url().endsWith("/v1/chat/completions") && !JSON.parse(r.postData() || "{}")._splash_prefill_only) r._t0 = Date.now();
    });
    page.on("requestfinished", async (r) => {
      if (!r._t0) return;
      const text = await (await r.response()).text().catch(() => "");
      const u = [...text.matchAll(/"usage":\s*(\{.*?\}\})/g)].map((m) => { try { return JSON.parse(m[1]); } catch (e) { return null; } }).filter(Boolean).at(-1);
      usage.get(name).push({ t0: r._t0, t1: Date.now(), usage: u });
    });
    await page.goto(URL);
    await page.waitForFunction(() => typeof ready !== "undefined" && ready && model, null, { timeout: 120000 });
    await page.waitForFunction(() => kvLeaseOn(), null, { timeout: 30000 });
    return page;
  }
  async function say(page, text) {
    await page.evaluate((t) => { input.value = t; input.dispatchEvent(new Event("input")); }, text);
    await page.evaluate(() => send());
    await page.waitForFunction(() => !busy && !sending, null, { timeout: 600000 });
    await page.waitForTimeout(800);   // let the post-reply keep report land
  }
  const last = (name) => usage.get(name).at(-1);
  const prompt = (name) => last(name).usage.prompt_tokens + last(name).usage.completion_tokens;
  const cached = (name) => last(name).usage.prompt_tokens_details.cached_tokens;
  const results = {};
  const check = (label, ok, detail) => { results[label] = { ok, ...detail }; log(ok ? "PASS" : "FAIL", label, JSON.stringify(detail)); };

  log("start", JSON.stringify(await status()));
  const A = await open("A"), B = await open("B");
  await say(A, "Tab A, turn 1: name a prime number above 50. One line.");
  await say(A, "Tab A, turn 2: and one above 100? One line.");
  await say(B, "Tab B, turn 1: name a color. One line.");
  await say(B, "Tab B, turn 2: and another one. One line.");
  await A.waitForTimeout(4000);

  // 1. A continues after B chatted: whole prompt reused.
  let before = prompt("A");
  await say(A, "Tab A, turn 3: one above 200? One line.");
  check("1 A reuses its chat after B chatted", cached("A") >= before - 64, { previous_total: before, cached: cached("A"), prompt: last("A").usage.prompt_tokens });

  // 2. B presses New chat; A's chat must survive the purge it causes.
  await B.evaluate(() => newChat());
  await A.waitForTimeout(6000);
  const s2 = await status();
  before = prompt("A");
  await say(A, "Tab A, turn 4: one above 300? One line.");
  check("2 B new chat purges, A survives", cached("A") >= before - 64 && s2.purge.purges > 0,
    { previous_total: before, cached: cached("A"), purge: s2.purge });

  // 3. A and B send at the same time: neither waits for the other.
  await say(B, "Tab B, new chat turn 1: name a fruit. One line.");
  const t = Date.now();
  await Promise.all([say(A, "Tab A, turn 5: count from 1 to 40, comma separated."), say(B, "Tab B, turn 2: count from 1 to 40, comma separated.")]);
  const a5 = last("A"), b2 = last("B");
  const overlap = Math.min(a5.t1, b2.t1) - Math.max(a5.t0, b2.t0);
  check("3 concurrent sends overlap", overlap > 0, { a: [a5.t0 - t, a5.t1 - t], b: [b2.t0 - t, b2.t1 - t], overlap_ms: overlap,
    a_cached: a5.usage.prompt_tokens_details.cached_tokens, a_prompt: a5.usage.prompt_tokens });

  // 4. A third tab chats: the least recent of A/B (B sent its last message after A? equal) is displaced, KV bounded.
  await A.waitForTimeout(4000);
  const s4a = await status();
  const C = await open("C");
  await say(C, "Tab C, turn 1: name an animal. One line.");
  await say(C, "Tab C, turn 2: and another. One line.");
  await C.waitForTimeout(6000);
  const s4b = await status();
  check("4 third tab displaces one chat, cache bounded", s4b.purge.purges > s4a.purge.purges && s4b.purge.erased_blocks > 0,
    { before: s4a, after: s4b });

  // 5. Close C (protected): its chat goes on release (or after the grace), A keeps its chat.
  //    (B's chat was already displaced in 4, so closing B frees nothing new.)
  await say(A, "Tab A, turn 6: one above 400? One line.");
  await A.waitForTimeout(4000);
  const s5a = await status();
  const closedAt = Date.now();
  await C.close({ runBeforeUnload: true });
  let s5b = s5a;
  while (Date.now() - closedAt < 60000) {
    await new Promise((r) => setTimeout(r, 500));
    s5b = await status();
    if (s5b.purge.purges > s5a.purge.purges) break;
  }
  const freedAfter = Date.now() - closedAt;
  before = prompt("A");
  await say(A, "Tab A, turn 7: one above 500? One line.");
  check("5 closing C frees its KV, A keeps its chat", s5b.purge.purges > s5a.purge.purges && s5b.purge.erased_blocks > 0 && cached("A") >= before - 64,
    { freed_after_ms: freedAfter, purge_before: s5a.purge.purges, purge_after: s5b.purge, pages_before: s5a.pages_cache, pages_after: s5b.pages_cache, previous_total: before, cached: cached("A") });

  log("end", JSON.stringify(await status()));
  require("fs").writeFileSync(process.env.OUT || "live_tabs_result.json", JSON.stringify({ results, usage: Object.fromEntries(usage) }, null, 1));
  await browser.close();
  process.exit(Object.values(results).every((r) => r.ok) ? 0 : 1);
})().catch((e) => { console.error(e); process.exit(2); });
