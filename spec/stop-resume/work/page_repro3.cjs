// Long history; stop during thinking/answer; send a new message; measure reuse.
const { chromium } = require(process.env.PW);
const URL = process.env.STUDIO || "http://127.0.0.1:18821/";
const STOP_AT = Number(process.env.STOP_AT || 4000);
const MODE = process.env.MODE || "think";   // think | prefill
(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME });
  const ctx = await browser.newContext();
  await ctx.addInitScript(() => localStorage.setItem("studio.settings", JSON.stringify({ effort: "high", search: false, tools: false, quickAnswer: false, vals: { max_tokens: 1500 } })));
  const page = await ctx.newPage();
  const reqs = [];
  page.on("request", (r) => { if (r.url().endsWith("/v1/chat/completions")) r._b = JSON.parse(r.postData() || "{}"); });
  page.on("requestfinished", async (r) => {
    if (!r._b) return;
    const text = await (await r.response()).text().catch(() => "");
    const u = [...text.matchAll(/"usage":\s*(\{.*?\}\})/g)].map((m) => { try { return JSON.parse(m[1]); } catch (e) { return null; } }).filter(Boolean).at(-1);
    const p = [...text.matchAll(/"prompt_progress":\s*(\{[^}]*\})/g)].map((m) => JSON.parse(m[1])).at(-1);
    reqs.push({ prefill: !!r._b._splash_prefill_only, n: r._b.messages.length, prompt: u?.prompt_tokens ?? p?.total, cached: u?.prompt_tokens_details?.cached_tokens ?? p?.cache, src: u?.prompt_tokens_details?.state_source, last: String(r._b.messages.at(-1).content).slice(0, 40) });
  });
  page.on("requestfailed", (r) => { if (r._b) reqs.push({ failed: true, prefill: !!r._b._splash_prefill_only, n: r._b.messages.length }); });
  await page.goto(URL);
  await page.waitForFunction(() => typeof ready !== "undefined" && ready && model, null, { timeout: 120000 });
  const type = (t) => page.evaluate((t) => { input.value = t; input.dispatchEvent(new Event("input")); send(); }, t);
  const say = async (t) => { await type(t); await page.waitForFunction(() => !busy && !sending, null, { timeout: 900000 }); await page.waitForTimeout(1500); };
  const doc = "Section. ".repeat(10) + Array.from({ length: 220 }, (_, i) => `Fact ${i}: the value of item ${i} is ${(i * 37) % 101} units, recorded at site ${i % 13}.`).join(" ");
  await say("Here is a document to keep in mind. Reply only 'Noted.'\n\n" + doc);
  await say("Which site recorded item 17? One line.");
  if (process.env.COLD) {   // switch away and back: the gateway purges this chat's KV
    const id = await page.evaluate(() => chat.id);
    await page.evaluate(() => newChat());
    await page.waitForTimeout(6000);
    await page.evaluate((id) => openChat(id), id);
    await page.waitForTimeout(6000);
    console.log("cold: purges", JSON.stringify((await (await fetch("http://127.0.0.1:9321/status")).json()).cache.purge));
  }
  const q = MODE === "think" ? "Carefully work out the sum of the values of items 0 through 60, showing your reasoning, then give the total." : "Summarise again in one line: " + doc;
  await type(q);
  await page.waitForFunction(() => !!busy, null, { timeout: 60000 });
  if (process.env.STOP_FRAC) {
    await page.waitForFunction((f) => { const t = document.body.innerText.match(/([\d,]+)\s*\/\s*([\d,]+)\s*tokens/); return false; }, Number(process.env.STOP_FRAC), { timeout: 1 }).catch(() => {});
  }
  await page.waitForTimeout(STOP_AT);
  const phase = await page.evaluate(() => ({ thinking: !!busy?.live?.thinking, parts: busy?.ai?.parts?.length }));
  await page.evaluate(() => stop());
  await page.waitForFunction(() => !busy && !sending, null, { timeout: 60000 });
  await page.waitForTimeout(2000);
  console.log("stopped at", STOP_AT, "phase", JSON.stringify(phase), "msgs", JSON.stringify(await page.evaluate(() => chat.msgs.map((m) => m.role + (m.parts ? "[" + m.parts.map((p) => p.type).join(",") + "]" : "")))));
  const after = await page.evaluate(() => ({ input: input.value, msgs: chat ? chat.msgs.length : 0, lastRole: chat?.msgs.at(-1)?.role }));
  console.log("RESTORE", JSON.stringify({ inputMatches: after.input === q, inputLen: after.input.length, msgs: after.msgs, lastRole: after.lastRole }));
  if (process.env.RESEND) {
    await page.evaluate(() => send());
    await page.waitForFunction(() => !busy && !sending, null, { timeout: 900000 });
    await page.waitForTimeout(1500);
  } else await say("What is 2+2? One line.");
  for (const r of reqs) console.log(JSON.stringify(r));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
