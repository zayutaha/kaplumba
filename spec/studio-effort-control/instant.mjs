#!/usr/bin/env node
// spec/studio-effort-control T3: does Instant (enable_thinking:false, reasoning_effort:"none") still reason?
// Streams the same prompts at Instant and Minimal and records reasoning characters and time to first answer token.
//   node instant.mjs [--port 18823] [--reps 3] [--out results/t3-instant.jsonl]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";

const args = Object.fromEntries(process.argv.slice(2).map((a, i, all) => a.startsWith("--") ? [a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : true] : null).filter(Boolean));
const PORT = Number(args.port || 18823), REPS = Number(args.reps || 3);
const LOCK = path.join(os.homedir(), ".kaplumba/jobs/studio-live.lock");
const PROMPTS = ["What's the capital of Australia?", "Explain why the sky is blue in two sentences.", "What is 17 × 23?"];
const LEVELS = { instant: { chat_template_kwargs: { enable_thinking: false }, reasoning_effort: "none" },
                 minimal: { chat_template_kwargs: { enable_thinking: true }, reasoning_effort: "minimal" } };

async function lock(fn) {
  for (;;) { try { execFileSync("shlock", ["-f", LOCK, "-p", String(process.pid)]); break; } catch { await new Promise((r) => setTimeout(r, 3000)); } }
  try { return await fn(); } finally { try { fs.unlinkSync(LOCK); } catch {} }
}
async function run(prompt, level) {
  const body = { model: "local/inkling-2-mini", stream: true, temperature: 1, top_p: 1, top_k: 50, max_tokens: 600, ...LEVELS[level],
    messages: [{ role: "user", content: prompt }] };
  const t0 = Date.now();
  const r = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
  const dec = new TextDecoder(); let buf = "", reasoning = "", text = "", firstAny = null, firstText = null;
  for await (const c of r.body) {
    buf += dec.decode(c, { stream: true }); let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
      if (!line.startsWith("data:") || line.includes("[DONE]")) continue;
      let ev; try { ev = JSON.parse(line.slice(5)); } catch { continue; }
      const d = ev.choices?.[0]?.delta || {}, rc = d.reasoning_content ?? d.reasoning;
      if ((rc || d.content) && firstAny == null) firstAny = Date.now() - t0;
      if (rc) reasoning += rc;
      if (d.content) { if (firstText == null) firstText = Date.now() - t0; text += d.content; }
    }
  }
  return { reasoningChars: reasoning.length, firstAny, firstText, total: Date.now() - t0, text: text.slice(0, 120) };
}
const out = args.out ? fs.createWriteStream(args.out, { flags: "a" }) : null;
const agg = { instant: [], minimal: [] };
for (let k = 0; k < REPS; k++) for (const p of PROMPTS) for (const level of ["instant", "minimal"]) {
  const r = await lock(() => run(p, level));
  agg[level].push(r);
  console.log(`${level.padEnd(8)} reasoning=${String(r.reasoningChars).padStart(5)} chars  first-answer=${r.firstText}ms  ${JSON.stringify(p)}`);
  out?.write(JSON.stringify({ level, prompt: p, ...r }) + "\n");
}
const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
for (const [lv, rs] of Object.entries(agg)) console.log(`${lv.padEnd(8)} median reasoning ${med(rs.map((r) => r.reasoningChars))} chars, zero-reasoning ${rs.filter((r) => !r.reasoningChars).length}/${rs.length}, median first answer ${med(rs.map((r) => r.firstText))} ms`);
out?.end();
