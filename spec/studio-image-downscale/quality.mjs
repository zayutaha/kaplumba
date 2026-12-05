#!/usr/bin/env node
// Image-size quality gate for spec/studio-image-downscale. Test helper only.
// For each item (rendered exam page + question with a key taken from the PDF text) and each size variant,
// ask the live model with greedy decoding and score the answer against the key.
//   node quality.mjs --dir <imgq dir> [--sizes full,2048,1536] [--port 18823] [--out results.jsonl]
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";

const args = Object.fromEntries(process.argv.slice(2).map((a, i, all) => a.startsWith("--") ? [a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : true] : null).filter(Boolean));
const DIR = args.dir, PORT = Number(args.port || 18823), SIZES = String(args.sizes || "full,2048,1536").split(",");
const LOCK = path.join(os.homedir(), ".kaplumba/jobs/studio-live.lock");
const items = JSON.parse(fs.readFileSync(path.join(DIR, "items.json"), "utf8"));

const norm = (s) => s.normalize("NFKC").toLowerCase().replace(/\\[a-z]+/g, " ").replace(/·/g, ".").replace(/[^a-z0-9.\-]+/g, " ");
const tokens = (s) => norm(s).split(/\s+/).filter((t) => t && t !== "." && t !== "-");
function score(it, answer) {
  const have = new Set(tokens(answer)), flat = norm(answer).replace(/\s+/g, "");
  if (it.kind === "tag") return (flat.includes(it.year) ? 0.5 : 0) + (flat.includes(it.set.replace(/\s+/g, "")) ? 0.5 : 0);
  const want = it.options.flatMap(tokens);
  return want.filter((t) => have.has(t) || flat.includes(t)).length / want.length;
}
const question = (it) => it.kind === "tag"
  ? `Look at question ${it.q} on this page. Under it there is a small tag in square brackets with a year and a set code. Copy that tag exactly.`
  : `Copy the four answer options (A) to (D) of question ${it.q} on this page exactly as printed, one per line.`;

async function lock(fn) {
  for (;;) { try { execFileSync("shlock", ["-f", LOCK, "-p", String(process.pid)]); break; } catch { await new Promise((r) => setTimeout(r, 3000)); } }
  try { return await fn(); } finally { try { fs.unlinkSync(LOCK); } catch {} }
}
async function ask(file, q) {
  const url = "data:image/jpeg;base64," + fs.readFileSync(file).toString("base64");
  const body = { model: "local/inkling-2-mini", stream: false, temperature: 0, top_k: 0, top_p: 1, max_tokens: 700,
    chat_template_kwargs: { enable_thinking: true }, reasoning_effort: "minimal",
    messages: [{ role: "user", content: [{ type: "image_url", image_url: { url } }, { type: "text", text: q }] }] };
  const t0 = Date.now();
  const r = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  const text = j.choices?.[0]?.message?.content;
  if (!r.ok || text == null) throw new Error(`HTTP ${r.status}: ${JSON.stringify(j).slice(0, 200)}`);   // never score an error body
  return { text, ms: Date.now() - t0, ptok: j.usage?.prompt_tokens, bytes: url.length };
}

const out = args.out ? fs.createWriteStream(args.out, { flags: "a" }) : null;
const tot = Object.fromEntries(SIZES.map((s) => [s, { sum: 0, n: 0, ms: 0, ptok: 0, worse: 0 }]));
for (const it of items) {
  const row = {};
  for (const size of SIZES) {
    const file = path.join(DIR, `p${it.page}_${size}.jpg`);
    const r = await lock(() => ask(file, question(it)));
    const sc = score(it, r.text);
    row[size] = sc;
    Object.assign(tot[size], { sum: tot[size].sum + sc, n: tot[size].n + 1, ms: tot[size].ms + r.ms, ptok: tot[size].ptok + (r.ptok || 0) });
    out?.write(JSON.stringify({ page: it.page, q: it.q, kind: it.kind, size, score: sc, ms: r.ms, ptok: r.ptok, bytes: r.bytes, text: r.text }) + "\n");
  }
  for (const s of SIZES) if (row[s] < row[SIZES[0]]) tot[s].worse++;
  console.log(`p${it.page} q${it.q} ${it.kind.padEnd(7)} ` + SIZES.map((s) => `${s}=${row[s].toFixed(2)}`).join("  "));
}
console.log("\nsize   mean-score  items-worse-than-" + SIZES[0] + "  mean-ms  mean-prompt-tokens");
for (const s of SIZES) { const t = tot[s]; console.log(`${s.padEnd(6)} ${(t.sum / t.n).toFixed(3).padStart(10)}  ${String(t.worse).padStart(22)}  ${Math.round(t.ms / t.n).toString().padStart(7)}  ${Math.round(t.ptok / t.n)}`); }
out?.end();
