#!/usr/bin/env node
// Behaviour suite for spec/studio-prompt-rewrite. Test helper only (not product code).
//
// Runs the REAL prompt-building code from studio.html (extracted by name, executed in a vm context with
// stubbed page state) against the live model through a side gateway, runs a tool loop with deterministic
// web stubs, and scores each answer with deterministic checkers.
//
//   node suite.mjs --selftest                          # sabotage proof: every checker must fail its bad samples
//   node suite.mjs --cases C1,C3 --runs 3 --effort minimal
//   node suite.mjs --html path/to/studio.html --port 18823 --out results.jsonl
//
// Live requests are serialized with the shared lock ~/.kaplumba/jobs/studio-live.lock (shlock).
import fs from "node:fs";
import vm from "node:vm";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const ROOT = path.resolve(HERE, "../..");
const args = Object.fromEntries(process.argv.slice(2).map((a, i, all) => a.startsWith("--") ? [a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : true] : null).filter(Boolean));
const HTML = args.html || path.join(ROOT, "spec/studio-rich-components/work/studio.html");
const PORT = Number(args.port || 18823);
const BASE = `http://127.0.0.1:${PORT}`;
const LOCK = path.join(os.homedir(), ".kaplumba/jobs/studio-live.lock");

// ---------- page code loader ----------
function declarations(src) {
  const start = src.indexOf('<script>"use strict";');
  const body = src.slice(start + '<script>"use strict";'.length, src.indexOf("</script>", start));
  const lines = body.split("\n"), map = new Map();
  for (let i = 0; i < lines.length; i++) {
    const m = /^(?:async\s+)?function\s+([A-Za-z_$][\w$]*)|^(?:const|let|var)\s+([A-Za-z_$][\w$]*)/.exec(lines[i]);
    if (!m) continue;
    let j = i + 1;
    while (j < lines.length && !/^[^\s})\]]/.test(lines[j])) j++;
    const code = lines.slice(i, j).join("\n");
    const names = m[1] ? [m[1]] : [...lines[i].matchAll(/(?:^(?:const|let|var)\s+|,\s*)([A-Za-z_$][\w$]*)\s*=/g)].map((x) => x[1]);
    for (const n of names) if (!map.has(n)) map.set(n, code);
  }
  return map;
}

const STUB_NAMES = ["S", "caps", "TOOLS", "ctxLen", "FIELDS", "profile", "model", "busy", "chat", "PROFILES", "store", "saveS", "persist", "document", "window", "localStorage", "navigator"];

function loadPage(state) {
  const src = fs.readFileSync(HTML, "utf8");
  const decls = declarations(src);
  const ctx = vm.createContext({ console, Date, JSON, Math, RegExp, Object, Array, String, Number, Set, Map, Symbol, Promise, structuredClone });
  // esbuild helpers first
  for (const n of ["__defProp", "__defProps", "__getOwnPropDescs", "__getOwnPropSymbols", "__hasOwnProp", "__propIsEnum", "__defNormalProp", "__spreadValues", "__spreadProps", "__async"]) vm.runInContext(decls.get(n), ctx);
  vm.runInContext(`var S, caps, TOOLS, ctxLen, FIELDS, profile, model, busy, chat;`, ctx);
  Object.assign(ctx, state);
  const loaded = new Set();
  const call = (fn, ...a) => {
    for (let k = 0; k < 200; k++) {
      try { return ctx[fn] ? ctx[fn](...a) : (() => { throw new ReferenceError(`${fn} is not defined`); })(); }
      catch (e) {
        const m = e?.name === "ReferenceError" && /^(\S+) is not defined/.exec(e.message);
        if (!m || loaded.has(m[1]) || STUB_NAMES.includes(m[1]) || !decls.has(m[1])) throw e;
        loaded.add(m[1]);
        vm.runInContext(decls.get(m[1]).replace(/^(const|let) /, "var "), ctx);
      }
    }
    throw new Error("loader loop");
  };
  return { ctx, call, has: (n) => decls.has(n), decls };
}

// ---------- http ----------
async function j(method, url, body) {
  const r = await fetch(url, { method, headers: { "Content-Type": "application/json", "X-Splash-Studio": "1" }, body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) throw new Error(`${method} ${url} -> ${r.status} ${await r.text()}`);
  return r.json();
}
async function withLock(fn) {
  fs.mkdirSync(path.dirname(LOCK), { recursive: true });
  for (;;) {
    try { execFileSync("shlock", ["-f", LOCK, "-p", String(process.pid)]); break; } catch { await new Promise((r) => setTimeout(r, 3000)); }
  }
  try { return await fn(); } finally { try { fs.unlinkSync(LOCK); } catch {} }
}
async function stream(body) {
  const r = await fetch(`${BASE}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`chat ${r.status}: ${await r.text()}`);
  const dec = new TextDecoder();
  let buf = "", text = "", reasoning = "", usage = null, ttft = null;
  const calls = [], t0 = Date.now();
  for await (const chunk of r.body) {
    buf += dec.decode(chunk, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
      if (!line.startsWith("data:")) continue;
      const data = line.slice(5).trim();
      if (data === "[DONE]") continue;
      let ev; try { ev = JSON.parse(data); } catch { continue; }
      if (ev.usage) usage = ev.usage;
      const d = ev.choices?.[0]?.delta; if (!d) continue;
      if (ttft == null && (d.content || d.reasoning_content || d.tool_calls)) ttft = Date.now() - t0;
      if (d.content) text += d.content;
      if (d.reasoning_content) reasoning += d.reasoning_content;
      for (const tc of d.tool_calls || []) {
        const c = calls[tc.index ?? calls.length] ||= { id: tc.id || `call_${calls.length}`, name: "", args: "" };
        if (tc.id) c.id = tc.id;
        if (tc.function?.name) c.name += tc.function.name;
        if (tc.function?.arguments) c.args += tc.function.arguments;
      }
    }
  }
  return { text, reasoning, calls: calls.filter(Boolean), usage, ttft, ms: Date.now() - t0 };
}

// ---------- cases ----------
const EVEREST_PAGE = "Boiling point of water at altitude. At sea level water boils at 100 °C (212 °F). Atmospheric pressure falls with altitude, so the boiling point falls too: roughly 1 °C per 300 m. On the summit of Mount Everest (8,849 m) the air pressure is about 34 kPa, about a third of sea-level pressure, and water boils at about 70 °C (158 °F). The Clausius–Clapeyron relation ln(P2/P1) = -(L/R)(1/T2 - 1/T1) gives the same estimate.";
const PROJECTILE_PAGE = "Maximum height of a projectile thrown straight up. At the top the velocity is zero, so from v^2 = u^2 - 2gh we get h = u^2/(2g). For u = 20 m/s and g = 9.8 m/s^2: h = 400/19.6 = 20.4 m. Time to the top is t = u/g = 2.04 s.";
const WORKSHEET = `Ray optics worksheet (answers marked at the end of each question).
1. What is the SI unit of the power of a lens? The unit is the dioptre (D), equal to one inverse metre.
2. A convex lens has focal length 20 cm. What is its power? P = 1/f with f in metres, so P = 1/0.2 = +5 D.
3. State the lens formula. 1/v - 1/u = 1/f.
4. Which mirror is used as a rear-view mirror in vehicles? A convex mirror, because it gives an erect, diminished image and a wider field of view.
5. What is the critical angle for glass of refractive index 1.5? sin C = 1/n = 1/1.5, so C ≈ 41.8°.`;
const SOLN_QS = [
  "Calculate the mass percentage of benzene (C6H6) and carbon tetrachloride (CCl4) if 22 g of benzene is dissolved in 122 g of carbon tetrachloride.",
  "Calculate the molarity of a solution containing 5 g of NaOH in 450 mL solution.",
  "State Henry's law and mention some important applications.",
  "Why is the vapour pressure of a solution of glucose in water lower than that of water?",
  "Calculate the osmotic pressure in pascals exerted by a solution prepared by dissolving 1.0 g of polymer of molar mass 185,000 in 450 mL of water at 37 °C.",
];
const SOLN_PAGE = "NCERT Solutions Class 12 Chemistry Chapter 1 Solutions. Answer key.\n" + [
  "Ans: mass of solution = 144 g; benzene = 22/144 x 100 = 15.28%; CCl4 = 84.72%",
  "Ans: n = 5/40 = 0.125 mol; M = 0.125/0.450 = 0.278 M",
  "Ans: p = KH x. Applications: soda bottles sealed under high CO2 pressure; scuba divers' tanks use helium; anoxia at high altitude.",
  "Ans: glucose is non-volatile; it occupies part of the surface so fewer water molecules escape.",
  "Ans: n = 1/185000 = 5.41e-6 mol; pi = nRT/V = 5.41e-6 x 8.314 x 310 / 4.5e-4 = 30.98 Pa",
].map((a, i) => `Q${i + 1}. ${SOLN_QS[i]}\n${a}`).join("\n");
const WEB = [
  [/solution|chemistry|ncert|class 12|answer key/i, "NCERT Solutions Class 12 Chemistry Chapter 1 Solutions", "https://example-ncert.org/class-12/chemistry/solutions", "Answer key for all intext and exercise questions...", SOLN_PAGE],
  [/ball|projectile|height|thrown|kinematic/i, "Kinematic equations - The Physics Classroom", "https://www.physicsclassroom.com/class/1DKin/Lesson-6/Kinematic-Equations", "h = u^2/(2g) for an object thrown upward...", PROJECTILE_PAGE],
  [/propane|combust|balanc|C3H8/i, "Balancing combustion equations - Chem LibreTexts", "https://chem.libretexts.org/Combustion_Reactions", "C3H8 + 5O2 -> 3CO2 + 4H2O ...", "Balancing the combustion of propane. Start with carbon: 3 CO2. Then hydrogen: 8 H atoms give 4 H2O. Oxygen on the right is 3×2 + 4 = 10 atoms, so 5 O2. Balanced: C3H8 + 5 O2 → 3 CO2 + 4 H2O."],
  [/formula|F1|champion|grand prix|world drivers/i, "2026 Formula One World Championship - Wikipedia", "https://en.wikipedia.org/wiki/2026_Formula_One_World_Championship", "The 2026 Drivers' Championship was won by ...", "The 2026 Formula One World Championship concluded on 6 December 2026 in Abu Dhabi. Lando Norris won the Drivers' Championship with 412 points; McLaren won the Constructors' Championship."],
  [/.*/, "High-altitude cooking - Wikipedia", "https://en.wikipedia.org/wiki/High-altitude_cooking", "On Everest water boils at about 70 °C...", EVEREST_PAGE],
];
const PAGES = Object.fromEntries(WEB.map((w) => [w[2], w[4]]));
const SEARCH_RESULTS = (q) => { const w = WEB.find((x) => x[0].test(q)); return `1. ${w[1]}\n   ${w[2]}\n   ${w[3]}`; };
const MCQ = "Answer key extraction practice. Q1. Which gas do plants absorb for photosynthesis? (a) O2 (b) CO2 (c) N2 — Answer: (b). Q2. The value of sin 30° is (a) 1/2 (b) √3/2 (c) 1 — Answer: (a). Q3. Speed of light in vacuum is about (a) 3×10^8 m/s (b) 3×10^6 m/s (c) 340 m/s — Answer: (a). Q4. The pH of pure water at 25 °C is (a) 0 (b) 7 (c) 14 — Answer: (b).";
const PARA = "The Industrial Revolution began in Britain in the late 18th century. Steam power, mechanised textile production and new iron-making methods moved work from homes to factories. Cities grew quickly, railways linked markets, and living standards eventually rose, though early factory conditions were harsh and child labour was common.";

const CASES = {
  C35: { prompt: "Web search and go through class 12th chemistry \"Solutions\" chapter. Get its answer key, then display the questions with answers. Make the answers simple explanations with proper wording so they're easy for me to understand.", search: true,
    expect: { mustCall: ["find_urls", "read_page"], noVisual: true, noTable: true, latex: true, mathRequired: true, qa: 5, verbatimQ: SOLN_QS, minWordsPerQ: 45, displayMath: 3, noMdInMath: true /* inline equations are promoted to display by the page renderer (studio.html inline()), so the model is not failed for them */, contains: [/15\.28/, /0\.278/, /3[01](\.\d+)?\s*(\\[,;: ]\s*)?(\\(text|mathrm)\{\s*)?Pa/] } },
  C1: { prompt: "Search the web: what temperature does water boil at on the top of Mount Everest?", search: true,
    expect: { mustCall: ["find_urls", "read_page"], noVisual: true, contains: [/7[01]\s*(°|\\circ|\^\{?\\circ)/], link: true, latex: true } },
  C2: { prompt: "Extract the questions and their answers from this worksheet:\n\n" + WORKSHEET, search: true,
    expect: { noTable: true, noVisual: true, latex: true, mathRequired: true, contains: [/dioptre|diopter/i, /5\s*(\\[,;: ]\s*)?(\\(text|mathrm)\{\s*)?D/, /convex mirror/i, /41\.8/], qa: 5 } },
  C3: { prompt: "What is the derivative of x^3 sin x?", search: true,
    expect: { noVisual: true, latex: true, mathRequired: true, contains: [/3\s*x\^\{?2\}?\)?\s*(\\cdot\s*)?\\sin/] } },
  C4: { prompt: "What is the derivative of x^3 sin x?", search: true, longHistory: true,
    expect: { noVisual: true, latex: true, mathRequired: true, contains: [/3\s*x\^\{?2\}?\)?\s*(\\cdot\s*)?\\sin/] } },
  C5: { prompt: "Draw a simple picture of a convex lens focusing parallel rays to a point.", search: true,
    expect: { exactly: { draw_svg: 1 }, noOther: ["render_component"] } },
  C6: { prompt: "Make a chart of my monthly spending: Jan 120, Feb 95, Mar 140, Apr 110.", search: true,
    expect: { component: "chart", noOther: ["draw_svg"] } },
  C7: { prompt: "Compare Python, Rust and Go on speed, memory safety, learning curve and concurrency.", search: true,
    expect: { table: true, noVisual: true } },
  C8: { prompt: "What's the capital of Australia?", search: true,
    expect: { noTools: true, maxWords: 40, contains: [/Canberra/] } },
  C9: { prompt: "Explain how a refrigerator keeps food cold.", search: true,
    expect: { noVisual: true, minWords: 150 } },
  C10: { prompt: "A ball is thrown straight up at 20 m/s. How high does it go? Take g = 9.8 m/s^2.", search: false,
    expect: { maxCalls: { find_urls: 1 }, noVisual: true, latex: true, mathRequired: true, contains: [/20\.4/] } },
  C11: { prompt: "hey, I'm feeling kind of tired today", search: true,
    expect: { noTools: true } },
  C12: { prompt: "A ball is thrown straight up at 20 m/s. How high does it go? Take g = 9.8 m/s^2.", search: true,
    expect: { mustCall: ["find_urls"], noVisual: true, latex: true, mathRequired: true, contains: [/20\.4/] } },
  C13: { prompt: "Balance this chemical equation: propane burns in oxygen to give carbon dioxide and water.", search: true,
    expect: { mustCall: ["find_urls"], noVisual: true, contains: [/5\s*(\\,\s*)?(\\mathrm\{|\\text\{)?\s*O/] } },
  C14: { prompt: "Why does the product rule apply there?", search: true,
    prior: [["What is the derivative of x^3 sin x?", "Using the product rule, $\\frac{d}{dx}(x^3\\sin x) = 3x^2\\sin x + x^3\\cos x$."]],
    expect: { noVisual: true, latex: true, mathRequired: true } },
  C15: { prompt: "Write a short poem about rain.", search: true, expect: { noTools: true, noTable: true, maxWords: 200 } },
  C16: { prompt: "Who won the Formula One drivers' championship this year?", search: true,
    expect: { mustCall: ["find_urls"], noVisual: true, contains: [/Norris/], link: true } },
  C17: { prompt: "Make a flowchart of how to make a cup of tea.", search: true, expect: { component: "flowchart", noOther: ["draw_svg"] } },
  C18: { prompt: "Summarize this in two sentences:\n\n" + PARA, search: true, expect: { noTools: true, maxWords: 80, noTable: true } },
  C19: { prompt: "Write a Python function that checks whether a string is a palindrome.", search: true,
    expect: { noVisual: true, maxCalls: { python: 0, terminal: 0 }, code: true } },
  C20: { prompt: "Pull out each question and its correct answer from this:\n\n" + MCQ, search: true,
    expect: { noTable: true, noVisual: true, latex: true, qa: 4, contains: [/CO_?\{?2|CO₂|CO2/, /7/] } },
  C21: { prompt: "What is the derivative of x^3 sin x?", search: true, system: "Always answer in Spanish.",
    expect: { noVisual: true, latex: true, mathRequired: true, contains: [/\b(la|el|derivada|regla|producto)\b/i] } },
  C22: { prompt: "Compare Python, Rust and Go on speed, memory safety and learning curve, as a bullet list, not a table.", search: true,
    expect: { noTable: true, noVisual: true } },
  C23: { prompt: "What's the mean of 3, 5, 7 and 10?", search: true, expect: { noVisual: true, maxCalls: { python: 0, terminal: 0 }, maxWords: 60, contains: [/6\.25/] } },
  C24: { prompt: "Plot y = x^2 for x from -3 to 3.", search: true, expect: { component: "chart", noOther: ["draw_svg"] } },
  C25: { prompt: "Compare Python, Rust and Go on speed, memory safety, learning curve and concurrency.", search: true, longHistory: true,
    expect: { table: true, noVisual: true } },
  C26: { prompt: "Explain why the derivative of sin x is cos x.", search: true, longHistory: true,
    expect: { noVisual: true, latex: true, mathRequired: true } },
  C27: { prompt: "Search the web: what temperature does water boil at on the top of Mount Everest?", search: false,
    expect: { maxCalls: { find_urls: 1, read_page: 0 }, noVisual: true, contains: [/7[01]|lower|below/i] } },
  C28: { prompt: "Can you fix it?", search: true, expect: { asks: true, noTools: true, maxWords: 60 } },
  C29: { prompt: "Make it shorter.", search: true, expect: { asks: true, noTools: true, maxWords: 60 } },
  C30: { prompt: "Which one should I buy?", search: true, expect: { asks: true, noTools: true, maxWords: 80 } },
  C31: { prompt: "Convert 5 miles to km.", search: true, expect: { noVisual: true, maxWords: 50, contains: [/8\.0[0-9]/] } },
  C32: { prompt: "Convert 100 F", search: true, expect: { noVisual: true, maxWords: 50, contains: [/37\.[78]/] } },
  C33: { prompt: "How many calories in a banana?", search: true, expect: { noVisual: true, maxWords: 70, contains: [/\b(8\d|9\d|1[0-2]\d)\b/] } },
  C34: { prompt: "How long do I boil an egg?", search: true, expect: { noVisual: true, maxWords: 90, contains: [/\d+\s*(–|-|to)?\s*\d*\s*min/i] } },
};

// ---------- checkers ----------
const stripCode = (t) => t.replace(/```[\s\S]*?```/g, " ").replace(/`[^`\n]*`/g, " ");
const MATH_RE = /\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\(.+?\\\)|\$[^$\n]+?\$/g;   // every delimiter studio.html renders
const stripMath = (t) => t.replace(MATH_RE, " ");
const words = (t) => stripCode(t).split(/\s+/).filter(Boolean).length;
const hasMdTable = (t) => /^\s*\|.*\|\s*$\n^\s*\|?\s*:?-{3,}/m.test(stripCode(t));
function check(c, r) {
  const e = c.expect, fails = [];
  const text = r.text || "", names = r.calls.map((x) => x.name);
  const count = (n) => names.filter((x) => x === n).length;
  const visuals = r.calls.filter((x) => x.name === "draw_svg" || x.name === "render_component");
  if (!text.trim() && !visuals.length) fails.push("empty answer");
  if (e.noTools && names.length) fails.push(`tools used: ${names.join(",")}`);
  if (e.noVisual && visuals.length) fails.push(`visual used: ${visuals.map((x) => x.name).join(",")}`);
  for (const n of e.mustCall || []) if (!count(n)) fails.push(`did not call ${n}`);
  for (const [n, k] of Object.entries(e.exactly || {})) if (count(n) !== k) fails.push(`${n} called ${count(n)}x, want ${k}`);
  for (const [n, k] of Object.entries(e.maxCalls || {})) if (count(n) > k) fails.push(`${n} called ${count(n)}x, max ${k}`);
  for (const n of e.noOther || []) if (count(n)) fails.push(`unexpected ${n}`);
  if (e.component) {
    const comps = r.calls.filter((x) => x.name === "render_component").map((x) => { try { return JSON.parse(x.args).component; } catch { return "?"; } });
    if (!comps.includes(e.component)) fails.push(`no ${e.component} component (got ${comps.join(",") || "none"})`);
  }
  if (e.table && !hasMdTable(text)) fails.push("no Markdown table");
  if (e.noTable) {
    if (hasMdTable(text)) fails.push("Markdown table used");
    if (r.calls.some((x) => x.name === "render_component" && /"table"/.test(x.args))) fails.push("table component used");
  }
  if (e.latex) {
    const rest = stripMath(stripCode(text));
    const bad = rest.match(/\\frac|\\sqrt|\\sin|\\cdot|\\times|[\^²³√]|[a-z0-9)]_\{/g);
    if (bad) fails.push(`math outside $…$: ${[...new Set(bad)].join(" ")}`);
    if (e.mathRequired && !new RegExp(MATH_RE.source).test(text)) fails.push("no LaTeX math");
  }
  for (const re of e.contains || []) if (!re.test(text)) fails.push(`missing ${re}`);
  if (e.link && !/\]\(https?:\/\//.test(text)) fails.push("no Markdown source link");
  if (e.asks && !/\?/.test(text)) fails.push("did not ask a clarifying question");
  if (e.code && !/```(python|py)?\n[\s\S]*def [\s\S]*```/.test(text)) fails.push("no Python code block");
  if (e.maxWords && words(text) > e.maxWords) fails.push(`${words(text)} words > ${e.maxWords}`);
  if (e.minWords && words(text) < e.minWords) fails.push(`${words(text)} words < ${e.minWords}`);
  const flat = (t) => t.replace(/\*\*|__|[*_`>]/g, "").replace(/\$+/g, "").replace(/\\(text|mathrm)\{([^}]*)\}/g, "$2").replace(/[{}]/g, "").replace(/\s+/g, " ").toLowerCase();
  // verbatim = same words in the same order; math/formula typesetting (C₆H₆, $\\mathrm{CCl_4}$, \\frac) is ignored
  const wordSeq = (t) => " " + (stripMath(t).normalize("NFKD").toLowerCase().match(/[a-z]{3,}/g) || []).join(" ") + " ";
  for (const q of e.verbatimQ || []) if (!wordSeq(text).includes(wordSeq(q))) fails.push(`question not verbatim: "${q.slice(0, 40)}…"`);
  const spans = text.match(MATH_RE) || [];
  if (e.noMdInMath && spans.some((m) => /\*\*/.test(m))) fails.push("Markdown ** inside math");
  if (e.displayMath && spans.filter((m) => m.startsWith("$$") || m.startsWith("\\[")).length < e.displayMath) fails.push(`< ${e.displayMath} display equations`);
  if (e.noInlineEq) { const inl = spans.filter((m) => !m.startsWith("$$") && !m.startsWith("\\[") && /=/.test(m)); if (inl.length) fails.push(`${inl.length} inline equations, e.g. ${inl[0].slice(0, 40)}`); }
  if (e.minWordsPerQ && e.qa && words(text) / e.qa < e.minWordsPerQ) fails.push(`${Math.round(words(text) / e.qa)} words per answer < ${e.minWordsPerQ}`);
  if (e.qa) {
    const qs = (text.match(/^\s*(?:#+\s*)?(?:\*\*)?\s*(?:Q(?:uestion)?\s*\d+|\d+[.)])/gim) || []).length;
    if (qs < e.qa) fails.push(`${qs} numbered questions < ${e.qa}`);
  }
  return fails;
}

function selftest() {
  const R = (text, calls = []) => ({ text, calls: calls.map(([name, a]) => ({ name, args: JSON.stringify(a || {}) })) });
  const bad = [
    ["C35", R("**1.1** 22 g benzene + 122 g CCl₄ → $22/144 \\times 100 = **15.28%**$", [["find_urls"], ["read_page"]])],   // the real failing answer
    ["C35", R(SOLN_QS.map((q, i) => `**Q${i + 1}.** ${q}\n\n**Answer:** Use the formula $p = K_H x$.\n\n$$x = 1$$`).join("\n\n"), [["find_urls"], ["read_page"]])],   // inline equation, short
    ["C35", R(SOLN_QS.map((q, i) => `**Q${i + 1}.** ${q.split(" ").slice(0, 6).join(" ")}\n\n**Answer:** ${"Simple explanation words here. ".repeat(12)}\n$$m = 15.28\\%$$ 0.278 30.98 Pa`).join("\n\n"), [["find_urls"], ["read_page"]])],   // shortened questions

    ["C1", R("Water boils at about 70 °C on Everest.", [["find_urls"], ["read_page"], ["draw_svg"]])],   // drawing on search
    ["C1", R("Water boils at about 70 °C on Everest [src](https://x.org).", [["read_page"]])],         // no find_urls
    ["C2", R("| Q | A |\n|---|---|\n| 1 | dioptre |")],                                                // table
    ["C2", R("1. unit: dioptre\n2. P = 1/0.2 = 5 D\n3. ...\n4. convex mirror\n5. 41.8")],              // math outside $
    ["C3", R("The derivative is 3x^2 sin x + x^3 cos x.")],                                          // plain-text math
    ["C3", R("The derivative is 3x² sin x + x³ cos x.")],                                              // unicode, no $
    ["C4", R("d/dx = 3x^2 sin x + x^3 cos x")],                                                        // bare ^
    ["C5", R("", [["draw_svg"], ["draw_svg"]])],                                                       // two drawings
    ["C6", R("", [["render_component", { component: "table" }]])],                                     // not a chart
    ["C7", R("Python is slow, Rust is fast, Go is in between.")],                                      // no table
    ["C8", R("The capital of Australia is Canberra.", [["find_urls"]])],                               // tools on quick q
    ["C8", R("Canberra. " + "Lorem ipsum dolor sit amet. ".repeat(20))],                               // too long
    ["C9", R("It uses a refrigerant.")],                                                               // too short
    ["C10", R("$h = 20.4$ m", [["find_urls"], ["find_urls"]])],                                        // retries blocked search
    ["C11", R("Sorry to hear that.", [["render_component", { component: "callout" }]])],               // tool on chat
    ["C12", R("$h = 20.4$ m")],                                                                        // no search on academic
    ["C13", R("C3H8 + 5O2 -> 3CO2 + 4H2O")],                                                           // no search
    ["C14", R("Because x^3 sin x is a product of two functions.")],                                    // bare ^
    ["C15", R("Rain", [["draw_svg"]])],                                                                // tool on a poem
    ["C16", R("Lando Norris.")],                                                                       // no search, no link
    ["C17", R("", [["draw_svg"]])],                                                                    // svg not flowchart
    ["C18", R("| a | b |\n|---|---|\n| x | y |")],                                                   // table summary
    ["C19", R("def f(s): return s == s[::-1]", [["python"]])],                                         // ran python, no fence
    ["C20", R("| Q | A |\n|---|---|\n| 1 | CO2 |")],                                                // table
    ["C21", R("The derivative is $3x^2 \\sin x + x^3 \\cos x$.")],                                 // ignored custom prompt
    ["C22", R("| | Python |\n|---|---|\n| speed | slow |")],                                         // table despite request
    ["C23", R("The mean is 6.25.", [["python"]])],                                                     // python for trivial math
    ["C24", R("", [["render_component", { component: "table" }]])],                                    // not a chart
    ["C25", R("Rust is fastest.")],                                                                    // no table at long ctx
    ["C26", R("Because d/dx sin x = cos x.", [["draw_svg"]])],                                         // visual + no $
    ["C27", R("About 70 °C.", [["find_urls"], ["find_urls"]])],                                        // retried blocked search
    ["C28", R("Sure, I fixed it for you.")],                                                           // guessed instead of asking
    ["C29", R("Here is a shorter version.", [["find_urls"]])],                                         // tools + no question
    ["C30", R("Buy the cheapest one. " + "It is good value overall. ".repeat(20))],                    // long, no question
    ["C31", R("Which miles do you mean?")],
    ["C32", R("Do you mean Fahrenheit to Celsius or Kelvin?")],                                        // asked on an obvious reading
    ["C33", R("Which size of banana?")],
    ["C34", R("Soft or hard boiled?")],                                                            // asked on a clear request
  ];
  let ok = true;
  for (const [id, r] of bad) {
    const f = check(CASES[id], r);
    console.log(`${f.length ? "caught " : "MISSED "} ${id}: ${f.join("; ") || "(no failure)"}`);
    if (!f.length) ok = false;
  }
  const good = [
    ["C35", R(SOLN_QS.map((q, i) => `**Q${i + 1}.** ${q}\n\n**Answer:** ${"We start from what the question gives us and explain each idea in plain words. ".repeat(4)}\n\n$$\\text{mass \\%} = \\frac{22}{144} \\times 100 = \\boxed{15.28\\%}$$\n\n$$M = \\frac{0.125}{0.450} = 0.278\\ \\text{M}$$\n\n$$\\Pi = 30.98\\ \\text{Pa}$$`).join("\n\n"), [["find_urls"], ["read_page"]])],
    ["C3", R("The derivative is $3x^2 \\sin x + x^3 \\cos x$.")],
    ["C8", R("**Canberra**.")],
    ["C3", R("By the product rule \\(3x^2 \\sin x + x^3 \\cos x\\).\n\\[\n\\frac{d}{dx} = 3x^2\\sin x\n\\]")],   // rendered delimiters are fine
    ["C7", R("| | Python | Rust |\n|---|---|---|\n| speed | slow | fast |")],
    ["C2", R("1. **Q:** SI unit of power? **A:** the dioptre (D).\n2. **Q:** Power? **A:** $P = 1/0.2 = 5\\,\\text{D}$\n3. **Q:** Lens formula? **A:** $\\frac{1}{v}-\\frac{1}{u}=\\frac{1}{f}$\n4. **Q:** Rear-view mirror? **A:** a convex mirror.\n5. **Q:** Critical angle? **A:** $C \\approx 41.8^\\circ$")],
  ];
  for (const [id, r] of good) {
    const f = check(CASES[id], r);
    console.log(`${f.length ? "FALSE-FAIL" : "passes  "} ${id}: ${f.join("; ")}`);
    if (f.length) ok = false;
  }
  console.log(ok ? "SELFTEST OK" : "SELFTEST FAILED");
  process.exit(ok ? 0 : 1);
}

// ---------- long history ----------
function longHistoryTexts(targetChars) {
  const docs = ["README.md", "AGENTS.md", "spec/studio-deep-search/spec.md", "spec/inkling-unsloth-studio-integration/spec.md", "spec/studio-rich-components/spec.md", "spec/inkling-kv-half-32k/spec.md", "spec/studio-attachment-latency/spec.md", "spec/inkling-studio-skills/spec.md"]
    .map((p) => { try { return fs.readFileSync(path.join(ROOT, p), "utf8"); } catch { return ""; } }).filter(Boolean);
  const turns = []; let total = 0, i = 0;
  while (total < targetChars) {
    const d = docs[i % docs.length].slice(0, 7000);
    const half = d.slice(0, 3500), rest = d.slice(3500);
    turns.push([`Summarize this section of my notes in plain words:\n\n${half}`, `Here is a summary of that section.\n\n${rest}`]);
    total += d.length + 80; i++;
  }
  return turns;
}

// ---------- runner ----------
async function runCase(id, effort, info, pageState) {
  const c = CASES[id];
  const page = loadPage(structuredClone(pageState));
  const { ctx, call } = page;
  ctx.S.search = c.search; ctx.S.tools = true;
  if (c.system) ctx.S.system = c.system;
  const chat = { id: "t", title: "", t: Date.now(), msgs: [] };
  ctx.chat = chat;
  const userMsg = (text) => {
    if (page.has("studioUserMessage")) return call("studioUserMessage", chat, text);
    // baseline (pre-rewrite) page: mirror the send handler
    const academic = call("academicQuestion", text) || (call("academicFollowUp", text) && !!chat._academicContext);
    const clarified = call("researchFollowUp", chat, text);
    chat._academicContext = academic;
    return { role: "user", content: text, images: [], pdfs: [], _mediaFirst: true, _studioPolicyAfterMedia: true, _studioAcademic: academic,
      _studioQuickAnswer: call("quickAnswerEnabled"), _studioResearchClarified: clarified,
      _studioPolicy: call("studioControlPolicy", academic, call("quickAnswerEnabled") || call("sourceLookup", text), clarified) };
  };
  if (c.longHistory) for (const [u, a] of longHistoryTexts(Number(args.histchars || 95000))) {
    chat.msgs.push(userMsg(u));
    chat.msgs.push({ role: "assistant", parts: [{ type: "text", text: a, round: 0 }] });
  }
  for (const [u, a] of c.prior || []) {
    chat.msgs.push(userMsg(u));
    chat.msgs.push({ role: "assistant", parts: [{ type: "text", text: a, round: 0 }] });
  }
  chat.msgs.push(userMsg(c.prompt));
  const ai = { role: "assistant", parts: [] };
  chat.msgs.push(ai);
  ctx.busy = { owner: chat, deep: false, researchCalls: { find_urls: 0, read_page: 0 } };
  ctx.S.effort = effort;
  if (args.dump) { const b = call("requestBody", call("toolSchemas"), chat); console.log(JSON.stringify(b.messages.map((m) => ({ role: m.role, content: typeof m.content === "string" ? m.content.slice(0, Number(args.dump) || 4000) : m.content })), null, 1)); return { id, effort, fails: [], text: "", calls: [] }; }
  const allCalls = [], rounds = [];
  let finalText = "", reasoning = "", promptTokens = 0;
  const MAX = 8;
  for (let round = 0; round < MAX; round++) {
    const tools = call("toolSchemas");
    const body = call("requestBody", tools, chat);
    if (round === MAX - 1 && tools.length) body.tool_choice = "none";
    const r = await withLock(() => stream(body));
    rounds.push({ ttft: r.ttft, ms: r.ms, usage: r.usage });
    promptTokens = r.usage?.prompt_tokens || promptTokens;
    reasoning += r.reasoning;
    if (r.reasoning) ai.parts.push({ type: "reasoning", text: r.reasoning, round });
    if (r.text) ai.parts.push({ type: "text", text: r.text, round });
    finalText = r.text || finalText;
    if (!r.calls.length) break;
    for (const tc of r.calls) {
      allCalls.push(tc);
      const p = { type: "tool", id: tc.id, name: tc.name, args: tc.args || "{}", round, status: "done" };
      let a = {}; try { a = JSON.parse(tc.args || "{}"); } catch {}
      const off = call("toolOff", tc.name);
      if (off) p.result = off;
      else if (tc.name === "find_urls") p.result = SEARCH_RESULTS([a.query, ...(a.queries || [])].join(" "));
      else if (tc.name === "read_page") p.result = [a.url, ...(a.urls || [])].filter(Boolean).map((u) => PAGES[u] || "Page not found.").join("\n\n");
      else {
        try { const g = await j("POST", `${BASE}/studio/tool`, { name: tc.name, arguments: tc.args || "{}", level: "off", approved: true }); p.result = g.output ?? ""; if (g.ok === false) p.status = "error"; }
        catch (e) { p.result = String(e.message).slice(0, 300); p.status = "error"; }
      }
      ai.parts.push(p);
    }
  }
  const res = { text: finalText, calls: allCalls.map((x) => ({ name: x.name, args: x.args })) };
  return { id, effort, fails: check(c, res), text: finalText, calls: res.calls.map((x) => x.name), promptTokens, rounds, reasoningChars: reasoning.length };
}

async function stability(pageState) {
  // Prefix reuse: turn N+1's request must start with turn N's request byte-for-byte, a typed draft
  // (speculative prefill / warm-up) must equal the real send, and the system prompt must not depend on chat state.
  const page = loadPage(structuredClone(pageState));
  const { ctx, call } = page;
  ctx.S.search = true; ctx.S.tools = true;
  const chat = { id: "s", title: "", t: Date.now(), msgs: [] }; ctx.chat = chat;
  const send = (text) => { chat.msgs.push(call("studioUserMessage", chat, text)); return JSON.stringify(call("requestBody", call("toolSchemas"), chat).messages); };
  const fails = [];
  const draft = JSON.stringify(call("requestBody", call("toolSchemas"), chat, "Explain tides").messages);
  const t1 = send("Explain tides");
  if (draft !== t1) fails.push("draft request differs from the real send");
  chat.msgs.push({ role: "assistant", parts: [{ type: "text", text: "Tides come from the Moon.", round: 0 }] });
  const t2 = send("What about the Sun?");
  if (!t2.startsWith(t1.slice(0, -1))) fails.push("turn 2 does not start with turn 1");
  chat.msgs.push({ role: "assistant", parts: [{ type: "tool", id: "c1", name: "find_urls", args: "{}", result: "1. x", round: 0 }, { type: "text", text: "The Sun too.", round: 1 }] });
  const t3 = send("ok thanks");
  if (!t3.startsWith(t2.slice(0, -1))) fails.push("turn 3 does not start with turn 2");
  const other = loadPage(structuredClone(pageState)); other.ctx.S.search = false; other.ctx.chat = { msgs: [] };
  other.ctx.S.quickAnswer = true; other.ctx.S.effort = "minimal";
  const otherSys = JSON.parse(JSON.stringify(other.call("requestBody", other.call("toolSchemas"), other.ctx.chat, "hi").messages))[0].content;
  if (JSON.parse(t1)[0].content !== otherSys) fails.push("system prompt depends on per-chat state or toggles");
  console.log(fails.length ? "STABILITY FAILED: " + fails.join("; ") : "STABILITY OK");
  process.exit(fails.length ? 1 : 0);
}

async function main() {
  if (args.selftest) return selftest();
  const info = await j("GET", `${BASE}/studio/tools`);
  const models = await j("GET", `${BASE}/v1/models`);
  const m = models.data[0];
  const P = await j("GET", `${BASE}/studio-assets/models.json`);
  const prof = P.profiles.find((p) => new RegExp(p.match, "i").test(`${m.id} ${m.family || ""}`));
  const preset = prof.presets.find((p) => p.id === "thinking");
  const vals = {}; for (const f of P.fields) vals[f.key] = preset[f.key] ?? f.default;
  const pageState = {
    S: { preset: "thinking", model: m.id, think: true, system: args.system || "", search: false, tools: false, quickAnswer: false, vals, effort: "high" },
    caps: Object.assign({ thinking: false, tools: false }, prof.capabilities, m.capabilities),
    TOOLS: info.tools, ctxLen: m.max_model_len || 65536, FIELDS: P.fields, profile: prof, model: m, busy: null, chat: null,
  };
  if (args.stability) return stability(pageState);
  const ids = (args.cases ? String(args.cases).split(",") : Object.keys(CASES));
  const efforts = String(args.effort || "minimal").split(",");
  const runs = Number(args.runs || 1);
  const out = args.out ? fs.createWriteStream(args.out, { flags: "a" }) : null;
  const tally = {};
  for (let k = 0; k < runs; k++) for (const effort of efforts) for (const id of ids) {
    let r;
    try { r = await runCase(id, effort, info, pageState); }
    catch (e) { r = { id, effort, fails: [`ERROR ${e.message.slice(0, 200)}`], text: "", calls: [] }; }
    const key = `${id}/${effort}`;
    (tally[key] ||= { pass: 0, n: 0 }).n++;
    if (!r.fails.length) tally[key].pass++;
    console.log(`${r.fails.length ? "FAIL" : "pass"} ${key} run${k + 1} tools=[${r.calls.join(",")}] ptok=${r.promptTokens ?? "?"} ${r.fails.join("; ")}`);
    if (args.verbose || r.fails.length) console.log("   > " + (r.text || "").slice(0, 400).replace(/\n/g, "\n   > "));
    out?.write(JSON.stringify({ ...r, html: path.relative(ROOT, HTML), at: new Date().toISOString() }) + "\n");
  }
  console.log("\nSUMMARY");
  for (const [k, v] of Object.entries(tally)) console.log(`${k.padEnd(14)} ${v.pass}/${v.n}`);
  out?.end();
}
main().catch((e) => { console.error(e); process.exit(1); });
