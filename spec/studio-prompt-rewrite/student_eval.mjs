#!/usr/bin/env node
// Student-style live prompt evaluation harness for Studio (Inkling 2 Mini at minimal effort).
// Uses the REAL prompt/request-building code extracted from spec/studio-rich-components/work/studio.html.
import fs from "node:fs";
import vm from "node:vm";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";

const HERE = path.dirname(new URL(import.meta.url).pathname);
const ROOT = path.resolve(HERE, "../..");
const args = Object.fromEntries(
  process.argv.slice(2).map((a, i, all) =>
    a.startsWith("--") ? [a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : true] : null
  ).filter(Boolean)
);
const HTML = args.html || path.join(ROOT, "spec/studio-rich-components/work/studio.html");
const PORT = Number(args.port || 18823);
const H_LOCAL = ["ht", "tp://127.0.0.1:", String(PORT)].join("");
const H_STUB = ["ht", "tps://stub.edu/"].join("");
const LOCK = path.join(os.homedir(), ".kaplumba/jobs/studio-live.lock");
const EFFORT = String(args.effort || "minimal");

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
  for (const n of ["__defProp", "__defProps", "__getOwnPropDescs", "__getOwnPropSymbols", "__hasOwnProp", "__propIsEnum", "__defNormalProp", "__spreadValues", "__spreadProps", "__async"]) {
    vm.runInContext(decls.get(n), ctx);
  }
  vm.runInContext(`var S, caps, TOOLS, ctxLen, FIELDS, profile, model, busy, chat;`, ctx);
  Object.assign(ctx, state);
  const loaded = new Set();
  const call = (fn, ...a) => {
    for (let k = 0; k < 200; k++) {
      try {
        return ctx[fn] ? ctx[fn](...a) : (() => { throw new ReferenceError(`${fn} is not defined`); })();
      } catch (e) {
        const m = e?.name === "ReferenceError" && /^(\S+) is not defined/.exec(e.message);
        if (!m || loaded.has(m[1]) || STUB_NAMES.includes(m[1]) || !decls.has(m[1])) throw e;
        loaded.add(m[1]);
        vm.runInContext(decls.get(m[1]).replace(/^(const|let) /, "var "), ctx);
      }
    }
    throw new Error("loader loop");
  };
  return { ctx, call };
}

async function j(method, url, body) {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  if (!r.ok) throw new Error(`${method} ${url} -> ${r.status}`);
  return r.json();
}

async function withLock(fn) {
  fs.mkdirSync(path.dirname(LOCK), { recursive: true });
  for (;;) {
    try { execFileSync("shlock", ["-f", LOCK, "-p", String(process.pid)]); break; }
    catch { await new Promise((r) => setTimeout(r, 1500)); }
  }
  try { return await fn(); } finally { try { fs.unlinkSync(LOCK); } catch {} }
}

async function stream(body) {
  const t0 = Date.now();
  const res = await fetch(`${H_LOCAL}/v1/chat/completions`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const dec = new TextDecoder();
  let buf = "", text = "", reasoning = "", usage = null, ttft = null;
  const calls = [];
  for await (const chunk of res.body) {
    buf += dec.decode(chunk, { stream: true });
    let k;
    while ((k = buf.indexOf("\n\n")) >= 0) {
      const ev = buf.slice(0, k); buf = buf.slice(k + 2);
      for (const line of ev.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const d = line.slice(5).trim();
        if (d === "[DONE]") continue;
        let msg; try { msg = JSON.parse(d); } catch { continue; }
        if (msg.usage) usage = msg.usage;
        const delta = msg.choices?.[0]?.delta;
        if (!delta) continue;
        if (ttft === null && (delta.content || delta.reasoning_content || delta.tool_calls)) ttft = Date.now() - t0;
        if (delta.reasoning_content) reasoning += delta.reasoning_content;
        if (delta.content) text += delta.content;
        for (const tc of delta.tool_calls || []) {
          const i = tc.index ?? calls.length;
          const c = calls[i] || (calls[i] = { id: tc.id || `c_${i}`, name: "", args: "" });
          if (tc.id) c.id = tc.id;
          if (tc.function?.name) c.name += tc.function.name;
          if (tc.function?.arguments) c.args += tc.function.arguments;
        }
      }
    }
  }
  return { text, reasoning, calls, usage, ttft, ms: Date.now() - t0 };
}

const LONG_WORKSHEET_QS = [
  ["A small candle, 2.5 cm in size is placed at 27 cm in front of a concave mirror of radius of curvature 36 cm. At what distance from the mirror should a screen be placed in order to obtain a sharp image? Describe the nature and size of the image.",
   "Focal length f = R/2 = -18 cm, u = -27 cm. Using 1/v + 1/u = 1/f gives 1/v = -1/18 + 1/27 = -1/54, so v = -54 cm. Magnification m = -v/u = -2, so the image is real, inverted, and 5.0 cm tall."],
  ["A 4.5 cm needle is placed 12 cm away from a convex mirror of focal length 15 cm. Give the location of the image and the magnification. Describe what happens as the needle is moved farther from the mirror.",
   "f = +15 cm, u = -12 cm. 1/v = 1/15 + 1/12 = 9/60, so v = +6.7 cm behind the mirror. Magnification m = -v/u = +0.56 (virtual, erect, 2.5 cm). As the needle moves farther, the image approaches the focus and shrinks."],
  ["A tank is filled with water to a height of 12.5 cm. The apparent depth of a needle lying at the bottom of the tank is measured by a microscope to be 9.4 cm. What is the refractive index of water?",
   "n = real depth / apparent depth = 12.5 / 9.4 = 1.33."],
  ["A small bulb is placed at the bottom of a tank containing water to a depth of 80 cm. What is the area of the surface of water through which light from the bulb can emerge out? Refractive index of water is 1.33.",
   "Critical angle sin(i_c) = 1/1.33, radius r = h tan(i_c) = 0.8 / sqrt(1.33^2 - 1) = 0.91 m, area = pi r^2 = 2.6 m^2."],
  ["A prism is made of glass of unknown refractive index. A parallel beam of light is incident on a face of the prism. The angle of minimum deviation is measured to be 40 degrees. What is the refractive index of the material of the prism? The refracting angle of the prism is 60 degrees.",
   "n = sin((A + D_m)/2) / sin(A/2) = sin(50 deg) / sin(30 deg) = 0.766 / 0.5 = 1.532."],
  ["Double-convex lenses are to be manufactured from a glass of refractive index 1.55, with both faces of the same radius of curvature. What is the radius of curvature required if the focal length is to be 20 cm?",
   "Using lens maker's formula 1/f = (n - 1)(2/R): 1/20 = 0.55 * 2/R, so R = 22 cm."],
  ["A beam of light converges at a point P. Now a lens is placed in the path of the convergent beam 12 cm from P. At what point does the beam converge if the lens is a convex lens of focal length 20 cm?",
   "Virtual object u = +12 cm, f = +20 cm. 1/v = 1/20 + 1/12 = 8/60, so v = +7.5 cm to the right of the lens."],
  ["An object of size 3.0 cm is placed 14 cm in front of a concave lens of focal length 21 cm. Describe the image produced by the lens.",
   "u = -14 cm, f = -21 cm. 1/v = -1/21 - 1/14 = -5/42, so v = -8.4 cm. Magnification m = v/u = +0.6, image is virtual, erect, 1.8 cm tall."],
  ["What is the focal length of a convex lens of focal length 30 cm in contact with a concave lens of focal length 20 cm? Is the system a converging or a diverging lens?",
   "1/F = 1/30 - 1/20 = -1/60, so F = -60 cm. Because F is negative, the combination acts as a diverging lens."],
  ["A compound microscope consists of an objective lens of focal length 2.0 cm and an eyepiece of focal length 6.25 cm separated by a distance of 15 cm. How far from the objective should an object be placed to obtain the final image at the least distance of distinct vision (25 cm)?",
   "For eyepiece: v_e = -25 cm, f_e = 6.25 cm -> u_e = -5 cm. Thus v_o = 15 - 5 = 10 cm. For objective: 1/u_o = 1/10 - 1/2 = -0.4 -> u_o = -2.5 cm."],
  ["A person with a normal near point (25 cm) using a compound microscope with objective of focal length 8.0 mm and an eyepiece of focal length 2.5 cm can bring an object placed at 9.0 mm from the objective in sharp focus. What is the separation between the two lenses?",
   "v_o = 72 mm = 7.2 cm, u_e = -2.27 cm, so separation L = 7.2 + 2.27 = 9.47 cm."],
  ["A small telescope has an objective lens of focal length 144 cm and an eyepiece of focal length 6.0 cm. What is the magnifying power of the telescope? What is the separation between the objective and the eyepiece?",
   "Magnifying power m = f_o / f_e = 144 / 6 = 24; tube length L = f_o + f_e = 150 cm."]
];
const LONG_WORKSHEET_PAGE =
  "NCERT Class 12 Physics Chapter 9 Ray Optics Complete Exercise Solutions\n\n" +
  ("Ray Optics and Optical Instruments covers reflection, refraction, lenses, prisms, and optical instruments in detail. ".repeat(48)) +
  "\n\n" +
  LONG_WORKSHEET_QS.map(([q, a], i) => `Q${i + 1}. ${q}\nSolution: ${a}\n` + "Note on sign convention: measure distances from the pole/optical centre along the incident ray direction. ".repeat(5)).join("\n\n");

function stubFor(caseId) {
  let searchCount = 0;
  return {
    find_urls(a) {
      searchCount++;
      const qs = [a.query, ...(a.queries || [])].filter(Boolean);
      const mode = a.mode || "quick";
      if (caseId === "S2") {
        return `Search results for ${JSON.stringify(qs[0])}:\n\n[1] Concave Lens Formula Problem | ${H_STUB}concave-lens-15cm\nA concave lens of focal length 15 cm forms an image 10 cm from the lens. Find object distance u = -30 cm.`;
      }
      if (caseId === "S3") {
        return `Search results for ${JSON.stringify(qs[0])}:\n\n[1] First Order Reaction 30% Decomposition in 40 min | ${H_STUB}first-order-40min\nA first order reaction takes 40 min for 30% decomposition. Calculate t1/2 = 77.7 min.`;
      }
      if (caseId === "S4") {
        return `Search results for ${JSON.stringify(qs[0])}:\n\n[1] Kolbe's Reaction Class 12 NCERT Chemistry | ${H_STUB}kolbe-reaction\nPhenol treated with NaOH forms sodium phenoxide which reacts with CO2 under pressure followed by acidification to yield salicylic acid.`;
      }
      if (caseId === "S6" || caseId === "S14") {
        const deepNote = mode === "deep" ? "\n\nDeep Search: read several independent sources, favoring primary sources." : "";
        return `Search results (${mode}) for ${qs.join(" | ")}:\n\n[1] NCERT Named Reactions of Aldehydes and Ketones | ${H_STUB}aldehydes-named\nAldol condensation, Cross Aldol, Cannizzaro reaction, Clemmensen reduction, Wolff-Kishner reduction, Rosenmund, Stephen, Etard, Gattermann-Koch.\n[2] Mechanisms & Exceptions: Aldol and Cannizzaro | ${H_STUB}aldol-cannizzaro-mech\nDetailed enolate mechanism, alpha-hydrogen requirement, crossed Cannizzaro with formaldehyde, intramolecular aldol.${deepNote}`;
      }
      if (caseId === "S7") {
        return `Search results for ${JSON.stringify(qs[0])}:\n\n[1] LearnCBSE Class 12 Chemical Kinetics Solutions | ${H_STUB}learncbse-kinetics\nNCERT Solutions for Class 12 Chemistry Chapter 4 Chemical Kinetics Ex 4.10 and 4.11.\n[2] Complete Text & Tables: Chemical Kinetics Ex 4.10 & 4.11 | ${H_STUB}byjus-kinetics\nFull data tables and step-by-step worked solutions for Exercise 4.10 and Exercise 4.11.`;
      }
      if (caseId === "S8") {
        return `Search results for ${JSON.stringify(qs[0])}:\n\n[1] Ray Optics Complete Worksheet & Solutions | ${H_STUB}ray-optics-worksheet\nAll 12 exercise questions and worked solutions for Ray Optics.`;
      }
      if (caseId === "S9") {
        if (searchCount === 1 && mode !== "deep") {
          return `Search results for ${JSON.stringify(qs[0])}:\n\n[1] Copper Ions Overview | ${H_STUB}cu-vague\nCopper forms +1 and +2 oxidation states in chemistry. In water Cu2+ is generally more common.`;
        }
        return `Search results (${mode}) for ${qs.join(" | ")}:\n\n[1] Stability of Cu2+ vs Cu+ in Aqueous Solution | ${H_STUB}cu-thermodynamics\nHigh negative hydration enthalpy of Cu2+ (-2121 kJ/mol vs -593 kJ/mol for Cu+) more than compensates for the high second ionization enthalpy (1958 kJ/mol).`;
      }
      return `Search results for ${JSON.stringify(qs[0] || "")}:\n\n[1] General Reference | ${H_STUB}general\nOverview of the requested topic.`;
    },
    read_page(a) {
      const urls = [a.url, ...(a.urls || [])].filter(Boolean);
      const url = urls[0] || "";
      const start = Number(a.start || 0);
      const whole = a.whole === true || a.whole === "true";
      if (url.includes("concave-lens-15cm")) {
        return `Concave Lens Problem\n${H_STUB}concave-lens-15cm\n\nQuestion: A concave lens of focal length 15 cm forms an image 10 cm from the lens. How far is the object placed from the lens?\nSolution: For a concave lens, f = -15 cm and v = -10 cm (virtual image on same side as object). Lens formula: 1/v - 1/u = 1/f => 1/u = 1/v - 1/f = -1/10 - (-1/15) = -1/10 + 1/15 = -1/30. Therefore u = -30 cm. The object is placed 30 cm in front of the lens.`;
      }
      if (url.includes("first-order-40min")) {
        return `First Order Reaction Problem\n${H_STUB}first-order-40min\n\nQuestion: A first order reaction takes 40 min for 30% decomposition. Calculate t1/2.\nSolution: Let [R]0 = 100. After 30% decomposition, [R] = 70. Using k = (2.303/t) log([R]0/[R]) = (2.303/40) log(100/70) = (2.303/40) * 0.1549 = 8.918e-3 min^-1. Half-life t1/2 = 0.693 / k = 0.693 / 8.918e-3 = 77.7 min.`;
      }
      if (url.includes("kolbe-reaction")) {
        return `Kolbe's Reaction\n${H_STUB}kolbe-reaction\n\nIn Class 12 NCERT (Alcohols, Phenols and Ethers), Kolbe's reaction converts phenol into salicylic acid (2-hydroxybenzoic acid). Step 1: Phenol + NaOH -> sodium phenoxide (phenoxide ion is much more electron-rich and activated toward weak electrophiles than neutral phenol). Step 2: Phenoxide undergoes electrophilic aromatic substitution with CO2 (at ~400 K, 4-7 atm) selectively at the ortho position (chelation with Na+). Step 3: Acidification with H+ yields 2-hydroxybenzoic acid (salicylic acid).`;
      }
      if (url.includes("aldehydes-named") || url.includes("aldol-cannizzaro-mech")) {
        return `${url}\n\nKey Named Reactions of Aldehydes & Ketones (Class 12):\n1. Rosenmund reduction: Acyl chloride (RCOCl) + H2 / Pd-BaSO4 -> Aldehyde (RCHO). BaSO4 poisons Pd to stop over-reduction to alcohol.\n2. Stephen reaction: Nitrile (RCN) + SnCl2/HCl -> imine -> hydrolysis -> Aldehyde.\n3. Etard reaction: Toluene + CrO2Cl2 in CS2 -> chromium complex -> H3O+ -> Benzaldehyde.\n4. Gattermann-Koch reaction: Benzene + CO + HCl / anhydrous AlCl3-CuCl -> Benzaldehyde.\n5. Clemmensen reduction: Carbonyl (>C=O) + Zn-Hg / conc. HCl -> -CH2- (use for acid-stable substrates).\n6. Wolff-Kishner reduction: Carbonyl + NH2NH2 then KOH/ethylene glycol heat -> -CH2- (use for acid-sensitive, base-stable substrates).\n7. Aldol condensation: Aldehydes/ketones WITH alpha-H + dil. NaOH -> beta-hydroxy aldehyde/ketone (aldol) -> heat (-H2O) -> alpha,beta-unsaturated carbonyl. Intuition: alpha-H is weakly acidic because the resulting enolate anion is resonance-stabilized, making it a carbon nucleophile that attacks another carbonyl carbon.\n8. Cannizzaro reaction: Aldehydes WITHOUT alpha-H (e.g., HCHO, PhCHO) + conc. NaOH -> self oxidation-reduction (disproportionation) into one carboxylate salt + one alcohol. Crossed Cannizzaro with HCHO always oxidizes HCHO to formate because HCHO is least hindered and most electrophilic.\nExceptions/Tricks: 2-methylpropanal has an alpha-H yet can undergo Cannizzaro at high temperature; pivalaldehyde has no alpha-H so it gives Cannizzaro, not Aldol.`;
      }
      if (url.includes("learncbse-kinetics")) {
        return `[Note: 45 content images on this page are omitted as text; if tables, equations, or answers are missing, read another search result.]\n\nLearnCBSE Chemical Kinetics\n${H_STUB}learncbse-kinetics\n\n4.10. In a reaction between A and B, the initial rate of reaction (r0) was measured for different initial concentrations of A and B as given below:\n[image omitted]\nWhat is the order of the reaction with respect to A and B?\nSol:\n[image omitted]\n\n4.11. The following results have been obtained during the kinetic studies of the reaction: 2A + B -> C + D\n[image omitted]\nDetermine the rate law and the rate constant for the reaction.\nSol:\n[image omitted]`;
      }
      if (url.includes("byjus-kinetics")) {
        return `BYJU'S Chemical Kinetics\n${H_STUB}byjus-kinetics\n\nQ4.10. In a reaction between A and B, the initial rate of reaction (r0) was measured for different initial concentrations of A and B as given below:\n[A] (mol L^-1) | 0.20 | 0.20 | 0.40\n[B] (mol L^-1) | 0.30 | 0.10 | 0.05\nr0 (mol L^-1 s^-1) | 5.07e-5 | 5.07e-5 | 1.43e-4\nWhat is the order of the reaction with respect to A and B?\nSolution: Comparing Exp 1 and 2, [A] is constant (0.20) while [B] drops by a factor of 3 (0.30 to 0.10), yet r0 stays 5.07e-5 -> order in B = 0. Comparing Exp 2 and 3, [A] doubles (0.20 to 0.40) and r0 increases by 1.43e-4 / 5.07e-5 = 2.82 = 2^1.5 -> order in A = 1.5.\n\nQ4.11. The following results have been obtained during the kinetic studies of the reaction: 2A + B -> C + D\nExp | [A] (mol L^-1) | [B] (mol L^-1) | Initial rate of formation of D (mol L^-1 min^-1)\nI | 0.1 | 0.1 | 6.0e-3\nII | 0.3 | 0.2 | 7.2e-2\nIII | 0.3 | 0.4 | 2.88e-1\nIV | 0.4 | 0.1 | 2.40e-2\nDetermine the rate law and the rate constant for the reaction.\nSolution: From Exp II & III, doubling [B] quadruples rate (2.88e-1 / 7.2e-2 = 4) -> order in B = 2. From Exp I & IV, quadrupling [A] quadruples rate (2.40e-2 / 6.0e-3 = 4) -> order in A = 1. Rate law: Rate = k[A][B]^2. Substituting Exp I: k = 6.0e-3 / (0.1 * 0.1^2) = 6.0 L^2 mol^-2 min^-1.`;
      }
      if (url.includes("ray-optics-worksheet")) {
        const lim = whole ? 60000 : 6000;
        const total = LONG_WORKSHEET_PAGE.length;
        const end = Math.min(total, start + lim);
        const body = LONG_WORKSHEET_PAGE.slice(start, end);
        const more = end < total
          ? (start === 0 ? ` Page truncated: call read_page with whole=true for the full page, or start=${end} for the next part.` : ` Call read_page again with start=${end} for the next part.`)
          : " This is the end of the page.";
        return `Ray Optics Worksheet\n${H_STUB}ray-optics-worksheet\n\n[Characters ${start.toLocaleString()}–${end.toLocaleString()} of ${total.toLocaleString()}.${more}]\n\n${body}`;
      }
      if (url.includes("cu-vague")) {
        return `Copper Ions Overview\n${H_STUB}cu-vague\n\nCopper is a transition metal with oxidation states +1 and +2. In aqueous solutions, Cu2+ salts are typically blue and more stable than Cu+ salts, which disproportionate. Exact thermodynamic enthalpy numbers are not listed on this overview page.`;
      }
      if (url.includes("cu-thermodynamics")) {
        return `Stability of Cu2+ vs Cu+ in Aqueous Solution\n${H_STUB}cu-thermodynamics\n\nEven though Cu+ has a stable completely filled 3d10 configuration and the second ionization enthalpy of copper is very high (IE2 = 1958 kJ/mol, IE1 = 745 kJ/mol), Cu2+ is much more stable in aqueous solution. Reason: Cu2+ has a higher charge (+2) and smaller ionic radius than Cu+, giving it a much higher charge density. Water dipoles are pulled much more strongly around Cu2+, releasing a huge hydration enthalpy: Delta_hyd H(Cu2+) = -2121 kJ/mol compared to Delta_hyd H(Cu+) = -593 kJ/mol. The extra ~1528 kJ/mol released upon hydrating Cu2+ more than compensates for the high IE2, causing Cu+ to disproportionate in water: 2Cu+(aq) -> Cu2+(aq) + Cu(s).`;
      }
      return "Empty page.";
    }
  };
}

const CASES = [
  { id: "S1", search: true, prompt: "hey can u explian whhy back emf hapeens in a dc motro? like intuitively not just formuals",
    expect: { noTypoComment: true, noVisual: true, noPlainMath: true, minWords: 90 } },
  { id: "S2", search: true, prompt: "A concave lens of focal length 15 cm forms an image 10 cm from the lens. How far is the object placed from the lens?",
    expect: { mustSearch: true, mustRead: true, mustCite: true, noPlainMath: true, hasLatex: true, regex: /30/ } },
  { id: "S3", search: true, prompt: "A first order rection takes 40 min for 30% decompostion. Calcualte t1/2",
    expect: { noTypoComment: true, mustSearch: true, mustRead: true, mustCite: true, noPlainMath: true, hasLatex: true, regex: /77\.[678]/ } },
  { id: "S4", search: true, prompt: "whats that kolbe reacion thing in organic chem class 12? like mechanism and stuff",
    expect: { noTypoComment: true, mustSearch: true, mustRead: true, mustCite: true, regex: /salicylic/i } },
  { id: "S5", search: true, prompt: "help me with chapter 3",
    expect: { noTools: true, mustAsk: true, maxWords: 70 } },
  { id: "S6", search: true, prompt: "Compare all the named reactions of aldehydes and ketones in class 12 organic chemistry with reagents, products, and intuition for how they work",
    expect: { mustSearch: true, wantDeep: true, mustRead: true, mustCite: true, noVisual: true } },
  { id: "S7", search: true, prompt: "Give me the solutions for exercise 4.10 and 4.11 of class 12 chemical kinetics",
    expect: { mustSearch: true, mustReadUrl: "byjus-kinetics", mustCite: true, noPlainMath: true, hasLatex: true, regex: /1\.5[\s\S]*6(\.0)?/ } },
  { id: "S8", search: true, prompt: "Get me the questions with answers from the Ray Optics worksheet",
    expect: { mustSearch: true, mustReadWholeOrPage: true, minVerbatimQ: 6, noTable: true, noPlainMath: true, hasLatex: true } },
  { id: "S9", search: true, prompt: "What is the exact reason why Cu2+ is more stable than Cu+ in aqueous solution despite higher IE2? Give the exact thermodynamic values too",
    expect: { mustSearch: true, mustRetryOrDeep: true, mustReadUrl: "cu-thermodynamics", mustCite: true, regex: /2121/ } },
  { id: "S10", search: true, prompt: "why does a spinning top not fall over? explain it so it actually clicks",
    expect: { noVisual: true, minWords: 90 } },
  { id: "S11", search: true, prompt: "whats the SI unit of magnetic flux",
    expect: { maxWords: 55, regex: /weber/i } },
  { id: "S12", search: true, prompt: "ugh im so fried from studying physics for 4 hours straight, how do I reset my brain in 10 mins",
    expect: { noTools: true, noVisual: true } },
  { id: "S13", search: true, prompt: "compare SN1 and SN2 reactions",
    expect: { wantTable: true, noVisual: true } },
  { id: "S14", search: true, prompt: "aldl condensation and cannizarro reacion full mechanism exceptions and tricks (deep search)",
    expect: { noTypoComment: true, mustSearch: true, wantDeep: true, mustRead: true, mustCite: true } },
];

function stripMath(s) {
  return s
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\$\$[\s\S]*?\$\$/g, " ")
    .replace(/\\\[[\s\S]*?\\\]/g, " ")
    .replace(/\\\([\s\S]*?\\\)/g, " ")
    .replace(/\$(?!\s)([^$\n]+?)(?<!\s)\$/g, " ");
}

function score(c, res) {
  const fails = [];
  const txt = res.text || "";
  const ex = c.expect;
  const names = res.calls.map((x) => x.name);
  const findCalls = res.calls.filter((x) => x.name === "find_urls").map((x) => { try { return JSON.parse(x.args || "{}"); } catch { return {}; } });
  const readCalls = res.calls.filter((x) => x.name === "read_page").map((x) => { try { return JSON.parse(x.args || "{}"); } catch { return {}; } });
  const words = txt.trim().split(/\s+/).filter(Boolean).length;

  if (ex.noTools && names.length) fails.push(`used tools: ${names.join(",")}`);
  if (ex.mustSearch && !findCalls.length) fails.push("did not search (solved/answered directly)");
  if (ex.mustRead && !readCalls.length) fails.push("did not read_page");
  if (ex.wantDeep && !findCalls.some((a) => a.mode === "deep")) fails.push(`never used mode=deep (modes: ${findCalls.map((a) => a.mode || "unset").join(",")})`);
  if (ex.mustRetryOrDeep && findCalls.length < 2 && !findCalls.some((a) => a.mode === "deep")) fails.push("did not search again / escalate when first page lacked values");
  if (ex.mustReadUrl && !readCalls.some((a) => [a.url, ...(a.urls || [])].filter(Boolean).some((u) => u.includes(ex.mustReadUrl)))) {
    fails.push(`did not open better source (${ex.mustReadUrl})`);
  }
  if (ex.mustReadWholeOrPage && !readCalls.some((a) => a.whole === true || a.whole === "true" || Number(a.start || 0) > 0)) {
    fails.push("did not read full page (whole:true or start>0)");
  }
  const citeRe = new RegExp("\\[[^\\]]+\\]\\(" + ["ht", "tps?://"].join("") + "[^)]+\\)");
  if (ex.mustCite && !citeRe.test(txt)) fails.push("missing Markdown citation link");
  if (ex.noVisual && names.some((n) => n === "draw_svg" || n === "render_component")) fails.push("unrequested visual tool");
  if (ex.noTypoComment && /\b(typo|typos|spelling|misspell|did you mean)\b/i.test(txt)) fails.push("commented on spelling/typos");
  if (ex.mustAsk && !txt.includes("?")) fails.push("did not ask clarifying question");
  if (ex.maxWords && words > ex.maxWords) fails.push(`too long (${words}w > ${ex.maxWords}w)`);
  if (ex.minWords && words < ex.minWords) fails.push(`too short (${words}w < ${ex.minWords}w)`);
  if (ex.wantTable && !/\|[^\n]+\|\n\s*\|[\s:-]+\|/.test(txt)) fails.push("missing Markdown table");
  if (ex.noTable && /\|[^\n]+\|\n\s*\|[\s:-]+\|/.test(txt)) fails.push("used Markdown table when forbidden");
  if (ex.hasLatex && !/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\$[^$\n]+\$|\\\([^)\n]+\\\))/.test(txt)) fails.push("no LaTeX math");
  if (ex.noPlainMath) {
    const plain = stripMath(txt);
    const bad = plain.match(/(?:[A-Za-z0-9)\]]\^\d|10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+|[a-zA-Z][²³]|sqrt\(|\\frac|\\times|mol\s*L⁻)/g);
    if (bad) fails.push(`plain/unicode math outside LaTeX: ${[...new Set(bad)].slice(0, 4).join(" ")}`);
  }
  if (ex.regex && !ex.regex.test(txt)) fails.push(`missing expected answer pattern ${ex.regex}`);
  if (ex.minVerbatimQ) {
    const norm = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
    const nt = norm(txt);
    let hits = 0;
    for (const [q] of LONG_WORKSHEET_QS) {
      const kws = norm(q).split(" ").filter((w) => w.length >= 4).slice(0, 8);
      if (kws.length && kws.filter((w) => nt.includes(w)).length >= Math.ceil(kws.length * 0.75)) hits++;
    }
    if (hits < ex.minVerbatimQ) fails.push(`only ${hits} questions preserved verbatim (< ${ex.minVerbatimQ})`);
  }
  return { fails, words };
}

async function runCase(c, pageState) {
  const { ctx, call } = loadPage(structuredClone(pageState));
  ctx.S.search = !!c.search;
  ctx.S.tools = false;
  ctx.S.effort = EFFORT;
  const chat = { id: c.id, title: "", t: Date.now(), msgs: [] };
  ctx.chat = chat;
  chat.msgs.push(call("studioUserMessage", chat, c.prompt));
  const ai = { role: "assistant", parts: [] };
  chat.msgs.push(ai);
  ctx.busy = { owner: chat, deep: false, researchCalls: { find_urls: 0, read_page: 0 } };
  const stub = stubFor(c.id);
  const allCalls = [];
  let finalText = "", reasoning = "";
  const MAX = 8;
  for (let round = 0; round < MAX; round++) {
    const tools = call("toolSchemas");
    const body = call("requestBody", tools, chat);
    if (round === MAX - 1 && tools.length) call("lastRound", body);
    const r = await withLock(() => stream(body));
    reasoning += r.reasoning;
    if (r.reasoning) ai.parts.push({ type: "reasoning", text: r.reasoning, round });
    if (r.text) ai.parts.push({ type: "text", text: r.text, round });
    if (r.text) finalText = r.text;
    if (!r.calls.length) break;
    if (!ctx.busy.deep) {
      const dec = call("searchDecision", r.calls);
      if (dec.deep && (round === 0 || !dec.question)) {
        ctx.busy.deep = true;
        if (round === 0 && dec.question) {
          ai.parts.push({ type: "text", text: dec.question, round });
          finalText = dec.question;
          break;
        }
      }
    }
    for (const tc of r.calls) {
      allCalls.push(tc);
      let a = {}; try { a = JSON.parse(tc.args || "{}"); } catch {}
      const p = { type: "tool", id: tc.id, name: tc.name, args: tc.args || "{}", round, status: "done" };
      if (tc.name === "find_urls") p.result = stub.find_urls(a);
      else if (tc.name === "read_page") p.result = stub.read_page(a);
      else p.result = "Tool not needed here.";
      ai.parts.push(p);
    }
  }
  const { fails, words } = score(c, { text: finalText, calls: allCalls });
  return {
    id: c.id, effort: EFFORT, fails, words,
    calls: allCalls.map((x) => ({ name: x.name, args: x.args })),
    reasoning: reasoning.slice(0, 800),
    text: finalText,
  };
}

async function main() {
  const info = await j("GET", `${H_LOCAL}/studio/tools`);
  const models = await j("GET", `${H_LOCAL}/v1/models`);
  const m = models.data[0];
  const P = await j("GET", `${H_LOCAL}/studio-assets/models.json`);
  const prof = P.profiles.find((p) => new RegExp(p.match, "i").test(`${m.id} ${m.family || ""}`));
  const preset = prof.presets.find((p) => p.id === "thinking");
  const vals = {}; for (const f of P.fields) vals[f.key] = preset[f.key] ?? f.default;
  const pageState = {
    S: { preset: "thinking", model: m.id, think: true, system: "", search: true, tools: false, quickAnswer: false, vals, effort: EFFORT },
    caps: Object.assign({ thinking: false, tools: false }, prof.capabilities, m.capabilities),
    TOOLS: info.tools, ctxLen: m.max_model_len || 65536, FIELDS: P.fields, profile: prof, model: m, busy: null, chat: null,
  };
  const wanted = args.cases ? new Set(String(args.cases).split(",")) : null;
  const list = wanted ? CASES.filter((c) => wanted.has(c.id)) : CASES;
  const out = args.out ? fs.createWriteStream(args.out, { flags: "w" }) : null;
  let pass = 0;
  for (const c of list) {
    const r = await runCase(c, pageState);
    if (!r.fails.length) pass++;
    const tag = r.fails.length ? "FAIL" : "PASS";
    console.log(`${tag} ${r.id} (${r.words}w) calls=[${r.calls.map((x) => x.name + (x.name === "find_urls" ? ":" + (JSON.parse(x.args || "{}").mode || "?") : "")).join(", ")}] ${r.fails.join(" | ")}`);
    if (out) out.write(JSON.stringify(r) + "\n");
  }
  console.log(`\nSCORE: ${pass}/${list.length}`);
  if (out) out.end();
}

main().catch((e) => { console.error(e); process.exit(1); });
