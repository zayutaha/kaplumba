#!/usr/bin/env node
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const HERE = path.dirname(new URL(import.meta.url).pathname);

function resolveHtmlPath(argv) {
  const idx = argv.indexOf("--html");
  if (idx >= 0 && argv[idx + 1]) return path.resolve(argv[idx + 1]);
  if (process.env.STUDIO_HTML) return path.resolve(process.env.STUDIO_HTML);
  const direct = path.join(HERE, "studio.html");
  if (fs.existsSync(direct)) return direct;
  return path.join(HERE, "work/studio.html");
}

const HTML_PATH = resolveHtmlPath(process.argv.slice(2));
const ASSETS_DIR = path.join(os.homedir(), ".kaplumba/bin/stack-s93/root/server/studio-assets");
const CHROME_BIN = process.env.CHROME_BIN || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const FALLBACK_MODELS_JSON = {
  fields: [
    { key: "temperature", label: "Temperature", min: 0, max: 2, step: 0.05, default: 1.0 },
    { key: "top_p", label: "Top P", min: 0.05, max: 1, step: 0.01, default: 1.0 },
    { key: "top_k", label: "Top K", min: 0, max: 200, step: 1, int: true, off: 0, default: 50 },
    { key: "max_tokens", label: "Max Tokens", min: 256, max: "context", step: 256, int: true, default: 32768 }
  ],
  profiles: [{
    name: "Inkling 2",
    match: "inkling",
    capabilities: { thinking: true, tools: true },
    reasoning: {
      default: "high",
      efforts: [
        { id: "instant", label: "Instant" },
        { id: "low", label: "Low" },
        { id: "high", label: "High" }
      ],
      effortLine: "Thinking effort level: [^<]*"
    },
    presets: [
      { id: "thinking", label: "Thinking (recommended)", pair: "inkling", thinking: true, temperature: 1.0, top_p: 1.0, top_k: 50 },
      { id: "instant", label: "Instant", pair: "inkling", thinking: false, temperature: 1.0, top_p: 1.0, top_k: 50 }
    ]
  }]
};

function mimeType(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  return {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".webp": "image/webp",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml"
  }[ext] || "application/octet-stream";
}

function makeAssignments(topic, decision) {
  const rows = decision
    ? [
        ["Write Concurrency & Locking", `Analyze multi-writer concurrency and lock contention in ${topic}.`],
        ["Analytical Scan Throughput", `Benchmark columnar scan and aggregation speed in ${topic}.`],
        ["Memory & Cache Footprint", `Measure RAM ceiling, buffer pool sizing, and spill behavior in ${topic}.`],
        ["Failure Modes & Durability", `Inspect crash recovery, WAL durability, and corruption cases in ${topic}.`],
        ["SQL Dialect & Ecosystem", `Evaluate SQL feature coverage, bindings, and migration costs in ${topic}.`],
        ["Counter-Benchmarks & Skepticism", `Review critical benchmarks and workloads where each option loses in ${topic}.`]
      ]
    : [
        ["Q8 Quantization Mechanics", `Investigate per-block int8 KV storage layout and scaling behavior in ${topic}.`],
        ["Long-Context Recall Accuracy", `Measure needle-in-haystack and reasoning accuracy retention for ${topic}.`],
        ["Prefill & Decode Bandwidth", `Evaluate memory bandwidth savings and throughput limits for ${topic}.`],
        ["Tail-Context Degradation Risks", `Identify edge cases, outlier heads, and attention drift under ${topic}.`],
        ["Memory Governor & Admission", `Examine slot allocation, headroom checks, and slimming interactions in ${topic}.`],
        ["Alternative Cache Policies", `Compare Q8 lossless-window designs against eviction and fp16 baselines for ${topic}.`]
      ];
  return rows.map(([title, objective], i) => ({
    title,
    objective,
    boundaries: `Focus solely on ${title.toLowerCase()} without overlapping other briefs.`,
    dependencies: "Independent",
    evidence_tests: [`Read primary benchmarks or docs for ${title.toLowerCase()}`],
    deliverable: `${title} findings`,
    effort_range: "2-4 searches"
  }));
}

function startMockServer(htmlPath) {
  const htmlBytes = fs.readFileSync(htmlPath);
  const state = {
    kvFormat: "int8",
    backend: "splash",
    maxContext: 131072,
    concurrentResearchers: 0,
    maxObservedConcurrent: 0,
    holdWorker2Gate: null,
    worker2HeldOnce: false,
    triggerDecisionExtensionOnce: true,
    decisionExtended: false,
    conflictRecheckSeen: false,
    normalRequests: 0
  };

  const server = http.createServer(async (req, res) => {
    const urlPath = new URL(req.url, "http://127.0.0.1").pathname;
    if (req.method === "GET" && urlPath === "/") {
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(htmlBytes);
      return;
    }
    if (req.method === "GET" && urlPath.startsWith("/studio-assets/")) {
      const rel = urlPath.slice("/studio-assets/".length).replace(/^\/+/, "");
      const candidate = path.resolve(ASSETS_DIR, rel);
      if (candidate.startsWith(ASSETS_DIR) && fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
        res.writeHead(200, { "Content-Type": mimeType(candidate) });
        fs.createReadStream(candidate).pipe(res);
        return;
      }
      if (rel === "models.json") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify(FALLBACK_MODELS_JSON));
        return;
      }
      if (rel === "compat.js" || rel === "widgets.js") {
        res.writeHead(200, { "Content-Type": "application/javascript" });
        res.end(rel === "widgets.js" ? "window.StudioWidgets = { fill: () => false, textFor: () => '' };" : "");
        return;
      }
      if (rel === "widgets.css") {
        res.writeHead(200, { "Content-Type": "text/css" });
        res.end("");
        return;
      }
      res.writeHead(200, { "Content-Type": "application/octet-stream" });
      res.end(Buffer.alloc(0));
      return;
    }
    if (req.method === "GET" && urlPath === "/status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({
        ready: true,
        maximum_context_tokens: state.maxContext,
        backend: state.backend,
        kv_format: state.kvFormat
      }));
      return;
    }
    if (req.method === "GET" && urlPath === "/v1/models") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({
        object: "list",
        data: [{
          id: "local/inkling-2-mini",
          object: "model",
          max_model_len: state.maxContext,
          context_length: state.maxContext,
          capabilities: { thinking: true, reasoning_effort: true, tools: true, vision: false }
        }]
      }));
      return;
    }
    if (req.method === "GET" && urlPath === "/studio/tools") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({
        memory_available: true,
        tools: [
          { name: "find_urls", label: "Web search", group: "search", schema: { type: "function", function: { name: "find_urls", description: "Search web", parameters: { type: "object", properties: { queries: { type: "array", items: { type: "string" } }, mode: { type: "string" } } } } } },
          { name: "read_page", label: "Read page", group: "search", schema: { type: "function", function: { name: "read_page", description: "Read page", parameters: { type: "object", properties: { url: { type: "string" }, chars: { type: "integer" }, start: { type: "integer" } } } } } },
          { name: "python", label: "Python", group: "tools", schema: { type: "function", function: { name: "python", description: "Python", parameters: { type: "object", properties: { code: { type: "string" } } } } } }
        ]
      }));
      return;
    }
    if (req.method === "GET" && urlPath === "/studio/skills") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ skills: [{ id: "deep-research", name: "Deep Research", description: "Research", builtin: true }] }));
      return;
    }
    if (req.method === "GET" && urlPath.startsWith("/studio/skills/")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ skill: { id: "deep-research", name: "Deep Research", content: "Read primary sources." } }));
      return;
    }
    if (urlPath.startsWith("/studio/projects")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ projects: [] }));
      return;
    }
    if (urlPath.startsWith("/studio/memory-epoch")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ block: "", digest: "0".repeat(64) }));
      return;
    }
    if (urlPath.startsWith("/studio/kv/")) {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { message: "disabled in mock" } }));
      return;
    }

    const chunks = [];
    for await (const c of req) chunks.push(c);
    const bodyText = Buffer.concat(chunks).toString("utf8");
    const body = bodyText ? JSON.parse(bodyText) : {};

    if (urlPath === "/v1/cache/purge") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    if (urlPath === "/studio/tool") {
      if (req.headers["x-splash-studio"] !== "1") {
        res.writeHead(403, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { message: "missing X-Splash-Studio" } }));
        return;
      }
      if (body.name === "find_urls") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          ok: true,
          output: "1. Benchmark Spec | https://docs.example.org/spec?tab=q8",
          sources: [{ url: "https://docs.example.org/spec?tab=q8", title: "Benchmark Spec" }]
        }));
        return;
      }
      if (body.name === "read_page") {
        const u = body.arguments?.url || "https://docs.example.org/spec?tab=q8";
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          ok: true,
          title: "Primary Spec " + u,
          output: `[chars 0-500 of 500]\nVerified measurement from ${u}: Q8 accuracy retention 99.4%, steady-state 14.2 ms.`
        }));
        return;
      }
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: false, output: "disallowed tool" }));
      return;
    }

    if (urlPath === "/apply-template") {
      if (body._studio_count_tokens) {
        const approx = Math.max(80, Math.ceil(JSON.stringify(body.messages || []).length / 4));
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ prompt_token_count: approx }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ prompt: "Thinking effort level: High\nuser: x", prompt_tokens: [1, 2, 3, 4, 5, 6, 7, 8] }));
      return;
    }

    if (urlPath === "/v1/chat/completions") {
      const sendSse = (events) => {
        res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache" });
        for (const ev of events) res.write(`data: ${JSON.stringify(ev)}\n\n`);
        res.write("data: [DONE]\n\n");
        res.end();
      };
      const msgs = body.messages || [];
      const allText = JSON.stringify(msgs);
      const last = msgs[msgs.length - 1]?.content || "";
      const isTeam = String(body.cache_salt || "").startsWith("team:");

      if (!isTeam) {
        state.normalRequests++;
        sendSse([
          { choices: [{ delta: { content: "Lunar tides arise mainly from the Moon's gravitational gradient across Earth." } }] },
          { choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 80, completion_tokens: 14 } }
        ]);
        return;
      }

      const isSectionTurn = !allText.includes("You are independent researcher") &&
        (last.includes("Write ONLY Section") || last.includes("Continue ONLY from where you stopped") || last.includes("Your previous response for section"));
      const isDecision = allText.includes("SQLite vs DuckDB");

      // Reconcile batches & matrix & conflict recheck & sections
      if (last.includes("Reconcile batch")) {
        sendSse([{
          choices: [{ delta: { content: JSON.stringify({ digest_points: [{ topic: isDecision ? "Write & scan performance" : "Accuracy & bandwidth", normalized_quantity: "99.4% / 14.2 ms", assignment_id: "a1", summary: "Measured metrics", source_ids: ["S2"], fact_or_judgment: "fact" }], potential_conflicts: ["14.2 ms vs 19.5 ms"] }) }, finish_reason: "stop" }]
        }]);
        return;
      }
      if (last.includes("Build the unified Evidence Matrix")) {
        sendSse([{
          choices: [{ delta: { content: JSON.stringify({ evidence_matrix: [{ criterion_or_topic: isDecision ? "Throughput & concurrency" : "Accuracy retention", normalized_quantity: "99.4% retention", cells: [{ assignment_id: "a1", finding_summary: "Primary spec verified", source_ids: ["S2"], fact_or_judgment: "fact", status: "conflicting" }], missing_cells: [], conflict_detected: true, conflict_summary: "14.2 ms vs 19.5 ms" }], decisive_conflicts: [{ id: "c1", claim_a: "14.2 ms", claim_b: "19.5 ms", involved_source_ids: ["S2"], recheck_query: "primary spec latency" }] }) }, finish_reason: "stop" }]
        }]);
        return;
      }
      if (!isSectionTurn && allText.includes("Decisive conflicts or disagreements were detected")) {
        const recheckReads = msgs.filter((m) => m.role === "tool" && String(m.content).includes("recheck")).length;
        if (!recheckReads) {
          sendSse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: "tc_rec", function: { name: "read_page", arguments: JSON.stringify({ url: "https://docs.example.org/recheck", chars: 400 }) } }] }, finish_reason: "tool_calls" }] }]);
          return;
        }
        state.conflictRecheckSeen = true;
        const rsid = (/\[(S\d+)\]\s+https:\/\/docs\.example\.org\/recheck/.exec(allText) || [])[1] || "S2";
        sendSse([{
          choices: [{ delta: { content: JSON.stringify({ conflict_resolutions: [{ id: "c1", resolution_status: "resolved", verified_conclusion: "14.2 ms confirmed on current build.", fact_vs_judgment_note: "Fact from spec; selection depends on workload judgment.", supporting_source_ids: [rsid], opposing_source_ids: ["S3"] }] }) }, finish_reason: "stop" }]
        }]);
        return;
      }
      if (isSectionTurn) {
        const header = isDecision ? "Decision Synthesis" : "Research Synthesis";
        sendSse([{
          choices: [{ delta: { content: `**${header}**: Verified primary metrics [S2] ([Primary Spec](https://docs.example.org/spec?tab=q8)).` }, finish_reason: "stop" }]
        }]);
        return;
      }

      // Researchers
      if (allText.includes("You are independent researcher")) {
        const num = Number((/researcher-(\d)/.exec(body.cache_salt || "") || [])[1] || 0);
        const searches = msgs.filter((m) => m.role === "assistant" && (m.tool_calls || []).some((t) => t.function?.name === "find_urls")).length;
        const reads = msgs.filter((m) => m.role === "assistant" && (m.tool_calls || []).some((t) => t.function?.name === "read_page")).length;
        state.concurrentResearchers++;
        state.maxObservedConcurrent = Math.max(state.maxObservedConcurrent, state.concurrentResearchers);
        try {
          if (state.holdWorker2Gate && num === 2 && !state.worker2HeldOnce) {
            state.worker2HeldOnce = true;
            await state.holdWorker2Gate.promise;
          } else {
            await new Promise((r) => setTimeout(r, num === 2 ? 45 : 10));
          }
          if (res.writableEnded || res.destroyed) return;

          if (last.includes("Continue ONLY Researcher Section from where you stopped")) {
            const sid = (/\[(S\d+)\]/.exec(allText) || [])[1] || "S2";
            sendSse([{
              choices: [{ delta: { content: ` Continued comparison and limitations [${sid}].` }, finish_reason: "stop" }]
            }]);
            return;
          }
          if (last.includes("Write ONLY Researcher Section")) {
            const sid = (/-\s+\[(S\d+)\]/.exec(last) || /\[(S\d+)\]/.exec(allText) || [])[1] || "S2";
            if (num === 1 && !isDecision) {
              sendSse([{
                choices: [{ delta: { content: `Worker 1 detailed method & conditions [${sid}]:` }, finish_reason: "length" }]
              }]);
              return;
            }
            sendSse([{
              choices: [{ delta: { content: `Worker ${num} detailed narrative covering method, conditions, contrary evidence, and limitations [${sid}].` }, finish_reason: "stop" }]
            }]);
            return;
          }

          if (isDecision && num === 4 && state.triggerDecisionExtensionOnce && !state.decisionExtended) {
            if (allText.includes("Investigation stopped")) {
              sendSse([{
                choices: [{
                  delta: {
                    content: JSON.stringify({
                      summary: "Stalled gap wrap",
                      findings: [],
                      confidence: "low",
                      limitations: ["Search stalled"],
                      unresolved_disagreements: [],
                      unavailable_material: ["WAL durability annex (timeout)"],
                      remaining_gaps: ["Verify WAL fsync durability overhead"],
                      coverage_complete: false
                    })
                  },
                  finish_reason: "stop"
                }]
              }]);
              return;
            }
            sendSse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: `r4_s_${msgs.length}`, function: { name: "find_urls", arguments: JSON.stringify({ queries: [`wal durability ${msgs.length}`] }) } }] }, finish_reason: "tool_calls" }] }]);
            return;
          }

          if (!searches) {
            sendSse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: `r${num}_s_${msgs.length}`, function: { name: "find_urls", arguments: JSON.stringify({ queries: [`${isDecision ? "embedded db" : "q8 kv"} worker ${num}`] }) } }] }, finish_reason: "tool_calls" }] }]);
            return;
          }
          if (!reads) {
            sendSse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: `r${num}_rd_${msgs.length}`, function: { name: "read_page", arguments: JSON.stringify({ url: `https://docs.example.org/spec?tab=q8&worker=${num}`, chars: 400 }) } }] }, finish_reason: "tool_calls" }] }]);
            return;
          }
          const sid = (/\[(S\d+)\]/.exec(allText) || [])[1] || "S2";
          sendSse([{
            choices: [{
              delta: {
                content: JSON.stringify({
                  summary: `Verified worker ${num} summary`,
                  findings: [{ claim: `Worker ${num} primary evidence`, source_ids: [sid], confidence: num === 2 ? "medium" : "high", notes: `Method note ${num}: verified at 64K Q8` }],
                  confidence: "high",
                  limitations: [`Scope limit ${num}`],
                  unresolved_disagreements: num === 2 ? ["14.2 ms vs 19.5 ms discrepancy"] : [],
                  unavailable_material: num === 1 ? ["Private benchmark annex"] : [],
                  remaining_gaps: [],
                  coverage_complete: true
                })
              },
              finish_reason: "stop"
            }]
          }]);
        } finally {
          state.concurrentResearchers--;
        }
        return;
      }

      // Planner: Methodology, Interview, Plan
      if (allText.includes("Step 1 (Methodology Discovery)") && !allText.includes("Interview round") && !allText.includes("Draft revision")) {
        const reads = msgs.filter((m) => m.role === "assistant" && (m.tool_calls || []).some((t) => t.function?.name === "read_page")).length;
        if (!reads) {
          sendSse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: "m_rd", function: { name: "read_page", arguments: JSON.stringify({ url: "https://docs.example.org/spec?tab=q8", chars: 400 }) } }] }, finish_reason: "tool_calls" }] }]);
          return;
        }
        sendSse([{
          choices: [{
            delta: {
              content: JSON.stringify({
                question_type: isDecision ? "decision" : "open_topic",
                methods_guide: {
                  summary: isDecision ? "Compare embedded engines across concurrency, scan speed, and durability." : "Evaluate Q8 KV precision via primary memory and accuracy benchmarks.",
                  credible_evidence_types: ["Primary benchmarks", "Engine documentation"],
                  bias_and_freshness_checks: ["Verify hardware parity", "Check software version"],
                  what_would_change_conclusions: ["Multi-writer requirement", "Long-context tail outliers"],
                  sources: [{ url: "https://docs.example.org/spec?tab=q8", title: "Benchmark Spec", note: "Primary method" }]
                },
                tentative_plan: { approach: "Six distinct investigation angles", key_unknowns: ["Target workload"], initial_angles: ["Latency", "Memory"] },
                questions: isDecision ? [] : [
                  { id: "q1", prompt: "What context length target?", rationale: "Scopes accuracy test range", default_assumption: "64K tokens" },
                  { id: "q2", prompt: "Strict latency threshold?", rationale: "Weights bandwidth tradeoff", default_assumption: "Sub-20ms per token" }
                ],
                ready_for_plan: isDecision
              })
            },
            finish_reason: "stop"
          }]
        }]);
        return;
      }
      if (allText.includes("Interview round") && !allText.includes("Draft revision")) {
        sendSse([{
          choices: [{
            delta: {
              content: JSON.stringify({
                next_action: "ask_more",
                questions: [{ id: "q3", prompt: "Need comparison vs BF16?", rationale: "Defines baseline", default_assumption: "Compare vs BF16" }],
                updated_assumptions: ["Single-user M4 Pro host"]
              })
            },
            finish_reason: "stop"
          }]
        }]);
        return;
      }
      sendSse([{
        choices: [{
          delta: {
            content: JSON.stringify({
              revised_scope: isDecision ? "SQLite vs DuckDB embedded telemetry decision" : "Local Q8 KV cache accuracy & performance",
              assumptions: ["24 GiB unified memory host"],
              evaluation_criteria: isDecision ? ["Write concurrency", "Scan speed", "Footprint"] : ["Perplexity/needle parity", "Memory savings"],
              expected_effort: { summary: "6 workers across 2 slots", time_range_minutes: "8-14 min", searches_estimate: "14-24 searches", uncertainty_note: "Moderate" },
              stopping_conditions: ["All 6 assignments supported or gaps explicitly stated"],
              assignments: makeAssignments(isDecision ? "TelemetryDB" : "Q8Cache", isDecision)
            })
          },
          finish_reason: "stop"
        }]
      }]);
      return;
    }

    res.writeHead(404);
    res.end("not found");
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port, baseUrl: `http://127.0.0.1:${addr.port}`, state });
    });
  });
}

// ---------- Zero-dependency Chrome DevTools Protocol client ----------
async function launchChromeCdp(mockState) {
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "studio-team-chrome-"));
  const proc = spawn(CHROME_BIN, [
    "--headless=new",
    "--remote-debugging-port=0",
    `--user-data-dir=${userDataDir}`,
    "--no-first-run",
    "--no-default-browser-check",
    "--window-size=1280,900",
    "about:blank"
  ], { stdio: ["ignore", "pipe", "pipe"] });

  const wsUrl = await new Promise((resolve, reject) => {
    let buf = "";
    const timer = setTimeout(() => reject(new Error("Chrome CDP launch timeout: " + buf)), 10000);
    proc.stderr.on("data", (d) => {
      buf += d.toString();
      const m = /DevTools listening on (ws:\/\/[^\s]+)/.exec(buf);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited early (${code}): ${buf}`));
    });
  });

  const ws = new WebSocket(wsUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });

  let nextId = 1;
  const pending = new Map();
  const eventListeners = new Map();
  const pageErrors = [];

  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(String(ev.data));
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(`${msg.error.message} (${msg.error.code})`));
      else resolve(msg.result);
      return;
    }
    const key = (msg.sessionId || "") + ":" + msg.method;
    for (const fn of eventListeners.get(key) || []) fn(msg.params);
  });

  const send = (method, params = {}, sessionId = undefined) => {
    const id = nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      ws.send(JSON.stringify(payload));
    });
  };
  const on = (sessionId, method, fn) => {
    const key = (sessionId || "") + ":" + method;
    if (!eventListeners.has(key)) eventListeners.set(key, new Set());
    eventListeners.get(key).add(fn);
  };

  const { targetId } = await send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
  await send("Page.enable", {}, sessionId);
  await send("Runtime.enable", {}, sessionId);
  await send("DOM.enable", {}, sessionId);
  await send("Input.enable", {}, sessionId).catch(() => {});

  // Intercept localhost:18822 manager requests deterministically inside Chrome network layer!
  await send("Fetch.enable", { patterns: [{ urlPattern: "*18822*" }] }, sessionId);
  on(sessionId, "Fetch.requestPaused", async (p) => {
    try {
      const u = new URL(p.request.url);
      const body = u.pathname === "/status"
        ? JSON.stringify({ ready: true, switching: false, kv_format: mockState.kvFormat })
        : JSON.stringify({ ok: true });
      await send("Fetch.fulfillRequest", {
        requestId: p.requestId,
        responseCode: 200,
        responseHeaders: [
          { name: "Content-Type", value: "application/json" },
          { name: "Access-Control-Allow-Origin", value: "*" }
        ],
        body: Buffer.from(body).toString("base64")
      }, sessionId);
    } catch (e) {}
  });

  on(sessionId, "Runtime.exceptionThrown", (p) => {
    const txt = p.exceptionDetails?.exception?.description || p.exceptionDetails?.text || "Uncaught browser exception";
    pageErrors.push(txt);
  });

  const evalJs = async (expr) => {
    const r = await send("Runtime.evaluate", {
      expression: `(${typeof expr === "function" ? expr.toString() : `() => (${expr})`})()`,
      awaitPromise: true,
      returnByValue: true
    }, sessionId);
    if (r.exceptionDetails) {
      throw new Error("Browser eval error: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
    }
    return r.result?.value;
  };

  const waitFor = async (fnOrExpr, timeoutMs = 15000, label = "condition") => {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
      if (pageErrors.length) throw new Error("Uncaught page error: " + pageErrors[0]);
      const ok = await evalJs(fnOrExpr);
      if (ok) return ok;
      await new Promise((r) => setTimeout(r, 40));
    }
    const diag = await evalJs(() => {
      const c = document.querySelector(".team-card");
      return c ? { state: c.dataset.state, text: c.textContent.slice(0, 600) } : null;
    }).catch(() => null);
    throw new Error(`Timed out waiting for ${label} (${timeoutMs}ms) diag=${JSON.stringify(diag)}`);
  };

  const pressTeamShortcut = async (opts = {}) => {
    await send("Input.dispatchKeyEvent", {
      type: "rawKeyDown",
      key: "D",
      code: "KeyD",
      windowsVirtualKeyCode: 68,
      nativeVirtualKeyCode: 68,
      modifiers: (opts.ctrl ? 2 : 4) | 8, // Meta+Shift (12) or Ctrl+Shift (10)
      autoRepeat: !!opts.repeat
    }, sessionId);
    await send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key: "D",
      code: "KeyD",
      windowsVirtualKeyCode: 68,
      nativeVirtualKeyCode: 68,
      modifiers: (opts.ctrl ? 2 : 4) | 8
    }, sessionId);
  };

  const pressKey = async (key, code, virtualKey, modifiers = 0) => {
    await send("Input.dispatchKeyEvent", {
      type: "rawKeyDown",
      key,
      code,
      windowsVirtualKeyCode: virtualKey,
      nativeVirtualKeyCode: virtualKey,
      modifiers
    }, sessionId);
    await send("Input.dispatchKeyEvent", {
      type: "keyUp",
      key,
      code,
      windowsVirtualKeyCode: virtualKey,
      nativeVirtualKeyCode: virtualKey,
      modifiers
    }, sessionId);
  };

  return {
    sessionId,
    pageErrors,
    send,
    navigate: (url) => send("Page.navigate", { url }, sessionId),
    reload: () => send("Page.reload", { ignoreCache: true }, sessionId),
    evalJs,
    waitFor,
    pressTeamShortcut,
    pressKey,
    insertText: (text) => send("Input.insertText", { text }, sessionId),
    async close() {
      try { ws.close(); } catch (e) {}
      try { proc.kill("SIGTERM"); } catch (e) {}
      await new Promise((r) => setTimeout(r, 150));
      try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch (e) {}
    }
  };
}

async function runBrowserSuite() {
  if (!fs.existsSync(CHROME_BIN)) {
    throw new Error(`Google Chrome binary not found at ${CHROME_BIN}`);
  }
  const srv = await startMockServer(HTML_PATH);
  const chrome = await launchChromeCdp(srv.state);

  try {
    await chrome.navigate(srv.baseUrl + "/");
    await chrome.waitFor(() => {
      const dot = document.querySelector("#dot");
      const teamPill = document.querySelector("#teamPill");
      return !!(dot && dot.classList.contains("ok") && teamPill && !teamPill.hidden);
    }, 15000, "initial Studio load");

    // B1: Existing served UI elements + keyboard shortcut Cmd+Shift+D + repeat ignore + shared toggle
    const uiCheck = await chrome.evalJs(() => {
      const ids = ["#side", "#newChat", "#tempBtn", "#panelBtn", "#input", "#attach", "#permPill", "#searchPill", "#teamPill", "#modelBtn", "#send"];
      return ids.every((s) => !!document.querySelector(s));
    });
    assert.equal(uiCheck, true, "all expected Studio UI controls present");

    await chrome.evalJs(() => document.querySelector("#input").focus());
    await chrome.pressTeamShortcut();
    assert.equal(await chrome.evalJs(() => document.querySelector("#teamPill").getAttribute("aria-pressed")), "true", "Meta+Shift+D arms teamPill");
    assert.match(await chrome.evalJs(() => document.querySelector("#teamPill").textContent), /Deep Search/);
    assert.match(await chrome.evalJs(() => document.querySelector("#teamPill").dataset.tip), /Deep Search armed.*⇧⌘D/);
    assert.equal(await chrome.evalJs(() => document.querySelector("#teamBanner").hidden), false, "armed banner visible");
    assert.match(await chrome.evalJs(() => document.querySelector("#teamBanner").textContent), /Deep Search armed/);

    // Auto-repeat keydown must be ignored
    await chrome.pressTeamShortcut({ repeat: true });
    assert.equal(await chrome.evalJs(() => document.querySelector("#teamPill").getAttribute("aria-pressed")), "true", "repeat keydown ignored");

    // Clicking #teamPill shares handler & disarms
    await chrome.evalJs(() => document.querySelector("#teamPill").click());
    assert.equal(await chrome.evalJs(() => document.querySelector("#teamPill").getAttribute("aria-pressed")), "false", "button click disarms");
    assert.match(await chrome.evalJs(() => document.querySelector("#teamPill").dataset.tip), /Arm Deep Search.*⇧⌘D/);

    // B2: Preflight blockers in real UI preserve draft & never silently switch settings
    await chrome.pressTeamShortcut();
    await chrome.evalJs(() => document.querySelector("#input").focus());
    await chrome.insertText("How do local Q8 KV caches impact long-context accuracy?");

    // Blocker 1: Web search OFF
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => !document.querySelector("#teamBlocker").hidden, 5000, "web search blocker");
    assert.match(await chrome.evalJs(() => document.querySelector("#teamBlocker").textContent), /Deep Search cannot start yet/i);
    assert.match(await chrome.evalJs(() => document.querySelector("#teamBlocker").textContent), /Web search is turned off/i);
    assert.equal(await chrome.evalJs(() => document.querySelector("#input").value), "How do local Q8 KV caches impact long-context accuracy?");
    assert.equal(await chrome.evalJs(() => document.querySelector("#searchPill").classList.contains("on")), false);

    // Enable Web search, turn Temporary chat ON -> Blocker 2: saved chat required
    await chrome.evalJs(() => document.querySelector("#searchPill").click());
    await chrome.evalJs(() => document.querySelector("#tempBtn").click());
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => /saved chat/i.test(document.querySelector("#teamBlocker").textContent), 5000, "saved chat blocker");
    assert.equal(await chrome.evalJs(() => document.querySelector("#input").value), "How do local Q8 KV caches impact long-context accuracy?");

    // Turn Temporary chat OFF, switch mock KV to bf16 -> Blocker 3: Q8 required
    await chrome.evalJs(() => document.querySelector("#tempBtn").click());
    srv.state.kvFormat = "bf16";
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => /Q8 \(int8\)/i.test(document.querySelector("#teamBlocker").textContent), 5000, "Q8 blocker");
    assert.equal(await chrome.evalJs(() => document.querySelector("#input").value), "How do local Q8 KV caches impact long-context accuracy?");
    srv.state.kvFormat = "int8";

    // Permissions set to "Ask for approval" via real popover -> Blocker 4
    await chrome.evalJs(() => document.querySelector("#permPill").click());
    await chrome.waitFor(() => !!document.querySelector('.pop [data-perm="ask"]'), 3000, "perm popover ask");
    await chrome.evalJs(() => document.querySelector('.pop [data-perm="ask"]').click());
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => /Ask for approval/i.test(document.querySelector("#teamBlocker").textContent), 5000, "perm ask blocker");
    assert.equal(await chrome.evalJs(() => document.querySelector("#input").value), "How do local Q8 KV caches impact long-context accuracy?");

    // Switch back to "Approve for me" via real popover
    await chrome.evalJs(() => document.querySelector("#permPill").click());
    await chrome.waitFor(() => !!document.querySelector('.pop [data-perm="auto"]'), 3000, "perm popover auto");
    await chrome.evalJs(() => document.querySelector('.pop [data-perm="auto"]').click());

    // B3: Workflow 1 (Open Investigative Topic) end-to-end in real Chrome DOM
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="interview"]'), 15000, "methodology -> interview");
    // Armed banner must be cleared after valid submit
    assert.equal(await chrome.evalJs(() => document.querySelector("#teamBanner").hidden), true, "armed banner cleared after submit");
    assert.match(await chrome.evalJs(() => document.querySelector(".team-card").textContent), /Sourced Methods Guide/);

    // Answer q1, skip q2, submit -> Round 2 -> Plan now
    await chrome.evalJs(() => {
      const ta = document.querySelector('[data-team-q="q1"]');
      ta.value = "Focus on 64K Q8 contexts";
      document.querySelector('[data-team-skip="q2"]').checked = true;
      document.querySelector('button[data-team-act="submit-interview"]').click();
    });
    await chrome.waitFor(() => !!document.querySelector('[data-team-q="q3"]'), 10000, "interview round 2");
    await chrome.evalJs(() => document.querySelector('button[data-team-act="plan-now"]').click());
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="review"]') && /Revision 1/.test(document.querySelector(".team-card").textContent), 10000, "review rev 1");

    // Request plan revision -> Revision 2 -> Approve & Start Research
    await chrome.evalJs(() => {
      document.querySelector('[data-team-field="revision-feedback"]').value = "Emphasize outlier quantization sensitivity";
      document.querySelector('button[data-team-act="revise-plan"]').click();
    });
    await chrome.waitFor(() => /Revision 2/.test(document.querySelector(".team-card")?.textContent || "") && document.querySelector('button[data-team-act="approve-plan"][data-revision="2"]'), 10000, "review rev 2");
    await chrome.evalJs(() => document.querySelector('button[data-team-act="approve-plan"][data-revision="2"]').click());

    await chrome.waitFor(() => document.querySelector('.team-card[data-state="complete"]'), 20000, "workflow 1 complete");
    assert.equal(srv.state.maxObservedConcurrent, 2, "real browser run drove max 2 concurrent researcher slots");
    assert.equal(srv.state.conflictRecheckSeen, true, "conflict recheck executed");
    assert.match(await chrome.evalJs(() => document.querySelector(".team-report-md").innerText), /Research Synthesis/);

    // Verify card title says Deep Search and avoids raw internal runId
    const headInfo = await chrome.evalJs(() => {
      const card = document.querySelector(".team-card");
      return { head: card.querySelector(".team-card-head").textContent, runId: card.dataset.runId };
    });
    assert.match(headInfo.head, /Deep Search/);
    assert.equal(headInfo.head.includes(headInfo.runId), false, "no raw internal runId in card title/header");

    // Test keyboard arrow navigation on report tabs & verify full details in Individual Reports tab
    await chrome.evalJs(() => document.querySelector('button[data-team-act="switch-tab"][data-tab="synthesis"]').focus());
    await chrome.pressKey("ArrowRight", "ArrowRight", 39);
    await chrome.waitFor(() => document.querySelector('button[data-team-act="switch-tab"][data-tab="reports"].on'), 3000, "ArrowRight switched to reports tab");
    const reportsText = await chrome.evalJs(() => document.querySelector(".team-card").textContent);
    assert.match(reportsText, /Worker 6 primary evidence/);
    assert.match(reportsText, /Method note 1: verified at 64K Q8/);
    assert.match(reportsText, /Private benchmark annex/);
    assert.match(reportsText, /Worker 1 detailed method & conditions[\s\S]*Continued comparison and limitations/);
    const reportLinksCount = await chrome.evalJs(() => document.querySelectorAll('.team-card a[href*="docs.example.org"]').length);
    assert.ok(reportLinksCount >= 6, "clickable verified source links rendered in Individual Reports");

    await chrome.pressKey("ArrowRight", "ArrowRight", 39);
    await chrome.waitFor(() => document.querySelector('button[data-team-act="switch-tab"][data-tab="matrix"].on'), 3000, "ArrowRight switched to matrix tab");
    assert.match(await chrome.evalJs(() => document.querySelector(".team-card").textContent), /Reconciled Conflicts/);
    const exp = await chrome.evalJs(() => window.StudioTeam.exportMarkdown(document.querySelector(".team-card").dataset.runId));
    assert.match(exp.markdown, /# Deep Search Report/);
    assert.match(exp.markdown, /1\. Sourced Methods Guide[\s\S]*3\. Individual Researcher Reports[\s\S]*5\. Final Synthesis/);
    assert.match(exp.markdown, /Method note 1: verified at 64K Q8/);
    assert.match(exp.markdown, /Private benchmark annex/);
    assert.match(exp.markdown, /Worker 1 detailed method & conditions/);

    // B6a: Narrow layout check with completed Deep Search card + banner + blocker (375x812)
    await chrome.send("Emulation.setDeviceMetricsOverride", { width: 375, height: 812, deviceScaleFactor: 2, mobile: true }, chrome.sessionId);
    await chrome.evalJs(() => {
      window.StudioTeam.setArmed(true);
      window.StudioTeam.showBlockers([{ code: "narrow_test", message: "Web search is turned off. Enable Web search without losing your draft." }]);
      document.querySelector("#input").value = "Narrow test";
    });
    const narrowCheck = await chrome.evalJs(() => {
      const docOverflow = document.documentElement.scrollWidth > window.innerWidth;
      const pill = document.querySelector("#teamPill").getBoundingClientRect();
      const send = document.querySelector("#send").getBoundingClientRect();
      const blocker = document.querySelector("#teamBlocker").getBoundingClientRect();
      const card = document.querySelector(".team-card").getBoundingClientRect();
      return {
        docOverflow,
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        pillVisible: pill.width > 0 && pill.height > 0 && pill.right <= window.innerWidth + 1,
        sendVisible: send.width > 0 && send.height > 0 && send.right <= window.innerWidth + 1,
        blockerFits: blocker.width > 0 && blocker.right <= window.innerWidth + 1,
        cardFits: card.width > 0 && card.right <= window.innerWidth + 1
      };
    });
    assert.equal(narrowCheck.docOverflow, false, `no horizontal overflow on 375px viewport (scroll=${narrowCheck.scrollWidth}, inner=${narrowCheck.innerWidth})`);
    assert.equal(narrowCheck.pillVisible, true, "#teamPill visible & within 375px viewport");
    assert.equal(narrowCheck.sendVisible, true, "#send visible & within 375px viewport");
    assert.equal(narrowCheck.blockerFits, true, "#teamBlocker fits 375px viewport");
    assert.equal(narrowCheck.cardFits, true, ".team-card fits 375px viewport");
    await chrome.evalJs(() => {
      window.StudioTeam.setArmed(false);
      document.querySelector("#input").value = "";
    });
    await chrome.send("Emulation.clearDeviceMetricsOverride", {}, chrome.sessionId);

    // B4: Workflow 2 (Decision) + Real Chrome Reload Recovery + Extension Decision + Chat Deletion
    let holdResolve;
    srv.state.holdWorker2Gate = { promise: new Promise((r) => { holdResolve = r; }) };

    await chrome.evalJs(() => document.querySelector("#newChat").click());
    await chrome.pressTeamShortcut();
    await chrome.evalJs(() => document.querySelector("#input").focus());
    await chrome.insertText("Compare SQLite vs DuckDB for embedded local telemetry.");
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="review"]'), 15000, "decision review");
    const decTitle = await chrome.evalJs(() => document.querySelector(".team-card").textContent);
    assert.match(decTitle, /Write Concurrency/);

    // Approve & start researching; wait until worker 2 holds so run is genuinely in-flight, then RELOAD browser!
    await chrome.evalJs(() => document.querySelector('button[data-team-act="approve-plan"]').click());
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="researching"]'), 5000, "researching started");
    await new Promise((r) => setTimeout(r, 120));

    // Real page reload mid-flight!
    await chrome.reload();
    holdResolve();
    srv.state.holdWorker2Gate = null;
    await chrome.waitFor(() => {
      const dot = document.querySelector("#dot");
      return !!(dot && dot.classList.contains("ok"));
    }, 15000, "reload complete");

    // Re-open the decision chat from Recents
    await chrome.evalJs(() => {
      const rows = [...document.querySelectorAll("#recents .row")];
      const target = rows.find((r) => /SQLite vs DuckDB/i.test(r.textContent));
      if (!target) throw new Error("Decision chat not found in recents");
      target.click();
    });
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="paused"]'), 10000, "in-flight normalized to paused on reload");
    const decisionChatId = await chrome.evalJs(() => JSON.parse(localStorage.getItem("studio.index"))[0].id);

    // Click Resume -> hits extension_decision on researcher-4 -> verify clear resumable gap -> Extend -> Completes!
    await chrome.evalJs(() => document.querySelector('button[data-team-act="resume"]').click());
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="extension_decision"]'), 15000, "extension_decision");
    const extText = await chrome.evalJs(() => document.querySelector(".team-card").textContent);
    assert.match(extText, /Verify WAL fsync durability overhead/);
    assert.match(extText, /WAL durability annex \(timeout\)/);
    srv.state.decisionExtended = true;
    await chrome.evalJs(() => document.querySelector('button[data-team-act="extend-research"]').click());
    await chrome.waitFor(() => document.querySelector('.team-card[data-state="complete"]'), 15000, "decision workflow complete");
    assert.match(await chrome.evalJs(() => document.querySelector(".team-report-md").innerText), /Decision Synthesis/);

    // Delete the decision chat via real Recents delete button -> verify IndexedDB cleared for that chat
    await chrome.evalJs(() => {
      const row = [...document.querySelectorAll("#recents .row")].find((r) => /SQLite vs DuckDB/i.test(r.textContent));
      row.querySelector(".x").click();
    });
    await chrome.waitFor(async () => {
      const db = await new Promise((resolve, reject) => {
        const req = indexedDB.open("studio-research-team", 1);
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      });
      const rows = await new Promise((resolve, reject) => {
        const tx = db.transaction("runs", "readonly");
        const r = tx.objectStore("runs").getAll();
        r.onsuccess = () => resolve(r.result);
        r.onerror = () => reject(r.error);
      });
      db.close();
      return rows.length === 1 && !rows.some((x) => /SQLite vs DuckDB/i.test(x.originalQuestion));
    }, 5000, "IndexedDB cleanup on delChat");
    assert.equal(await chrome.evalJs(`!localStorage.getItem("studio.team.lock." + ${JSON.stringify(decisionChatId)})`), true, "lock removed for deleted chat");

    // B5: Normal unarmed chat regression in real browser
    await chrome.evalJs(() => document.querySelector("#newChat").click());
    assert.equal(await chrome.evalJs(() => document.querySelector("#teamPill").getAttribute("aria-pressed")), "false");
    await chrome.evalJs(() => document.querySelector("#input").focus());
    await chrome.insertText("Explain lunar tides briefly.");
    await chrome.evalJs(() => document.querySelector("#send").click());
    await chrome.waitFor(() => !document.querySelector(".msg.busy") && /gravitational gradient/i.test(document.querySelector("#thread")?.textContent || ""), 10000, "normal chat reply");
    assert.equal(srv.state.normalRequests, 1);

    assert.equal(chrome.pageErrors.length, 0, "no uncaught browser errors");
    console.log(`BROWSER_PASS html=${HTML_PATH} maxConcurrent=${srv.state.maxObservedConcurrent}`);
  } finally {
    await chrome.close();
    srv.server.close();
  }
}

runBrowserSuite().catch((err) => {
  console.error("BROWSER_TEST_FAILED:", err);
  process.exit(1);
});
