#!/usr/bin/env node
/**
 * T1 Feasibility & Capacity Probe for spec/studio-research-team.
 *
 * Modes:
 *   node spec/studio-research-team/probe.mjs                  # Full live verification (for coordinator direct run)
 *   node spec/studio-research-team/probe.mjs --preflight-only # Read-only GET checks only (no POST/inference)
 *   node spec/studio-research-team/probe.mjs --self-test      # Local mock server + 9 sabotage checks (no live model)
 */

import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";

const AGENT_WINDOW_TOKENS = 65536;
const MODEL_CONTEXT_TOKENS = 131072;

function parseArgs(argv) {
  const opts = {
    mode: "live",
    gatewayUrl: process.env.STUDIO_GATEWAY_URL || "http://127.0.0.1:18821",
    backendUrl: process.env.STUDIO_BACKEND_URL || "http://127.0.0.1:9321",
    managerUrl: process.env.STUDIO_MANAGER_URL || "http://127.0.0.1:18822",
    expectedHtmlPath:
      process.env.STUDIO_EXPECTED_HTML ||
      path.join(os.homedir(), ".kaplumba/bin/stack-s93/root/server/studio.html"),
    fullPromptTarget: Number(process.env.PROBE_FULL_PROMPT_TOKENS || 64000),
    fullMaxTokens: Number(process.env.PROBE_FULL_MAX_TOKENS || 1536),
    overlapMaxTokens: Number(process.env.PROBE_OVERLAP_MAX_TOKENS || 450),
    pollIntervalMs: Number(process.env.PROBE_POLL_INTERVAL_MS || 250),
    skipFullWindow: false,
    apiKey: process.env.STUDIO_API_KEY || "",
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--preflight-only") opts.mode = "preflight";
    else if (arg === "--self-test") opts.mode = "selftest";
    else if (arg === "--live") opts.mode = "live";
    else if (arg === "--skip-full-window") opts.skipFullWindow = true;
    else if (arg === "--full-prompt-tokens") opts.fullPromptTarget = Number(argv[++i]);
    else if (arg === "--full-max-tokens") opts.fullMaxTokens = Number(argv[++i]);
    else if (arg === "--help" || arg === "-h") {
      console.log(
        "Usage: node spec/studio-research-team/probe.mjs [--live|--preflight-only|--self-test] [--skip-full-window] [--full-prompt-tokens N] [--full-max-tokens N]"
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return opts;
}

function authHeaders(opts) {
  return opts.apiKey ? { Authorization: `Bearer ${opts.apiKey}` } : {};
}

function sha1Hex(buf) {
  return crypto.createHash("sha1").update(buf).digest("hex");
}

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let json = null;
  try {
    json = text ? JSON.parse(text) : null;
  } catch {
    json = null;
  }
  return { status: res.status, ok: res.ok, headers: res.headers, text, json };
}

export function enforceAgentWindow(promptTokens, maxTokens, limit = AGENT_WINDOW_TOKENS) {
  if (!Number.isInteger(promptTokens) || promptTokens < 0) {
    throw new Error(`Invalid promptTokens: ${promptTokens}`);
  }
  if (!Number.isInteger(maxTokens) || maxTokens <= 0) {
    throw new Error(`Invalid maxTokens reservation: ${maxTokens}`);
  }
  const total = promptTokens + maxTokens;
  if (total > limit) {
    throw new Error(
      `64K budget exceeded: prompt_tokens (${promptTokens}) + max_tokens (${maxTokens}) = ${total} > ${limit}`
    );
  }
  return { promptTokens, maxTokens, total, remainingAfterReserve: limit - total };
}

function summarizeStatus(st) {
  const plan = st.memory_plan?.budget || {};
  const gov = st.memory_governor || {};
  const kv = st.kv || {};
  const sched = st.scheduler || {};
  const b1 = sched.decode_batches_by_width?.b1 ?? 0;
  const b2 = sched.decode_batches_by_width?.b2 ?? 0;
  return {
    ready: st.ready,
    maxContext: st.maximum_context_tokens,
    kvFormat: st.identity?.kv?.format || st.memory_plan?.model?.kv_format || null,
    maxBatchWidth: plan.maximum_batch_width ?? null,
    prepCapacity: st.frontend?.preparation_capacity ?? null,
    decodeB2Warmup: st.warmup?.decode_b2 ?? null,
    kvCapacityTokens: plan.kv_capacity_tokens ?? null,
    kvCapacityPages: plan.kv_capacity_pages ?? null,
    kvCapacityBytes: plan.kv_capacity_bytes ?? null,
    kvPageBytes: plan.kv_page_bytes ?? null,
    kvSlimPageBytes: plan.kv_window?.slim_page_bytes ?? null,
    kvFloorPages: plan.kv_window?.floor_pages ?? null,
    hardBudgetBytes: plan.hard_budget_bytes ?? null,
    dynamicBudgetBytes: plan.dynamic_budget_bytes ?? null,
    chargedBytes: gov.charged_bytes ?? null,
    headroomBytes: gov.headroom_bytes ?? null,
    hostAvailableBytes: gov.host_available_bytes ?? null,
    hostSpareBytes: gov.host_spare_bytes ?? null,
    hostSpareReserveBytes: gov.host_spare_reserve_bytes ?? null,
    hostHeadroomBytes: gov.host_headroom_bytes ?? null,
    pressure: gov.pressure ?? st.memory_pressure ?? null,
    systemPressure: gov.system_pressure ?? null,
    growthAllowed: gov.growth_allowed ?? null,
    deniedReservations: gov.denied_reservations ?? 0,
    physFootprintBytes: gov.host_telemetry?.phys_footprint_bytes ?? null,
    kvAllocatedBytes: kv.allocated_bytes ?? 0,
    kvPagesAllocated: kv.pages_allocated ?? 0,
    kvPagesCache: kv.pages_cache ?? 0,
    kvPagesFree: kv.pages_free ?? 0,
    kvSlimPages: kv.window?.slim_pages ?? 0,
    kvFullPages: kv.window?.full_pages ?? 0,
    kvPinnedBlocks: kv.window?.pinned_blocks ?? 0,
    resourceSuspensions: st.cache?.resource_suspensions ?? 0,
    capacityFailures: st.metrics?.capacity_failures ?? 0,
    metalFailures: st.metrics?.metal_failures ?? 0,
    requestsSubmitted: st.requests?.submitted ?? 0,
    requestsCompleted: st.requests?.completed ?? 0,
    requestsFailed: st.requests?.failed ?? 0,
    httpActive: st.http?.requests?.active ?? 0,
    activeRequests: Array.isArray(st.active_requests) ? st.active_requests : [],
    schedQueued: sched.queued ?? 0,
    schedPrefilling: sched.prefilling ?? 0,
    schedDecoding: sched.decoding ?? 0,
    b1,
    b2,
  };
}

function fmtGiB(bytes) {
  return bytes == null ? "n/a" : `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function fmtMiB(bytes) {
  return bytes == null ? "n/a" : `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
}

export async function runPreflight(opts) {
  const hdrs = authHeaders(opts);

  // 1. Verify served 18821 HTML against stack-s93/root/server/studio.html
  const htmlRes = await fetch(`${opts.gatewayUrl}/`, { headers: hdrs });
  if (!htmlRes.ok) {
    throw new Error(`Gateway GET / failed: HTTP ${htmlRes.status}`);
  }
  const servedHtml = Buffer.from(await htmlRes.arrayBuffer());
  const servedSha1 = sha1Hex(servedHtml);
  const servedSha256 = sha256Hex(servedHtml);

  if (!fs.existsSync(opts.expectedHtmlPath)) {
    throw new Error(`Expected HTML missing: ${opts.expectedHtmlPath}`);
  }
  const expectedHtml = fs.readFileSync(opts.expectedHtmlPath);
  const expectedSha1 = sha1Hex(expectedHtml);
  const expectedSha256 = sha256Hex(expectedHtml);
  if (servedSha256 !== expectedSha256 || servedSha1 !== expectedSha1) {
    throw new Error(
      `Served studio.html digest mismatch: served sha256=${servedSha256} vs expected sha256=${expectedSha256}`
    );
  }

  // 2. Gateway status & models
  const gwStatus = await fetchJson(`${opts.gatewayUrl}/status`, { headers: hdrs });
  if (!gwStatus.ok || !gwStatus.json?.ready) {
    throw new Error(`Gateway /status not ready: HTTP ${gwStatus.status} ${gwStatus.text}`);
  }
  if (gwStatus.json.backend !== "splash") {
    throw new Error(`Gateway backend is ${gwStatus.json.backend}, expected splash`);
  }
  if (gwStatus.json.maximum_context_tokens !== MODEL_CONTEXT_TOKENS) {
    throw new Error(
      `Gateway maximum_context_tokens=${gwStatus.json.maximum_context_tokens}, expected ${MODEL_CONTEXT_TOKENS}`
    );
  }

  const gwModels = await fetchJson(`${opts.gatewayUrl}/v1/models`, { headers: hdrs });
  const modelRec = gwModels.json?.data?.[0];
  if (!gwModels.ok || !modelRec?.id) {
    throw new Error(`Gateway /v1/models invalid: HTTP ${gwModels.status}`);
  }
  if (modelRec.max_model_len !== MODEL_CONTEXT_TOKENS || modelRec.context_length !== MODEL_CONTEXT_TOKENS) {
    throw new Error(
      `Model context mismatch: max_model_len=${modelRec.max_model_len}, context_length=${modelRec.context_length}`
    );
  }
  if (!modelRec.capabilities?.thinking || !modelRec.capabilities?.reasoning_effort || !modelRec.capabilities?.tools) {
    throw new Error(`Model capabilities missing required flags: ${JSON.stringify(modelRec.capabilities)}`);
  }

  // 3. Manager Q8 status
  const mgrStatus = await fetchJson(`${opts.managerUrl}/status`);
  if (!mgrStatus.ok || !mgrStatus.json?.ready) {
    throw new Error(`Manager /status not ready: HTTP ${mgrStatus.status} ${mgrStatus.text}`);
  }
  if (mgrStatus.json.switching) {
    throw new Error(`Manager reports model switch in progress`);
  }
  if (mgrStatus.json.kv_format !== "int8") {
    throw new Error(`Active KV format is not int8 on manager: got ${mgrStatus.json.kv_format}`);
  }

  // 4. Native backend status & Q8 / concurrency / active chat check
  const beStatus = await fetchJson(`${opts.backendUrl}/status`, { headers: hdrs });
  if (!beStatus.ok || !beStatus.json?.ready) {
    throw new Error(`Backend /status not ready: HTTP ${beStatus.status}`);
  }
  const summary = summarizeStatus(beStatus.json);
  if (summary.kvFormat !== "int8") {
    throw new Error(`Active KV format is not int8 on backend: got ${summary.kvFormat}`);
  }
  if (summary.maxContext !== MODEL_CONTEXT_TOKENS) {
    throw new Error(`Backend maximum_context_tokens=${summary.maxContext}, expected ${MODEL_CONTEXT_TOKENS}`);
  }
  if ((summary.maxBatchWidth ?? 0) < 2) {
    throw new Error(`Backend maximum_batch_width=${summary.maxBatchWidth} < 2`);
  }
  if ((summary.prepCapacity ?? 0) < 2) {
    throw new Error(`Backend frontend.preparation_capacity=${summary.prepCapacity} < 2`);
  }
  if (summary.decodeB2Warmup !== true) {
    throw new Error(`Backend warmup.decode_b2 is ${summary.decodeB2Warmup}, expected true`);
  }
  if (
    summary.activeRequests.length > 0 ||
    summary.httpActive > 0 ||
    summary.schedQueued > 0 ||
    summary.schedPrefilling > 0 ||
    summary.schedDecoding > 0
  ) {
    throw new Error(
      `Active chat in progress: active_requests=${summary.activeRequests.length}, http_active=${summary.httpActive}`
    );
  }

  const pooledProof =
    summary.kvCapacityTokens != null &&
    summary.kvCapacityTokens !== summary.maxContext &&
    summary.kvSlimPageBytes != null &&
    summary.kvPageBytes != null;

  return {
    modelId: modelRec.id,
    htmlSha1: servedSha1,
    htmlSha256: servedSha256,
    htmlBytes: servedHtml.length,
    manager: mgrStatus.json,
    gateway: gwStatus.json,
    model: modelRec,
    backendSummary: summary,
    pooledKvAnalysis: {
      pooled: pooledProof,
      perRequestContextCeiling: summary.maxContext,
      singleRequestPlanKvCapacityTokens: summary.kvCapacityTokens,
      kvPageBytesFull: summary.kvPageBytes,
      kvPageBytesSlim: summary.kvSlimPageBytes,
      kvWindowFloorPages: summary.kvFloorPages,
      dynamicBudgetBytes: summary.dynamicBudgetBytes,
      hostHeadroomBytes: summary.hostHeadroomBytes,
    },
  };
}

async function countPromptTokens(opts, body) {
  const req = { ...body, _studio_count_tokens: true };
  delete req.stream;
  delete req.stream_options;
  const res = await fetchJson(`${opts.gatewayUrl}/apply-template`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(opts) },
    body: JSON.stringify(req),
  });
  if (!res.ok || !Number.isInteger(res.json?.prompt_token_count)) {
    throw new Error(
      `Token count failed: HTTP ${res.status} ${res.text}`
    );
  }
  return res.json.prompt_token_count;
}

async function getPromptTokenIds(opts, body) {
  const req = { ...body, _splash_token_ids: true };
  delete req.stream;
  delete req.stream_options;
  const res = await fetchJson(`${opts.gatewayUrl}/apply-template`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders(opts) },
    body: JSON.stringify(req),
  });
  if (!res.ok || !Array.isArray(res.json?.prompt_tokens)) {
    throw new Error(
      `Token IDs failed: HTTP ${res.status} ${res.text}`
    );
  }
  return res.json;
}

function buildResearchToolsSample() {
  return [
    {
      type: "function",
      function: {
        name: "find_urls",
        description: "Search for URLs on the web.",
        parameters: {
          type: "object",
          properties: {
            queries: { type: "array", items: { type: "string" } },
            mode: { type: "string", enum: ["quick", "deep"] },
          },
        },
      },
    },
    {
      type: "function",
      function: {
        name: "read_page",
        description: "Read a page by URL and character range.",
        parameters: {
          type: "object",
          properties: {
            url: { type: "string" },
            chars: { type: "integer" },
            start: { type: "integer" },
          },
          required: ["chars"],
        },
      },
    },
  ];
}

async function runTokenizerChecks(opts, modelId) {
  const bareBody = {
    model: modelId,
    messages: [{ role: "user", content: "Summarize key facts." }],
    reasoning_effort: "none",
    chat_template_kwargs: { enable_thinking: false },
  };
  const bareCount = await countPromptTokens(opts, bareBody);
  const bareIds = await getPromptTokenIds(opts, bareBody);
  if (bareIds.prompt_tokens.length !== bareCount) {
    throw new Error(
      `Tokenizer parity mismatch: _studio_count_tokens=${bareCount} vs _splash_token_ids.length=${bareIds.prompt_tokens.length}`
    );
  }

  const agentBody = {
    model: modelId,
    messages: [
      { role: "system", content: "You are a diligent research investigator. Cite every claim." },
      { role: "user", content: "Summarize key facts." },
    ],
    tools: buildResearchToolsSample(),
    reasoning_effort: "high",
    chat_template_kwargs: { enable_thinking: true },
  };
  const agentCount = await countPromptTokens(opts, agentBody);
  if (agentCount <= bareCount) {
    throw new Error(
      `Expected system+tools+thinking template overhead (> ${bareCount}), got ${agentCount}`
    );
  }

  // Output reservation check
  enforceAgentWindow(64000, 1536, AGENT_WINDOW_TOKENS);

  return {
    bareCount,
    agentCount,
    templateAndToolsOverheadTokens: agentCount - bareCount,
    tokenIdsParityVerified: true,
  };
}

function makeLineGenerator(prefix) {
  return (index) =>
    `${prefix} entry ${index}: northern valley gauge station measurement stable across quarterly baseline audit.\n`;
}

async function buildCalibratedPrompt(opts, modelId, { targetTokens, toleranceBelow = 128, prefix, tailInstruction, cacheSalt }) {
  const makeLine = makeLineGenerator(prefix);
  const makeBody = (lineCount, extraWords = 0) => {
    const lines = [];
    for (let i = 1; i <= lineCount; i++) lines.push(makeLine(i));
    if (extraWords > 0) {
      lines.push("pad " + Array.from({ length: extraWords }, (_, i) => `w${i}`).join(" ") + "\n");
    }
    lines.push(tailInstruction);
    return {
      model: modelId,
      messages: [
        { role: "system", content: `Isolated context ${prefix}. Follow exact formatting.` },
        { role: "user", content: lines.join("") },
      ],
      reasoning_effort: "none",
      chat_template_kwargs: { enable_thinking: false },
      thinking_token_budget: 0,
      temperature: 0,
      cache_salt: cacheSalt,
    };
  };

  // Measure slope from 200 lines
  const probeBody = makeBody(200);
  const c200 = await countPromptTokens(opts, probeBody);
  const baseApprox = 40;
  const perLine = Math.max(1, (c200 - baseApprox) / 200);
  let estLines = Math.max(1, Math.floor((targetTokens - baseApprox) / perLine));

  let bestLines = estLines;
  let bestCount = await countPromptTokens(opts, makeBody(bestLines));
  for (let step = 0; step < 8; step++) {
    if (bestCount <= targetTokens && targetTokens - bestCount <= toleranceBelow) break;
    const diff = targetTokens - bestCount;
    const deltaLines = Math.round(diff / perLine);
    if (deltaLines === 0) break;
    estLines = Math.max(1, estLines + deltaLines);
    const nextCount = await countPromptTokens(opts, makeBody(estLines));
    bestLines = estLines;
    bestCount = nextCount;
    if (bestCount > targetTokens) {
      // step back carefully
      estLines = Math.max(1, estLines - Math.ceil((bestCount - targetTokens) / perLine) - 1);
      bestLines = estLines;
      bestCount = await countPromptTokens(opts, makeBody(estLines));
    }
  }

  // Fine-tune with extraWords if still > toleranceBelow short (or slightly above)
  let extraWords = 0;
  if (bestCount > targetTokens) {
    while (bestCount > targetTokens && bestLines > 1) {
      bestLines -= Math.max(1, Math.ceil((bestCount - targetTokens) / perLine));
      bestCount = await countPromptTokens(opts, makeBody(bestLines, 0));
    }
  }
  if (targetTokens - bestCount > toleranceBelow) {
    const gap = targetTokens - bestCount;
    extraWords = Math.max(0, Math.floor(gap / 2.2));
    let nextCount = await countPromptTokens(opts, makeBody(bestLines, extraWords));
    while (nextCount > targetTokens && extraWords > 0) {
      extraWords = Math.max(0, extraWords - Math.ceil((nextCount - targetTokens) / 2));
      nextCount = await countPromptTokens(opts, makeBody(bestLines, extraWords));
    }
    bestCount = nextCount;
  }

  if (bestCount > targetTokens) {
    throw new Error(`Calibration exceeded targetTokens=${targetTokens}: got ${bestCount}`);
  }

  const finalBody = makeBody(bestLines, extraWords);
  return { body: finalBody, calibratedPromptTokens: bestCount };
}

async function streamCompletion(opts, label, body, timeoutMs = 600_000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(new Error(`${label} timed out after ${timeoutMs}ms`)), timeoutMs);
  const submittedAt = Date.now();
  try {
    const res = await fetch(`${opts.gatewayUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders(opts) },
      body: JSON.stringify(body),
      signal: ctl.signal,
    });
    const headersAt = Date.now();
    const requestId = res.headers.get("x-splash-request-id") || null;
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`${label} HTTP ${res.status}: ${errText}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let firstChunkAt = null;
    let firstContentAt = null;
    let lastContentAt = null;
    let sawDone = false;
    let chunkId = null;
    let finishReason = null;
    let usage = null;
    let metrics = null;
    let timings = null;
    let content = "";
    let reasoning = "";
    const contentTimestamps = [];
    const promptProgress = [];

    const handleSseLine = (rawLine) => {
      const line = rawLine.trimEnd();
      if (!line || line.startsWith(":")) return;
      if (!line.startsWith("data:")) return;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") {
        sawDone = true;
        return;
      }
      const evt = JSON.parse(payload);
      const now = Date.now();
      if (firstChunkAt === null) firstChunkAt = now;
      if (evt.error) {
        throw new Error(`${label} SSE error: ${evt.error.message || JSON.stringify(evt.error)}`);
      }
      if (evt.id && !chunkId) chunkId = evt.id;
      if (evt.prompt_progress) {
        promptProgress.push({ t: now, ...evt.prompt_progress });
      }
      if (evt.usage) usage = evt.usage;
      if (evt.metrics) metrics = evt.metrics;
      if (evt.timings) timings = evt.timings;
      const choice = evt.choices?.[0];
      if (choice) {
        if (choice.finish_reason) finishReason = choice.finish_reason;
        const d = choice.delta || {};
        if (typeof d.reasoning_content === "string" && d.reasoning_content.length > 0) {
          reasoning += d.reasoning_content;
        }
        if (typeof d.content === "string" && d.content.length > 0) {
          if (firstContentAt === null) firstContentAt = now;
          lastContentAt = now;
          content += d.content;
          contentTimestamps.push(now);
        }
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) !== -1) {
        const line = buf.slice(0, nl);
        buf = buf.slice(nl + 1);
        handleSseLine(line);
      }
    }
    if (buf.trim()) handleSseLine(buf);
    const doneAt = Date.now();

    if (!sawDone) {
      throw new Error(`${label} stream ended without [DONE]`);
    }
    if (!usage || !Number.isInteger(usage.prompt_tokens) || !Number.isInteger(usage.completion_tokens)) {
      throw new Error(`${label} missing usage counts`);
    }
    return {
      label,
      requestId,
      chunkId,
      submittedAt,
      headersAt,
      firstChunkAt,
      firstContentAt,
      lastContentAt,
      doneAt,
      durationMs: doneAt - submittedAt,
      finishReason,
      usage,
      metrics,
      timings,
      content,
      reasoning,
      contentTimestamps,
      promptProgress,
    };
  } finally {
    clearTimeout(timer);
  }
}

async function pollBackendDuring(opts, intervalMs, stopSignal) {
  const samples = [];
  while (!stopSignal.stopped) {
    try {
      const r = await fetchJson(`${opts.backendUrl}/status`, { headers: authHeaders(opts) });
      if (r.ok && r.json) {
        const s = summarizeStatus(r.json);
        samples.push({ t: Date.now(), ...s });
      }
    } catch {
      // ignore transient poll error
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return samples;
}

function assertPairedExecution({ streamA, streamB, markerA, markerB, beforeStatus, afterStatus, pollSamples, label, minCompletionTokens }) {
  if (streamA.usage.completion_tokens < minCompletionTokens || streamB.usage.completion_tokens < minCompletionTokens) {
    throw new Error(
      `${label}: insufficient completion tokens (A=${streamA.usage.completion_tokens}, B=${streamB.usage.completion_tokens}, min=${minCompletionTokens})`
    );
  }
  if (streamA.content.includes(markerB) || streamB.content.includes(markerA)) {
    throw new Error(`${label}: Marker leakage detected between Stream A and Stream B`);
  }
  if (!streamA.content.includes(markerA)) {
    throw new Error(`${label}: Stream A missing expected marker ${markerA}`);
  }
  if (!streamB.content.includes(markerB)) {
    throw new Error(`${label}: Stream B missing expected marker ${markerB}`);
  }
  if (streamA.chunkId && streamB.chunkId && streamA.chunkId === streamB.chunkId) {
    throw new Error(`${label}: Duplicate completion id ${streamA.chunkId}`);
  }
  if (streamA.requestId && streamB.requestId && streamA.requestId === streamB.requestId) {
    throw new Error(`${label}: Duplicate X-Splash-Request-Id ${streamA.requestId}`);
  }

  const startOverlap = Math.max(streamA.firstContentAt ?? streamA.firstChunkAt, streamB.firstContentAt ?? streamB.firstChunkAt);
  const endOverlap = Math.min(streamA.doneAt, streamB.doneAt);
  const overlapMs = endOverlap - startOverlap;
  if (!(overlapMs > 0)) {
    throw new Error(
      `${label}: Streams did not overlap in wall clock (overlapMs=${overlapMs}; A=[${streamA.firstContentAt},${streamA.doneAt}], B=[${streamB.firstContentAt},${streamB.doneAt}])`
    );
  }

  const b2Delta = afterStatus.b2 - beforeStatus.b2;
  const b1Delta = afterStatus.b1 - beforeStatus.b1;
  if (!(b2Delta > 0)) {
    throw new Error(`${label}: No width-2 decode batches (b2 delta == ${b2Delta}, b1 delta == ${b1Delta})`);
  }

  if (afterStatus.capacityFailures > beforeStatus.capacityFailures) {
    throw new Error(`${label}: capacity_failures incremented by ${afterStatus.capacityFailures - beforeStatus.capacityFailures}`);
  }
  if (afterStatus.metalFailures > beforeStatus.metalFailures) {
    throw new Error(`${label}: metal_failures incremented by ${afterStatus.metalFailures - beforeStatus.metalFailures}`);
  }
  if (afterStatus.requestsFailed > beforeStatus.requestsFailed) {
    throw new Error(`${label}: requests.failed incremented by ${afterStatus.requestsFailed - beforeStatus.requestsFailed}`);
  }

  let maxConcurrentActive = 0;
  let maxSimultaneousTokens = 0;
  let maxKvAllocatedBytes = afterStatus.kvAllocatedBytes;
  let maxChargedBytes = afterStatus.chargedBytes;
  let minHostHeadroomBytes = afterStatus.hostHeadroomBytes ?? Number.POSITIVE_INFINITY;
  let maxPhysFootprintBytes = afterStatus.physFootprintBytes ?? 0;
  for (const s of pollSamples) {
    if (s.activeRequests.length > maxConcurrentActive) maxConcurrentActive = s.activeRequests.length;
    if (s.activeRequests.length >= 2) {
      const sumTok = s.activeRequests.reduce((acc, r) => acc + (r.prompt_tokens || 0) + (r.generated_tokens || 0), 0);
      if (sumTok > maxSimultaneousTokens) maxSimultaneousTokens = sumTok;
    }
    if (s.kvAllocatedBytes > maxKvAllocatedBytes) maxKvAllocatedBytes = s.kvAllocatedBytes;
    if (s.chargedBytes > maxChargedBytes) maxChargedBytes = s.chargedBytes;
    if (s.hostHeadroomBytes != null && s.hostHeadroomBytes < minHostHeadroomBytes) {
      minHostHeadroomBytes = s.hostHeadroomBytes;
    }
    if ((s.physFootprintBytes ?? 0) > maxPhysFootprintBytes) {
      maxPhysFootprintBytes = s.physFootprintBytes;
    }
  }

  return {
    overlapMs,
    b1Delta,
    b2Delta,
    resourceSuspensionsDelta: afterStatus.resourceSuspensions - beforeStatus.resourceSuspensions,
    deniedReservationsDelta: afterStatus.deniedReservations - beforeStatus.deniedReservations,
    maxConcurrentActive,
    maxSimultaneousTokens,
    maxKvAllocatedBytes,
    maxChargedBytes,
    minHostHeadroomBytes: Number.isFinite(minHostHeadroomBytes) ? minHostHeadroomBytes : null,
    maxPhysFootprintBytes,
  };
}

async function runOverlapStage(opts, modelId, runId) {
  const before = summarizeStatus((await fetchJson(`${opts.backendUrl}/status`, { headers: authHeaders(opts) })).json);
  const markerA = `ALPHA_PROBE_${runId}`;
  const markerB = `BETA_PROBE_${runId}`;
  const makeReq = (marker, saltTag) => ({
    model: modelId,
    messages: [
      { role: "system", content: "Follow exact output instructions without commentary." },
      {
        role: "user",
        content: `Output exactly 45 numbered lines from 1 to 45. Format every line strictly as: ${marker} line <N> verified. Output all 45 lines.`,
      },
    ],
    reasoning_effort: "none",
    chat_template_kwargs: { enable_thinking: false },
    thinking_token_budget: 0,
    temperature: 0,
    max_tokens: opts.overlapMaxTokens,
    stream: true,
    stream_options: { include_usage: true },
    return_progress: true,
    cache_salt: `probe-overlap-${saltTag}-${runId}`,
  });

  const bodyA = makeReq(markerA, "a");
  const bodyB = makeReq(markerB, "b");
  const ptA = await countPromptTokens(opts, bodyA);
  const ptB = await countPromptTokens(opts, bodyB);
  enforceAgentWindow(ptA, bodyA.max_tokens);
  enforceAgentWindow(ptB, bodyB.max_tokens);

  const stopSignal = { stopped: false };
  const pollPromise = pollBackendDuring(opts, Math.min(opts.pollIntervalMs, 150), stopSignal);
  let streamA, streamB;
  try {
    [streamA, streamB] = await Promise.all([
      streamCompletion(opts, "Overlap-A", bodyA, 180_000),
      streamCompletion(opts, "Overlap-B", bodyB, 180_000),
    ]);
  } finally {
    stopSignal.stopped = true;
  }
  const pollSamples = await pollPromise;
  const after = summarizeStatus((await fetchJson(`${opts.backendUrl}/status`, { headers: authHeaders(opts) })).json);

  enforceAgentWindow(streamA.usage.prompt_tokens, streamA.usage.completion_tokens);
  enforceAgentWindow(streamB.usage.prompt_tokens, streamB.usage.completion_tokens);

  const stats = assertPairedExecution({
    streamA,
    streamB,
    markerA,
    markerB,
    beforeStatus: before,
    afterStatus: after,
    pollSamples,
    label: "PairedOverlap",
    minCompletionTokens: 100,
  });

  return { streamA, streamB, stats };
}

async function runFullWindowStage(opts, modelId, runId) {
  const before = summarizeStatus((await fetchJson(`${opts.backendUrl}/status`, { headers: authHeaders(opts) })).json);
  const markerA = `FULL_ALPHA_${runId}`;
  const markerB = `FULL_BETA_${runId}`;
  const targetPrompt = opts.fullPromptTarget;
  const maxTok = opts.fullMaxTokens;
  enforceAgentWindow(targetPrompt, maxTok, AGENT_WINDOW_TOKENS);

  const [calA, calB] = await Promise.all([
    buildCalibratedPrompt(opts, modelId, {
      targetTokens: targetPrompt,
      toleranceBelow: 192,
      prefix: "Northridge",
      tailInstruction: `Acknowledge all records and output exactly 120 numbered lines. Line k (1 to 120) must be: ${markerA} row <k> ok.`,
      cacheSalt: `probe-full-a-${runId}`,
    }),
    buildCalibratedPrompt(opts, modelId, {
      targetTokens: targetPrompt,
      toleranceBelow: 192,
      prefix: "Southbay",
      tailInstruction: `Acknowledge all records and output exactly 120 numbered lines. Line k (1 to 120) must be: ${markerB} row <k> ok.`,
      cacheSalt: `probe-full-b-${runId}`,
    }),
  ]);

  enforceAgentWindow(calA.calibratedPromptTokens, maxTok, AGENT_WINDOW_TOKENS);
  enforceAgentWindow(calB.calibratedPromptTokens, maxTok, AGENT_WINDOW_TOKENS);

  const bodyA = {
    ...calA.body,
    max_tokens: maxTok,
    stream: true,
    stream_options: { include_usage: true },
    return_progress: true,
  };
  const bodyB = {
    ...calB.body,
    max_tokens: maxTok,
    stream: true,
    stream_options: { include_usage: true },
    return_progress: true,
  };

  const stopSignal = { stopped: false };
  const pollPromise = pollBackendDuring(opts, opts.pollIntervalMs, stopSignal);
  let streamA, streamB;
  try {
    [streamA, streamB] = await Promise.all([
      streamCompletion(opts, "FullWindow-A", bodyA, 600_000),
      streamCompletion(opts, "FullWindow-B", bodyB, 600_000),
    ]);
  } finally {
    stopSignal.stopped = true;
  }
  const pollSamples = await pollPromise;
  const after = summarizeStatus((await fetchJson(`${opts.backendUrl}/status`, { headers: authHeaders(opts) })).json);

  enforceAgentWindow(streamA.usage.prompt_tokens, streamA.usage.completion_tokens, AGENT_WINDOW_TOKENS);
  enforceAgentWindow(streamB.usage.prompt_tokens, streamB.usage.completion_tokens, AGENT_WINDOW_TOKENS);

  const stats = assertPairedExecution({
    streamA,
    streamB,
    markerA,
    markerB,
    beforeStatus: before,
    afterStatus: after,
    pollSamples,
    label: "Simultaneous64Kx2",
    minCompletionTokens: 100,
  });

  if (stats.maxConcurrentActive < 2) {
    throw new Error(
      `Simultaneous64Kx2: Engine did not keep both 64K requests resident simultaneously (maxConcurrentActive=${stats.maxConcurrentActive}, resourceSuspensionsDelta=${stats.resourceSuspensionsDelta})`
    );
  }
  if (stats.resourceSuspensionsDelta > 0) {
    throw new Error(
      `Simultaneous64Kx2: Hit ${stats.resourceSuspensionsDelta} resource suspension(s) during paired 64K run`
    );
  }

  return { calA: calA.calibratedPromptTokens, calB: calB.calibratedPromptTokens, streamA, streamB, stats };
}

async function runNegativeControls(opts, modelId) {
  const hdrs = { "Content-Type": "application/json", ...authHeaders(opts) };

  // 1. Client-side 64K guard must reject prompt + output reserve > 65536
  let threw64k = false;
  try {
    enforceAgentWindow(65000, 2048, AGENT_WINDOW_TOKENS);
  } catch (err) {
    threw64k = /64K budget exceeded/.test(err.message);
  }
  if (!threw64k) {
    throw new Error("Negative control failed: enforceAgentWindow allowed >65536");
  }

  // 2. Backend/gateway must reject >= 131072 prompt tokens (400 context_length_exceeded) before GPU execution
  const overflowLines = Array.from({ length: 10200 }, (_, i) => `k${i} `).join("");
  const overflowMsg = Array.from({ length: 14 }, () => overflowLines).join("\n");
  const overflowBody = {
    model: modelId,
    messages: [{ role: "user", content: overflowMsg }],
    max_tokens: 1,
    reasoning_effort: "none",
    chat_template_kwargs: { enable_thinking: false },
  };
  const overflowCount = await countPromptTokens(opts, overflowBody);
  if (overflowCount < MODEL_CONTEXT_TOKENS) {
    throw new Error(`Negative control setup bug: overflowCount=${overflowCount} < ${MODEL_CONTEXT_TOKENS}`);
  }
  const overflowRes = await fetchJson(`${opts.gatewayUrl}/v1/chat/completions`, {
    method: "POST",
    headers: hdrs,
    body: JSON.stringify(overflowBody),
  });
  if (overflowRes.status !== 400) {
    throw new Error(`Expected 400 rejection for >=131072 token prompt, got HTTP ${overflowRes.status}: ${overflowRes.text}`);
  }

  // 3. Invalid max_tokens: 0 -> HTTP 400
  const zeroMaxRes = await fetchJson(`${opts.gatewayUrl}/v1/chat/completions`, {
    method: "POST",
    headers: hdrs,
    body: JSON.stringify({ model: modelId, messages: [{ role: "user", content: "hi" }], max_tokens: 0 }),
  });
  if (zeroMaxRes.status !== 400) {
    throw new Error(`Expected 400 rejection for max_tokens=0, got HTTP ${zeroMaxRes.status}`);
  }

  // 4. Invalid reasoning_effort -> HTTP 400
  const badEffortRes = await fetchJson(`${opts.gatewayUrl}/v1/chat/completions`, {
    method: "POST",
    headers: hdrs,
    body: JSON.stringify({
      model: modelId,
      messages: [{ role: "user", content: "hi" }],
      reasoning_effort: "invalid_effort_probe",
      max_tokens: 1,
    }),
  });
  if (badEffortRes.status !== 400) {
    throw new Error(`Expected 400 rejection for invalid reasoning_effort, got HTTP ${badEffortRes.status}`);
  }

  // 5. Gateway /studio/tool without X-Splash-Studio: 1 -> HTTP 403
  const toolGuardRes = await fetchJson(`${opts.gatewayUrl}/studio/tool`, {
    method: "POST",
    headers: hdrs,
    body: JSON.stringify({ name: "list_skills", arguments: {} }),
  });
  if (toolGuardRes.status !== 403) {
    throw new Error(`Expected 403 rejection on /studio/tool without X-Splash-Studio header, got HTTP ${toolGuardRes.status}`);
  }

  return {
    agent64kGuardRejected: true,
    model128kOverflowStatus: overflowRes.status,
    model128kOverflowPromptTokens: overflowCount,
    zeroMaxTokensStatus: zeroMaxRes.status,
    invalidReasoningEffortStatus: badEffortRes.status,
    toolHeaderGuardStatus: toolGuardRes.status,
  };
}

export async function runLiveSuite(opts) {
  const runId = crypto.randomBytes(4).toString("hex");
  const preflight = await runPreflight(opts);
  const tokenizer = await runTokenizerChecks(opts, preflight.modelId);
  const overlap = await runOverlapStage(opts, preflight.modelId, runId);
  const fullWindow = opts.skipFullWindow
    ? { skipped: true }
    : await runFullWindowStage(opts, preflight.modelId, runId);
  const negativeControls = await runNegativeControls(opts, preflight.modelId);
  return { runId, preflight, tokenizer, overlap, fullWindow, negativeControls };
}

// --- Deterministic Self-Test + Sabotage Suite (zero model/GPU calls) -----------------------

function createMockStack(expectedHtmlBuffer) {
  const state = {
    faults: {
      kvFormatBf16: false,
      htmlMismatch: false,
      activeChat: false,
      serializeStreams: false,
      crossLeak: false,
      overflow64kResponse: false,
      accept128kOverflow: false,
      skipB2: false,
      resourceSuspension: false,
    },
    b1: 100,
    b2: 0,
    resourceSuspensions: 0,
    active: new Map(),
    reqSeq: 0,
    serializeQueue: Promise.resolve(),
  };

  function tokenizeApprox(messages, tools) {
    const text = JSON.stringify({ messages, tools: tools || [] });
    // Roughly 1 token per ~4 chars, or word-aware so line calibration converges accurately
    const words = text.split(/\s+/).filter(Boolean);
    return Math.max(8, Math.round(words.length * 1.45) + (tools?.length ? 65 : 22));
  }

  function readBody(req) {
    return new Promise((resolve, reject) => {
      const chunks = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        try {
          resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString("utf8")) : {});
        } catch (err) {
          reject(err);
        }
      });
      req.on("error", reject);
    });
  }

  const gateway = http.createServer(async (req, res) => {
    const urlPath = req.url.split("?")[0];
    if (req.method === "GET" && urlPath === "/") {
      const body = state.faults.htmlMismatch
        ? Buffer.concat([expectedHtmlBuffer, Buffer.from("<!-- sabotaged -->")])
        : expectedHtmlBuffer;
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(body);
      return;
    }
    if (req.method === "GET" && urlPath === "/status") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ready: true, maximum_context_tokens: 131072, backend: "splash" }));
      return;
    }
    if (req.method === "GET" && urlPath === "/v1/models") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          object: "list",
          data: [
            {
              id: "local/inkling-2-mini",
              object: "model",
              max_model_len: 131072,
              context_length: 131072,
              capabilities: { thinking: true, reasoning_effort: true, tools: true, vision: true, message_boundary: null },
            },
          ],
        })
      );
      return;
    }
    if (req.method === "POST" && urlPath === "/studio/tool") {
      if (req.headers["x-splash-studio"] !== "1") {
        res.writeHead(403, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { message: "studio tools answer only the gateway's own page" } }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
      return;
    }
    if (req.method === "POST" && urlPath === "/apply-template") {
      const body = await readBody(req);
      const count = tokenizeApprox(body.messages, body.tools);
      if (body._studio_count_tokens) {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ prompt_token_count: count }));
        return;
      }
      if (body._splash_token_ids) {
        const ids = Array.from({ length: count }, (_, i) => i + 10);
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ prompt: "<mock>", prompt_tokens: ids }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ prompt: "<mock>" }));
      return;
    }
    if (req.method === "POST" && urlPath === "/v1/chat/completions") {
      const body = await readBody(req);
      const promptTokens = tokenizeApprox(body.messages, body.tools);
      if (!state.faults.accept128kOverflow && promptTokens >= MODEL_CONTEXT_TOKENS) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { code: "context_length_exceeded", message: "too long" } }));
        return;
      }
      if (typeof body.max_tokens === "number" && body.max_tokens <= 0) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { message: "max_tokens must be a positive integer" } }));
        return;
      }
      if (body.reasoning_effort && !["none", "minimal", "low", "medium", "high", "xhigh", "max"].includes(body.reasoning_effort)) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: { message: "invalid reasoning_effort" } }));
        return;
      }

      const runHandler = async () => {
        const rid = ++state.reqSeq;
        const userText = String(body.messages?.[body.messages.length - 1]?.content || "");
        const m = userText.match(/((?:ALPHA_PROBE|BETA_PROBE|FULL_ALPHA|FULL_BETA)_[0-9a-f]+)/);
        const marker = m ? m[1] : `MOCK_${rid}`;
        const emitMarker =
          state.faults.crossLeak && marker.includes("ALPHA")
            ? `${marker} ${marker.replace("ALPHA", "BETA")}`
            : marker;
        const reportedPromptTokens = state.faults.overflow64kResponse ? 65400 : promptTokens;
        const completionTokens = state.faults.overflow64kResponse ? 300 : Math.min(body.max_tokens || 160, 140);

        state.active.set(rid, { id: rid, phase: "decode", prompt_tokens: reportedPromptTokens, generated_tokens: 0 });
        res.writeHead(200, {
          "Content-Type": "text/event-stream",
          "X-Splash-Request-Id": `req_mock_${rid}`,
          "Cache-Control": "no-cache",
        });
        res.write(`data: ${JSON.stringify({ id: `chatcmpl-${rid}`, choices: [{ index: 0, delta: { role: "assistant", content: "" }, finish_reason: null }] })}\n\n`);
        for (let step = 0; step < 6; step++) {
          await new Promise((r) => setTimeout(r, 25));
          if (state.active.size >= 2 && !state.faults.skipB2) state.b2 += 1;
          else state.b1 += 1;
          if (state.faults.resourceSuspension && reportedPromptTokens > 10000 && step === 2) {
            state.resourceSuspensions += 1;
          }
          const activeRec = state.active.get(rid);
          if (activeRec) activeRec.generated_tokens += Math.floor(completionTokens / 6);
          const piece = step === 0 ? `${emitMarker} line 1 verified\n` : `${emitMarker} line ${step + 1} verified\n`;
          res.write(`data: ${JSON.stringify({ id: `chatcmpl-${rid}`, choices: [{ index: 0, delta: { content: piece }, finish_reason: null }] })}\n\n`);
        }
        state.active.delete(rid);
        res.write(
          `data: ${JSON.stringify({
            id: `chatcmpl-${rid}`,
            choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
            usage: { prompt_tokens: reportedPromptTokens, completion_tokens: completionTokens, total_tokens: reportedPromptTokens + completionTokens },
          })}\n\n`
        );
        res.write("data: [DONE]\n\n");
        res.end();
      };

      if (state.faults.serializeStreams) {
        state.serializeQueue = state.serializeQueue.then(runHandler);
        await state.serializeQueue;
      } else {
        await runHandler();
      }
      return;
    }
    res.writeHead(404);
    res.end();
  });

  const backend = http.createServer((req, res) => {
    const activeList = Array.from(state.active.values());
    if (state.faults.activeChat && activeList.length === 0) {
      activeList.push({ id: 999, phase: "decode", prompt_tokens: 100, generated_tokens: 5 });
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        schema_version: 8,
        ready: true,
        maximum_context_tokens: 131072,
        memory_pressure: "normal",
        identity: { kv: { format: state.faults.kvFormatBf16 ? "bf16" : "int8" } },
        memory_plan: {
          model: { kv_format: state.faults.kvFormatBf16 ? "bf16" : "int8" },
          budget: {
            maximum_batch_width: 2,
            kv_capacity_tokens: 205856,
            kv_capacity_pages: 6433,
            kv_capacity_bytes: 4359979008,
            kv_page_bytes: 3244032,
            kv_window: { slim_page_bytes: 540672, floor_pages: 289 },
            hard_budget_bytes: 18253611008,
            dynamic_budget_bytes: 4433447408,
          },
        },
        memory_governor: {
          limit_bytes: 18253611008,
          charged_bytes: 13752382992,
          headroom_bytes: 4501228016,
          host_available_bytes: 3918741504,
          host_spare_bytes: 3266658304,
          host_spare_reserve_bytes: 2147483648,
          host_headroom_bytes: 1119174656,
          pressure: "normal",
          system_pressure: "normal",
          growth_allowed: true,
          denied_reservations: 0,
          host_telemetry: { phys_footprint_bytes: 13780242320 },
        },
        kv: { pages_allocated: 640, allocated_bytes: 519045120, pages_cache: 463, pages_free: 177, window: { slim_pages: 463, full_pages: 0, pinned_blocks: 77 } },
        cache: { resource_suspensions: state.resourceSuspensions },
        scheduler: {
          queued: 0,
          prefilling: 0,
          decoding: activeList.length,
          decode_batches_by_width: { b1: state.b1, b2: state.b2 },
        },
        frontend: { preparation_capacity: 2 },
        warmup: { decode_b2: true },
        metrics: { capacity_failures: 0, metal_failures: 0 },
        requests: { submitted: 10, completed: 10, failed: 0 },
        http: { requests: { active: activeList.length } },
        active_requests: activeList,
      })
    );
  });

  const manager = http.createServer((req, res) => {
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        active_id: "current-inkling-2-mini",
        kv_format: state.faults.kvFormatBf16 ? "bf16" : "int8",
        switching: false,
        target_name: null,
        error: null,
        ready: true,
      })
    );
  });

  return { state, gateway, backend, manager };
}

async function runSelfTest(opts) {
  const expectedHtml = fs.existsSync(opts.expectedHtmlPath)
    ? fs.readFileSync(opts.expectedHtmlPath)
    : Buffer.from("<html>mock studio</html>");
  const mockExpectedPath = fs.existsSync(opts.expectedHtmlPath)
    ? opts.expectedHtmlPath
    : path.join(os.tmpdir(), `probe-mock-studio-${process.pid}.html`);
  if (!fs.existsSync(opts.expectedHtmlPath)) {
    fs.writeFileSync(mockExpectedPath, expectedHtml);
  }

  const mock = createMockStack(expectedHtml);
  await Promise.all([
    new Promise((r) => mock.gateway.listen(0, "127.0.0.1", r)),
    new Promise((r) => mock.backend.listen(0, "127.0.0.1", r)),
    new Promise((r) => mock.manager.listen(0, "127.0.0.1", r)),
  ]);

  const testOpts = {
    ...opts,
    mode: "live",
    gatewayUrl: `http://127.0.0.1:${mock.gateway.address().port}`,
    backendUrl: `http://127.0.0.1:${mock.backend.address().port}`,
    managerUrl: `http://127.0.0.1:${mock.manager.address().port}`,
    expectedHtmlPath: mockExpectedPath,
    fullPromptTarget: 64000,
    fullMaxTokens: 1536,
    overlapMaxTokens: 140,
    pollIntervalMs: 30,
  };

  const sabotageCases = [
    { name: "kv_format_bf16", flag: "kvFormatBf16", expect: /Active KV format is not int8/ },
    { name: "html_digest_mismatch", flag: "htmlMismatch", expect: /Served studio\.html digest mismatch/ },
    { name: "active_chat_guard", flag: "activeChat", expect: /Active chat in progress/ },
    { name: "serialized_streams", flag: "serializeStreams", expect: /did not overlap/ },
    { name: "no_b2_batches", flag: "skipB2", expect: /No width-2 decode batches/ },
    { name: "resource_suspension_during_64k", flag: "resourceSuspension", expect: /resource suspension/ },
    { name: "cross_stream_marker_leak", flag: "crossLeak", expect: /Marker leakage detected/ },
    { name: "64k_window_overflow", flag: "overflow64kResponse", expect: /64K budget exceeded/ },
    { name: "128k_overflow_accepted", flag: "accept128kOverflow", expect: /Expected 400 rejection/ },
  ];

  try {
    const happy = await runLiveSuite(testOpts);
    assert.equal(happy.preflight.backendSummary.kvFormat, "int8");
    assert.ok(happy.overlap.stats.b2Delta > 0);
    assert.ok(happy.fullWindow.stats.maxConcurrentActive === 2);
    assert.ok(happy.fullWindow.stats.maxSimultaneousTokens >= 128000);

    const sabotageResults = [];
    for (const sc of sabotageCases) {
      mock.state.faults[sc.flag] = true;
      let caught = null;
      try {
        await runLiveSuite(testOpts);
      } catch (err) {
        caught = err;
      } finally {
        mock.state.faults[sc.flag] = false;
        mock.state.resourceSuspensions = 0;
      }
      assert.ok(caught, `Sabotage ${sc.name} unexpectedly passed!`);
      assert.match(caught.message, sc.expect, `Sabotage ${sc.name} wrong error: ${caught.message}`);
      sabotageResults.push({ name: sc.name, observedFailure: caught.message });
    }

    console.log(
      JSON.stringify(
        {
          status: "SELFTEST_PASS",
          happySummary: {
            overlapMs: happy.overlap.stats.overlapMs,
            overlapB2Delta: happy.overlap.stats.b2Delta,
            fullCalibratedTokens: [happy.fullWindow.calA, happy.fullWindow.calB],
            fullSimultaneousMaxTokens: happy.fullWindow.stats.maxSimultaneousTokens,
            fullB2Delta: happy.fullWindow.stats.b2Delta,
          },
          sabotageVerified: sabotageResults,
        },
        null,
        2
      )
    );
  } finally {
    await Promise.all([
      new Promise((r) => mock.gateway.close(r)),
      new Promise((r) => mock.backend.close(r)),
      new Promise((r) => mock.manager.close(r)),
    ]);
    if (mockExpectedPath !== opts.expectedHtmlPath && fs.existsSync(mockExpectedPath)) {
      fs.unlinkSync(mockExpectedPath);
    }
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.mode === "selftest") {
    await runSelfTest(opts);
    return;
  }
  if (opts.mode === "preflight") {
    const preflight = await runPreflight(opts);
    console.log(JSON.stringify({ status: "PREFLIGHT_PASS", preflight }, null, 2));
    return;
  }
  const result = await runLiveSuite(opts);
  const summary = {
    status: "LIVE_PASS",
    runId: result.runId,
    htmlSha1: result.preflight.htmlSha1,
    htmlSha256: result.preflight.htmlSha256,
    modelId: result.preflight.modelId,
    pooledKvAnalysis: result.preflight.pooledKvAnalysis,
    tokenizer: result.tokenizer,
    overlap: {
      a: {
        requestId: result.overlap.streamA.requestId,
        promptTokens: result.overlap.streamA.usage.prompt_tokens,
        completionTokens: result.overlap.streamA.usage.completion_tokens,
        firstContentAt: result.overlap.streamA.firstContentAt,
        doneAt: result.overlap.streamA.doneAt,
        durationMs: result.overlap.streamA.durationMs,
      },
      b: {
        requestId: result.overlap.streamB.requestId,
        promptTokens: result.overlap.streamB.usage.prompt_tokens,
        completionTokens: result.overlap.streamB.usage.completion_tokens,
        firstContentAt: result.overlap.streamB.firstContentAt,
        doneAt: result.overlap.streamB.doneAt,
        durationMs: result.overlap.streamB.durationMs,
      },
      stats: result.overlap.stats,
    },
    fullWindow: result.fullWindow.skipped
      ? { skipped: true }
      : {
          calibratedPromptTokens: [result.fullWindow.calA, result.fullWindow.calB],
          a: {
            requestId: result.fullWindow.streamA.requestId,
            promptTokens: result.fullWindow.streamA.usage.prompt_tokens,
            completionTokens: result.fullWindow.streamA.usage.completion_tokens,
            firstContentAt: result.fullWindow.streamA.firstContentAt,
            doneAt: result.fullWindow.streamA.doneAt,
            durationMs: result.fullWindow.streamA.durationMs,
          },
          b: {
            requestId: result.fullWindow.streamB.requestId,
            promptTokens: result.fullWindow.streamB.usage.prompt_tokens,
            completionTokens: result.fullWindow.streamB.usage.completion_tokens,
            firstContentAt: result.fullWindow.streamB.firstContentAt,
            doneAt: result.fullWindow.streamB.doneAt,
            durationMs: result.fullWindow.streamB.durationMs,
          },
          stats: {
            ...result.fullWindow.stats,
            maxKvAllocatedGiB: fmtGiB(result.fullWindow.stats.maxKvAllocatedBytes),
            maxChargedGiB: fmtGiB(result.fullWindow.stats.maxChargedBytes),
            minHostHeadroomMiB: fmtMiB(result.fullWindow.stats.minHostHeadroomBytes),
            maxPhysFootprintGiB: fmtGiB(result.fullWindow.stats.maxPhysFootprintBytes),
          },
        },
    negativeControls: result.negativeControls,
  };
  console.log(JSON.stringify(summary, null, 2));
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith("probe.mjs")) {
  main().catch((err) => {
    console.error(`PROBE_FAILED: ${err?.stack || err}`);
    process.exit(1);
  });
}
