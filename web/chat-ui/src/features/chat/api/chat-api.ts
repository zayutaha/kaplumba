// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  forgetThreadReads,
  inFlightThreadReads,
  type InFlightThreadRead,
} from "./thread-read-cache.ts";
import { skillLoadCardEvent } from "./skill-load-event";
import { authFetch, getAuthSessionEpoch } from "@/features/auth";
import { prepareHfTokenForUse } from "@/features/hf-auth";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
// These helpers are deliberately API-layer-only, not part of their features' public barrels.
// eslint-disable-next-line no-restricted-imports
import {
  abortError,
  combineAbortSignals,
  disposableTimeoutSignal,
} from "@/features/hub/lib/abort-signals";
// eslint-disable-next-line no-restricted-imports
import { hubTokenHeader } from "@/features/hub/lib/hub-token-header";
// eslint-disable-next-line no-restricted-imports
import { isHuggingFaceOffline } from "@/features/hub/lib/network";
import { dismissCarveoutAdviceForModel, showCarveoutAdvice } from "@/features/igpu-carveout";
// eslint-disable-next-line no-restricted-imports
import { consumeNativePathToken } from "@/features/native-intents/api";
// eslint-disable-next-line no-restricted-imports
import { checkDiskSpace } from "@/features/settings/low-disk-check";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import {
  type ModelRuntime,
  withModelLoadNotice,
} from "@/lib/model-lifecycle-events";
import type { AgentsMdRecord } from "../utils/agents-md";
import { showLoadWarning } from "../utils/load-warning-toast";
import type {
  MessageRecord,
  ModelType,
  ProjectRecord,
  ThreadRecord,
} from "../types";
import type {
  ApiMonitorEntry,
  ApiMonitorResponse,
  AudioGenerationResponse,
  GgufVariantsResponse,
  InferenceStatusResponse,
  ListLorasResponse,
  ListModelsResponse,
  LoadModelRequest,
  LoadModelResponse,
  OpenAIChatChunk,
  OpenAIChatCompletionsRequest,
  UnloadModelRequest,
  ValidateModelResponse,
} from "../types/api";
import {
  CHAT_HISTORY_REVISION_KEY,
  publishChatHistoryRevision,
} from "../utils/chat-history-revision";
import {
  type GgufVariantsRequestOptions,
  ggufVariantsQuery,
  runBoundedVariantsRequest,
} from "./gguf-variants-request";
import { assertCompletedPaddedBody } from "./padded-response";
import {
  type LengthStopCause,
  lengthStopCause,
  windowEvidenceCount,
} from "./generation-length.ts";

export const CHAT_HISTORY_UPDATED_EVENT = "unsloth-chat-history-updated";
// Bumped alongside that event so other tabs, which never receive it, can drop caches they built
// from a history this one has just changed.
export { CHAT_HISTORY_REVISION_KEY } from "../utils/chat-history-revision";
export const CHAT_PROJECTS_UPDATED_EVENT = "unsloth-chat-projects-updated";

export type ChatHistoryUpdatedDetail = {
  thread?: ThreadRecord;
  coalesce?: boolean;
};

// bounds the request itself so a wedged socket cannot stall every reader waiting on the write
const THREAD_WRITE_TIMEOUT_MS = 30_000;

/** authFetch under a disposed timeout, so the ponyfill path leaves no timer behind. */
async function threadWriteFetch(
  input: string,
  init: RequestInit,
  affected: readonly string[] | null,
  caller?: AbortSignal,
): Promise<Response> {
  const timeout = disposableTimeoutSignal(THREAD_WRITE_TIMEOUT_MS);
  if (caller === undefined) {
    try {
      return await authFetch(input, { ...init, signal: timeout.signal });
    } finally {
      timeout.dispose();
      forgetThreadReads(affected);
    }
  }
  // Either reason ends the request. Linked by hand rather than with AbortSignal.any, which Safari only got in 17.4.
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (caller.aborted) abort();
  caller.addEventListener("abort", abort);
  timeout.signal.addEventListener("abort", abort);
  try {
    return await authFetch(input, { ...init, signal: controller.signal });
  } finally {
    caller.removeEventListener("abort", abort);
    timeout.dispose();
    forgetThreadReads(affected);
  }
}

/** Thrown when the chat SSE stream ends without a terminal signal (`[DONE]` or a finish_reason
 *  chunk): the connection dropped mid-generation, surfaced as an interrupted state. */
export class StreamInterruptedError extends Error {
  constructor() {
    super(
      "Response interrupted: the connection dropped before the model finished. " +
        "Use Retry to regenerate.",
    );
    this.name = "StreamInterruptedError";
  }
}

const LENGTH_STOP_ADVICE: Record<LengthStopCause, string> = {
  max_tokens:
    "The model reached the Max Tokens limit before producing a final answer. " +
    "Increase Max Tokens or disable thinking, then retry.",
  // The context window can bind even when Max Tokens is finite.
  context_length:
    "The model ran out of room to answer: thinking used what the context window " +
    "had left after the prompt, before any answer was written. Raising Max " +
    "Tokens cannot create room the window does not have -- increase the " +
    "Context Length in Model settings, or disable thinking, then retry.",
  // No Studio setting controls a connected model's window.
  context_window:
    "The conversation filled the model's context window before an answer was " +
    "written. Start a new chat, or shorten this one, then retry.",
  // Unknown cause: offer both remedies.
  unknown:
    "The model hit Max Tokens or its context window before answering. Increase " +
    "Max Tokens, disable thinking, or start a new chat.",
};

/** Thrown when a reasoning model consumes its output budget before emitting any standard content,
 *  so the chat UI can explain a completed stream holding only a thinking panel. */
export class GenerationLengthError extends Error {
  readonly stopCause: LengthStopCause;

  constructor(stopCause: LengthStopCause) {
    super(LENGTH_STOP_ADVICE[stopCause]);
    this.name = "GenerationLengthError";
    this.stopCause = stopCause;
  }
}

/** Announces a history change to this document and, through localStorage, to the others.
 *  `coalesce` is for the per-chunk streaming path alone: it holds the cross-tab write until
 *  the writes stop. Structural changes must not use it. */
export function notifyChatHistoryUpdated(
  detail: ChatHistoryUpdatedDetail = {},
): void {
  if (typeof window !== "undefined") {
    const coalesce = detail.coalesce === true;
    // detail lets a listener tell a chunk save from a structural change (isCoalescedHistoryEvent)
    window.dispatchEvent(
      new CustomEvent<ChatHistoryUpdatedDetail>(CHAT_HISTORY_UPDATED_EVENT, {
        detail: { ...detail, coalesce },
      }),
    );
    // The event above is same-document; a storage write is what crosses.
    publishChatHistoryRevision(coalesce);
  }
}

export function subscribeChatHistoryUpdated(
  listener: (detail: ChatHistoryUpdatedDetail) => void,
): () => void {
  if (typeof window === "undefined") return () => {};
  const onEvent = (event: Event) =>
    listener((event as CustomEvent<ChatHistoryUpdatedDetail>).detail ?? {});
  window.addEventListener(CHAT_HISTORY_UPDATED_EVENT, onEvent);
  return () => window.removeEventListener(CHAT_HISTORY_UPDATED_EVENT, onEvent);
}

const THREAD_READ_JOIN_MS = 2_000;

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key === CHAT_HISTORY_REVISION_KEY) forgetThreadReads(null);
  });
}

async function readThreadRecord(
  threadId: string,
  signal?: AbortSignal,
): Promise<ThreadRecord | null> {
  if (threadId.startsWith("__LOCALID_")) return null;
  try {
    const response = await authFetch(
      `/api/v1/chats/${encodeURIComponent(threadId)}`,
      signal ? { signal } : undefined,
    );
    if (response.status === 404) return null;
    if (response.ok) {
      const chat = await response.json();
      return {
        id: chat.id,
        title: chat.title,
        modelType: "base",
        archived: false,
        createdAt: chat.created_at_ms,
        updatedAt: chat.updated_at_ms,
        settings: {
          temperature: chat.settings?.temperature,
          topP: chat.settings?.top_p,
          topK: chat.settings?.top_k,
          minP: chat.settings?.min_p,
          repetitionPenalty: chat.settings?.repetition_penalty,
          systemPrompt: chat.system_prompt,
        },
      };
    }
  } catch {}
  return null;
}

function shareThreadRead(
  threadId: string,
  signal?: AbortSignal,
): Promise<ThreadRecord | null> {
  if (signal?.aborted) return Promise.reject(abortError(signal));
  let shared = inFlightThreadReads.get(threadId);
  const authEpoch = getAuthSessionEpoch();
  if (
    !shared
    || shared.authEpoch !== authEpoch
    || performance.now() - shared.startedAt > THREAD_READ_JOIN_MS
  ) {
    const controller = new AbortController();
    const started: InFlightThreadRead = {
      controller,
      readers: 0,
      startedAt: performance.now(),
      authEpoch,
      promise: readThreadRecord(threadId, controller.signal),
    };
    const forget = () => {
      if (inFlightThreadReads.get(threadId) === started) {
        inFlightThreadReads.delete(threadId);
      }
    };
    started.promise.then(forget, forget);
    inFlightThreadReads.set(threadId, started);
    shared = started;
  }
  shared.readers += 1;
  if (!signal) return shared.promise;
  const joined = shared;
  return new Promise<ThreadRecord | null>((resolve, reject) => {
    const onAbort = () => {
      joined.readers -= 1;
      if (inFlightThreadReads.get(threadId) === joined) {
        inFlightThreadReads.delete(threadId);
      }
      if (joined.readers === 0) joined.controller.abort(signal.reason);
      reject(abortError(signal));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    joined.promise.then(resolve, reject).finally(() => {
      signal.removeEventListener("abort", onAbort);
    });
  });
}

export function notifyChatProjectsUpdated(): void {
  notifyChatHistoryUpdated();
  if (typeof window !== "undefined") {
    window.dispatchEvent(new Event(CHAT_PROJECTS_UPDATED_EVENT));
  }
}

function parseErrorText(status: number, body: unknown): string {
  return formatApiErrorBody(body) ?? `Request failed (${status})`;
}

/** `/api/inference/load` and `/unload` pad their body so a proxy cannot time the request out,
 *  which commits the status early: a later failure can only arrive as `_deferred_error`. */
function deferredError(
  body: unknown,
): { status: number; message: string } | null {
  const deferred =
    body && typeof body === "object"
      ? (
          body as {
            _deferred_error?: { status_code?: unknown; detail?: unknown };
          }
        )._deferred_error
      : undefined;
  if (!deferred || typeof deferred !== "object") return null;
  const status =
    typeof deferred.status_code === "number" ? deferred.status_code : 500;
  return {
    status,
    message: parseErrorText(status, { detail: deferred.detail }),
  };
}

/** `paddedLabel` opts a caller into `assertCompletedPaddedBody`; only the two padded routes may,
 *  since a truncated body means unfinished there but is legitimate elsewhere. */
async function parseJsonOrThrow<T>(
  response: Response,
  paddedLabel?: string,
): Promise<T> {
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(parseErrorText(response.status, body));
  }
  const deferred = deferredError(body);
  if (deferred) {
    throw new Error(deferred.message);
  }
  if (paddedLabel !== undefined) {
    assertCompletedPaddedBody(body, paddedLabel);
  }
  return body as T;
}

export async function listModels(): Promise<ListModelsResponse> {
  try {
    const response = await authFetch("/api/v1/models");
    if (response.ok) {
      const catalog = await response.json();
      if (Array.isArray(catalog.models) && catalog.models.length > 0) {
        return {
          models: catalog.models.map((m: { id: string; name: string }) => ({
            id: m.id,
            name: m.name,
            is_vision: false,
          })),
          default_models: catalog.active_model
            ? [catalog.active_model]
            : [catalog.models[0].name],
        };
      }
    }
  } catch {}
  try {
    const response = await authFetch("/api/v1/status");
    if (response.ok) {
      const kaplumba = await response.json();
      return {
        models: [
          {
            id: kaplumba.model_name || "Kaplumba",
            name: kaplumba.model_name || "Kaplumba",
            is_vision: false,
          },
        ],
        default_models: [kaplumba.model_name || "Kaplumba"],
      };
    }
  } catch {}
  return {
    models: [{ id: "Kaplumba", name: "Kaplumba", is_vision: false }],
    default_models: ["Kaplumba"],
  };
}

export async function listLoras(
  outputsDir?: string,
): Promise<ListLorasResponse> {
  const query = outputsDir
    ? `?${new URLSearchParams({ outputs_dir: outputsDir }).toString()}`
    : "";
  try {
    const response = await authFetch(`/api/models/loras${query}`);
    const data = await parseJsonOrThrow<ListLorasResponse>(response);
    return { outputs_dir: data?.outputs_dir ?? "", loras: data?.loras ?? [] };
  } catch {
    return { outputs_dir: "", loras: [] };
  }
}

export async function getInferenceStatus(
  signal?: AbortSignal,
  _model?: string,
): Promise<InferenceStatusResponse> {
  try {
    const response = await authFetch("/api/v1/status", { signal });
    if (response.ok) {
      const k = await response.json();
      const modelName = k.model_name || "Kaplumba";
      const isReady = k.state === "ready" || k.state === "busy";
      const isLoading = k.state === "loading";
      return {
        active_model: isReady ? modelName : null,
        model_identifier: k.model_fingerprint || "preview-model-v1",
        is_vision: false,
        is_local_model: true,
        loading: isLoading ? [modelName] : [],
        loaded: isReady ? [modelName] : [],
        serving: isReady ? [modelName] : [],
        context_length: k.context_limit || 32768,
        max_context_length: k.context_limit || 32768,
        native_context_length: k.context_limit || 32768,
        inference: {
          top_k: k.top_k_limit || 64,
        },
      };
    }
  } catch {}
  return {
    active_model: "Kaplumba",
    model_identifier: "preview-model-v1",
    is_vision: false,
    is_local_model: true,
    loading: [],
    loaded: ["Kaplumba"],
    serving: ["Kaplumba"],
    context_length: 32768,
    max_context_length: 32768,
    native_context_length: 32768,
    inference: {
      top_k: 64,
    },
  };
}

export async function getApiMonitor(): Promise<ApiMonitorResponse> {
  const response = await authFetch("/api/inference/monitor");
  return parseJsonOrThrow<ApiMonitorResponse>(response);
}

export async function getApiMonitorEntry(
  id: string,
  includePrompt = true,
): Promise<ApiMonitorEntry> {
  const response = await authFetch(
    `/api/inference/monitor/${encodeURIComponent(id)}${includePrompt ? "" : "?include_prompt=false"}`,
  );
  return parseJsonOrThrow<ApiMonitorEntry>(response);
}

export async function clearApiMonitor(): Promise<void> {
  const response = await authFetch("/api/inference/monitor", {
    method: "DELETE",
  });
  await parseJsonOrThrow<{ cleared: boolean }>(response);
}

export interface ActiveGenerationsResponse {
  count: number;
  /** Conversations with a generation in flight. Shorter than `count` when a first turn started
   *  before its thread id was persisted. */
  thread_ids: string[];
  /** One entry per in-flight request. `kind` is "chat" unless it is an embeddings / completions /
   *  audio call, which has no conversation. */
  active?: { thread_id: string | null; kind?: string }[];
  parallel_slots: number;
}

/** Chats generating on the backend right now. Authoritative where `runningByThreadId` is not: that
 *  map is per-tab, empty after a reload and blind to a second tab, and /load 409s on these. */
export async function getActiveGenerations(
  model?: string,
): Promise<ActiveGenerationsResponse> {
  const query = model ? `?model=${encodeURIComponent(model)}` : "";
  const response = await authFetch(`/api/inference/active-generations${query}`);
  return parseJsonOrThrow<ActiveGenerationsResponse>(response);
}

export async function loadModel(
  payload: LoadModelRequest,
  options?: {
    signal?: AbortSignal;
    onRequestStart?: () => void;
    /** What is taking the slot. Chat ignores its own loads when reconciling, so an Audio load
     *  announced as "chat" left chat naming a model it had evicted. */
    runtime?: ModelRuntime;
  },
): Promise<LoadModelResponse> {
  const preparedToken = await prepareHfTokenForUse(payload.hf_token);
  // Tagged so auto-load can tell a user cancellation from a backend rejection.
  if (!preparedToken.proceed)
    throw Object.assign(new Error("Model load cancelled."), {
      unslothUserCancelled: true,
    });
  if (options?.signal?.aborted)
    throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
  options?.onRequestStart?.();
  // Announced after the token prompt, so a cancelled load never shows a row. The indicator
  // otherwise had nothing to show until its next 5s poll.
  return withModelLoadNotice(
    options?.runtime ?? "chat",
    payload.model_path ?? null,
    async () => {
      // The other way bytes reach the cache. The Hub download manager funnels its transfers
      // through requestStart, but an uncached model selected here is fetched by the BACKEND
      // inside this one request, by _maybe_auto_download_model in routes/inference.py, so it
      // passes no funnel on this side. Without this a load is free to fill the disk between
      // the mount reading and the next Hub operation, which is the case the notice is for.
      // Throttled like every other caller, so picking through several models costs one read.
      void checkDiskSpace();
      try {
        const response = await authFetch("/api/v1/models/load", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model: payload.model_path,
            ...payload,
            hf_token: preparedToken.token,
            native_path_lease: payload.nativePathLease ?? null,
            nativePathLease: undefined,
          }),
          signal: options?.signal,
        });
        const loaded = await parseJsonOrThrow<LoadModelResponse>(response, "Model load");
        // Unconditional: absent on nearly every load, anything malformed is ignored,
        // and the model is already resident by the time this runs. Both identities are
        // passed -- a cached Hub candidate is requested by its loadId while the runtime
        // keeps `loaded.model`, and the unload is issued with the second.
        showCarveoutAdvice(loaded.carveout_advice, loaded.model, payload.model_path);
        showLoadWarning(loaded.memory_warning);
        return loaded;
      } finally {
        // force, for the same reason the download manager's finalize does it: the reading has
        // to be taken AFTER the write, and unforced it would be swallowed by the interval or
        // handed the pre-load figure it exists to correct.
        //
        // finally, not after the await: a load that FAILED is the likeliest one to have filled
        // the disk on the way, and telling the user their disk is full is most of the answer
        // to why it failed. Never a gate, so a rejected load still rejects.
        void checkDiskSpace({ force: true });
      }
    },
  );
}

export async function countChatInputTokens(payload: {
  model: string;
  messages: OpenAIChatCompletionsRequest["messages"];
  enable_thinking?: boolean;
  reasoning_effort?: OpenAIChatCompletionsRequest["reasoning_effort"];
  preserve_thinking?: boolean;
  enable_tools?: boolean;
  enabled_tools?: string[];
  mcp_enabled?: boolean;
  rag_scope?: Record<string, unknown>;
  auto_heal_tool_calls?: boolean;
  studio_tool_history?: boolean;
  /** Run the selected tools here rather than as the provider's hosted builtins. */
  run_tools_locally?: boolean;
  // `model` is informational: the endpoint counts with whatever is resident and reports which.
}): Promise<{ input_tokens: number; model?: string }> {
  const response = await authFetch("/api/inference/chat/count_tokens", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<{ input_tokens: number; model?: string }>(response);
}

export async function validateModel(
  payload: LoadModelRequest,
  options?: { signal?: AbortSignal },
): Promise<ValidateModelResponse> {
  const preparedToken = await prepareHfTokenForUse(payload.hf_token);
  if (!preparedToken.proceed)
    throw Object.assign(new Error("Model load cancelled."), {
      unslothUserCancelled: true,
    });
  options?.signal?.throwIfAborted();
  const response = await authFetch("/api/inference/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: options?.signal,
    body: JSON.stringify({
      model_path: payload.model_path,
      native_path_lease: payload.nativePathLease ?? null,
      hf_token: preparedToken.token,
      gguf_variant: payload.gguf_variant ?? null,
      engine: payload.engine ?? "auto",
      engine_precision: payload.engine_precision ?? "auto",
      engine_parallelism: payload.engine_parallelism ?? "tensor",
      engine_kv_cache_dtype: payload.engine_kv_cache_dtype ?? "auto",
      engine_seed: payload.engine_seed ?? null,
      engine_gpu_memory_utilization:
        payload.engine_gpu_memory_utilization ?? null,
      // Intended load settings so validate's preflight matches the follow-up /load.
      max_seq_length: payload.max_seq_length,
      load_in_4bit: payload.load_in_4bit,
      cache_type_kv: payload.cache_type_kv ?? null,
      tensor_parallel: payload.tensor_parallel ?? false,
      disable_vision: payload.disable_vision ?? false,
      gpu_ids: payload.gpu_ids,
      // Takes no VRAM, so validate must not preflight it and refuse what /load takes.
      audio_device: payload.audio_device ?? null,
      // Manual placement is an explicit override: Auto layers use llama.cpp --fit, a pinned
      // layer count is owned by the user. Tell validate so it applies the same policy as /load.
      gpu_memory_mode: payload.gpu_memory_mode,
      // Only 0 changes the verdict: a zero-layer DiffusionGemma split places no layers.
      gpu_layers: payload.gpu_layers,
      // Slots scale the KV estimate; keep validate sized like the load.
      n_parallel: payload.n_parallel,
      reasoning_budget: payload.reasoning_budget ?? -1,
      reasoning_budget_message: payload.reasoning_budget_message ?? "",
      // A --ctx-size or cache override in here changes the estimate, so a preflight that dropped them
      // would approve a different command from the one that runs.
      ...(payload.llama_extra_args !== undefined
        ? // biome-ignore lint/style/useNamingConvention: API schema
          { llama_extra_args: payload.llama_extra_args }
        : {}),
      // batch sizes scale the same estimate; omitted when blank so they never read as set
      ...(payload.n_batch != null ? { n_batch: payload.n_batch } : {}),
      ...(payload.n_ubatch != null ? { n_ubatch: payload.n_ubatch } : {}),
      // The estimate charges a drafter whose size differs by kind (a DSpark sidecar is ~11 GB), so
      // omitting the mode makes this preflight disagree with /load in both directions.
      speculative_type: payload.speculative_type ?? null,
      spec_draft_n_max: payload.spec_draft_n_max ?? null,
    }),
  });
  return parseJsonOrThrow<ValidateModelResponse>(response);
}

/** Read a GGUF's header dims (native context length, layer count, MoE expert-layer count) from its
 *  local file, with no GPU load or download. All null when the file is not downloaded, is not
 *  a GGUF, or is gated. For a native drag-drop file, pass `nativePathToken`. */
export async function fetchGgufStagedMetadata(payload: {
  model_path: string;
  gguf_variant?: string | null;
  hf_token?: string | null;
  nativePathToken?: string | null;
}): Promise<{
  contextLength: number | null;
  layerCount: number | null;
  moeLayerCount: number | null;
  isDiffusion: boolean;
  /** Unclassifiable, so `isDiffusion: false` above means "not known to be diffusion": callers
   *  picking a GPU split must assume possibly-diffusion. */
  diffusionUnknown: boolean;
}> {
  let nativePathLease: string | null = null;
  if (payload.nativePathToken) {
    try {
      nativePathLease = (
        await consumeNativePathToken(payload.nativePathToken, "validate-model")
      ).nativePathLease;
    } catch {
      // Lease expired or revoked: degrade to no metadata (the load can re-mint). Nothing was read, so
      // diffusion is unknown, not false.
      return {
        contextLength: null,
        layerCount: null,
        moeLayerCount: null,
        isDiffusion: false,
        diffusionUnknown: true,
      };
    }
  }
  const response = await authFetch("/api/inference/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_path: payload.model_path,
      gguf_variant: payload.gguf_variant ?? null,
      hf_token: payload.hf_token ?? null,
      native_path_lease: nativePathLease,
      include_context_length: true,
    }),
  });
  const res = await parseJsonOrThrow<ValidateModelResponse>(response);
  return {
    contextLength: res.context_length ?? null,
    layerCount: res.layer_count ?? null,
    moeLayerCount: res.moe_layer_count ?? null,
    isDiffusion: res.is_diffusion ?? false,
    // Absent on a pre-#7575 backend, which never reported the inconclusive case.
    diffusionUnknown: res.diffusion_unknown ?? false,
  };
}

export async function unloadModel(payload: UnloadModelRequest): Promise<void> {
  const response = await authFetch("/api/inference/unload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await parseJsonOrThrow<unknown>(response, "Model unload");
  // Only after the unload is known to have happened: a rejected one leaves the model
  // resident and the notice true. A different model's unload leaves it standing.
  dismissCarveoutAdviceForModel(payload.model_path);
}

/** The approval this decision was for is no longer waiting: it expired unanswered, the run was
 *  cancelled, or the backend restarted and took its in-memory slot with it.
 *
 *  Distinct from a transport failure because the advice is the opposite: a failed post is worth
 *  retrying, this can never succeed. */
export class ToolApprovalGoneError extends Error {
  constructor(message = "No pending tool call confirmation") {
    super(message);
    this.name = "ToolApprovalGoneError";
  }
}

/** Allow or deny a tool call paused awaiting user confirmation, identified by the backend
 *  `approvalId` echoed in the tool_start event, with `sessionId` as a scope check. Resolves to
 *  true only when the backend matched a pending call, and throws `ToolApprovalGoneError` when the
 *  slot has already gone. */
export async function resolveToolConfirmation(
  sessionId: string,
  approvalId: string,
  decision: "allow" | "deny",
): Promise<boolean> {
  const response = await authFetch("/api/inference/tool-confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      approval_id: approvalId,
      decision,
    }),
  });
  // Ahead of parseJsonOrThrow, which folds every non-ok status into one bare Error.
  if (response.status === 404) throw new ToolApprovalGoneError();
  const parsed = await parseJsonOrThrow<{ resolved?: boolean }>(response);
  return parsed.resolved === true;
}

export interface CachedGgufRepo {
  repo_id: string;
  load_id?: string | null;
  size_bytes: number;
  cache_path: string;
  /** epoch seconds of the newest downloaded quant; optional for older backends. */
  last_modified?: number;
  /** True when the repo ships an mmproj adapter (image inputs). Optional for older-backend compatibility. */
  has_vision?: boolean;
  /** HF pipeline task inferred from the GGUF architecture ("text-to-image" for diffusion), so the
   *  Images picker can show only diffusion GGUFs. */
  task?: string | null;
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  umbrella_folder?: boolean;
  /** True when some quant has a download manifest or cancel marker. Optional for older-backend compatibility. */
  has_variant_state?: boolean;
  partial?: boolean;
  /** Whether that partial can be continued byte for byte. False on a GGUF repo row by design:
   *  transport is per quant, so the repo cannot answer for all of them. */
  partial_resumable?: boolean;
  capabilities?: CachedRepoCapabilities | null;
}

/** The subset of a row's capabilities auto-load acts on; Hub view models have a wider type. */
export interface CachedRepoCapabilities {
  can_chat?: boolean;
}

export async function getGgufDownloadProgress(
  repoId: string,
  variant: string,
  expectedBytes: number,
  hfToken?: string | null,
): Promise<{
  downloaded_bytes: number;
  expected_bytes: number;
  progress: number;
}> {
  const params = new URLSearchParams({
    repo_id: repoId,
    variant,
    expected_bytes: String(expectedBytes),
  });
  const response = await authFetch(
    `/api/models/gguf-download-progress?${params}`,
    { headers: hubTokenHeader(hfToken) },
  );
  return parseJsonOrThrow(response);
}

export interface DownloadProgressResponse {
  downloaded_bytes: number;
  /** Finalized-blob bytes only. Bytes still landing in a `.incomplete` blob count toward
   *  `downloaded_bytes` but not here, so the two are equal exactly when nothing is in flight. */
  completed_bytes: number;
  /** True once the backend verified a usable snapshot on disk; `progress` is capped at 0.99 until then. */
  complete_on_disk: boolean;
  expected_bytes: number;
  progress: number;
  /** On-disk path of the snapshot dir (or the cache repo root if there is no snapshot yet); null
   *  when nothing has been written to the cache for this repo. */
  cache_path: string | null;
}

export async function getDownloadProgress(
  repoId: string,
  hfToken?: string | null,
  mlxLoad = false,
): Promise<DownloadProgressResponse> {
  const params = new URLSearchParams({ repo_id: repoId });
  if (mlxLoad) params.set("mlx_load", "true");
  const response = await authFetch(`/api/models/download-progress?${params}`, {
    headers: hubTokenHeader(hfToken),
  });
  return parseJsonOrThrow(response);
}

export async function getDatasetDownloadProgress(
  repoId: string,
  hfToken?: string | null,
): Promise<DownloadProgressResponse> {
  const params = new URLSearchParams({ repo_id: repoId });
  const response = await authFetch(
    `/api/hub/datasets/download-progress?${params}`,
    { headers: hubTokenHeader(hfToken) },
  );
  return parseJsonOrThrow(response);
}

export type ModelLoadPhase = "mmap" | "ready" | null;

export interface LoadProgressResponse {
  /** Load phase: "mmap" while llama-server pages weight shards into RAM, "ready" once healthy, or
   *  null when no load is in flight. */
  phase: ModelLoadPhase | "starting" | "loading_weights" | "warming_up";
  bytes_loaded: number;
  bytes_total: number;
  fraction: number;
}

/** Fetch the active GGUF load's mmap/upload progress. Complements the download progress endpoints
 *  for the "download complete" to "chat ready" window, minutes for large MoE models. */
export async function getLoadProgress(): Promise<LoadProgressResponse> {
  const response = await authFetch("/api/inference/load-progress");
  return parseJsonOrThrow(response);
}

export interface LocalModelInfo {
  id: string;
  display_name: string;
  path: string;
  source: "models_dir" | "hf_cache" | "lmstudio" | "omlx" | "ollama" | "hermes" | "custom";
  model_id?: string | null;
  // Backend-detected weights format ("gguf" when known), for folders whose name lacks -GGUF.
  model_format?: string | null;
  opaque?: boolean;
  // Set when a cached snapshot holds an incomplete download, so consumers skip unloadable weights.
  partial?: boolean;
  updated_at?: number | null;
  // HF pipeline task inferred from the GGUF architecture, so the Images picker can filter to diffusion.
  task?: string | null;
  /** Detected output-audio architecture or codec used by Audio runtime policy. */
  audio_type?: string | null;
  audio_workflows?: string[] | null;
}

interface LocalModelListResponse {
  models_dir: string;
  hf_cache_dir?: string | null;
  lmstudio_dirs: string[];
  models: LocalModelInfo[];
}

export async function listLocalModels(
  signal?: AbortSignal,
): Promise<LocalModelListResponse> {
  const response = await authFetch("/api/models/local", { signal });
  return parseJsonOrThrow<LocalModelListResponse>(response);
}

export async function listCachedGguf(
  signal?: AbortSignal,
): Promise<CachedGgufRepo[]> {
  const response = await authFetch("/api/hub/cached-gguf", { signal });
  const data = await parseJsonOrThrow<{ cached: CachedGgufRepo[] }>(response);
  return data.cached;
}

export interface CachedModelRepo {
  repo_id: string;
  load_id?: string | null;
  size_bytes: number;
  /** Weights format; "adapter" is a LoRA with no base weights of its own. Optional for older-backend compatibility. */
  model_format?: string | null;
  opaque?: boolean;
  /** epoch seconds of the newest downloaded weight; optional for older backends. */
  last_modified?: number;
  /** HF pipeline task: "text-to-image" for a cached diffusers pipeline repo, so the chat picker can
   *  hide it. Absent = chat. */
  task?: string | null;
  /** Detected output-audio architecture or codec used by Audio runtime policy. */
  audio_type?: string | null;
  audio_workflows?: string[] | null;
  /** True when the snapshot is incomplete: such a repo must not count as downloaded, or a click
   *  re-downloads the full weights. */
  partial?: boolean;
  /** Whether that partial can be continued byte for byte, rather than restarting its file. */
  partial_resumable?: boolean;
  /** True for a diffusion repo with no model_index.json: a single-file checkpoint loadable only via from_single_file, so task pickers must not offer it as a pipeline load unless the curated catalog carries its artifact. */
  single_file?: boolean;
  /** True for an sd.cpp companion mirror (VAE / text encoders, no denoiser): listed so it can be
   *  seen and deleted, never offered as a load. */
  companion?: boolean;
  /** Owning cache dir; sent so a delete targets this copy, not the active cache. */
  cache_path?: string | null;
  capabilities?: CachedRepoCapabilities | null;
  tags?: string[];
  library_name?: string | null;
}

export async function listCachedModels(
  hfToken?: string | null,
  signal?: AbortSignal,
): Promise<CachedModelRepo[]> {
  const response = await authFetch("/api/hub/cached-models", {
    headers: hubTokenHeader(hfToken),
    signal,
  });
  const data = await parseJsonOrThrow<{ cached: CachedModelRepo[] }>(response);
  return data.cached;
}

export interface CachedModelPath {
  path: string;
  is_dir: boolean;
}

/** Absolute on-disk path of a cached repo or one of its GGUF variants. */
export async function getCachedModelPath(
  repoId: string,
  variant?: string,
): Promise<CachedModelPath> {
  const params = new URLSearchParams({ repo_id: repoId });
  if (variant) params.set("variant", variant);
  const response = await authFetch(
    `/api/models/cached-model-path?${params.toString()}`,
  );
  return parseJsonOrThrow<CachedModelPath>(response);
}

/** Reveal a cached repo (or one GGUF variant's file) in the OS file manager. */
export async function revealCachedModel(
  repoId: string,
  variant?: string,
): Promise<void> {
  const payload: Record<string, string> = { repo_id: repoId };
  if (variant) payload.variant = variant;
  const response = await authFetch("/api/models/reveal-cached-model", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await parseJsonOrThrow<unknown>(response);
}

/** Reveal a training or exported fine-tune in the OS file manager. */
export async function revealFineTunedModel(
  modelPath: string,
  source: "training" | "exported",
): Promise<void> {
  const response = await authFetch("/api/library/items/reveal", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: `model:${source}:${modelPath}` }),
  });
  await parseJsonOrThrow<unknown>(response);
}

export async function deleteFineTunedModel(args: {
  modelPath: string;
  source: "training" | "exported";
  exportType?: "lora" | "merged" | "gguf";
  ggufVariant?: string;
}): Promise<void> {
  const response = await authFetch("/api/models/delete-finetuned", {
    method: "DELETE",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_path: args.modelPath,
      source: args.source,
      export_type: args.exportType ?? null,
      gguf_variant: args.ggufVariant ?? null,
    }),
  });
  await parseJsonOrThrow<unknown>(response);
}

export interface ScanFolderInfo {
  id: number;
  path: string;
  created_at: string;
  /** Sub-folders are scanned too. Absent on older backends. */
  recursive?: boolean;
  /** Result of the last scan. Absent on older backends, which means "ok". */
  status?: "ok" | "permission_denied" | "missing" | "unreadable" | "partial";
}

export async function listScanFolders(): Promise<ScanFolderInfo[]> {
  const response = await authFetch("/api/models/scan-folders");
  const data = await parseJsonOrThrow<{ folders: ScanFolderInfo[] }>(response);
  return data.folders;
}

export async function addScanFolder(
  path: string,
  recursive?: boolean,
): Promise<ScanFolderInfo> {
  const response = await authFetch("/api/models/scan-folders", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, recursive }),
  });
  return parseJsonOrThrow<ScanFolderInfo>(response);
}

export async function removeScanFolder(id: number): Promise<void> {
  const response = await authFetch(`/api/models/scan-folders/${id}`, {
    method: "DELETE",
  });
  await parseJsonOrThrow<unknown>(response);
}

export async function listChatThreads(
  _args: {
    modelType?: ModelType;
    pairId?: string;
    projectId?: string | null;
    includeArchived?: boolean;
  } = {},
): Promise<ThreadRecord[]> {
  try {
    const response = await authFetch("/api/v1/chat-summaries");
    if (response.ok) {
      const summaries = await response.json();
      if (Array.isArray(summaries)) {
        return summaries.map((s: any) => ({
          id: s.id,
          title: s.title,
          modelType: "base",
          archived: false,
          createdAt: s.created_at_ms,
          updatedAt: s.updated_at_ms,
        }));
      }
    }
  } catch {}
  return [];
}

export interface SidebarRowRecord {
  id: string;
  type: "single" | "compare";
  threadIds: string[];
  title: string;
  createdAt: number;
  updatedAt: number;
  modifiedAt?: number | null;
  modelIds?: string[] | null;
  isFork?: boolean | null;
  /** Compare rows: each pane's own title, by `threadIds` position. */
  threadTitles?: string[] | null;
  projectId?: string | null;
}

export interface SidebarRowsRequest {
  archived: boolean;
  projectId: string | null;
  unfiledOnly: boolean;
  includeIds: string[] | null;
  excludeIds: string[];
  sort: "updated" | "manual";
  manualOrder: string[] | null;
  limit: number;
  cursor: string | null;
}

export interface SidebarRowsPage {
  rows: SidebarRowRecord[];
  nextCursor: string | null;
  hasMore: boolean;
  total?: number | null;
}

export class SidebarCursorRejectedError extends Error {
  readonly cursorRejected = true;
  constructor() {
    super("Sidebar page cursor rejected");
    this.name = "SidebarCursorRejectedError";
  }
}

/** Null on a server without the route: the caller falls back to the full list. */
export async function fetchSidebarRows(
  request: SidebarRowsRequest,
): Promise<SidebarRowsPage | null> {
  if (request.includeIds && request.includeIds.length === 0) {
    return { rows: [], nextCursor: null, hasMore: false, total: 0 };
  }
  try {
    const response = await authFetch("/api/v1/chat-summaries");
    if (response.ok) {
      const summaries = await response.json();
      if (Array.isArray(summaries)) {
        const rows: SidebarRowRecord[] = summaries.map((s: any) => ({
          id: s.id,
          type: "single",
          threadIds: [s.id],
          title: s.title,
          createdAt: s.created_at_ms,
          updatedAt: s.updated_at_ms,
        }));
        return {
          rows,
          nextCursor: null,
          hasMore: false,
          total: rows.length,
        };
      }
    }
  } catch {}
  return { rows: [], nextCursor: null, hasMore: false, total: 0 };
}

// under the route's 500 cap: 500 ids make a ~24 KB request line, past h11's 16 KiB head limit
const SIDEBAR_THREAD_ROWS_MAX = 200;

export async function fetchSidebarThreadRows(
  threadIds: string[],
): Promise<Record<string, string> | null> {
  const out: Record<string, string> = {};
  for (let start = 0; start < threadIds.length; start += SIDEBAR_THREAD_ROWS_MAX) {
    const params = new URLSearchParams();
    for (const id of threadIds.slice(start, start + SIDEBAR_THREAD_ROWS_MAX)) {
      params.append("thread_ids", id);
    }
    const response = await authFetch(`/api/chat/sidebar/thread-rows?${params}`);
    if (response.status === 404 || response.status === 405) return null;
    const data = await parseJsonOrThrow<{ rowIdByThreadId?: Record<string, string> }>(response);
    for (const [threadId, rowId] of Object.entries(data.rowIdByThreadId ?? {})) {
      if (typeof rowId === "string" && rowId) out[threadId] = rowId;
    }
  }
  return out;
}

/** One chat message attachment, as listed for the settings uploaded-files view. */
export interface ChatAttachmentRecord {
  id: string;
  messageId: string;
  threadId: string;
  pairId?: string | null;
  threadTitle?: string | null;
  name: string;
  type?: string | null;
  contentType?: string | null;
  sizeBytes?: number | null;
  createdAt?: number | null;
}

export interface ChatAttachmentPage {
  attachments: ChatAttachmentRecord[];
  nextOffset: number | null;
}

export async function listChatAttachments(
  offset = 0,
  limit = 50,
): Promise<ChatAttachmentPage> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const response = await authFetch(`/api/chat/attachments?${params}`);
  const data = await parseJsonOrThrow<{
    attachments: ChatAttachmentRecord[];
    nextOffset: number | null;
  }>(response);
  return {
    attachments: Array.isArray(data.attachments) ? data.attachments : [],
    nextOffset:
      typeof data.nextOffset === "number" && Number.isFinite(data.nextOffset)
        ? data.nextOffset
        : null,
  };
}

export async function uploadChatAttachmentOriginal(
  file: File,
  epoch = getAuthSessionEpoch(),
): Promise<{ sha256: string; sizeBytes: number }> {
  const sameAccount = () => {
    if (getAuthSessionEpoch() !== epoch) throw new Error("The account changed during the upload.");
  };
  sameAccount();
  const form = new FormData();
  form.append("file", file, file.name);
  const response = await authFetch(
    "/api/chat/attachment-originals",
    { method: "POST", body: form },
    { beforeRetry: sameAccount },
  );
  sameAccount();
  return parseJsonOrThrow<{ sha256: string; sizeBytes: number }>(response);
}

export async function fetchChatAttachmentBlob(
  messageId: string,
  attachmentId: string,
): Promise<Blob> {
  const response = await authFetch(
    `/api/chat/attachments/${encodeURIComponent(messageId)}/${encodeURIComponent(attachmentId)}/file`,
  );
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(parseErrorText(response.status, body));
  }
  return response.blob();
}

export async function deleteChatAttachment(
  messageId: string,
  attachmentId: string,
): Promise<void> {
  const response = await authFetch(
    `/api/chat/attachments/${encodeURIComponent(messageId)}/${encodeURIComponent(attachmentId)}`,
    { method: "DELETE" },
  );
  await parseJsonOrThrow<{ ok: boolean }>(response);
}

export async function getChatThread(
  threadId: string,
  options: {
    bounded?: boolean;
    timeoutMs?: number;
    signal?: AbortSignal;
    share?: boolean;
  } = {},
): Promise<ThreadRecord | null> {
  // Bounded for the delete reconciliation: an unbounded read there would hang the delete the write timeout
  // exists to keep moving. `timeoutMs` is for a caller with a deadline of its own, since the settings pairing
  // gives up long before the write timeout and each retry otherwise left the previous attempt running. `signal`
  // ends it earlier still.
  const timeout =
    options.bounded || options.timeoutMs !== undefined
      ? disposableTimeoutSignal(options.timeoutMs ?? THREAD_WRITE_TIMEOUT_MS)
      : null;
  const combined =
    timeout && options.signal
      ? combineAbortSignals([timeout.signal, options.signal])
      : null;
  const signal = combined?.signal ?? timeout?.signal ?? options.signal;
  try {
    return options.share
      ? await shareThreadRead(threadId, signal)
      : await readThreadRecord(threadId, signal);
  } finally {
    combined?.dispose();
    timeout?.dispose();
  }
}

export class ChatThreadDeletedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ChatThreadDeletedError";
  }
}

/** Carries the response status, so a caller can tell a rejected row from a backend that was
 *  merely unreachable. Only the write paths that have something different to do about the two
 *  need it; everything else keeps catching a plain Error with the same message. */
export class ChatThreadWriteError extends Error {
  readonly status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ChatThreadWriteError";
    this.status = status;
  }
}

export async function saveChatThread(
  thread: ThreadRecord,
): Promise<ThreadRecord> {
  let savedThread: ThreadRecord = thread;
  try {
    const response = await threadWriteFetch(
      "/api/v1/chats",
      {
        method: "POST",
      },
      [thread.id],
    );
    if (response.ok) {
      const chat = await response.json();
      savedThread = {
        id: chat.id,
        title: chat.title,
        modelType: "base",
        archived: false,
        createdAt: chat.created_at_ms,
        updatedAt: chat.updated_at_ms,
        settings: {
          temperature: chat.settings?.temperature,
          topP: chat.settings?.top_p,
          topK: chat.settings?.top_k,
          minP: chat.settings?.min_p,
          repetitionPenalty: chat.settings?.repetition_penalty,
          systemPrompt: chat.system_prompt,
        },
      };
    }
  } catch {}
  notifyChatHistoryUpdated({ thread: savedThread });
  return savedThread;
}

export interface UpdateChatThreadOptions {
  /** Apply only while the row still holds this title, else 409. */
  expectedTitle?: string;
  /** Regenerate a title without changing conversation recency. */
  preserveTitleModifiedAt?: boolean;
  /** And only while this is still the thread's opening user message. */
  expectedOpeningMessageId?: string;
  /** Off for one update inside a bulk action, which announces itself once at the end. Every notification is a
     *  synchronous localStorage write that wakes the other tabs, so Archive All would otherwise send one per
     *  thread. */
  notify?: boolean;
  /** Give up on the write; used to stand a superseded settings PATCH down. */
  signal?: AbortSignal;
}

/** `settings` replaces the chat's whole snapshot; `settingsPatch` applies only the fields it
 *  names, for a writer that knows what changed but not what else the row holds. */
export type ChatThreadWritePatch = Partial<ThreadRecord> & {
  settingsPatch?: ThreadRecord["settings"];
  /** Orders a writer's snapshot writes against its own earlier ones, never across tabs. */
  settingsSeq?: number;
  settingsWriter?: string;
};

export async function updateChatThread(
  threadId: string,
  patch: ChatThreadWritePatch,
  options: UpdateChatThreadOptions = {},
): Promise<ThreadRecord> {
  let updatedThread: ThreadRecord = {
    id: threadId,
    title: patch.title || "Chat",
    modelType: "base",
    archived: false,
    createdAt: Date.now(),
    ...patch,
  } as ThreadRecord;
  if (threadId.startsWith("__LOCALID_")) return updatedThread;
  try {
    const cur = await authFetch(`/api/v1/chats/${encodeURIComponent(threadId)}`, {
      signal: options.signal,
    });
    if (cur.ok) {
      const chat = await cur.json();
      const body: Record<string, unknown> = {
        expected_revision: chat.revision,
      };
      if (patch.title !== undefined) body.title = patch.title;
      if (patch.settings) {
        body.settings = {
          temperature: patch.settings.temperature ?? chat.settings?.temperature ?? 1.0,
          top_p: patch.settings.topP ?? chat.settings?.top_p ?? 0.95,
          top_k: patch.settings.topK ?? chat.settings?.top_k ?? 64,
          min_p: patch.settings.minP ?? chat.settings?.min_p ?? 0.0,
          repetition_penalty: patch.settings.repetitionPenalty ?? chat.settings?.repetition_penalty ?? 1.0,
          max_new_tokens: (patch.settings as any)?.maxTokens ?? chat.settings?.max_new_tokens ?? 4096,
          seed: null,
        };
        if (patch.settings.systemPrompt !== undefined) {
          body.system_prompt = patch.settings.systemPrompt;
        }
      }
      const response = await threadWriteFetch(
        `/api/v1/chats/${encodeURIComponent(threadId)}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
        [threadId],
        options.signal,
      );
      if (response.ok) {
        const updated = await response.json();
        updatedThread = {
          id: updated.id,
          title: updated.title,
          modelType: "base",
          archived: false,
          createdAt: updated.created_at_ms,
          updatedAt: updated.updated_at_ms,
          settings: {
            temperature: updated.settings?.temperature,
            topP: updated.settings?.top_p,
            topK: updated.settings?.top_k,
            minP: updated.settings?.min_p,
            repetitionPenalty: updated.settings?.repetition_penalty,
            systemPrompt: updated.system_prompt,
          },
        };
      }
    }
  } catch {}

  if (options.notify !== false) notifyChatHistoryUpdated({ thread: updatedThread });
  return updatedThread;
}

export interface ForkChatThreadResult {
  thread: ThreadRecord;
  messages: MessageRecord[];
  containerSnapshotWarning: string | null;
}

export async function forkChatThread(
  threadId: string,
  /** Omit `messageId` to fork at the tip, which the route resolves after its own check that
   *  the chat is not generating. */
  args: { messageId?: string; newThreadId: string; createdAt: number },
): Promise<ForkChatThreadResult> {
  let response: Response;
  try {
    response = await authFetch(
      `/api/chat/threads/${encodeURIComponent(threadId)}/fork`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(args),
      },
    );
  } finally {
    forgetThreadReads([threadId, args.newThreadId]);
  }
  const data = await parseJsonOrThrow<{
    thread: ThreadRecord;
    messages: MessageRecord[];
    containerSnapshotWarning: string | null;
  }>(response);
  notifyChatHistoryUpdated({ thread: data.thread });
  return data;
}

/** Fork counts for a whole thread, keyed by message id. One request per thread, not per message. */
export async function getThreadForkCounts(
  threadId: string,
): Promise<ReadonlyMap<string, number>> {
  if (threadId.startsWith("__LOCALID_")) return new Map();
  const response = await authFetch(
    `/api/chat/threads/${encodeURIComponent(threadId)}/forks`,
  );
  if (response.status === 404) return new Map();
  const data = await parseJsonOrThrow<{ counts?: Record<string, number> }>(
    response,
  );
  return new Map(Object.entries(data.counts ?? {}));
}

/** Thread ids whose sandbox still holds files, for a caller that never asked. */
export async function deleteChatThreads(
  threadIds: string[],
  _args: { deleteFiles?: boolean } = {},
): Promise<string[]> {
  for (const id of threadIds) {
    try {
      const cur = await authFetch(`/api/v1/chats/${encodeURIComponent(id)}`);
      if (cur.ok) {
        const chat = await cur.json();
        await threadWriteFetch(
          `/api/v1/chats/${encodeURIComponent(id)}`,
          {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ expected_revision: chat.revision }),
          },
          [id],
        );
      }
    } catch {}
  }
  notifyChatHistoryUpdated();
  return [];
}

export async function listChatProjects(
  args: { includeArchived?: boolean } = {},
): Promise<ProjectRecord[]> {
  const params = new URLSearchParams();
  if (args.includeArchived !== undefined) {
    params.set("include_archived", String(args.includeArchived));
  }
  const qs = params.toString();
  const response = await authFetch(`/api/chat/projects${qs ? `?${qs}` : ""}`);
  const data = await parseJsonOrThrow<{ projects: ProjectRecord[] }>(response);
  // Always hand back an array: an older or misbehaving backend may omit it or send a non-array.
  return Array.isArray(data.projects) ? data.projects : [];
}

export async function getChatProject(
  projectId: string,
): Promise<ProjectRecord | null> {
  const response = await authFetch(
    `/api/chat/projects/${encodeURIComponent(projectId)}`,
  );
  if (response.status === 404) return null;
  return parseJsonOrThrow<ProjectRecord>(response);
}

export async function getChatAgentsMd(
  projectId: string | null,
): Promise<AgentsMdRecord> {
  const query = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
  const response = await authFetch(`/api/chat/agents-md${query}`);
  if (!response.ok) return { text: "" };
  const data = await parseJsonOrThrow<any>(response);
  return { text: typeof data?.text === "string" ? data.text : "" };
}

export async function saveChatProject(
  project: ProjectRecord,
): Promise<ProjectRecord> {
  const response = await authFetch("/api/chat/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(project),
  });
  const saved = await parseJsonOrThrow<ProjectRecord>(response);
  notifyChatProjectsUpdated();
  return saved;
}

export async function updateChatProject(
  projectId: string,
  patch: Partial<ProjectRecord>,
): Promise<ProjectRecord> {
  const response = await authFetch(
    `/api/chat/projects/${encodeURIComponent(projectId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    },
  );
  const project = await parseJsonOrThrow<ProjectRecord>(response);
  notifyChatProjectsUpdated();
  return project;
}

/** A null lease reverts to Studio's folder; the user's folder is never moved or deleted. */
export async function setChatProjectWorkingFolder(
  projectId: string,
  nativePathLease: string | null,
): Promise<ProjectRecord> {
  const response = await authFetch(
    `/api/chat/projects/${encodeURIComponent(projectId)}/working-folder`,
    nativePathLease
      ? {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ nativePathLease }),
        }
      : { method: "DELETE" },
  );
  const project = await parseJsonOrThrow<ProjectRecord>(response);
  notifyChatProjectsUpdated();
  return project;
}

/** Member thread ids whose sandbox still holds files, from the route. */
export async function deleteChatProject(
  projectId: string,
  args: { deleteFiles?: boolean } = {},
): Promise<string[]> {
  const params = new URLSearchParams();
  if (args.deleteFiles) params.set("delete_files", "true");
  const qs = params.toString();
  let response: Response;
  try {
    response = await authFetch(
      `/api/chat/projects/${encodeURIComponent(projectId)}${qs ? `?${qs}` : ""}`,
      { method: "DELETE" },
    );
  } finally {
    forgetThreadReads(null);
  }
  const data = await parseJsonOrThrow<
    ProjectRecord & { sandboxes_kept?: string[] }
  >(response);
  notifyChatProjectsUpdated();
  return Array.isArray(data?.sandboxes_kept) ? data.sandboxes_kept : [];
}

export async function listChatMessages(
  threadId: string,
): Promise<MessageRecord[]> {
  try {
    const response = await authFetch(
      `/api/v1/chats/${encodeURIComponent(threadId)}`,
    );
    if (response.status === 404) return [];
    if (response.ok) {
      const chat = await response.json();
      return (chat.messages || []).map((m: any, index: number) => ({
        id: m.id || `msg_${index}`,
        threadId: chat.id,
        role: m.role,
        content: [{ type: "text", text: m.content }],
        createdAt: chat.created_at_ms + index,
      }));
    }
  } catch {}
  return [];
}

/** Fetch messages for many threads in one HTTP call. Falls back to per-thread listChatMessages on
 *  404/405 (older servers without the batch route). */
export async function batchListChatMessages(
  threadIds: string[],
): Promise<Map<string, MessageRecord[]>> {
  const out = new Map<string, MessageRecord[]>();
  if (threadIds.length === 0) return out;
  const response = await authFetch("/api/chat/messages:batch", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ threadIds }),
  });
  if (response.status === 404 || response.status === 405) {
    // Older server: fall back to per-thread fetches.
    const per = await Promise.all(
      threadIds.map(async (id) => [id, await listChatMessages(id)] as const),
    );
    for (const [id, msgs] of per) out.set(id, msgs);
    return out;
  }
  const data = await parseJsonOrThrow<{
    messagesByThreadId: Record<string, MessageRecord[]>;
  }>(response);
  for (const id of threadIds) {
    out.set(id, data.messagesByThreadId[id] ?? []);
  }
  return out;
}

/** Message counts per thread, without bodies. Null on an older server without the route. */
export async function batchCountChatMessages(
  threadIds: string[],
): Promise<Map<string, number> | null> {
  const out = new Map<string, number>();
  if (threadIds.length === 0) return out;
  const response = await authFetch("/api/chat/messages:counts", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ threadIds }),
  });
  if (response.status === 404 || response.status === 405) return null;
  const data = await parseJsonOrThrow<{ countsByThreadId: Record<string, number> }>(response);
  for (const id of threadIds) out.set(id, data.countsByThreadId[id] ?? 0);
  return out;
}

export async function getChatMessage(
  threadId: string,
  messageId: string,
): Promise<MessageRecord | null> {
  if (threadId.startsWith("__LOCALID_")) return null;
  const response = await authFetch(
    `/api/chat/threads/${encodeURIComponent(threadId)}/messages/${encodeURIComponent(messageId)}`,
  );
  if (response.status === 404 || !response.ok) return null;
  const msg = await parseJsonOrThrow<MessageRecord>(response);
  if (!msg || typeof msg !== "object" || !("id" in msg) || !("role" in msg)) {
    return null;
  }
  return msg;
}

/** The server owns this message and will reject every save of it. Distinct from a transient failure: retrying
 *  can never succeed, so callers must stop rather than back off. Without this the per-chunk autosave re-sent on
 *  every chunk for the whole generation. */
/** Set by routes/chat_history.py; exposed through the CORS middleware in main.py. */
const CONFLICT_KIND_HEADER = "X-Unsloth-Conflict-Kind";
const CONFLICT_KIND_PROTECTED = "protected";

export class ChatMessageProtectedError extends Error {
  readonly messageId: string;
  readonly threadId: string;

  constructor(threadId: string, messageId: string, detail?: string) {
    // Keep the server's wording: a manual edit surfaces this text to the user.
    super(detail || `Message ${messageId} is server-managed and cannot be edited`);
    this.name = "ChatMessageProtectedError";
    this.threadId = threadId;
    this.messageId = messageId;
  }
}

export async function saveChatMessage(
  message: MessageRecord,
  options: { allowGenerationEdit?: boolean; coalesce?: boolean } = {},
): Promise<MessageRecord> {
  if (message.threadId.startsWith("__LOCALID_")) return message;
  const editQuery = options.allowGenerationEdit
    ? "?allowGenerationEdit=true"
    : "";
  let response: Response;
  try {
    response = await authFetch(
      `/api/chat/threads/${encodeURIComponent(message.threadId)}/messages/${encodeURIComponent(message.id)}${editQuery}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(message),
      },
    );
  } finally {
    forgetThreadReads([message.threadId]);
  }
  if (!response.ok) {
    if (
      response.status === 409 &&
      response.headers?.get(CONFLICT_KIND_HEADER) === CONFLICT_KIND_PROTECTED
    ) {
      const body = await response.json().catch(() => null);
      throw new ChatMessageProtectedError(
        message.threadId,
        message.id,
        formatApiErrorBody(body) ?? undefined,
      );
    }
    return message;
  }
  const savedMessage = await parseJsonOrThrow<MessageRecord>(response);
  if (!savedMessage || typeof savedMessage !== "object" || !("id" in savedMessage)) {
    return message;
  }
  notifyChatHistoryUpdated({ coalesce: options.coalesce === true });
  return savedMessage;
}

export async function syncChatMessages(
  threadId: string,
  messages: MessageRecord[],
  options: { pruneMissing?: boolean; deletedMessageIds?: string[] } = {},
): Promise<MessageRecord[]> {
  if (threadId.startsWith("__LOCALID_")) return messages;
  const response = await threadWriteFetch(
    `/api/chat/threads/${encodeURIComponent(threadId)}/messages`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages,
        pruneMissing: options.pruneMissing ?? false,
        deletedMessageIds: options.deletedMessageIds ?? [],
      }),
    },
    [threadId],
  );
  if (!response.ok) return messages;
  const data = await parseJsonOrThrow<{ messages: MessageRecord[] }>(response);
  notifyChatHistoryUpdated({ coalesce: options.pruneMissing !== true });
  return data?.messages ?? messages;
}

export async function countBackendChats(): Promise<number> {
  const response = await authFetch("/api/chat/count");
  const data = await parseJsonOrThrow<{ count: number }>(response);
  return data.count;
}

/** Thread ids whose sandbox still holds files, passed through from the route. */
export async function clearBackendChats(
  options: {
    notify?: boolean;
    operationId?: string;
    tombstoneThreadIds?: string[];
    deleteFiles?: boolean;
  } = {},
): Promise<{ deletedThreadIds: string[]; sandboxesKept: string[] }> {
  const response = await threadWriteFetch(
    `/api/chat${options.deleteFiles ? "?delete_files=true" : ""}`,
    {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ids: options.tombstoneThreadIds ?? [],
        operationId: options.operationId,
      }),
    },
    null,
  );
  const data = await parseJsonOrThrow<{
    deletedThreadIds?: string[];
    sandboxes_kept?: string[];
  }>(response);
  if (options.notify !== false) {
    notifyChatHistoryUpdated();
  }
  return {
    deletedThreadIds: Array.isArray(data?.deletedThreadIds)
      ? data.deletedThreadIds
      : [],
    sandboxesKept: Array.isArray(data?.sandboxes_kept)
      ? data.sandboxes_kept
      : [],
  };
}

export async function buildBackendChatExport(): Promise<{
  exportedAt: string;
  version: number;
  threadCount: number;
  projects?: ProjectRecord[];
  threads: ThreadRecord[];
  messages: MessageRecord[];
}> {
  const response = await authFetch("/api/chat/export");
  return parseJsonOrThrow(response);
}

// Legacy-Dexie import ledger: a server-side source of truth replacing the localStorage sentinel,
// so a studio.db wipe keeps the import recoverable.
export async function listChatImportLedger(): Promise<Set<string>> {
  const response = await authFetch("/api/chat/import-ledger");
  // Backends without this endpoint behave like an empty ledger: the caller re-imports every legacy
  // thread, and syncChatMessages UPSERTs prevent duplicates.
  if (response.status === 404 || response.status === 405) return new Set();
  const data = await parseJsonOrThrow<{ threadIds: string[] }>(response);
  return new Set(data.threadIds);
}

export interface RecordChatImportLedgerResult {
  accepted: number;
  inserted: number;
  // false when the backend predates /api/chat/import-ledger, so the caller does not poison the
  // localStorage perf hint; the next launch retries the idempotent import.
  supported: boolean;
}

export async function recordChatImportLedger(
  threadIds: string[],
): Promise<RecordChatImportLedgerResult> {
  if (threadIds.length === 0) {
    return { accepted: 0, inserted: 0, supported: true };
  }
  const response = await authFetch("/api/chat/import-ledger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threadIds }),
  });
  if (
    response.status === 404 ||
    response.status === 405 ||
    response.status === 501
  ) {
    return { accepted: 0, inserted: 0, supported: false };
  }
  const data = await parseJsonOrThrow<{ accepted: number; inserted: number }>(
    response,
  );
  return {
    accepted: data.accepted,
    inserted: data.inserted,
    supported: true,
  };
}

export interface BrowseEntry {
  name: string;
  has_models: boolean;
  hidden: boolean;
}

export interface BrowseFoldersResponse {
  current: string;
  parent: string | null;
  entries: BrowseEntry[];
  suggestions: string[];
  truncated?: boolean;
  model_files_here?: number;
}

export async function listRecommendedFolders(): Promise<string[]> {
  const response = await authFetch("/api/models/recommended-folders");
  const data = await parseJsonOrThrow<{ folders: string[] }>(response);
  return data.folders;
}

export async function browseFolders(
  path?: string,
  showHidden = false,
  signal?: AbortSignal,
): Promise<BrowseFoldersResponse> {
  const params = new URLSearchParams();
  if (path !== undefined && path !== null) params.set("path", path);
  if (showHidden) params.set("show_hidden", "true");
  const qs = params.toString();
  // Forward the AbortSignal through authFetch so a cancelled FolderBrowser navigation also cancels
  // the server-side walk.
  const response = await authFetch(
    `/api/models/browse-folders${qs ? `?${qs}` : ""}`,
    signal ? { signal } : undefined,
  );
  return parseJsonOrThrow<BrowseFoldersResponse>(response);
}

export async function listGgufVariants(
  repoId: string,
  hfToken?: string,
  options?: GgufVariantsRequestOptions,
): Promise<GgufVariantsResponse> {
  const params = ggufVariantsQuery(repoId, options, isHuggingFaceOffline());
  return runBoundedVariantsRequest(options?.signal, async (signal) => {
    const response = await authFetch(`/api/models/gguf-variants?${params}`, {
      headers: hubTokenHeader(hfToken),
      signal,
    });
    return parseJsonOrThrow<GgufVariantsResponse>(response);
  });
}

export interface KvCacheEstimate {
  kv_bytes: number | null;
  weights_bytes: number | null;
  native_context: number | null;
  /** Extra MTP draft reserve; null for ngram or a model with no MTP head. */
  spec_bytes: number | null;
  /** Context the estimate was computed at, which is the native length when the request omitted one. */
  n_ctx: number | null;
  /** Vision projector footprint, at its worst-case VRAM multiple. Null when the model ships none or
   *  vision is disabled. */
  projector_bytes: number | null;
  /** True when the configured speculative mode attaches a drafter the route did not price (dspark/
   *  dflash, and Auto where it promotes to one). The total is then a floor, not an answer. */
  spec_unpriced: boolean;
  /** The share of kv_bytes llama.cpp keeps in HOST heap rather than on the card: the SWA checkpoint
   *  snapshots. Included in kv_bytes, so a VRAM figure has to subtract it. */
  kv_checkpoint_bytes: number | null;
  /** The share of spec_bytes no shorter context can reduce, being the separate drafter's resident
   *  weights. Auto-fit softening must not cover it. */
  spec_fixed_bytes: number | null;
  /** The load planner's compute buffers, which every launch reserves on top of weights and cache.
   *  Scales with slots and micro-batch. */
  compute_bytes: number | null;
  /** The planner's complete GPU-resident figure, and its everything-total. */
  gpu_bytes: number | null;
  total_bytes: number | null;
  /** What still lands on the card at the shortest context: the share no context reduction can recover. */
  gpu_floor_bytes: number | null;
  /** False only when the loader is free to shrink the context to fit. An inherited
   *  LLAMA_ARG_CTX_SIZE is kept, not fitted. */
  context_is_pinned: boolean | null;
  /** An inherited LLAMA_ARG_DEVICE confines the launch to the cards it names, so an aggregate VRAM
   *  budget describes a pool it will not open. */
  inherited_device_pin: boolean | null;
}

export interface KvCacheEstimateOptions {
  cacheTypeKv?: string | null;
  /** --parallel slots; scales per-slot KV stream padding. */
  nParallel?: number | null;
  /** Speculative mode, so an MTP draft reserve is priced into the estimate. */
  speculativeType?: string | null;
  /** --spec-draft-n-max; a Hybrid Mamba target keeps one rollback state per drafted token, which
   *  dominates its reserve. */
  specDraftNMax?: number | null;
  /** Draft KV dtype, quantized independently of the main cache. */
  specDraftCacheType?: string | null;
  /** --ctx-checkpoints; each adds an SWA snapshot per slot. */
  ctxCheckpoints?: number | null;
  /** Batch and micro-batch size the compute buffers scale with. */
  nBatch?: number | null;
  nUbatch?: number | null;
  /** Tensor mode replicates buffers on every device in the pool. */
  tensorParallel?: boolean | null;
  /** Vision off frees the projector, so it is not charged. */
  disableVision?: boolean;
  signal?: AbortSignal;
}

/** Estimate KV cache + weight + speculative bytes for a downloaded quant, for the load dialog's
 *  memory warning and the picker's memory bar. Omit `nCtx` to size against the model's own
 *  context length; the response says which was used. */
export async function estimateKvCache(
  repoId: string,
  quant: string,
  nCtx?: number,
  options: KvCacheEstimateOptions = {},
): Promise<KvCacheEstimate> {
  const {
    cacheTypeKv,
    nParallel,
    speculativeType,
    specDraftNMax,
    specDraftCacheType,
    ctxCheckpoints,
    nBatch,
    nUbatch,
    tensorParallel,
    disableVision,
    signal,
  } = options;
  const params = new URLSearchParams({ repo_id: repoId, quant });
  if (nCtx && nCtx > 0) params.set("n_ctx", String(nCtx));
  if (cacheTypeKv) params.set("cache_type_kv", cacheTypeKv);
  // Any positive override goes, including 1: omitting it means "use the server's slot count", which
  // now defaults to more than one.
  if (nParallel && nParallel > 0) params.set("n_parallel", String(nParallel));
  if (speculativeType) params.set("speculative_type", speculativeType);
  // Zero is a real choice for both of these, so they are sent whenever set rather than when truthy.
  if (specDraftNMax != null && specDraftNMax >= 0)
    params.set("spec_draft_n_max", String(specDraftNMax));
  if (specDraftCacheType)
    params.set("spec_draft_cache_type", specDraftCacheType);
  if (ctxCheckpoints != null && ctxCheckpoints >= 0)
    params.set("ctx_checkpoints", String(ctxCheckpoints));
  // The compute buffers scale with these, and the planner defaults them when absent, which
  // underprices a config that raised either.
  if (nBatch && nBatch > 0) params.set("n_batch", String(nBatch));
  if (nUbatch && nUbatch > 0) params.set("n_ubatch", String(nUbatch));
  if (tensorParallel) params.set("tensor_parallel", "true");
  if (disableVision) params.set("disable_vision", "true");
  const response = await authFetch(
    `/api/models/kv-cache-estimate?${params}`,
    signal ? { signal } : undefined,
  );
  return parseJsonOrThrow<KvCacheEstimate>(response);
}

function parseSseEvent(rawEvent: string): string[] {
  const dataLines: string[] = [];
  for (const line of rawEvent.split(/\r?\n/)) {
    if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  return dataLines;
}

function hasNonWhitespaceText(value: unknown): boolean {
  if (typeof value === "string") {
    return value.trim().length > 0;
  }
  if (Array.isArray(value)) {
    return value.some((item) => hasNonWhitespaceText(item));
  }
  if (!value || typeof value !== "object") {
    return false;
  }
  const record = value as Record<string, unknown>;
  return ["thinking", "text", "content", "reasoning", "summary"].some(
    (key) => key in record && hasNonWhitespaceText(record[key]),
  );
}

function classifyStructuredDeltaContent(content: unknown): {
  hasAssistantContent: boolean;
  hasReasoningContent: boolean;
} {
  if (typeof content === "string") {
    return {
      hasAssistantContent: hasNonWhitespaceText(content),
      hasReasoningContent: false,
    };
  }
  if (!Array.isArray(content)) {
    return {
      hasAssistantContent: false,
      hasReasoningContent: false,
    };
  }

  let hasAssistantContent = false;
  let hasReasoningContent = false;
  for (const part of content) {
    if (typeof part === "string") {
      hasAssistantContent ||= hasNonWhitespaceText(part);
      continue;
    }
    if (!part || typeof part !== "object") {
      continue;
    }
    const record = part as Record<string, unknown>;
    if (record.type === "thinking" || record.type === "reasoning") {
      hasReasoningContent ||= hasNonWhitespaceText(record);
    } else if (record.type === "text" || record.type === "output_text") {
      const text =
        typeof record.text === "string" ? record.text : record.content;
      hasAssistantContent ||= hasNonWhitespaceText(text);
    }
  }
  return { hasAssistantContent, hasReasoningContent };
}

export async function* streamChatCompletions(
  payload: OpenAIChatCompletionsRequest,
  signal: AbortSignal,
  _loadedContextLength?: number | null,
): AsyncGenerator<OpenAIChatChunk> {
  if (signal.aborted) return;

  const userMessages = payload.messages.filter((m) => m.role === "user");
  const lastUser = userMessages[userMessages.length - 1];
  let userText = "";
  if (typeof lastUser?.content === "string") {
    userText = lastUser.content;
  } else if (Array.isArray(lastUser?.content)) {
    userText = lastUser.content
      .map((c) => (typeof c === "string" ? c : "text" in c ? (c as { text: string }).text : ""))
      .join("\n");
  }

  let activeId = useChatRuntimeStore.getState().activeThreadId;
  let chatRecord: any = null;

  if (activeId && !activeId.startsWith("__LOCALID_")) {
    try {
      const res = await authFetch(`/api/v1/chats/${encodeURIComponent(activeId)}`);
      if (res.ok) {
        chatRecord = await res.json();
      }
    } catch {}
  }

  if (!chatRecord) {
    await fetch("/api/v1/session").catch(() => {});
    const res = await authFetch("/api/v1/chats", { method: "POST" });
    if (!res.ok) {
      throw new Error(`Failed to create chat: HTTP ${res.status}`);
    }
    chatRecord = await res.json();
    // Do not call setActiveThreadId here: switching activeThreadId during stream
    // replaces the local running thread and hides the active streaming message.
  }

  const chatId = chatRecord.id;
  const expectedRevision = chatRecord.revision;

  const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProtocol}//${window.location.host}/api/v1/stream`;
  const ws = new WebSocket(wsUrl);

  type QueueItem =
    | { type: "chunk"; chunk: OpenAIChatChunk }
    | { type: "done" }
    | { type: "error"; error: Error };

  const queue: QueueItem[] = [];
  let notify: (() => void) | null = null;

  function push(item: QueueItem) {
    queue.push(item);
    if (notify) {
      const fn = notify;
      notify = null;
      fn();
    }
  }

  let activeRunId: string | null = null;
  let terminalSeen = false;

  ws.onopen = () => {
    console.log("WS ON OPEN");
    const requestId =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `${Date.now()}-${Math.floor(Math.random() * 1e9)}`;

    const startCommand = {
      type: "start",
      request: {
        request_id: requestId,
        chat_id: chatId,
        expected_revision: expectedRevision,
        action: "send",
        target_message_id: null,
        text: userText,
      },
    };
    ws.send(JSON.stringify(startCommand));
  };

  ws.onmessage = (event) => {
    console.log("WS ON MESSAGE:", event.data);
    try {
      const data = JSON.parse(event.data);
      if (data.type === "accepted") {
        activeRunId = data.run_id;
      } else if (data.type === "delta") {
        push({
          type: "chunk",
          chunk: {
            choices: [
              {
                delta: { content: data.text },
                finish_reason: null,
              },
            ],
          },
        });
      } else if (data.type === "terminal") {
        terminalSeen = true;
        if (data.status === "failed" || data.error) {
          push({
            type: "error",
            error: new Error(data.error || "Generation failed"),
          });
        } else {
          push({
            type: "chunk",
            chunk: {
              choices: [
                {
                  delta: {},
                  finish_reason: data.end_reason || "stop",
                },
              ],
            },
          });
          push({ type: "done" });
        }
      } else if (data.code && data.message) {
        push({
          type: "error",
          error: new Error(data.message),
        });
      }
    } catch (err) {
      push({
        type: "error",
        error: err instanceof Error ? err : new Error(String(err)),
      });
    }
  };

  ws.onerror = (e) => {
    console.log("WS ON ERROR:", e);
    if (!terminalSeen) {
      push({
        type: "error",
        error: new StreamInterruptedError(),
      });
    }
  };

  ws.onclose = (e) => {
    console.log("WS ON CLOSE:", e.code, e.reason);
    if (!terminalSeen) {
      push({
        type: "error",
        error: new StreamInterruptedError(),
      });
    } else {
      push({ type: "done" });
    }
  };

  const onAbort = () => {
    if (activeRunId && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "cancel", run_id: activeRunId }));
      } catch {}
    }
    try {
      ws.close();
    } catch {}
    push({ type: "done" });
  };
  signal.addEventListener("abort", onAbort, { once: true });

  try {
    while (true) {
      if (queue.length === 0) {
        await new Promise<void>((resolve) => {
          notify = resolve;
        });
      }
      const item = queue.shift()!;
      if (item.type === "chunk") {
        yield item.chunk;
      } else if (item.type === "done") {
        break;
      } else if (item.type === "error") {
        throw item.error;
      }
    }
  } finally {
    signal.removeEventListener("abort", onAbort);
    if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
      try {
        ws.close();
      } catch {}
    }
  }
}

export async function generateAudio(
  payload: OpenAIChatCompletionsRequest,
  signal: AbortSignal,
): Promise<AudioGenerationResponse> {
  const response = await authFetch("/api/inference/chat/completions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, stream: false }),
    signal,
  });

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(parseErrorText(response.status, body));
  }

  return (await response.json()) as AudioGenerationResponse;
}
