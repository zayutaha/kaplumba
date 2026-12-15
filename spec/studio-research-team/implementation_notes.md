# Coordinator log
Live gateway 18821 matches stack-s93/root/server/studio.html SHA1 5e69755cdfeee871469886f92260856ff1bc84c9. Manager and engine show int8 131072 and two concurrent requests. This alone does not demonstrate capacity. Dirty manager and index must be preserved. Six total interpreted as planner plus five.
User correction during T1 supersedes prior count. One lead plus six researchers, all 64K Q8. Two simultaneous slots unchanged. T1 still applies.

## T1 Feasibility & Runtime Inspection (worker handover)

### 1. Served UI & Deployed Stack Comparison (read-only)
- `http://127.0.0.1:18821/` matches `~/.kaplumba/bin/stack-s93/root/server/studio.html` byte-for-byte (`260030` bytes, SHA1 `5e69755cdfeee871469886f92260856ff1bc84c9`, SHA256 `eed8c20851829ac7165de6aa529fb4a6d693c0f6f1f8b61c1f207d4194ff5918`).
- Differing older/sibling UI copies verified by SHA256:
  - `~/.kaplumba/studio-runtime/server/studio.html`: `258054` bytes, SHA256 `61dd528d36f9d3afe4a999536d0b21ae8effef2df40e1c2d2bb5e864f4f4cfb`.
  - `spec/studio-rich-components/work/studio.html`: SHA256 `951ff9c569e62274073be527de71fd1b69f6b1930655403b5cfa2a1ca31d9896`.
  - `spec/deep-search/work/server/studio.html`: SHA256 `2babaff15720d186191f5bc05b2a5c7d41eb1a8a851c5d6c07d499fbe82b4`.
- `~/.kaplumba/studio-runtime/server/studio_gateway.py` and `~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py` are identical (`SHA256 90b8c6462bbc2eb7bdd8c91614ed17ea1dcf1a3ba7a46bc4ea3615a0ba58a6f8`).
- Live processes preserved untouched:
  - PID `38464`: `studio-model-manager --no-open` on port `18822` (tracked `crates/server/src/bin/studio_model_manager.rs` lacks the dirty deployed Q8/`131072` support — do not overwrite/restart manager).
  - PID `68123`: `python -m server.server .../inkling-unbound-model --model local/inkling-2-mini --port 9321 --binary ~/.kaplumba/studio-runtime/engine/splash --max-memory 17G --max-context 131072 --kv-format int8 --verify-rows auto --max-cache-disk 4G --expert-memory 8G --max-concurrent-requests 2 --idle-release off --chat-template-file ~/.kaplumba/studio-runtime/studio-inkling.jinja`.
  - PID `68124`: `~/.kaplumba/studio-runtime/engine/splash serve-native ... 131072 18253611008 4294967296 --expert-memory 8589934592 --idle-release off --max-concurrent-requests 2`.
  - PID `68157`: `python -m server.studio_gateway --backend http://127.0.0.1:9321 --backend-kind splash --host 0.0.0.0 --open-access --port 18821 --model-name local/inkling-2-mini` (had active browser connections / KV leases observed on `18821`).

### 2. Gateway, Lease, Tokenizer, Template & Output Reservation Facts
- Gateway (`18821`, `studio_gateway.py`):
  - Exposes `/apply-template` (including `_studio_count_tokens` and `_splash_token_ids`, routed as `prompt_only=True` CPU-only paths in `server.py`), `/v1/chat/completions`, `/v1/completions`, `/studio/kv/*`, `/studio/tool` (rejects requests without `X-Splash-Studio: 1` with HTTP `403`).
  - Does NOT expose `/tokenize` or `/v1/chat/completions/count_tokens` (`404`).
  - Overwrites `body["model"]` with `served_name()`; backend HTTP socket timeout is `600s`, with `SSE_KEEPALIVE_SECONDS = 2.0` preventing idle read timeout during long prefills.
- Output reservation clamping (`frontend.py:1085,1091`):
  - Backend checks `prompt_tokens >= max_context` (131072) and rejects with 400 (`context_length_exceeded`), and rejects `max_tokens <= 0` with 400.
  - Otherwise `_output_budget` clamps `max_new = min(max_new, max_context - prompt_tokens)` rather than rejecting oversized `prompt + max_tokens`. Client/orchestrator MUST explicitly enforce `prompt_tokens + max_tokens <= 65536` per call (matching `probe.mjs` `enforceAgentWindow`) after counting formatted tokens via `/apply-template` (`_studio_count_tokens`).
- Lease book (`studio_kv_leases.py`):
  - `CHAT_CAP = 2`, `PREFIX_CAP = 2`, `IDLE_SECONDS = 1800`, `LOST_GRACE_SECONDS = 30`, `DEBOUNCE_SECONDS = 3`.
  - `Purger` issues `/v1/cache/purge` only when keys previously reported to `LeaseBook` lose protection. Browser tabs use `/studio/kv/lease` and `reportKeep`. Multi-agent research requests should avoid interfering with active browser leases (`cache_salt` isolation per agent/stage).
- Chat template (`~/.kaplumba/studio-runtime/studio-inkling.jinja`):
  - Maps `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), splits `Available skills (...)` out after `tool_declare`, and requires tool call arguments to be parsed objects.

### 3. Q8 Context Pooling vs. Per-Request Ceiling & Live Concurrency Risk
- **Pooled physical KV, per-request 131,072 ceiling**:
  - `KvPool` (`KvPool.cpp`, `RuntimeResources.mm:1141-1160`) allocates shared 64-page extents drawn from a single `MemoryGovernor` (`hard_budget_bytes = 18253611008` = `17.00 GiB`, `dynamic_budget_bytes = 4433447408`).
  - Live `9321/status` preflight snapshot: `maximum_context_tokens: 131072`, `identity.kv.format: "int8"`, `memory_plan.model.kv_format: "int8"`, `maximum_batch_width: 2`, `frontend.preparation_capacity: 2`, `warmup.decode_b2: true`, `kv_capacity_tokens: 205856`, `kv_capacity_pages: 6433`, `kv_capacity_bytes: 4359979008`, `kv_page_bytes: 3244032`, `kv_window.slim_page_bytes: 540672`, `kv_window.floor_pages: 289`, `requests: {"submitted": 115, "completed": 102, "failed": 0}`, `decode_batches_by_width: {"b1": 18950, "b2": 0}`.
  - `--max-context 131072` is the per-request ceiling (`Engine.cpp:111`), NOT a statically split 2 × 65K partition; `205,856` single-request KV tokens reflect slimming (`3,244,032` B Full vs `540,672` B Slim per 32-token page). Two 65,536-token requests mathematically total ~4,096 slim+window pages inside the `4,433,447,408` B dynamic KV budget.
- **Unverified live risk — `host_headroom` / `b2 == 0` under simultaneous 2 × 65K**:
  - `decode_batches_by_width.b2` is currently `0` (`b1 = 18950`), `denied_reservations` is `266`, and `host_headroom_bytes` on idle was `2143584256` (~`2.00 GiB`, previously seen as low as `1119174656` = `1.04 GiB` when OS caches/pressure were tighter).
  - In `kv-opt-lossless` (`Engine.cpp:1055`, `MemoryGovernor.cpp:363-372`), when lane 1 already holds a resident request, request 2 enters `admit()` as `ClaimClass::Start` (non-exempt) and requires `headroom_ - bytes >= kHostMarginBytes` (and `!constrained_`). Therefore two simultaneous 64K requests must be proven empirically on live localhost (checking `b2` delta > 0, `maxConcurrentActive == 2`, `resource_suspensions == 0`, and host headroom) rather than inferred from `/status` math.

### 4. Deliverable: `spec/studio-research-team/probe.mjs`
- Modes:
  - `--preflight-only`: strictly read-only GET verification (`18821/`, `/status`, `/v1/models`, `18822/status`, `9321/status`), digest verification against `stack-s93/root/server/studio.html`, int8/concurrency readiness, and active-chat abort guard (`active_requests`/`http.requests.active`/`scheduler`).
  - `--live` (default): runs preflight -> tokenizer parity + template/tools overhead (`_studio_count_tokens` vs `_splash_token_ids`) -> paired overlapping stream probe (`ALPHA_PROBE_<id>` vs `BETA_PROBE_<id>`, `cache_salt` isolated, asserting >0 ms wall-clock overlap, `b2` delta > 0, no marker bleed, >=100 completion tokens each) -> simultaneous full-window 2 × 65,536 probe (`prompt` calibrated near `64000` + `max_tokens: 1536`, polling backend `active_requests`, asserting `maxConcurrentActive == 2`, `b2` delta > 0, zero `resource_suspensions`/`capacity_failures`/`metal_failures`) -> negative controls (client 64K window reject, >=131,072 prompt 400 reject, `max_tokens: 0` 400 reject, invalid `reasoning_effort` 400 reject, `/studio/tool` without `X-Splash-Studio: 1` 403 reject).
  - `--self-test`: local HTTP mock gateway/backend/manager + 9 mock sabotage cases.

### 5. Verification Commands & Sabotage Evidence (executed by worker)
1. `node spec/studio-research-team/probe.mjs --self-test` (after final edit) -> exit `0`, `SELFTEST_PASS`:
   - Mock happy path: `overlapMs: 134`, `overlapB2Delta: 11`, `fullCalibratedTokens: [63968, 63968]`, `fullSimultaneousMaxTokens: 128120`, `fullB2Delta: 11`.
   - Note on initial test development catch: first `--self-test` run caught a real `1000ms` vs `150ms` poll interval race in `runFullWindowStage` (`maxConcurrentActive=0`), fixed via `pollIntervalMs`, and second run caught `crossLeak` failing on missing marker before leakage check (fixed ordering + leak emission). Added separate `no_b2_batches` (`skipB2`) and `resource_suspension_during_64k` (`resourceSuspension`) mock faults so `b2Delta > 0` and `resourceSuspensionsDelta` failure branches are exercised independently of `overlapMs <= 0`.
   - All 9 mock sabotage cases passed (failed as expected): `kv_format_bf16`, `html_digest_mismatch`, `active_chat_guard`, `serialized_streams`, `no_b2_batches`, `resource_suspension_during_64k`, `cross_stream_marker_leak`, `64k_window_overflow`, `128k_overflow_accepted`.
2. Direct file-mutation sabotage per `AGENTS.md §3.4`:
   - Sabotaged `enforceAgentWindow` (`probe.mjs:88`: changed `if (total > limit)` to `if (false && total > limit)`).
   - Ran `node spec/studio-research-team/probe.mjs --self-test` -> exit `1` with `PROBE_FAILED: Error: Negative control failed: enforceAgentWindow allowed >65536`.
   - Reverted mutation cleanly; re-ran `node spec/studio-research-team/probe.mjs --self-test && echo "---PREFLIGHT---" && node spec/studio-research-team/probe.mjs --preflight-only` -> exit `0`, both `SELFTEST_PASS` and `PREFLIGHT_PASS`.

### 6. Worker Blocker & Coordinator Direct Verification Command
- **Blocker**: `WORKER-RULES.md` requires worker model work to run through `spec/ideas-25tps/bench_common/gpujob.py` and forbids starting/stopping services or bypassing `gpujob.py`. However, `spec/ideas-25tps/bench_common/gpurunner.py` polls `pgrep -f '^[^ ]*/splash serve-native'` and stalls up to `1800s` returning `rc: 75` whenever `splash serve-native` is already running. Because PID `68124` (`~/.kaplumba/studio-runtime/engine/splash serve-native ...`) IS the live localhost server under test, a worker cannot run live inference calls through `gpujob.py` against the active `18821` stack without hitting an unconditional stall/refusal.
- **Coordinator action required to complete live verification of T1**: Run when no UI chat is active:
  ```bash
  node spec/studio-research-team/probe.mjs
  ```
  (Optional fast smoke before full 2×64K prefill: `node spec/studio-research-team/probe.mjs --skip-full-window`.)


## Coordinator live verification, 2026-12-15
node spec/studio-research-team/probe.mjs --self-test and --preflight-only passed. Direct node spec/studio-research-team/probe.mjs first failed PairedOverlap missing BETA_PROBE_69ca807b. In a temporary diagnostic copy logged first 180 synthetic response characters and b2 delta before assertPairedExecution. No assertion changes. Run 9b296eec paired short stage b2 +61, distinct markers. Long requests 63,903 input tokens each with 1,536 reserved. IDs 120/121, second queued while first prefilling. Both output correct FULL_ALPHA/FULL_BETA markers. A first/last epoch ms [1797353641085,1797353686990], B [1797353793612,1797353811151]. No paired decode batches, gap 106622 ms.
Replay with same runId replacing crypto.randomBytes(4).toString("hex") in runLiveSuite for identical prompts and cache salts. Short b2 +60. IDs 124/125 full prompts, second queued at 88 s while first processed 40,960. A [1797353964503,1797354011607], B [1797354117964,1797354135210]. Gap 106357 ms, b2 delta zero. Both fail Simultaneous64Kx2. Cache hits unconfirmed. Later live negative controls unreachable. Current service fails required paired execution under this load. Stop before T2 per scope. No deployment.

## T1b paired long-generation trial
2026-12-15. Live int8 engine build src-967e0d65968c600faeb015f23928d7169f0d23154d0628bae55cb146989217b0. Local source analogue ~/.kaplumba/dev/wt-rebuild/runtime/engine/Scheduler.cpp:355-404,435-472 prioritizes shortest remaining prompt, then shares compute with decoding. No binary changes. Failure of cold 63,903-token tests did not imply impossibility. Short completion ended before the other long prefill could finish.
Reproduce from repository root with an isolated temporary copy
    sed -e 's/120 numbered lines/900 numbered lines/g' -e 's/1 to 120/1 to 900/g' -e 's/crypto.randomBytes(4).toString("hex")/"cobalt"/' -e 's/600_000/1800_000/g' spec/studio-research-team/probe.mjs > /tmp/long-probe.mjs
    PROBE_FULL_PROMPT_TOKENS=55000 PROBE_FULL_MAX_TOKENS=10536 node /tmp/long-probe.mjs
Actual run also logged markers and timing to stderr. No change to assertions. Each stream had 54,920 prompt and 9,903 generated tokens, 64,823 total. Sampled both in decode, A at 7,929 and B at 3,122 generated. 928 paired steps and 104.658 s overlap. No resource suspensions. Engine-reported peak sampled footprint 15.24 GiB, minimum host headroom zero, 188 reservations declined by governor. Keep guards. See paired-long.json. Not a promise of constant simultaneous decode. Two independent requests can occupy 64K Q8 windows with the existing scheduler. Prefill queues remain possible. No lower context limit.
## T2 Foundation (worker handover)
- Implemented `StudioTeam` foundation in `spec/studio-research-team/work/studio.html` and deterministic Node VM harness `spec/studio-research-team/test.mjs`.
- Mode controls & shortcut: `#teamPill`, `#teamBanner`, `#teamBlocker`, shared `toggleArmed()` on `Cmd/Ctrl+Shift+D` (ignoring `repeat` and `isComposing`) and button click; one-shot armed clearing on valid submission only.
- Preflight (`StudioTeam.preflight`): checks active run/busy, saved chat (`!temp && !chat?.temp`), `/status` (`ready`, `backend === "splash"`, `>= 65536`), live Q8 (`int8` via manager/status), enabled web (`S.search`, `find_urls`, `read_page`), permissions (`!== "ask"`), cross-tab lock, storage availability, and non-empty draft without mutating draft or `S.*` settings.
- Persistence & ownership: IndexedDB `studio-research-team` (`runs` store with `by_chatId` index), serialized `enqueueWrite` chain, sanitization stripping `apiKey`/`authorization`/`reasoning_content`/`headers`, cross-tab `localStorage` lock (`studio.team.lock.<chatId>`), reload normalization (`interrupted_reload` -> `paused`, manual Resume with preflight recheck), `delChat` tombstone + cleanup, `fork` stripping `_teamRunId`, and 64K window clamping (`enforceTeamWindow`) + `find_urls`/`read_page` tool whitelist (`TEAM_ALLOWED_TOOLS`).
- Commands & results:
  - `node spec/studio-research-team/test.mjs` -> PASS (3/3), `ALL_PASS`
  - `node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/studio.html` -> `SELFTEST OK`
  - `node spec/studio-research-team/work/checkpoints/T2/test.mjs` -> PASS (3/3)
- Sabotage checks (disposable copy `work/_sabotage_t2.html`, deleted after):
  - `q8_preflight_bypass` (`activeKv !== "int8"` disabled) -> failed with `AssertionError: /Q8 \(int8\)/i`
  - `tool_whitelist_bypass` (`TEAM_ALLOWED_TOOLS.has` disabled) -> failed with `AssertionError` (disallowed tools reached gateway)
  - `delchat_cleanup_bypass` (`StudioTeam.deleteChat(id)` removed) -> failed with `AssertionError: delChat deleted IndexedDB run`
  - `window_64k_bypass` (`remaining < minGen` disabled) -> failed with `AssertionError: Missing expected rejection`
- Snapshot written: `spec/studio-research-team/work/checkpoints/T2/{studio.html,test.mjs,READY}`.
Coordinator reran node spec/studio-research-team/test.mjs at T2 from the main checkout. Checkpoint verified locally. Live deployment deferred to qualification.
## T3 Planner (worker handover)
- Implemented Planner workflow in `spec/studio-research-team/work/studio.html`:
  - Shared agent streaming, bounded retry (`withRetry`, max 2 retries), 64K window enforcement, untrusted web framing (`wrapUntrustedWeb`), URL canonicalization preserving meaningful query params while stripping tracking/fragments (`normalizeHttpUrl`), verified `readSources` ledger (`registerReadSource`), and bounded JSON repair (`runJsonWithRepair`).
  - `runMethodology`: requires `find_urls` + at least one `read_page` before producing sourced methods guide + tentative plan + focused Round 1 questions (`open_topic` vs `decision`). Strips unread/non-HTTP URLs.
  - `interview` loop (`runInterviewStep`, `submitInterviewAnswers`, `editAssumption`, `editAnswer`): supports answering, skipping with explicit assumption recording, editing assumptions/answers, multi-round follow-ups, and `"Plan now"`.
  - `review` & approval (`runPlanGeneration`, `validatePlanPayload`, `revisePlan`, `approvePlan`): validates 6 distinct briefs (`title` + Jaccard `objective` uniqueness) with automatic replanning on duplicate/malformed output, increments `revision`, invalidates `approvalRevision` on edits/revisions, rechecks preflight on approval, and rejects stale revision clicks or untrusted web text injections.
- Commands & results:
  - `node spec/studio-research-team/test.mjs` -> PASS (4/4)
  - `node spec/studio-research-team/work/checkpoints/T3/test.mjs` -> PASS (4/4)
  - `node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/checkpoints/T3/studio.html` -> `SELFTEST OK`
- Sabotage checks (valid-JS mutations on `work/_sabotage_t3.html`, deleted after):
  - `stale_approval_bypass` (`Number(clickedRevision) !== run.revision` -> `false`) -> failed `AssertionError`
  - `duplicate_title_gate_bypass` (`A.normTitle === B.normTitle` disabled) -> failed `AssertionError: duplicate title rejected`
  - `duplicate_objective_gate_bypass` (`objTokens` & `sim >= 0.78` disabled) -> failed `AssertionError: duplicate objective rejected`
  - `unread_source_bypass` (`readSet.has(canon)` removed) -> failed `AssertionError` (unread/fake URL admitted)
  - `url_param_loss` (`qs = ""` in `normalizeHttpUrl`) -> failed `AssertionError` (`?page=2` lost)
- Snapshot written: `spec/studio-research-team/work/checkpoints/T3/{studio.html,test.mjs,READY}`.
Coordinator reran node spec/studio-research-team/test.mjs at T3 from the main checkout. Checkpoint verified locally. Live deployment deferred to qualification.
## T4 Researchers (worker handover)
- Implemented Researcher stage in `spec/studio-research-team/work/studio.html`:
  - `runResearchStage`: `Promise.allSettled([consumeSlot(0), consumeSlot(1)])` pulls unfinished assignments from the 6-brief queue, refills each slot independently as soon as a worker finishes, preserves `"completed"`/`"completed_with_gaps"` jobs across retries/resumes/extensions, and asserts `activeSlotCount <= 2`.
  - Per-worker isolation (`runSingleResearcher`, `ensureResearcherInitialized`, `validateResearcherReport`): private `cacheSalt`, private append-only `messages`, private `toolSeq`/`searchedQueries`/`readRanges`/`readUrls`, and strict citation validation against `read_page` evidence IDs (`S#`).
  - `compactAgentHistoryIfNeeded`: checks `/apply-template` token count before rounds, archives verified read sources/excerpts, gaps, and notes into `agent.archivedFindings`, compacts older tool turns while keeping the prefix stable and preserving source IDs/constraints, and re-verifies `<= 65536`.
  - Depth, stalls & recovery: tracks zero-new-evidence rounds (`stallLimit`), budget tranches (`maxRoundsPerTranche`, `maxSearchesPerTranche`, `maxReadsPerTranche`), transient retries (`withRetry`, max 2 with `Retry-After` and abortable sleep), `extension_decision` (`extendResearchTranche`, `proceedToSynthesisWithGaps`), and failure recovery (`retryFailedResearchers`, explicit `explicitPartialConsent` required before partial synthesis).
- Commands & results:
  - `node spec/studio-research-team/test.mjs` -> PASS (6/6)
  - `node spec/studio-research-team/work/checkpoints/T4/test.mjs` -> PASS (6/6)
  - `node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/checkpoints/T4/studio.html` -> `SELFTEST OK`
- Sabotage checks (`work/_sabotage_t4.html`, deleted after):
  - `queue_slots_3` (`[consumeSlot(0), consumeSlot(1), consumeSlot(2)]`) -> failed `AssertionError: exactly 2 researcher slots ran concurrently`
  - `retry_limit_bypass` (`attempt >= 5`) -> failed `AssertionError: R2 failed after 2 retries (3 attempts)`
  - `preserve_finished_bypass` (re-queue completed workers) -> failed `AssertionError: completed R3 not re-run`
  - `compaction_bypass` (`if (true)` skipping compaction) -> failed `AssertionError: researcher-1 compacted & archived findings`
  - `partial_consent_bypass` (`if (false)` allowing partial without consent) -> failed `AssertionError`
- Snapshot written: `spec/studio-research-team/work/checkpoints/T4/{studio.html,test.mjs,READY}`.
Coordinator reran node spec/studio-research-team/test.mjs at T4 from the main checkout. Checkpoint verified locally. Live deployment deferred to qualification.
## T5 Synthesis & Export (worker handover)
- Implemented Synthesis, Verification & Export in `spec/studio-research-team/work/studio.html`:
  - `compactAgentHistoryIfNeeded` updated to preserve active trailing prompt / continuation pair (`keepTailCount`) while archiving older middle turns, preventing compaction from dropping active section/continuation instructions.
  - `runReconcileAndSynthesize`: reopens original planner state, reads all 6 worker reports (including failed/missing labels if partial) in bounded batches (`reconcileBatchSize`), builds validated `evidence_matrix` (`validateEvidenceMatrix`) with normalized quantities and fact-vs-judgment cells, runs tool-enabled `find_urls`/`read_page` conflict recheck whenever decisive conflicts or worker disagreements exist (`validateConflictResolutions`), and drafts sections incrementally (`summary`, `comparison`, `analysis`, `sensitivity`) via `generateSectionWithContinuations` (handling `finish_reason === "length"` continuations and empty-response retry within 64K).
  - `verifySectionCitations` & `sanitizeMarkdownContent`: validates every Markdown link, bare URL, and `[S#]` citation against the verified `read_page` ledger (`run.evidence`), strips unsafe schemes (`javascript:`, `data:`, `vbscript:`), escapes injected HTML tags (`<script>`, etc.), and flags unread/unknown references explicitly.
  - `renderRunCard` & `exportMarkdown` / `buildExportMarkdown`: tabbed UI (`Final Synthesis`, `Individual Reports (6)`, `Evidence Matrix`), `mdInto` rendering, and safe local `.md` download containing question, guide, approved plan, all 6 reports, evidence matrix, reconciled conflicts, synthesis, and sources ledger without secrets or private reasoning.
- Commands & results:
  - `node spec/studio-research-team/test.mjs` -> PASS (7/7)
  - `node spec/studio-research-team/work/checkpoints/T5/test.mjs` -> PASS (7/7)
  - `node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/checkpoints/T5/studio.html` -> `SELFTEST OK`
- Sabotage checks (`work/_sabotage_t5.html`, deleted after):
  - `citation_unread_url_bypass` (`validByUrl.has(canon)` skipped) -> failed `AssertionError: unread Markdown link stripped/flagged`
  - `citation_unknown_sid_bypass` (`validById.has(sid)` skipped) -> failed `AssertionError: unknown [S99] explicitly flagged`
  - `section_continuation_bypass` (`break;` ignoring `finish_reason === "length"`) -> failed `AssertionError: section continuation avoided output-ceiling clipping`
  - `conflict_recheck_bypass` (`if (false && hasDisagreements)`) -> failed `AssertionError: planner rechecked decisive conflict via read_page`
  - `export_xss_sanitize_bypass` (HTML tag escape disabled) -> failed `AssertionError: raw script tag escaped`
- Snapshot written: `spec/studio-research-team/work/checkpoints/T5/{studio.html,test.mjs,READY}`.
Coordinator reran node spec/studio-research-team/test.mjs at T5 from the main checkout. Checkpoint verified locally. Live deployment deferred to qualification.
## T6 Qualification (worker handover)
- Implemented zero-dependency headless Google Chrome CDP E2E qualification suite `spec/studio-research-team/browser.mjs` against a deterministic local mock Studio gateway (intercepting `:18822/status` via CDP `Fetch.enable` without touching live localhost services or deployed files).
- Real Chrome DOM & keyboard coverage verified in `browser.mjs`:
  - Existing Studio HTML controls intact; `Meta+Shift+D` real keyboard event arms `#teamPill` (`aria-pressed="true"`) and `#teamBanner`, ignores `repeat: true`, and shares toggle handler with `#teamPill.click()`.
  - Preflight blockers in real UI (Web search off, Temporary chat ON, BF16 active KV, Permissions `ask`) display `#teamBlocker` while keeping `#input.value` draft intact and never silently flipping settings.
  - Workflow 1 (Open Investigative Topic): methodology -> interview (answer + skip) -> round 2 -> plan now -> Rev 1 -> revision feedback -> Rev 2 -> Approve & Start Research -> `maxObservedConcurrent === 2` across 6 researchers -> conflict recheck -> complete synthesis + tabs (`Individual Reports`, `Evidence Matrix`) + `exportMarkdown`.
  - Workflow 2 (Decision / Comparison) + real `Page.reload()` mid-research -> normalized to `paused` (`interrupted_reload`), opened from `#recents`, manual `Resume`, hit `extension_decision`, `Extend budget`, completed Decision Synthesis, and deleted via `#recents .row .x` verifying IndexedDB cleanup and lock removal.
  - Normal unarmed chat regression (`Explain lunar tides briefly.`) streams and renders cleanly with zero uncaught page errors.
- Baseline & deployment readiness (coordinator owns live verification & deployment):
  - Verified deployed `~/.kaplumba/bin/stack-s93/root/server/studio.html` untouched: SHA256 `eed8c20851829ac7165de6aa529fb4a6d693c0f6f1f8b61c1f207d4194ff5918`.
  - Candidate `spec/studio-research-team/work/studio.html`: SHA256 `0514f4cf05d095b33da233b359b5361db0961bd879d982c71c4649e7c84b54a6`.
  - Reproducible diff saved at `spec/studio-research-team/work/studio.html.patch`.
- Commands & results:
  - `node spec/studio-research-team/test.mjs` -> PASS (7/7)
  - `node spec/studio-research-team/browser.mjs` -> `BROWSER_PASS maxConcurrent=2`
  - `node spec/studio-research-team/work/checkpoints/T6/test.mjs` -> PASS (7/7)
  - `node spec/studio-research-team/work/checkpoints/T6/browser.mjs` -> `BROWSER_PASS maxConcurrent=2`
  - `node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/checkpoints/T6/studio.html` -> `SELFTEST OK`
  - `node spec/studio-research-team/probe.mjs --self-test` -> `SELFTEST_PASS`
- Browser sabotage checks (`work/_sabotage_t6.html`, deleted after):
  - `browser_shortcut_bypass` (`StudioTeam.toggleArmed()` disabled) -> failed `AssertionError: Meta+Shift+D arms teamPill`
  - `browser_q8_blocker_bypass` (`activeKv !== "int8"` disabled) -> failed `Timed out waiting for Q8 blocker`
  - `browser_delchat_idb_bypass` (`StudioTeam.deleteChat(id)` disabled) -> failed `Timed out waiting for IndexedDB cleanup on delChat`
- Snapshot written: `spec/studio-research-team/work/checkpoints/T6/{studio.html,test.mjs,browser.mjs,READY}`.
Coordinator reran browser.mjs in isolated Chrome with mock services and legacy prompt suite selftest successfully. Live Chrome at T3 returned tailored questions, T4 produced six distinct urban cooling briefs and started exactly two after explicit test approval. Temporary checkpoint files and untracked patch are not deployment artifacts.

## T6b Validation, Depth, Labeling & Recoverability (worker handover)
- Modified only `spec/studio-research-team/work/studio.html`, `spec/studio-research-team/test.mjs`, and `spec/studio-research-team/browser.mjs` (no commits, no checkpoints, deployed `~/.kaplumba/bin/stack-s93/root/server/studio.html` untouched at SHA256 `eed8c20851829ac7165de6aa529fb4a6d693c0f6f1f8b61c1f207d4194ff5918`).
- Candidate `spec/studio-research-team/work/studio.html`: `453988` bytes, SHA256 `80a584d7a778c3be20e901bd48d477f513a497b6513c8803c2751250bdab2b77`.
- **UI & Accessibility**:
  - Renamed visible `Research team` / `Research Team` labels, `#teamPill` label/tooltip (`Deep Search (⇧⌘D)`, `Arm Deep Search...` / `Deep Search armed...`), banner, blocker, card titles, and `# Deep Search Report` export (`deep-search-<slug>.md`) to `Deep Search`, preserving legacy automatic research (`deep-research`, `deepPlanAction`, unarmed `send()`).
  - Removed raw internal `run.runId` from the visible `.team-card-head` title/meta.
  - Added `role="tab"` / `aria-selected` / `ArrowLeft` / `ArrowRight` / `Home` / `End` keyboard tablist navigation + focus restoration on `refreshCardDom`, `Enter` save shortcut on edit inputs, `:focus-visible` rules on textareas/Deep Search controls, and `@media (max-width:640px)` `.crow` wrapping + responsive `.team-banner`/`.team-grid`/`.team-table-wrap`/`.team-q-row` layout verified at `375x812` in Chrome.
- **Validation, Read Integrity & Citations**:
  - Hardened `validateResearcherReport`: rejects empty `source_ids: []` (even alongside valid findings), missing `source_ids`, malformed `findings`, empty reports, `unavailable_material`-only completion/wrap-up without `remaining_gaps`, `coverage_complete: true` when `remaining_gaps` is non-empty, unowned `S#` IDs from other agents, and completion without genuine `searches > 0` and `reads > 0` (`agent.evidence.length > 0`). Provides diagnostic feedback listing the agent's exact available `[S# (url)]` IDs; forces `coverage_complete: false` and `needs_extension` whenever gaps or missing support remain.
  - Fixed `executeAgentToolWithTracking`: `agent.counters.reads` increments only when `read_page` succeeds with non-empty, non-past-EOF content registered into `agent.evidence` (tracking `readAttempts`/`searchAttempts` separately for tranche bounds). Recorded redirect `aliasUrls` and retained up to 16,000 chars per read passage in `registerReadSource`.
  - Upgraded `verifySectionCitations` with placeholder protection (fixing double-tagging on unread Markdown links), multi-citation `[S1, S2]` validation, optional `allowedSourceIds` agent-ownership enforcement, and exact `[S#](canonicalUrl)` link binding.
- **Researcher Depth, Planner Reconciliation & Recovery**:
  - Removed 4096-token clamping in `teamBuildRequest` / `runSingleResearcher` / `generateSectionWithContinuations` (`resolveUserMaxTokens` preserves user `S.vals.max_tokens` inside `enforceTeamWindow`'s strict 65,536-token check).
  - Added Phase 2 `draftResearcherSections`: generates detailed cited narrative sections per `assignment.evidence_tests` (covering method, conditions, contrary evidence, precise comparisons, and limitations where supported, skipping empty-evidence workers with no filler) using continuation (`finish_reason === "length"`), `verifySectionCitations` + `repairSectionCitations` explaining available IDs, and per-section IndexedDB checkpoints (`agent.sectionDrafts`). Raised default `stallLimit` from 2 to 3 so one search + failed read does not stall before trying a second lead.
  - Added `repairInterruptedAgentTail`, `resumeState` preservation for in-flight `interview`/`review` states, `extendResearchTranche` resetting `structuredReport`/`sectionDrafts` while preserving `evidence`/`readUrls`/`searchedQueries`, and `runResearchStage` preserving `needs_extension` workers on resume.
  - Added token-measured `packReconcileBatches` (dynamically splitting multi-report batches, oversized single reports, and large sections at paragraph boundaries without silent truncation) with `run.reconcileProgress` batch checkpoints, full `archiveEntry.notes` retention in `compactAgentHistoryIfNeeded`, and `buildSynthesisPromptForSection` tiered context-pressure compression preserving matrix/conflicts/citations.
  - Updated `renderRunCard` (`Individual Reports` & `Evidence Matrix` tabs) and `buildExportMarkdown` to expose full narrative sections, finding `notes`, individual finding `confidence`, `unavailable_material`, `remaining_gaps`, clickable `[S#]` links, and per-agent read source lists.
- **Verification Commands (all run after final edit on clean candidate, no live model actions)**:
  - `node spec/studio-research-team/test.mjs` -> `ALL_PASS (8/8)` (includes updated no-bypass mocks + `T6b` unit, read-counter, bounded-reconcile, context-pressure, and mid-Phase-2/interview/review recovery suite).
  - `node spec/studio-research-team/browser.mjs` -> `BROWSER_PASS maxConcurrent=2` (real headless Chrome CDP: `Cmd+Shift+D`, blockers, skip, revision, approval, reload/resume, `extension_decision` + extend, keyboard tablist arrows, Individual Reports + Export Markdown full details, `375x812` narrow viewport zero overflow, unarmed normal chat regression).
  - `node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/studio.html` -> `SELFTEST OK`.
  - `node spec/studio-research-team/probe.mjs --self-test` -> `SELFTEST_PASS`.
- **Sabotage Checks (on disposable copy `work/_sabotage_t6b.html`, deleted after)**:
  - `empty_citation_bypass` (`test.mjs`) -> failed `AssertionError: empty source_ids array rejected`
  - `unavailable_only_bypass` (`test.mjs`) -> failed `AssertionError: unavailable_material-only without remaining_gaps rejected even in wrap-up`
  - `genuine_read_gate_bypass` (`test.mjs`) -> failed `AssertionError: completion without search rejected`
  - `read_counter_preincrement_bypass` (`test.mjs`) -> failed `AssertionError: failed read_page did not increment successful reads counter`
  - `user_max_tokens_clamp_bypass` (`test.mjs`) -> failed `AssertionError: user max_tokens depth preserved without 4096 shortening`
  - `explicit_gaps_complete_bypass` (`test.mjs`) -> failed `AssertionError: coverage_complete: true with remaining_gaps rejected`
  - `researcher_sections_bypass` (`browser.mjs`) -> failed `AssertionError` matching continued narrative in Individual Reports tab
  - `browser_runid_and_label_bypass` (`browser.mjs`) -> failed `AssertionError: no raw internal runId in card title/header`

Coordinator reran node spec/studio-research-team/{test,browser}.mjs individually. Both passed. Pre-T6b live test of six urban heat assignments: 1 failed with incomplete JSON at position 12284, 5 requested extensions with 14, 9, 7, 7, 6 findings. UI correctly blocked and offered retry or partial consent. T6b adds bounded JSON repair for wrap-up and removes the artificial 4,096-token clamp. Browser review uses isolated Chrome with requests to purge, lease and settings endpoints blocked and local-network-access granted in the ephemeral profile for 18822 manager status.

## T6c1 — planner recovery
- Fallback worker after agy quota. Only isolated worktree edits and mocked tests, no service changes. Failed planner phases keep a retryable checkpoint, including automatic plan generation and pending edits. Retry goes through existing permission/Q8 and ownership checks. Current in-flight phase takes precedence over old resumeState. Reconciliation uses existing batch checkpoints and skips finished writing sections. A repeated output-limit cutoff raises an explicit retryable error rather than saving a clipped section. Earlier completed reports/sections remain available.
- Retry only failed researchers. Extensions include previous claims and open questions, require a fresh page read for completion and preserve unresolved gaps after a stall. User acceptance of open gaps marks the synthesis incomplete with scope IDs and gaps in chat, report and export.
- Commands from repository root: node spec/studio-research-team/test.mjs and node spec/studio-research-team/browser.mjs. Both passed. New deterministic fixtures exercise JSON repair exhaustion, blocked preflight, successful exact-phase retries through methodology, interview and plan revision, stale approval, reload with stale earlier phase, merging and writing retries with no repeated worker calls, and accepting gaps.
- Negative controls on separate disposable work/_sabotage_c1.html using node spec/studio-research-team/test.mjs --html spec/studio-research-team/work/_sabotage_c1.html, one mutation per run. Removing finishReason length check advances a truncated interview; omitting failed checkpoint yields null instead of methodology; ignoring final continuation cutoff returns complete instead of failed; removing partial flag for gaps fails accepted gaps flagged partial; deleting extension open questions fails extension prompt includes prior gap; deleting automatic plan checkpoint fails automatic plan build checkpointed; preferring stale resumeState yields methodology instead of review. Each exited 1. Deleted disposable copy.

## T6c2 — comparison presentation
- Deep Search source links now flatten whitespace and normalize Markdown delimiters in labels. Markdown output percent-encodes parentheses in verified URLs for Studio's inline parser. Explicit and bare links support balanced nested parentheses, preserving the verified ledger and query string. The section writer drops only a matching initial Markdown heading. Progress and exports humanize statuses, count accepted gaps as finished and keep original status values in storage and data attributes.
- Corrected the fixture matching for "Detailed Analysis" so later prompts referencing prior summaries do not receive that response again. Verified duplicate initial headings are removed while distinct subheadings remain.
- node spec/studio-research-team/test.mjs and node spec/studio-research-team/browser.mjs passed in the isolated worktree. Used a disposable work/_sabotage_c2.html with test.mjs --html for each mutation. Disabled label normalization failed "source ledger title on one line", removed percent encoding failed "parentheses preserved in all three Markdown destinations", bypassed heading cleanup found two duplicate headings, removed completed_with_gaps count failed "accepted gaps counted as finished", exposed raw status failed "More research needed". Each mutation exited 1, disposable file removed. No live services touched.

## T6c — coordinator live comparison and installation 2026-12-16 IST
Live run in a fresh Chrome profile against port 18821 with real web and model calls, injected T6b development page SHA1 11bc8661c26af680297bfcf5c7a7adeef3475b00. Synthetic question about selecting handheld binoculars for a school science club. Instant effort. Cmd Shift D, enable web, plan now, approve latest revision, then choose synthesis with current evidence at extension decision. 18:03:28–19:15:31 UTC (~72 min). All six researchers returned three sections each and open evidence gaps. 25 source ledger entries before synthesis, 26 after recheck. UI reached complete, with individual reports, final decision, evidence matrix and Markdown export control. This verifies execution, not independent factual review of the comparison. Cold inputs may queue. Phase recovery and formatting corrections were subsequent changes tested with injected failures, deterministic browser flows and deployed shortcut smoke, not another 72-minute live run. agy implemented T1 and T2–T6b. Quota exhausted for T6c1, Copilot CLI unavailable. Repository fallback worker handled recovery and rendering changes.

Final commands: node spec/studio-research-team/test.mjs, node spec/studio-research-team/browser.mjs, node spec/studio-prompt-rewrite/suite.mjs --selftest --html spec/studio-research-team/work/studio.html. All passed. Verified original disk and HTTP content against SHA256 eed8c20851829ac7165de6aa529fb4a6d693c0f6f1f8b61c1f207d4194ff5918. Backed up to ~/.kaplumba/bin/backup-studio-team.XvAVdw/studio.html. Atomically replaced only ~/.kaplumba/bin/stack-s93/root/server/studio.html with work/studio.html SHA256 f1e992f4cb46fc2d87190d5db6b599dab859de19bce78b1dee5768698da92492. cmp against curl -fsS http://127.0.0.1:18821/ succeeded. Chrome ephemeral profile loaded actual page, shortcut armed, saved-chat Q8 preflight passed, toolbar disarmed. Smoke intercepted POST /studio/kv/keep and background /v1/chat/completions with synthetic 403 to isolate live cache. No restart. Rollback if current hash still matches: copy backup alongside deployed file under a temporary name, compare it with backup and rename over deployed HTML, reload tab. No installation changes to other runtime trees.
