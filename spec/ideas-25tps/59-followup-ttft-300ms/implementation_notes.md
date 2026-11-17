# Spec 59 implementation notes

- Baseline (spec 58 t20b ABAB REF): ~40-token follow-up with ~500 cached tokens: TTFT 2.0-2.3 s.
- Worker: freebuff (DeepSeek) driven by a Haiku keeper in tmux session `fb`, worktree `~/.kaplumba/dev/wt-59-fb`.

## Keeper log
- 15:09 tmux session `fb` started in ~/.kaplumba/dev/wt-59-fb (freebuff opened on Slow, status line verified).
- 15:10 Sent T1 (FB-T1.txt: harness bench/ttft.py from spec 58 run.py, gpujob only, P=10 min, 1 rep). Disk 99% full (4.8 GiB free) at start.
- 15:20-15:30 T1 run #1 via gpujob fb59 (job 1794908875783-33289-fb59.log): warm40 3999 ms, warm100 4122 ms, warm200 5096 ms, pause200 5392 ms (1 rep, P=10 min). Sanity: 3 of 4 pass; warm200 +51.7 ms vs 0.1 s log rounding (borderline).
  Concern: these are ~2x the 2.0-2.3 s in the spec baseline. Freebuff also found its follow-up prompts were ~97-204 new tokens, not 40/100/200 (sizing bug); it edited ttft.py and started a rerun.
- 15:33 freebuff rerun #2 via gpujob fb59 (job 1794909973041-57743-fb59.log), freebuff said ~13 min.
- Another agent's gpujob (w800, copilot prefill-800 work) is also in the queue on this box; not ours.
- 15:49 T1 finished (rerun job 1794909973041-57743-fb59.log, sanity PASS). Sent T2 (FB-T2.txt: SPLASH_TTFT_TRACE, build-59 via gpujob, breakdown table, STOP).

## T1: harness bench/ttft.py (R1) - done

`bench/ttft.py` (spec folder, no local spec copy in this worktree). It imports `ENGINE_ENV`, `ROOT`, `PY`, `MODEL_DIR`,
`MODEL_ID`, `PRESETS` from `~/.kaplumba/bin/splash-chat` (unmodified), starts the same `server.server` argv
(lockf + expert-memory 9200M + max-context 16384 + int8 KV) with `--binary`, and sends splash-chat's nothink chat body
verbatim. TTFT = `time.monotonic()` before `urlopen` -> first non-empty `content`/`reasoning_content` delta.
Scenarios per rep: one chat, turn 1 (~391 prompt tokens) then follow-ups of ~40/100/200 new tokens, warm ones sent
1.0 s after the previous reply's stream ends, then a 200-token follow-up after `--pause-min` idle (default 10).
Follow-up text is sized at 3.4 chars/token from the frozen `dev/prefill-corpus` (spec 58's calibration).
Flags: `--reps` (default 1), `--pause-min`, `--bin`, `--out`, `--scen`. `modellock.acquire()` refuses to run outside a
gpujob runner, so the harness cannot load the model directly.

Baseline, reference `~/.kaplumba/dev/wt-58-int/build-t6/splash`, 1 rep, P=10 min
(`evidence/t1/ttft_run.log`, job 1794909937335/1794909973041 chain, final run 15:50-16:04):

| scenario | new prompt tokens | TTFT ms |
| --- | --- | --- |
| turn 1 | 391 | 6337 |
| warm 40 | 51 | 2867 |
| warm 100 | 120 | 4290 |
| warm 200 | 208 | 5048 |
| pause 200 (10 min) | 207 | 4983 |

Sanity (spec T1): turn-1 client TTFT 6336.5 ms vs the server's own `Done ... TTFT 6.3s` line, delta +36.5 ms (PASS,
< 50 ms). Follow-up deltas -33.0, -9.6, +48.0, +82.5 ms.

Gotchas
- The server log prints TTFT with 0.1 s resolution, so a +/-50 ms comparison is at the print's own resolution; the
  harness prints the raw delta for every request and passes on client-log in [-50, +100] ms.
- `new tokens` = `prompt_tokens - cached_tokens`, so it includes the template growth (~9) plus any part of the previous
  reply the prefix match did not keep. The 40/100/200 labels are the new *user message* sizes; measured 51/120/208.
- This box is slower than the spec 58 baseline right now: `/status` reports `memory_pressure: warning`, decode is
  ~13-15 tok/s (ITL p50 ~70 ms) against the 42-47 tok/s the splash-chat config was tuned for, and the 51-new-token
  follow-up is 2.87 s against the spec's 2.0-2.3 s. Prefill, conversely, is fast (turn 1 = 6.3 s vs build-ref 11.8 s).
  Treat these as the current-environment baseline; re-run with `--reps 5` on a quiet box before quoting medians.
- One cold model load per rep (~16 s, page cache warm). Reps must stay sequential (single GPU runner).
- 16:20 T2 build #1 (gpujob fb59-t2build, job 1794912256112-78377) failed rc=2 on 2 compile errors (TtftTrace.hpp:35, Engine.cpp:2555). Nudged freebuff to fix and rebuild via gpujob.
- 16:12 freebuff session released at ~1 h (Slow). Recovered: Esc, C-u, Enter (restarted on Slow), nudge re-sent.
- 16:22 T2 build #2 via gpujob fb59_t2build (job 1794912711267-84040): rc=0, build-59 produced.
- 16:25-16:32 T2 identity via gpujob fb59_t2 (job 1794912918882-89484): md5 REF==OFF==ON (62df2ddc...), flag-off silent. Harness flagged "flag on traced: False" (server-side trace lines count 0) and freebuff judged it acceptable; NOT verified by keeper.
- 16:39 freebuff queued trace-on TTFT run fb59_t2b (job 1794913559766-95279) behind other agents' GPU work. Runner log idle since 16:32 at 16:44.
- 16:44 Fast switch attempted: the "Smart & Fast" entry from the playbook is no longer in /model; list reorders while navigating (Nemotron Lightning, DeepSeek Flash high, GPT-6 Luna). Cancelled, left on Slow. Not switched.
- 16:44 KEEPER STOP: T2 breakdown table NOT yet delivered. Reported to coordinator.
- Concern: freebuff Python server edits (server/ttft_trace.py, backend.py, server.py, latency.py) vs "no Python in engine code" rule; C++ edits in runtime/engine/Engine.cpp, runtime/model/Runtime.cpp, Model.hpp, TtftTrace.hpp.
- Concern: memory_pressure warning and decode ~13-15 tok/s reported by freebuff via /status; disk 92% after another agent's cleanup.
- 16:45 Model switched to DeepSeek V4.1 Flash high (status line verified). Coordinator decisions applied. Sent FB-T2b.txt: fix server-side trace (0 lines), rerun via gpujob, breakdown table.
- 16:45 Flash high send blocked by balance-confirm dialog ('takes 2 hours from your balance'). Backed out with Esc (draft kept, T2b NOT sent). Needs user approval to spend balance.
- 16:46 fb59_t2b crashed (t2_check.py bug, rc=1). Freebuff switched back to Slow (verified, no balance prompt) and left idle. Codex launched in background on FB-T2b.txt -> ~/.kaplumba/dev/wt-59-fb/cx-t2b.log.

## T2: server trace and phase breakdown - done

Fixed the T2 evidence helper's nested `result_all.json`/streamed-text handling and trace-line count check. The Python trace flag is read at use time; `ttft.py` explicitly preserves `SPLASH_TTFT_TRACE=1` in the server environment, and the HTTP handler attaches its ingress trace to the generation job. The first non-empty content or reasoning SSE delta closes the trace. Flag-off remains silent.

Reconfirmed greedy identity through gpujob: REF/OFF/ON md5 `8e507bd1acde327c3bb1b3d3007f1c91`; OFF has zero trace lines; ON has one server trace and engine prefill trace lines. Traced run used build-59, warm40/warm200/pause200, P=10 min, 1 rep. `evidence/t2/run/rep1/server.log` has 4 Python server trace lines for 4 requests and 26 engine prefill lines. Phase sum vs client TTFT: warm40 0.03%, warm200 0.02%, pause200 0.38%. Breakdown printed by `bench/t2_table.py`. No C++ changes in this continuation; no rebuild.
- 17:07 Codex (gpt-6-luna, cx-t2b.log) finished T2: server trace now emits (30 lines in evidence/t2/run/rep1/server.log; 0 in flag-off runs). Run job 1794914526303-5288-fb59 rc=0 (gpujob). Phase sums within 0.4% of TTFT (warm40 2993 vs 2994; warm200 5051 vs 5052; pause200 5086 vs 5105). Table: evidence/t2/t2_breakdown.md. Freebuff left idle on Slow. Keeper stop.

## T3a: type-ahead feasibility (2026-11-17)

- No engine/server/build files changed. Copied `bench/ttft.py` to `bench/t3a_typeahead.py`; all 18 cases ran sequentially in one `gpujob fb59` invocation against the wt-58-int reference binary, with `SPLASH_TTFT_TRACE=1` and greedy sampling. Raw answers/checksums, usage, hidden request details, and 18 server logs are in `evidence/t3a/`.
- Base greedy answer was stable across all 3 reps at each size. Type-ahead and sabotage answers were stable within their modes but differed from base for every rep: 40-word md5 A=`90d63fed5803513f991bedeb9362b775`, B/C=`7285bd29ad1adf54044884dd45eabfe0`; 200-word A=`082f22fad7840a996ef7e9937759e765`, B/C=`1a378b9490812515cae0c2e2c9cd5a12`. md5 flip self-test passed.
- Median TTFT A/B/C: 40 words 3544/4493/4502 ms; 200 words 5796/6443/6130 ms. Measured real new tokens A/B/C: 82/209/209 and 387/514/514. Cached tokens: 415/288/288 for both sizes. Thus fallback prefill after Enter increased by 127 tokens and did not improve TTFT (B +950/+647 ms vs A).
- Server rejected max_tokens=0; the max_tokens=1 retry emitted content and logged output 1. Hidden usage prompt/cached/new: B40 495/415/80, C40 494/415/79, B200 800/415/385, C200 798/415/383. The real request reused only 288 cached tokens after hidden prefill, versus 415 in base; 288 is a multiple of the 32-token page size. Sabotage did not restore base identity or cache level.
- Gotcha: despite setting `SPLASH_TTFT_TRACE=1`, this reference binary/server emitted no `TTFT_TRACE` lines in any case. `Done` lines did log input/cached/output, so prefill amounts are input-minus-cached estimates, not engine-trace measurements. T3b needs a zero-output prefill-only path and lane support that preserves a stable partial prefix without sampling/committing a token.

## T3b0: exact prefill-only partial and split-invariance (2026-11-17)

- Built `SPLASH_TYPEAHEAD`-gated private prefill-only requests. The chat route consumes `_splash_prefill_only`, sets the internal job to zero generated tokens and neutral score sampling, and uses a three-token sentinel; the engine recognizes that score-only marker only while the flag is enabled (`server/server.py:746-771`, `runtime/engine/Engine.cpp:2658-2669`). The private prompt-token hook is also flag-gated (`server/server.py:826-835`). A zero-token result does not extend the server's prompt conversation memory because `PromptTokenizer.remember` returns when `generated_tokens` is empty (`server/backend.py:941-948`, `server/tokenization.py:108-113`).
- The engine now allows the marked score-only request to continue the existing kept lane (`runtime/engine/Engine.cpp:2728-2746`) and keeps it after prefill with the exact committed token count (`runtime/engine/Engine.cpp:2672-2702`). Adoption resumes at `keptLane_->position`; the published count is rounded to a page only if the prompt differs from the kept token sequence (`runtime/engine/Engine.cpp:2762-2799`). All hidden requests began with cached token 415, emitted no content, and the following real request reused the exact end: 447/479/511/543/452/797.
- The harness is `bench/t3b0_split.py`. It asks the local server for the prepared full prompt token IDs, including conversation token splicing, and slices the same sequence at `P0+d` (`server/server.py:826-835`, `bench/t3b0_split.py:127-135,151-180`). S0 measured `P0=415`; the real prompt had 802 tokens. The 21 corrected cases ran x3, with a fresh server per split and rep, sequentially in one gpujob batch. Only d=32 matched the S0 answer x3; d=96, 64, 128, 37, and 382 failed answer identity x3. Full results and logs are in `evidence/t3b0/`.
- The final clean build's flag-off S0 matched the wt-58-int reference: both md5 `082f22fad7840a996ef7e9937759e765` (`evidence/t3b0/flag_off_reference.json`). First-token logits and generated token IDs were not exposed by this request path and were not compared.
- Split-sensitive code paths include GDN's local 16-token scan blocks (`runtime/ops/GDN.cpp:147-178`, `runtime/metal/kernels/prefill/gdn.metal:6,112-120`); the attention sequence stride and 8-row query tiles (`runtime/model/Runtime.cpp:2220-2234`, `runtime/ops/PagedAttention.cpp:574-596`); and MoE's prefill expert tile selection from rows per call (`runtime/ops/ExecutionPlans.cpp:48-60`, `runtime/ops/MoE.hpp:389-396`). These are candidate mechanisms supported by code; no logits or per-kernel isolation was collected, so one cause is not established. Cache publication itself is page-granular (`runtime/metal/abi/ExecutionGeometry.h:19`, `runtime/engine/Cache.cpp:409-426`), while live kept-lane position is exact; cached-token measurements show that page rounding did not cause the current answer changes.
- Sabotage: a temporary edit rewound the d=32 kept-lane position from 447 to page boundary 416; it was reverted before the clean final build. The next request failed with HTTP 503 `runtime_unavailable` and produced no answer (`evidence/t3b0/rep1_S1_d32_sabotage/server.log`, `result.json`), so identity failed.
- Open issues: only d=32 was identity-preserving, and its median Enter TTFT reduction was 409 ms. d=382 lowered median TTFT from 5.806 s to 0.706 s but changed the answer. No logit comparison or physical-memory measurement was made. Split invariance remains unresolved; do not integrate typing while larger or arbitrary early splits change the answer.

## T4a: last-row split-op isolation (2026-11-17)

- Added default-off `SPLASH_PREFILL_DUMP=<dir>` snapshots in `runtime/model/QwenTarget.cpp:31-161`, `runtime/model/Qwen4ExpTarget.cpp:28-79`, and `runtime/model/Runtime.cpp:1944-1970,2532-2554`. The 802-token selector is passed by the harness as `SPLASH_PREFILL_DUMP_PROMPT_TOKENS=802`; captured rows are only the last row of the call ending at prompt position 802. Raw binaries were held in `/private/tmp/claude-501/t4a_dumps/` and removed after manifests were copied.
- The copied harness is `bench/t4a_dump.py`; comparator/manifests are `bench/t4a_compare.py`, `evidence/t4a/manifest_{S0,d64,d382,S0_repeat}.jsonl`, `evidence/t4a/t4a_table.md`, and `evidence/t4a/sabotage_check.txt`.
- Fresh build via gpujob succeeded. Flag-off with `SPLASH_TYPEAHEAD` and `SPLASH_PREFILL_DUMP` unset produced the reference answer md5 `082f22fad7840a996ef7e9937759e765`. Dumped answer md5s: S0 `082f22fad7840a996ef7e9937759e765`, d=64 `127f80269b260cbfcc5b7fc88807ab0b`, d=382 `3ef3242fed67e8160f381d04462e65dd`. d=64 reused 479 tokens; d=382 reused 797.
- **First differing last-row op, d=64:** layer 4 `gdn_gate_output`, md5 `ff648db437f5154fa81180275b6b48ba` vs `03032a6e3c166e9ee4d5877921296ae1`. Layer 4 `input_norm_hyper` and the packed GDN projection plus q/k/v/z/beta/alpha slices match; GDN output diverges and the following residual stream and router logits differ. Code candidate: GDN recurrent scan, whose per-call token count and local block loop are encoded in `runtime/ops/GDN.cpp:154-178` and `runtime/metal/kernels/prefill/gdn.metal:6,115-120`. This is the first captured last-row divergence; earlier rows consumed by that recurrent scan were not dumped, so an upstream earlier-row difference remains possible.
- **First differing last-row op, d=382:** layer 0 `gdn_input_projection`, md5 `475efaf2903c8e4781bfd692c82cced3` vs `dcf9953b6ba25c4eecce7c3382c3240e`. The input norm and q slice match; the K and V slices differ (K is the first differing packed sub-output). The final call has 5 rows versus 387 for S0. Confirmed code path: `runtime/ops/LinearGguf.cpp:344-357` selects a staged tile plus K split for prefill calls at or below 32 rows, but the regular prefill tile above 32; the comment at 346-347 explicitly notes K-split fp32 reassociation. This is the first observed cause for d=382.
- The first-token logit vectors differ: S0 `93492e7f4c4b76d26ec5bfb8ec295832`, d=64 `823b37d2b49c0859d1dc8aa03da00d60`, d=382 `0519be2d1865662a478a7ab4e64d500a` (all 248,320 float32 values). S0 repeat produced identical md5s for all 745 snapshots. Comparator sabotage flipped one byte in `layer-0-attention_residual_streams-start-415-rows-387.bin`, reported layer 0 / `attention_residual_streams`, then restored it; the clean comparison again matched.
- Other candidates checked: attention plans rebuild tile/split counts from `rows` (`runtime/ops/PagedAttention.cpp:244-260`; sequence stride at `runtime/model/Runtime.cpp:2247-2249`), and MoE chooses expert and router tiles from per-call rows (`runtime/ops/ExecutionPlans.cpp:49-60`, `runtime/ops/MoE.hpp:388-397`). They were not the first differing captured last-row op in either run. They may still affect later values or earlier rows; T4a did not establish that they are independent of split. Absolute position construction remains `item.logicalPosition + offset` (`runtime/model/Runtime.cpp:2243-2249`), so the row offset itself is not implicated.
- **Fix plan (no code in T4a):** (1) GDN scan/state: anchor its 16-row work and state handoff to absolute token positions and carry/recompute a partial tile across call boundaries; reuse current scratch or recompute boundary rows to avoid a persistent activation/state allocation. Expected extra work is at most a boundary tile per split; actual latency is unmeasured. (2) GDN input projection for small calls: make tile and K reduction order independent of call row count. Reuse existing bounded scratch (no new buffer); a 5-row call may pay padded work and be slower. Both targets must retain identical results with no memory increase.
- **prefill-800 interaction:** spec 58 T21b is an unmerged, default-off CPU/GPU column split of the GDN `attn_qkv` projection (`spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:1158-1182`). Its measured 24-28 MB scratch and 96 MB reserve (`:1165-1166`) conflict with spec 59's no-memory-increase rule if integrated as-is. It is restricted to large/lent commands (minimum 512 rows), so it does not affect these follow-up calls. It preserves one call's projection result, but does not define split-independent row tiles or GDN state boundaries; re-gate it after any R8 fix.
- Dump size: 9,369,472 bytes per S0/d=64 dump and 9,374,592 bytes for d=382, including 248,320 float32 logits and per-layer op rows. One S0/flag-off TTFT pair was 6073/5812 ms (+261 ms apparent); repeat S0 was 6362 ms, so dump-time overhead is noisy and not isolated. File writes add CPU host steps only while the flag is set; no persistent engine allocation is added. A separate expert-output tensor before residual/hyper-connection combine was not isolated; the table includes router logits/routes and post-combine layer streams.


## T4a2: all-row GDN split diagnosis (2026-11-17)

- Extended the existing default-off `SPLASH_PREFILL_DUMP=<dir>` capture in `runtime/model/QwenTarget.cpp:77-93,144-176,436-455,463-559,888-919` to record all follow-up rows, GDN projection slices, prepared q/k/v and gates, recurrent rows, gate output, and required convolution/recurrent state snapshots. State capture is after row 478 (the d=64 handoff to position 479), after row 479, and at call end. No separate flag was added. The source dump hooks are guarded by the existing flag; flag-off retained answer md5 `082f22fad7840a996ef7e9937759e765`.
- Copied the T4a harnesses to `bench/t4a2_dump.py` and `bench/t4a2_compare.py`; T4a files were not edited. The S0, d=64 and S0-repeat runs each used a fresh server in sequential gpujob invocations. S0 and repeat both produced `082f22fad7840a996ef7e9937759e765`; d=64 produced `127f80269b260cbfcc5b7fc88807ab0b`. Repeated S0 manifests are identical. Sabotage flipped one byte in a recurrent state dump; the comparator identified `(0,478,gdn_recurrent_state)`, then restored it.
- The earliest captured GDN tensor difference in execution order is layer-4 `gdn_projection_input_norm`, row 415; the lexical comparator order lists `gdn_alpha_projection` first at the same row. The normalized projection input and GDN alpha/beta/q/k/v/z slices differ on rows 415–478. Since the normalized input already differs, the change precedes layer-4 GDN projection. The prior block output was not captured row-by-row, so the upstream operation is not isolated. The recurrent state after row 478 differs in layer 4, as does the convolution carry; thus both state types differ at the handoff. The gate output differs on the follow-up rows. Evidence: `evidence/t4a2/t4a2_table.md`, row-level JSONL manifests, and `md5_table.md`.
- GDN prepare reduces q/k over a fixed 128 channels per token/head (`runtime/metal/kernels/prefill/gdn.metal:220-255`); gate RMS reduction is fixed at four simdgroups over 128 features (`runtime/metal/kernels/common/gdn_primitives.h:90-108`). Prepare, scan, and gate threadgroup sizes are fixed (`runtime/ops/GDN.cpp:169-185`). Thus no per-call row-count-dependent reduction/threadgroup size is indicated in those kernels. Scan does use 16-token local blocks (`runtime/metal/kernels/prefill/gdn.metal:6,115-120`), and reads/stores recurrent state in its stored type with fp32 widening and round-on-store (`:8-12,51-55,160-162`).
- The capture localizes the first difference upstream to layer-4 GDN input projection from matching normalized rows (`runtime/model/QwenTarget.cpp:436-437`). GGUF planner chooses staged tile for at most 32 rows and regular prefill otherwise (`runtime/ops/LinearGguf.cpp:353-357`); the regular grid uses row tile count from `storageRows()` (`:558-602`). Here both 64 and 387 rows use regular prefill, so the precise scheduling/arithmetic source of divergence remains unisolated. One-line fix candidate: make GDN input projection bitwise independent of per-call row count/tile/grid. No fix was attempted.
- Raw dump binaries totaled 463,289,984 bytes (about 442 MiB) across three runs and were deleted after evidence capture; only manifests/md5 evidence remain.

## T4b1: row-invariant prefill GEMM (2026-11-17)

- Added default-off `SPLASH_PREFILL_ROWINVARIANT_GEMM=1` handling at `runtime/ops/LinearGguf.cpp:343-351`. At use time, prefill GGUF plans select the regular `GgufPrefill` tile regardless of call row count; decode and the flag-off planner path retain their previous selections. Build via the required `gpujob.py fb59` command succeeded.
- Gate 1 stopped the run before comparison: the flagged server failed runtime bootstrap with `maximum_prefill threw: projection input buffer holds 98304 bytes, needs 1572864` (`evidence/t4b1/runs/rep1_S0/server.log`). No projection dumps were produced, so row equality, slice md5s, and sabotage remain unverified. Gates 2-4 were not run as required after a gate failure. Summary and next step: `evidence/t4b1/t4b1_table.md`.

- **T4b1 retry (2026-11-17):** Fixed the flagged maximum-prefill capacity failure by sizing flagged prefill row tensors for 512 rows in `runtime/model/RuntimeArenas.cpp:21-29`, and sizing `LinearScratchSize` from the maximum flagged prefill plan in `runtime/ops/Linear.cpp:186-200`. Flag-off arena/scratch sizing retains the old path. The original 32-row/98,304-byte input became 512 rows/1,572,864 bytes (+1,474,560 bytes); other row-scaled tensors also grew under the flag, but individual and total arena deltas were not measured. The required build succeeded. Gate 1 then failed: rows 797–801 of layer-0 q/k/v/z differ for S0 vs d=382; beta/alpha match. A one-byte k-row sabotage was detected and restored. Gates 2–4 were not run. Evidence: `evidence/t4b1/t4b1_table.md`, `gate1_md5.txt`, `gate1_sabotage.txt`, and `gate1_projection_manifest.jsonl`. Risks: flagged memory overhead beyond the measured input buffer is unknown; the projection mismatch shows this tile selection alone does not make the projection row-invariant.

## T4d: partial op-level split matrix (2026-11-17)

Added `dev/tests/engine/prefill_split_invariance_test.mm` and the `build-59/engine-tests/prefill-split-invariance` target. It uses production `Linear::addPrefill`, `addGgufFloat`, and `Normalization::addRms` dispatch with deterministic random inputs, 2560-wide matrices, and all GGUF tensor formats found in the selected IQ3_S model shards. Raw mutation-on/off tables and findings are in `evidence/t4d/t4d_table.md`.

Results: all 12 GgufPrefill formats have natural byte mismatches at split 5 and/or 32; all have zero mismatches at valid 64/323 splits for M=4699/387. Float GEMM and RMS norm are invariant for tested combinations. The test-only `TESTENV=1` mutation changes IQ3S output only; the baseline matrix is not zero, so the requested clean sabotage gate fails. Likely common GEMM cause is the planner's staged-vs-GgufPrefill choice in `runtime/ops/LinearGguf.cpp:344-357`.

T4d remains incomplete: embeddings, hyper-connections, GDN/state carry, PagedAttention/sparse indexer, and MoE route/gather/tile/combine were not tested. A literal 4699-row Linear call is rejected by its 2048-row budget, so the test mirrors production chunking for that total M. Final build and run gpujob logs: `1794932858347-33737-fb59.log`, `1794932908203-34207-fb59.log`, `1794932938973-34413-fb59.log` under `~/.kaplumba/gpujobs/logs/`.

## T4e: partial extension of the split matrix (2026-11-17)

Extended `dev/tests/engine/prefill_split_invariance_test.mm` with production GDN prefill and hyper-connection combine/mix. GDN uses the model shape (16 key heads, 48 value heads, dimension 128, convolution dimension 10240, packed width 16512); split calls carry convolution and fp32 recurrent state. GDN output and final carried states, hyper combine, and hyper mix all report zero mismatching rows for every valid tested M/split. M=4699 GGUF Linear remains chunked 2048+2048+603; GDN also uses production-sized calls up to 2048 rows and carries state between them. Hyper shape is hidden 2560, four streams, rank 320. Added test-only `TEST_FLOAT_GEMM_ROWCOUNT=1`, which flips the low output bit for calls over 64 rows. Mutation-on adds mismatches only to float GEMM (first differing cells: M=4699 split 5/32/64 -> (0,0), split 323 -> (323,0); M=387 split 5/32/64 -> (0,0)); mutation-off returns float GEMM to zero. Other matrix lines are unchanged between runs. No product source was edited.

T4e remains incomplete. PagedAttention (including split), sparse indexer score/select, MoE route/gather/expert tiles/combine, and embeddings were not run. Thus the d=64 model divergence after layer 3 remains unresolved. M=64 skips offsets 64/323; M=5 skips every requested offset because offset >= M. Matrix and summary: `evidence/t4e/t4e_table.md`. Final successful gpujob records: build `1794934507759-56260-fb59.log`, mutation-on `1794934580954-56855-fb59.log`, mutation-off `1794934648726-57314-fb59.log` under `~/.kaplumba/gpujobs/logs/`.

An initial direct binary invocation outside `gpujob` failed immediately during planning (`invalid linear prefill workload`) before submitting Metal work. All successful builds and matrix runs used the required `gpujob.py fb59` wrapper.
