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
