# T6c combined gate — stopped at OFF identity

Run date: 2026-11-18. T6c stopped at the required OFF identity check: the standard spec 58 `paste5k` output did not match its committed reference. No ON identity, timing, footprint gate, or Part 3 diagnostic runs were started. No build was needed; the existing `build-62` binary and metallib were used. No engine or `~/.kaplumba/bin/splash-chat` files were edited.

## Setup and reference

The identity harness uses spec 58's `bench/run.py` prompt corpus and production `ENGINE_ENV`, with its `ident.py` settings: greedy (`temperature=0`, `top_p=1`), fixed prompt seeds, 48-token cap (follow-up turns 2–3 use the spec 58 timing harness's 24-token lengths), and `md5(json.dumps(answer).encode())`. Reference values for the four prompts covered by `ident.py` are recorded in spec 58's committed `evidence/ref2/ident/ref2.json` (also summarized in its implementation notes); the extended paste8k/followup references are in spec 58's `evidence/p2-r9b/model/identity/OFFL.json`.

All T6c server startup and requests ran in a single serial `gpujob.py l62` job. The OFF command explicitly unset both T6 flags inside the submitted command. Its environment record confirms `SPLASH_WARMUP_ALLOC_ONLY=null` and `SPLASH_SKIP_COMPOSITE_WARMUP=null`. The captured server trace shows the normal maximum-prefill warmup (6,381.742 ms) and composite restore (1,654.475 ms), confirming OFF behavior. See [identity-off.gpujob.log](evidence/t6c/identity-off.gpujob.log), original runner log path in [identity-off.gpujob-path.txt](evidence/t6c/identity-off.gpujob-path.txt), and [identity-off.server.log](evidence/t6c/identity-off.server.log).

## Part 1 — OFF identity stop check

| Prompt | Reference md5 | OFF observed md5 | Result |
|---|---|---|---|
| short | `6da908628e8e94c681eeb7d13b395863` | `6da908628e8e94c681eeb7d13b395863` | PASS |
| chat4 | `c351f25aec70024bfccf3b8a4b4fe762` | `c351f25aec70024bfccf3b8a4b4fe762` | PASS |
| mid | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | `f9ffc9b414f9eae148f9dff3ea6fa8a1` | PASS |
| paste5k | `47452f3071195907d4b76af5ab70ec7e` | `e1600d888e6fe7486e61bd36738790a5` | **FAIL — stop condition** |
| paste8k (extended check) | `8b3c0854a2df352fc430ac78fe9479fb` | `f03625d79d5a38d9b3cb7458d840f362` | FAIL |
| followup (extended check) | `a81769ce2c0b1d2788c0544f9f969510` | `a81769ce2c0b1d2788c0544f9f969510` | PASS |

Because OFF `paste5k` failed the core spec 58 reference check, T6c stopped before any ON comparison or performance gate. The additional paste8k/followup rows are reported for completeness; they do not change the stop decision. Full answers, per-turn hashes, sampling metadata, and row details are in [identity-off.result.json](evidence/t6c/identity-off.result.json), with the prompt-level hashes in [identity-off.md5](evidence/t6c/identity-off.md5).

## Parts 2 and 3 — not run

| Gate / diagnostic | Result |
|---|---|
| ON identity ×3, six prompts | NOT RUN — OFF identity stop condition |
| Launch → first token, ABAB ×3 | NOT RUN |
| First-request paste5k/paste8k TTFT, ABAB ×3 | NOT RUN |
| Follow-up turns 2–3 TTFT, ABAB ×3 | NOT RUN |
| `/usr/bin/time -l` `phys_footprint` peak median ×3 per arm | NOT RUN as a gate |
| Full-length paste5k with `SPLASH_IDLE_REPLAY` removed | NOT RUN |
| Full-length paste5k with `SPLASH_EXPERT_DEFER_AHEAD_WAIT` removed | NOT RUN |

The OFF identity server's `/usr/bin/time -l` peak footprint was 15,214,350,968 bytes; this is a single incidental observation, not a gate sample. It is preserved in [identity-off.footprint.txt](evidence/t6c/identity-off.footprint.txt) and the original runner log. No timing or footprint verdict can be assigned.

## Recommendation

The combined flags are **not established as safe to make default** by T6c: the baseline identity check failed before the ON arm, and no combined-flag timing or memory gates ran. The T6c record leaves the cause of the OFF paste5k/paste8k mismatch unresolved. ON identity, launch and first-request timing, follow-up timing, per-arm peak footprint, and both Part 3 variability variants remain unmeasured.

## Evidence

All new T6c artifacts are under [evidence/t6c/](evidence/t6c/). No old evidence was changed. No git add or commit was performed.
