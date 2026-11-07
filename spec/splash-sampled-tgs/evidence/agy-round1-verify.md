# agy round 1 verification: ideas 3.4 (draft temperature) and 3.5 (verify row cap)

Source review: ~/.kaplumba/scratch/research/agy/ideas-gemini-focus.md sections 3.4, 3.5.
Tree checked: ~/.kaplumba/dev/wt-packed/runtime (no code edited).

## Idea A (draft temperature sharpening, review 3.4): MOOT, no knob

- Match sampler is applied to the draft when SPLASH_DRAFT_MATCH_SAMPLER=1 (parsed at ops/DraftSelector.cpp:26-32, read once).
- With it on, a sampling lane's draft gets the same min_p, top_k and top_p as the target: ops/DraftSelector.cpp:84-91 (filter_mask, top_k, top_p, min_p from the same SamplingPolicy).
- Draft filter kernel: metal/kernels/decode/sampling.metal:1441-1500 (min_p, then top_k, then top_p; mirrors the target order per the comment at :1447). q is the normalized post-filter weight vector (:1490-1500) and the draw uses exactly that q (:1497-1506). So the acceptance-ratio q equals the proposal distribution: exactness holds.
- Draft temperature is the request temperature, identical to the target's: ops/DraftSelector.cpp:83 (`params.temperature[lane] = policies[lane].temperature`). The review cited DraftSelector.cpp:52, which is the constructor; the temperature line is :83.
- Draft temperature knob: none. grep of the runtime for DRAFT_TEMP / draft temperature finds no env var. Only SPLASH_DRAFT_MATCH_SAMPLER and SPLASH_DRAFT_MATCH_PENALTIES exist (DraftSelector.cpp:28, :36).
- Verdict: the mismatch the review describes does not exist with the shipping flag. No arms were run; the review said to add temperature arms only if a knob exists.

## Idea B (SPLASH_VERIFY_SAMPLED_MAX_ROWS 4 -> 6/8, review 3.5): knob exists, default 4

- Default: model/VerifyBudget.hpp:77 `kSampledMaxRows = 4`; parser at model/VerifyBudget.cpp:115-124 accepts 1..8 (kBlockRows = SPLASH_DRAFT_QUERY_ROWS = 8, metal/abi/ExecutionGeometry.h:5), else falls back to 4.
- Knob read: model/VerifyBudget.cpp:101. Applied to sampled lanes at model/Runtime.cpp:2618.
- Sequential rule: active only with SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1 (model/VerifyBudget.cpp:99-100; Runtime.cpp:2583).
- Stopping-time property: proposal i is verified only if the running survival product through i (from confidence[0..i]) is at or above threshold. metal/kernels/decode/sampling.metal:1523-1535 and model/VerifyBudget.hpp:126-132 both read only confidence up to i. That holds at any cap, so raising the cap does not add a later-proposal dependence.
- Exactness caveat, unchanged by the cap and not resolved here: ~/.kaplumba/scratch/research/audit-sequential-rule.md says the rule is exact as written, but "solely timing" is NOT established. Target numerics may depend on verify width (channel iii), and host double vs kernel float can disagree at threshold boundaries (channel ii). Hashes differ across widths by design, so they are not evidence either way. Raising the cap to 6 or 8 makes more widths reachable, so the caveat matters more, but it already applies at 4.

## A/B (env-only, shipping config, samp_run.sh, interleaved x3)

Config: _BIN=~/.kaplumba/bin/best/splash-engine; SPLASH_DRAFT_MATCH_SAMPLER=1 SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1 SPLASH_KEEP_LANE=1 SPLASH_IDLE_REPLAY=1 SPLASH_EXPERT_READ_AHEAD=bounded:4; sampling preset nothink (T 0.7, top_p 0.8, top_k 20); 1024 output tokens.
Driver: /tmp/agy-r1/driver.sh, log /tmp/agy-r1/log.txt. Run dirs: ~/.kaplumba/scratch/bogus0/agy{1,2,3}-m{4,6,8}.

| arm | run1 | run2 | run3 | median tok/s | min | max | tok/cycle (runs) |
|---|---|---|---|---|---|---|---|
| rows 4 (default) | 14.0 | 14.0 | 14.4 | 14.0 | 14.0 | 14.4 | 2.2, 2.2, 2.2 |
| rows 6 | 14.2 | 13.6 | 14.4 | 14.2 | 13.6 | 14.4 | 2.3, 2.2, 2.3 |
| rows 8 | 14.0 | 13.4 | 13.6 | 13.6 | 13.4 | 14.0 | 2.3, 2.3, 2.3 |

Spread is about 0.8 tok/s in every arm, so the medians (14.0, 14.2, 13.6) are within noise of each other. No arm is a measured win. tok/cycle rises by about 0.1 at 6 and 8 rows.

Contamination and swap:
- agy1-m4 first attempt failed (port 18811 held by an orphan server, "Address already in use"; no tokens). Rerun 06:56:31 is valid.
- The orphan was killed by the coordinator. Post-run scan: 0 "Address already in use" lines in all nine valid runs.
- make/clang pre-checks: clean for all nine valid runs.
- Swap used before each run: 2.60 to 2.76 GB of 3 GB total. Swap was not the bottleneck.

## Bottom line
- A: moot with the shipping flag. Shared filter and temperature; no draft-temperature knob, so no arms.
- B: knob exists (VerifyBudget.cpp:101), default 4 (VerifyBudget.hpp:77). Tok/s is flat within noise at 6 or 8 rows. tok/cycle rises about 0.1. Exactness at higher caps still rests on the audit's open timing/width caveat.
