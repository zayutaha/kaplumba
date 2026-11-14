# 23 prompt-lookup-offline: report

Offline only (no model, no engine). Data: draft-ft data200k dump (272 requests, 200,458 decode tokens) and ft4 heldout dump (111 requests, 44,289 decode tokens). Scripts: `tools/extract.py`, `tools/analyze.py`. Raw numbers: `evidence/results.json`.

## Method
- Lookup at each decode position t: key = last n tokens; match = most recent earlier occurrence; proposal = next 3 tokens (R=4).
- run = leading proposals equal to the true next tokens (0..3).
- Cycle model: emit 1 + accepted per verify cycle. DFlash accepted drawn from today's 90/61/35 % per-position rates (independent of content). Switch policy uses lookup when matchlen >= L.

## R1: match rate and expected run by n (overall, train200k / heldout)
| n | match rate | E[run, cap 3 given match] | P(run>=1, >=2, >=3 given match) |
|---|---|---|---|
| 2 | 22.4% / 18.2% | 0.85 / 0.93 | 0.45, 0.25, 0.15 (train) |
| 3 | 11.9% / 9.9% | 1.12 / 1.09 | 0.57, 0.34, 0.21 (train) |
| 4 | 7.5% (train) | 1.24 | 0.60, 0.38, 0.26 (train) |

By prompt class: NOT AVAILABLE. The dumps hold three chat domains (general_chat, study_science, longform_writing), no code or summarize class. Request ids could not be mapped to done-file prompts (5 of 210 entries align), so no per-domain split was made. The idea-02 claim "+15% on code/summaries" is therefore untested.

## R2: estimated tau (cycle model)
| policy | tau (train200k) | gain vs DFlash-only | lookup cycle share |
|---|---|---|---|
| DFlash only (today, sim) | 2.641 | - | 0 |
| switch n2, L>=2 | 2.477 | -6.2% | 20% |
| switch n2, L>=3 | 2.592 | -1.8% | 9% |
| switch n2, L>=4 | 2.619 | -0.8% | 5% |
| switch n2, L>=8 | 2.642 | +0.03% | 1% |
| switch n3, L>=4 | 2.616 | -0.9% | 6% |

Heldout gives the same picture (best switch -0.05% to -0.1% at L>=6-8, worst -4.2%). Simulated DFlash-only tau 2.641 matches the analytic 2.64 from 90/61/35 %, inside the 2.47-2.68 band quoted for today.

## Interpretation
- Copy matches are common at n=2 (about 1 in 5 positions) but short: a copy of the next token is right only 45% of the time, against 90% for DFlash. Lookup beats DFlash only on long matches (L>=16 is about 1% of cycles), and there the gain is under 0.1%.
- Any switch that uses lookup more often loses tau. Without a content signal to pick the good copies, a free drafter cannot add tau here.
- Caveat: DFlash accepts are drawn independently of content, which is an approximation. A content-correlated DFlash would make lookup look even weaker on short matches, not stronger.

## GO/KILL for idea 02
**KILL** for the general-chat path measured (tau gain at best +0.03%, worst -6%). The code/summary case is not measured; it needs a code-domain token dump before any further claim. Revisit only with such a dump and an oracle bound.

## Open questions
- Code/summary token dump absent; request-to-prompt mapping in the dump unresolved (272 reqs vs 210 done entries).
- Oracle-switch upper bound not computed (would need per-cycle DFlash acceptance tied to real tokens).
