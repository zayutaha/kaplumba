# Worker report: T5/T6 complete

## Results

- T5 baseline and replacement loop complete. The final battery has 40 questions, 8 in each of five areas. Final nosearch score: **0/40 correct**; all 40 validated run records are in `harness/runs/nosearch/`, and `battery/baseline.jsonl` contains `id`, `correct`, `score`, and `notes`. Replacements were verified through web sources, kept in the original areas, and recorded in `battery/replacement-history.jsonl`. The first baseline had 9 correct; 4 first-round replacements were also answered correctly and replaced a second time. The final 4 replacements all scored incorrect.
- Nonesearch means no tools offered. Before sending each prompt, the page sets `TOOLS = []`; outgoing chat request captures must omit `tools`, and no singular `/studio/tool` request may occur. Driver enforces both before saving. The audit found 40/40 valid records. Unsupported tool-shaped model output was denied locally and caused no search calls.
- T6 scorer has real argparse and `--help` exits 0. It accepts variant names, `--battery`, and `--runs-dir`. `wide` smoke scored **2/2** and `deep` smoke scored **2/2**.

## Smoke and reliability

```text
wide: multi-02 186.3s | recent-02 51.4s
deep: multi-02 209.7s | recent-02 417.8s
```

- Deep plan source was `canned-fallback` in 2/2 runs (100% fallback).
- Wide/deep issued 8 `find_urls` calls total. DuckDuckGo/search endpoint failures: 0. Tool HTTP errors: 0. Some page reads returned unusable content despite successful gateway HTTP responses: 6 wide and 4 deep, due to PDF, 403, or 429/bot-block responses.
- Nonesearch generated 89 unsupported tool-shaped attempts, including 57 `find_urls`; all were blocked locally. Real search calls: 0.

## Checks and cleanup

- `python3 spec/deep-search/harness/score.py nosearch` — 0/40.
- `python3 spec/deep-search/harness/score.py wide deep --battery spec/deep-search/battery/smoke.jsonl --runs-dir spec/deep-search/harness/runs` — 2/2 each.
- `python3 spec/deep-search/harness/score.py --help` — exit 0.
- `node --check` passed for `drive.cjs` and `run_batch.cjs`.
- Work-copy gateway on :18841 was stopped; port has no listener. Browser runs completed and closed. Live backend/gateway and deployed trees were not touched. No changes were staged or committed.
- Tasks T5 and T6 are checked in `tasks.md`. T7, T8, and coordinator T9 remain.

## T7 part A complete (2026-12-09)

- Fixed plan generation after smoke transcripts showed internal `find_urls` tool-call syntax in assistant text despite a stopped response and no available tools. The generic prompt conflicted with the late plan instruction. A short isolated prompt, no tools, low reasoning effort, 512-token limit, and required 3–6 bullet format produced **10/10 model-written plans** in stratified plan-only trials. The canned fallback remains, is tagged, and fails the trial.
- Full baselines each have 40/40 saved runs, at no more than two concurrent conversations. Scores: wide **22/40**; deep-min **30/40**. All 40 deep-min plan sources are model. Both variants had zero detected budget exits. R11 early give-up: wide **18/40**, deep-min **9/40**. Per-area citations/searches/reads/minutes and failure patterns are in `results.md`.
- Deep-min per-area correctness: school/exam 1/8, multi-hop 6/8, recent/niche 7/8, technical/docs 8/8, product comparisons 8/8. Wide: 1/8, 4/8, 5/8, 6/8, and 6/8 respectively.
- Harness reliability fixes: fire-and-forget page send allows timeout enforcement; timeouts now save partial transcripts. The first deep-min school-08 attempt lost output under the old driver; the fixed retry timed out at 15 minutes with a plan but no answer. It is recorded as timeout, not R11 early give-up.
- Added scorer support for explicit judgements on prose/set checks and R11 handling that excludes timeouts without final answers. Added tests and sabotage-verified both behaviors. Full tests pass; work-copy gateway :18841 and harness browsers are stopped. No staging or commit was done.

## T7b–T7d / part B handoff (2026-12-09)

T7b has a partial work-copy implementation, not a completed task. Part/full schema, bounded text slicing, clamp and next-step notes, full one-URL branch, 6,000-per-URL multi reads, old `whole:true` handling, PDFium worker call, hint rewrites, tool-card label, local HTTP tests, and a sabotage check have been added. Seven local tests pass under the Splash venv, including text and no-text PDF fixtures through the sandboxed worker; system Python skips that PDF test because it lacks pypdfium2. The exact 60,000-character cap fixture, per-group sabotage, embedded Studio script syntax check, and post-change transcript verification remain outstanding. No live/model gateway was started in this task.

The old-read-page `verify.py wide deep-min` output is recorded in `results.md`: wide baseline includes two extra retry/artifact files (42 verifier files vs 40 scored battery questions), 7% loop, 95% answers, 71% got-result; deep-min 0% loop, 100% answers, 78% got-result. Old judge files remain largely stock/missing. No instant runs or R15 Studio-guard tests exist yet.

T7c (fault injection, S1–S6 and hard battery), T7d (effort harness, R15 guard tests, evidence-quoted judge redo), all new-read-page baselines, and T7 part B iterations/final evaluations were not completed. No test gateway or browser was started by this partial run; port 18841 has no listener. No deployed tree was modified and nothing was staged or committed.

T7b/R13 work-copy implementation and fixture coverage are now complete: seven tests pass under the Splash venv, including a 70,000-character fixture proving the 60,000 full cap, local text/no-text PDFs through PDFium, multi-URL 6,000 cap, full-one-URL rejection, and `whole:true` compatibility. Four sabotage checks are recorded. Inline Studio scripts and Python modules syntax-check. This does not satisfy T7c/T7d, model baselines, T7 part B tuning, or full R16 evidence judging.

## T7b/T7c/T7d resumed pass (2026-12-09)

Implemented work-copy PDF text-only sandbox extraction, 32 MB PDF cap, verified TLS trust context and certificate/DNS error distinction; added local self-signed TLS fixture. Eight read-page fixture tests pass. Live public PDF harness completed 3/6: NCERT 6,221 chars / 10.76 s; arXiv 3,236 / 0.94 s; IRS 6,215 / 2.59 s. eScholarship connection did not complete within 30 seconds and was manually interrupted at ~60 seconds; >10 MB PDF not verified. Thus PDF acceptance is blocked/incomplete. The next pass must make total per-PDF timeout strict and select a reliably reachable >10 MB public PDF.

Finished prior T7b leftovers: 70,000-character fixture proves exactly 60,000 returned; per-group sabotage failures are recorded in prior notes; both inline `studio.html` scripts pass `node --check`.

Added partial T7c gateway fault injection (`--search-faults` only effective in `--test-mode` with scenario header), driver `--scenario`, S1–S6 skeleton and scorer gates. Missing: validated references and full end-to-end rules, ≥16-question qualified hard battery and all requested baseline runs. `hard.jsonl` was not fabricated from unsuitable questions. Consequently step 6 was not run; it requires that hard battery first.

Added partial T7d effort flag, effort-specific run paths and request assertion; existing Studio repeat-query/re-read suppression and budget-exit answer behavior are covered by a new source-contract test. Test passed; sabotage of repeat-query message failed at the specific assertion. `test_test_mode.py`, `test_deep_mode.mjs`, `test_deep_plan.mjs`, inline JS syntax, Python compile, and 8 read-page tests pass. No model process, gateway, or browser started; no deployed trees/live services touched; nothing staged/committed.

Outstanding blockers: finish 6-PDF acceptance, make each complete PDF attempt ≤30 seconds, build/verify hard.jsonl (≥16), verify S1–S6 references and fault behavior, run step 6 once the hard battery is valid, add/verify the no-test-mode/no-header invariance test, and finish instant/high evaluations plus R16 evidence-quoted judge files. T7b/T7c/T7d remain unchecked in tasks.md.

## Final resumed pass update (2026-12-09)

- Step 6 was run after fixing the harness init-script argument bug. `hard.jsonl` has 16 source-backed entries with query-trap rationale. `runs/nosearch@high/` contains 16 fresh high-effort runs. Audited raw requests: all 16 captured at least one chat request; all request bodies carry `reasoning_effort: high` and omit tool schemas; no singular `/studio/tool` route was reached; all no-search invariants pass. Tool-shaped model attempts were locally denied. The previous no-search baseline's matching 16 IDs are all marked incorrect. Fresh high-run outputs still need R16 quoted-evidence judges; no final accuracy number is claimed from the missing judge files.
- The corrected worker request instrumentation is important: the first batch used unpassed `effort`/`scenario` globals in `addInitScript`, which gave zero request logs. It was preserved under `runs/nosearch@high-pre-fix/`, the script now passes an options object, and the full 16 were rerun and audited.
- PDF live acceptance: NCERT, arXiv, IRS, Federal Reserve, and a 10.87 MB Canada government PDF returned text. Required eScholarship PDF timed out; one run took 60.03 seconds despite the new total-budget intent, so both the all-six text criterion and strict ≤30-second per-PDF criterion remain incomplete. `pdf_check.py` reports all six and accepts URL overrides. Code uses text-only PDFium in the sandbox, no page rendering, 32 MiB cap, `truststore` system roots then certifi fallback, and distinct certificate vs DNS messages. Local self-signed CA fixture and live NCERT extraction pass.
- Added/gated partial R12 fault rules, S1–S6 skeleton, hard battery, harness scenario/effort flags, score pass rules, and R15 contract checks. Tests described above pass and sabotage failures are recorded. Reference/behavior validation for all S1–S6, R16 quote-backed judging, wide/deep baselines and final evaluation batteries remain incomplete. These baseline/final batteries were deliberately not run because the user limited model batteries to step 6.
- Gateway and browsers are stopped; port 18841 has no listener. No deployed paths/live services touched, and no staging/commit occurred.

Remaining blockers are recorded in `tasks.md`: eScholarship/network timeout plus incomplete strict PDF wall-clock enforcement; fresh R16 judges; full S1–S6 reference/e2e validation; and wide/deep baseline/final batteries excluded by the user's step-6-only model-run instruction.
