# T7 results

## Plan-only trials

Ten plan-only trials, stratified across the five battery areas (two per area), ran against the real Studio page and isolated test gateway. **10/10 (100%) used a model-written plan**; target ≥9/10. Each plan includes question-specific facts to verify, source types, and a done condition. Median and spread of individual elapsed times: 11.8 s (9.3–14.7 s).

| Area | IDs | Model-written | Fallback |
|---|---|---:|---:|
| School/exam | school-01, school-02 | 2 | 0 |
| Multi-hop | multi-01, multi-02 | 2 | 0 |
| Recent/niche | recent-01, recent-02 | 2 | 0 |
| Technical/docs | technical-01, technical-02 | 2 | 0 |
| Product comparison | product-01, product-02 | 2 | 0 |

## Full baselines

Both full baselines are complete: **40/40 runs each**. Runs used no more than two concurrent conversations. The old 2-question smoke runs used the pre-fix page and are not counted as baseline data.

### Wide

| Area (8 questions each) | Correct | Final answer cites | Citation URL was read | Searches | Reads | Minutes | Budget exits | Early give-up | Plan source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| School/exam | 1/8 | 4/8 | 4/8 | 27 | 67 | 48.02 | 0 | 7/8 | n/a |
| Multi-hop facts | 4/8 | 6/8 | 6/8 | 25 | 43 | 44.18 | 0 | 4/8 | n/a |
| Recent/niche | 5/8 | 7/8 | 7/8 | 21 | 50 | 22.53 | 0 | 3/8 | n/a |
| Technical/docs | 6/8 | 7/8 | 7/8 | 15 | 14 | 24.30 | 0 | 2/8 | n/a |
| Product comparisons | 6/8 | 8/8 | 8/8 | 18 | 48 | 33.33 | 0 | 2/8 | n/a |
| **Total** | **22/40** | **32/40** | **32/40** | **106** | **222** | **172.36** | **0** | **18/40** | **n/a** |

### Deep-min

| Area (8 questions each) | Correct | Final answer cites | Citation URL was read | Searches | Reads | Minutes | Budget exits | Early give-up | Model-written plans |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| School/exam | 1/8 | 5/8 | 5/8 | 40 | 114 | 74.74 | 0 | 6/8 | 8/8 |
| Multi-hop facts | 6/8 | 8/8 | 5/8 | 28 | 47 | 60.53 | 0 | 2/8 | 8/8 |
| Recent/niche | 7/8 | 8/8 | 7/8 | 17 | 56 | 38.21 | 0 | 1/8 | 8/8 |
| Technical/docs | 8/8 | 8/8 | 8/8 | 19 | 32 | 31.17 | 0 | 0/8 | 8/8 |
| Product comparisons | 8/8 | 8/8 | 7/8 | 22 | 62 | 54.37 | 0 | 0/8 | 8/8 |
| **Total** | **30/40** | **37/40** | **32/40** | **126** | **311** | **259.02** | **0** | **9/40** | **40/40** |

R11 early give-up means the model returned an incorrect/incomplete final answer while enough budget remained (any wide budget, or at least 25% of either deep budget), or said it could not find/verify something after fewer than three distinct queries. Timed-out runs with no final answer are recorded as timeouts, not early give-ups. Citation relevance is the reproducible URL-equality check that a final-answer citation was among the pages read; it is not a semantic citation-quality score. Correctness is full-credit only. For prose/set references, the per-run human judgement file records the checkable facts.

The slow first wide `product-04` attempt did not save a transcript because the old driver awaited `send()` before starting its timeout. It was rerun successfully with the corrected driver (86 seconds); the table uses the successful retry. The first deep-min `school-08` attempt hit the same transcript-loss bug. The driver was fixed to save partial transcripts on timeout, then `school-08` was rerun; its saved retry took 15.2 minutes and contains a plan but no research answer. All 40 final result files are present for each variant.

## Deep-min failure patterns

Patterns may overlap. Counts below refer to the deep-min transcripts; “gives up early” is additionally reported for both baselines using R11.

| Pattern | Count | Example IDs | What the model did |
|---|---:|---|---|
| Official exam-key access / source substitution | 5 | school-02, school-03, school-04, school-06, school-07 | Usually reached the right option or number, but relied on secondary answer reproductions after failing to read the official PDF; school-02 also omitted that the question is single-correct. |
| Exercise/edition mismatch | 1 | school-01 | Answered a five-question Euclid-division exercise and redirected prime factorisation to a different exercise instead of matching the specified seven-group 2026–27 exercise. |
| Timeout before a final research answer | 1 | school-08 | Used the full 15-minute research window; saved output is still a plan/checklist, with no answers to compare to the key. It is a timeout, not counted in the R11 early-give-up total. |
| Wrong entity for a multi-hop fact | 1 | multi-07 | Answered Pluto/Tenzing Montes/New Horizons rather than the battery reference’s Ceres/Ahuna Mons/Dawn. This may also expose ambiguity in the question/reference framing; part B should make the target object’s scope explicit. |
| Incomplete correction of a false premise | 1 | multi-08 | Corrected “three countries” to five agencies, but did not state the required 15 participating nations. |
| Confused fastest model with logged-in default | 1 | recent-01 | Named GPT-5, mini, and nano, but elevated the fastest API variant / ChatGPT Auto path instead of identifying GPT-5 as the logged-in default. |
| **Gives up early (R11)** | **wide 18/40; deep-min 9/40** | **wide:** multi-01, multi-04, multi-07, multi-08, product-06, product-07, recent-01, recent-05, recent-08, school-01, school-02, school-03, school-04, school-06, school-07, school-08, technical-04, technical-08. **deep-min:** multi-07, multi-08, recent-01, school-01, school-02, school-03, school-04, school-06, school-07. | Returned an incorrect or incomplete answer while the run still had the R11 budget threshold remaining. This includes source-mismatch answers; it does not mean the model literally said “I give up.” |

## Part A step 3–4 completion: old `read_page` verifier snapshot

The part A runs above are **old read_page** (the previous `whole:true` interface) and remain the comparison baseline. I ran the required independent transcript check before changing read-page behavior:

```text
python3 spec/deep-search/harness/verify.py wide deep-min

deep-min · high: 40 runs, answered 100%, got-result 78%, loops 0%,
  duplicate-query runs 5%, cites-unread 15%, median searches 3,
  median reads 5, median 6.4 min, max 15.2 min, stock/missing judges 28
wide · high: 42 files, answered 95%, got-result 71%, loops 7%,
  duplicate-query runs 5%, cites-unread 5%, median searches 1.5,
  median reads 4, median 2.5 min, max 15.3 min, stock/missing judges 26
```

The 42 wide files include two non-battery/retry artifacts; the 40-question scored baseline remains 40/40. Detected wide failures: `multi-08` (18 repeated queries; max churn 10), `recent-08` (no final answer), and `technical-04` (no final answer and churn 4). The run-level list also flags `product-07` and `technical-01` for unread citations. Deep-min had no loop by the verifier, but 6 runs cited unread pages (`multi-05`, `multi-07`, `multi-08`, `recent-06`, `school-01`, `technical-04`). Both sets have stock or missing per-item evidence judgements (26 wide, 28 deep-min); R16 judge redo is still outstanding. This snapshot is not an instant baseline and must not be compared as if it were one.

## R13 implementation check

Local fixture command: `python3 -m unittest spec.deep-search.tests.test_read_page` → 4 tests passed. The fixture only makes `127.0.0.1` public inside the test instance; production URL safety remains enabled. Sabotage changed `PAGE_LIMIT` to 5,000: the targeted test failed with an assertion showing `[chars 0–5000 of 7004 ...]` instead of the expected 6,000 boundary; source restored and tests passed. This is partial R13 evidence only: PDF text/no-text fixtures, gateway-level full-one-URL rule, multi-URL cap, and `whole:true` behavior have not yet been tested.

R13 implementation fixture results: `~/.kaplumba/splash-runtime/.venv/bin/python -m unittest spec.deep-search.tests.test_read_page` → 7/7 passed. Coverage includes local HTML/text fixture slicing, explicit offsets, clamp, past-end, multi-URL cap, schema, full-mode single-URL rule, `whole:true` compatibility, and local text/no-text PDF extraction through the PDFium worker. System Python reports 6 passed / 1 skipped because pypdfium2 is only present in the Splash venv. These are implementation fixtures, not search-model runs; the new-read-page model baselines remain outstanding.

R13 sabotage evidence in `implementation_notes.md`: cap sabotage failed at the 5,000 boundary, full-one-URL error sabotage failed its expected-message assertion, no-text-PDF sentinel sabotage failed the expected no-text assertion, and advertising `whole` again failed the schema assertion. All sabotages were restored. Inline `studio.html` syntax: two non-empty scripts passed `node --check`.

Full-mode limit boundary: local 70,000-character fixture returned `[chars 0–60000 of 70000]` and `start=60000` next-part guidance. R13 work-copy fixture suite remains 7/7 under the Splash venv.

## T7 resumed work (2026-12-09): partial R13/R12/R14/R15

### PDF and TLS check

`harness/pdf_check.py` was run against six real URLs. Five returned text:

| PDF | Text chars | Seconds | Result |
|---|---:|---:|---|
| NCERT `jemh101.pdf` | 6,221 | 4.37 | pass |
| arXiv `1706.03762` | 3,236 | 0.78 | pass |
| IRS `fw4.pdf` | 6,215 | 2.18 | pass |
| Federal Reserve Monetary Policy Report | 5,342 | 1.69 | pass |
| Canada `Z1-1911-3-2-eng.pdf` (10.87 MB per catalogue) | 980 | 1.87 | pass |
| eScholarship `qt0cj684r8.pdf` | — | timed out (60.03 observed) | fail / external access or worker timeout unresolved |

The PDF text path now uses the sandboxed PDFium worker without rendering, downloads at most 32 MiB, and has a 30-second budget intended to cover download plus extraction. The required eScholarship URL still exceeded that observed wall time in the acceptance harness. R13 acceptance therefore remains incomplete. TLS uses `truststore` first with certifi fallback and never disables verification; a local self-signed fixture is rejected with a certificate-specific message. The live NCERT fetch returned text.

### Hard no-search run (step 6)

The hard battery contains 16 source-backed questions with an `why_obvious_query_fails` note. The high-effort no-search run completed 16/16 through the work-copy test gateway with concurrency capped at two. An audit of every raw run confirms: chat request bodies were captured, each used `reasoning_effort: high`, every body omitted `tools`, no singular `/studio/tool` endpoint was called, and the no-search invariant was saved. Model-emitted tool-shaped attempts were denied locally and did not call the gateway tool route. The pre-existing no-search baseline has 0/16 correct for these same question IDs. The fresh high-effort transcript has not received the R16 quoted-evidence judge pass; it must not be treated as a final independent correctness judgement.

### Code and tests

The test gateway has scenario-keyed `--search-faults` rules gated by `--test-mode` and `X-Studio-Test-Scenario`; the browser harness supports `--scenario` and `--effort instant|high`, stores effort-specific runs, and asserts captured request effort. S1–S6 data and scorer gates are present, but reference review and full deterministic scenario tests remain outstanding. The Studio repeat-query/re-read guard and budget-exit answer instruction have source-contract tests. Validation: read-page fixtures 8/8, gateway tests 5/5, effort guard test, deep-mode and deep-plan tests, JS syntax, and Python compilation passed. Sabotage of the gateway injected-fault marker failed its expected assertion; sabotage of the repeat-query marker failed its expected assertion. Earlier T7b notes record the exact 60,000 cap and per-group sabotage checks.
