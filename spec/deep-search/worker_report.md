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
