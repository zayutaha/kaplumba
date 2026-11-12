# splash-drafter-data-200k — collection evidence

## Result
| metric | value |
|---|---|
| train decode tokens | **200,398** (target 200,000) |
| prompts run | 210 of 540 prepared (run stopped at token target; 43 multi-turn) |
| held-out | 60 prompts in `prompts_heldout10.jsonl`, NOT run (never trained on) |
| dump size on disk | 5.8 GB (`data200k/dump`) |
| verify_dump.py (full) | ALL SANITY CHECKS PASSED; median acceptance 2.40 tok/cycle (1.80..3.80); avg TTFT 13.46 s |
| verify_dump.py (smoke, 5 prompts) | ALL SANITY CHECKS PASSED |
| wall time (full run) | 21:46:42 → 02:57:21 ≈ 5 h 10 min (sum of prompt wall time 18,600 s) |
| token-weighted decode speed | 13.40 tok/s (recommended sampling) |
| disk free | 41 GB before → 35 GB after; abort gate was < 10 GB |

## Setup
- Runner: `evidence/run200k.sh` (smoke → gate on verify → full run), `evidence/collect200k.py` = pilot `collect.py` with two changes:
  - `SPLASH_DRAFT_DUMP_LIMIT_BYTES` 1.5e9 → 8e9 (pilot limit would have capped the dump at ~58k tokens; the dump code stops silently at the limit, see `DraftDump.cpp:565`).
  - Env aligned to splash-chat `ENGINE_ENV`: `SPLASH_EXPERT_READ_AHEAD` bounded:4 → baseline; `SPLASH_VERIFY_SEQUENTIAL_SAMPLED` → `SPLASH_VERIFY_ADAPTIVE_SAMPLED`; added `SPLASH_LOOKAHEAD_PARTIAL=1`, `SPLASH_LOOKAHEAD_REUSE_DOWN=1`.
- Binary: `~/.kaplumba/bin/cand-dump/splash-engine` (pilot). `~/.kaplumba/bin/stack/splash` has no `SPLASH_DRAFT_DUMP` strings, so the dump flags require the pilot binary (R2 exception).
- `--max-tokens 1024`, recommended sampling (temp 0.7, top_p 0.8, top_k 20, presence 1.5), nothink template.
- Outputs under `~/.kaplumba/scratch/draft-ft/data200k/` (dump, done_prompts.jsonl, server.log, full_run.log).
- Engine lock: the run waited ~1h50m for a live splash-chat session to release `/private/tmp/claude-501/kaplumba-disk.lock`.

## Deviations from spec
- R1 asks for ≥500 prompts actually run; only 210 ran because the 200k token budget was reached first. The 540-prompt pool is prepared and unused beyond token budget.
- Held-out is 60 prompts (10% of the 600 sample) in a new file. The pre-existing `prompts/heldout.jsonl` (200) is disjoint from train.jsonl (checked: 0 overlap) and untouched.
- R2 binary exception applies (see above).

## Not done
- Training (phase 2, separate spec).
