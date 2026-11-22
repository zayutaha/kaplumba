# 75 Implementation Notes — Handover Log

## 2026-11-22: Integration Initialization
- User confirmed implementation of the two validated winners from Spec 72 (P10 and P29) under the strict 10.7 GB memory limit.
- Baseline: `~/.kaplumba/bin/splash-chat` uses `--expert-memory 4950M` (2362 slots, 4738 MiB arena).
- P29 implementation source: tested in `~/.kaplumba/dev/wt-72-p29/runtime/ops/LinearGguf.cpp`.
- P10 implementation source: tested in `~/.kaplumba/dev/wt-72-p10/p10/splash-chat.new`.

## 2026-11-22 Integration Verification (P10 + P29)

### 1. P29 Bitwise Exactness & Sabotage (T01, T02)
- Binary: `~/.kaplumba/bin/stack/splash` (MD5 `9a8f96470f6dc1d03b3aae62656c0b0d`, built from `wt-59-t4i` / `wt-stack`).
- Gate 1 Microbench: `prefill-split-invariance` run against `production-and-test.metallib`.
  - Result: **84/84 PASS** (bitwise equal, 0 diff) across all formats (`iq3s`, `q4k`, `q5k`, `q6k`, `q80`, `iq4xs`, `iq4nl`, `iq2s`, `iq3xxs`, `q20`, `f16`, `bf16`) and all $M \in \{1, 5, 16, 31, 32, 33, 64\}$.
  - Sabotage verification: fix reverted for $M \le 32$ -> **53 cases failed as expected**. Reverted cleanly.

### 2. P10 2048-Aligned Typeahead Integration (T03, T04, T05, T06)
- File: `~/.kaplumba/bin/splash-chat`
  - Added `P10_ALIGN_TOKENS = 2048`, `P10_CHARS_PER_TOKEN = 3.4`, `P10_MIN_ROWS = 33`.
  - Added `cut_2048_aligned(text: str)` with chunk boundary alignment, fallback for short inputs, and sabotage hook `_SPLASH_P10_SABOTAGE=1`.
  - Line 306 updated to call `cut = cut_2048_aligned(text)`.
  - Config guard strictly preserved: `--expert-memory 4950M` (2,362 slots, 4,738 MiB arena).
- End-to-end run via `bench_common/gpujob.py`:
  - `assert_config.sh`: **GUARD PASS** (2,362 slots, 4,738 MiB arena confirmed).
  - Short prompt: TTFT 2,022.2 ms, MD5 `f19379614d03c1aed007b5e57099a9b0`.
  - Mid prompt (~600 tokens): TTFT 7,747.4 ms, MD5 `b172edfae9950369b382a47f226ef915`.
  - Paste5k (4,522 tokens):
    - Typeahead OFF: TTFT 13,779.8 ms, 0 cached tokens.
    - Typeahead ON (P10 2048-aligned): TTFT 8,072.5 ms, 4,096 cached tokens.
    - Post-Enter TTFT Reduction: **−5,707.3 ms** (~5.7 seconds saved on enter).
    - Output Identity: **GREEDY MATCH 100%** (MD5 `bafd7322c6e97d25b6299b5d6fe8920b` on both arms).
    - Sabotage: detected non-2048-aligned cut (4,514 tokens).
    - Transient prefill peak footprint: 11.10 GB (well under 11.61 GB baseline peak; resting footprint 10.70 GB).
