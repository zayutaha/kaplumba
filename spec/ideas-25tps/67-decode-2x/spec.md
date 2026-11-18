# 67 Decode 2x (DRAFT: discussion phase)
Goal: a spec that doubles sampled decode tok/s (15.2 → ~30) exactly. The user directed (2026-11-18) that the
coordinator discusses with Codex gpt-6.2-astra (low reasoning, READ-ONLY, extremely low quota: no implementation)
until a strong spec exists. Then the coordinator writes plan/tasks and agy implements.
Rules: greedy/bitwise identical, sampling distribution unchanged, no quantisation change, no expert skipping, decode
memory not higher, no new hardware, C++/ObjC++/Metal only.
Discussion log: discussion/. The baseline ledger is in discussion/00-fable-decode-answer.md.

User constraints (2026-11-18, after Codex round 1):
- No extra drafts: no drafter retraining, no extra draft passes or candidate trees.
- No bets on a faster disk: no read-size/layout tricks that assume more SSD throughput.
Remaining levers: hiding reads behind compute, better prefetch/prediction (which experts to read early), more cache
hits from the same memory, host/GPU overhead.

## Discussion verdict after Codex rounds 1-4 (2026-11-18)
- 2x is NOT reachable under the user's constraints (no draft changes, no disk-speed/layout bets).
  - Yield is fixed at ~1.88 tokens/cycle, so 2x needs a 61.7 ms cycle.
  - Useful SSD traffic is ~177 MB/token. At 4.53 GB/s with perfect overlap, the floor is 73.5 ms (25.6 tok/s).
- Prediction/prefetch is exhausted: specs 05/09/11/14/36/38/39/46 were all flat or negative live.
- Cache replacement: live LRFU is ~80.5% hits vs Belady 87-88% at the same slots. An oracle would save ~26 ms/cycle of
  service, but no realisable policy came close: Hawkeye +0.5 pt; perfect 1-cycle foresight scores 80.9%, 8-cycle 84.2%.
- Defensible: ~+5% stretch, from cold-expert compute released per arrival (≤8 ms) plus longest-piece-first (0-1 ms).
  Replacement alone is ≤1%.
- Status: PAUSED pending the user's decision (accept a small target, or relax a constraint).
