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
