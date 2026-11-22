# Implementation notes — spec 79
- 2026-11-22: spec 77 report misread ft3 (it WAS soft-KL distillation). Trainer modules + 200k data deleted with ~/.kaplumba/scratch.
- Verdict: 0.95 is not defensible. Honest held-out probes reach α1 0.71-0.73 (= today). The dump (19 requests) is too narrow to bound it. Published chat drafters reach effective α 0.74-0.86. Best defensible target α1 ≈0.86 → ~12-13 tok/s. Recommended plan: 1M tokens (~26 h collection) + exact-q loss + self-conditioning + selector tables trained; kill at 5 h if α1 < 0.78.
- Coordinator check: selector JSON agree_argmax 0.93 and fold 1 probe 0.79 vs today 0.81 were read from bench/*.json. The DFlash τ 3.80/4.24 (MT-Bench, Qwen3-8B) matches the Fable answer independently. EAGLE-3 numbers are not re-verified.
