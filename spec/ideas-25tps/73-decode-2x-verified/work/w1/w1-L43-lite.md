# L43 — Memory reshuffle 2 (KV/GDN state, lane state, PLE, lm_head); stance: literature

Bottom line first: **the lens cannot deliver 2x.** All four named components are already at their exact, minimal
resident form; the only literature-unlocked movable chunk is ~125 MB and buys <+0.1 tok/s (inside spread, ±0.2–1.0
per FACTS line 12). To move the needle the cache needs +GB scale (FACTS line 38: even perfect Belady alone = 19.7
tok/s), but there is no exact GB-scale donor inside the 10.7 GB cap.

Literature checked: vLLM/PagedAttention (Kwon et al. 2023), FlashAttention (Dao et al. 2022–23), speculative
sampling / q-invariance (Leviathan et al. 2023; Chen et al. 2023; SpecInfer, Miao et al. 2023), StreamingLLM/H2O
(Xiao 2023; Zhang 2023), MLA (DeepSeek-V2 2024), GQA/MQA, Gated Delta Net / Mamba mixed-precision state
(Yang 2024/25; Gu 2023), llama.cpp/EXL3 dense streaming. On-disk checks: `wt-59-t4i` (shipped tree),
`reference/omlx`.

---

### IDEA A — Speculative q-invariance unlocks the int8 drafter codebook (−125 MB → arena)

- lens / stance: L43 / literature.
- mechanism: FACTS line 56 records the 2 BF16 selector codebooks (0.254 GB) with an "int8 codebook, −125 MB
  exists, sampled exactness unproven" option. The speculative-sampling theorem (Leviathan/Chen/SpecInfer) states the
  target distribution is reproduced for ANY proposal q provided acceptance uses that same q. So quantise the codebook
  and compute q from the quantised drafter's own logits — the acceptance test `u·q < p` (FACTS line 77,
  `sampling.metal:1649-1672`) then stays exact. The freed 125 MB goes to the 4738 MiB / 2362-slot expert arena
  (FACTS line 53; README line 6). New here? the int8 flag exists but is unproven; the literature theorem supplies the
  proof, the missing gate is verifying the engine recomputes q from the quantised codebook rather than a BF16 reference.
- exact because: greedy argmax of the target p is untouched by q; sampled output is p because acceptance/residual
  resampling uses the actual q of the proposal used. Only failure mode is an implementation q mismatch — a gate,
  not an inherent loss. (Contrast: GDN bf16 state below is inherently lossy.)
- memory delta: −125 MB drafter selector codebooks, +125 MB arena; total unchanged, ≤10.7 GB. No new hardware.
- gain arithmetic: cache curve README:22 gives +14% tok/s per +2.3 GB arena → slope ≈6.1%/GB. +0.125 GB → +0.76%
  (DERIVED) ≈ +0.09 tok/s (DERIVED, 12.19×0.0076). Even generous hit-rate arithmetic (52% hit, +1.5 pt from the
  ≈12 pt/GB slope, reads 971 MB/cycle → −29 MB/cycle × 0.142 ms/MB = −4.1 ms/cycle → 164 ms/cycle → 12.5 tok/s)
  gives +0.3 tok/s (DERIVED), still inside the ±0.2–1.0 spread. **Below the gain bar.**
- dead-list check: closest = FACTS line 62 "drafter codebook int8 (−0.125 GB, sampled exactness unproven)" and 72 D03
  / SIXTY D03 "lower-bit drafter" (SIXTY_SHORTLIST:121), killed as 4-bit/lossy. What changed: this is not a bit-width
  change to the model's sampling weights — it is a proposal-only change protected by q-invariance, with an exactness
  proof path. Mechanism is not new, only the proof is.
- cheapest offline test: with `draft_reference.bin` + target top-32 probs (`FACTS` line 104-105), recompute q from an
  int8-dequantised codebook and run the residual-resampling acceptance offline; compare accepted-token distribution
  to the BF16-q reference on 3154 cycles. No model load. If the two q's match bit-for-bit, exactness is proven.
- confidence: HIGH on exactness, LOW on usefulness — the +0.1–0.3 tok/s never clears spread; recommend NOT promoting.

---

### IDEA B — Context-length-sized KV reservation returned to arena (PagedAttention-style defrag)

- lens / stance: L43 / literature.
- mechanism: PagedAttention (vLLM) eliminates KV fragmentation by allocating fixed blocks; apply to the 12 full-attention
  layers so the int8 KV reserve tracks the live context rather than the 16384 max. Donor is small: KV resident is
  0.109 GB at idle (FACTS line 58). GDN state for the other 36 layers is a fixed-size recurrent matrix (no context
  growth), so there is nothing to shrink there.
- exact because: block allocation changes only where KV bytes live, not their values — attention is unchanged.
- memory delta: ≤~0.1 GB at idle (GUESS: larger at long context, unmeasured); +same to arena; total unchanged.
- gain arithmetic: at the README:22 slope, +0.1 GB → +0.6% ≈ +0.07 tok/s (DERIVED) — far below bar.
- dead-list check: direct duplicate of README line 20 idea 16 "elastic-kv-budget — KILLED — +300 MB slots → +0.9 pt
  only" and FACTS line 62 ("nothing else large is movable", D04/D05/D06 kills). Nothing changed; the 0.9-pt result
  was measured on a LARGER donor (+300 MB) than this idea can find.
- cheapest offline test: not needed — the larger-donor live test already killed it.
- confidence: LOW — dead on arrival.

---

### Literature methods explicitly rejected for this lens (why they are not ideas)

- **GDN state → BF16** (Gated Delta Net / Mamba mixed-precision state): would halve the 0.276 GB recurrent-state
  store (FACTS line 57), BUT the shipped kernels "widen a bf16 state where they load it and round it to nearest even
  where they store it" (`wt-59-t4i/runtime/ops/GDN.hpp:41-44`; `_bf16_state` kernels at
  `runtime/ops/GDN.cpp:64-67`, `runtime/metal/kernels/decode/gdn.metal:442`). Rounding the recurrent state every step
  perturbs all subsequent hidden states → changes the sampling distribution. **Not exact.** The `--state-format bf16`
  flag exists but is unshippable under rule 4. Rejected.
- **KV reduction by eviction/compression** (StreamingLLM sinks, H2O heavy-hitters, SnapKV, KVQuant, MLA, GQA/MQA):
  all either drop tokens, change KV values/precision, or change model architecture. KV is already int8 (FACTS line 10,
  `--kv-format int8`); further loss is forbidden and P12 already changed an answer via int8 KV reuse (72 tasks:9-11).
  **Not exact / not new.** Rejected.
- **Drop lm_head residency** (Q6_K 0.53 GB, FACTS line 55) via vocab-tiled/streamed logits (llama.cpp/EXL3 style):
  exact in arithmetic but catastrophic in bytes — streaming 0.53 GB/token at the 4.84 GB/s effective rate
  (FACTS line 20) adds ≈110 ms/token (DERIVED: 0.53/4.84×1000) vs today's 81.85 ms/token. A compute-for-bytes
  trade with the wrong sign. Rejected.
- **PLE residency**: table streams from SSD with a ~24 MiB minimal row cache (FACTS line 71;
  `wt-59-t4i/runtime/model/ModelSizing.hpp:28-33`, `SparseRowStore`). Already at the floor; the only PLE lever (D30,
  72 tasks:30-33) was a speed idea and was killed on speed, not memory. No donor.
- **Lane state**: 0.276 GB lane/GDN state is fixed for 1 decode lane, which the engine already defaults to
  (`RuntimeArenas.hpp:42 decodeLaneCount→1`, per 72 tasks:26-29 D05). The arena is FIXED 4950M/2362 slots for 1/2/4
  lanes — zero reclaim. Nothing to shuffle.

No idea from this lens reaches 24.4 tok/s. The 125 MB drafter-codebook move (IDEA A) is the sole exact, literature-
unlocked reshuffle and is below the noise floor.
