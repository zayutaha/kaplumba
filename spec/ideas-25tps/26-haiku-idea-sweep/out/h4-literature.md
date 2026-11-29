# h4-literature: SSD/offload MoE + speculative decoding (2025-2026)

Scope: papers and repos found by web search, abstracts fetched and checked. Full texts were NOT read,
so every paper number below is "as claimed in abstract". Engine paths are from
`~/.kaplumba/dev/wt-chat` (read, not run). No model loaded, no builds.

## Papers surveyed (abstract-level)
- SP-MoE, arXiv 2510.10302: speculative expert prefetch during the draft stage, cutoff-layer limit on
  prefetch depth, async prefetch threads. Claims 1.07-3.5x TPOT. Storage tier not stated (abstract
  mentions CPU-GPU link). Overlaps our lookahead; see idea 3.
- DraftExpert, arXiv 2607.24434: per-layer draft expert trained by distillation, fixed-footprint draft
  path (shared + top-1 + draft expert), confidence-based expansion truncation. Claims 1.45x, 84-87%
  acceptance, 86-88% prefetch hit. Motivation text: "verifying a multi-token block activates the union
  of target experts". Needs extra resident weights; see idea 2 and rejections.
- MoE-SpAc, arXiv 2603.09983: uses speculative draft lookahead as a demand signal for expert
  prefetch/eviction ("Speculative Utility Estimator"). Claims +42% TPS over an SD baseline. Admission
  rule and tier not in abstract. See idea 1.
- FlashMoE, arXiv 2601.17063: SSD-offloaded experts, ML-based cache policy blending recency and
  frequency. Claims up to 51% better hit rate than LRU/LFU. Not verified; our measured LFU/hot-pin
  were no better than LRU (README row 17), so treat with suspicion.
- MoE-SpeQ, arXiv 2511.14102: quantized draft model predicts future experts, adaptive draft-length
  governor. Host DRAM, not SSD. Claims 2.34x (a secondary review says up to 3.3-4.8x; conflicting).
- SpecMoEOff, arXiv 2508.21706: claims >80% reduction in expert transfer cost; abstract only.

## Idea 1 (rank 1): draft-lookahead utility for ARC admission and eviction
Mechanism: today the expert cache decides keep/evict from access history (ARC). The drafter already
produces routing for the 7 draft positions before verify (block R=4 verify, drafter 7 positions).
Use the drafted-position expert set as a future-demand score when admitting into and evicting from
the 93 slots/layer. This is MoE-SpAc's core idea applied to our ARC policy. It is closer to Belady
(clairvoyant, 87.6%) than any history policy, because it uses information about the next cycle.
- Evidence: cache sim LRU 75%, Belady 87.6% (README row 17, 9857317c); live hit ~82% (brief).
  Slot layout: ~100 MB per slot/layer (brief). Read-path code: `runtime/model/ExpertStore.cpp:250-259`
  (read-ahead, kAheadReaders=8).
- Why not dead: dead list covers LFU, hot-pin, layer-aware (all history-based, all <= LRU).
  Token-table prefetch (11) and shadow routing (05) were PREFETCH, not admission. Here the signal
  reduces demand bytes directly (a hit is a read not made), which prefetch cannot do on a saturated
  disk. Risk: the drafted routing of positions 3-7 is weak (acceptance 35% at pos 3), so the signal
  may be noisy.
- Estimate (speculative): every +1 pt hit cuts demand reads ~1.5% (109 MB demand/draft token, 366
  MB/cycle total). Closing 25% of the LRU-to-Belady gap (+3 pt) -> ~+4-5% tg/s (cache-size curve:
  +2.3 GB gives +14% for +6 pt, so the scale is comparable). Memory: zero increase (same slots,
  different victim choice). Exact: yes (policy only changes which bytes are read, not math).
- Cheapest offline test: log the drafter's predicted expert set per cycle (already computed; add a
  trace line, no model change), then replay existing hit traces in the simulator with
  admission=`draft-set in next block`, eviction=`ARC order` as tie-break. Pass gate: >= +3 pt hit
  over LRU on the same traces, interleaved with the simulator baseline. Requires the drafter routing
  trace; if not logged, that is the first (cheap) task.

## Idea 2 (rank 2): confidence-truncated verify block (union shrinkage)
Mechanism (DraftExpert motivation): verify reads the union of experts over all R=4 rows
(`runtime/model/ExpertBlockPolicy.hpp:20-24`: required slots = expertsPerToken x targetVerifyRows,
capped at experts). When the drafter is unsure at position 3-4 (acceptance 35%), verify a block of
2-3 rows instead of 4, so fewer distinct experts are read on those cycles.
- Evidence: verify rows are fixed by `runtime/model/QwenTarget.cpp:24` (kVerifyRows =
  ExecutionLimits::targetVerifyRows) and `QwenTarget.cpp:110,207`. Dead list item 13 says reads are
  shared per layer, so early-abort saved <= 2% (README row 13; 968fd0e9). Truncation differs: it
  shrinks the block BEFORE reads, not after, but the same sharing caveat applies.
- Why not dead: not the same as wavefront early-abort (abort after reads start) or margin-aware
  prefetch (adds reads). This removes rows up front, decided by drafter confidence.
- Estimate (speculative): if 30% of cycles drop 4->2 rows and union reads fall 15% on those cycles,
  saves ~4.5% of expert bytes -> ~+2-3% tg/s. tau loss from shorter blocks must be netted: at
  acceptance 90/61/35% a shorter block loses ~0.35 committed token on those cycles (tau 2.5-2.7, so
  about -5% per cycle when truncated). Net is likely near zero, so this is probably a wash.
- Exactness risk: verify with a different row count changes kernel shape. Greedy identity must be
  re-tested; sampled exactness is preserved only if rows are independent. Flag, do not assume.
- Cheapest offline test: from routing traces, compute union size for R=4 vs R=2/3 per cycle, and
  tau-weighted net. Abandon if net < +1% in sim. No model load needed.

## Idea 3 (rank 3, overlap): draft-stage expert prefetch with cutoff-layer depth (SP-MoE)
Mechanism: during drafting, prefetch the experts the verify will need, limited per layer by a
latency model. Our engine already prefetches one layer ahead from partial sums ("reuse-down",
brief) and runs a bounded read-ahead pool (ExpertStore.cpp:250-259).
- Overlap: deeper lookahead chains (dead), token-table prefetch (dead), shadow routing (dead,
  79-88% agreement), margin-aware over-prefetch (dead, +20% bytes, 0 tg/s). SP-MoE's novelty is
  the cutoff-layer policy; that is a depth limit, and our measurements already say depth > 1 is
  slower. Expected gain ~0. Included only so no one re-reads it as new.

## Idea 4 (rank 4, weak): adaptive draft length from an I/O roofline (MoE-SpeQ)
Mechanism: choose the draft length per cycle from a roofline model of compute vs I/O.
- Evidence: drafting runs inside the GPU window (README row 12, 5f59ff2), and our cycle is
  SSD-bound (read wait 50 of 100 ms). A shorter draft does not reduce SSD bytes unless the verify
  block also shrinks, which is idea 2 again. Verdict: merge into idea 2; no separate gain.

## Rejected from literature (do not re-propose)
- Per-layer trained draft expert resident on GPU (DraftExpert): adds resident weight, violates
  "memory must decrease" (memory-must-decrease.md) and is the self-draft family (README row 04,
  KILLED: 12-21% routes missing). Also consumes cache slots: +2.3 GB cache is worth +14%, so giving
  it up is a net loss.
- Quantized draft model for expert prediction (MoE-SpeQ): a second model copy, same memory problem;
  and quantization of the drafter is the "drafter fine-tune" family.
- Learned ML cache policy (FlashMoE): not dead in the list by name, but its +51% claim conflicts
  with our measured policy results. Only worth a test if idea 1's offline sim shows a gap.

## Summary for coordinator
Best idea: 1 (draft-lookahead admission). Offline, zero memory, exact by construction, needs one
new trace line in the drafter. Most promising not-yet-measured angle in this literature sweep.
No edits made outside this file. No tasks.md tick (coordinator merges).
