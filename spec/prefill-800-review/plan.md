# A defensible route toward cold 800 tok/s

Status: planning only, 2026-11-17. No engine edits, builds, model runs, deployment, or fresh performance measurements. Independent Luna reviews are recorded in `budget/report.md` and `design/report.md` (completed).

## Decision

Pursue **more useful CPU work at each existing step, followed by less padded expert work**. Do not start another broad GPU kernel-tuning campaign. First establish whether these changes can close a quantified budget; current evidence does not establish a route to 800 tok/s under the confirmed constraints.

The target is 4,788 input tokens / 800 = **5.985 seconds**, versus the frozen integrated build's approximately 11.8 seconds. This is cold, cached_tokens=0, same prompt/model/tokenizer, same Mac, identical answers, no increased peak footprint or slower follow-ups. The cited handover concerns the Splash Qwen/MoE engine, not the separate Rust/Gemma engine described by standing repository instructions.

## What the evidence actually supports

| Item | Evidence | Implication |
|---|---|---|
| Integrated baseline | Spec 58 `implementation_notes.md` and `agy_manager.md`; accepted engine `681fb7b` | 11.8 s is an observed reference point, not an invariant across thermal conditions. |
| CPU split of GDN qkv | `implementation_notes.md:1136-1168`; separate engine `8619e52` | Combined projection was 15–18% faster; whole-prompt paired median improvement 0.20 s on another base, only 3/5 paste5k pairs faster. Must re-gate integration; do not automatically subtract 0.20 from 11.8. |
| CPU performance | `implementation_notes.md:912-924,1138-1143` | 3.4 TFLOPS is a synthetic arithmetic result; best larger CPU pipeline is 2.40 alone; narrow concurrent production-like split is 1.31–1.44. These are different workloads. |
| Dense GPU math | `implementation_notes.md:51-64,647-654` | Already near measured throughput ceiling. Another tile tune cannot plausibly remove seconds from dense math. |
| Merged expert tiling | `implementation_notes.md:864-882`, `evidence/t9/padding_sim.csv` | Roughly 0.47 s is a simulation estimate, not measured savings. CSV averages 20 routing draws; chunk shapes differ from some current runs. Recalculate from actual routes after accepted tail optimization. |
| Whole-prompt chunk merging | Spec 58 T10 verdict | Changes answers; preserve chunk boundaries and cache rounding. Merge only compatible expert work. |
| Native expert layout | `agy_manager.md:20` and T18 notes | Failed real-model identity and discarded cached experts at phase switches. This implementation is rejected; the underlying idea is not a mathematical impossibility. |
| Existing proof gaps | Spec 58 `tasks.md` T7/T11/T16 | T7 sabotage did not change paste5k hash; T11 microbench gate open; T16 small positive footprint delta unresolved at coarse precision. Do not describe the frozen baseline as universally proven exact or memory-neutral. |

## Repair the target budget before implementation

The old Amendment 8 budget is internally insufficient: **57 / 11 + 1.5 = 6.682 s**, before host overhead. It does not yield six seconds.

Let W be useful matrix work in TFLOP, G and C sustained concurrent GPU/CPU rates, H pre-compute host time, and N exclusive non-matrix GPU time. Two useful diagnostic models are:

- Phase-serial, ideal balanced sharing at each step: `T >= H + N + W/(G+C)`.
- Even more optimistic resource accounting, allowing CPU work throughout the GPU's other work: `T >= H + (W+G*N)/(G+C)`.

The second comes from `W <= G*(T-H-N) + C*(T-H)`. It ignores dependencies, conversions, synchronization and shape imbalance. It is a necessary capacity condition under its assumptions, not an implementation or proof of attainability. N must be exclusive occupancy time: overlapping/underfilled operations require a more detailed schedule, not blind addition. Both models are scenario tools, not universal hardware impossibility proofs.

For illustration only, use the old **unverified reduced-work estimate** W=54.24, G=7.7, favorable N=1.5 and H=0.15:

| Assumed useful CPU rate | Phase-serial ideal | Perfect CPU-overlap ideal |
|---|---:|---:|
| 1.4 TFLOPS | 7.610 s / 629 tok/s | 7.380 s / 649 tok/s |
| 2.4 TFLOPS | 7.020 s / 682 tok/s | 6.664 s / 719 tok/s |
| 3.4 TFLOPS | 6.536 s / 733 tok/s | 6.077 s / 788 tok/s |

**These are optimistic scenario ceilings, not predicted product speeds.** The 54.24 estimate already assumes work reductions; do not subtract merged-tail savings again. The 1.5 s remainder is an aspiration, not the old measured ~2.55 s bucket. H is illustrative; CPU is not guaranteed useful work during all N. With the last row's assumptions, six-second capacity is only 53.219 TFLOP: another ~1.021 TFLOP must disappear, or overhead must shrink, even at synthetic CPU speed with perfect overlap.

## Ordered experiments for a later implementation phase

### P0 — Establish one trustworthy ledger

Freeze `681fb7b` as the comparison binary and preserve existing reference output identities. Obtain one updated operation trace, actual chunk lengths, per-expert route counts, executed versus live FLOPs, CPU participation, host time and measured physical footprint. Timing runs must be uninstrumented and interleaved. Separate inclusive event wait from GPU idle: the old release timing included queued GPU work.

Resolve the baseline's open proof caveats with direct intermediate checks and deliberate sabotage of the exercised path. A four-prompt output hash is a regression check, not proof of all future answers.

**Output:** a non-overlapping time/work ledger and dependency schedule. Reject any proposal whose best-case removable cost is smaller than its claimed gain. No code optimization until this ledger exists.

### P1 — Integrate only the accepted CPU split, then improve the split shape

Re-gate `8619e52` against the frozen integrated baseline; keep the untested T21b2 stash out. Next compare same-step splits on the large real projections:

1. Existing column split, per-shape balance instead of one global 83.75% GPU setting.
2. Larger CPU panels and reduced panel-launch overhead, within the existing reserve. Current production hardcodes panel=256; CPU-only sweep's best result used wider panels, but that benefit is unproven for the concurrent slice.
3. **Row split as a challenger:** CPU computes some complete output rows instead of a narrow column strip. Keep the full K accumulation order, GPU activation/epilogue semantics, disjoint writes, and the same producer/consumer events. This trades smaller M and more weight conversion for larger N and smaller activation scratch. It may be worse; benchmark before integration.

Source: `wt-58-cpu/runtime/ops/CpuColumnSplit.cpp:55-88`, `CpuMatmul.cpp:99-123,157-223`, `runtime/model/QwenTarget.cpp:279-299`. Scratch budget is not free RAM: the current split reserves 96 MiB by reducing lent expert capacity. Compute page-rounded scratch using `CpuMatmulScratch::bytesFor`; compare SSD/cache effects and follow-ups too. Never accumulate full unquantized model weights.

Sweep actual shapes, including tail chunks and all supported formats, concurrently with the real remaining GPU projection. Include conversion, panel preparation, event overhead and output stores. A standalone sgemm rate is insufficient. **Stop a shape** if combined elapsed time is not consistently better or exactness/footprint fails. Expand only winning shapes; keep small projections GPU-only. No cross-layer lookahead.

### P2 — Reduce expert padding while preserving prompt chunks

Implement group-level expert tiling only after a read-only lifetime design proves the arena fits within the current peak. Route each expert tile from multiple chunk inputs; maintain each token's expert-combine order and existing chunk KV/GDN semantics. Replace per-chunk expert scratch rather than allocating a second full copy. Do not alias any input while a later gather still needs it.

Touchpoints: `runtime/ops/MoE.cpp`, `runtime/model/ExpertStore.cpp`, `RuntimeArenas.hpp`, `Model.hpp`, and listed MoE kernels (verify actual paths in source). Resolve the first-pipeline compile timeout separately before claiming the comparison ran. Compare old and new per-route intermediate/output bytes on actual captured routing, then full model identities and timing.

**Budget:** older estimate ~0.47 s, with uncertain incremental saving after T11. This task helps speed and may release space; neither benefit is established yet. **Stop** if changed lifetimes require more peak memory, change arithmetic, or measured model time fails to improve.

### P3 — Use CPU on enough expert work to matter

Only after measuring actual expert shapes, test CPU shares of sizeable expert tiles within one MoE phase. Tiny tails alone cannot deliver seconds of savings. Keep nonlinear gate/activation operations on the existing GPU path unless bitwise equivalence is demonstrated. Preserve stable expert reduction order; synchronize once per required producer/consumer boundary, not once per tile.

This requires a separate measured throughput surface for expert formats and their much smaller M. Do not assign the dense CPU rate to MoE. Any additional intermediate needed to preserve GPU activation semantics must fit reclaimed arena space and its traffic must be counted. **Stop** if CPU expert work does not reduce the phase's full elapsed time.

### P4 — Reassess 800 before another large rewrite

Recompute W, G, C, H, N and the feasible schedule from accepted results. If the optimistic bound still exceeds 5.985 s, mark the 800 target unfulfilled and quantify the remaining work/overhead reduction. Retain independently useful gains; do not claim the sum of microbench improvements achieves the target.

Only then consider larger bounded experiments, such as native-layout experts with a complete layout contract covering warmup, resident slots, decode, prefill and fallback formats. Such a design must preserve cached experts and first fix the previous mismatch. Its old repack cost was ~0.486 s, an upper bound before replacement overhead, not a multi-second escape route. Broad GPU overlap needs proven buffer lifetimes and demonstrated independent work; the previous encoder change alone was slower.

## Required gates for every later product change

- Bitwise intermediate comparison on the actual modified production path and real shapes/formats, including signed zero, rounding and exceptional-value handling; intentionally break that path and demonstrate a diagnostic failure before claiming coverage.
- Reference identities on short/chat4/mid/paste5k repeated at least three times, plus paste8k and multi-turn checks; compare caches/state at boundaries where relevant.
- ABAB at least five interleaved pairs versus the immediately accepted build; report paired median and spread, at least four of five faster on paste5k. No speed acceptance by choosing only favorable runs. Final end-to-end integrated comparison is mandatory.
- No increase in measured OS physical footprint, at finer resolution than rounded GB; unchanged idle/follow-up footprint and cache behavior. Ambiguous measurement is not proof of compliance.
- No slower paste8k or follow-ups; no changes to launchers or the user's deployed binary without authorization.
- Future model runs remain one process at a time with the live memory guard. Resolve the spec 58 runner versus current repository execution-rule conflict before any future run; this review runs neither.

## What would count as reaching 800

A fully integrated, unchanged-quality build completing the original fresh 4,788-token scenario within 5.985 s under repeatable paired measurements, with the memory and follow-up gates met. A favorable synthetic throughput number, cached prefix, changed model, altered prompt, or sum of estimates does not satisfy it.
