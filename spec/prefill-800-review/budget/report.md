# Budget audit: 4788 tokens at 800 tok/s

## Verdict

The target is 5.985 s for 4,788 input tokens (4788 / 800). The current accepted integrated build measures 11.8 s cold paste5k, about 406 tok/s; it is roughly 1.97× too slow. The evidence supports a strong feasibility concern, but does **not** prove universal impossibility: 54.24 TFLOP is an agy estimate after proposed reductions, 57 TFLOP is an Amendment 8 budget figure without a cited derivation in the reviewed spec, and the CPU/GPU plus non-matrix overlap has not been demonstrated end to end.

The direct Amendment 8 arithmetic is unfavorable. At the quoted aggregate CPU+GPU rate of 11 TFLOP/s, 57 TFLOP takes 5.18 s. Adding the stated 1.5 s non-matrix GPU work gives 6.68 s, already 0.695 s over the 5.985 s target, before host setup or synchronization. The 54.24 TFLOP estimate gives 4.93 + 1.5 = 6.43 s on the same additive model, 0.445 s over target.

Treating non-matrix time as additive is not the only possible schedule. Let `T=5.985 s`, `H` be pre-GPU host time, `N` the GPU time spent on non-matrix operations, `W` the matrix work, and `G`/`C` the sustained GPU/CPU matrix rates. Under an optimistic ideal schedule where CPU matrix work runs throughout the interval and does not delay non-matrix GPU work, a necessary capacity condition is:

```text
W <= G * (T - H - N) + C * (T - H)
```

Using the measured concurrent rates (`G≈7.7`, `C≈3.4 TFLOP/s`), `H=0`, and `N=1.5 s` yields at most `7.7*4.485 + 3.4*5.985 = 54.88 TFLOP`. Thus 57 TFLOP misses even this generous bound; 54.24 TFLOP leaves only ~0.64 TFLOP of ideal slack. With `H=0.15 s`, the ideal lower bound for `W=54.24` is about 6.08 s, still above target. For clarity, using `G=7.7`, `H=0.15`, `N=1.5`, the resource-overlap bound gives estimated minimum times of ~7.38 s, ~6.66 s, and ~6.08 s for `C=1.4`, `2.4`, and `3.4 TFLOP/s`, respectively. If phases serialize instead, corresponding totals are ~7.61, ~7.02, and ~6.54 s. These are scenarios, not measurements: favorable `W`, `N`, and `H` assumptions remain unproven. Any lower sustained rate, synchronization, or resource interference eats the narrow best-case margin. This is a screening bound, not proof: rates were measured in standalone/concurrent microbenchmarks, not for the integrated workload under one shared schedule, and `N` is not a separately verified GPU occupancy trace for the proposed final design.

## What the numbers mean

### Measured facts

- Accepted integrated build: paste5k ABAB vs reference improved by median 0.81 s; latest handover reports cold TTFT 11.8 s (~405 tok/s). The accepted state is `wt-58-int` commit `681fb7b`; T21b is separately accepted in `wt-58-cpu` and remains unmerged/default-off. See [HANDOVER.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/HANDOVER.md:1) and [tasks.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/tasks.md:19).
- T17 standalone microbenchmarks measured simdgroup fp32-accumulating matmul at 7.74 TFLOP/s and FP32 vector FMA at 7.59 TFLOP/s; exact operations share the same silicon substantially. Production dense kernels were reported at 90–94% of the 7.74 rate. The +7% split prototype used a naive matrix kernel running at 3.84 TFLOP/s, so that result is not evidence of production headroom. See [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:574) and lines 619–633.
- T19 concurrency microbenchmarks report GPU 7.60–7.67 TFLOP/s while CPU is busy, CPU SME two-thread 3.23 TFLOP/s, and SME plus eight NEON workers 3.40 TFLOP/s. Their sum is about 11 TFLOP/s. This is measured concurrency, not integrated prefill throughput. See [spec.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/spec.md:143) and [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:657).
- MoE's apparent 5.1–5.3 TFLOP/s on live rows is a denominator artifact: actual executed padded rows run at ~7.8 TFLOP/s. A measured 603-row shape has 8,168 executed versus 6,030 live rows (35.5% padding), while 2,048 rows have 22,600 versus 20,480 (10.4%). See [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:277).
- The paste5k chunk model uses 2,048 / 2,048 / 692 rows. Its estimated MoE time is calibrated from one measured total (4.348 s) and a two-point synthetic/uniform-routing model; the 0.47 s merged-tiling reduction is predicted, not measured. Actual router skew was unavailable. See [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:297).
- T21b achieved identity and sabotage checks and reports median paste5k −0.20 s (3/5 pairs), paste8k −0.29 s (5/5), with median peak footprint 14.91 GB versus 15.00 GB. It remains behind a default-off flag and does not bridge the multi-second gap. See [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:1175).

### Estimated or unsupported inputs

- `54.24 TFLOP` is explicitly described as an “agy floor after every exact work reduction”; it is a projection, not a measured count of current executed operations. Its provenance is only summarized at [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:571). The exact per-operation accounting and the agy r3 source are not present in the reviewed evidence folder, so the number cannot be independently recomputed here.
- `57 TFLOP` appears in Amendment 8's budget sentence, but no equation or trace-derived work accounting is cited there. It may represent a different matrix-work estimate than the 54.24 TFLOP value; the reviewed material does not reconcile the 2.76 TFLOP difference. See [spec.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/spec.md:149).
- `N≤1.5 s` is a target/budget for non-matrix GPU work, not demonstrated on a build that also reaches the CPU/GPU matrix split. Existing floor accounting cites about 2.5 s non-matrix for the estimated optimized workload, while Amendment 8 requires reducing this to ≤1.5 s. See [implementation_notes.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/implementation_notes.md:571) and [spec.md](/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/spec.md:151).
- “CPU+GPU can do 11 TFLOP/s” adds peak rates from the concurrent microbench. It does not include full prefill integration, host scheduling, handoff wait, dequant throughput at all real tensor shapes, or the effect of PLE/attention/MoE work competing for shared memory bandwidth and cores.

## Live versus padded work

Keep the denominator explicit. MoE kernels execute padded rows, so counting only live rows understates the operations the GPU actually performs and falsely lowers the inferred kernel rate. The documented observed 7.8 TFLOP/s uses executed rows and agrees with the practical GPU ceiling. Chunking/model reductions can reduce padding, but the 54.24 TFLOP figure is labeled live matrix work and must not be compared to executed-kernel throughput without adding padded work or proving the proposed reduction removes it. The 57 TFLOP figure's live/executed convention is undocumented in the cited Amendment 8 passage.

The 54,782 executed versus 47,880 live MoE rows in the current chunk model imply 14.4% padding overall; a proposed single merged tiling predicts 5.8%, but one-chunk production failed identity because chunk boundaries change math. Cross-chunk merged tiling is distinct and not proven. Thus the best-looking padding estimate cannot currently be booked as an achieved saving.

## Timing and savings audit

The 11.8 s handover value is the accepted integrated result; the ~9.5 s figure is a theoretical post-reduction floor (`54.24/7.78 + 2.55`). The 800 tok/s 6.0 s estimate assumes a different split (57 TFLOP at 11 TFLOP/s plus ≤1.5 s GPU non-matrix, and near-zero setup). These figures refer to different assumed designs and are not additive savings from the accepted build.

Many proposed reductions touch overlapping time. For example, fewer chunks could improve both MoE tails and dense-tail efficiency; CPU offload may shift matrix work off the GPU but also consume CPU scheduling/bandwidth; overlapping PLE staging changes wall time without reducing FLOPs. Do not sum per-task estimates unless they are measured together in one accepted build. The remaining claims are specific, limited cases: T21b's −0.20 s paired median is measured but failed the original 4/5 gate; T11's −0.04 s is accepted under a later kernel identity rule, while its kernel microbenchmark criterion remains open; estimates like T13/T14/R9 must not be summed as independent guaranteed seconds.

## Follow-up evidence needed to make an 800 tok/s claim

1. Freeze a concrete candidate design and derive matrix work from a trace using both live and executed/padded operation counts; reconcile 54.24 versus 57 TFLOP.
2. Measure CPU and GPU matrix rates concurrently on the actual matrix shapes, including dequant, with the same implementation intended for integration.
3. Measure the actual non-matrix GPU busy interval and host/setup interval on that candidate. Show which intervals overlap, rather than summing kernel durations or assuming overlap.
4. Integrate and run paired cold paste5k measurements; then establish identical answers, follow-up behavior, and no higher peak footprint. The documentation review itself runs no tests/builds/model loads and makes no new empirical claim.

## Scope and limitations

This is a documentation-only audit. It read the frozen spec 58 material and its recorded benchmark summaries, without re-running any benchmark or loading a model. It did not independently inspect every raw log or reconstruct the agy r3 work model; missing evidence is stated above. No product code was changed.
