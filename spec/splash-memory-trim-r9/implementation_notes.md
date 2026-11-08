# Implementation notes — splash-memory-trim-r9

- 2026-11-08 audit (orchestrator): expert data does not compress losslessly (zstd-19 3.2%). BF16 hc_* projections are already converted to Q8_0 at load (GgufImage.cpp:434-447), so a 12-bit exact BF16 format only applies to ~0.25 GB of remaining BF16 (router etc., about −60 MB) and is deferred to T6. Details in ~/.kaplumba/scratch/research/agy/tried-ledger.md "Memory audit r9".

## T0 (finished) — baselines, ~/.kaplumba/scratch/bogus0/base_{greedy,sampled}
- Binary ~/.kaplumba/bin/splash-engine, probe3.py defaults (BASE_ENV of five_theories.py; NOT the chat app's ENGINE_ENV).
- Both runs used `--verify-rows auto` (server.log line "Decode cycles verify the rows the verify budget chooses (--verify-rows auto ...)"); no fixed verify rows.
- greedy: hash c49a9d692434, 14.8 tok/s, 2.3 tok/cycle, drafted 733 / accepted 518.
- sampled: 9.0 tok/s, 2.3 tok/cycle, drafted 3095 / accepted 581 (4.2x more drafted tokens per output token than greedy: auto verify rows under sampling drafts wide, with little acceptance). That explains the low 9.0 vs ~13.4 (fixed2 uses fixed verify rows). The sampled baseline is not comparable with fixed2; use fixed rows for sampled A/B.
- memory_actual (both runs, status-after.json): allocated_bytes 14465010072, current_bytes 14471200768, peak_bytes 14986723328.

## T1 SPLASH_MEMORY_BREAKDOWN (engine commit aa89a9a, branch agent/memtrim9)
Design: every MetalBackend buffer is labelled, so `MetalAllocation::attach/detach` (runtime/metal/MetalBackend.mm) feeds a label->bytes registry (runtime/metal/AllocationBreakdown.hpp), exact by construction. Weight images add per-tensor detail (gguf::describeImage, GgufImage.cpp; ImagePlan::sections); what an image holds beyond its tensors is its own "(header, descriptors, alignment)" row. Flag off: one cached-bool test per allocation; status JSON byte-identical (runtime-status golden test passes).
- Load log: `memory-breakdown | image | tensor | source | resident | bytes` per row plus `memory-breakdown sum X allocated Y ok within 1%` (Bootstrap.mm, after the warmup audit). At that point lane state/KV are not fully allocated: sum 14346258840 vs 14465010072 = 0.82% under (passes 1%).
- Status JSON `memory_breakdown` array (image, tensor, source, resident, bytes, counted). Host-only rows (PLE row cache 25165776 B) have counted:false. Counted rows in status-after.json sum to 14465010072 = memory_actual.allocated_bytes exactly.
- Unit test dev/tests/engine/memory_breakdown_test.cpp (make build/engine-tests/memory-breakdown; in test-engine-cpu). Sabotage (AGENTS 3.4):
  - stop after first detail row per image: `memory_breakdown_test: FAIL: expected 5 rows, got 4` (exit 1).
  - drop the header/alignment remainder row: same message, `expected 5 rows, got 4`.
  - count host rows: `memory_breakdown_test: FAIL: host rows are listed but not counted`.
  - Reverted; PASS again. Caveat: the sabotages tripped the row-count check first, not the dropped-section reconciliation message; that path is exercised only by the in-test erase (`memory breakdown sums to 4000 bytes but memory_actual.allocated_bytes is 10000`), not sabotaged in code. The live run's reconciliation line is the end-to-end check; I did not sabotage the engine.
- Other tests run: runtime-status, memory-audit, gguf-planner, runtime-bootstrap pass; draft-preparation and model-loading compile (need metallib args, not run).
- Build: `cd ~/.kaplumba/dev/wt-memtrim9 && make -j4 > log` (build/splash + build/splash.metallib; ~1 min incremental). Run script: spec/splash-memory-trim-r9/evidence/t1_run.sh (copy in ~/.kaplumba/scratch/memtrim9/run.sh): probe3.py with `_BIN` = this worktree's build/splash and the chat app's ENGINE_ENV (splash-chat lines 25-34), --expert-memory 9200M --ple-memory 25165824 --kv-format int8 --state-format fp32 --verify-rows auto, greedy 1024 tokens.
- Env difference vs T0 baseline: T0 used five_theories BASE_ENV (arc cache, prefetch 1, read-ahead baseline). T1 runs used the chat ENGINE_ENV (lrfu, packed experts, bounded:4, early/defer ahead, KEEP_LANE, IDLE_REPLAY, DRAFT_MATCH_SAMPLER). Both set SPLASH_EXPERT_STAGING_LANES=1 (BASE_ENV has it too), so staging was not the difference.
- Results (greedy, same env): flag ON hash c49a9d692434, 14.8 tok/s (dir scratch/memtrim9/on); flag OFF hash c49a9d692434, 15.0 tok/s (off). Hash unchanged from the T0 baseline. memory_actual identical ON and OFF and equal to T0: allocated 14465010072, current 14471200768, peak 14986723328. Flag-off status has no memory_breakdown key.
- Surprise: `experts/staging` is 220200960 B (210 MiB) even with SPLASH_EXPERT_STAGING_LANES=1 and identical to the baseline; the "4-lane staging not used by the chat app" premise does not match the numbers. Worth a look in T6 (ExpertStore.cpp:2782, 3188).

### Breakdown, grouped (full 1284-row table: evidence/t1_breakdown.tsv, sorted by bytes; counted sum 14465010072)
| bytes | n | item |
|---|---|---|
| 9375055872 | 48 | experts/arena-N (expert cache, one per layer; whole allocations) |
| 533544960 | 5 | target/head.bin (output.weight Q6_K 526438400 + norms) |
| 477593600 | 22 | target layers: attn_qkv Q6_K |
| 377733120 | 29 | target layers: ssm_out Q6_K |
| 273170432 | 7 | draft/model.bin (incl. selector codebooks BF16 2 x 254 MB region, T2/T3 target) |
| 220200960 | 1 | experts/staging |
| 182353920 | 14 | target: attn_gate Q6_K |
| 180224000 | 10 | target: attn_qkv Q5_K |
| 167116800 each | 48 | target: hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up (BF16 -> Q8_0; 4 x 167 MB = 668 MB) |
| 143278080 | 11 | target: attn_output Q6_K |
| 130252800 | 5 | target: attn_q Q6_K |
| 125829120 | 48 | target: ffn_gate_inp (router) BF16 -> BF16 |
| 118751232 | 1 | qwen-state-staging |
| 115802112 x3 | 3 | qwen-state-cache-gdn-0, lane-0-gdn-0, lane-0-gdn-1 |
| 108527616 | 1 | kv-extent-0 |
| 68780032 | 1 | qwen-shared-decode |
| 52838400 / 13209600 | 1 / 1 | target: ple_key / ple_value BF16 -> BF16 |
| 43315200 | 47 | target: ffn_down_shexp IQ4_NL |
| 41943040 | 1 | qwen-state-lane-0-draft |
| 250265600 | 5 | draft layers (af4g64 projections; pseudo source type) |
| 31457280 | 12 | target: indexer.q_proj BF16 -> BF16 |
| 25165776 | 1 | ple-row-cache (host, not in allocated_bytes) |
| 19926400 | 49 | image header/descriptor/alignment rows (target 18569088) |
| 14467072 / 11173888 | 1 / 1 | qwen4-decode-scratch / token-embd/prefill |
- target/layer-N images total 3089252352; draft total 523435... (273170432 + 250265600); all target tensors are listed per layer in the TSV.
- token_embd: only `token-embd/prefill` (11173888 B) is resident; no token_embd.weight image: streaming is active in this binary (T4 evidence: streamed 322 MiB, resident 35 MiB in the load log).
- Widened (BF16/F16 -> F32): hc_attn_inject + hc_ffn_inject 48 x 2 x 7864320/48... total 15728640 B resident (each of 2 groups 7864320 B), ffn_gate_inp_shexp 491520, ple_conv1d 163840 (F16 -> F32). All < 20 MB: nothing qualifies under R5's 20 MB threshold.
- BF16 kept as BF16 (not widened): ffn_gate_inp 125829120, ple_key 52838400, ple_value 13209600, indexer.q_proj 31457280, indexer.k_proj 7864320 x ..., ssm_alpha/ssm_beta 8847360 each x36. These are the "router etc." that the 12-bit exact format could shave (T6).
- Present twice: no tensor name appears in two images or twice in one. (Different, but notable: state buffers: gdn-0 cache + lane-0-gdn-0 + lane-0-gdn-1 are 3 x 115.8 MB; draft hc_* Q8_0 conversion halves BF16 already.)

## T2 offline codebook gate (2026-11-08) — PASS for af4g64
- Script ~/.kaplumba/scratch/memtrim9/t2_gate.py (Sonnet). Fake-quantizes only candidate_selector.{predecessor,successor}_codebook using GgufPreparation.cpp quantizeAffineGroup rounding (group 64, bf16 scale+bias). Eval: the trainer copy in ~/.kaplumba/scratch/memtrim9/tr. That copy's model.py was changed so it no longer copies the codebooks on every select call. Streams samples, about 9 GB RSS.
- Expected accepted tok/cycle, eval split, n=4815 (the eval stopped at 4815 of 6284; the log ends there, cause not investigated):
  seed 0: bf16 1.9126 | af8 1.9128 (+0.010%) | af6 1.9120 (−0.033%) | af4 1.9117 (−0.047%) | zeros 1.8824 (−1.58%) | shuffle 1.6870 (−11.79%)
  seed 1: bf16 1.9179 | af8 1.9174 (−0.024%) | af6 1.9164 (−0.074%) | af4 1.9168 (−0.054%) | zeros 1.8824 (−1.85%) | shuffle 1.6871 (−12.03%)
- The bf16 baseline (1.91) differs from the finetune notes' 2.1232. The eval is stochastic (np.random.choice at model.py:489), and the sample count differs. Variants are compared at a matched seed per sample.
- The codebook RMSE relative to value RMS is small: af4 0.0756/0.83 predecessor, 0.0046/0.048 successor.
- Verdict: af4g64 is within noise (gate ≥ −1%) and saves about 190 MB (254 MB BF16 → about 64 MB plus scales). T3 (engine) can proceed.
