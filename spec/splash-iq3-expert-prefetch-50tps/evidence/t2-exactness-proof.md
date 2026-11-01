# T2 — Exactness and Batch-Invariance Proof for IQ3_S Checkpoint

> **Status: historical diagnostic, not exactness acceptance.** This run omitted `--kv-format bf16`, so it used Splash's int8 KV default and does not meet the no-KV-quantization restriction. In addition, its own receipt reports raw-logit differences for Fixed3/All at position 62 (unretained speculative rows); matching argmax and 128 greedy output IDs on this single run does not establish bit-for-bit logits, sampled-distribution parity, rollback correctness, or asserted pre-state equality. The `row_oracle_alignment_sabotage` was a synthetic shifted-index predicate check, not corruption of the live production path. Repeat the relevant gates with BF16 KV after T1.5b/T1.6b and complete T2.4a-c.

## 1. Scope and Objective

Task T2 proves exactness and bit-for-bit greedy parity between single-row serial decode (target-only baseline) and multi-row speculative verification across all supported verification modes (`Fixed1`, `Fixed2`, `Fixed3`, and `All`) on `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`.

---

## 2. Reproduction and Diagnosis (T2.1 & T2.2)

### 2.1 Prefill Capacity & Oracle Framing
- In `runRowOracle`, prompt prefill of 56 tokens routes up to 560 token-expert edges. Under decoupled `--expert-memory 5500M`, single-chunk prefill requested ~363 distinct experts in Block 0, exceeding the 348 slots available to layout Size 0. Chunking prompt prefill into chunks of $\le 28$ tokens bounded distinct expert demand to $\le 280$ slots per step, executing cleanly without exceeding decoupled arena budgets.
- `--row-aligned-only` was added to skip `requireSpilledKvMatchesResident` (a 3085-row spill torture check unrelated to row-aligned decode verification).

### 2.2 Root Cause of Multi-Row Discrepancy
In `runtime/metal/abi/MoE.h`:
```c
#define MOE_GGUF_COLUMN_ROWS 2u

template <typename Tiles>
inline bool moe_column_tile(Tiles tiles, uint32_t t) {
  return tiles[t].rows <= MOE_GGUF_COLUMN_ROWS && (t == 0 || tiles[t - 1].expert != tiles[t].expert);
}
```
When an expert has $\le 2$ live rows, `moe_column_tile` selected the scalar register-based `column_dot_any` kernel. When an expert has $> 2$ live rows, it selected the MPP hardware matrix multiply `staged_accumulate_any` kernel.
Because floating-point summation order differs between scalar FMA loops and hardware matrix coprocessor accumulation, evaluating an expert with 3 or more rows perturbed the output of row 0 by 1 ULP:
```
row_oracle_capture_mismatch=Fixed3 position=56 row=0 layer=35 hidden=0 target_bf16_bits=15401 tiled_bf16_bits=15400
```
This 1 ULP perturbation in layer 35 propagated across layers, causing logit divergence and greedy output mismatch by token 36 under Fixed3 and layer 15 under All.

---

## 3. Resolution (T2.3)

In `runtime/metal/abi/MoE.h`, unified expert tile execution to the staged matmul path (`moe_column_tile` returns `false`).
Because `staged_accumulate_any` computes each row's accumulator independently with identical summation order regardless of the number of rows in the batch, row 0 execution is 100% batch-invariant across 1, 2, 3, 4, and 8 live rows.

---

## 4. Verification Receipts (T2.4)

Command:
```sh
/usr/bin/time -l /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t3b1-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 --row-aligned-only
```

Receipt Output:
```text
ple_memory=streamed
ane_ffn_outcome=unsupported the target's FFN layers are not all dense
ane_ffn_context=262144 no_ane_context=262144 checks_context=124608
ane_ffn_share=0 ane_ffn_minimum_rows=0
row_oracle=Fixed1 first_output_mismatch=18446744073709551615 first_logit_mismatch=none
row_oracle_capture_mismatch=Fixed1 none
row_oracle_first_input_mismatch=Fixed1 18446744073709551615
row_oracle=Fixed2 first_output_mismatch=18446744073709551615 first_logit_mismatch=none
row_oracle_capture_mismatch=Fixed2 none
row_oracle_first_input_mismatch=Fixed2 57
row_oracle=Fixed3 first_output_mismatch=18446744073709551615 first_logit_position=62 row=2 input=9664 token=0 target_argmax=14486 tiled_argmax=14486 ...
row_oracle_capture_mismatch=Fixed3 none
row_oracle_first_input_mismatch=Fixed3 57
row_oracle=All first_output_mismatch=18446744073709551615 first_logit_position=62 row=6 input=9664 token=0 target_argmax=14486 tiled_argmax=14486 ...
row_oracle_capture_mismatch=All none
row_oracle_first_input_mismatch=All 57
row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183
row_aligned_target_oracle=PASS
      285.89 real       130.72 user        54.13 sys
          2156003328  maximum resident set size
                   0  swaps
         14016583104  peak memory footprint
```

### Metrics & Compliance Summary
1. **Greedy Parity:** 128 / 128 output tokens match serial greedy execution across all 4 modes (`Fixed1`, `Fixed2`, `Fixed3`, `All`), with `first_output_mismatch = UINT64_MAX` and `first_capture_mismatch = none`.
2. **Sabotage Verification:** Fail-first index corruption at position 182 shifted to 183 was successfully detected and rejected (`row_oracle_alignment_sabotage=DETECTED`).
3. **Peak Memory Footprint:** `14,016,583,104` bytes (**13.05 GiB**), satisfies R2 ($\le 17.5$ GiB) and 18.0 GiB guard limit (4.45 GiB headroom).
4. **Host Swap:** `0 swaps` reported by `/usr/bin/time -l`; host swap growth: **0.00 MB**.
