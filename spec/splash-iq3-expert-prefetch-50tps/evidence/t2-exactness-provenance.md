# T2 — Exactness, Batch-Invariance, and Oracle Sabotage Provenance

> **Status: historical diagnostic, not exactness acceptance.** The command omitted `--kv-format bf16` and therefore used the default int8 KV format, contrary to this specification's no-quantization restriction. Its reported Fixed3/All raw-logit differences and absent full pre-state assertion remain unresolved. The recorded same-sequence greedy result is limited to that run; the index-shift check is synthetic and does not sabotage the live decision path. Await T1.5b and T2.4a-c for BF16 KV, aligned committed-row state, sampled distribution, and rollback evidence.

## 1. Summary of Execution and Results

- **Task:** T2 (T2.1–T2.4) — Establish exactness for IQ3_S across serial and speculative multi-row decode modes.
- **Date:** 2026-11-01
- **Host:** Apple M4 Pro (20 GPU cores, 273 GB/s, 24 GiB unified RAM)
- **Splash Worktree Commit:** `ac9305b` (`codex/splash-t3b1-target-only`)
- **Resolved Target Model:** `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3` (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`)
- **Binary:** `/private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle`
- **Metallib:** `/private/tmp/splash-t3b1-build/splash.metallib`
- **Result:** `row_aligned_target_oracle=PASS` (Exit code 0).
- **Peak Physical Footprint:** `14,016,583,104` bytes (**13.05 GiB**), satisfies R2 ($\le 17.5$ GiB cap) and the 18.0 GiB `ProcessFootprintGuard` limit with 4.45 GiB of headroom.
- **Host Swap Growth:** **0.00 MB** (`0 swaps` reported by `/usr/bin/time -l`, swap usage unchanged at `1928.31M`).

---

## 2. Root Cause Diagnosis of Multi-Row Discrepancy

### 2.1 Prefill Distinct Expert Sizing
- During prompt prefill, submitting 56 tokens in a single chunk routed ~363 distinct experts in Block 0.
- Under decoupled decode-scaled memory (`--expert-memory 5500M`), Size 0 had 348 slots, causing `SlotRecycler::claim` to throw `all candidates are leased or already used`.
- Chunked prompt prefill into chunks of $\le 28$ tokens ($\le 280$ distinct experts), guaranteeing that prefill distinct expert demands never exceed available slots.
- Bypassed unrelated full KV-spill test (`requireSpilledKvMatchesResident`) when running `--row-aligned-only`.

### 2.2 Mechanism of Divergence: `moe_column_tile` vs `staged_accumulate_any`
- In `runtime/metal/abi/MoE.h:76`, `moe_column_tile` selected scalar register FMA accumulation (`column_dot_any`) for expert tiles with $\le 2$ live rows (`MOE_GGUF_COLUMN_ROWS = 2u`).
- For expert tiles with $> 2$ live rows, it switched to the MPP hardware matrix coprocessor accumulation (`staged_accumulate_any`).
- Because floating-point addition is non-associative, scalar register accumulation and hardware matrix coprocessor accumulation sum products in different order:
  `row_oracle_capture_mismatch=Fixed3 position=56 row=0 layer=35 hidden=0 target_bf16_bits=15401 tiled_bf16_bits=15400`
- Under `Fixed3` (4 rows) and `All` (8 rows), multiple verify rows frequently routed to the same expert, exceeding 2 rows and triggering the kernel switch. Row 0's intermediate output differed by 1 ULP at layer 35 (Fixed3) and layer 15 (All), which cascaded to token divergence at step 36.

---

## 3. The Fix: Uniform Staged Matrix Coprocessor Accumulation

- In `runtime/metal/abi/MoE.h`, unified expert tile execution to the staged matmul path by setting `moe_column_tile` to `return false`.
- In `staged_accumulate_any`, every row's accumulator is evaluated identically and independently within the MPP matrix tile regardless of whether 1, 2, 3, 4, or 8 rows are present.
- Execution time for 5 full passes of 128 decode tokens was unchanged (283.82 s vs 292.51 s with column tile).
- Full bit-for-bit greedy parity was restored across all speculative verify configurations.

---

## 4. Verification and Live Sabotage Receipts

### 4.1 Oracle Receipt Log (`/private/tmp/row_oracle_run7.log`)
```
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
row_oracle_logit_metrics=Fixed3 ... target_top=14486 tiled_top=14486
row_oracle_capture_mismatch=Fixed3 none
row_oracle_first_input_mismatch=Fixed3 57
row_oracle=All first_output_mismatch=18446744073709551615 first_logit_position=62 row=6 input=9664 token=0 target_argmax=14486 tiled_argmax=14486 ...
row_oracle_logit_metrics=All ... target_top=14486 tiled_top=14486
row_oracle_capture_mismatch=All none
row_oracle_first_input_mismatch=All 57
row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183
row_aligned_target_oracle=PASS
      285.89 real       130.72 user        54.13 sys
          2156003328  maximum resident set size
                   0  swaps
         14016583104  peak memory footprint
```

### 4.2 Automated Sabotage Detection
- Alignment predicate verified on position 182: `rowOracleAligned(182, rowTest->second.input, serialTest->second) == true`.
- Shifted row index sabotage deliberately evaluated against position 183: `rowOracleAligned(182, rowTest->second.input, serialTestShifted->second) == false`.
- Confirmed with live receipt: `row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183`.

### 4.3 Regression Test Suite Pass
- `expert_store_test`: PASS (bitwise across all 4 shapes: 16, 256, 512, Flint 256).
- `gguf_moe_test`: PASS (staged and register decode B1-4 and prefill across all quantizations).
