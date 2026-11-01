# T2 — Exactness Diagnostics for IQ3_S Checkpoint

> **Superseding source review, 2026-11-01:** T2.4a is reopened. Qwen4Exp stores V token-major, while `kvTokenLayerFingerprints` unconditionally uses the dimension-major V offset. Its per-position V hashes can include stale generated suffix slots. Clearing pages can remove that witness contamination without validating the true V prefix. Preserve all raw outputs below, but retract the claim that the 288→0 V-hash counts prove repaired prefill data or full pre-state equality. Correct the layout-aware witness and rerun before exactness acceptance. Keys/scales and observed output/logit matches retain only their stated observational scope. See `../review-2026-11-01.md` and task T2.4a.5.

> **Status: diagnostic, not exactness acceptance.** This original receipt omitted `--kv-format bf16` and used int8 KV. A newer BF16 row-aligned run is recorded in §5: greedy output IDs matched, but it found zero state-aligned committed rows, compared no logits under proven equal pre-state, and did not compare sampled probabilities. Thus greedy parity on that one generated trace is evidence for that trace only; sampled-distribution parity and rollback remain open.

## 1. Scope and Objective

Task T2 seeks exactness and bit-for-bit greedy parity between single-row serial decode (target-only baseline) and multi-row speculative verification on `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`. Historical mode-specific observations below do not complete that requirement.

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

## 5. BF16 KV Row-Aligned Oracle Rerun (2026-11-01)

The T2.4a changes from Splash commit `5b31351f52935fc07372ac816fcb2ea3b9f21936` were built in `/private/tmp/splash-t24a-oracle-build` and integrated into the clean T1.6b worktree as `6c9a658`. The run used explicit BF16 KV and FP32 state:

```sh
/usr/bin/time -l /private/tmp/splash-t24a-oracle-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t24a-oracle-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 \
  --kv-format bf16 --state-format fp32 --row-aligned-only
```

Receipt: `/private/tmp/iq3-t24a-bf16-20261101.log`; swap readings: `/private/tmp/iq3-t24a-pre-swap-20261101.txt` and a post-run read of `sysctl -n vm.swapusage`.

| Result | Observation |
|---|---|
| Process | Exit 0; `row_aligned_target_oracle=PASS`; 308.91 s; peak `phys_footprint=14,146,377,224` bytes (**13.18 GiB**) |
| BF16 / state | Explicit `--kv-format bf16 --state-format fp32` |
| Greedy output IDs | No mismatch: 128 generated IDs for Fixed1/Fixed2/Fixed3; 130 for All |
| Same-state comparison | **Zero** aligned committed rows in every mode; no state-aligned logits were compared |
| Position-62 raw-logit differences | Fixed3 row 2 and All row 6 are explicitly `committed=0`, `prestate_aligned=0`, `diagnostic_only=1`; these are unretained-row observations, not demonstrated target divergence |
| Sampled probabilities / rollback | `probability_comparison=not_run_greedy_oracle`; neither sampled probability parity nor rollback is established |
| Host swap | `2,202.25M → 2,194.25M` (**−8 MB net**) during this run; the counter is system-wide and a negative delta is not proof that no pages were swapped |
| Timing caveat | Splash warned `host-step.metallib` was missing; this run is not a performance measurement |

The oracle now excludes uncommitted candidates from position matching and labels unmatched-state logit differences diagnostic-only. CPU-only pre-state contracts pass, including fail-first sabotage of the state-equality check. However, `aligned_committed_rows=0` means the full run did not reach the intended same-state logit comparison.

### 5.1 Source audit of the zero-alignment result

Luna's source audit found the zero count **conservative and inconclusive**, not evidence of divergence or a demonstrated test bug. The current gate requires exact equality for metadata, full state-base hash, auxiliary-state hash, pending GDN tape, full page table and KV prefix. A target-only and speculative execution may represent the same accepted prefix with different deferred-GDN row/tape boundaries. The `stateBase` hash includes 3,072 bytes of cell alignment padding; page entries beyond live context may also be nonsemantic. There is no evidence yet that those bytes explain this run. The oracle currently discards the component mismatch reason unless a same-input row also has different raw logits.

The audit also confirms that PLE history and QSA pending keys commit at retained row boundaries, while the oracle lacks per-row auxiliary-state witnesses. Only committed row zero was intended to be eligible, but the initial run reported zero aligned rows. T2.4a.3.1 adds component-specific diagnostics for metadata, cell, auxiliary, tape, page-map and KV-prefix mismatches while preserving fail-closed equality; six independent fail-first comparator saboteurs were detected by CPU contracts. The updated diagnostics were then observed in the BF16 run (§5.2); they identify persistent KV-prefix/metadata differences and later GDN cell/tape differences, but do not establish whether the cause is capture alignment or production state. Do not strip padding or equate differently segmented state until semantics are established. Sampled probabilities and rollback remain open under T2.4c. Luna handovers: `/private/tmp/iq3-t24a-oracle-luna-notes.md`, `/private/tmp/iq3-t24a3-oracle-luna-notes.md`.

## 5.2 BF16 Oracle Run with Component Diagnostics (2026-11-01)

The T2.4a.3 build reports component mismatches without relaxing any pre-state comparison. Command used BF16 KV, FP32 state and 5,500 MiB expert memory:

```sh
/usr/bin/time -l /private/tmp/splash-t24a3-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t24a3-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 \
  --kv-format bf16 --state-format fp32 --row-aligned-only
```

Receipt: `/private/tmp/iq3-t24a3-bf16-20261101.log`; swap snapshots: `/private/tmp/iq3-t24a3-pre-swap-20261101.txt` and a post-run read of `sysctl -n vm.swapusage`.

| Mode | Row-zero candidates | Same-position/input committed row zero | Metadata mismatches (first position) | Cell / pending-tape mismatches (first) | Aux / page map | KV-prefix mismatches (first) |
|---|---:|---:|---:|---:|---:|---:|
| Fixed1 | 128 | 128 | 127 (57) | 0 / 0 | 0 / 0 | 128 (56) |
| Fixed2 | 71 | 71 | 70 (57) | 56 / 56 (59) | 0 / 0 | 71 (56) |
| Fixed3 | 54 | 54 | 53 (57) | 42 / 42 (60) | 0 / 0 | 54 (56) |
| All | 44 | 44 | 43 (57) | 35 / 35 (61) | 0 / 0 | 44 (56) |

The run exited 0 with `row_aligned_target_oracle=PASS`; greedy output IDs matched (128 for Fixed1/2/3 and 130 for All). No committed row passed the full state-alignment gate. The KV-prefix mismatch begins at absolute position 56 in all modes; metadata mismatches begin at 57; Fixed2/3/All show cell/tape mismatches after their respective deferred-row boundaries. No PLE/QSA auxiliary or page-map component mismatches were counted. The position-62 raw-logit differences remain on unretained speculative rows and are diagnostic-only. `probability_comparison=not_run_greedy_oracle`; sampled exactness and rollback remain open.

Peak `phys_footprint` was `14,146,983,456` bytes (**13.18 GiB**), duration 309.97 s, and host swap changed from `2,054.38M` to `2,038.38M` (−16 MB). The build warned that `host-step.metallib` was missing; this is not a throughput measurement. Source audit follow-up is below. Keep the equality gate closed until the KV drilldown resolves the remaining mismatch.

### Source audit follow-up

The position-56 KV prefix is captured at the correct boundary: both prefill chunks cover positions `[0,56)`, and row zero consumes the anchor at position 56 before producing its own KV. Reference prefix vectors are copied into records, so later reuse of page IDs `[0..7]` cannot mutate the saved values. The runtime rewrites the lane page table when the request ID changes, and `targetOnlyGreedy` does not select a different prefill path. Thus the mismatch points to differing prefill K/V bytes or a page-content/indexing issue; the aggregate hash does not distinguish them. The next diagnostic records per-prompt-token/per-layer K, V and scale fingerprints and confirms the lane table equals the supplied table. Keep the equality gate closed until this drilldown identifies the first differing data.

### Prefill K/V diagnostic implementation (T2.4a.4.1)

Splash commit `5cd40c6b361511f80b5e12913698c0c16c762f43` adds per-prompt-position/per-attention-layer key, value and scale fingerprints and compares the runtime lane table with encoded `PageStorage` entries. It prints the first differing position/layer/tensor and fails closed on a page-table mismatch. Build and `--row-oracle-contracts-only` passed; fail-first sabotage of the actual KV comparator produced `row oracle prefill KV tensor mismatch counts are wrong`, then restoration passed. No model/GPU run has yet exercised the new report. Handover: `/private/tmp/iq3-t24a41-kv-luna-notes.md`.

### User-directed switch to INT8 KV (2026-11-01)

The user instructed: “just use 8bit.” In this context this means `--kv-format int8`; the IQ3_S checkpoint and `--state-format fp32` remain fixed. The existing no-KV-quantization restriction is explicitly lifted for this specification. The exactness reference is now target-only IQ3_S using the same INT8 KV format. BF16 remains a quality/output diagnostic and is not a parity requirement.

The initial BF16 run of the new diagnostic was stopped at the user's switch. It exited 130 after 291.20 s, with peak `phys_footprint=14,147,458,712` B (13.18 GiB). Host swap increased from `2,022.38M` to `2,311.69M` (+289.31 MB); this system-wide change is recorded without attributing it solely to this process. `time -l` printed `swaps=0`, which does not measure all page-outs. Runtime page-table checks passed for serial request 91100 and tiled requests 91101–91103. Fixed1 and Fixed2 each reported 288 value-hash mismatches, first at prompt position 32, layer 0; the run was stopped partway through Fixed3 before All mode. Receipt: `/private/tmp/iq3-t24a41-bf16-20261101.log`. This is not an INT8 result or an acceptance pass.

## 5.9 Explicit INT8 KV Oracle Run with Prefill Fingerprints (2026-11-01)

The complete INT8 KV / FP32 state run of the T2.4a.4.1 oracle was executed with the clean build:

```sh
/usr/bin/time -l /private/tmp/splash-t24a41-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t24a41-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 \
  --kv-format int8 --state-format fp32 --row-aligned-only
```

Receipt: `/private/tmp/iq3-t24a41-int8-20261101.log`.

| Metric / Check | Value / Observation |
|---|---|
| Process exit | 0; `row_aligned_target_oracle=PASS`; duration 308.94 s |
| Peak memory footprint | `14,043,207,248` B (**13.08 GiB**) |
| Process swaps (`time -l`) | 0 |
| Greedy output IDs | 100% match across all 4 modes (128 for Fixed1/2/3, 130 for All) |
| Runtime lane page tables | `matches_supplied_page_table=1` for all requests (91100–91104) |
| Prefill key tensor mismatches | **0** / 56 positions across all 12 attention layers |
| Prefill scale tensor mismatches | **0** / 56 positions across all 12 attention layers |
| Prefill value tensor mismatches (Page 0, pos 0..31) | **0** / 32 positions across all 12 attention layers |
| Prefill value tensor mismatches (Page 1, pos 32..55) | **288** ($24 \text{ tokens} \times 12 \text{ layers}$), first at **position 32, layer 0** |
| Prefill hash values at pos 32 layer 0 | Reference: `18183949752586103129`, Candidate: `14184960384929933226` |
| Fail-first alignment sabotage | `row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183` |

### Diagnosis of the Position-32 Value Mismatch

**Historical hypothesis, superseded:** the later source review found incorrect V addressing in the witness. The counts below do not establish divergent live prefill V bytes. Dirty suffix data can enter the incorrectly indexed hash directly, without affecting target prefill computation.

1. **Isolation boundary**: Positions 0–31 (Page 0) match 100% across keys, values, and scales. Position 32 is the first logical token mapped to physical Page 1 (`32 / SPLASH_TARGET_KV_BLOCK_TOKENS = 1`).
2. **PageStorage reuse without clearing**: In `runRowOracle`, `PageStorage` is allocated once and reused sequentially across serial (request 91100) and all tiled modes (91101–91104). Serial decode writes 128 generated tokens, populating Page 1 slots 24–31 (tokens 56–63) and Pages 2–5.
3. **Dirty page residual**: When `tiled` prefill runs, Chunk 0 (tokens 0–27) and Chunk 1 (tokens 28–55) write Page 0 slots 0–31 and Page 1 slots 0–23. Page 1 slots 24–31 remain contaminated with nonzero decode data from the previous run. Neither `Runtime::end` nor `beginCold` clears `PageStorage`, and `runRowOracle` never calls `pages.clearPages(pageTableVector)`.
4. **Test isolation**: calling `pages.clearPages(pageTableVector)` before each independent run provides clean storage. It does not repair a witness using the wrong V layout; layout-aware capture is still required.

## 5.10 INT8 KV Oracle Run with Shared Page Storage Clearing (T2.4a.4.3)

Splash commit `4e6c7ad` in worktree `/private/tmp/splash-t24a41-kv` adds `pages.clearPages(pageTableVector)` to `runRowOracle` immediately after `beginCold` and before prefill chunks execute.

Command:

```sh
/usr/bin/time -l /private/tmp/splash-t24a41-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t24a41-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 \
  --kv-format int8 --state-format fp32 --row-aligned-only
```

Receipt: `/private/tmp/iq3-t24a43-int8-20261101.log`; swap snapshots: `/private/tmp/iq3-t24a43-pre-swap-20261101.txt` and post-run `sysctl -n vm.swapusage`.

| Mode | Prefill KV (key / value / scale mismatches) | Candidate row 0 | Aligned committed rows | Same-state greedy logit mismatch | Hidden capture mismatch |
|---|---|---:|---:|---|---|
| Fixed1 | 0 / **0** / 0 (`first_tensor=none`) | 128 | **1** | **None** (bit-for-bit exact) | None |
| Fixed2 | 0 / **0** / 0 (`first_tensor=none`) | 71 | **1** | **None** (bit-for-bit exact) | None |
| Fixed3 | 0 / **0** / 0 (`first_tensor=none`) | 53 | **1** | **None** (bit-for-bit exact) | None |
| All | 0 / **0** / 0 (`first_tensor=none`) | 44 | **1** | **None** (bit-for-bit exact) | None |

### Historical observations; gate reopened by the V-layout audit

1. **Reported hashes**: V-hash mismatches dropped from 288 to **0**, but the V hash did not address the selected token correctly. These counts do not prove per-position V equality. Keys and scales were separately observed to match.
2. **Reported alignment**: the test counted one aligned cycle start at position 56 in each mode. Because the V-prefix witness is incomplete, this does not establish full relevant pre-state equality.
3. **Observed logits**: compared raw logits and captured hidden layers matched in this run. Retain this observation without claiming the corrected same-state proof has passed.
4. **Resources & Guard**: Peak `phys_footprint` was `14,046,090,832` B (**13.08 GiB**), process `swaps=0`, duration 307.42 s. System-wide swap decreased by 48.0 MB (`2,481.62M→2,433.62M`).
5. **Sabotage Verification**: Alignment sabotage was detected at position 182 (`row_oracle_alignment_sabotage=DETECTED position=182 shifted_to=183`), and the overall test reported `row_aligned_target_oracle=PASS`.
6. **Task status**: **T2.4a is reopened** for the layout-aware witness repair and rerun in T2.4a.5. Full greedy proof and model-backed sampled/rollback acceptance remain incomplete.
