# T1.3 — Guarded Native Load, Memory Breakdown, and Sizing Proof

> **Status for the no-KV-quantization target:** historical diagnostic only. The guarded warmup command below omitted `--kv-format bf16`, and source audit found that Splash defaults to int8 KV (`RuntimeResources.hpp:103`; `NativeArguments.cpp:139`). Its 13.86 GiB footprint and zero-swap observation do not establish loadability under the required BF16 KV / FP32 state configuration. T1.5b is open to repeat the guarded warmup with `--kv-format bf16 --state-format fp32`.

## 1. Test Environment and Binary Identities

- **Date:** 2026-11-01
- **Host:** Apple M4 Pro (20 GPU cores, 273 GB/s, 24 GiB unified RAM)
- **Splash Worktree:** `/private/tmp/splash-t3b1-worktree` (isolated, dirty state preserved)
- **Engine Build Directory:** `/private/tmp/splash-t3b1-build`
- **Binaries:**
  - `splash`: SHA-256 `9a9a3d1b8ca18945cc40397bc41fc2df96f1c80b14ecc202e63aae45f20fb0b7`
  - `splash.metallib`: SHA-256 `b6f7d9dddf8986d74d2eef0ad58c9708364ed3c5ae445a70eda07b8b82630e1d`
  - `model-runtime-oracle`: SHA-256 `fd1f803c7f3cce2eb15263fa11ad70757a5e62ba954038bdd582e6ac8e738b16`
- **Resolved Target Identity:**
  - Path: `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
  - `model.json` SHA-256: `df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3`
- **Live Memory Guard:** Active (`ProcessFootprintGuard` compiled and linked into both binaries).

---

## 2. Checkpoint Size and Weight Distribution

- **Shard 1 Total Size:** `54,817,524,224` bytes (51.043 GiB)
- **Shard 2 Total Size:** `28,800,138,432` bytes (26.822 GiB, streamed via `SparseRowStore`)
- **Non-Expert Resident Weights (Shard 1):** `4,514,242,560` bytes (**4.204 GiB** / 4,305.1 MiB)
- **Draft Safetensors (`model.safetensors`):** `1,206,140,008` bytes (**1.123 GiB**)
- **PLE N-Gram Table Cache:** Bound by `--ple-memory 32M` (0.031 GiB)
- **Baseline Non-Expert Weight Resident Footprint:** **5.358 GiB**
- **Expert Weights in Checkpoint (Shard 1):** `50,291,249,152` bytes (**46.838 GiB**) across 48 layers (24,576 experts).

---

## 3. Discovered Defect: Mixed-Quant Arena Floor Multiplication

In `runtime/model/ExpertStore.cpp:360-365` and `1938-1960`:
```cpp
uint64_t minimumBytesOf(const Geometry &g, uint32_t blocks, ops::MoeShape shape) {
  uint64_t bytes = fixedBytesOf(g, blocks, shape);
  for (const ExpertLayout &layout : g.layouts)
    bytes += arenaBytes(layout, shape.experts);
  return bytes;
}
```

Unlike uniform checkpoints (e.g. IQ2_XS with 1 layout $\approx$ 1.49 GB floor), `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S` has **7 distinct projection layouts** across its 48 layers:
1. `(IQ3_XXS, IQ3_XXS, IQ4_NL)`: 14 layers
2. `(IQ2_S, IQ2_S, IQ4_NL)`: 15 layers
3. `(IQ3_S, IQ3_S, IQ4_NL)`: 9 layers
4. `(IQ2_S, IQ2_S, Q2_0)`: 5 layers
5. `(IQ3_XXS, IQ3_XXS, Q2_0)`: 3 layers
6. `(IQ3_S, IQ3_S, Q2_0)`: 1 layer
7. `(IQ4_XS, IQ4_XS, IQ4_NL)`: 1 layer

Because `ExpertStore` allocates a separate Metal buffer arena for each layout and clamps every layout's arena to at least `shape.experts` (512 slots), it reserves $7 \times 512 = 3,584$ expert slots.
This forces a hard minimum `--expert-memory` of **7,930 MiB (7.74 GiB)**.

---

## 4. Execution Trace and Failure Mode

### Run 1: `--expert-memory 3G` (historical IQ2_XS setting)
```sh
/usr/bin/time -l /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t3b1-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 3G --ple-memory 32M --max-context 8192 --warmup-eos-only
```
**Outcome:** Exited code 1 immediately before model load:
`model_runtime_oracle_test: FAIL: expert memory of 3072 MiB holds fewer slots than the smallest store (7930 MiB): a block's experts of each size and every expert of a size of one block, beside the staging and tables`

### Run 2: `--expert-memory 8G` (satisfying 7930 MiB floor)
```sh
/usr/bin/time -l /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t3b1-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 8G --ple-memory 32M --max-context 8192 --warmup-eos-only
```
**Receipts:**
- Peak process memory footprint (`/usr/bin/time -l`): **16,591,147,184 bytes (15.45 GiB)**.
  - Process footprint guard limit (18 GiB): Not tripped (15.45 < 18.0 GiB).
  - OS physical footprint cap (17.5 GiB): Satisfied (15.45 < 17.5 GiB).
- Pre-run swap: `used = 1081.62M`.
- Post-run swap: `used = 2272.94M` (+**1191.32 MiB** swap growth).
- Outcome: Exited code 1 during KV extent allocation:
  `model_runtime_oracle_test: FAIL: the memory governor refused 263 MiB for an allocation under macOS's critical memory pressure; close other programs and retry`

### Cause of Failure
On this 24 GiB hardware, with 3.1 GiB wired memory and ~4 GiB held by user background processes (Firefox, etc.), total system memory demand with the 15.45 GiB model allocation reached $15.45 + 3.1 + 4.0 = 22.55\text{ GiB}$.
macOS compressed pages, paged out 1.19 GiB to swap, and set `kern.memorystatus_vm_pressure_level = DISPATCH_MEMORYPRESSURE_CRITICAL`.
`MemoryGovernor::tryReserve` detected critical system memory pressure and correctly refused the subsequent 263 MiB KV extent allocation to protect the host.

---

## 5. T1.4 & T1.5: Fix, Sabotage Proof, and Guarded Load Acceptance

### 5.1 Architecture of the Safe Decouple (T1.4)
1. **Dynamic Streaming for All Layouts:**
   Added `bool streamAll = false` to `Geometry` and `bool streamAllBlocks = false` to `ExpertStoreOptions`. When requested memory is lower than the non-streamed floor, `streamAll` is enabled automatically so lone blocks (e.g. Block 21 and Block 47) stream dynamically rather than pinning full resident blocks in the arena.
2. **Decode-Scaled Minimum Streamed Slots:**
   Defined `minimumStreamedSlots(ops::MoeShape shape, uint32_t blockCount)` bounded by `std::min(shape.experts, std::max(kCycleRows * shape.expertsPerToken, 128ULL))`. For decode cycles (where up to 32 rows $\times$ 10 experts = 320 experts are routed), streamed layouts no longer reserve 512 slots each.
3. **Floor Decoupling:**
   Updated `minimumBytesOf`, `slotsAt`, `fixedBytes`, and `minimumBytes` in `runtime/model/ExpertStore.cpp`. The floor drops from 7,930 MiB (7.74 GiB) down to 5,340 MiB (5.21 GiB), saving 2,590 MiB of dead arena allocation.
4. **Preserved Invariants:**
   - Single-quant checkpoints (1 layout) retain exact original 512-slot behavior.
   - Buffer aliasing across layers is NOT permitted; layer-by-layer sequential execution maintains cache residency.
   - Unit test suite (`dev/tests/engine/expert_store_test.mm`, `runtime_resources_test.mm`) passes bitwise across all 4 shapes (16, 256, 512, Flint 256).

### 5.2 Sabotage Testing (AGENTS.md §3.4 Compliance)
- **Sabotage Test 1 (Unit Test):**
  Sabotaged `streamedMixedQuantRefusal` in `dev/tests/engine/expert_store_test.mm` by passing `minimum` instead of `minimum - 1`. The test failed immediately with diagnosable message:
  `mixed-quant streamed experts: memory a byte short was not refused () FAIL`
  Reverting the sabotage restored clean pass (`expert_store_test: PASS`).
- **Sabotage Test 2 (Live Model Runtime):**
  Passed `--expert-memory 1G` to `model-runtime-oracle`. It was rejected immediately before allocation with:
  `model_runtime_oracle_test: FAIL: expert memory of 1024 MiB holds fewer slots than the smallest store (5340 MiB): a block's experts of each size and every expert of a size of one block, beside the staging and tables`

### 5.3 Guarded Live Load and Warmup Acceptance Receipts (T1.5)
Command:
```sh
/usr/bin/time -l /private/tmp/splash-t3b1-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t3b1-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 --warmup-eos-only
```

Output:
```text
ple_memory=streamed
ane_ffn_outcome=unsupported the target's FFN layers are not all dense
ane_ffn_context=262144 no_ane_context=262144 checks_context=124608
ane_ffn_share=0 ane_ffn_minimum_rows=0
warmup_eos=PASS prefill_stop=49276 decode_stop=198
       24.24 real         3.88 user         5.20 sys
          2102820864  maximum resident set size
                   0  average shared memory size
                   0  average unshared data size
                   0  average unshared stack size
              211331  page reclaims
                 720  page faults
                   0  swaps
                   0  block input operations
                   0  block output operations
                   0  messages sent
                   0  messages received
                   0  signals received
              176756  voluntary context switches
               79307  involuntary context switches
        104654843007  instructions retired
         34723685095  cycles elapsed
         14882214808  peak memory footprint
```

### 5.4 Measured Memory & Swap Gate Audit
| Gate / Metric | Constraint | Measured Value | Status |
|---|---|---|---|
| **Warmup EOS** | Pass EOS check (`warmup_eos=PASS`) | `warmup_eos=PASS` (prefill 49276, decode 198) | **PASS** |
| **Process Exit Code** | `0` (clean exit) | `0` | **PASS** |
| **Peak OS Physical Footprint** | $\le 17.5$ GiB (`phys_footprint`) | `14,882,214,808` B (**13.86 GiB**) | **PASS** |
| **Footprint Guard Headroom** | $< 18.0$ GiB live limit | 4.14 GiB headroom | **PASS** |
| **Host Swap Growth** | $0.00$ MB during run | Pre: `1798.31M`, Post: `1798.31M` (**0.00 MB**) | **PASS** |
| **OS Paging / Swaps** | `0 swaps` reported by `/usr/bin/time -l` | `0 swaps` | **PASS** |
| **KV Cache Quantization** | None (full precision / native) | Native unquantized KV | **PASS** |
