# T1.3 — Guarded Native Load, Memory Breakdown, and Sizing Proof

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
