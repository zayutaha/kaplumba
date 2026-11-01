# T1.3 — Guarded Native Load, Memory Breakdown, and Sizing Proof

> **Status for the no-KV-quantization target:** the historical 13.86 GiB receipt below is int8-KV diagnostic only. A later clean BF16-KV/FP32-state warmup at 5,500 MiB completed at 13.93 GiB with no positive host swap delta, and the 1 GiB refusal boundary passed; T1.5 is closed for load/warmup. Two earlier 5,500 MiB runs did grow host swap (+76.93/+66.63 MB), so keep per-run swap checks in T3d and do not attribute those deltas to cache size. The live `footprint`/`vmmap` run overlapped the guard and is observer-perturbed (§5.6). No speed result is established.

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

## 5.5 BF16 KV Guarded Warmup Rerun (2026-11-01)

This rerun used the clean T1.6b oracle build and the same resolved IQ3_S model, with explicit `--kv-format bf16 --state-format fp32`. It is the valid no-KV-quantization load diagnostic. The warmup completed and the process footprint stayed within both the 17.5 GiB task cap and 18 GiB live guard, but the system-wide zero-swap-growth condition did not pass.

Command:

```sh
/usr/bin/time -l /private/tmp/splash-t1-6b-oracle-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t1-6b-oracle-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 \
  --kv-format bf16 --state-format fp32 --warmup-eos-only
```

Receipt: `/private/tmp/iq3-t15b-bf16-20261101.log`.

| Gate / Metric | Required | Observed | Result |
|---|---:|---:|---|
| Warmup and exit | `warmup_eos=PASS`, exit 0 | `warmup_eos=PASS`, exit 0, 24.48 s | Pass |
| Peak OS physical footprint | ≤17.5 GiB | 15,020,151,656 bytes (**13.99 GiB**) | Pass |
| Live footprint limit | <18 GiB | 13.99 GiB | Pass |
| Process page-outs (`/usr/bin/time -l`) | 0 | 0 | Pass |
| System-wide swap growth | 0 | 2,106.69M → 2,183.62M (**+76.93 MB**) | **Fail** |
| KV format | BF16, no KV quantization | Explicit `bf16`; state `fp32` | Pass |

The swap counter is host-wide and does not identify which process caused the change. Do not attribute the +76.93 MB solely to Splash. The separately timed same-format `--expert-memory 1G` boundary probe failed before model allocation at the expected 5,340 MiB minimum; it exited 1 in 0.09 s, peaked at 56.6 MiB, and system swap remained 2,183.62M (`/private/tmp/iq3-t15b-boundary-bf16-20261101.log`). The user later selected INT8 KV; these BF16 warmups remain historical sizing diagnostics. Zero system-wide swap growth is required on acceptance runs, not a condition for recording a diagnostic warmup.

An uninstrumented repeat used the same command, model and settings. It again completed `warmup_eos=PASS` in 24.58 s at `15,019,054,048` bytes (**13.99 GiB**), while host swap rose from `2,159.62M` to `2,226.25M` (**+66.63 MB**). `/usr/bin/time -l` again printed `0 swaps`; this does not prove no process pages were swapped (see §5.6). Receipt: `/private/tmp/iq3-t15b-bf16-repeat-20261101.log`; swap brackets: `/private/tmp/iq3-t15b-repeat-pre-swap.txt` and `/private/tmp/iq3-t15b-footprint-pre-swap.txt` (the second pre-read for the later diagnostic run).

## 5.6 Observer-Perturbed Process-Swap Inspection

Local macOS `man 2 getrusage` defines `ru_nswap` as “the number of times a process was swapped out of main memory”; it is not a per-page swap-out counter. During a third BF16 warmup, live `footprint --swapped --wired` inspection of the **model PID** reported approximately `157 MB` in its `Dirty (Swapped)` column, and `vmmap -summary` reported `171.0M` swapped writable-region bytes. The initial wrapper-only sample was invalid because it inspected `/usr/bin/time` rather than the model child.

That run then ended with `fatal: model process footprint guard tripped`; `/usr/bin/time -l` reported a peak of `14,201,541,528` bytes and the host swap counter was unchanged at `2,226.25M`. The inspected model was below the guard's 18 GiB limit at that reported peak, but the guard emits no reason and can also trip on sample failure or stale sampling (>250 ms). Since the external `footprint`/`vmmap` calls ran during the guarded process, they may have perturbed scheduling; the run is **not acceptance evidence** and does not establish why the guard tripped. Do not use the `0 swaps` field to claim process pages stayed resident.

Receipts: `/private/tmp/iq3-t15b-footprint-process-correct-20261101.log`, `/private/tmp/iq3-t15b-vmmap-correct-20261101.log`, `/private/tmp/iq3-t15b-footprint-model-20261101.log`, `/private/tmp/iq3-t15b-footprint-pre-swap.txt`, `/private/tmp/iq3-t15b-footprint-post-swap.txt`. The same-format `--expert-memory 1G` boundary probe exited 1 before model allocation, at the expected 5,340 MiB floor and with no swap delta; this validates that refusal boundary only.

## 5.7 BF16 Expert-Memory Capacity Sweep

To test whether the 5,500 MiB setting caused the earlier positive host swap deltas, the same guarded `--warmup-eos-only` run was repeated at 5,350, 5,400, 5,450 and 5,500 MiB, always with `--kv-format bf16 --state-format fp32`, `--ple-memory 32M`, and the same resolved IQ3_S model. No external memory inspection ran during these processes. Every run completed `warmup_eos=PASS` and exited 0.

| Expert-memory cap | Peak `phys_footprint` | Run duration | Host swap before → after | Outcome |
|---:|---:|---:|---:|---|
| 5,350 MiB | 14,812,402,632 B (13.79 GiB) | 26.22 s | 2,186.25M → 2,186.25M | Pass |
| 5,350 MiB | 14,761,333,632 B (13.75 GiB) | 26.32 s | 2,186.25M → 2,182.38M | Pass |
| 5,400 MiB | 14,846,022,624 B (13.83 GiB) | 26.10 s | 2,182.38M → 2,182.38M | Pass |
| 5,400 MiB | 14,394,692,600 B (13.40 GiB) | 25.96 s | 2,182.38M → 2,094.38M | Pass |
| 5,450 MiB | 14,494,766,048 B (13.50 GiB) | 25.77 s | 2,182.38M → 2,182.38M | Pass |
| 5,450 MiB | 14,876,119,936 B (13.85 GiB) | 26.21 s | 2,086.38M → 2,070.38M | Pass |
| 5,500 MiB | 14,957,499,336 B (13.93 GiB) | 25.96 s | 2,070.38M → 2,062.38M | Pass |

The earlier two 5,500 MiB warmups grew host swap, while the settled-host 5,500 MiB run decreased it. Since the baseline also moved over time and peak footprint varied by roughly 0.5 GiB at the same setting, these results do **not** establish a cache-capacity threshold or prove that 5,350 MiB is safer. Keep 5,500 MiB for T3d to preserve cache capacity, and record swap/footprint on each real chat run. The missing `host-step.metallib` warning appeared in the oracle harness and makes these durations unsuitable for performance comparison.

Receipts are in `/private/tmp/iq3-t15c-*.log`; each run's pre-swap snapshot is in the matching `/private/tmp/iq3-t15c-*-pre-swap.txt` file.

## 5.8 Explicit INT8 KV Warmup (2026-11-01)

After the user explicitly selected 8-bit KV for the working path, the clean T2.4a.4.1 oracle build was run with explicit INT8 KV and FP32 recurrent state. This revalidates loadability on the target format; it does not establish chat throughput or zero-swap acceptance.

Command:

```sh
/usr/bin/time -l /private/tmp/splash-t24a41-build/engine-tests/model-runtime-oracle \
  /private/tmp/splash-t24a41-build/splash.metallib \
  '/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3' \
  --expert-memory 5500M --ple-memory 32M --max-context 8192 \
  --kv-format int8 --state-format fp32 --warmup-eos-only
```

Receipt: `/private/tmp/iq3-t17-int8-20261101.log`.

| Gate / metric | Observed | Result |
|---|---:|---|
| Warmup and exit | `warmup_eos=PASS`, exit 0, 25.81 s | Pass |
| Peak process physical footprint | `14,805,914,568` B (13.79 GiB) | Below 17.5 GiB |
| Live 18 GiB guard | No trip | Pass |
| Host-wide swap | `2,303.69M→2,521.62M` (+217.93 MB) | Growth observed; attribution unknown |
| `time -l` process `swaps` | 0 | Not a per-page-out counter |
| KV/recurrent state | Explicit INT8 / FP32 | Pass |

The oracle emitted a warning that `host-step.metallib` was missing, so this duration is not a throughput measurement. No external footprint inspection ran while the model process was active. This diagnostic confirms load/warmup under the live guard, but the host-wide swap increase remains material and zero swap growth must be demonstrated for acceptance runs.
