# Spec 85 — T3r: fewer physical bytes per token, lossless (research, no runs)

Scope: read-only. No model, server, gpujob, build or code edit. One sample read of 33.4 MB from the GGUF.
Labels: **MEASURED** (number from a run in this task), **DERIVED** (arithmetic on MEASURED/cited inputs),
**GUESS** (no number behind it). Paths are absolute or repo-relative to `/Users/zayaantaha/coding/kaplumba/`.
Scratch scripts (not in the repo): `/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/d42258a6-b389-4a17-bb74-0024121676bd/scratchpad/t3r/` (`gguf_index.py`, `sample.py`, `entropy.py`, `sample.bin`, `sample_meta.json`).

## 0. Verdict

**NO-GO.** Lossless recoding of routed-expert bytes saves about **1%** of SSD bytes. The best case is about **+0.1 tok/s** (11.35 → ~11.46), and decompress CPU cost eats part of that. 18 tok/s needs +59%. This lever cannot reach the goal.

```text
bytes on SSD per expert slice (MEASURED, 50 random slices, 33.4 MB):
  raw            ████████████████████████████████████████  1.000
  zstd -1 / -3   ███████████████████████████████████████▌  0.991  (-0.9%)
  order-0 ideal  ███████████████████████████████████████▌  0.995  (-0.5%, upper bound for byte coders)
  IQ3_S fields   ~0.985 on IQ3_S only (17% of bytes) -> ~0.997 overall (DERIVED)

tok/s at 1% fewer bytes (DERIVED): 11.35 -> 11.46 (+0.1), before decompress cost
goal:                              18.0  (+59%)
```

## 1. Compressibility of routed-expert bytes (item 1)

### 1a. The file and its layout (MEASURED)

- Model: `/Users/zayaantaha/.kaplumba/models/splash-iq3-abliterated/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-0000{1,2}-of-00002.gguf`. The `splash-iq3/` names are symlinks to these (`ls -la` in `~/.kaplumba/models/splash-iq3`).
- Shard 1 (55.1 GB) holds all 1,223 tensors and all 144 `ffn_{gate,up,down}_exps` tensors. Shard 2 (28.8 GB) holds one tensor (`output`). Experts are 512 per layer, shape `[2560, 640, 512]` or `[640, 2560, 512]`, so an expert is contiguous.
- The expert quantisation is a **mix, not pure IQ3_S**, per layer and projection: IQ3_XXS (type 18), IQ3_S (21), IQ2_S (22), IQ4_NL (20), IQ4_XS (23), Q2_0 (42). Counts of tensors: gate/up have 17/10/20/1 of types 18/21/22/23, down has 39 IQ4_NL and 9 Q2_0 (`scratchpad/t3r/idx1.json`, parsed by `gguf_index.py`).
- Block layouts used for the offsets: `~/.kaplumba/dev/wt-85-ssd/runtime/metal/abi/QuantFormat.h:150-162` (IQ3_S 110 B / 256 weights, IQ3_XXS 98 B, IQ2_S 82 B, IQ4_NL 18 B / 32, IQ4_XS 136 B / 256, Q2_0 18 B / 64).
- The engine repacks these bytes at load (`QuantFormat.h:20-40`), so disk bytes are GGUF-native. A lossless recode would be decoded before the repack, and the GPU would see identical bits.

### 1b. Sample (MEASURED)

- 50 random (tensor, expert) slices from the 144 expert tensors, seed 85. Each slice is one projection of one expert, about 0.7 MB (`sample.py`). Total **33,369,600 B** read, under the 200 MB limit. Mix: IQ3_XXS 12, IQ2_S 15, IQ4_NL 10, IQ3_S 8, Q2_0 3, IQ4_XS 2.
- Note: the task text said "50 experts". I read 50 projection slices, which is about 17 experts × 3 projections. Same bytes.

### 1c. Ratios (MEASURED on the whole sample)

| Coder | Output bytes | Ratio | Saving |
|---|---:|---:|---:|
| zstd -1 | 33,056,012 | 0.9906 | 0.94% |
| zstd -3 | 33,080,099 | 0.9913 | 0.87% |
| zstd -19 | 33,023,738 | 0.9896 | 1.04% |
| lz4 -1 | 33,369,647 | 1.0000 | 0% |
| order-0 Shannon bound (all bytes) | — | 0.9953 | 0.47% |

Per type, zstd -3 (concatenated slices of that type): IQ4_NL 0.983, IQ3_S 1.000, IQ3_XXS 0.999, IQ2_S 1.000, Q2_0 0.909, IQ4_XS 0.991. Q2_0 is the only type with real redundancy, and it is 4% of the bytes.

### 1d. Per-field split (MEASURED on the 8 IQ3_S slices, 51,200 blocks, `entropy.py`)

IQ3_S block = d (2 B), qs (64 B), qh (8 B), signs (32 B), scales (4 B) = 110 B (`QuantFormat.h:157`).

| Field | Share of IQ3_S bytes | zstd -3 ratio | Order-0 ratio |
|---|---:|---:|---:|
| d (fp16 scale) | 1.8% | 0.741 | 0.738 |
| qs (grid index) | 58.5% | 1.000 | 0.985 |
| qh (index bits) | 7.3% | 0.959 | 0.956 |
| signs | 29.2% | 1.000 | 1.000 |
| scales | 3.7% | 0.804 | 0.796 |
| **Field split total (zstd -3)** | 100% | **0.985** | — |

- The qs and signs fields are at entropy (ratio 1.000). Only d and scales compress, and they are 5.5% of IQ3_S bytes. Field-aware coding of all IQ3_S bytes gives about 1.5% of IQ3_S, which is about 0.25% of all expert bytes (DERIVED, IQ3_S = 17% of sample bytes).
- The task's "per-field split" idea therefore adds about 0.25% over zstd on the whole file. It does not change the verdict.

### 1e. Decompress cost (MEASURED, `zstd -b1`, sample, one core)

| Coder | Compress | Decompress |
|---|---:|---:|
| zstd -1 | 4,215–4,237 MB/s | 4,756–4,788 MB/s |
| zstd -3 | 2,618 MB/s | 5,006 MB/s |

- SSD rate while busy: 4.25 GB/s (T1r `research/t1r-report.md:50`), 5.42 GB/s physical while busy in T2c (`spec/ideas-25tps/85-ssd-saturation/implementation_notes.md:23-34`; `out/t2c/report.md` table).
- Per cycle (DERIVED): 1,456 MB physical (T2c) at 4.76 GB/s decompress takes **306 ms of one core**. The T2c cycle wall is 248 ms (MEASURED). So decompress needs about 1.3 cores busy for the whole cycle, spread across reader threads, while those threads already wait on SSD.
- Per piece: a 0.7 MB slice decompresses in ~0.15 ms, and its SSD read takes ~0.16 ms at 4.25 GB/s. The two are the same size, so decompress would sit on the read path unless pipelined across readers. This adds latency at every demand read (DERIVED).
- Memory: a fixed decode scratch (one slice per reader) fits the budget. No memory increase is needed (GUESS; not built).

## 2. Prior work (item 2)

| Source | What it measured | Verdict |
|---|---|---|
| `spec/ideas-25tps/47-cache-99-bound/spec.md:23` | zstd -19 --long=27 saves 3.9%, xz -9e 3.5% on a 256 MB sample; "7.83 bits/byte" | Conflicts with my 1.0% (MEASURED). Different sample, probably the pre-spec-82 packed layout. Not reproducible from the files present. Treat as unreconciled. Even 3.9% would give ~+0.4 tok/s. |
| `spec/ideas-25tps/64-radical-prefill-tests/x1-report.md:7` | Apple Compression, zlib/LZFSE after byte shuffle: weighted c = **1.0091×** (ratio 0.991) | Agrees with my 0.9906 (MEASURED there). Round trip bit-exact. Read-side: LZFSE decode ~7.7 GB/s total with CPU load. |
| `spec/ideas-25tps/README.md:28`, `spec/ideas-25tps/SESSION-2026-11-15-insights.md:57` | "zstd ≤3% — dead" | Dead, consistent with this measurement. |
| `spec/ideas-25tps/58-prefill-800-exact/ane_prefill.md:93-103` | ANE decompress to FP16 | Rejected: +3.5–6 GB memory. Not the same as lossless recode to disk. |
| `spec/ideas-25tps/73-decode-2x-verified/LENSES.md:41-42` | L04: lossless recode, "does zstd failure rule out field-wise coding?" | Answered here: field-wise gains ~0.25% overall. |
| `spec/ideas-25tps/73-decode-2x-verified/PLAN-BEST-EXACT.md:19` | "compression (spec bars it, ≈0.7% ceiling)" | Consistent with this measurement. |
| `spec/ideas-25tps/61-decode-one-command-buffer/agy-crazy.md:30-31` | Lossless 5-bit exponent packing of non-expert weights: −380 MB resident | Not evaluated here. It is resident, not SSD. Separate idea; not in scope for bytes/token. |
| Memory `model-files-layout.md`; `spec/ideas-25tps/82-slim-gguf-holes/spec.md` | Packed `experts.idx` was never hit (0/73,728 lookups); the engine reads the GGUF. Packed file deleted 2026-11-22 | No hidden packed copy to compress. Only the GGUF is read. |
| `spec/ideas-25tps/83-fused-gate-up-gguf/` | Fused gate+up GGUF test | Layout change, not bytes. Check its notes for the measured tok/s before reusing. |

Grep for "compress|zstd|lz4|entropy" across `spec/ideas-25tps/*.md` found the hits above only.

## 3. Speculative bytes (item 3)

- **Physical bytes (MEASURED):** 1,456 MB/cycle, of which **389.7 MB (26.8%) speculative** (T2c, 60 cycles; `spec/ideas-25tps/85-ssd-saturation/implementation_notes.md:31-33`; `~/.kaplumba/dev/wt-85-ssd/out/t2c/report.md`).
- **Used fraction (not measured in any spec for the 10.7 GB config):** GUESS that about 20% of the 390 MB is unused, from the nearest measured ratio:
  - spec 38 (cap-4 era): unused spec **39.9 of 212.8 MB/token = 18.8%** (`spec/ideas-25tps/38-precise-prefetch-95/implementation_notes.md:22`). Scorer threshold 0.35 cut it to 25.6 MB/token (−6.4 MB/token, total 212.8 → 208.0), with tok/s unchanged (−3%, inside spread; line 47).
  - spec 84 M3 (`PREFETCH_LIMIT=4`, `READ_AHEAD=bounded:4`): unused prefetch **83.4 → 36.8 GB (−56%)** over the four-turn run (`spec/ideas-25tps/84-max-exact-14tps/implementation_notes.md:29-35`). Total bytes were not printed, so no fraction.
  - spec 41 (Phase A): demand 99% needed (`spec/ideas-25tps/41-lost-and-duplicate-reads/implementation_notes.md`, cited in T1r §2).
- **Tighter prefetch:** already measured. Scorer 0.35 and cap-4 both cut unused bytes without a tok/s change (spec 38 line 47). Cap-3 with 3 readers lost (10.60 vs 12.11; spec 84 T18). **Conclusion:** cutting wasted bytes does not move tok/s much here. That contradicts the simple "tok/s ∝ 1/bytes" model, so my derived numbers below are upper bounds.
- **Duplicate suspicion:** spec 47 dedup (`evidence/dedup.c`, 2.1 GB sample): non-zero duplicate blocks at 64 KB granularity = **0**. No dedup gain (MEASURED, prior).

## 4. Other exact ways to cut physical bytes/token (item 4)

- **Dedup of identical blocks:** 0 non-zero duplicates (spec 47, above). Dead.
- **Shared experts:** the GGUF has `blk.N.ffn_*_shexp` tensors (MEASURED in `idx1.json`). They are dense, read every token, and resident (GUESS: they are part of the ~3.9 GB "target weights used every token" in spec 47 and are not an SSD read). Not a byte saving.
- **Page-cache hit raising without more memory:** the cache is already used as L2. `WEIGHT_NOCACHE=1` loses 29.7% (9.34 vs 12.11, spec 84 M13). The memory budget is 10.7 GB (`memory-must-decrease` and 10.7 GB rule), so no free cache headroom. Raising hits needs better eviction. Spec 37/38/46 measured that at ≤ +0.5 pt. Dead.
- **Lower-bit or re-quantised experts:** excluded (changes the GPU's bits, not lossless; violates the bitwise rule).

## 5. Net tok/s derivation (DERIVED)

Model: `tok/s ∝ 1 / physical bytes` at fixed duty and fixed idle. Base 11.35 tok/s (T2c flag-off median, MEASURED).

| Case | Byte ratio | tok/s before decompress cost | Net (decompress assumed fully hidden) | Net (decompress on read path) |
|---|---:|---:|---:|---:|
| zstd -1 (measured) | 0.9906 | 11.46 | **11.46** | < 11.46; GUESS 11.2–11.4 |
| order-0 ideal (upper bound) | 0.9953 | 11.40 | 11.40 | — |
| Field-aware on top of zstd (≈0.997 overall) | 0.997 | 11.38 | 11.38 | — |
| Cited spec 47 (3.9%, unreconciled) | 0.961 | 11.81 | 11.8 | — |

- Realistic net: **+0 to +0.1 tok/s**, and below 11.3 if decompress is on the read path. Spec 38's "bytes cut, tok/s flat" result says the upper bound is not reached anyway.
- Goal 18 tok/s is out of reach by this lever. Even the unreconciled 3.9% case gives ~11.8.

## 6. Conclusion and next steps

- **GO/NO-GO: NO-GO** for lossless compression of routed experts. Ratio 0.99 (MEASURED), decompress 4.8 GB/s per core (MEASURED), net ≤ +0.1 tok/s (DERIVED).
- If the user wants this anyway: the ceiling is set by zstd -1/order-0 at ~0.5–1%. Only the 3.9% number from spec 47 would matter, and it does not reproduce on the current GGUF. A one-file check would be to re-run `sample.py` against the shard and `zstd -19 --long=27` on a 256 MB sample to confirm or retire the 3.9% claim. That is still read-only.
- Not done (out of scope): a full-file recode (~51 GB write, the disk was 99% full per `model-files-layout.md`), decode-side integration, and any tok/s run.
