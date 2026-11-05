# Spec: Splash SSD read ceiling (Phase 0 of the IQ3_S 42-47 tok/s effort)

## Goal
Measure, on this M4 Pro's internal SSD and the real 54.8 GB IQ3_S GGUF shard, the maximum
effective read throughput (GB/s, with per-read p50/p99 latency) for (i) Splash's current
expert-miss read pattern and (ii) better patterns (larger/contiguous reads, higher queue
depth, sorted batches), so the 42-47 tok/s target is gated by a measured number instead of the
assumed 4.8 GB/s. 42 tok/s needs about 5 GB/s effective (prose: ~550 MB of misses per cycle).

## Clarification answers (interview done by the user before this phase)
- Acceptance workload for the larger effort: normal prose decode.
- If the ceiling is too low: research further; no scope change in this phase.
- A byte-identical repacked expert file on disk is allowed later, NOT in this phase.
- This phase: no model load, no changes to the Splash source, no downloads, no changes to `reference/`.

## Non-goals / restrictions
- No Python; the benchmark is a single C file (clang).
- No model process may run during measurement (it would invalidate both).
- Buffers < 1 GiB total. Nothing written to the SSD (read-only open of the GGUF).
- No claim without a sabotage check that the harness can fail (AGENTS section 3).

## Requirements
R1. Parse the GGUF header itself; compute each expert's 3 byte ranges (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, 512 experts, 48 layers) from real offsets.
R2. Workloads on the real shard, experts uniform over layers x 512, fixed seed:
 a. `today`: 3 separate preads per expert in bursts of N in {2,4,8,16} experts, 32 threads, barrier between bursts.
 b. `sweep`: contiguous random aligned reads of 256K,512K,1,2,4,8 MB at QD (threads) 1,2,4,8,16,32,64, no barriers.
 c. `sorted`: per burst all 3N ranges issued sorted by offset.
 d. `repack2M`: bursts of N contiguous 2 MB reads (simulates an expert-contiguous repacked file).
R3. Each config with F_NOCACHE on and off. Cache is defeated by only reading ranges with no resident page (mincore on an mmap of the file; rejected picks counted). 16 KiB-aligned destination buffers; pthreads + pread.
R4. Each config >= 3 s and >= 2 GB; full sweep repeated 3x, interleaved; report median and min/max.
R5. Output markdown table and CSV: GB/s (decimal), p50/p99 per-read latency.
R6. Record PhysMem, swap, thermal before/after; confirm no model process is running.
R7. Harness sanity: bytes read == requested, content equals mmap content, cached re-read gives impossible numbers, sabotaged short read is flagged.
R8. Verdict: max realistic GB/s for today's pattern and for the best batched/2 MB pattern; gate "is >= 4.5 GB/s achievable"; required QD/size.

## Acceptance criteria
A1. CSV + table committed under `evidence/`. A2. Sanity results (R7) recorded. A3. Verdict in `implementation_notes.md` with numbers. A4. dispatch_io is optional and was not required.

## Open questions
None. (Cache-on mode only covers a subset of the sweep: sizes 512K/2M/8M x QD 1/4/16/64, since cache-on can only read never-cached pages.)

## Acceptance result (2026-11-05)
A1-A3 met (evidence/, implementation_notes.md). Gate "is >= 4.5 GB/s achievable": **NO on the existing, fragmented shard** (max 4.25 GB/s; today's pattern 3.2-3.4). **YES on a freshly written contiguous copy** (5.1-5.9 GB/s at 2-8 MB reads, QD 2-4; first-minutes transient 6.5-6.8). Cause is file placement (avg 0.2-0.4 MiB extents), not access pattern, QoS or API.

## T-small-repack addendum (2026-11-05, T6-T9): small fresh copy, two layouts
12 layers (every 4th, 12.14 GB) copied to `~/.kaplumba/scratch-repack-test/` as orig_layout.bin and repacked.bin (byte-verified, avg extent ~10 MiB vs 0.2-0.4 MiB). Full results: `evidence/small-repack.md`.
- (i) Defragmentation alone, same 3-reads-per-expert pattern, one layer-set at a time: 4.36 GB/s aged (4.44 fresh) vs 3.09 on the fragmented shard = **+41%, but just under 4.5**. With 2 layer-sets in flight: 4.93 aged -> gate met.
- (ii) Repacked (1 read per expert): 4.37 aged (4.42 fresh); pipe2 4.80; pipe4 5.03. **B/A on the clean file = 1.00x (pipe2 0.97x): the >= 1.3x repack benefit is NOT there.** Raw sweep: 1-expert contiguous reads reach 5.4 GB/s at >= 2 in flight vs 4.6 for 3-read experts (1.17x); at 1 in flight repacked is worse.
- (iii) Best realistic ~5.0 GB/s aged -> I/O-only ceiling 20.9 tok/s at 240 MB/token, 41.8 tok/s at 120 MB/token (4.4 GB/s: 18.3 / 36.7). Raw ceiling 5.4-5.7 aged (6.6-6.8 fresh).
- Fresh-write inflation: raw sweep 6.6-6.8 fresh -> 5.4-5.7 aged (-18%); trace replay barely changes (4.44 -> 4.36).
