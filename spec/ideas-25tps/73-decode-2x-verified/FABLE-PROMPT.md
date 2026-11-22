# Prompt for Fable — find a new plan to speed up MoE decode on a 24 GB Mac (self-contained)

You are a systems/ML-inference expert. I need a NEW plan to make token generation (decode) of a large mixture-of-
experts model much faster on one Apple laptop, **without using more memory and without changing the model's
outputs**. A long, careful search has already killed the obvious ideas; the evidence is below. Do not re-propose a
killed idea unless you name the specific measured fact that makes your version different.

## 1. The setup
- **Hardware:** Apple M4 Pro, 20-core GPU, 24 GiB unified memory, and an internal NVMe SSD.
  - The SSD does ~4.5–4.8 GB/s for this read mix, ~6.7 GB/s at best for 2 MB reads at queue depth 4.
  - **No new or external hardware, ever** (no eGPU, external SSD, RAM, second machine, or cloud). Software on this box
    only.
- **Engine:** custom C++/Metal ("splash"). No Python in engine code.
- **Model:** Qwen3.8-Flash-Next, IQ3_S quantized MoE.
  - 48 MoE blocks, 512 experts per block, top-10 routed experts per token plus a shared expert.
  - Each expert is ≈2.1 MB in 3 projections: gate ≈0.6 MB, up ≈0.6 MB, down ≈0.9 MB (sizes vary per block: 0.46–0.92 MB).
  - All 24,576 experts total 51.15 GB in one file, `experts.bin`. It is laid out tensor-major: for each block, all 512
    downs, then all gates, then all ups, each projection 16 KiB aligned.
  - The dense weights and the drafter stay resident.
- **Speculative decoding:** a DFlash drafter proposes tokens and the target verifies them in a batch of rows each
  cycle.
  - Mean committed tokens per cycle τ ≈ 2.43, with per-position acceptance ≈0.8.
  - Verify uses up to 8 rows; sampled mode caps rows at 4.
- **Expert cache ("arena"):** 2362 slots, 4.74 GB, in 7 per-format pools.
  - Replacement policy: LRFU.
  - The engine requires ≥320 slots per pool.
  - Misses stream from `experts.bin` via pread on a pool of 8 reader threads, at about 6.6 reads in flight.
  - Reads go through the OS page cache (READ_CACHE=1).
  - The engine already does 1-layer-ahead speculative expert prefetch: 50% of read bytes are speculative and that
    prediction is 76–83% precise for the same cycle.
  - Compute already overlaps reads.
- **Memory budget:** total process footprint 10.7 GB (≈11.6 GB peak).
  - The OS file cache holds ~4.2–4.8 GB, but only ~2.5 GB of it effectively serves experts (fitted by a calibrated
    simulator).
  - Swap sits at ~2 GB from other apps.

## 2. Hard rules
1. **Exact outputs.** Greedy decoding must be token-identical, and sampling must keep the exact distribution. No
   quantization or format change, no KV-cache quantization, no lossy approximation anywhere.
2. **No memory increase.** Process footprint stays ≤10.7 GB, and wired memory, OS file cache and swap must not grow.
   Memory may be moved between parts. No mlock, and no file-backed Metal buffers used as a hidden cache.
3. **No drafter retraining.** Multi-candidate verification (several candidates per position) is allowed.
4. **Single user, single chat.** No batching across users.
5. Changing the on-disk file layout is allowed if an offline measurement proves the gain.

## 3. Measured baseline (decode, recommended sampling preset, multi-turn)
- Today: **11.4 tok/s** median (runs 10.1–11.5; earlier binary 12.2). Goal: **≥24 tok/s** (2x). Any big credible
  gain is welcome.
- **Cycle anatomy** (traced, 362 cycles):
  - cycle ≈ 200–206 ms for 2.43 tokens;
  - the SSD is busy 87–88% of the cycle at 4.1–4.25 GB/s;
  - ≈ 742–747 MB physically read per cycle; page-cache hits supply another ~27% of read bytes;
  - SSD idle 25 ms per cycle. Of that, 11 ms sits at the cycle seam (after the last block: draft, sample and
    accept run on the GPU and the next cycle's routes aren't known yet), and ≤0.9 ms per block elsewhere.
- **GPU-only floor:** ≈ 32.7 ms/cycle. So compute is not the limit; the SSD bytes are.
- **Calibrated speed model:** `tok/s = 2.43·1000 / (physical_MB/4.25 + 25.3)`. It needs ≈316 MB/cycle at today's idle
  to hit 24 tok/s, or ≈361 MB with the seam idle removed.

## 4. What is already proven NOT to work (with numbers)
- **SSD rate.** We are at ~90% of its real ceiling for this mix.
  - An expert-major file layout (3 projections adjacent): +6% only when the 3 reads are in flight together. As the
    engine issues them (projection-major order, all gates, then all ups, then all downs), the gain is 0%.
  - Merging the 3 into one 2 MB read: slower live. Also, macOS ignores F_NOCACHE for reads ≥2 MB.
- **Oracle ceiling** at today's memory: Belady (perfect future knowledge) on BOTH the arena and the page cache gives
  361.7 MB/cycle → **22.0 tok/s, still under 24**. Page-cache-only Belady gives 451 MB → 18.5.
- **Realisable cache policies** (all simulated on a calibrated trace replay, train/test split):
  - page-cache admission control (per-read F_NOCACHE): oracle −11%, realistic 0;
  - steering page-cache eviction with msync(MS_INVALIDATE) (works without root, ≈30 µs/MB): realistic 0;
  - six next-use predictors (cross-layer co-activation, reuse-interval history, n-gram of expert sets, learned
    GBDT/logistic, draft-row lookahead, hybrid): all 0% or negative. Past usage has rank correlation ≈0 with next use.
- **Horizon test.** Perfect knowledge of only the next H cycles gives H=1 → 14.5, H=2 → 15.6, H=8 → 20.3 tok/s.
  - Every realistic short-range signal is below break-even, and wrong "keep" hints hurt more than right ones help.
  - Signals measured: previous-cycle demand (precision = recall = 0.41); rejected draft rows → next cycle
    (precision 0.33, recall 0.53); engine lookahead → next cycle (precision 0.25, recall 0.10).
  - The engine's same-cycle lookahead is very accurate (ρ 0.94) but arrives only ~1.5 ms before the read.
- **Seam prefetch.** The next cycle's exact block-0 routes are known only 0.17 ms before the reads start. The draft
  runs inside the seam.
- **Small or zero levers:**
  - rebalancing slots between pools: 0 (320-slot floor);
  - moving other memory into slots: ≈0 to tiny;
  - arena victim prefers page-cache-resident experts: an upper bound of −8% bytes, ≈0 live historically;
  - deeper speculative lookahead: dead;
  - lossless recoding of expert bytes: ≈0.7% ceiling, and barred anyway;
  - exact multi-candidate verify: only the "stop on a non-chain accept" form is exact, worth 0 to +7%, unproven.
- **Earlier dead list:** shadow routing for prefetch (79–88% agreement, no tok/s gain), a token→expert table prefetch,
  more SSD readers, zstd, KQuant, drafter fine-tunes, a Markov expert predictor, more verify rows (τ saturates
  ≈2.4).
- **For reference only (rule-bends we are NOT taking):** +1 GB of cache with a perfect predictor gives 25.4 tok/s;
  +5 GB with today's policy gives ~19 tok/s.

## 5. What I want from you
Think from first principles about where the 2x could come from **given that bytes per token are pinned by cache
capacity and the SSD is near its ceiling**. Directions not yet explored deeply include:
- tokens per byte: fewer distinct experts per committed token, by changing which rows or tokens are verified
  together;
- making the seam and other GPU-bound idle time do useful SSD work, exactly;
- restructuring the decode loop or pipeline, e.g. overlapping cycle c+1's early blocks with cycle c's tail;
- exact algebraic or structural tricks in MoE evaluation that read fewer bytes;
- anything about the drafter, verify tree shape, or acceptance that raises τ without adding expert bytes;
- OS/SSD-level tricks we haven't measured.

You may challenge any measurement above if you can say exactly how it could be wrong.

Deliver:
1. Your **top 3–5 ideas, ranked**. For each one:
   - the mechanism;
   - why it is exact;
   - why it does not raise memory;
   - which number above it changes (bytes/cycle, idle ms, SSD rate or τ), and a back-of-envelope tok/s using the
     speed model in §3;
   - why it is not one of the killed ideas.
2. For the best one: a **cheap offline falsification test** (trace replay, microbenchmark or math) that would kill it
   within a day, with an explicit pass/fail threshold and a sabotage check that proves the test can fail.
3. An honest verdict: is 2x at 10.7 GB plausible at all, and if not, what is the realistic exact ceiling and which
   single rule would you bend, and at what cost?
