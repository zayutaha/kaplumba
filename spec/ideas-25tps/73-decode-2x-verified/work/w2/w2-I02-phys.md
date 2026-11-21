verdict: KILL

killing fact (if KILL): 24.4 tok/s at fixed τ=2.055, B=971 MB/cycle, f=0.301 needs SSD rate R ≥ 13.18 GB/s, but the measured physical ceiling on this SSD is 6.69 GB/s — a hard cap of 15.3 tok/s (2× beyond physics). Also the idea's own "fast path" microbench is 3,270 MB/s = 3.27 GB/s (70-sixteen-at-10gb/ideas/SHORTLIST.md:89), which is BELOW the engine's already-measured concurrent physical rate of 4.25 GB/s at mean concurrency 6.6 (FACTS.md:160), so its claimed 1.51× cannot transfer into the engine's operating regime. — FACTS.md:86,140,160; SHORTLIST.md:89

recomputed gain (physics angle): DERIVED from FACTS.md:14,15,131-133,86,160:
  B = 472.6 MB/tok × 2.055 tok/cycle = 971.2 MB/cycle; B(1−f) = 678.9 MB.
  io = B(1−f)/R: R=4.84 → 140.3 ms (wall 173.0 → 11.88 tok/s, model); R=6.69 → 101.5 ms (wall 134.2 → 15.31 tok/s). Applying the microbench 1.51× to R gives 7.31 GB/s > physical 6.69, so it is capped — no extra gain.
  For 24.4 tok/s: wall must be 1000×2.055/24.4 = 84.22 ms → io budget = 84.22−32.73 = 51.50 ms → R = 678.9/51.50 = 13.18 GB/s = 1.97× the 6.69 ceiling. Even stacking full overlap (h=1) with R=6.69 gives only 20.25 tok/s (FACTS.md:139).
  P0 cross-check (FACTS.md:160,170): 742 physical MB/cycle at 4.25 GB/s = 175 ms busy; at 6.69 → 111 ms; +25 ms idle ≈ 136 ms → 15.1 tok/s. Consistent with the 15.3 cap. The +0.27 tok/s "byte-neutral" variant is host-overhead saving on ~106 fewer iovecs with GUESS inputs (w1-L30-phys.md:37,46) — inside the ±0.2–1.0 spread (FACTS.md:12), not a measurable gain.

what would prove it offline (if SURVIVES/UNSURE): — killed (would require R≈2× the physical SSD ceiling; no offline test can supply that). The only rescue is a different lever (bytes/token ÷2.56 or h=1 overlap); the layout itself does not move those.

notes:
- I02 is a rate (R) lever only: at unchanged B, τ, f, the SSD-rate family's entire ceiling is 15.3 tok/s (w1-L31-phys.md:13-16, w1-L30-phys.md:23). It cannot be a 2× path by construction.
- The fitted R=4.84 is not a seek limit — it reflects prefetch waste (383.5 GB prefetch, 80.8 GB unused) and page-cache f, which layout cannot fix (w1-L30-phys.md:20, FACTS.md:13,24). Multiplying the fitted R by the microbench 1.51× double-counts.
- Layout byte-neutrality is assumed, not measured here: per-projection 16 KiB padding is 0.86 GB = 1.7% (w1-L31-inte.md:10-16); removing it is ≤0.2 tok/s. The killed merge's +14% MB/tok (277→317, merge-seq-ab.md:5) has cause NOT FOUND (w1-L31-inte.md:89).
- Dead-list: this revives SPLASH_PACKED_MERGE, killed 3× MEASURED (69 ABAB 11.95/11.52 < 12.09–12.34; sampled 13.50→8.72; 60 −27%; w1-L31-arch.md:9). Claimed changed condition is only the syscall/padding, not the byte penalty.
- Evidence conflict worth flagging to coordinator: w1-L31-phys.md:45-53 says shipped projections are already source-adjacent, while SHORTLIST.md:85-88 and FACTS.md:163-165 say tensor-major with gate→up gaps of 276–452 MB and 0/24,576 merge-eligible. At most one is right; both still cap at 15.3.
