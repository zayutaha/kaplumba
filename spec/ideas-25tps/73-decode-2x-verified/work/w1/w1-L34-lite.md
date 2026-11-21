# w1-L34-lite — L34 (information bound) / stance literature

Sources used: `FACTS.md` lines as cited; `LENSES.md:81-82` (L34), `LENSES.md:11-13` (literature stance),
`README.md:28-30` and `FACTS.md:111-122` (dead), `72-sixteen-live-tests/tasks.md:23-25` (SSD ceiling).
No model run, no build, no file outside this report. Numbers are MEASURED where FACTS marks them so,
DERIVED where I do arithmetic on them, GUESS where flagged.

**Headline answer to L34 (DERIVED from FACTS.md:36-38, 128-149):** 2x is *not* reachable by caching alone —
Belady@2362 → ~254 MB/token → ~19.7 tok/s (FACTS.md:36-38), and the frame's Belady lever gives 19.0
(FACTS.md:143), both below 24.4. But bytes/token is not the binding term: at BASE 472.6 MB/token
(FACTS.md:14), the frame hits 24.4 only if h=1, R=6.69 and f≈0.45 are achieved simultaneously —
then the required MB/token is 499 (FACTS.md:144-145), i.e. current bytes already suffice. So the
information bound is satisfied; the open question is the *uncalibrated* terms h and f (FACTS.md:136-137).

### IDEA 1 — "Batched-Belady" offline feasibility certificate (OPT + row-union)
- lens / stance: L34 / literature (Belady 1966 OPT; batched-request caching bound; MoE-Infinity SOSP'23
  "expert activation matrix" for the data layout; Sequoia 2024 for the τ side of the product).
- mechanism: From `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers × 8 rows × 11 routes, FACTS.md:101-103),
  build each cycle's **union** of expert slots over active verify rows (the real read set — FACTS.md:79),
  then run offline OPT (Belady) over the 2362-slot shared pool to get the minimum cache-fill count per
  cycle. Convert to MIN bytes/cycle = fills × avg read 2.405 MB (FACTS.md:70), then through the frame
  (FACTS.md:131-132) to a hard tok/s ceiling. Do it both per-layer-partitioned and shared-pool; report
  the gap. This is analysis only — it changes no code and emits a certificate.
- exact because: no engine change; Belady is the optimal offline policy for a fixed cache size, so
  its miss count is a true lower bound on misses for any exact replacement policy at 2362 slots. The
  row-union step only *reduces* the bound (one read serves several rows), so it stays a bound.
- memory delta: 0 (offline script over a JSONL file; no model).
- gain arithmetic: FACTS Belady 74.2% hit → 105.5 reads/token → 254 MB/token → 19.7 tok/s
  (DERIVED, FACTS.md:36-38); frame Belady lever 19.0 tok/s (FACTS.md:143). Row-union can only raise
  this ceiling; the question is whether it reaches the 499 MB/token / 24.4 threshold. With h=1,
  R=6.69, f=0.30 and B=971 MB/cycle (FACTS.md:15), wall = 971×0.70/6690×1000 = 101.5 ms →
  20.2 tok/s (DERIVED, matches frame 20.3 at FACTS.md:139). Adding f=0.45 → 79.8 ms → 25.7 tok/s
  (DERIVED). So the certificate must be compared against f, not against BASE alone.
- dead-list check: closest is the Belady/LRFU cache sims (FACTS.md:90-95) and replacement kills
  (FACTS.md:115). Changed condition: this is a *certificate*, not a policy, and it uses the row-union
  read set plus the page-cache/overlap frame — the prior sims stopped at a hit-rate percentage. No
  re-proposal of a replacement policy is made.
- cheapest offline test: stream the JSONL, compute per-cycle union sets and OPT fills, feed the frame;
  sabotage by substituting random eviction — the random count must exceed OPT (sanity), and a
  no-union (sum-over-rows) variant must be ≥ the union bound. Data + ~100 lines python3, no model.
- confidence: high that it is computable and decisive; low on the numeric outcome until run.

### IDEA 2 — Lossless field-entropy coding of expert streams (beat zstd without changing weights)
- lens / stance: L34 / literature (DeepCABAC lossless mode / entropy-coded quantization indices;
  contrast QMoE which is lossy and therefore out of bounds).
- mechanism: The IQ2_S/IQ3_S/IQ4_XS gate/up and Q2_0/IQ4_NL down pieces (FACTS.md:68-69) are stored
  as codebook-grid indices + signs + scales. Code each field with its own probability table derived
  from the on-disk codebook distribution (arithmetic/range coding), decode inside the existing
  staging→arena repack kernel. The recovered index/scale values are bit-identical to today's; only
  the SSD/on-disk representation shrinks. This attacks bytes-per-miss, lowering the same bound that
  Belady can only approach from above.
- exact because: a lossless recode of the same quantized integers → identical dequantized weights →
  identical matvec → identical logits; sampling distribution unchanged. No quantisation change.
- memory delta: 0 to −small (a few KB of tables in the repack path); total stays ≤10.7 GB. Smaller
  reads also reduce staging pressure, not grow it.
- gain arithmetic: B=971 MB/cycle at BASE (FACTS.md:15); expert reads dominate the 650.76 GB
  (FACTS.md:13). With h=1, R=6.69, f=0.301: wall = B×0.699/6690×1000 ms. Need ≤84.2 ms
  (1000×2.055/24.4) → B ≤ 805 MB/cycle = −17% total bytes; if only expert bytes shrink, that is
  ≈−19% on the expert stream (DERIVED). GUESS: field-wise entropy coding recovers 10-25% on
  non-uniform 3-bit grids; the real number must come from the offline entropy measurement in the
  test below. At −20% total: wall 81.2 ms → 25.3 tok/s (DERIVED).
- dead-list check: closest is generic zstd (README.md:28, FACTS.md:119) — killed because it did not
  pay. Changed condition: per-field probability models keyed to the codebook, not a generic byte
  compressor; zstd cannot exploit grid-index alphabet skew. L04 explicitly leaves field-wise coding
  open (LENSES.md:64). Not a quantisation change, so it does not hit the "no quant change" rule.
- cheapest offline test: sample ≤2 GB of the model file (`~/.kaplumba/models/...`), compute per-field
  empirical Shannon entropy vs the fixed bit widths; DERIVE the compression ratio and compare to
  the −19% gate. No model load. If entropy ratio <1.19, kill.
- confidence: med — mechanism sound and exact, but the offline entropy number is unmeasured and the
  repack-kernel integration is nontrivial.

### IDEA 3 — "Expert-wise pipelining" to buy h=1 (hide fixed GPU+host time under reads)
- lens / stance: L34 / literature (fMoE 2024 fine-grained expert offloading with expert-wise
  pipelining; PowerInfer-2 OSDI'24 fetch/compute overlap on flash; ExpertFlow 2024 scheduling).
- mechanism: Reorder each decode cycle so the fixed 32.73 ms GPU+host work (G, FACTS.md:131) issues
  its reads first and spends its own latency on dense/router/GDN kernels while those reads are in
  flight — a fixed-order, read-driven pipeline, not a lookahead chain. Because the combine order is
  fixed and every expert is still fetched, outputs are unchanged. This targets h, which FACTS marks
  the largest uncalibrated lever (FACTS.md:136-137); it is the term that, with R and f, decides
  whether 24.4 is reachable at today's bytes.
- exact because: pure scheduling of the same reads and the same kernels with the same reduction
  order; no token, probability, expert or arithmetic is altered.
- memory delta: 0 (reuses existing staging/arena; maybe a few queue entries).
- gain arithmetic: FACTS frame levers h=1 = 14.7 tok/s, h=1+R6.69 = 20.3, h=1+R6.69−12.4% =
  23.1 (FACTS.md:137-142). So h alone is NOT enough; the point is that h=1 is a prerequisite for
  the 499 MB/token threshold to apply (FACTS.md:144-145). Gain conditional on combining with Idea 2
  or f≈0.45; standalone gain capped at ~+2.5 tok/s over BASE (14.7 vs 12.19, DERIVED from
  FACTS.md:137 and FACTS.md:12).
- dead-list check: closest kills are "deeper lookahead chain / cross-layer pipelining" (FACTS.md:116)
  and "dispatch fusion 0.041 ms/cycle" (FACTS.md:119). Changed condition: this hides G under
  *demand* reads with a fixed combine order, not a speculative lookahead chain, and the payoff is
  the frame's h term (≈+2.5 tok/s), not the 0.041 ms/cycle of dispatch fusion. The shipped SPLASH
  slot trace can measure the idle window (FACTS.md:148-149).
- cheapest offline test: replay a cycle from the saved route trace with read-arrival timestamps;
  compute max overlap of the 32.73 ms fixed work with the read window. If the read window is shorter
  than ~33 ms/cycle, h=1 is impossible and the idea is dead. No model.
- confidence: med-low — overlap is bounded by how long reads actually take; FACTS explicitly says
  SSD busy % at 10.7 GB is unmeasured (FACTS.md:147-149), so the ceiling is unknown.
