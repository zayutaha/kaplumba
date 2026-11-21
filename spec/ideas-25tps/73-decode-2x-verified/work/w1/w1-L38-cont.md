# L38 — Engine archaeology 1 (SPLASH_* flags off by default / untested at 10.7 GB), stance = contrarian

## Frame kill (the contrarian answer before the ideas)

For *any* off-by-default flag to deliver 2x it must be exact, already implemented, off/untested, and move a frame
lever by >20%. The frame caps every single lever (FACTS.md:137-145): h=1 → 14.7, R=6.69 → 15.3, both → 20.3,
Belady → 19.0, −12.4% unused prefetch → 13.2; even stacking h=1 + 6.69 + −12.4% = 23.1, still short of 24.4.
The FACTS number that makes archaeology impossible is **G = 32.73 ms/cycle fixed GPU+host with o ≈ 0**
(FACTS.md:131,133): closing the gap requires hiding/strengthening fixed work, and *the only shipped flag that does
that is already ON* — `SPLASH_EXPERT_EXECUTION=overlap` and `SPLASH_EXPERT_READ_CACHE=1` +
`SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` are set in `~/.kaplumba/bin/splash-chat:7,16`, along with
READ_AHEAD=baseline, DEFER_AHEAD_WAIT=1, EARLY_AHEAD=1, PREFETCH_LIMIT=10, SSD_READERS=8, AHEAD_READERS=6,
PACKED, CACHE_POLICY=lrfu (same file:9-13). So h and f are already at their production max; R is capped by the
physical 6.69 GB/s ceiling (72 D19, FACTS.md:121,86). The remaining off-by-default flags are diagnostic/trace/dump,
prefill-only, exactness-breaking (`SPLASH_GGML_ORACLE`, `SPLASH_EXPERT_ORACLE_*`, forced-slot modes), or
dead-list ideas (predictor/token-table admission, deeper lookahead chain). **The "off-by-default 2x lever" set is
empty.** The two best residual angles are below; both are rated unable to reach 2x.

### IDEA 1: A/B the unshipped SPLASH_MOE_TILE variants on the actual 10.7 GB IQ3_S layout
- lens / stance: L38 / contrarian — the one off-default flag family that touches G rather than bytes.
- mechanism: shipped config forces `SPLASH_MOE_TILE=staged` (`~/.kaplumba/bin/splash-chat:24`). `MoE.hpp:343-352`
  also implements `register`, `hybrid`, `nm`, `staged_b2`, `staged_c128`, `staged_b2_c128`. The only recorded tile win
  (2–15% on `register`) was measured on an M3 Max with Q4_K/Q2_K/IQ4_XS (`runtime/ops/MoE.hpp:335-338`), **not** on
  this M4 Pro with the shipped gate/up IQ2_S/IQ3_XXS/IQ3_S and down Q2_0/IQ4_NL (FACTS.md:68-69). Re-run the tile
  A/B on the exact production layout; change is a one-line flag, no code.
- exact because: tile choice selects a matvec kernel implementation only — same weights, same selected experts,
  same repack; `SPLASH_SPLIT_INVARIANT=1` is already shipped (`splash-chat:53`) to make reductions split-invariant.
  Treat as *assumed exact* until a token-identity check passes; no arithmetic is approximated.
- memory delta: 0 MB (kernel selection only; total stays ≤10.7 GB).
- gain arithmetic: GPU MoE kernels = 16.68 ms/cycle @15GB (FACTS.md:43). A 15% tile win saves 2.50 ms/cycle =
  1.22 ms/token (÷τ=2.055), i.e. 81.85→80.63 ms → 12.19→12.40 tok/s ≈ **+1.7%** (DERIVED, 15% is a GUESS from a
  different chip/format). Need −40.85 ms/token for 24.4; this gives −1.2. Even zeroing the entire MoE kernel cannot
  close the frame's G floor. **Not a 2x lever.**
- dead-list check: closest kills — "dense-kernel bandwidth (19)" (FACTS.md:119) and "GPU/expert overlap already
  ships (SPLASH_EXPERT_EXECUTION=overlap); research kill" (`67-decode-2x/discussion/01-codex-log.txt:140`). Changed
  condition: none — same box and goal; only the exact IQ3_S production format is newly relevant.
- cheapest offline test: no model load — drive `dev/benchmarks/gguf_moe_benchmark.mm` over the per-layer format list
  from FACTS.md:68-69 and compare kernel ms for staged vs the five unshipped tiles; KILL if best <10% faster.
- confidence: **high** it cannot reach 2x; **low** that a live A/B is worth the GPU slot.

### IDEA 2: Demand-piece merge/split knobs (PACKED_MERGE=1, SPEC/DEMAND_PIECE_BYTES) — the untested piece-granularity case
- lens / stance: L38 / contrarian — "never tested at 10.7 GB" is literally true for these, but they touch syscall
  count, not the cost driver.
- mechanism: shipped config sets `SPLASH_EXPERT_PACKED` but leaves `SPLASH_PACKED_MERGE` at default `spec` (merge
  read-ahead only; demand keeps 3 pieces/expert) — `ExpertStore.cpp:1749-1753`. `=1` merges demand's three
  projections into one read; `SPLASH_SPEC_PIECE_BYTES` / `SPLASH_DEMAND_PIECE_BYTES` (default 0 = one piece) split
  reads for cancellation granularity — `ExpertStore.cpp:1762-1772`. No residency or format change.
- exact because: merge/split changes only how the same expert bytes are requested and staged; all projections land
  in the same slots through the same repack and reduction. No bytes, values, or order change.
- memory delta: 0 MB (staging span unchanged).
- gain arithmetic: today 196.5 reads/token, 472.6 MB/token (FACTS.md:14); cost driver is bytes at 0.142 ms/MB
  (FACTS.md:24). Merging 3 pieces→1 cuts *read count*, not bytes, so the fit predicts Δ≈0 ms/token. Even removing
  all host-side fixed cost (14.76 ms/token floor, FACTS.md:20) is <36% of the 41.0 ms target; host staging is only
  10.78 ms/cycle @15GB (FACTS.md:45). GUESS: <+0.3 tok/s.
- dead-list check: closest kills — "concat fusion −2.3%" and "dispatch fusion 0.041 ms/cycle (70 T16)"
  (FACTS.md:119-121): read/merge fusions that did not pay. Changed condition: none; this is a smaller-scope redo.
- cheapest offline test: static replay of `ExpertStore.cpp:1757-1776` piece splitting over
  `69…/t3/oracle/routes.jsonl`; show bytes/cycle are identical across merge modes and only piece count moves, then
  kill on the FACTS fit without loading the model.
- confidence: **high** it cannot reach 2x; **high** it will not beat the already-killed fusions.

## Net verdict
Zero ideas from L38 clear the 2x bar. The only credible contribution is negative: stop spending GPU A/B slots on
flag archaeology, because every performance flag in the source that matters is already shipped and every
off-by-default performance flag was killed on this box or is exactness-breaking.
