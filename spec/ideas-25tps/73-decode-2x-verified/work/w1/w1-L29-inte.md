# W1 / L29 — ANE for anything bit-exact — stance: integrator

**Verdict: 0 surviving ideas.** L29 cannot contribute to 24.4 tok/s. The bit-exactness
question posed by the lens is answered **NO, and it is MEASURED, not guessed**; the only
role where bit-exactness is *not* required (the drafter, a proposal) is on the dead list
with a HARD NO-GO and a negative speed projection.

All numbers cited `path:line`; repo-relative to `/Users/zayaantaha/coding/kaplumba`
unless noted. `18-…`, `58-…`, `70-…` = `spec/ideas-25tps/<n>-…`.

---

## The bit-exactness check (the lens's own question)

There is no bit-exact ANE path for any weight that this engine uses on its output path:

- ANE has **no IEEE-754 FP32 pipe** and a ~17-bit fixed-point accumulator; **44% of
  elements differ by ≥1 ULP**, ~5e-4 absolute error floor — MEASURED on this M4 Pro
  (`70-sixteen-at-10gb/ideas/PREFILL_LOG.md:147-149`;
  `58-prefill-800-exact/implementation_notes.md:77-79,179-181`).
- No GGUF weight format maps exactly to an ANE format: Q8_0's per-32 blocks are not
  ANE-placed (32/64/128/256/512 all fall back to CPU), per-row int8 drops the per-32
  scales (lossy), Q4_K/Q5_K scales fp16-exact only 18% of the time, Q6_K 12%. Only an
  fp16 expansion of GPU-staged weights is exact at the weight level — at **+0.94 B/param**
  and still wrong at the accumulator — MEASURED/DERIVED
  (`58-prefill-800-exact/implementation_notes.md:151-160,164`).
- The project's exact-path weights are IQ3_S/IQ2_S IQ4_XS/Q2_0/IQ4_NL experts, Q6_K
  lm_head, Q8_0 hc_* (`FACTS.md:55,68-69`) — none has an exact ANE encoding. Routing
  (BF16, `FACTS.md:55`) must be bit-identical or expert selection changes the answer.
- The one positive measured finding is that ANE can coexist with the GPU (GPU throughput
  unchanged within 1%; ANE loses 12–14% under GPU load —
  `58-prefill-800-exact/implementation_notes.md:110-115`). But there is **no bit-exact
  work to hand it**: the "repair on GPU" route needs a full GPU recompute and the
  "integer exact-sum / hi-lo EFT" route is killed (integer sum ≠ sequential fp32; EFT
  would need 12.3 TB DRAM) — MEASURED/KILL (`PREFILL_LOG.md:148-151`).
- ANE-side weight memory sits in root daemons (`aned`, `ANECompilerService`) and is
  explicitly **not measurable** without root; fp16 drafter copy would add +197 MB, and
  the memory rule is ≤10.7 GB with wired/Cached Files not above today
  (`18-ane-drafter/feasibility.md:221-224`;
  `58-prefill-800-exact/implementation_notes.md:164-169`; `spec.md:31-33`).

### The only non-bit-exact role is the drafter — and it is dead
The drafter is the one component where ANE inexactness is tolerable: greedy is
verify-gated (`18-ane-drafter/feasibility.md:231`) and sampled is distribution-exact for
*any* proposal q as long as the verifier uses the q the draft was drawn from
(`feasibility.md:235-239`). But that role is a HARD NO-GO:
- ANE backbone **4.5 ms vs 1.2–1.5 ms on GPU** at decode batch M=8 (GUESS, ANE <10%
  utilisation; dispatch ~1.0 ms) — `18-ane-drafter/feasibility.md:31-32,183-188`;
- splitting the drafter adds **two device syncs, total ≥9.0 ms** vs 5.5–7.0 ms on GPU —
  `feasibility.md:33-35,253-258`;
- net **−3.2% to −6.5% tg/s** (14.75 vs 15.23 tok/s) —
  `feasibility.md:26,250-258`; dead-list confirmations:
  `work/w0/w0-F8a-a.md:24`, `w0-F8a-b.md:23`, `w0-F8a-c.md:22`, `w0-F8b-a.md:32`,
  `w0-F8b-b.md:30`, `w0-F8b-c.md:27`; `70-sixteen-at-10gb/ideas/SIXTY_LOG.md:336`
  ("ANE already NO-GO"). Note the README still lists it open at +6%
  (`spec/ideas-25tps/README.md:27`); that row is stale — the feasibility file postdates
  it (`w0-F8a-a.md:105`).

---

## Integrator answers

### Which pair would multiply rather than add?
The only pair with a multiplier is **ANE drafter × the h-lever (L20/L22 overlap)**:
hiding fixed time under SSD reads is the single biggest lever in the adopted frame
(h=1 alone → 14.7 tok/s; h=1 + 6.69 GB/s → 20.3 — `FACTS.md:136-141`), and the drafter's
5.5–7.0 ms is part of that fixed G. It would multiply, not add, because every ms removed
from G is a ms that no longer needs hiding.

It is **unrealisable**, for two independent reasons:
1. **Serial dependency.** The drafter strictly conditions on target hidden states and
   the anchor token from the *end* of verify t, and verify t+1 needs its proposals; it is
   100% on the critical path and cannot be placed in the ~50–66 ms SSD-idle window that
   contains the slack — MEASURED/reasoning `18-ane-drafter/feasibility.md:29-30,262`.
   (Self-drafting from partial/lookahead hidden states is itself killed as non-exact —
   `README.md:9`.) So the one idle window ANE could use is structurally closed to it.
2. **ANE is slower, not faster, at this shape** (4.5 vs 1.2–1.5 ms backbone; ≥9.0 ms
   split, citations above). The pair has a *negative* coefficient.

**Upper-bound arithmetic (DERIVED, from `FACTS.md:15` and the ~6.0 ms drafter figure
`18-ane-drafter/feasibility.md:36`):** with τ=2.055 and 168.2 ms/cycle, a *perfect, free*
drafter gives 2.055/0.1622 = **12.67 tok/s (+0.45, +3.7%)**; the actual ANE split
(≥9.0 ms, +3 ms) gives 2.055/0.1712 = **12.00 tok/s (−0.21, −1.7%)**. Even an
impossible-perfect ANE drafter is ~6× short of the +12.2 tok/s needed. This lens is
not merely unproven — its ceiling is below the target.

### What does today's shipped stack do that blocks this lens?
1. `SPLASH_DRAFT_MATCH_SAMPLER=1` computes q on the GPU from the target hidden state and
   feeds `draft_probs` to the acceptance kernel (`work/w0/w0-F1-b.md:26`;
   `feasibility.md:235-239`). Any ANE backbone still has to ship its hidden back to the
   GPU for q — enforcing the two device syncs that kill the split.
2. Verify-gated drafting makes the drafter strictly serial (`feasibility.md:29-30,262`);
   the shipped `SPLASH_EXPERT_EXECUTION=overlap` overlap applies to expert reads, not to
   drafting (`w0-F1-b.md:23`), so there is no existing overlap slot for ANE to occupy.
3. The 10.7 GB config leaves no room for the +0.94 B/param fp16 ANE copy nor for
   unmeasurable daemon memory (`58-prefill-800-exact/implementation_notes.md:164-169`;
   `FACTS.md:50-62`).
4. Even the "drafter's context prefill is output-independent, move it to ANE" variant is
   recorded NO-GO (`70-sixteen-at-10gb/ideas/SIXTY.md:139`,
   `SIXTY_LOG.md:336`).

---

## Cheapest offline test / resurrection condition (NOT a proposed idea)
No offline test needs to run for a rejected idea. The condition that would reopen L29
is **all three** at once: (a) a bit-exact ANE encoding for IQ3_S/Q2_0/Q6_K weights,
(b) proof of zero additional physical memory in `aned`/`ANECompilerService`, and
(c) ANE latency < GPU at M≤8 including both syncs. As a cheap first falsifier: replay
the 3,154-cycle × 7-position × 16-candidate saved logits
(`FACTS.md:104-105`) through an ANE vs GPU numeric-equality harness (no model load),
and confirm the 44%-differ / 5e-4-floor result reproduces on the exact draft shapes;
if it does, conditions (a) is disproved and the lens is permanently closed.
Expected result: FAIL (the 58 T5 study already measured this on the same box).

**Confidence: high** — both the bit-exactness failure and the drafter failure were
measured on this exact machine, and the frame's ceiling argument leaves <4% headroom
even under an impossible assumption.
