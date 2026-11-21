# w1-L20-phys — L20 cross-layer pipelining, stance `physicist`

Read: WORKER-RULES, LENSES, FACTS, spec.md, `model/frame.py` (ran it), `README.md:17,28,38`,
`67-decode-2x/discussion/03-answer.md:5,11`, `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`,
`72-sixteen-live-tests/tasks.md:12,50`, `spec/splash-overlap-expert-wait/implementation_notes.md:45-60`,
`ExpertLookahead.hpp:3-36,104-126`, `MoE.cpp:404-412`, `ExpertStore.cpp:4067-4117`,
`CommandGraph.hpp:92-113`, `Qwen4ExpTarget.cpp:629-663,703-755`, `Runtime.cpp:2841,3407-3408`,
siblings `w1-L20-{lite,cont,inte}.md`, `w1-L21-phys.md`, `w1-L17-phys.md`. Read-only; no model, no build.

## 1. Absolute bounds (DERIVED from FACTS + `model/frame.py` run)

BASE: τ=2.055, x=472.6 MB/tok (FACTS.md:14-15) → B=971.3 MB/cycle; G=32.7255 ms, R=4.84 GB/s, f=0.301
(frame.py:9; FACTS.md:131). SSD service io = B(1−f)/R = **140.3 ms/cycle**; wall 173.0 ms →
11.88 model / 12.19 measured (frame.py:28; FACTS.md:12). `h` = share of G hidden under reads
(frame.py:6-7), explicitly NOT calibrated; fitted overlap today o≈0 (FACTS.md:133).

- `h=1` → 140.3 ms → **14.65 tok/s model (≈15.0 calibrated) = +20%**. The target needs +12.21 tok/s
  (FACTS.md:32). **L20 alone cannot 2x, even with a perfect oracle.**
- Inverse bound (MEASURED run of `frame.py:19-24`, DERIVED meaning): MB/token needed for 24.4 is
  `174 (h=0) → 185 (h=0.104) → 191 (h=0.159) → 210 (h=0.33) → 284 (h=1)`. So the *entire* possible
  help from cross-layer overlap is a **10 MB (h=0.16) to 110 MB (h=1) relaxation of the byte target**.
- Cross-check: at Belady bytes x=253.8 (FACTS.md:36-38), 24.4 tok/s still requires **h=0.728**;
  `h=1` would give 27.3. At x=200 need h=0.240; at x=185 need h=0.104; at x=174 need h≈0.004.
  **Conclusion: L20 is a post-byte-cut multiplier only.** If a byte lever lands at x=185–191, an
  h≈0.10–0.16 sliver flips 23.0–23.5 → 24.4 tok/s; if bytes stay at 472.6, no h helps.

## 2. Causality bound (why realisable h is far below 1)

- Exactness wall: router(l+1) = f(exact MoE output of l). The provisional chain is discardable by
  construction — "the exact pass rewrites every buffer the provisional dispatches write before it reads
  it" (`ExpertLookahead.hpp:3-8`, `Qwen4ExpTarget.cpp:703-710`). Only prefetch can cross the boundary,
  and prefetch adds bytes at the exact moment FACTS.md:33 asks for ÷2.56 fewer.
- Source audit kills a whole class of "encode l+1 while l reads" ideas: all 48 layers are encoded into
  **one** `CommandGraph` before submission (`Qwen4ExpTarget.cpp:646-663`; `Runtime.cpp:2841` submits it),
  so there is no runtime command-encoding work to overlap. The only runtime host work is the deferred
  lambdas (`CommandGraph.hpp:102-113`).
- Those deferred windows are already occupied: `impl->load` (read planning + read issue) plus resident
  expert kernels plus the 1-layer lookahead chain run before `resume()` (`ExpertStore.cpp:4092-4117`);
  `startAhead` starts read-ahead with them (`:4089-4098`). Post-`resume` work (`MoE.cpp:404-412`) consumes
  the read results and cannot be hoisted. Measured value of shipped overlap ≈0% (11.330 vs 11.331 tok/s)
  and residual GPU headroom 2.7–4.2% < 5% gate (`splash-overlap-expert-wait/implementation_notes.md:50-56`).
  Sum of unclaimed movable pieces: missing-tile tail ≤3.2 ms + shared ≤2 ms + repack 2.59 ms
  (FACTS.md:44; notes:48-53) → h ≤ (3.2+2+2.59)/32.73 = **0.24 GUESS**, realistically ≤0.16; the
  sub-5% measured headroom says the realisable slice is ≤0.04–0.08 today.
- Zero-byte cross-layer information bound: current-layer → next-layer demanded-expert set overlap is
  only **0.084** (L21-phys:11-14, MEASURED offline on `routes.jsonl`); without prediction, 8.4% of
  next-layer demand can be named early. With prediction, useful precision must exceed 0.5 to pay
  (L21-phys:9), while the trace's temporal predictor is 0.387 (net −1.2 tok/s, :15) and 1-layer
  lookahead's 73%P/70%R was throughput-flat (`67-decode-2x/discussion/03-answer.md:5`).

## Verdict: ZERO idea records

No L20 mechanism survives, with or without the 10.7 GB change:

1. Deeper / second-layer cross-layer chains — KILLED: depth d1→d6 = 13.37→8.15 tok/s, MB/tok
   254→288 (`splash-deep-lookahead-default/tasks.md:6`, via `w1-L20-lite.md:23-25`); depth-2 −8%
   and +11 MB/tok, 2-layer router scoring 63%P/64%R (`03-answer.md:5`); FACTS.md:115. A smaller arena
   at 10.7 GB makes the byte penalty worse, not better. No changed condition.
2. Second command queue / encode l+1 during l's wait — physically absent: one pre-encoded graph
   (`Qwen4ExpTarget.cpp:646-663`, `Runtime.cpp:2841`); "provisional lookahead in wait window = current
   1-layer lookahead" already KILLED (FACTS.md:114-115; `w1-L20-lite.md:79-81`).
3. Early-submit / deferred-wait removal — DERIVED 8.22 ms → **MEASURED −0.5%** (`03-answer.md:5`,
   FACTS.md:114); wavefront verify ≤2% ceiling (`README.md:17`); long-context/attention overlap ≤1.2%
   (`README.md:38`); per-arrival gating ≤3.2 ms (<5% gate, notes:48-56) — all remain killed.
4. Host planning moved earlier (cont's D1) — the shipped code already issues the load inside
   `hostDeferred` concurrent with resident GPU work (`ExpertStore.cpp:4092-4098`); its 10.8 ms ceiling
   (notes:56) is unmeasured and the gate from notes:8-9 has not been run, so no speed claim can be made.
5. Any exactness-preserving variant needs the byte cut first (§1). That ordering is already recorded by
   `w1-L20-inte.md` IDEA 2; duplicating it adds nothing.

**Realisable contribution, stated honestly:** if a byte lever proves x ≤ ~191 MB/token offline, L20's
≤0.16-sliver is worth ~+1.4 tok/s (23.0 → 24.4 at x=191, DERIVED from `frame.py`), i.e. it can decide a
borderline GO but cannot create the byte cut and cannot reach 24.4 from today's config. Confidence:
**high** on the bound (arithmetic on calibrated constants + source audit), **low** that any positive
gain is measurable (shipped overlap ≈0%, cross-layer exact-knowledge 8.4%, all mechanisms on the dead
list). Recommend the coordinator record L20 as "post-byte-cut optional stack item, ≤+1.4 tok/s, not a
stage on its own".
