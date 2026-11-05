# Expert-cache efficiency: complete idea registry and evaluation programme

Status: **draft 1 — research registry, no idea is authorized for implementation
by this document.**
Date: 2026-11-05.

Parents / inputs:
[`../splash-iq3-read-ahead-42-47tps/`](../splash-iq3-read-ahead-42-47tps/spec.md),
[`../splash-iq3-cache-split-42tps/`](../splash-iq3-cache-split-42tps/spec.md),
[`../splash-shared-expert-cache-efficiency/`](../splash-shared-expert-cache-efficiency/spec.md),
[`../splash-expert-cache-predictor-99/`](../splash-expert-cache-predictor-99/spec.md),
[`../splash-dflash-50tps-100cache/`](../splash-dflash-50tps-100cache/spec.md).

## Goal

Write down **every** mechanism that could raise the fraction of routed experts
that are compute-ready when the target MoE kernel needs them, or lower the bytes
that must be read per emitted token, so that no future agent re-derives an idea
from scratch or repeats a measured dead end. Then rank the ideas by expected
value and run them in an order where each result makes the next decision
cheaper, with the decisive read-exposure control first.

The catalogue is [`ideas.md`](ideas.md): 74 ideas in eight families, each with a
mechanism, a pre-registered predicted effect, its cost and risk, the evidence
this repository already has, a first experiment and a kill criterion. The five
theories that constrain all of them are in [`theories.md`](theories.md), with
their arithmetic and provenance.

This spec deliberately does **not** promise a token rate. The measured record
says why:

- IQ3_S, 4,385 slots, 128 outputs: **9.53–9.81 tok/s**, 13.05 s decode wall,
  28.2–30.2 GB demand-source bytes (220–236 MB per emitted token). A second
  profile at the same slot count measured 70.0% live hits where the offline
  replay predicted ~89%.
- The clairvoyant bound at that live capacity is ~85.4% hits; the frozen
  cold-score model reaches 24.3% strict-miss byte recall at 64.6% precision
  (T8a selection evidence, recorded in the read-ahead spec's implementation
  notes), i.e. roughly 11% fewer miss bytes, not the 4.3x that 42 tok/s needs.
- 42 tok/s needs 23.8 ms/token. The measured target forward is ~108 ms/token,
  and the same receipt reports ~99.6% of the decode wall inside the GPU command
  span — while the read-ahead spec correctly warns that span includes the host
  read spin, so it proves neither that reads are hidden nor that a perfect cache
  would reach 9.2 tok/s.

Those two readings cannot both be acted on. **Resolving them is R0 and the first
task in this programme**, because every cache idea's value depends on how much
read time is actually exposed.

## Non-goals and restrictions

- **No routing change, no quality loss.** Predictions may affect residency and
  read order only. Greedy token IDs must match the target-only reference;
  sampled decoding keeps the parent's distribution-exact rules. Ideas that would
  change top-k, fuse experts, or drop a routed expert are analysed offline only
  and are **rejected for the product** unless the user amends this.
- **No KV quantization**, no checkpoint swap, no smaller model, no external
  storage, no n-gram shard, no multi-user batching.
- **No Python in product or engine code.** Analysis tooling may stay in the
  existing Ruby/C++ tools; no new Python.
- **Memory is measured, not projected.** 18 GiB live guard stays on;
  `phys_footprint` ≤ 17.5 GiB; zero swap growth; one model process at a time
  (engine lock; exit 75 is busy). Do not treat arena growth as approved because
  the arithmetic fits.
- **No throughput claim from hits alone.** A hit-rate gain is not a speed gain
  until an interleaved A/B on the real binary shows it, with the noise envelope
  measured.
- **No future knowledge in the live path.** Oracle and Belady results are offline
  bounds; they may not be cited as achievable hit rates.
- **No idea enters the product without its own spec.** This registry decides
  *what to try and in what order*; adopted items get a `spec/<name>/` folder per
  `AGENTS.md` §3.

## Measured starting point (must not be re-derived)

| Fact | Value | Source |
|---|---|---|
| Live decode, IQ3_S 128 outputs | 9.53–9.81 tok/s | `splash-iq3-cache-split-42tps` measured outcome; `splash-iq3-read-ahead-42-47tps` T0 screen |
| Demand bytes / 128 outputs | 28.2–30.2 GB | same |
| Arena / slots at that profile | 9,425,928,192 B / 4,385 | read-ahead T0 screen |
| Mean slot bytes | ~2.15 MB (layouts 1.51–2.66 MB) | shared-cache notes, seven-layout averages |
| Capacity as fraction of block-expert pairs | 4,385 / 24,576 = 17.8% | arithmetic |
| Live vs replay hit rate | 70.0% vs ~89% | cache-split measured outcome |
| Clairvoyant bound at live capacity | ~85.4% | offline bound |
| Cold-score v1 held-out | 24.34% strict-miss byte recall, 64.60% precision, 22.93 GB useful vs 12.14 GB false | T8a selection evidence (different model and corpus from the route-context rows below — do not mix) |
| Route-context r16, k=1..20 | incremental precision ≤ 39.5%, incremental strict byte capture 2.2–27.4%, added traffic +14.4% to +284.4% | `miss-join-results.json`, `miss-state-results.json` |
| MTP request (for contrast) | 45.15 GB demand + 23.55 GB prefetch; 16.69 GB useful, 6.86 GB unused prefetch; 18.3 s expert-load host work | shared-cache notes |
| Device read rate actually achieved | ~2.16 GB/s demand-source, ~2.53 GB/s whole device | receipt arithmetic |
| Rate for 42 tok/s at today's bytes/token | ~9.2 GB/s | arithmetic |
| Target forward time | ~108 ms/token vs 23.8 ms needed | cache-split measured outcome |

Two consequences follow, and this spec is built around them:

1. **Traffic is 2.5–4x from the 42 target, and no predictor in this repo has
   better than 24% byte recall.** Prediction quality, not admission plumbing, is
   the binding constraint on the bytes side.
2. **Compute time may already cap throughput near 9.2 tok/s.** If R0 confirms
   that, cache work cannot produce 42 no matter how good it gets, and the
   programme's value is (a) removing read time from the critical path where it
   *is* exposed, and (b) making the later kernel/verify-width work cheaper.

## Requirements

### R0 — Decide the read-exposure question with a measurement

Produce a control that serves the target's expert demand from memory with no
source reads (all 24,576 block-expert pairs resident, or an equivalent RAM-backed
serving path), on the real binary, one model process, with the same prompt and
128 generated tokens. Report decode wall, GPU span, host-step time, demand bytes
and hit rate against the normal run. The answer — how many milliseconds per token
are actually read wait — is the ceiling on **all** cache work and gates the
priority order of every idea in `ideas.md`.

If no configuration can hold all pairs within 17.5 GiB, substitute a per-block
oracle pinning policy that admits the next block's exact routed set one block
early and report the residual exposed time. Record the substitution and its
limitation; do not present it as an all-resident result.

### R1 — Replay fidelity before policy search

Any offline replay used to rank policies must reproduce the live hit rate on the
same trace within 2 percentage points, and must state its eviction policy,
scan handling, admission order, lease constraints and byte accounting. The live
70% vs replay 89% gap must be explained (candidate causes: capacity charged at
the wrong bytes, perfect-packing assumption, missing prefill events, scan
protection differences, trace truncation, in-flight reservations). Until it is
explained, **no replay result may rank an idea**. Findings go in
`implementation_notes.md` with the failing numbers.

### R2 — Registry discipline

Every idea in `ideas.md` carries: ID, mechanism, predicted effect with units,
cost/risk, existing evidence with paths, first experiment, and kill criterion.
A prediction is written **before** the experiment. After it, the idea is marked
`adopted`, `rejected (numbers)`, `deferred (blocked by X)` or `untested`. No
silent edits to a prediction; supersede it with a dated line.

### R3 — Equal-byte and interleaved measurement

Policy and capacity comparisons run at equal **actual arena bytes**, including
padding, with the same model identity and prompt set. Throughput claims use
interleaved A/B (A B A B …) with at least three pairs per workload, report every
rate and the median/spread, and require the candidate median **and** minimum to
clear the baseline minus the measured noise envelope. Hits, bytes and misses are
reported as per-request counter deltas, never as averages over a window.

### R4 — Exactness and fail-first proof

Every mechanism that touches admission or residency proves target routing
unchanged and greedy IDs identical on the same prompt set. Each new counter or
test is shown to fail under deliberate sabotage (induce a miss, corrupt a mask,
skip a lease) before it can support a claim. Sabotage is reverted, and the
revert is verified byte-identical.

### R5 — Memory and process discipline

Every live arm records `phys_footprint` via `/usr/bin/time -l`, swap before and
after, thermal state, arena bytes, slots, policy and staging lanes. One model
process at a time; a second run waits for the lock rather than overlapping.

### R6 — Negative results are deliverables

Each rejected idea keeps its numbers, the configuration that produced them and
the reason. A catalogue of failures is worth more than a list of hopes; six of
the nine reference techniques in `spec/engine-performance` did not pay off and
that list is why.

## Acceptance criteria

1. `ideas.md` contains ≥ 40 distinct ideas across ≥ 6 families, each with all
   seven fields of R2.
2. R0 is answered with numbers: milliseconds per token of exposed read wait, or
   an explicit statement that the control cannot be constructed and why.
3. The live-vs-replay gap is explained to within 2 points, or the unexplained
   residual and its cause are written down and replay is barred from ranking.
4. The Phase-1 cheap experiments (policy A/B, prefetch depth, coalescing,
   precision gate) are run or explicitly blocked with reasons, at equal bytes.
5. At least one idea reaches `adopted` with interleaved evidence, or every
   surviving idea is shown to be dominated by R0's ceiling.
6. Every claim traces to a receipt, a commit and a command; no throughput number
   appears without its measurement conditions.

## Open questions

1. **What is the primary metric for this programme — tok/s, bytes per emitted
   token, or compute-ready hit rate?** (Assumed: tok/s decides, bytes/token and
   hit rate are the levers we can move; if hit rate is the real goal, the
   ranking shifts toward B/D and away from G.)
2. **May the programme spend CPU-only training time on new predictors, and how
   much?** (Assumed: yes, CPU-only, no model loads, bounded to a few hours per
   candidate; the alternative is to restrict to frozen/statistical predictors.)
3. **Is any arena growth approved if measured?** (Assumed: no — 13.19 GB and
   similar profiles stay unapproved until a memory spec says otherwise;
   ideas E1–E5 are therefore evaluated as "recover bytes inside the current
   arena", not "buy more RAM".)
4. **Should DFlash/MTP and target-only both be in scope?** (Assumed: IQ3_S
   target-only is primary; MTP gets a separate arm only after R0, because its
   prefetch already burns 6.86 GB unused per request.)
5. **Are quality-affecting levers (top-k reduction, expert fusion, mixed
   precision per expert) allowed as offline analysis only?** (Assumed: yes,
   offline only, and any adoption needs an explicit user amendment, because
   `AGENTS.md` §8 forbids quality loss.)
6. **Who owns the model-loading window?** (Assumed: whoever holds the engine
   lock; this programme's live tasks are serialized and must not be scheduled
   against another agent's benchmark.)
