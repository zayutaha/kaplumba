# w1-L33-arch — L33 (contrarian frame) × archaeologist stance

Read: `FACTS.md`, `spec.md`, `LENSES.md`, `WORKER-RULES.md`, dead lists (`README.md`,
`SIXTY_SHORTLIST.md`, `72/.../tasks.md`, `F8a-a.md`, `F8c-b.md`), engine source at
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` @ HEAD `dfcca31`. No model, no build, no edits.

All frame numbers below are from a clean re-run of `python3 model/frame.py` (offline arithmetic,
source in `model/frame.py:1-41`; calibrated constants `FACTS.md:128-131`). They are labelled
**DERIVED**.

---

## 1. The equation, and every equation-level path to 24.4 (the L33 deliverable)

`wall_cycle = (1-h)·G + max(h·G, B·(1-f)/R)`, `tok/s = 1000·tau/wall_cycle`,
with `G=32.73 ms`, `R=4.84 GB/s`, `f=0.301`, `tau=2.055`, `x=472.6 MB/token`, `B=x·tau=971 MB/cycle`.
BASE check: model 11.88 vs measured 12.19 tok/s (`frame.py` output; `FACTS.md:12,128-131`).

| # | Equation-level path | Single-lever tok/s (DERIVED, `frame.py`) | Tested against FACTS / dead list |
|---|---|---|---|
| P1 | `tau` up (more committed tokens/cycle) | neutral by construction: at `h=1,R=6.69` the required `x` is **392** for tau=2.055, 2.4 **and** 2.8 (`frame.py` table) — `B=tau·x` is the real variable, so adding rows raises `B` in step. Physically: all-rows verify gave tau 2.38 but cycle 237 ms → **9.02 tok/s** vs prod 14.63 (`FACTS.md:28-29`, `30-verify-rows-sweep`, `F8a-a.md:88`). | **KILL.** More rows cost more expert-union bytes (`FACTS.md:79`). |
| P2 | `B` down via better replacement (Belady at 2362) | `x=253.8 → 19.02` (`frame.py`; `FACTS.md:36-38`). Belady 74.2% vs LRU 53.0%, gap 21.1 pt (`FACTS.md:90-91`). | **INSUFFICIENT.** Even oracle replacement misses 24.4 by 5.4 tok/s; causal policies captured 0–0.5 pt (`F8c-b.md:25`). |
| P3 | `B` down via the 12.4% unused prefetch (80.78 GB, `FACTS.md:13`) | `x=414 → 13.21` (`frame.py`; `FACTS.md:141`). | **INSUFFICIENT** (+1.0 tok/s). Over-prefetch already failed (`README.md:13` D09 +20% bytes flat). |
| P4 | `R` up to the measured 6.69 ceiling | `R=6.69 → 15.31` (`frame.py`; `FACTS.md:86,140`). | **INSUFFICIENT**, and blocked: D19 measured 6.69 < 6.875 gate (`72/tasks.md:23-25`; `FACTS.md:86`). |
| P5 | `h` up (hide fixed GPU/host under SSD reads) | `h=1 → 14.65` (`frame.py`; `FACTS.md:138`). | **INSUFFICIENT alone** and **mechanically blocked** (§2): whole-forward prediction = deeper lookahead/self-draft, both killed. |
| P6 | `f` up (more bytes served by the existing page cache) | `f=0.45` at today's `x`: `B=971`, `io=971·0.55/4.84=110.3`, `wall=143.0` → **14.37** (DERIVED). At `h=1,R=6.69,f=0.45` the requirement falls to `x≤499` — i.e. **no byte cut at all** (`frame.py` table; `FACTS.md:145-147`). | **INSUFFICIENT alone;** Cached Files may not grow (`spec.md:32`), and `f` is OS-owned. |
| P7 | `h=1 + R=6.69 − 12.4%` | **23.12** (`frame.py`; `FACTS.md:142`). | **CLOSEST exact stack, still 1.3 tok/s short**, and it needs BOTH killed levers (P4, P5). |
| P8 | `h=1 + R=6.69 + Belady (x=253.8)` | **37.71** (`frame.py`). | Demonstrates the point: once `h` and `R` are solved, replacement *over*-delivers. So `h` and `R` are the binding constraints; bytes/token — where nearly all past work went — is **not**. |

**Contrarian conclusion.** There is no single exact equation-level path to 24.4. The largest
single lever is 19.0 (Belady); the largest *realisable* combination is 23.1 and it is built from
two killed levers. The frame proves that **only `h` (overlap) and `R` (SSD rate) are binding**:
with `h=1,R=6.69` the task collapses to a modest 17% byte cut (`x≤392`, `frame.py`), and Belady
would give 37.7. Equivalently, `f=0.45 + h=1 + R=6.69` needs no byte cut whatsoever.
Past effort on cache hits / replacement / prefetch optimises the *non-binding* variable.

**Rule-bend (R7) implied by the frame:** the only mechanism that can make `h=1` is whole-forward
prediction a cycle ahead (self-draft phase 2 / exact-free lookahead). That is explicitly
non-exact and already killed (`README.md:9`, `FACTS.md:111-122`). So the single rule to bend is
**exactness**: allow lossy whole-forward self-draft; cost = sampled distribution and greedy
tokens are no longer identical. A memory waiver (15 GB) does *not* reach 24.4 by this frame
(Belady is still needed; the shipped 15 GB config measured ~14–16 tok/s, `FACTS.md:28-29`).

---

## 2. Archaeology — what is half-built / flag-gated off / tuned at 15 GB, and what it does at 10.7 GB

1. **Overlap substrate is already ON at 10.7 GB.** `SPLASH_EXPERT_EXECUTION=overlap` is set in
   the shipped config (`~/.kaplumba/bin/splash-chat:26`) though the code default is `full`
   (`runtime/model/ExpertExecution.hpp:48-53`). It runs resident GPU work in a `hostDeferred`
   window while the host issues/waits on reads (`ExpertStore.cpp:4079-4092`). It does **not**
   hide the 33 ms of dense/router/attention/host that follows the completed expert load — that
   is exactly why `frame.py`'s `o≈0` holds (`FACTS.md:134`).
2. **1-layer partial lookahead is already ON** (`SPLASH_LOOKAHEAD_PARTIAL=1`, `splash-chat:33`;
   default is auto-on when a packed index exists, `ExpertLookahead.hpp:49-59`) with
   `SPLASH_LOOKAHEAD_REUSE_DOWN=1` (`splash-chat:33`; `ExpertLookahead.hpp:147-155`) and
   `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1` (`splash-chat:32`). These are the shipped `h` machinery;
   they still leave `h≈0` in the frame.
3. **Depth/deep knobs are 15 GB-tuned and their only measured variant was the killed one.**
   `SPLASH_LOOKAHEAD_DEPTH` 1..6 default 1, `DEEP_LIMIT` default 8, `DEEP_INFLIGHT` default 16
   (`ExpertLookahead.hpp:20-30,63-101`). Depth>1 allocates separate resident-only MoE scratch
   (`Qwen4ExpTarget.cpp:219-237`, `RuntimeArenas.cpp:404-418`) and adds deep prefetch experts
   capped by `maxPrefetch + DEEP_LIMIT` (`ExpertStore.cpp:2393-2411`) and `DEEP_INFLIGHT`
   (`ExpertStore.cpp:2942-2956`). The dead-list kill is **live deeper lookahead: +11 MB/token,
   decode −8%** at the 15/16 GB config (`67-decode-2x/discussion/03-answer.md:5`);
   `CHAIN=router` itself was the *faster* 15 GB variant (15.7 vs 14.6 tok/s,
   `ExpertLookahead.hpp:120-126`). A **compute-only** variant (`DEPTH=2..6, DEEP_LIMIT=0,
   DEEP_INFLIGHT=0`) is genuinely untested: it keeps the resident-only chain but issues zero
   extra deep reads. I judge it worthless: the chain is *added* speculative work in a window
   that already runs resident-expert compute, and it does not shorten the exact pass's fixed
   `G`, so it cannot raise the frame's `h`; it risks GPU contention. No idea record.
4. **`SPLASH_EXPERT_DECODE_HOST_STEP_GPU` defaults to `awake`** (`ExpertExecution.hpp:18-21`),
   which spins one GPU thread to keep clocks up through the ~1 ms decode host steps
   (`MetalBackend.hpp:213-218,234-244`; `ExpertStore.cpp:4079-4082`). `idle` would be *slower*.
   Not a gain lever.
5. **`SPLASH_WEIGHT_SELECTIVE_CACHE_BYTES=unbounded` is a half-built policy.** With `unbounded`,
   the byte counter is set to `UINT64_MAX`, so every cacheable read uses the `F_RDAHEAD` fd and
   the kernel decides retention (`WeightSource.cpp:102-118,150-190`). The code comment records
   that a first-N-bytes counter was tried and found *worse* than unbounded: this is a documented
   dead end inside a live flag, not a ready knob.
6. **`cacheable` is demand-always / speculative-only-if-READ_CACHE** (`ExpertStore.cpp:1874`),
   and `SPLASH_EXPERT_READ_AHEAD=bounded:N` exists (`ExpertReadAhead.hpp:42-59`, used at
   `ExpertStore.cpp:2951`) but is unused in the shipped `baseline` mode. These are the only
   engine-side levers on the 12.4% wasted prefetch and on `f`.
7. **`SPLASH_EXPERT_SLOT_TRACE`** emits `read_start`/`read_finish` with bytes, speculative flag,
   projection and block (`ExpertStore.cpp:100-103,1880-1887`). FACTS explicitly says SSD busy %
   at 10.7 GB is NOT measured and proposes this trace to measure it (`FACTS.md:148-149`).
8. **Other 15 GB-tuned flags are all on the dead list:** `PREFETCH_LIMIT=10`, `EARLY_AHEAD`,
   `AHEAD_READERS=6` (`splash-chat:29-32`) — prefetch/prediction kills `05,09,11,14,36,38,39,46,
   72 D30` (`FACTS.md:111-116`); `LRFU` half-life tuning (`F8c-b.md:25`, `FACTS.md:94-95`);
   `ISOLATE_BLOCKS=0`, `STAGING_LANES=1` (`FACTS.md:111-122`, `72 D05/D06`). Nothing here is a
   live 10.7 GB lever.

---

## 3. Idea records

### IDEA A — Measure the two binding unknowns before trusting any stack forecast
- lens / stance: L33 × archaeologist.
- mechanism: enable the shipped `SPLASH_EXPERT_SLOT_TRACE` (`ExpertStore.cpp:100-103`; event fields at
  `:1880-1887`), parse `read_start`/`read_finish` offline, and cross-reference the `uses[]` counters
  (`ExpertStore.cpp:2417-2424` already prints MB/token, late/used and unused-prefetch MB) to produce
  (a) physical SSD busy % and read-size distribution at 10.7 GB, and (b) the true page-cache-served
  fraction `f`. FACTS flags both as unmeasured (`FACTS.md:16,148-149`). This is a flag already in the
  binary; no engine change.
- exact because: read-only instrumentation; no kernel, route, row or sampling change.
- memory delta: 0 MB steady (trace bounded by `SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES`,
  `ExpertStore.cpp:103`).
- gain arithmetic: 0 direct tok/s. Decision value is large: it decides whether P4 (`R=6.69 → 15.31`)
  and P6 (`f` lever, §1) are reachable at all, and whether the 23.12 combo (P7) is physically
  meaningful. Without it, `R=4.84` and `f=0.301` are the calibrated constants and every stack
  forecast inherits their uncertainty (DERIVED).
- dead-list check: closest is D19 (`72/tasks.md:23-25`), which measured the 6.69 GB/s *device*
  ceiling but not in-engine busy %; this is a different measurement, not a re-proposal.
- cheapest offline test: replay one saved 4-turn decode with the trace flag on; summarise
  event timestamps into busy % / read-size histogram. No model load needed for the parser; a live
  run is needed to *produce* the trace, so this is an implementation-phase gate, not a planning
  proof.
- confidence: **high** that it is required (FACTS names it explicitly), **low** that it yields a gain.

### IDEA B — Trim the 12.4% unused prefetch bytes with bounded read-ahead at 10.7 GB
- lens / stance: L33 × archaeologist.
- mechanism: the shipped `SPLASH_EXPERT_READ_AHEAD=baseline` (`splash-chat:28`) imposes no group
  cap on speculative reads. `SPLASH_EXPERT_READ_AHEAD=bounded:N` (parser `ExpertReadAhead.hpp:42-59`,
  cap enforced at `ExpertStore.cpp:2951`) already exists; tune `N` against the 80.78 GB of unused
  prefetch (`FACTS.md:13`) using slot-trace (Idea A) to keep on-time prefetches and drop late ones.
- exact because: changes only which *speculative* reads are issued; demand reads and all verify,
  routing and sampling logic are untouched. Prefetch being absent never changes output.
- memory delta: 0 MB (may lower Cached Files, which is allowed).
- gain arithmetic: all of the unused 12.4% removed = `x:472.6→414` → **13.21 tok/s** vs 12.19
  (DERIVED, `frame.py`; `FACTS.md:141`). Realisable fraction is unknown; partial capture is
  proportionally smaller. This is a stackable +≤1.0 tok/s, **not** a path to 24.4.
- dead-list check: D30 (`72/tasks.md:30-33`, prefetch hit +5 pt but tok/s flat) and D09
  (`README.md:13`, +20% bytes flat). Changed condition: D30's custom binary lacked READ_CACHE so
  `f=0` (`FACTS.md:135`); the shipped binary has `f=0.301`, so bytes are cheaper here — which
  *weakens* the case. I keep this as a low-confidence stackable only.
- cheapest offline test: replay `routes.jsonl` (`FACTS.md:100-102`) with a synthetic "drop late
  speculative groups" rule; count bytes removed and simulated on-time demand hits. Script under
  `work/`, sabotage by making the cap a no-op must show zero bytes removed.
- confidence: **low** (dead-list headwind, small ceiling).

### IDEA C — Raise `f` without growing Cached Files by making only reused streams cacheable
- lens / stance: L33 × archaeologist.
- mechanism: `WeightSource::readFile{,Gather}Selective` already accept a `cacheable` flag
  (`WeightSource.cpp:150-190`) and `ExpertStore.cpp:1874` decides it. Today's `unbounded`
  (`splash-chat:42`, `WeightSource.cpp:102-108`) routes *every* cacheable read through the
  `F_RDAHEAD` fd and lets the kernel evict. Half-built alternative: a **priority-aware** budget so
  only streams with measured within-cycle reuse (dense weights, hot experts) populate the fd and
  one-off streams (PLE rows, token_embd) do not — raising the served fraction `f` while Cached
  Files stays at ~3.7–3.9 GB (`FACTS.md:17`).
- exact because: read path only; which physical fd serves a byte cannot change its value.
- memory delta: 0 MB steady; Cached Files must be shown ≤ today's (gate `spec.md:32`).
- gain arithmetic: `f=0.301→0.45` at today's `x` gives 14.37 tok/s (DERIVED, §1 P6), and under
  `h=1,R=6.69` it drops the byte requirement to `x≤499` (frame table; `FACTS.md:146`), i.e. it
  removes the byte-cut requirement from the stack. Alone it is +2.2 tok/s, not a path.
- dead-list check: "page-cache double-copy" (`README.md:30`) is a different kill — that was fixed
  by F_NOCACHE, which this idea keeps. The documented first-N-byte counter failure
  (`WeightSource.cpp:103-105`) is the specific reason a *priority-aware*, not counter-based,
  policy is proposed; no dead item names that.
- cheapest offline test: with Idea A's trace, classify read ranges by reuse count from
  `routes.jsonl`; simulate which subset fits the existing ~3.8 GB Cached Files and compute the
  resulting `f`. Reject if the hot set already fits (no headroom).
- confidence: **low** — `f` is OS-owned and a priority policy is unbuilt; needs live validation.

---

## 4. Handover note (archaeologist verdict)

No exact equation-level path from engine archaeology reaches 24.4. The frame (`FACTS.md:128-149`,
`model/frame.py`) relocates the problem: `h` and `R` are binding, `B` is not. Every engine mechanism
that could move `h` is either already ON without closing the gap (overlap, 1-layer partial lookahead)
or on the dead list (deeper lookahead −8%, self-draft non-exact); `R` is capped at 6.69 by physics
(D19). The only rule-bend the frame supports is relaxing exactness to enable whole-forward
prediction (`h=1`); a 15 GB memory waiver does not reach 24.4 on its own. Recommend the coordinator
spend R4/R5 effort on Ideas A (measure the two unknowns) and C (`f`) and treat Idea B as a
stackable, while framing the final R7 answer around the `h`/`R` bottleneck rather than cache hits.
