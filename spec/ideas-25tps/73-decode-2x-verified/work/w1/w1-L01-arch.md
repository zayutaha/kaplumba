# L01 / archaeologist — replacement policy at 2,362 slots

## Verdict: 0 idea records

No replacement-policy mechanism in the engine survives as a live-worthy lever at 10.7 GB. Every
half-built or flag-gated mechanism I found is either (a) already killed by a **live** A/B at a
geometry *closer* to 10.7 GB than 15 GB, (b) offline-only, or (c) structurally wrong for the
2362-slot shared pool. Separately, even an **oracle** policy tops out at ~19.0–19.7 tok/s
(`FACTS.md:36-38,143`), so this lens cannot reach 24.4 under any flag setting. Details below are
the archaeologist deliverable; I recommend zero GPU runs and zero engine edits from L01.

## Archaeology of the replacement path (what each mechanism would do at 10.7 GB)

| mechanism / flag | code | tuned / tested where | what it does at 2,362 slots |
|---|---|---|---|
| **ARC** — `SPLASH_EXPERT_CACHE_POLICY=arc` | fully implemented T1/T2 + B1/B2 ghosts in `runtime/model/SlotRecycler.hpp:13-29,221-227`; parser `ExpertCachePolicy.hpp:17-27`; **flag off**, shipped uses `lrfu` (`~/.kaplumba/bin/splash-chat:32`) | live-killed at **11.46 GB / 2,736 slots**: ARC **10.45** vs LRU 11.21, LRFU32 12.31, shipped LRFU default 12.1–12.5 tok/s (`69-ten-gb-no-loss/implementation_notes.md:347-348`, MEASURED); ARC also "no gain" in a 15 GB decode-trace sim (`splash-sampled-tgs/tasks.md:15`) | Already 15% **slower** than shipped LRFU at a memory point only 0.76 GB above today's. 2,362 is nearer the ~2,064-distinct/cycle cliff (`69…/implementation_notes.md:139-141`), where ARC's scan-resistance should help most, yet the prior is strongly negative. No changed condition with numbers → dead. |
| **LRFU half-life** — `SPLASH_EXPERT_LRFU_HALF_LIFE` | default **128** "in demand loads" (`ExpertCachePolicy.hpp:29-45`, `SlotRecycler.hpp:31-44`); shipped leaves it at 128 (`splash-chat:32`) | "half-life 128 ≈ sim optimum"; **live 400/1200 = no change**; "Remaining online-eviction gain ≈ +0.4–0.5 pt" (`SESSION-2026-11-15-insights.md:92`, MEASURED at 15 GB). At 2,362 the sim swept 12/48/192 → 44.5/31.0/19.5% vs LRU 56.2% (`69…/implementation_notes.md:155-161`), but sim LRFU disagrees with live (`FACTS.md:94-95`) | The only tunable in the shipped policy, **never live-swept at 10.7 GB**, but the 15 GB live bound is ≤0.5 pt hit ≈ +1% tok/s (DERIVED: 0.5 pt × 409 routed ≈ 2 reads/token ≈ 4.9 MB/token; `FACTS.md:24`). Not a 2x lever; no live A/B warranted. |
| **Belady hook** — `SPLASH_EXPERT_ORACLE_EVICT` | `setNextUse` / `farthestUse` on `SlotRecycler` (`ExpertStore.cpp:1131-1132`), flag read at `ExpertStore.cpp:3782-3784` (Lru/Lrfu only) | diagnostic only, requires the future; Belady@2,362 = 74.2% hit (`FACTS.md:36,90`, MEASURED offline sim validated against live 15 GB) | Would give 105.5 reads/token ≈ 254 MB/token → ~19.0–19.7 tok/s (`FACTS.md:36-38,143`, DERIVED). Below target; unusable causally. |
| **Block isolation / per-layer slots** — `SPLASH_EXPERT_ISOLATE_BLOCKS`, `SPLASH_EXPERT_SLOTS_BY_LAYER=optimal` | `ExpertBlockPolicy.hpp:12-25`; "optimal" table hardcoded to **4,187 slots (9200M / 15 GB)** at `ExpertStore.cpp:423-431`; requires isolation (`ExpertStore.cpp:741`) | +~1.7 pt only at 15 GB (`splash-sampled-tgs/tasks.md:15`); at 2,362 the **shared pool beats per-block 53.0% vs 48.2%** (`FACTS.md:93`; `69…/implementation_notes.md:135-137`) | Shipped already has `ISOLATE_BLOCKS=0` (`splash-chat:28`) — correct at 10.7 GB. The 15 GB table cannot be used without isolation, which loses 4.8 pt of hit. Dead by geometry. |
| **Per-layout slot table** — `SPLASH_EXPERT_SLOTS_BY_LAYOUT` | `ExpertStore.cpp:402-418` (shared per-layout pool), off by default | per-layout byte budget 1–2% on short traces, immaterial live (`w0-F8e-a.md`); demand-weighted per-layout table inadmissible (needs 3.759 GB vs 2.874 GB headroom, `w0-F8e-c.md`) | Off at 10.7 GB and the measured ceiling is ~1–2%; no changed condition. Dead. |
| **Expert warmup** — `SPLASH_EXPERT_WARMUP` | flag-gated off (`ExpertBlockPolicy.hpp:57-64`), called only at bootstrap (`Bootstrap.mm:249`), executes a 128..prefill-token prefill + 16 generated tokens of a **fixed** prompt (`Runtime.cpp:4366-4385`) | shipped uses `WARMUP_ALLOC_ONLY=1` / `SKIP_COMPOSITE_WARMUP=1` instead (`splash-chat:44`); no decode gain on disk (NOT FOUND) | At 2,362 slots the arena sits ~300 above the thrash cliff, so a fixed-prompt prime is overwritten by the first real turn; the cost is startup time, not decode. No mechanism for a gain. |
| **Confidence-capped protection set** — `selectProtectedExperts` | fully implemented, deterministic ranking + cap (`ExpertProtectionPolicy.hpp:71-112`), unit-tested (`dev/tests/engine/expert_protection_policy_test.cpp`), but **zero call sites in `runtime/`** (grep `selectProtectedExperts` → header only) | never wired; no confidence signal exists anywhere in the engine | Half-built with no producer for its input. Wiring it is an engine build task, and the closest shipped analogue (hot-pin) **lost 7.5 pt** in sim (`17-cache-policy-simulator/implementation_notes.md:23,29`). Not a flag flip, no exactness upside. |

## Why the bound kills the lens (DERIVED from `FACTS.md`)

- Target 24.4 tok/s = 41.0 ms/token → **≤185 MB/token** (`FACTS.md:32-33`). At fixed τ and 2.405 MB/read,
  that needs hit ≈ **81.2%** (185/2.405 ≈ 77 reads/token; 1−77/409 = 0.812), while the *oracle*
  at 2,362 slots is **74.2%** (`FACTS.md:36,90`). Replacement alone cannot close 7 pt that even
  Belady does not have.
- All causal policies together captured **≤0.5 pt** of the 21.1-pt LRU→Belady gap; horizon-limited
  Belady with LRU fallback is *exactly LRU* for H≤24 blocks and 56.8% at H=48 (one whole cycle)
  (`FACTS.md:96-98`). The 15 GB finding "remaining online-eviction gain ≈ +0.4–0.5 pt"
  (`SESSION-2026-11-15-insights.md:92`) and the 2,362-slot sim's "21-point headroom requires true
  future knowledge" (`69…/implementation_notes.md:169`) are consistent.
- No movable memory (`FACTS.md:61-62`), so a larger arena — the only replacement lever with a
  real curve — is forbidden.

## Cheapest zero-GPU close-out (not an idea record)

If the coordinator wants the one remaining hole nailed shut: port `SlotRecycler` ARC and the shipped
LRFU (with its per-voting-load epoch, `SlotRecycler.hpp:36-44`) to a replay over
`69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` at capacity 2,362. Controls that must reproduce
published numbers before any result is believed: LRU 53.0%, Belady 74.2% (`FACTS.md:90-91`).
Kill gate: any policy < shipped +0.5 pt. Expected value ≈ 0 on the evidence above; it only documents
that the 11.46 GB ARC kill transfers to 2,362. No model load, no build (WORKER-RULES §1).

**Confidence: high** that L01 contributes ≤~1% and cannot reach 24.4; the survey covers every
replacement flag in `wt-59-t4i`. All numbers labelled: ARC/LRU/LRFU live tok/s = MEASURED
(`69…/implementation_notes.md:347-348`); hit rates and Belady = MEASURED offline sim
(`FACTS.md:90-91`); MB/token, target hit, and tok/s ceilings = DERIVED; warmup decode effect and
any ARC-at-2,362 live gain = NOT FOUND.
