# w1-L42-arch — L42 (multi-turn & time locality), stance: archaeologist

Read-only. Source: `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (shipped binary's tree, HEAD dfcca31 per
`FACTS.md:11`). No model loaded, no build, no edits outside this file.

## Verdict: 0 ideas survive

Every time-locality mechanism I found in the engine source is **(a) already ON in the 12.19 tok/s shipped
config**, **(b) prefill/TTFT/state-only with no decode-byte effect**, **(c) not bit-exact**, or **(d) killed —
including the last "unbuilt" one, which has since been killed in sim**. The one mechanism that was genuinely
half-built (`SPLASH_IDLE_REFILL` / spec 45(b)) is now **explicitly falsified at 2362 slots**, not merely
bounded. R6 should carry **zero contribution from L42**.

Frame (DERIVED on `FACTS.md`): target 24.4 tok/s = 41 ms/token = ≤185 MB/token vs today 472.6
(`FACTS.md:14,32-33`). Even perfect Belady at 2362 slots gives ≈19.7 tok/s (`FACTS.md:36-38,143`), and a
*perfect* first-64-token cross-turn carry gives 14.15 tok/s (`w1-L07-phys.md:38-48`, as cited by
`w1-L42-lite.md:12`). No residency/time policy can move bytes by ÷2.56; this lens cannot reach 2x.

## Archaeologist inventory — time-locality machinery in source, and what it does at 10.7 GB

| Mechanism | Source | State @10.7 GB | What it would do at 10.7 GB |
|---|---|---|---|
| `SPLASH_IDLE_REPLAY` | `Engine.hpp:84-92`, `main.mm:220-221`, `splash-chat:37` | **ON** (code default false, launcher sets 1) | Hidden prefill-only replay of finished prompt+reply during idle; publishes composite state at last whole page, yields after ≤1 command. TTFT/state carry-over only; bit-identical to cold (`exact-end-resume.md:34-38` as cited by `w1-L07-arch.md:11`). It also re-routes the whole prior turn through READ_CACHE, warming the page-cache L2 — i.e. the only cross-turn *expert-byte* prefetch that ships is already on. Decode gain as a new lever = 0. |
| `SPLASH_KEEP_LANE` | `Engine.hpp:93-99`, `main.mm:222-223`, `splash-chat:37` | **ON** | Keeps GDN cell/draft rings/context across turns. **Not bit-exact**: turn-2 logits drift ~0.16 median at a near-tie (`keep-lane-drift.md:5-10,25-29`). Disqualified on exactness; TTFT-only anyway. |
| `SPLASH_TYPEAHEAD` + score-token path | `splash-chat:70-71,220-235`, `Engine.cpp:2659,2729` | **ON** | Emits prefill-only requests (`maxNewTokens=0`, scoreTokens {0,1,2}) at typing pauses. This **fills the user-think window with prefill** that itself claims arena slots (`45/implementation_notes.md:8`); there is no free idle SSD window to refill into (`w1-L42-inte.md:6`). |
| `SPLASH_PREFILL_CARRY_AHEAD` | `ExpertStore.cpp:452-464` | **ON** (code default) | Long expert-major prefill commands carry read-ahead groups into decode — the engine's only expert-arena cross-boundary carry. Already shipped; `SPLASH_PREFILL_DEEP_AHEAD` (`ExpertStore.cpp:465-473`) is OFF and is prefill-subset read-ahead (L08). |
| `SPLASH_IDLE_REPLAY_CHECKPOINT` | `main.mm:225-232` (default 128 tokens) | shipped default | A 15-GB-era granularity knob. Changing it only changes where replay publishes progress states (TTFT), not decode bytes; smaller arena does not create a gain. |
| `SPLASH_EXPERT_LRFU_HALF_LIFE` | `ExpertCachePolicy.hpp:29-45` (default 128 demand loads) | shipped `lrfu`, knob unset | Time-locality tuning parameter. At 10.7 GB (2362 slots vs 4464 at 15 GB, `FACTS.md:53,98,91`) 128 loads is a larger share of the cache's turnover, but replacement is at its bound: ≤0.5 pt hit ≈+1% tok/s (`w1-L01-arch.md:17`, as cited by `w1-L38-arch.md:36`); LRFU sim −8 pt vs live +1.1 at 11.46 GB (`FACTS.md:94`). Owned by L01. |
| ColdScorePredictor (SCM1) | `ColdScorePredictor.hpp:13-45`, `ExpertStore.cpp:3835-3842`, `main.mm`-style env gate `ExpertStore.cpp:3835` | **half-built, OFF** — `load()` returns null unless `SPLASH_EXPERT_COLD_SCORE_CHECKPOINT` is set | Frozen epoch-13 ranker: max over 8 producer score rows, `alpha·max+bias`, softmax, `p≥0.05`, nominates speculative reads (`ColdScorePredictor.hpp:15-19,24-27`). No checkpoint `.bin` artifact found on disk (`w1-L07-arch.md:16`), and the closest live A/B — learned-prefetch reranker — was flat: 14.69 vs 14.64 tok/s, ranges overlapping, unused bytes ~70 MB/tok in all arms (`splash-sampled-tgs/evidence/learned-prefetch-bounded-ab.md:26-31`). Predictor family dead (`FACTS.md:114-115`). Owned by L35/L38/L21. |
| `SPLASH_TURN_RESTORE` / `SPLASH_IDLE_REFILL` (spec 45(b), 70 T20) | **NOT PRESENT** in source; `45/tasks.md:4` T3 unchecked | never built in engine — **but killed in sim** | See the correction below. |
| `SPLASH_LOOKAHEAD_DEPTH/DEEP_LIMIT/DEEP_INFLIGHT` | `ExpertLookahead.hpp:23-70` | depth 1, limit 8, inflight 16 | Cross-*cycle* route reuse through provisional chains. Deeper lookahead is on the dead list (`FACTS.md:116`); `router` chain already measured 15.7 vs 14.6 tok/s (`ExpertLookahead.hpp:75-80`). Owned by L08/L20. |
| READ_CACHE + SELECTIVE_CACHE (page-cache L2) | `ExpertStore.cpp:386+`, `splash-chat:35` | **ON** (+1.72 tok/s at identical footprint, `FACTS.md:10,88`) | Cross-cycle page-cache reuse is already saturated: read-ahead is only 1 block ahead, so warmed pages are consumed by the very next demand; replay on real routes gave "warmed resident at demand" delta **0** under both policies (`70-sixteen-at-10gb/ideas/SHORTLIST.md:128-136`). Cached Files 3.7–3.9 GB with flags on (`FACTS.md:17`) — growing it is forbidden (`spec.md:32`). |

## Correction for the coordinator (new since L42-lite/inte were written)

`w1-L42-lite.md:75` and `w1-L42-inte.md:8,18` state that the active restore variant (45(b) / 70 T20) was
"never built" and propose an offline sim to test it. **That offline test already exists and KILLs it.**
`70-sixteen-at-10gb/ideas/SHORTLIST.md:138-146`:

- LRFU/recycler sim with real `vote()/lowestScore()/touch()/claim()` and lend/shrink+restore, at the exact
  production **2362 slots**, N=64: first-64 hit **+0.012 pt**; 5-seed mean **−0.002 pt**; best anywhere
  (N=512, 8× byte budget) **+0.598 pt**, far below the 3 pt gate.
- **Mechanism falsified**: in the best regime the *inverted-vote sabotage* gives the SAME +0.598 pt as real
  refill — the gain is only re-populating free slots, not `vote=true` scoring. The measured −6.9 pt cold-start
  gap (`w1-L42-inte.md:8`) is therefore **not closed by this design**.
- Also confirmed by three independent F8 kill reports: `w0-F8c-a.md:80`, `w0-F8c-b.md:50`, `w0-F8c-c.md:73`.

Do not book restore into R6, and do not re-run the proposed `routes.jsonl` restore sim as if unanswered.

## Why no idea record (candidate → kill mapping)

1. **Turn-boundary hot-set restore / idle refill** → killed at the exact config, mechanism falsified by
   inverted-vote sabotage (`SHORTLIST.md:138-146`); perfect carry ceiling 14.15 tok/s (`w1-L07-phys.md:38-48`).
2. **ColdScore / learned preload to cut the 80.78 GB unused prefetch** (`FACTS.md:13`) → flat live A/B, no
   artifact on disk, predictor family dead; L35/L38/L21 owned. Also: unused bytes are a *volume* problem,
   not a locality problem — bytes model already explains D30's null (`FACTS.md:26,134`).
3. **Retune time-locality knobs for the smaller arena** (LRFU half-life, replay checkpoint, read-ahead depth)
   → L01/L08/L20 owned, each bounded ≤~1% and all at or below the Belady cap (`FACTS.md:36-38,143`).
4. **Cross-turn KV/state carry** (`IDLE_REPLAY`, `KEEP_LANE`, `TYPEAHEAD`) → shipped, TTFT-only, and
   `KEEP_LANE` is not bit-exact.

R6 carry-forward: **assume 0 tok/s from L42**; cross-turn state mechanisms are inside the 81.85 ms/token
baseline (`FACTS.md:14`) and must not be counted as unclaimed levers. The 3.3–4.1 s gaps between turns are
prefill, not idle SSD time (`w1-L42-inte.md:6`), so there is no window left for a new time-locality reader.
