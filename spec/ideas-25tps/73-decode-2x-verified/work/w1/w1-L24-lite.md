# L24 — Drafter placement (run the drafter inside SSD-bound phases) — literature stance

**IDEA RECORDS: 0.** I surveyed the canonical exact speculative-decoding and SSD/flash-offloaded-MoE literature
(2023–2026). No method is simultaneously (a) a *placement* change, (b) exact here, and (c) new here. Every
candidate is already shipped, already dead, requires a forbidden drafter change, or is bounded below the target
by the frame. This independently confirms the contrarian verdict in `w1-L24-cont.md` by a different route.

## Literature survey — each named method, exact?, new here?

| paper / engine | method | exact? | new here? | disposition |
|---|---|---|---|---|
| Leviathan et al. 2023 "Fast Inference from Transformers via Speculative Decoding"; Chen et al. 2023 "Speculative Sampling" | acceptance `u·q < p` + residual resampling | **yes, for any proposal q** | n/a — it is the invariant, not an idea | Because correctness is independent of *when* the drafter runs, literature grants no placement lever, only wall-clock. Shipped rule: `sampling.metal:1649-1672` via `FACTS.md:77`. |
| SpecInfer (Miao 2023), Medusa (Cai 2023/24), EAGLE / EAGLE-2/3 (Li 2024/25), Lookahead Decoding (Fu 2024) | tree / multi-head / feature-level drafting; cheaper or higher-τ drafts | yes, but they **change the draft generator** | **no** — DFlash is fixed and retraining/replacement is forbidden (`spec.md:19-20`, `DFlashDraft.hpp:240-270`) | Out of L24's scope (content, not placement). The shipped drafter reads target layers `[3,17,31,47]` (`config.json:17-22`, `DFlashDraft.hpp:88-91`), so it cannot be swapped for a literature drafter. |
| LayerSkip (Elhoushi 2024) early-exit self-speculative decoding | early layers draft, later layers verify | exact in principle | **no** — needs layer-dropout training (forbidden) and the early draft still reads the same offloaded experts, so no I/O saving | Local analogue already killed as non-exact self-draft phase 2 (`FACTS.md:122`, `README.md:9`). |
| PowerInfer / PowerInfer-2 (Song 2023/24), MoE-Infinity (Xue 2024), Fiddler, ExpertFlow, LLM-in-a-flash | overlap dense compute with SSD weight loads; prefetch from predictors | exact (prefetch only) | **no** — this *is* the shipped 1-layer lookahead/read-ahead (`ExpertLookahead.hpp:3-8`, `FACTS.md:10,80`); prediction/prefetch is dead (`FACTS.md:114`) | "Compute during SSD wait" already ships as lookahead, not as a free slot for the drafter. |
| AsyncLLM / pipelined speculative decoding (decouple draft and verify timelines) | run drafts concurrently with the other phase | exact in principle | **no** — single-user dependency wall: the draft graph encodes read choices (`Runtime.cpp:4118-4122`) and reads precede the verify pass (`Runtime.cpp:4130`); the drafter needs the committed token + KV, which exist only after verify | Same as killed D17 "draft during disk waits" (`w0-F8d-a.md:21`, P(all accepted) 3.52%/7.17% < 25%). |

## Why no idea survives

1. **Frame bound (numbers from FACTS only).** `G = 32.73 ms/cycle` fixed GPU+host, SSD term
   `B(1−f)/R ≈ 140 ms/cycle`, overlap `o ≈ 0` (`FACTS.md:131-133`). Even hiding **all** of `G` gives
   **14.7 tok/s** (`FACTS.md:138`); hiding only the drafter's 5.5–7 ms GUESS (`FACTS.md:48`) gives
   `12.19/(1 − 6/168.2) ≈ 12.6 tok/s` (DERIVED). Target is ≥24.4 (`spec.md:6`). L24 changes none of `B, f, R`,
   which are the only levers the frame says can reach 24.4 (`FACTS.md:144-147`).
2. **Data dependency.** The drafter needs the last target layer (`config.json:17-22`, layer 47), and the read
   set is encoded *after* the draft graph (`Runtime.cpp:4118-4122` → `4130`). No same-cycle placement;
   cross-cycle placement needs post-commit state and is already killed (D17).
3. **Dead list, no changed condition with numbers.** 12 drafter-critical-path DONE (`README.md:16`); D17 kill
   (`w0-F8d-a.md:21`); 18 ANE-drafter HARD NO-GO, 4.5 ms vs 1.2–1.5 ms GPU, net −3–8% tg/s
   (`w0-F8a-a.md:24`); D12 layer-skip self-draft only 3–6 ms spare and near self-draft-phase-2 kill
   (`SIXTY_SHORTLIST.md:91-93`). Re-proposing any violates WORKER-RULES §7.

## One literature insight worth keeping (a stackable lever, not an idea)

Because speculative sampling is exact for **any** `q`, *if* a placement window is ever found in another lens,
the drafter can move there at zero exactness cost — even numerical differences in `q` are safe as long as the
verify step uses that same `q` (the reason ANE was exactness-safe; it died only on latency, `w0-F8a-a.md:24`).
So L24 can only ever be a free ~3–4% add-on to a bytes/page-cache/SSD-rate plan, never a 2× lever.

## Cheapest offline test (to close a NOT FOUND, not to propose)

Mine saved `cycles.jsonl` (`gpu_command_span_ns`, `host_wait_ns`; `FACTS.md:107`) for GPU-idle ms coincident
with SSD wait; KILL if the window < 6 ms/cycle. Caveats: the file is @15 GB, not the shipped 10.7 GB
(`FACTS.md:109`), and even a favourable answer is capped at 14.7 tok/s by the frame bound above.

**Confidence: high** that L24 cannot reach 24.4 — frame ceiling 14.7 tok/s + hard data dependency + every
literature variant already dead. The drafter's exact GPU ms remains GUESS/NOT FOUND (`FACTS.md:48`) but is
bounded by the `h=1` ceiling regardless.
