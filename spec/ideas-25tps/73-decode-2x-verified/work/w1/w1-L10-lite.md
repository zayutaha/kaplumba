# w1-L10-lite — L10 (multi-candidate verify), stance `literature` (read mode, no files edited except this report)

Read: FACTS.md, spec.md, LENSES.md, WORKER-RULES.md, README.md §Dead, SIXTY_SHORTLIST.md, 72 tasks.md,
W0/L10 co-reports (`w1-L10-arch.md`, `w1-L10-inte.md`, `w1-L10-cont.md`, `w1-L11-lite.md`), T7/T10–T12 worker
briefs and `wt-70-t7/out/summary.md`. No model, no build, no web.

## Literature screen (what is exact, what is new here)

| Method | Core idea | Exact? | New / dies here |
|---|---|---|---|
| **RRSw** — W. Jeon et al., *Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement*, arXiv:2402.14160 (ICML 2024), Eq 2–3, Thm 3.1 | Draw k of the position's candidates **without replacement** from q; accept with `min(1, p_i/q'_i)` against the conditional remaining proposal mass; on rejection subtract the conditional proposal from the residual target, renormalise, try next; after k rejections draw from residual. | **Yes**, output = p for any q with support wherever p>0; k=1 reduces to Leviathan/Chen speculative sampling. On disk: `wt-70-t7/out/summary.md:46-58`, `70…/implementation_notes.md:30-34` (brute force max\|exact−p\| ≤1.001e-13; 1e6-draw \|z\| ≤2.565; sabotage skipping renormalisation FAILS). | **The one literature method that adds zero verify rows**, so the per-layer expert union (FACTS.md:79) and SSD bytes are unchanged. Mechanistic implementation independently found by `w1-L10-arch.md:14-22` and `w1-L10-inte.md:9-16`; spec 73 explicitly allows multi-candidate (`spec.md:20`). My distinct literature contribution below is the **truncated-q support argument**. |
| **SpecInfer** (Chen et al., USENIX ATC 2023) + its iterative-refinement sampler | Verify a draft *token tree* in one target pass; sample many accepted tokens with a tree attention mask. | Exact for any tree topology (each node tested against p on its ancestor path, residual resampling). | Tree nodes add rows ⇒ union bytes grow. Already killed here as "unconditional tree verify" / two-branch tree verify (`FACTS.md:117`, `README.md:28-30`); byte-budget tree variant already proposed by `w1-L11-lite.md:16-32`. Not new. |
| **Medusa** (Cai et al., ICML 2024); **EAGLE / EAGLE-2** (Li et al., ICML 2024 / 2025) | Multiple heads / dynamic confidence-greedy tree branches. | Medusa's *typical acceptance* is a probability-threshold shortcut, **not distribution-exact** → inadmissible under `spec.md:15-16,28-30`. EAGLE trees are exact but need a trained feature drafter (forbidden: `spec.md:19-20,30`) and add branch bytes. | Same union-byte kill; EAGLE-2's dynamic topology = killed "free-rider branches" (`README.md:29-30`). |
| **SpecTr** (Sun et al., "SpecTr: Fast Speculative Decoding via Optimal Transport", ICLR 2024) | Compute an optimal coupling π between proposal and target over k candidates to maximise acceptance at fixed target calls. | Exact (π has marginal p). | Could only **reorder** the 16 candidates inside a fixed row. T7 already shows the acceptance lift saturates at k=4: a1(4)=0.7842 vs a1(8)=0.7847 (`wt-70-t7/out/summary.md:42-43`, DERIVED) — ≤0.07% headroom left. Not worth a record; noted as killed below. |
| **Sequoia** (Chen et al., ICML 2024) | Optimal verification tree for a latency budget. | Exact (any tree). | Byte-budget version claimed by `w1-L11-lite.md`; not L10. |
| **Lookahead / Jacobi decoding** (Fu et al., 2024), blockwise parallel decoding | Drop/replace the drafter with a 2-D n-gram window, verify by exact rejection. | Exact. | Drafter replacement/self-draft: killed (`README.md:9`, `FACTS.md:122`; D11 has an unmeasured 25 ms forward, `SIXTY_SHORTLIST.md:64-68`). |
| SSD/flash-offloaded MoE papers (MoE-Infinity, ExpertFlow, Fiddler, PowerInfer-2, LLM-in-a-flash, …) | Cache/prefetch/stream experts. | Exact. | None proposes multi-candidate verification; their exact ideas are L01/L21/L23 territory and the prefetch kills (`FACTS.md:114`). Nothing to add for L10. |

**Literature verdict:** at fixed verify rows, RRSw is the only exact multi-candidate method in this literature that
does not increase expert-union bytes; every tree-shaped method re-meets the kills at `FACTS.md:117` and
`SIXTY_SHORTLIST.md:127-130`. So the literature answer for L10 is a narrow, stackable τ lever, not a new 2× mechanism.

---

### IDEA — RRSw k-candidates at fixed rows, with the top-p-truncated q handled correctly

- **lens / stance:** L10 / literature (RRSw = Jeon et al. 2024; exactness framing from SpecInfer/Leviathan; addresses an open correctness question in `w1-L10-arch.md:21`). **Dedup note:** same core mechanism as `w1-L10-arch.md` IDEA 1 and `w1-L10-inte.md` IDEA A; the new content here is the support/residual argument and the literature ceiling check.

- **mechanism:** In the sampled acceptance path (`sampling.metal:1649-1672`, cited `FACTS.md:77`), replace the single-token `u·q < p` test with the RRSw loop over k of the 16 candidates already produced per position (`draft_select_dflash`, `sampling.metal:1359-1530` per `70…/workers/t10-t12-tree-verify.md:17-18`): draw k distinct candidates without replacement from the already temperature/top-k/top-p-filtered q, test each against the conditional proposal mass `q'_i = q_rem/R_i` with the per-candidate target mass p_j already retained for each shard (`Sampling.h:66-76`; `sampling.metal:842-862`, cited `w1-L10-arch.md:7`), subtract the conditional proposal from the residual target and renormalise after every rejection, and draw from the final residual after k rejections. **Keep the verify row set and `kSampledMaxRows` unchanged** ⇒ the per-layer expert union and all SSD reads are unchanged. The engine already subtracts *every* candidate's `q_i·kept_mass` from target mass (`sampling.metal:693-697,763-769`, `w1-L10-arch.md:7`); under RRSw this is the correct residual accumulator, not waste.

- **exact because:** Jeon et al. Thm 3.1 (`arXiv:2402.14160`, on disk at `wt-70-t7/out/summary.md:48`): output is exactly p for any proposal q, including a q whose support is a **strict subset** of p's. This resolves the open question in `w1-L10-arch.md:21` ("top_p 0.8 may zero some of the 16 q"): the preset is temperature 0.7 / top_p 0.8 / top_k 20 (`FACTS.md:92`, and the engine already applies it to q — `README.md:23`), so some q_i are legitimately zero, but Jeon's residual is `Norm[(p − Σp⁽ⁱ⁾)⁺]`: any token with p>0 and q=0 is subtracted by 0 and therefore survives in the final residual draw. Do **not** renormalise q over the 16 candidates alone and discard p's out-of-support mass — that is the exactness-breaking sabotage. T7's brute-force + 1e6-draw tests and the failing sabotage are the reference (`wt-70-t7/out/summary.md:50-58`, `70…/implementation_notes.md:31-34`). Greedy tokens are unaffected (argmax over p is unchanged; sampling draws change distribution but only toward the true p).

- **memory delta:** 0 MB steady; a few fp32 slots for `q'_i`, `p_j` and extra sampling uniforms (≪1 MB, decode scratch). Total stays ≤10.70 GB (`FACTS.md:50-62`).

- **gain arithmetic:** Level-1 exact acceptance a1(1)=0.7131 → a1(4)=0.7842, lift ×1.100 (DERIVED from `wt-70-t7/out/summary.md:42-43`; k=8 gives 0.7847, so k>4 buys ~0). τ at fixed rows W=4: 2.3716→2.6093 = ×1.100 (`wt-70-t7/out/summary.md:15,29`, ESTIMATE at W≥3). Apply ×1.100 to BASE τ=2.055 (`FACTS.md:15`) → τ≈2.26; bytes/cycle stay 971 MB (`FACTS.md:15`), wall 168.2 ms → **≈13.4 tok/s (+10%, DERIVED)**; the calibrated frame (`FACTS.md:131-133`, wall 172.95 ms) gives ≈13.1 tok/s — consistent within its 3% reconstruction error. Stacked as the multiplier behind the FACTS stack "h=1 + SSD 6.69 + −12.4% bytes" = 23.12 tok/s (`FACTS.md:142`): 23.12×1.100 = **25.43 tok/s (DERIVED)**, i.e. this is the ×1.10 that can carry a ~23.1 stack over 24.4 — exactly the integrator's point (`w1-L10-inte.md:3`). Alone it cannot: even free rows top out at τ=3.14 → 18.15 tok/s (`w1-L10-cont.md:17-28`, DERIVED).

- **dead-list check:** Nearest kills are tree/sibling branches (D15 union 21.8→45.5 experts, 2.09×, `SIXTY_SHORTLIST.md:127-128`; unconditional two-branch +30% union, `FACTS.md:117`; wavefront ≤2%, `README.md:17`). Changed condition: those add **verify rows**; RRSw adds **candidates inside an existing row**, so union/SSD bytes are flat. Spec 67's multi-candidate ban does not carry over — spec 73 explicitly allows it (`spec.md:20`; `w1-L10-arch.md:20`). Also distinct from D14/drafter-sampler-alignment (`README.md:23`, killed: engine already applies temp/top-k/top-p to q): this does not change q at all, it makes the accept/residual loop consistent with the q that is already there.

- **cheapest offline test:** (a) replay `~/.kaplumba/data/draft-proofreader/draft_reference.bin` with `wt-70-t7/bench/multicand_bound.py` at k=1/2/4/8, but add a brute-force case where q's support is a **strict subset** of p's (the top_p=0.8 case) and assert the accepted-token distribution still equals p; (b) assert the committed-token sequence for a tree of one chain is bit-identical to k=1 (`t10-t12-tree-verify.md:31`); (c) diff the row-expert union in `69…/t3/oracle/routes.jsonl` between k=1 and k=8 at identical row sets — expect exactly zero change. **Sabotage:** drop p's out-of-support mass from the residual (or skip renormalisation) and confirm the distribution test FAILS with the T7 signature (`70…/implementation_notes.md:33-34`), then revert. No model, no build.

- **confidence:** **high** on exactness (Thm 3.1 + T7 numerical proof, and the truncated-support case is covered by the theorem) and on the zero-byte property (union is a function of rows only, `FACTS.md:79`); **med** on the gain, because T7's W≥3 τ cells are ESTIMATE and the Metal ABI/uniform extension is unbuilt (`w1-L10-arch.md:22`).

## Considered and killed here (no idea records)

- **SpecTr optimal coupling over the 16 candidates** — exact, but the only thing it can change at fixed rows is candidate order, and T7 shows a1 saturated by k=4 (0.7842 vs 0.7847 at k=8, `wt-70-t7/out/summary.md:42-43`): ≤0.07% τ headroom, no build justified.
- **SpecInfer / Medusa / EAGLE / Sequoia trees and EAGLE-2 dynamic topology** — exact only with new tree-attention + joint-sampling code; branch reads enter the per-layer union (`FACTS.md:79`) and hit the measured kills (`FACTS.md:117`, `README.md:28-30`, `SIXTY_SHORTLIST.md:127-130`); byte-budget version already filed under L11 (`w1-L11-lite.md:16-32`). Medusa typical acceptance is not distribution-exact.
- **Lookahead / self-draft / D11 proofreader** — drafter replacement or an unmeasured 25 ms forward (`README.md:9`, `SIXTY_SHORTLIST.md:64-68`, `FACTS.md:122`); forbidden or not byte-free.
- **No web was used**; all paper attributions are from memory plus the on-disk T7 summary and worker briefs, as the stance requires.

## Bottom line

Literature offers exactly one exact, byte-free multi-candidate mechanism for L10 — RRSw at fixed verify rows —
and its offline ceiling is a ×1.10 τ lift (≈13.1–13.4 tok/s alone; ≈25.4 tok/s only as a multiplier on a
bytes/overlap stack that already reaches ~23.1). The top-p-truncated q is *not* a blocker: RRSw's residual
preserves all p-mass outside q's support, which the engine's subtract-all-candidates bookkeeping already
computes. No literature method in this lens reaches 24.4 by itself; all tree-shaped ones re-meet the recorded
kills because union bytes grow with rows.
