# L12 — literature report (w1-L12-lite)

Scope: exact **cache-aware proposal distributions** — reweighting the speculative-sampling proposal q toward
tokens whose experts are resident. Read mode: no model loaded, no build, no file changed except this report.
Every number is cited `path:line` or labelled MEASURED / DERIVED / GUESS. `reference/` was scanned; no web used.

## Literature landscape (papers/engines known from training; on-disk `reference/` checked)

| Method | Core idea | Exactness | New here / why it dies here |
|---|---|---|---|
| Speculative sampling (Leviathan et al. 2023; Chen et al. 2023) | accept draft token with `u·q<p`, correct by resampling from `(p−q)+` | distribution-exact for **any** full-support q, provided the q actually drawn from is the q written | already shipped: `sampling.metal:1431,1504,1512-1513` (draw/write q), `sampling.metal:1649-1672` (accept+residual), FACTS.md:77 |
| Residency-biased q̃ ∝ q·exp(β·r(c)) (importance-weighted rejection sampling) | steer proposals to cached experts; keep full support | exact iff q̃ is both the distribution sampled and the one written to `q_probs`; greedy lane uses argmax, not q | **tried and killed**: `44-residency-biased-drafter/implementation_notes.md:4-10` (R0 premise TRUE, R1 bound KILL); D14 `w0-F8d-b.md:20` |
| Lookahead Decoding n-gram pool (Fu et al. 2024); prompt-lookup codrafter (this repo spec 02/23) | propose from previously seen continuations | exact if full-support residual correction retains q_dflash | prompt version killed: `README.md:6`, `23-prompt-lookup-offline/report.md:22-26,32,37` (copied token right ~45% vs drafter 90%, best policy +0.03% τ); **trajectory-residency variant not tried** — record L1 below |
| SpecInfer / Sequoia (Miao 2023; Chen 2024), Medusa, EAGLE-2 | pick tree / width by cost | exact for any tree | already covered by L11 (`w1-L11-lite.md`) and L13 (`w1-L13-lite.md`); the tree-verify kills apply (`FACTS.md:116-117`) |
| MoE-offload systems: MoE-Infinity (PVCache), Fiddler, ExpertFlow, MoE-Lightning, PowerInfer-2, LLM-in-a-flash, DAOP, Klotski, EdgeMoE | cache / prefetch / partition experts | their exact ideas are replacement + prefetch, **not proposal reweighting** | all already here or killed: `FACTS.md:114-116`, `w1-L13-lite.md:36`; on-disk `reference/omlx`, `reference/exllamav3`, `reference/lean-qwenflash`, `reference/splash` contain no cache-aware-speculative-proposal mechanism |

## Structural bound — the key finding of this lens

Because the q written to `q_probs` must equal the distribution actually drawn from
(`44/implementation_notes.md:4-6`; `sampling.metal:1431,1512-1513,1649-1672`), the **marginal distribution of
committed tokens is p regardless of how q̃ is reweighted**. Standard speculative sampling cannot change *which*
tokens are emitted in expectation — therefore it cannot change the reads for the accepted chain. The only bytes
q̃ can move are those of **rejected draft rows**. That whole pool is ≤5.3% of all reads
(`w1-L13-cont.md:58-60`, DERIVED), which independently matches spec 44's ≤6.5% byte ceiling
(`44/implementation_notes.md:9-10`; `w0-F8d-b.md:20`). The bound is structural — a better residency predictor
cannot lift it.

Consequence: L12's byte ceiling is ~24–28 MB/token off 472.6 MB/token (DERIVED, 5–6%). At BASE that is
**+1.7% (frame, `w1-L13-cont.md:59`) to +5% (empirical flags-on fit, FACTS.md:20-24)** → ≈12.4–12.8 tok/s.
It cannot deliver 2x alone. It can only be the residual byte piece of the `h=1, R=6.69, τ→2.38` stack
(FACTS.md:140-145), where FACTS.md:144-145 requires ≈392 MB/token (17% cut) at unchanged τ, or ≈339 MB/token
if wider verify lifts τ while bytes/cycle stay flat.

---

### IDEA L12-L1 — Trajectory-residency q̃ from observed full-layer routes (Lookahead-Decoding-style n-gram signal)

- lens / stance: L12 / literature (importance-weighted rejection sampling + Lookahead Decoding's
  "propose from the recent verified trajectory" idea; papers known from training, no web).

- mechanism: DFlash emits 16 candidates + q per position (`sampling.metal:1431,1512-1513`; FACTS.md:74).
  Keep a small ring of the last W committed tokens with the **48×10 expert ids actually observed** for each in
  the exact pass (the `inverse` arena-slot column of `routes.jsonl`, FACTS.md:101-102). For a candidate c define
  r(c) = mean of `[slot != kNoSlot]` over its recent observed routes (arena residency; optionally OR an
  `mincore()` page-cache-L2 hit, since READ_CACHE serves f=0.301 of bytes — FACTS.md:10,131; D07 census
  unrun). Set q̃(c) ∝ q(c)·exp(β·r(c)) with a floor mixing mass back to plain q so support is unchanged;
  **sample from q̃ and write q̃ into `q_probs`** (`sampling.metal:1431,1504,1512-1513`), so the accept test
  `u·q̃<p` and the residual draw are consistent (`sampling.metal:1649-1672`). Never touch the greedy argmax
  lane (`sampling.metal:1524-1528`). This replaces spec 44's token→expert table (≤3 layers, default off —
  `44/implementation_notes.md:8-10`, `ExpertStore.cpp:1250-1252`) with **observed full-layer routes from
  recent cycles**, which have no layer-coverage limit.

- exact because: speculative sampling returns p for any proposal with correct q bookkeeping
  (`44/implementation_notes.md:4-6`; `sampling.metal:1649-1672`). r(c) is a function of *past* cycles only,
  independent of this cycle's target draws, so it cannot bias the output. Full support is preserved by the
  floor, and greedy is untouched (token-identical). The q-write/sabotage unit test of spec 44 R3c is
  mandatory (`44/spec.md:29-30`).

- memory delta: ≤0.1 MB — a ring of W=64 tokens × (4 B id + 48×10×2 B ids) ≈ 62 KB plus 16-float score
  arrays; also needs a one-line const accessor into the slot map (spec 44 noted the private-member obstacle,
  `44/implementation_notes.md:11`). Zero change to arena, staging, KV/GDN, page cache, or drafter. Total stays
  ≤10.7 GB.

- gain arithmetic: oracle byte pool 5.3% of reads (`w1-L13-cont.md:58-60`, DERIVED) → 472.6→447.5 MB/token.
  Frame (FACTS.md:131, G=32.73, R=4.84, f=0.301): B=447.5×2.055=919.6 MB/cycle → wall 165.6 ms →
  **12.4 tok/s, +1.7% (DERIVED)**; empirical fit (FACTS.md:24) gives 14.76+0.142·447.5=78.3 ms →
  **12.8 tok/s, +5% (DERIVED)**. Under the stack h=1,R=6.69 (FACTS.md:140): unchanged B=971 → 20.3 tok/s;
  a further 5% cut → 21.4 tok/s (DERIVED) — still below 24.4. Only with wider verify holding B≈971 and τ→2.38
  does the residual ~5% cut carry the stack to ≈24 tok/s (FACTS.md:141,145; `w1-L13-inte.md:18`). GUESS:
  trajectory coverage (how often a DFlash candidate was generated in the last W tokens) is unmeasured; most
  candidates will have r(c)=0, so realised saving is likely well under the 5.3% oracle.

- dead-list check: closest = **D14 / spec 44** (`w0-F8d-b.md:20`; `44/implementation_notes.md:7-10`) and
  **prompt-lookup codrafter** (`README.md:6`; `23-prompt-lookup-offline/report.md:22-26`). Changed condition:
  spec 44's bound came from a token-only table covering ≤3 layers; this uses the **observed 48-layer routes**
  of recently committed tokens (`routes.jsonl inverse`, FACTS.md:101-102), so the layer-coverage ceiling does
  not apply; the prompt-lookup kill was about copying from the static prompt (45% right vs 90%), whereas this
  copies from the model's own dynamic trajectory and targets rejected-row bytes, not accepted tokens.
  **But** the structural bound above caps any q̃ at ~5% bytes, so the changed condition makes the ceiling
  reachable, not higher — the old kill's conclusion (below +3% bar at the old config) survives as a speed
  verdict. Not a route to 24.4 by itself.

- cheapest offline test: no model load. Join `draft_reference.bin` (3,154 cycles × 7 positions × 16 candidates,
  raw logits + q — FACTS.md:105) with `routes.jsonl` (`inverse` slot per cycle×layer×row — FACTS.md:101-102)
  and the 6,275 target top-32 records (`~/.kaplumba/data/draft-proofreader/`, FACTS.md:104): compute r(c) from
  the last W cycles, form q̃, replay `u·q̃<p` with saved uniforms, and report τ plus rejected-row union bytes;
  feed (τ, MB/token) to `model/speed_model.py` (FACTS.md:129). Sabotage: (i) β=0 must reproduce shipped τ/bytes
  exactly; (ii) bias the proposal but write unbiased q — the acceptance-identity check must fail
  (`44/spec.md:29-30`). Kill if byte cut <3% or τ loss >1%.

- confidence: **low-med** — exactness is airtight and all data is on disk, but the structural ceiling (~5% bytes,
  +1.7–5% alone) is an order of magnitude below the required +100%, and trajectory coverage is unmeasured.

## Considered, no record
- **Optimal-importance-proposal theory** (q* ∝ p for zero variance; cost-weighted variants): confirms q can only
  change estimator variance / rejected rows, not the emitted distribution — same structural bound; no new lever.
- **MoE-Infinity / Fiddler / ExpertFlow / MoE-Lightning / PowerInfer-2 / LLM-in-a-flash**: their exact techniques
  are replacement and prefetch (`FACTS.md:114-116`), or approximate in ways forbidden here; none is a proposal
  reweighting mechanism.
- **Cache-aware q on the bonus row only**: bonus accepted only if all earlier rows accepted (FACTS.md:77); its
  byte share is small and it duplicates the killed "free-rider branches" (FACTS.md:122).

**Verdict:** L12 contributes at most a ~5% byte cut / +1.7–5% tok/s alone. It cannot reach 24.4; it is only a
necessary residual piece of the `h=1 + R=6.69 + wider verify` stack, and its gain there is unproven (coverage
and acceptance loss both unmeasured).
