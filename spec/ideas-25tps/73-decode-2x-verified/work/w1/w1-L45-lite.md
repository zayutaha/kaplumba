# w1-L45-lite — lens L45 (compute-for-bytes), stance: literature

Sources read: WORKER-RULES.md, LENSES.md, FACTS.md, spec.md, `spec/ideas-25tps/README.md:28-32`,
`w0/w0-F8*.md` (F8a/b/c/e dead tables), `70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`,
`reference/lean-qwenflash/README.md`, `reference/lean-qwenflash/research/4090-final/REPORT.md`,
`reference/omlx/docs/MoE_Expert_Offload.md`. No model, no build, no edits outside this file.

## Verdict: ZERO fundable ideas from this lens

L45 asks for exact *recompute-instead-of-read* trades. The literature toolkit for that trade is small and every
member is either (a) already shipped here, (b) measured-dead at the entropy limit of the IQ3_S store, or
(c) changes outputs and is therefore forbidden. There is no changed condition with numbers that would
resurrect any of them, so per WORKER-RULES §7 I do not re-propose them.

### Literature candidates evaluated and killed

| Paper / engine — method | Exact? | New here? | Kill evidence (path:line) |
|---|---|---|---|
| **FlashAttention** (Dao et al. 2022) — recompute attention tiles instead of materialising an O(L²) score matrix. The canonical exact compute-for-memory trade. | Yes (bit-exact softmax re-scaling) | **No — already in.** AGENTS.md §8: "prefill attention is online-softmax (flash-style), O(L) working set". Decode KV is only 0.109 GB (FACTS.md:58), so there is no byte lever left here. | AGENTS.md §8; FACTS.md:58 |
| **EdgeMoE** (Yi et al. 2023) — compressed expert store on SSD, decompress on the fly at load time. | Yes if lossless; bit-width adaptation is NOT (changes outputs) | **No, and measured-dead.** zstd −19 = 3.9% on 256 MB of experts; xz −9e = 3.5%; ~7.9 bits/byte (i.e. IQ3_S is essentially at entropy). | `work/w0/w0-F8b-a.md:18`; `w0-F8a-b.md:32`; `47-cache-99-bound/spec.md:22-23`; README.md:28 |
| **Generic cache compression / scale–code split** (lossless recoding literature) | Yes | **No, measured-dead.** zstd 1.79% / 8.45%; split scale/code 3.23% / 10.42% on MTP/expert weights. IQ3_S scale de-duplication: 2.56% whole-shard, **0% SSD read reduction** (GGUF stores one scale nibble/group), 12 B/group bit-infeasible. Byte dedup: 0.0000% non-zero dups. | `w0-F8e-a.md:37`; `w0-F8e-c.md:141`; `w0-F8c-a.md:81`; `w0-F8c-b.md:51`; `w0-F8b-b.md:17`; `70-sixteen-at-10gb/ideas/SHORTLIST.md:198-205` |
| **Weight regeneration from seed / hash-embedding recomputation** (store a compact seed, recompute weights) | No for real trained weights | Not attempted; would need a reversible generator of the exact IQ3_S code indices, which does not exist (entropy ~7.9 bits/byte, see above). Rejected as a guess with no mechanism. | entropy number: `w0-F8a-b.md:32` |
| **Activation / KV rematerialisation** (Reformer 2020; sublinear-memory checkpointing, Chen et al. 2016) | Yes | **No useful lever.** Decode has no backward pass, and KV + lane/GDN state is 0.109 + 0.276 GB (FACTS.md:58,57). Recomputing it would add GPU time to G (32.73 ms/cycle) to save memory that is not the bottleneck. | FACTS.md:57-58,131 |
| **Sparse activation / ReLU-predictor neuron skipping** (PowerInfer SOSP'23, PowerInfer-2'24) | No — SiLU/SwiGLU gates produce no exact zeros; skipping changes outputs | Already killed in spirit as "expert skipping" (spec §Non-goals). | spec.md:28 |
| **Router-prediction so fewer speculative reads are issued** (MoE-Infinity, ExpertFlow, Fiddler; "prefetch only") | Prefetch does not change outputs, but literature gain does not transfer | **No, dead and independently reconfirmed.** Lean-QwenFlash: router prefetch doubled disk bytes 50–56 → 100 MB/token with no speed gain; here 05/09/11/14/36/38/39/46 and 72 D30 (hit +5 pt, tok/s flat). | `reference/lean-qwenflash/research/4090-final/REPORT.md:34`; FACTS.md:114,25 |
| **On-arrival expert compute / fused CPU-GPU expert math** (MoE-Lightning, Fiddler) — compute work while SSD is busy | Yes in principle | This is **L18/L20, not L45**: it hides fixed work, it does not recompute bytes away. No byte reduction, so out of lens. | FACTS.md:146-147 |

### Why the magnitude gate fails even in the friendliest frame (DERIVED, from FACTS.md)

- Today: B = 472.6 MB/token × τ 2.055 = 971 MB/cycle; f = 0.301, R = 4.84 GB/s, G = 32.73 ms/cycle
  (FACTS.md:14,15,131). Wall = 168.2 ms/cycle (FACTS.md:15).
- 24.4 tok/s at τ 2.055 needs 84.2 ms/cycle (DERIVED: 2055/24.4), i.e. **−84 ms/cycle**.
  Each MB/cycle removed is worth (1−f)/R = 0.699/4.84 = 0.1444 ms/cycle
  (DERIVED), so recompute would have to remove ≈582 MB/cycle = **60% of all read bytes**.
- Lossless recoding of an entropy-coded IQ3_S store measurably yields ≤~10% and often ~3%
  (see table). Even granting 15% — ~3× the best measured number, a GUESS — saves
  971×0.15×0.1444 = 21 ms/cycle → 13.96 tok/s, far short of 24.4.
- In the best overlap frame (h=1, R=6.69, f=0.45) FACTS.md:144 still requires 499 MB/token,
  i.e. B = 499×2.055 = 1025 MB/cycle; but there B is already raised by the extra committed
  tokens, and the byte cut required relative to a matched-τ baseline is still ~17–20% —
  above the measured lossless ceiling. Overlap is L17/L20/L23, not recompute.

### Exactness caveat for any future offload/recompute scheme

`reference/omlx/docs/MoE_Expert_Offload.md:122-138`: changing gather/reduction order by cache
residency forks greedy output at marginal tokens ("bit-identical at any fixed setting, paraphrase-level
across settings"). Spec A4 requires token-identical greedy at the *shipped* setting, so any recompute
that changes reduction order needs a fixed, hash-identical kernel path to be admissible.

### What would have to change for L45 to become viable (NOT a proposal)

A lossless representation of the IQ3_S code stream with entropy well below the measured ~7.9
bits/byte, combined with a GPU decode folded into the existing 2.59 ms/cycle repack kernel
(FACTS.md:43-44; repack is mandatory, IQ3_S bytes are bit-transformed/tile-ordered —
`w0-F8b-a.md:33`). No such representation is on disk or in the cited literature, so confidence is
**low** that this lens contributes at all to the 2x target. Recommend the coordinator spend kill-agent
budget on L17/L20/L23 (overlap and read path) and L02/L01 (capacity), not here.
