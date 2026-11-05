# Plan — splash-sampled-tgs

## Data flow under sampling (from code read, ~/.kaplumba/scratch/research/sampled-verify.md)

1. DFlash draft proposes a block. Under temperature > 0 it samples x ~ q, where q = temperature-T softmax over its
   top-16 candidates. q currently ignores top_k, top_p, min_p and penalties.
2. Target verify: exact rejection sampling. Accept iff u·q(x) < p(x); on reject, sample from max(p−q,0).
   p is penalized and filtered per row (`sampling.metal` ~972, ~1407–1663).
3. **`--verify-rows auto` is disabled for any sampled batch** (`VerifyBudget::shouldUseAdaptiveRows`,
   `Runtime.cpp` ~2318), so every sampled cycle verifies all 8 rows. Each extra verify row adds ~5.5 routed
   experts per block to the union read from SSD (decode-trace sim), and the box is SSD-bound.
   `--verify-rows fixedN` still caps rows under sampling (`Runtime.cpp` ~2330).
4. RNG: splitmix64 counter keyed by seed. With a fixed seed, output is reproducible given the same batch shape.

## Levers (each exact)

| lever | why exact | metric | task |
|---|---|---|---|
| L1 cap verify rows under sampling (fixed2/fixed3, later adaptive-for-sampled) | verifying a prefix of the draft block is still standard speculative sampling | fewer SSD bytes/cycle | T1.3a, T1.4a |
| L2 draft q applies top_k/top_p/min_p (+penalties) | rejection sampling is exact for any q, provided q(x) is the probability x was actually drawn with | higher acceptance/cycle | T1.4b |
| L3 adaptive rows fitted on sampled acceptance (separate model from greedy) | same as L1 | rows matched to sampled acceptance | T1.4c |
| L4 decode arena growth with retry (f68d28a) | cache-only | hit rate | T1.5 |

## Exactness checks

- Cache/IO levers (L4): seed-fixed output hash identical to baseline.
- L1/L3: hash may differ (RNG draws per cycle are fixed at 15, but row count changes acceptance positions).
  The argument is the standard speculative-sampling proof. Also measure sanity: the same token distribution on a
  short prompt (statistical), if cheap.
- L2: kernel-level statistical test (empirical output distribution = p) plus a sabotage check.

## Risks

- Sampled acceptance may be low enough that even 2 rows cost more than they return; fixed1 is then the floor.
- The presence penalty (1.5) cannot be mirrored in the draft without the penalty table; partial match only.

## Requirement → task

R1 → T1.1; R2 → T1.2; R3 → T1.3; R4 → T1.4*, T1.5; R5 → T1.6.
