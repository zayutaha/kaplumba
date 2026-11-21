verdict: KILL

killing fact (if KILL): Verbatim re-proposal of the already-killed D14 / spec 44 "residency-biased drafter (q̃)". Offline hard bound from a real misses-vs-live-residency capture: only ≤8.8% of draft-row misses are addressable in ≤3 layers, ≤6.5% of bytes, realistically ~2% — explicitly "Below the +3% keep bar" — and spec 44 was KILLED at T1 before any code (`44-residency-biased-drafter/implementation_notes.md:9-10`, `:tasks.md:8`; SIXTY_LOG.md:128-133 "KILL TEST: duplicate kill"; w0-F8d-a.md:18 "D14 Overlap-biased q̃ | KILL | dup spec44"). D25 (drafter routing head, spec.md:21/27 forbids retraining) and "cache-aware candidate rescoring" (03/27/32 V2) already KILL for the same mechanism (SIXTY_LOG.md:232-238; w0-F8a-b.md:8,54).

recomputed gain (physics angle): n/a — history angle. The number that killed it is a byte ceiling, not a speed estimate: ε≤0.065 → ≤12.54 tok/s at h=0, ≤21.66 at h=1+R (w1-L12-inte.md:120), far below 24.4.

what would prove it offline (if SURVIVES/UNSURE): n/a (KILL). The only untried variant (mincore union signal) admits the join is unverified: join `draft_reference.bin` (@15GB, target probs/q) with `routes.jsonl inverse` (@10.7GB) + page-cache bitmap; if cycle indices don't align the test is impossible and the idea dies (w1-L12-inte.md:68-72).

notes:
- Not implemented: no residency_beta flag / q̃ reweight in engine (grep of wt-59-t4i sampling.metal/DraftSelector: q_probs written 1431/1504/1513, read in accept — but no bias path). GB2-02's "engine support for a writable q is unverified (kill risk)" is REFUTED by spec 44 R0 (44/implementation_notes.md premise: TRUE); it dies on the byte ceiling, not missing code.
- "Changed condition" (48-layer arena map / mincore page-cache L2) fails: it lifts only proxy coverage, not byte gain (IDEAS.md:26,138). Page-cache-resident bytes are already cheap (f=0.268-0.301, FACTS.md:159), so steering toward them cuts near-zero PHYSICAL SSD bytes; the token-only table still covers ≤3 layers, and true 48-layer per-candidate prediction needs a drafter routing head (D25, retraining forbidden).
- Invariant wall: token→expert routes beyond ~3 layers depend on hidden state, not token id (adjacent routes share <1 expert; 44 notes:10), so no full-support q̃ built from a token table can escape the ≤6.5% ceiling; τ-loss gate δ≤0.811ε (w1-L12-inte.md:33) means any acceptance loss erases the sub-3% gain.
- The "87%" opportunity figure (spec 32 V2) is explicitly an upper bound / NO-GO offline (SIXTY_LOG.md:132; w0-F8a-b.md:54) — already dead, no changed condition.
- FACTS §Dead (FACTS.md:111-122) and all four dead lists (README.md:28-31; SIXTY_SHORTLIST.md:121-123; w0-F8d-a.md:18; w0-F8a-b.md:8,54) name this family KILL; nothing changed since the kill except an unverified data join.
