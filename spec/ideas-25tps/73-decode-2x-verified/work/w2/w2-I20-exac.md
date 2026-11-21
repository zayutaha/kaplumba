verdict: SURVIVES

killing fact (if KILL): N/A — no exactness kill found. The specified change is read-ahead/prefetch only; routes feed the prefetch list, never routing, logits, expert-set, combine order, quantisation or sampler.

recomputed gain (physics angle): N/A — exact angle only (gain/bytes are the other killers' job). Note the claimed 472.6→335.8 MB/tok is itself a borrowed GUESS copied from the shipped-lookahead KILL (w1b-GC2.md:3,9; w1-L21-inte.md:14), not a measurement of this idea.

what would prove it offline (if SURVIVES/UNSURE): Static guard: confirm the diff touches only read-ahead submission in ExpertStore.cpp, not the exact pass / verify set / sampler. At build time run greedy identity on/off (prose+long, 512 tok) per splash-lookahead-partial/implementation_notes.md:5, then sabotage the prefetch→arena path and re-run: identity must still hold, proving prefetch is output-inert.

notes:
- Exactness holds verbatim under the shipped read-ahead argument: "Provisional values only: the exact pass rewrites every buffer the provisional dispatches write before it reads it" (ExpertLookahead.hpp:4-8); greedy identity already PASS for that path (implementation_notes:5).
- Prefetch cannot corrupt or starve the exact pass: read-ahead runs only while no "now" batch is active (SsdReaders.hpp:9-12), demand has priority + reserved bytes so speculative work cannot consume them (SsdReaders.hpp:214-216,258-260), and a failed speculative read "is no failure" (SsdReaders.hpp:24).
- No touched exactness surface: rejection-resampling residual / acceptance (sampling.metal:694-695,760-762), ties, stop tokens, presence penalty, KV/GDN commits — the idea changes none of them, and a wrong prefetch only wastes bytes.
- Confidence: HIGH on exactness, LOW on value (the cross-cycle eviction gap is unmeasured; the source's own 10%-missing KILL GATE decides it — w1-L21-inte.md:24-27).
- Caution for the coordinator: the name "VERIFY-STATE CARRY" suggests state reuse, but the spec carries only route SETS for prefetch. If any implementer extends it to reusing hidden/KV/GDN state from accepted rows, that is a new state-commit path needing its own bit-identity proof — not covered by this SURVIVES.
