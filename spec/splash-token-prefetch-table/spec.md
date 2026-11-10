# spec/splash-token-prefetch-table: token-keyed expert prefetch for the early layers

## Goal
Layer 0-2 (later up to ~8) expert routes are decided almost entirely by the token at each row (fable-r31 K5: same token => 8.0/10 experts shared at L0 vs 0.75 for the adjacent position), so these layers miss the most (15.4/12.1/10.9 per cycle) and no next-layer predictor helps them. Learn, online and per session, a small fixed table token -> experts for those layers from routes the engine has already seen, and use the cycle's input tokens (anchor + drafts) to read the likely experts early. Prefetch only changes WHICH bytes are read EARLY, so outputs are exactly unchanged. Target metric: tg/s (sampled prose), via fewer exposed SSD demand misses at L0-2.

## Non-goals / restrictions
- No output change: greedy token identity vs flag off. No skipped/approximated experts.
- Memory must not rise: table is a fixed array sized in KB, allocated once; footprint measured (phys_footprint via /usr/bin/time -l) on vs off; any bytes are offset against an existing small fixed allocation.
- Default OFF (env flag). When off, the code path and the old recentRouted rule are bit-for-bit what shipped.
- No new threads, no extra SSD bytes beyond speculative reads that ride the existing speculative-priority queue (demand preempts, unstarted guesses halted at the next route as today).
- Single user. No model weights changed.

## Requirements
R1. TokenExpertTable: fixed capacity per layer, 4-way set associative, entry = token tag + occurrence count + <=12 (expert,count) pairs; learn(layer, token, experts), predict(layer, token) returns experts whose count/occurrences >= threshold (default 0.6). Deterministic, no allocation after construction. Size reported in bytes.
R2. Online learning in Impl::load round 0 (decode only) for blocks < K from the cycle's live rows: row token from the verify input token buffer, the row's routed experts from the route scratch.
R3. Use at block b+1 < K planning: table experts (not resident) first, then the existing one-layer router prediction, capped by SPLASH_EXPERT_PREFETCH_LIMIT.
R4. Use at block 0: replace the dead cross-cycle recentRouted rule (ExpertStore.cpp 2607-2613) by a cycle-start host step that reads the cycle's input tokens and starts the block-0 read-ahead from the table (when the flag is on).
R5. Flag SPLASH_EXPERT_TOKEN_TABLE=<K layers> (0/unset = off), SPLASH_EXPERT_TOKEN_TABLE_ENTRIES (default 1024 per layer), SPLASH_EXPERT_TOKEN_TABLE_THRESHOLD_PERMILLE (600).
R6. Counters (stats): table lookups, experts predicted, predicted that were routed (precision), routed-and-missed that the table covered (recall), table bytes.

## Acceptance criteria
A1. Offline replay on routes from DIFFERENT texts (not trace3/trace1k/run1-req1): reports recall / precision / MB per token per layer (evidence/replay-gate.txt). Gate to build: L0-2 recall >= 0.25 and precision >= 0.6 on prose families.
A2. Unit test (C++) of TokenExpertTable incl. sabotage run; C++ parity test: the C++ table reproduces the Python replay's predictions bit for bit on a recorded session.
A3. Real model: greedy output identical (tokens) flag on vs off on >= 2 prompts.
A4. Real model: sampled prose tg/s, ABAB x3, off vs on; median and spread; footprint on vs off (peak memory footprint not higher).
A5. Verdict recorded in implementation_notes.md and the tried-ledger, positive or negative, with numbers.

## Open questions
- Cross-request persistence: the table lives for the process lifetime (a chat session). Reset on model reload only. Waived: single user.
- Whether the block-0 cycle-start host step costs more than it saves (extra command-buffer split). Settled by T7 measurement.
