# implementation notes: spec/splash-token-prefetch-table
(append as work proceeds)

## Environment / facts
- Engine worktree: ~/.kaplumba/dev/wt-token-table (branch agent/token-table, repo splash-exact). Build: `cd ~/.kaplumba/dev/wt-token-table && make -j8 build/splash build/splash.metallib` (BUILD is the worktree-local build/). Baseline build from scratch ok.
- Decode cycle = ONE command graph: draft -> verify-input -> embedding -> target forward -> commit. Draft proposals are produced on the GPU; the CPU only knows the cycle's input tokens once the draft finished, i.e. at the earliest host step (block 0 route). Anchor token alone is CPU-known earlier but anchor-only lookup recall is .12 vs .35 for all rows.
- Trace schema: routes record `selected` = rows x (10 routed + 512 shared marker); row_contexts[r] = [request, cycle, 0, position]; decode.jsonl cycle record has `input` (8 tokens), `verified`, `retained`, `accepted`.
- Replay data: scratch copies in ~/.kaplumba/scratch/tt/*.pkl (regenerate with bench/token_table_load.py).
- K1 caveat honoured: trace3/trace1k/run1-req1 are one text; replay reports run1 only as a single-session in-sample reference, headline numbers are from the 192 distinct chat/explanation/coding requests of cache-reduction-live-20261104.

## T2 (table + tests)
- Build/test: `make build/engine-tests/token-expert-table && ./build/engine-tests/token-expert-table <parity scripts>`; scripts from `bench/token_table_script.py out layers entries permille pkl...` (scratch pkl in ~/.kaplumba/scratch/tt). Parity: big (no eviction), 256-entry x 12 layers, 8-entry x 3 layers (heavy eviction) all identical.
- Sabotage run (each rebuilt, then reverted): `>=`->`>` in the threshold: 13 failures; evict newest instead of oldest: 13; halving disabled: 12 (unit test line 64); replacing the wrong pair at the 12-pair cap: 12. Restored copy passes.
- Table entry = 36 B (token u32, stamp u32, 12 x u16 pairs, n u8). 3 layers x 1024 entries = 108 KB; 8 layers 288 KB.
- The 4-way/12-pair/halving C++ table is a bit worse than the idealised unbounded Python dict (chat L0-2 recall .325 vs .347); replay-gate.txt now uses the twin.

## T3-T6 (engine integration), commit 26ed7da in wt-token-table
- Flag `SPLASH_EXPERT_TOKEN_TABLE=<K blocks>` (+ `_ENTRIES` 1024, `_PERMILLE` 600, `_LIMIT` 10 = cap of experts per covered block incl. router prediction). Off by default: `tokenTable` null, every new branch guarded.
- Plumbing: `MoeBuffers.inputTokens` (DecodeTensor::InputTokens slice, set from Runtime::encodeTargetVerifyBatchForward -> QwenTargetVerifyBuffers.inputTokens -> MoE::add in both QwenTarget and Qwen4ExpTarget; the Flash-Next model uses Qwen4ExpTarget). `PartTiles` carries `scratch.selectedExperts` and the tokens. Row r of the MoE input == tokens[r]; live rows = row%8 < verifyRows[lane].
- Learning is done in `Impl::tokenTableObserve` at round 0 of each covered block's decode load: scores the table (predicted vs routed vs missed) BEFORE learning that cycle, then learns every live row (accepted or not).
- Use: `tokenTableSeed` puts table experts first in the next-block candidate list, both in the `early` path and the post-stage path (router one-layer prediction fills after). Block 0: new virtual `MoeExpertStream::addCycleStart` -> plain `graph.host` step right after HyperConnection::addInit (Qwen4ExpTarget::addVerify) -> `tokenCycleStart` reads the input tokens, plans block 0 from the table, startAheadLocked. The old recentRouted block-0 rule is disabled while the flag is on.
- /status gets `streamed_experts.token_table` (bytes, evictions, per-layer cycles / predicted / predicted_routed / routed / routed_predicted / missed / missed_predicted / issued / issued_routed).
- Gotcha: `/status` read right after a request is stale for a few seconds in this harness; tt_ab.py sleeps 8 s first.
- Gotcha: another agent's engine runs often; tt_ab.py now waits for `pgrep -x splash` to be empty (the lockf in front of the server still serializes).
- Gotcha: engine stderr does not reach server.log; debug via a file.
- First live check (256 tokens, cold table, wt-token-table build 26ed7da, flag 3): L0 predicted 950 (precision .84), recall of misses .19; L1 .60/.10; L2 .67/.10; table 110,604 bytes. Cold start explains the low recall (replay at 256 tokens is similar).
- engine-tests `expert-store` could not be run: "missing Metal function: moe_expert_gguf_sg" with build/splash.metallib (not investigated; not caused by this change as the test never enables the flag).

## T7/T8 real-model results (abliterated IQ3_S, build 26ed7da, flag SPLASH_EXPERT_TOKEN_TABLE=3)
- Harness: bench/tt_ab.py (port 18907 - other agents also use 18811 and their server answered my /status once; wait_ready now 4 h because engine-lock waits are long). Profile = samp_run BASE env, sampled prose 1024 tok (t .7 p .8 k 20 presence 1.5 seed 42).
- Greedy identity off vs on, 512 tokens: prose PASS (hash 786ed9c5691a both), code PASS, repeat PASS (287 tok). `long`: first run off=ee2d7d02daec vs on=9eaad6bfff46 (diverge at 92); control later off vs off2 on `long` both 9eaad6bfff46 -> the BASELINE itself is not run-to-run deterministic on `long` (middle-down notes saw the same 6106c.. / 9eaad.. split); `on` equals one baseline outcome, so no table effect shown, but `long` cannot discriminate. Failing branch of the checker was seen failing (that long diff).
- Sampled tg/s ABAB x3 (interleaved with other agents' engine runs, hours apart): off 13.87 / 13.96 / 14.38 (median 13.96, spread 0.51); on 14.36 / 14.41 / 14.15 (median 14.36, spread 0.26); on/off +2.9% - inside the off spread, so not a proven win. MB/token off 264.1/262.3/254.6 (mean 260.3), on 253.6/249.3/256.9 (mean 253.3, -2.7%); hit rate .803-.814 vs .804-.814.
- Online table quality over the 1024-token run (on_1): L0 predicted-precision .88, share of L0 misses predicted .36, issued reads useful .88; L1 .70/.20/.63; L2 .76/.22/.70. Matches the replay (L0 recall .40, L1/L2 .28 at steady state; the table starts empty so a 1024-token run is mostly warm-up).
- Memory: table = 110,604 bytes (3 layers x 1024 x 36 B + clocks), allocated once. The recentRouted rings (6 KB) are unused when the flag is on but not freed; no existing trim was reduced. `footprint` on the engine pid reports only "14 GB" for both arms (granularity too coarse to resolve 0.1 MB); the claim is computed bytes (+0.11 MB, 0.0008% of footprint), NOT a measured delta. Flag off allocates nothing.
- Not done: layers 4-12 (replay says L3-7 recall ~.2-.3 at precision .5-.7: more reads for little), larger per-block limit (SPLASH_EXPERT_TOKEN_TABLE_LIMIT), prefill-token learning, expert-store unit test run (metallib error).
- Why the gain is small: L0-2 are ~12% of demand bytes; the table covers ~1/3 of them (L0) or ~1/5 (L1,L2) at 1024 tokens, i.e. ~2-3% of MB/token, matching the +2-3% tg/s. Needs a longer-lived session to approach the replay recall (.30-.33 at steady state across chats).
