# implementation notes: spec/splash-token-prefetch-table
(append as work proceeds)

## Environment / facts
- Engine worktree: ~/.kaplumba/dev/wt-token-table (branch agent/token-table, repo splash-exact). Build: `cd ~/.kaplumba/dev/wt-token-table && make -j8 build/splash build/splash.metallib` (BUILD is the worktree-local build/). Baseline build from scratch ok.
- Decode cycle = ONE command graph: draft -> verify-input -> embedding -> target forward -> commit. Draft proposals are produced on the GPU; the CPU only knows the cycle's input tokens once the draft finished, i.e. at the earliest host step (block 0 route). Anchor token alone is CPU-known earlier but anchor-only lookup recall is .12 vs .35 for all rows.
- Trace schema: routes record `selected` = rows x (10 routed + 512 shared marker); row_contexts[r] = [request, cycle, 0, position]; decode.jsonl cycle record has `input` (8 tokens), `verified`, `retained`, `accepted`.
- Replay data: scratch copies in ~/.kaplumba/scratch/tt/*.pkl (regenerate with bench/token_table_load.py).
- K1 caveat honoured: trace3/trace1k/run1-req1 are one text; replay reports run1 only as a single-session in-sample reference, headline numbers are from the 192 distinct chat/explanation/coding requests of cache-reduction-live-20261104.
