verdict: UNSURE

killing fact (if KILL): N/A — no on-disk proof of an actual distribution change. Closest concrete items (both unresolved, neither a proven violation): shipped argmax chooser is labelled "(not exact)" at `Runtime.cpp:2731-2732`; enabling the flag changes verified rows argmax 3.1934 → sequential 3.3491 = +4.9% (MEASURED offline, `work/w1/w1-L15-arch.md:26`), and the shipped vs sequential paths are not token-equivalent under one seed.

recomputed gain (physics angle): N/A — exact angle. (For context only, idea's own gain is 12.4–13.4 tok/s, never 24.4; I22 is not a 2x path.)

what would prove it offline (if SURVIVES/UNSURE):
1. Replay `draft_reference.bin` (3,154×7×16 q/logits) through both `draft_verify_rows` branches (`sampling.metal:1551-1571` vs `:1572-1607`); dump per-cycle row-count histograms.
2. Brute-force enumerate `u·q<p` + residual resampling (`sampling.metal:1649-1672,690-779`) over (p,q) grids for both row selectors; assert retained-token marginal identical (tol 1e-6).
3. Run `dev/tests/engine/verify_budget_test.cpp:575-606` with flag on: asserts each decision reads only confidence[0..i] (stopping time).
4. Same-seed regression: generate 4k tokens with argmax vs sequential on a fixed preset; distribution-two-sample test must not reject (token strings WILL differ by design — test the distribution, not the hash).
5. Sabotage: make the sequential rule read confidence[i+1]; the stopping-time test must FAIL.

notes:
- GREEDY is untouched: `verify.sequential=true` is set only `if (sequentialSampled && sampledBatch)` (`Runtime.cpp:2734`); greedy path is `accept_greedy_lane` (`sampling.metal:1825-1837`). So greedy token-identical holds.
- SAMPLED distribution is theoretically exact for ANY verified prefix: residual resampling (`sampling.metal:690-779,1649-1672`) is exact independent of prefix length; 1e6 synthetic draws gave 0 mismatches (`w1-L41-cont.md:57-58`); engine asserts stopping-time property (`VerifyBudget.hpp:126-132`, `verify_budget_test.cpp:575-606`, `w0-F8e-b.log:939-940`).
- Unresolved caveat blocks a clean SURVIVE: "target numerics may depend on verify width (channel iii), and host double vs kernel float can disagree at threshold boundaries (channel ii)"; audit `~/.kaplumba/scratch/research/audit-sequential-rule.md` is MISSING (`w0-F8e-b.log:941-943`). Row count changes +4.9%, so a same-seed token regression would differ — spec A4 (`spec.md:75`) requires that test before any claim.
- No quantisation change, no new buffers (0 MB), no KV/GDN state change; skip work is only unverified (uncommitted) rows, which is exact. Stop-token cut (`finish_acceptance`, `sampling.metal:1631-1642`) and presence penalty evolve along a distribution-identical committed sequence.
- Idea's own source admits "changes distribution vs today's non-exact argmax baseline, so the exactness reference must be fixed first" (`work/w1c/IDEAS.md:30` / GB1-06 `w1b-GB1.md:15`). This is a compliance gate, not a measured gain; resolve via the A4 test above before booking any speed.
