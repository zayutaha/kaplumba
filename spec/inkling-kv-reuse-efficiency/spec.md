# Goal
Reduce the cost of returning to an existing Studio conversation on the 24 GiB M4 Pro by recovering more exact, previously computed attention state per byte already budgeted. First establish how much recoverable work the installed build actually loses.

## Evidence and investment decision
In the active backend log at 16:30, request 56 spent 50.140 s processing a prompt with 22,319 uncached tokens. Request 57 reused 24,864 tokens and spent 0.805 s in prefill. The first request's overlap with earlier requests is unknown. It is an example of the cost of a miss, not evidence that those tokens could be recovered. Earlier work in spec/inkling-studio-head-cache/tasks.md T9 recovered 2,912 tokens on four of four paired runs; T10 installed that fix. A different retention preference failed in spec/inkling-prefix-shared-descendant-retention/tasks.md T3. Do not repeat either experiment as a new optimization.

## Requirements and acceptance
1. Establish the exact prefix common to the actual model inputs and the deepest legally reusable boundary on the installed build. Separate new tokens, page rounding, changed input, missing KV pages and missing auxiliary resume state. Attribute bytes separately to resident KV, checkpoint state, shared pages and disk. Count shared physical pages once.
2. Replay ordinary continuations, tool rounds, edits, reopening a conversation after another chat, and cancellation. Include short and 32k-plus contexts. Measure at fixed memory and disk budgets, with one model loaded. No private reasoning in saved chats or diagnostic logs.
3. Proceed beyond measurement only if the same avoidable loss recurs on three paired trials and the recoverable prefill exceeds 500 ms median in a real Studio path. Reject changes aimed at genuinely new input or a prompt-serialization issue; route the latter to Studio.
4. Ship only if five interleaved original/candidate pairs recover at least half the measured avoidable tokens and improve median first-token latency by at least 500 ms and more than within-build median absolute deviation. Report every pair and spread. Require no repeatable regression beyond baseline spread on cold prompts, healthy continuations, decode, or peak OS physical footprint. Include disk bytes read/written and latency for reopened chats.
5. Preserve BF16 KV, model weights, exact token and media identity, full attention semantics and all existing caps. Compare exact restored tensor bytes with the uncached checkpoint and greedy output token IDs across continuations. Exercise eviction, divergent inputs, cancellation, stale disk state and unavailable cache. Invalid or incomplete state must fall back to correct recomputation.

## Open questions
Which cache-owned loss survives the deployed fixes, and how many bytes does fixing it cost? These are measurement outcomes. The first phase is worth implementing now; cache policy changes are conditional.
