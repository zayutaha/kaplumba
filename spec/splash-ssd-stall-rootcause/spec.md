# splash-ssd-stall-rootcause — spec (research, no product code)

## Goal
Explain, with measurements, why SSD reads still stall Splash decode. Raw SSD reads 6.3–6.55 GB/s (defragmented shard), but the engine only gets ~3.3–4.2 GB/s effective. Doubling raw speed by defragmenting did not speed up chat, and cutting bytes by 27% (lookahead) gave only +4%. Produce a ranked, evidence-backed list of root causes and, for each, the fix it implies and its estimated tok/s gain.

## Non-goals / restrictions
- Research only: diagnostic env flags/log lines allowed in a separate worktree, default off, never merged without approval. No behaviour change, no memory change.
- Don't retest anything already in ~/.kaplumba/scratch/research/agy/tried-ledger.md unless a new hypothesis explains why it failed.
- One model process at a time; use `lockf -k /private/tmp/claude-501/kaplumba-disk.lock`; exit 75 = busy. Another agent is benchmarking on ~/.kaplumba/dev/wt-stack — never touch that worktree or its processes.
- Never use broad pkill.

## Questions to answer (each needs a number)
- Q1 Per decode step timeline: GPU busy vs GPU waiting on experts vs CPU overhead, ms per step (on stack config: packed + lookahead).
- Q2 Effective vs raw bandwidth gap: during waits, how many reads are in flight (queue depth), read sizes, per-read latency distribution (p50/p99), and SSD idle gaps.
- Q3 Lateness: what fraction of needed experts were requested early but arrived late, vs never requested (miss)? How much stall time does each cause?
- Q4 Waste: bytes read but cancelled/evicted unused; do speculative reads delay needed ones (head-of-line blocking)?
- Q5 Interference: page cache / file-cache pressure, unified-memory contention between SSD DMA and GPU, thermal throttling over a 1024-token run, reader-thread count/scheduling.
- Q6 Why defrag (2× raw) didn't help and why −27% bytes gave only +4%: reconcile with the timeline.

## Acceptance
- evidence/report.md: plain-language summary first (with ASCII timeline), then per-question numbers, method, and raw log paths.
- Each claimed cause verified by a test that would show otherwise if false (e.g. change queue depth, threads, priority, read size, and observe the predicted effect).
- Ranked fix list with estimated gain; ledger updated with killed hypotheses.

## Open questions
- None blocking; agent records any it hits.
