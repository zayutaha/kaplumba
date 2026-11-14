# 26 Haiku idea sweep (research only)
## Goal
Find exact (bit-exact output), zero-memory-increase, no-quantization ideas that raise sampled tg/s from 17.7 toward 25, from angles NOT given to the agy runs (r40: verify shape, expert bytes, cache admission, drafter inference, wildcard hw).
## Restrictions
No model runs, no builds, no benchmarks, no repo edits besides your own output file. Drafter training is running. Respect the dead list in ~/.kaplumba/scratch/research/agy/brief-ssd-bytes.md and spec/ideas-25tps/README.md.
## Requirements
R1 Each agent owns one angle (see plan.md) and writes spec/ideas-25tps/26-haiku-idea-sweep/out/<angle>.md, <=100 lines.
R2 3-5 ideas, each with: mechanism, evidence from real code (path:line) or existing traces/evidence files, tg/s estimate with arithmetic from the 100 ms cycle (SSD 50, GPU 38, host 7.5, signal 3.5, encode 1.3), why not dead, cheapest offline test.
R3 Any claim about the code must be verified by reading it.
## Acceptance
Output files exist with cited, checked paths.
## Open questions
none
