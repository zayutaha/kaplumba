# spec 98 — where do decode expert bytes really come from? (agy, measure + rank levers)

## Goal
Spec 97 proved (live, −21..−31%) that the OS page cache is the dominant L2: it holds most experts and serves many
arena misses. Our sims modelled it wrong. Before any more cache work, MEASURE the real split on the deployed config
and rank the levers that follow from it. Stack: stack-s93 (= agent/93-pen 40bd760), chat config from
~/.kaplumba/bin/splash-chat (ENGINE_ENV, --expert-memory 4540M), ~13.4 tok/s on the quick tg4 harness.

## Restrictions
Exact output; no footprint increase; no new hardware; no drafter retraining; no Python in engine code. Any engine
instrumentation behind a SPLASH_* flag, default off. Model runs ONLY via gpujob.py, short (quick harness, ≤ 2 turns ×
192 tokens), one at a time. No commits.

## Requirements
R1 Per decode cycle, split routed-expert lookups into: arena hit / arena miss served from page cache / arena miss
   from SSD — by bytes and by time waited. Use existing counters/traces if they exist (SPLASH_MOE_TRACE, expert
   census, read timings); else add a flag-gated measurement (e.g. mincore() on an mmap of the weight file before the
   read, or read latency classification: page-cache reads are ≪ SSD reads). State the method's error.
R2 Same split for prefetch/read-ahead bytes (useful vs wasted).
R3 Total page-cache size actually holding expert bytes during decode (GB), and how much free RAM there is.
R4 From the numbers, rank ≤ 5 levers (exact, no memory increase) by DERIVED tok/s gain with arithmetic on the
   ~190 ms cycle; mark which existing flags test each. Include "make the arena smaller and let the page cache do more"
   and "copy from page cache faster" style options if the numbers support them.
R5 Label MEASURED / DERIVED / GUESS. Report: out98/report.md.

## Acceptance
Coordinator picks the next spec from R4.
