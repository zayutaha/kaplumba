# 24 memory-overhead-audit — where does the 24 GB go, and what could become part-cache slots?
## Goal
Produce a measured memory map of the running system during decode, process by process and, inside the engine, by
category: dense/resident weights (per tensor group and quant type, from the GGUF header), expert cache arena,
expert staging/read buffers, KV + GDN state reserve (allocated vs used at 2k context), drafter weights, lookahead
rings, Metal/driver overhead, Python server RSS (import + tokenizer + request), OS wired/compressed, file cache.
Then list every item that could be shrunk or released without changing output, with GB and the hit-point gain via
spec 22's curve (0.0999 GB per slot/layer; +1 slot/layer ≈ +0.26 hit points).
## Restrictions
Research only; one model run (same prompt as other audits); no code changes beyond env-gated counters if needed;
engine untouched; never kill processes you did not start.
## Requirements
R1 Process table: RSS and phys_footprint (/usr/bin/time -l or footprint via `footprint`/vmmap summary) for
engine, Python server, anything else large; system totals (top PhysMem, vm.swapusage, compressor).
R2 Engine internal breakdown with sources (status endpoint, logs, vmmap regions, GGUF tensor sizes by quant).
R3 Dense-weight table: bytes per tensor group at current quant (q8_0/q6k/...) and projected bytes at q6_K/q5_K/q4_K.
R4 Opportunity list ranked by GB freed, with exactness impact (none / rounding-level / quality) and effort.
## Acceptance
report.md with the map, totals reconciling to ~24 GB within 1 GB, and the ranked list; committed.
