# 25-ple-read-path: how decode reads PLE and n-gram rows

## Goal
Find out, from engine source and the spec-20 trace, how decode fetches the per-layer-embedding (PLE) rows
and n-gram rows for a draft block's tokens, and whether those reads sit on the decode critical path.
Research only. No model runs, no edits to engine code.

## Non-goals / restrictions
- No model loads, no benchmarks, no edits outside this folder (`~/.kaplumba/dev/wt-stack` is read only).
- No fix is implemented here; fixes are only proposed.

## Requirements
1. On-disk layout of the PLE table (per token contiguous, or per row/head) and bytes per token.
2. Number of read syscalls per token per cycle.
3. When reads are issued (draft time, before layer 0, or lazily per layer) and whether they are critical path.
4. Policy of the 24 MiB `--ple-memory` cache and hit rate if logged.
5. Whether PLE reads share the expert reader queue.
6. Estimate of ms per cycle from the spec-20 trace, if identifiable.
7. Proposed fix, if any.

## Acceptance criteria
- Each requirement has a cited `path:line` in `report.md`.
- Estimate is labelled as measured, inferred, or unknown.

## Open questions
- Draft block size K during the spec-20 run is not in the trace; per-cycle read counts depend on it.
- Hit rate of the PLE row cache is not in the spec-20 trace (only `/status` reports it).
- Per-read latency of 90-byte PLE row reads is not measured anywhere in the evidence.
