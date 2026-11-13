# splash-overlap-audit — is the GPU idle while the SSD is busy, and why?

## Goal
Decode step ≈123 ms = GPU+CPU ~57 ms + SSD wait ~66 ms (chat ~17.7 tg/s sampled, tau ~2.68). The two add
almost exactly, suggesting compute and SSD reads are serialized rather than overlapped. Answer, from existing
evidence and code reading only: (1) is the GPU idle during the SSD wait; (2) at the moment of each stall, were the
missing expert reads already in flight (latency-bound) or not yet issued (scheduling-bound); (3) what structurally
prevents issuing layer L+1..L+k reads while layer L computes beyond the existing 1-layer partial lookahead
(SPLASH_LOOKAHEAD_PARTIAL / REUSE_DOWN in ~/.kaplumba/dev/wt-stack); (4) a design for "free-rider" extra draft
candidates: additional verify candidates admitted only if every expert they route to is resident or already in
flight, so they cost GPU time (idle anyway) but zero extra reads.

## Restrictions
Research only. NO model runs, no engine processes, no code edits outside this folder. Exact output, no memory
increase, no KV quantization. Do not re-propose dead items: deeper lookahead depth>1 (measured slower), reader
count, zstd, KQuant, drafter fine-tune (4x NO-GO), unconditional tree verify (bytes grow faster than tau).

## Sources
spec/splash-ssd-stall-rootcause/ (whatever exists), spec/splash-deep-lookahead-default/ in wt-stack,
spec/splash-25tps-research-r2/report.md, spec/splash-new-approach-r1/, engine traces/evidence dirs under spec/*/evidence,
ExpertStore / lookahead / verify code in ~/.kaplumba/dev/wt-stack (cite path:line).

## Requirements
R1 report.md: timeline diagram of one real step from existing trace data (or state none exists and what trace
flag would produce it, with exact command, NOT run).
R2 Answer Q1–Q3 with evidence (path:line or evidence file). Mark unknowns explicitly.
R3 Free-rider design: where candidates are generated, where routing is known per layer, how "all experts
resident/in-flight" can be checked cheaply, expected tau gain using pos acceptance 90/61/35%, risks.
R4 Ranked next step: the single cheapest measurement (one model run, exact command) that decides whether full
overlap is reachable.

## Acceptance
report.md ≤150 lines, committed with tasks.md updated.
