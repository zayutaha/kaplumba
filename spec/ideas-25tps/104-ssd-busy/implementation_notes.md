# implementation notes — spec 104
## 2026-11-24 agy result (evidence/report.md) — REJECTED by coordinator check
agy: SSD busy 19.4%, 0.90 GB/s, 191 MB/cycle, verdict ROOM, "20 tok/s fully achievable".
Why rejected:
- The traced run ran at 9.28 tok/s vs 13.23 untraced (trace distortion +90 ms/cycle).
- Its own iostat: p50 2.38 / p90 3.12 GB/s vs the app-level 0.64 GB/s. The app trace undercounts physical reads; the mincore classification and/or the 500k-read buffer cap are the suspects.
- Duplicate cycle records (same start/end ns, different turn ids) in trace.jsonl.
## Coordinator clean check (no trace; s101 BASE, 3x400 tok; tg/s 13.35/12.43/14.34)
`iostat -d -w 1 disk0` during decode (evidence/clean-run.iostat; header-repeat rows read as 0, ignore):
- steady decode disk throughput is 2.9-3.9 GB/s, typically ~3.4 GB/s;
- at 13.4 tok/s that is ~254 MB/token, ~700 MB/cycle (matches spec 98's 637 MB).
- Spec 85's measured peak is 4.48-4.78 GB/s, so the SSD runs at ~71-76% of peak on 1-s averages.
DERIVED ceiling if the SSD were saturated at the same bytes/token: 13.4 x 4.6/3.4 ~= 18 tok/s (range 17.6-18.8).
Verdict: in between and close to SATURATED. 20 tok/s is not reachable without cutting bytes per token; ~+25-35% is the theoretical gap-closing room.
