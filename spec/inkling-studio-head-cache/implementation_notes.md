# Implementation notes

- Prior live traces: `spec/inkling-prefix-reclaim-decision-trace/evidence/t3/lifecycle.jsonl` and `spec/inkling-prefix-shared-descendant-retention/evidence/t3/candidate-trace.jsonl`.
- Current packaged backend is restored and ready at build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` on port 9321; Studio gateway GET `/` returns 200 on port 18821. Model settings remain BF16 KV, 8 GiB expert cache, 17 GiB limit, 17,408 context.
- Exact live evidence and T3 cache failure are recorded in `spec/inkling-prefix-shared-descendant-retention/implementation_notes.md`; no cache candidate is deployed.
# T1 — source and saved-request audit (2026-11-29)

- Luna's read-only source audit is in `t1_audit_report.md`. It traced frontend head detection, engine page-aligned head/checkpoint planning, exact token/salt/image matching, capture reservation, and reclaim protection.
- The worker's isolated worktree lacked the saved Studio evidence; the coordinator checked the files in the main repo and amended the report. `request-bodies.json` has four requests with identical salt `inkling-studio-system-prefix-v1`; `rendered-token-arrays.json` pairwise integer-token LCPs are 2948, 2948, 2936, 2953, 2936, 2936. Common LCP: 2936. Thinking is false for requests 0–2 and true for request 3.
- The prior live trace reports the shared state boundary at 2912, consistent with flooring the 2936 exact common prefix to the engine's KV page size. This passes the identity precondition for investigating retention; it does not prove a candidate works.
- Source audit points to a likely reclaim conflict: `StateCache::resumePoint()` protects the newest ordinary state while the older shared head is an ordinary state eligible for reclaim. Treat this as a hypothesis until T2 fixture and live trace validate it.
- No product source changed; no model, server, build, or Studio request ran for T1. Evidence comparison used ordered prompt token IDs and request cache salts from the committed evidence directory.
