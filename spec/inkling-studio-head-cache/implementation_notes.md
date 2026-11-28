# Implementation notes

- Prior live traces: `spec/inkling-prefix-reclaim-decision-trace/evidence/t3/lifecycle.jsonl` and `spec/inkling-prefix-shared-descendant-retention/evidence/t3/candidate-trace.jsonl`.
- Current packaged backend is restored and ready at build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0` on port 9321; Studio gateway GET `/` returns 200 on port 18821. Model settings remain BF16 KV, 8 GiB expert cache, 17 GiB limit, 17,408 context.
- Exact live evidence and T3 cache failure are recorded in `spec/inkling-prefix-shared-descendant-retention/implementation_notes.md`; no cache candidate is deployed.
