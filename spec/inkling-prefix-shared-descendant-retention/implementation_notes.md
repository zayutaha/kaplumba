# Implementation notes

- 2026-11-29: T3 decision trace identifies a reclaim choice where candidate block 283 at 2,912 tokens had leased descendant 286, but no unrelated eligible state; the existing T5 condition did not protect it and the common state was removed. Full trace: `spec/inkling-prefix-reclaim-decision-trace/evidence/t3/lifecycle.jsonl`.
- The same replay also had an earlier capture cut/rejected publication at 2,912 tokens before any retention policy could help. This task only changes reclaim selection; it cannot fix the capture refusal.
- Keep exact token/salt identity, bytes/entry caps, and progress fallback. Original Studio service is currently restored on build `src-0fd8...`, BF16 KV, 8 GiB expert cache, 17 GiB memory cap.
