# Implementation notes

- 2026-11-29: The previous bounded reclaim preference passed a synthetic cache fixture but produced the same live cache counters as baseline. This follow-up checks whether the policy applied to the real branch topology before any further cache change is considered.
- Current service stays on original build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV, 8 GiB expert cap, 17 GiB memory ceiling. T1 is read-only.
- Luna T1 report: neither the T2 complete replay nor T6 aggregate counters include the in-use bits/candidate set needed to decide whether `protectsLeasedPrefix` fired. T5's fixture includes an unrelated eligible state by construction; the recorded live ancestry alone is insufficient. No replacement policy is justified. The minimum useful next diagnostic is one bounded reclaim-decision record with candidates, chain lengths, lease flags, descendant relation, and preference-vs-fallback result.
