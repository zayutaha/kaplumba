# Implementation notes

- 2026-11-29: The previous bounded reclaim preference passed a synthetic cache fixture but produced the same live cache counters as baseline. This follow-up checks whether the policy applied to the real branch topology before any further cache change is considered.
- Current service stays on original build `src-0fd8c23ce45286249feff235b54ac706213a2529db67daf572a21f3290240cf0`, BF16 KV, 8 GiB expert cap, 17 GiB memory ceiling. T1 is read-only.
