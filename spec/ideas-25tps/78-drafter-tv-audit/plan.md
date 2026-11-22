# Plan — spec 78
- Worker: opencode hy4-flash (`--standalone --auto`) in worktree ~/.kaplumba/dev/wt-78. Writes only to $D/bench and $D/evidence. The coordinator verifies, copies and commits.
- R1–R5 → T1; coordinator check → T2.
- Risk: the draft_reference format is undocumented → use the 68 tools as the parser reference.
