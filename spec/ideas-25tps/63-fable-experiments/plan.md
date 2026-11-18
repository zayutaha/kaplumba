# Plan
Three independent Haiku-coordinated Codex jobs, disjoint dirs: E1 worktree wt-63a (agent/fable-63a from agent/load-62), E2 worktree wt-63b (from wt-800-p3a 5d37493, CPU split code), E3 scratch dir ~/.kaplumba/scratch/research/e3-sparse (standalone). GPU runs serialised by gpujob. Coordinator merges task status and writes summary-for-fable.md.
