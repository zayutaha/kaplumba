# Spec 59 implementation notes

- Baseline (spec 58 t20b ABAB REF): ~40-token follow-up with ~500 cached tokens: TTFT 2.0-2.3 s.
- Worker: freebuff (DeepSeek) driven by a Haiku keeper in tmux session `fb`, worktree `~/.kaplumba/dev/wt-59-fb`.
