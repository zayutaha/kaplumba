Read WORKER-RULES.md first.

Complete task **T1** of /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/85-ssd-saturation/
(read spec.md, plan.md, tasks.md, implementation_notes.md there). T1 only: diagnosis, no speed fix.

Extras (not in the spec):
- Worktree: ~/.kaplumba/dev/wt-85-ssd. Build with `make BUILD=build-wt85 -j10`.
- Live runs: `run69.py` from /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/bench/
  with `--bin <worktree>/build-wt85/splash --expert-memory 4950M --scen tg4`, always via gpujob.py as WORKER-RULES says.
  Read run69.py's usage header before using it. Also baseline the deployed engine dir (~/.kaplumba/bin/stack/splash)
  as T0's note asks, trace off.
- Keep the trace cheap (preallocated ring buffer, one write at exit); report trace-on vs trace-off tok/s.
- Stop condition: out/t1/report.md exists with the cause ranking, the "perfect SSD use" tok/s ceiling (DERIVED),
  and fix proposals; the trace code compiles with -Werror and flag-off is untouched. Then stop. Do not implement fixes.
- Finish with a 10-line summary: top 3 causes with ms/token each, and the ceiling number.
