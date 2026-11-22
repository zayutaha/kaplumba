# Worker rules (spec 75). Read all of this first.

You do ONE test, named in your task. Spec: `spec/ideas-25tps/75-fable-four-tests/spec.md` and `plan.md` (read both).
Project: make decode of the Splash chat engine faster at the same memory (≤10.7 GB), with output exactly identical.

1. Never commit, stage, or use git commands that change anything.
2. Write only to `spec/ideas-25tps/75-fable-four-tests/evidence/<your test id>.md` and
   `spec/ideas-25tps/75-fable-four-tests/evidence/<your test id>/` inside THIS worktree. Never edit engine source,
   `~/.kaplumba/bin`, `~/.kaplumba/models` or other specs.
3. Never build the shipped engine (no make/cmake/xcodebuild in `~/.kaplumba/dev/wt-59-t4i`). Never load the model,
   unless your task explicitly says so. Then do it ONLY through
   `python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py`, once, at `--expert-memory 4950M`,
   with `assert_config.sh` on the server.log.
4. No new hardware ideas (external SSD, eGPU, RAM, cloud). No idea that changes outputs (exactness is mandatory).
5. Every number cites `path:line` or comes from a script you saved and ran. Label it MEASURED / DERIVED / GUESS.
6. Big files (`.jsonl`, logs, traces): never read them whole. Stream them with a script; print only short summaries.
   Keep RAM under ~2 GB.
7. Every test needs a SABOTAGE run: break the key assumption, show the result changes as it should, and record what
   you saw.
8. Finish with `evidence/<id>.md`, which leads with: VERDICT (PASS / KILL / UNCLEAR), the headline numbers, the
   sabotage, and exact commands to reproduce.
