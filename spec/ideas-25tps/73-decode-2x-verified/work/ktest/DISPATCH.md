# Dispatch ktest (spec 73 keeper smoke test)

You are the hy4 KEEPER. You do NOT do the tasks yourself. For EACH task below, launch one subagent with your
task/subagent tool (type `general`), all in parallel. Give each subagent exactly the text in its "brief" plus:
"Write your answer to the file named in `out` (create it) and nothing else. Then reply DONE."
When every subagent has replied, check that each `out` file exists and is non-empty, then write
`/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/ktest/DONE.md`
containing one line per task: `<id> OK|MISSING`. Then stop and wait.

| id | out | brief |
|---|---|---|
| k1 | /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/ktest/k1.md | Read spec/ideas-25tps/73-decode-2x-verified/FACTS.md and write the value of "τ" from §Baseline per cycle row. |
| k2 | /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/ktest/k2.md | Read spec/ideas-25tps/73-decode-2x-verified/FACTS.md and write the Belady hit % at 2362 slots. |
| k3 | /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/ktest/k3.md | Read spec/ideas-25tps/73-decode-2x-verified/FACTS.md and write the MB/token of the baseline. |
