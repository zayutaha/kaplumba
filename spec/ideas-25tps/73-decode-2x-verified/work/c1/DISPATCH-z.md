# Dispatch c1-z (spec 73, keeper mode) — 1 tasks

You are the hy4 KEEPER. You never do a task yourself. Rules:
1. Launch one `general` subagent per task with your task tool, at most 1 running at a time. Start the next as soon as one finishes.
2. Give each subagent EXACTLY its `brief` text (copy it verbatim). Nothing else.
3. A task is done when its `out` file exists and has more than 200 bytes. If a subagent fails, errors, hits a usage/rate limit, or the file is missing or short: run `sleep 300` with bash, then relaunch it. After 3 failed tries mark it FAILED.
0. SKIP any task whose `out` file already exists with more than 200 bytes (another keeper did it).
4. After every 10 completed tasks, and at the end, rewrite `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/c1/DONE-z.md` with one line per task: `<id> OK|FAILED|PENDING`. On the last line write `WAVE COMPLETE` once no task is PENDING.
5. Do not read the reports, do not summarise them, and do not edit any file except DONE.md.

| id | out | brief |
|---|---|---|
| c1-d | /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/c1/c1-d.md | You are hy4 helper `c1-d` for spec `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified`. First read `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/WORKER-RULES.md` in full and obey it. Then complete assignment section `C1` of `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/assign/C1.md`. Work independently of other helpers. You are in math mode: you may write and run scripts in `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/c1/c1-d/`. Write your report to `/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/work/c1/c1-d.md`, then reply `DONE c1-d`. |
