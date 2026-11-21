#!/usr/bin/env python3
"""mkdispatch — write a keeper DISPATCH.md for one wave (spec 73, keeper mode).

tasks.jsonl lines: {"id": "...", "file": "assign/W0b.md", "section": "M1", "extra": "...", "mode": "read|math"}
Usage: mkdispatch.py --wave w1 --tasks work/w1-tasks.jsonl [--batch 8]
"""
import argparse, json, pathlib

SPEC = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--part", default="")
    a = ap.parse_args()
    out = SPEC / "work" / a.wave
    out.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
    lines = [
        f"# Dispatch {a.wave}{a.part} (spec 73, keeper mode) — {len(tasks)} tasks",
        "",
        "You are the hy4 KEEPER. You never do a task yourself. Rules:",
        f"1. Launch one `general` subagent per task with your task tool, at most {a.batch} running at a time. "
        "Start the next as soon as one finishes.",
        "2. Give each subagent EXACTLY its `brief` text (copy it verbatim). Nothing else.",
        "3. A task is done when its `out` file exists and has more than 200 bytes. If a subagent fails, errors, hits a "
        "usage/rate limit, or the file is missing or short: run `sleep 300` with bash, then relaunch it. "
        "After 3 failed tries mark it FAILED.",
        "0. SKIP any task whose `out` file already exists with more than 200 bytes (another keeper did it).",
        f"4. After every 10 completed tasks, and at the end, rewrite `{out}/DONE{a.part}.md` with one line per task: "
        "`<id> OK|FAILED|PENDING`. On the last line write `WAVE COMPLETE` once no task is PENDING.",
        "5. Do not read the reports, do not summarise them, and do not edit any file except DONE.md.",
        "",
        "| id | out | brief |",
        "|---|---|---|",
    ]
    for t in tasks:
        o = out / f"{t['id']}.md"
        mode = ("math mode: you may write and run scripts in "
                f"`{out}/{t['id']}/`") if t.get("mode") == "math" else "read mode: write no file except your report"
        brief = (f"You are hy4 helper `{t['id']}` for spec `{SPEC}`. First read `{SPEC}/WORKER-RULES.md` in full and "
                 f"obey it. Then complete assignment section `{t['section']}` of `{SPEC}/{t['file']}`. "
                 f"{t.get('extra', '')} You are in {mode}. Write your report to `{o}`, then reply `DONE {t['id']}`.")
        lines.append(f"| {t['id']} | {o} | {brief.replace('|', '/')} |")
    (out / f"DISPATCH{a.part}.md").write_text("\n".join(lines) + "\n")
    print(f"{out}/DISPATCH{a.part}.md: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
