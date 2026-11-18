# Implementation notes

## T1 (run: args, pre-flight, worker launch, job dir, meta)
- Python is 3.9.6 (`/usr/bin/python3`): no `match`, no `X | None` annotations.
- Worker argv (verified with `copilot --help`, `codex exec --help`):
  - codex: `codex exec -m gpt-6-luna --dangerously-bypass-approvals-and-sandbox -C D <prompt>`
  - agy: `agy --dangerously-skip-permissions -p <prompt>`
  - copilot: `copilot -p <prompt> --allow-all-tools --no-ask-user --add-dir D`.
    `--no-ask-user` is added beyond the spec's literal form so the ask_user question form cannot block with stdin on /dev/null.
- Refusals still create a job dir with summary.md (`STATUS: REFUSED`) so the coordinator finds the reason in one place.
- Manual check (scratch dir /private/tmp/claude-501/cxjob-t1): OK-path prompt = preamble + task; missing task → REFUSED rc 2;
  forbidden phrase → REFUSED rc 2; `--worker-cmd 'exit 3'` → rc 1. Formal tests come in T3.
- Zsh prints a zoxide "configuration issue" banner on every shell call; it is noise, not a cxjob error.
