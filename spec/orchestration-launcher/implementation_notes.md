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

## T2 (post-checks, summary.md + STATUS, status subcommand)
- Flags (staged-by-worker, new commits) are reported under the git section but do NOT change STATUS. Spec says "flag"; a
  coordinator reading only STATUS would miss them, so read the summary. Revisit if workers keep committing.
- git "changed since start" = symmetric difference of `git status --porcelain -uall` lines before/after. Limitation: a file
  already dirty at start whose status string does not change (e.g. ` M` -> ` M`) is not listed.
- gpujob window: runner.log has only HH:MM:SS (no date). `line_epoch` takes the most recent such time-of-day at or before the
  run end, so a run that spans midnight is handled only if it is under 24 h. Failed jobs list their log at
  `<dirname(runner.log)>/logs/<jobid>.log` (matches gpujob's naming in ~/.kaplumba/gpujobs/logs/).
- Timeout: SIGTERM to the process group, 10 s grace, then SIGKILL to the group (stragglers included), then reap.
  Verified manually: `sleep 100 & ...; sleep 100` with --timeout 2 -> STATUS TIMEOUT, background child dead.
- Summary cap: body truncated to 58 lines + STATUS line = 60 max (tested in T3).
- Manual check (scratch): --expect hi.txt OK; --check failing -> CHECKS_FAILED with check FAIL line; worker commit -> flag;
  gpujob rc=3 in window -> FAILED line with log path.
