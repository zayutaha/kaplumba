# Spec: cxjob — one-shot launcher for coding-CLI workers

## Goal
Replace the "Haiku coordinator per Codex/Copilot/agy job" pattern with a small launcher script the coordinator runs
in the background. It starts the worker safely, waits, runs standard post-checks, and prints ONE short summary on
exit. Fewer status pings, fewer setup mistakes. Freebuff keeps its Haiku keeper (out of scope).

## Non-goals / restrictions
- Not for freebuff. Not a scheduler/queue (GPU serialisation stays in gpujob.py; do not modify gpujob.py or gpurunner.py).
- The launcher never commits, stages, pushes, or deletes user files. It never loads a model itself.
- No interim output to the coordinator: one summary at the end (the log file holds the detail).
- Tooling script only (lives next to gpujob.py); not engine code.

## Requirements
R1 `cxjob.py run --name N --worker codex|copilot|agy --dir D --task FILE [--expect PATH]... [--check "CMD"]...
   [--timeout SEC]` runs in the foreground until the worker exits (coordinator backgrounds it).
R2 Worker command lines, all with stdin from /dev/null:
   - codex: `codex exec -m gpt-6-luna --dangerously-bypass-approvals-and-sandbox -C D "<prompt>"`
   - agy: `agy --dangerously-skip-permissions -p "<prompt>"` run with cwd D
   - copilot: the non-interactive form found from `copilot --help` (allow-all-tools), cwd D; document it.
   - `--worker-cmd "..."` override (for tests / new CLIs); prompt passed via env CXJOB_PROMPT_FILE.
R3 Pre-flight refusals (exit 2, no worker started): D/WORKER-RULES.md missing; task file missing/empty; prompt
   contains the forbidden phrase (the word splash followed by a space and serve-native); D not a dir.
   The prompt sent = "Read WORKER-RULES.md first.\n\n" + task file contents (unless it already starts with that).
R4 Job dir ~/.kaplumba/jobs/<name>-<timestamp>/: prompt.txt, worker.log (stdout+stderr), meta.json (worker, dir,
   start/end, pid, exit code, git HEAD before/after), summary.md.
R5 Post-checks after exit:
   a. worker exit code; timeout → kill process group, status TIMEOUT.
   b. if D is a git worktree: files changed vs start (git status --porcelain), staged index changes (flag: workers
      must not stage), new commits since start (flag), untracked files list (short).
   c. gpujob jobs that started during the window (from ~/.kaplumba/gpujobs/runner.log lines `start`/`done rc=`):
      count, any rc≠0 listed with their log path.
   d. each --expect path exists and is non-empty.
   e. each --check command (run with bash -c in D, 10-min cap): pass/fail with last 5 output lines on fail.
   f. last 15 lines of worker.log.
R6 summary.md ≤ 60 lines, printed to stdout; last line exactly `STATUS: OK|WORKER_FAILED|TIMEOUT|CHECKS_FAILED|REFUSED`.
   Exit code 0 only for OK.
R7 `cxjob.py status` lists recent jobs (name, worker, running/exit, status line).

## Acceptance
Unit tests (no real Codex/GPU; use --worker-cmd stubs and a temp git repo + temp runner.log via env override
CXJOB_RUNNER_LOG, CXJOB_JOBS_DIR) covering every R3 refusal, OK path, worker failure, timeout kill (child really
dead), staged-change flag, new-commit flag, missing expect, failing check, gpujob rc≠0 detection. Each test proven by
sabotage (break the feature, see the test fail, restore; record in implementation_notes.md). One real smoke run with
codex on a trivial task in a scratch git repo (e.g. "create hello.txt containing hi"), plus --expect and a --check.

## Open questions
None.
