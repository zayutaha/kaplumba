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

## T3 (tests + sabotage)
- Suite: `cd spec/ideas-25tps/bench_common && python3 -m unittest test_cxjob` -> 46 tests, all pass, ~8 s.
  Test file: spec/ideas-25tps/bench_common/test_cxjob.py. Workers are --worker-cmd stubs; no codex/copilot/agy/GPU.
- Sabotage method: copy bench_common to a scratch dir, apply ONE break to cxjob.py, run the suite there, record the failing
  tests. The real tree is never edited. Script: /private/tmp/claude-501/cxjob-sab/sabotage.py (scratch, not committed).

Sabotage results (failing tests named; "none" = gap):
| # | break | caught by |
|---|---|---|
| S1 | rules-file pre-flight off | test_refuses_missing_rules_file, test_refused_exit_code_2, test_refusal_leaves_summary_and_meta_in_job_dir, test_status_lists_recent_jobs |
| S2 | forbidden-phrase refusal off | test_refuses_forbidden_phrase, test_refuses_forbidden_phrase_in_other_case |
| S3 | empty-task refusal off | test_refuses_empty_task_file |
| S4 | missing-task refusal off | test_refuses_missing_task_file (error: missing file reaches open()) |
| S5 | D-not-dir refusal off | test_refuses_dir_not_a_directory |
| S6 | preamble doubled | test_preamble_not_doubled |
| S7 | timeout: leader-only SIGTERM alone | none (see note A) |
| S7b | timeout: group SIGKILL removed alone | none (see note A) |
| S7c | timeout: leader-only SIGTERM AND no group SIGKILL | test_timeout_kills_worker_and_child ("background child must be dead") |
| S8 | staged-change flag off | test_staged_change_is_flagged |
| S9 | new-commit flag off | test_new_commit_is_flagged |
| S10 | dirty-at-start counted as changed | test_pre_existing_dirty_file_not_reported_as_worker_change |
| S11 | empty --expect accepted | test_expect_empty_fails_checks |
| S12 | gpujob rc!=0 not listed | test_nonzero_gpujob_listed_with_log_path, test_gpujob_rc_failure_does_not_change_status |
| S13 | gpujob window ignored | test_gpujob_started_before_window_not_counted |
| S14 | summary cap removed | test_summary_capped_at_60_lines_with_status_last |
| S15 | failing check counted as pass | test_failing_check_fails_and_shows_tail, test_status_line_exact_and_exit_code_only_ok_is_zero, test_summary_capped_at_60_lines_with_status_last |
| S16 | worker-log tail returns head | test_worker_log_tail_is_last_15_lines, test_failing_check_fails_and_shows_tail, test_status_lists_recent_jobs |
| S17 | exit 0 for every status | test_worker_failure_is_worker_failed, test_timeout_kills_worker_and_child, test_expect_missing_fails_checks, test_worker_cannot_start_is_worker_failed, test_failing_check_fails_and_shows_tail, test_status_line_exact_and_exit_code_only_ok_is_zero |
| S18 | refusal returns 1 not 2 | test_refused_exit_code_2, test_refuses_* (7 tests) |
| S19 | status ignores live pid | test_status_shows_running_job |
| S20 | copilot --no-ask-user dropped | test_worker_argv_forms |
| S21 | codex bypass flag dropped | test_worker_argv_forms |
| S22 | worker failure ignored in status | test_worker_failure_is_worker_failed, test_status_line_exact_and_exit_code_only_ok_is_zero, test_worker_failure_takes_priority_over_failed_checks |
| S23 | --expect existence not enforced | test_expect_missing_fails_checks, test_expect_empty_fails_checks |

- Note A (S7 / S7b): the group kill is two steps (SIGTERM to group, SIGKILL to group). Removing either one alone is masked by
  the other, so no test can fail on them alone; only removing both (S7c) exposes it, and then the test fails with
  "background child must be dead". This is a redundancy, not a test gap in the sense that the behaviour is protected.
- Not sabotaged: the stdin=/dev/null setting for the worker (no test checks it), and the exact codex `-C` placement beyond
  the argv equality test.
- Known limitation kept on purpose: flags do not change STATUS (see T2 notes).

## T4 (real smoke run, codex)
- Scratch repo: /private/tmp/claude-501/cxjob-smoke (git, WORKER-RULES.md "Do not commit. Do only the task.", one commit `e22ab4e`).
  Task file: /private/tmp/claude-501/cxjob-smoke-task.md ("Create a file named hello.txt ... containing exactly the text: hi").
- Command (exact):
  `python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/cxjob.py run --name smoke --worker codex --dir /private/tmp/claude-501/cxjob-smoke --task /private/tmp/claude-501/cxjob-smoke-task.md --expect hello.txt --check 'test "$(cat hello.txt)" = hi' --timeout 900`
- Result: STATUS OK, rc 0, elapsed 12 s, codex exit 0, codex-cli 0.169.0, model gpt-6-luna, 4,798 tokens.
- Job dir: /Users/zayaantaha/.kaplumba/jobs/smoke-20261118-084606 (meta.json, prompt.txt, worker.log, summary.md, check-0.log).
- Summary as written to summary.md (28 lines):
```
cxjob smoke | worker=codex | dir=/private/tmp/claude-501/cxjob-smoke
job dir: /Users/zayaantaha/.kaplumba/jobs/smoke-20261118-084606
elapsed: 0m12s
worker: exit 0
git changed since start: 1
    ?? hello.txt
untracked: 1
    hello.txt
gpujob jobs started in window: 1 (running at end: 0)
expect OK: hello.txt
check PASS (rc=0): test "$(cat hello.txt)" = hi
worker log tail:
    | codex
    | I’ll read `WORKER-RULES.md` first, then create `hello.txt` with the exact requested contents.
    | exec
    | /bin/zsh -lc 'cat WORKER-RULES.md' in /private/tmp/claude-501/cxjob-smoke
    |  succeeded in 0ms:
    | Do not commit. Do only the task.
    | 
    | exec
    | /bin/zsh -lc 'printf hi > hello.txt' in /private/tmp/claude-501/cxjob-smoke
    |  succeeded in 0ms:
    | codex
    | Created [hello.txt](/private/tmp/claude-501/cxjob-smoke/hello.txt) containing exactly `hi`.
    | tokens used
    | 4,798
    | Created [hello.txt](/private/tmp/claude-501/cxjob-smoke/hello.txt) containing exactly `hi`.
STATUS: OK
```
- The "gpujob jobs started in window: 1" line came from another agent's runner job during the 12 s window. Informational only.
- Worker did not commit or stage: `git status` after the run shows only `?? hello.txt`, no new commit (confirmed in the scratch repo).
- Copilot was not smoke-run (spec asks for codex only); its argv was checked against `copilot --help`.
- Coordinator recipe: background the command above, then read summary.md (or the last line of the run's stdout). Exit 0 = OK,
  2 = REFUSED, 1 = any other status. `cxjob.py status` lists recent jobs.
- Unresolved for a later spec: interrupting cxjob itself (Ctrl-C / coordinator kill) does not kill the worker's process group.
  Status shows such jobs as `interrupted` only when the pid is gone.

## Coordinator change (after T4)
- A staged or committed change by the worker now makes STATUS `CHECKS_FAILED` (exit 1), not just a FLAG line, so a
  coordinator reading only STATUS can't miss it. Tests updated. Sabotage: dropping `git_broken` from the status
  decision → test_staged_change_is_flagged and test_new_commit_is_flagged both fail (`'STATUS: OK' != 'STATUS:
  CHECKS_FAILED'`); restored → 46/46 OK.
- Known gap: killing cxjob itself doesn't kill the worker's process group.
