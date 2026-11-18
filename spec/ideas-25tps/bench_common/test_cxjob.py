"""Tests for cxjob.py. No real Codex/Copilot/agy and no GPU: workers are
--worker-cmd stubs, the runner log and job dir are temp paths.

run: python3 -m unittest -v test_cxjob   (from this directory)
"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cxjob  # noqa: E402

STATUS_RE = re.compile(r"^STATUS: (OK|WORKER_FAILED|TIMEOUT|CHECKS_FAILED|REFUSED)$")


def now_hms(offset_sec=0):
    return time.strftime("%H:%M:%S", time.localtime(time.time() + offset_sec))


class CxjobTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cxjob-test-")
        self.saved = (cxjob.JOBS_DIR, cxjob.RUNNER_LOG, cxjob.GPU_LOGS, cxjob.worker_argv)
        cxjob.JOBS_DIR = os.path.join(self.tmp, "jobs")
        cxjob.RUNNER_LOG = os.path.join(self.tmp, "gpujobs", "runner.log")
        cxjob.GPU_LOGS = os.path.join(self.tmp, "gpujobs", "logs")
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(self.repo)
        self.git(self.repo, "init", "-q")
        self.git(self.repo, "config", "user.email", "t@t")
        self.git(self.repo, "config", "user.name", "t")
        self.write(self.repo, "WORKER-RULES.md", "Do not commit. Do only the task.\n")
        self.git(self.repo, "add", "WORKER-RULES.md")
        self.git(self.repo, "commit", "-q", "-m", "rules")
        self.task = self.write(self.tmp, "task.md", "create hello.txt containing hi\n")

    def tearDown(self):
        cxjob.JOBS_DIR, cxjob.RUNNER_LOG, cxjob.GPU_LOGS, cxjob.worker_argv = self.saved
        shutil.rmtree(self.tmp, ignore_errors=True)

    # helpers
    def git(self, cwd, *args):
        return subprocess.run(["git", "-C", cwd] + list(args), check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True).stdout

    def write(self, d, name, text):
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    def cli(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cxjob.main(list(argv))
        return rc, buf.getvalue()

    def run_job(self, name="j", worker="agy", d=None, task=None, *extra):
        argv = ["run", "--name", name, "--worker", worker,
                "--dir", d or self.repo, "--task", task or self.task] + list(extra)
        return self.cli(*argv)

    def job_dirs(self):
        return sorted(os.path.join(cxjob.JOBS_DIR, d) for d in os.listdir(cxjob.JOBS_DIR))

    def last_job(self):
        return self.job_dirs()[-1]

    def status_line(self, out):
        return out.splitlines()[-1]

    def write_runner_log(self, lines):
        os.makedirs(os.path.dirname(cxjob.RUNNER_LOG), exist_ok=True)
        with open(cxjob.RUNNER_LOG, "w") as f:
            f.write("".join(l + "\n" for l in lines))


class RefusalTests(CxjobTestCase):
    def assertRefused(self, rc, out, marker):
        self.assertEqual(rc, 2)
        self.assertEqual(self.status_line(out), "STATUS: REFUSED")
        self.assertFalse(os.path.exists(marker), "worker must not start on refusal")

    def test_refuses_missing_rules_file(self):
        os.remove(os.path.join(self.repo, "WORKER-RULES.md"))
        marker = os.path.join(self.repo, "started")
        rc, out = self.run_job("r1", "agy", None, None, "--worker-cmd", "touch started")
        self.assertRefused(rc, out, marker)
        self.assertIn("WORKER-RULES.md missing", out)

    def test_refuses_missing_task_file(self):
        marker = os.path.join(self.repo, "started")
        rc, out = self.run_job("r2", "agy", None, os.path.join(self.tmp, "nope.md"),
                               "--worker-cmd", "touch started")
        self.assertRefused(rc, out, marker)
        self.assertIn("task file missing", out)

    def test_refuses_empty_task_file(self):
        empty = self.write(self.tmp, "empty.md", "   \n\n")
        marker = os.path.join(self.repo, "started")
        rc, out = self.run_job("r3", "agy", None, empty, "--worker-cmd", "touch started")
        self.assertRefused(rc, out, marker)
        self.assertIn("task file is empty", out)

    def test_refuses_forbidden_phrase(self):
        bad = self.write(self.tmp, "bad.md", "run splash serve-native now\n")
        marker = os.path.join(self.repo, "started")
        rc, out = self.run_job("r4", "agy", None, bad, "--worker-cmd", "touch started")
        self.assertRefused(rc, out, marker)
        self.assertIn("forbidden phrase", out)

    def test_refuses_forbidden_phrase_in_other_case(self):
        bad = self.write(self.tmp, "bad2.md", "Splash Serve-Native please\n")
        marker = os.path.join(self.repo, "started")
        rc, out = self.run_job("r4b", "agy", None, bad, "--worker-cmd", "touch started")
        self.assertRefused(rc, out, marker)

    def test_forbidden_phrase_without_exact_spacing_is_allowed(self):
        ok = self.write(self.tmp, "ok.md", "splash  serve-native is fine here\n")
        rc, out = self.run_job("r4c", "agy", None, ok, "--worker-cmd", "true")
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_refuses_dir_not_a_directory(self):
        marker = os.path.join(self.repo, "started")
        notdir = self.write(self.tmp, "afile", "x")
        rc, out = self.run_job("r5", "agy", notdir, None, "--worker-cmd", "touch started")
        self.assertEqual(rc, 2)
        self.assertEqual(self.status_line(out), "STATUS: REFUSED")
        self.assertIn("not a directory", out)
        self.assertFalse(os.path.exists(marker))

    def test_refusal_leaves_summary_and_meta_in_job_dir(self):
        os.remove(os.path.join(self.repo, "WORKER-RULES.md"))
        self.run_job("r6", "agy", None, None, "--worker-cmd", "true")
        d = self.last_job()
        with open(os.path.join(d, "summary.md")) as f:
            self.assertEqual(f.read().splitlines()[-1], "STATUS: REFUSED")
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["exit_code"], 2)
        self.assertEqual(meta["status"], "REFUSED")
        self.assertIsNotNone(meta["end"])
        self.assertFalse(os.path.exists(os.path.join(d, "worker.log")))


class PromptTests(CxjobTestCase):
    def test_preamble_added_to_task(self):
        rc, out = self.run_job("p1", "agy", None, None, "--worker-cmd", "true")
        with open(os.path.join(self.last_job(), "prompt.txt")) as f:
            self.assertEqual(f.read(), cxjob.PREAMBLE + "create hello.txt containing hi\n")

    def test_preamble_not_doubled(self):
        already = self.write(self.tmp, "already.md", cxjob.PREAMBLE + "do x\n")
        self.run_job("p2", "agy", None, already, "--worker-cmd", "true")
        with open(os.path.join(self.last_job(), "prompt.txt")) as f:
            self.assertEqual(f.read(), cxjob.PREAMBLE + "do x\n")

    def test_worker_sees_prompt_file_env(self):
        rc, out = self.run_job("p3", "agy", None, None,
                               "--worker-cmd", 'cat "$CXJOB_PROMPT_FILE" > seen.txt')
        self.assertEqual(self.status_line(out), "STATUS: OK")
        with open(os.path.join(self.repo, "seen.txt")) as f:
            self.assertEqual(f.read(), cxjob.PREAMBLE + "create hello.txt containing hi\n")

    def test_worker_argv_forms(self):
        p = "PROMPT"
        self.assertEqual(cxjob.worker_argv("codex", "/d", p, None),
                         ["codex", "exec", "-m", "gpt-6-luna",
                          "--dangerously-bypass-approvals-and-sandbox",
                          "-C", "/d", p])
        self.assertEqual(cxjob.worker_argv("agy", "/d", p, None),
                         ["agy", "--dangerously-skip-permissions", "-p", p])
        self.assertEqual(cxjob.worker_argv("copilot", "/d", p, None),
                         ["copilot", "-p", p, "--allow-all-tools",
                          "--no-ask-user", "--add-dir", "/d",
                          "--add-dir", os.path.dirname(os.path.abspath(cxjob.__file__)),
                          "--add-dir", os.path.expanduser("~/.kaplumba")])
        self.assertEqual(cxjob.worker_argv("codex", "/d", p, "echo hi"),
                         ["bash", "-c", "echo hi"])


class RunTests(CxjobTestCase):
    def test_ok_path_files_and_exit_code(self):
        rc, out = self.run_job("ok", "agy", None, None,
                               "--worker-cmd", "echo hi > hello.txt")
        self.assertEqual(rc, 0)
        self.assertEqual(self.status_line(out), "STATUS: OK")
        with open(os.path.join(self.repo, "hello.txt")) as f:
            self.assertEqual(f.read(), "hi\n")
        d = self.last_job()
        for name in ("prompt.txt", "worker.log", "meta.json", "summary.md"):
            self.assertTrue(os.path.isfile(os.path.join(d, name)), name)
        with open(os.path.join(d, "meta.json")) as f:
            meta = json.load(f)
        self.assertEqual(meta["exit_code"], 0)
        self.assertEqual(meta["status"], "OK")
        self.assertEqual(meta["worker"], "agy")
        self.assertFalse(meta["timed_out"])
        self.assertIsNotNone(meta["end"])

    def test_job_dir_name_has_name_and_timestamp(self):
        self.run_job("my job/x", "agy", None, None, "--worker-cmd", "true")
        base = os.path.basename(self.last_job())
        self.assertRegex(base, r"^my_job_x-\d{8}-\d{6}$")

    def test_worker_failure_is_worker_failed(self):
        rc, out = self.run_job("wf", "agy", None, None, "--worker-cmd", "exit 3")
        self.assertEqual(rc, 1)
        self.assertEqual(self.status_line(out), "STATUS: WORKER_FAILED")
        self.assertIn("worker: exit 3", out)

    def test_worker_cannot_start_is_worker_failed(self):
        cxjob.worker_argv = lambda *a: ["/no/such/cxjob-binary"]
        rc, out = self.run_job("nostart", "agy", None, None)
        self.assertEqual(rc, 1)
        self.assertEqual(self.status_line(out), "STATUS: WORKER_FAILED")
        self.assertIn("could not start worker", out)

    def test_timeout_kills_worker_and_child(self):
        child_pid_file = os.path.join(self.repo, "child.pid")
        cmd = "sleep 300 & echo $! > child.pid; sleep 300"
        t0 = time.time()
        rc, out = self.run_job("to", "agy", None, None, "--timeout", "2",
                               "--worker-cmd", cmd)
        self.assertLess(time.time() - t0, 60)
        self.assertEqual(rc, 1)
        self.assertEqual(self.status_line(out), "STATUS: TIMEOUT")
        with open(child_pid_file) as f:
            child = int(f.read().strip())
        deadline = time.time() + 10
        while time.time() < deadline:
            if not cxjob.pid_alive(child):
                break
            time.sleep(0.1)
        self.assertFalse(cxjob.pid_alive(child), "background child must be dead")
        with open(os.path.join(self.last_job(), "meta.json")) as f:
            self.assertTrue(json.load(f)["timed_out"])

    def test_worker_pid_recorded_in_meta(self):
        self.run_job("pid", "agy", None, None, "--worker-cmd", "true")
        with open(os.path.join(self.last_job(), "meta.json")) as f:
            self.assertIsInstance(json.load(f)["pid"], int)

    def test_worker_log_tail_is_last_15_lines(self):
        cmd = "for i in $(seq 1 30); do echo line$i; done"
        rc, out = self.run_job("tail", "agy", None, None, "--worker-cmd", cmd)
        self.assertIn("    | line30", out)
        self.assertIn("    | line16", out)
        self.assertNotIn("    | line15", out)


class PostCheckTests(CxjobTestCase):
    def test_changed_file_listed(self):
        rc, out = self.run_job("chg", "agy", None, None,
                               "--worker-cmd", "echo hi > new.txt")
        self.assertIn("git changed since start: 1", out)
        self.assertIn("?? new.txt", out)

    def test_staged_change_is_flagged(self):
        rc, out = self.run_job("stg", "agy", None, None,
                               "--worker-cmd", "echo x > s.txt && git add s.txt")
        self.assertIn("FLAG staged by worker", out)
        self.assertIn("s.txt", out)
        # Staging breaks the worker rules: the job fails.
        self.assertEqual(self.status_line(out), "STATUS: CHECKS_FAILED")
        self.assertEqual(rc, 1)

    def test_new_commit_is_flagged(self):
        rc, out = self.run_job("cmt", "agy", None, None,
                               "--worker-cmd", "echo x > c.txt && git add c.txt && git commit -qm c")
        self.assertIn("FLAG new commits since start", out)
        self.assertEqual(self.status_line(out), "STATUS: CHECKS_FAILED")
        self.assertEqual(rc, 1)

    def test_no_flags_when_worker_only_writes(self):
        rc, out = self.run_job("clean", "agy", None, None,
                               "--worker-cmd", "echo x > w.txt")
        self.assertNotIn("FLAG", out)

    def test_pre_existing_dirty_file_not_reported_as_worker_change(self):
        self.write(self.repo, "old.txt", "already here\n")
        rc, out = self.run_job("pre", "agy", None, None, "--worker-cmd", "true")
        self.assertIn("git changed since start: 0", out)

    def test_not_a_git_worktree_skips_git_checks(self):
        plain = os.path.join(self.tmp, "plain")
        os.makedirs(plain)
        self.write(plain, "WORKER-RULES.md", "rules\n")
        rc, out = self.run_job("plain", "agy", plain, None, "--worker-cmd", "true")
        self.assertIn("not a git worktree", out)
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_expect_missing_fails_checks(self):
        rc, out = self.run_job("exm", "agy", None, None, "--worker-cmd", "true",
                               "--expect", "nothere.txt")
        self.assertEqual(rc, 1)
        self.assertIn("expect MISSING: nothere.txt", out)
        self.assertEqual(self.status_line(out), "STATUS: CHECKS_FAILED")

    def test_expect_empty_fails_checks(self):
        open(os.path.join(self.repo, "empty.txt"), "w").close()
        rc, out = self.run_job("exe", "agy", None, None, "--worker-cmd", "true",
                               "--expect", "empty.txt")
        self.assertIn("expect EMPTY: empty.txt", out)
        self.assertEqual(self.status_line(out), "STATUS: CHECKS_FAILED")

    def test_expect_present_nonempty_passes(self):
        rc, out = self.run_job("exo", "agy", None, None,
                               "--worker-cmd", "echo hi > ok.txt",
                               "--expect", "ok.txt")
        self.assertIn("expect OK: ok.txt", out)
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_expect_directory_must_be_nonempty(self):
        os.makedirs(os.path.join(self.repo, "outdir"))
        rc, out = self.run_job("exd", "agy", None, None, "--worker-cmd", "true",
                               "--expect", "outdir")
        self.assertIn("expect EMPTY: outdir", out)

    def test_failing_check_fails_and_shows_tail(self):
        cmd = "for i in 1 2 3 4 5 6 7; do echo out$i; done; exit 4"
        rc, out = self.run_job("chk", "agy", None, None, "--worker-cmd", "true",
                               "--check", cmd)
        self.assertEqual(rc, 1)
        self.assertIn("check FAIL (rc=4)", out)
        self.assertIn("    | out7", out)
        self.assertIn("    | out3", out)
        self.assertNotIn("    | out2", out)
        self.assertEqual(self.status_line(out), "STATUS: CHECKS_FAILED")

    def test_passing_check_passes(self):
        rc, out = self.run_job("chp", "agy", None, None, "--worker-cmd", "true",
                               "--check", "true")
        self.assertIn("check PASS (rc=0)", out)
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_check_runs_in_workdir(self):
        rc, out = self.run_job("chd", "agy", None, None, "--worker-cmd", "echo a > a.txt",
                               "--check", "test -f a.txt")
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_check_output_saved_to_log(self):
        self.run_job("chl", "agy", None, None, "--worker-cmd", "true",
                     "--check", "echo saved-output")
        with open(os.path.join(self.last_job(), "check-0.log")) as f:
            self.assertIn("saved-output", f.read())

    def test_worker_failure_takes_priority_over_failed_checks(self):
        rc, out = self.run_job("prio", "agy", None, None, "--worker-cmd", "exit 1",
                               "--check", "false")
        self.assertEqual(self.status_line(out), "STATUS: WORKER_FAILED")


class GpuJobWindowTests(CxjobTestCase):
    def test_nonzero_gpujob_listed_with_log_path(self):
        self.write_runner_log([
            "%s 1794970000000-1-ok: start ['a']" % now_hms(),
            "%s 1794970000000-1-ok: done rc=0" % now_hms(),
            "%s 1794970000001-2-bad: start ['b']" % now_hms(),
            "%s 1794970000001-2-bad: done rc=3" % now_hms(),
        ])
        rc, out = self.run_job("gp", "agy", None, None, "--worker-cmd", "true")
        self.assertIn("gpujob jobs started in window: 2", out)
        self.assertIn("FAILED rc=3 1794970000001-2-bad", out)
        self.assertIn(os.path.join(cxjob.GPU_LOGS, "1794970000001-2-bad.log"), out)
        self.assertNotIn("FAILED rc=0 1794970000000-1-ok", out)
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_gpujob_started_before_window_not_counted(self):
        self.write_runner_log([
            "%s 1794970000002-3-old: start ['c']" % now_hms(-7200),
            "%s 1794970000002-3-old: done rc=5" % now_hms(-7200),
        ])
        rc, out = self.run_job("gpo", "agy", None, None, "--worker-cmd", "true")
        self.assertIn("gpujob jobs started in window: 0", out)
        self.assertNotIn("FAILED", out)

    def test_gpujob_still_running_counted(self):
        self.write_runner_log(["%s 1794970000003-4-run: start ['d']" % now_hms()])
        rc, out = self.run_job("gpr", "agy", None, None, "--worker-cmd", "true")
        self.assertIn("gpujob jobs started in window: 1 (running at end: 1)", out)

    def test_missing_runner_log_is_zero_jobs(self):
        rc, out = self.run_job("gpn", "agy", None, None, "--worker-cmd", "true")
        self.assertIn("gpujob jobs started in window: 0", out)
        self.assertEqual(self.status_line(out), "STATUS: OK")

    def test_gpujob_rc_failure_does_not_change_status(self):
        # Informational: gpujob failures are listed; STATUS follows worker and checks.
        self.write_runner_log([
            "%s 1794970000004-5-x: start ['e']" % now_hms(),
            "%s 1794970000004-5-x: done rc=1" % now_hms(),
        ])
        rc, out = self.run_job("gps", "agy", None, None, "--worker-cmd", "true")
        self.assertIn("FAILED rc=1 1794970000004-5-x", out)
        self.assertEqual(self.status_line(out), "STATUS: OK")


class SummaryTests(CxjobTestCase):
    def test_summary_capped_at_60_lines_with_status_last(self):
        checks = []
        for i in range(30):
            checks += ["--check", "for j in 1 2 3 4 5; do echo c%d-$j; done; exit 1" % i]
        rc, out = self.run_job("cap", "agy", None, None, "--worker-cmd", "true", *checks)
        lines = out.splitlines()
        self.assertLessEqual(len(lines), 60)
        self.assertRegex(lines[-1], STATUS_RE)
        self.assertIn("more lines truncated", out)

    def test_status_line_exact_and_exit_code_only_ok_is_zero(self):
        cases = [
            (("ok", "--worker-cmd", "true"), 0, "OK"),
            (("wf", "--worker-cmd", "exit 2"), 1, "WORKER_FAILED"),
            (("ck", "--worker-cmd", "true", "--check", "false"), 1, "CHECKS_FAILED"),
            (("to", "--worker-cmd", "sleep 100", "--timeout", "1"), 1, "TIMEOUT"),
        ]
        for args, want_rc, want_status in cases:
            rc, out = self.run_job(args[0], "agy", None, None, *args[1:])
            self.assertEqual(rc, want_rc, args[0])
            self.assertEqual(out.splitlines()[-1], "STATUS: " + want_status, args[0])

    def test_refused_exit_code_2(self):
        os.remove(os.path.join(self.repo, "WORKER-RULES.md"))
        rc, out = self.run_job("rf", "agy", None, None, "--worker-cmd", "true")
        self.assertEqual(rc, 2)
        self.assertEqual(out.splitlines()[-1], "STATUS: REFUSED")


class StatusTests(CxjobTestCase):
    def test_status_lists_recent_jobs(self):
        self.run_job("alpha", "agy", None, None, "--worker-cmd", "true")
        os.remove(os.path.join(self.repo, "WORKER-RULES.md"))
        self.run_job("beta", "codex", None, None, "--worker-cmd", "true")
        rc, out = self.cli("status")
        self.assertEqual(rc, 0)
        self.assertIn("alpha", out)
        self.assertIn("beta", out)
        self.assertIn("STATUS: OK", out)
        self.assertIn("STATUS: REFUSED", out)
        self.assertIn("exit 0", out)
        self.assertIn("exit 2", out)

    def test_status_shows_running_job(self):
        d = os.path.join(cxjob.JOBS_DIR, "live-1")
        os.makedirs(d)
        sleeper = subprocess.Popen(["sleep", "30"])
        try:
            cxjob.write_json(os.path.join(d, "meta.json"),
                             {"name": "live", "worker": "agy", "pid": sleeper.pid, "end": None})
            rc, out = self.cli("status")
            self.assertIn("running", out)
        finally:
            sleeper.kill()
            sleeper.wait()

    def test_status_marks_interrupted_job(self):
        d = os.path.join(cxjob.JOBS_DIR, "dead-1")
        os.makedirs(d)
        cxjob.write_json(os.path.join(d, "meta.json"),
                         {"name": "dead", "worker": "agy", "pid": 999999, "end": None})
        rc, out = self.cli("status")
        self.assertIn("interrupted", out)

    def test_status_without_jobs_dir(self):
        rc, out = self.cli("status")
        self.assertEqual(rc, 0)
        self.assertIn("no jobs", out)


if __name__ == "__main__":
    unittest.main()
