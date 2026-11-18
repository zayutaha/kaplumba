#!/usr/bin/env python3
"""cxjob: one-shot launcher for coding-CLI workers (codex, copilot, agy).

Tooling only (python3 stdlib). Lives next to gpujob.py. Not engine code.
The coordinator backgrounds `run` and reads ONE summary when it exits.

usage:
  cxjob.py run --name N --worker codex|copilot|agy --dir D --task FILE
               [--expect PATH]... [--check "CMD"]... [--timeout SEC]
               [--worker-cmd "CMD"]
  cxjob.py status [--limit N]

Worker command lines (stdin is /dev/null, cwd is D):
  codex:   codex exec -m gpt-6-luna --dangerously-bypass-approvals-and-sandbox -C D "<prompt>"
  agy:     agy --dangerously-skip-permissions -p "<prompt>"
  copilot: copilot -p "<prompt>" --allow-all-tools --no-ask-user --add-dir D
           (--no-ask-user added: with stdin on /dev/null a question form must not block)
  --worker-cmd: run as `bash -c CMD` in D; the prompt file path is in $CXJOB_PROMPT_FILE.

Prompt sent = "Read WORKER-RULES.md first.\\n\\n" + task file (unless the task already starts with it).
D must contain WORKER-RULES.md.

Post-checks after the worker exits: git changes vs start (flags for staged
changes and new commits), gpujob jobs started in the window (runner.log),
--expect paths (exist and non-empty), --check commands (bash -c in D, 10 min
cap), and the last 15 lines of worker.log.

Job dir: ~/.kaplumba/jobs/<name>-<timestamp>/ (override: CXJOB_JOBS_DIR) holds
  prompt.txt, worker.log, meta.json, summary.md, check-N.log.
Runner log: ~/.kaplumba/gpujobs/runner.log (override: CXJOB_RUNNER_LOG).

Exit codes: OK 0, REFUSED 2, anything else 1. Last summary line: STATUS: <...>.
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
RUNNER_LOG = os.environ.get(
    "CXJOB_RUNNER_LOG", os.path.join(HOME, ".kaplumba", "gpujobs", "runner.log"))
GPU_LOGS = os.path.join(os.path.dirname(RUNNER_LOG), "logs")
JOBS_DIR = os.environ.get("CXJOB_JOBS_DIR", os.path.join(HOME, ".kaplumba", "jobs"))

RULES_FILE = "WORKER-RULES.md"
PREAMBLE = "Read WORKER-RULES.md first.\n\n"
FORBIDDEN = "splash serve-native"
WORKERS = ("codex", "copilot", "agy")
DEFAULT_TIMEOUT = 7200
CHECK_TIMEOUT = 600
KILL_GRACE = 10
SUMMARY_MAX = 60
WORKER_LOG_TAIL = 15
CHECK_TAIL = 5
LINE_MAX = 200
GIT_LIST_MAX = 15
UNTRACKED_MAX = 5
RUNNER_LINE = re.compile(r"^(\d\d:\d\d:\d\d) (\S+): (start|done)(.*)$")


class Refused(Exception):
    """Pre-flight refusal: no worker is started."""


# ---------------------------------------------------------------- pre-flight

def build_prompt(task_text):
    if task_text.startswith(PREAMBLE):
        return task_text
    return PREAMBLE + task_text


def preflight(workdir, task_path):
    """Return the prompt text, or raise Refused(reason)."""
    if not os.path.isdir(workdir):
        raise Refused("D is not a directory: %s" % workdir)
    if not os.path.isfile(os.path.join(workdir, RULES_FILE)):
        raise Refused("%s missing in D: %s" % (RULES_FILE, workdir))
    if not os.path.isfile(task_path):
        raise Refused("task file missing: %s" % task_path)
    with open(task_path) as f:
        task_text = f.read()
    if not task_text.strip():
        raise Refused("task file is empty: %s" % task_path)
    prompt = build_prompt(task_text)
    if FORBIDDEN in prompt.lower():
        raise Refused("prompt contains the forbidden phrase %r" % FORBIDDEN)
    return prompt


def worker_argv(worker, workdir, prompt, worker_cmd):
    if worker_cmd:
        return ["bash", "-c", worker_cmd]
    if worker == "codex":
        return ["codex", "exec", "-m", "gpt-6-luna",
                "--dangerously-bypass-approvals-and-sandbox",
                "-C", workdir, prompt]
    if worker == "agy":
        return ["agy", "--dangerously-skip-permissions", "-p", prompt]
    if worker == "copilot":
        return ["copilot", "-p", prompt, "--allow-all-tools",
                "--no-ask-user", "--add-dir", workdir,
                # gpujob.py and its queue live outside the worktree; without these
                # Copilot's path check rejects every GPU job (spec 64 X3b, spec 59 T4p).
                "--add-dir", os.path.dirname(os.path.abspath(__file__)),
                "--add-dir", os.path.expanduser("~/.kaplumba")]
    raise ValueError("unknown worker: %s" % worker)


# ------------------------------------------------------------- process/files

def safe_name(name):
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def make_job_dir(name):
    os.makedirs(JOBS_DIR, exist_ok=True)
    base = "%s-%s" % (safe_name(name), time.strftime("%Y%m%d-%H%M%S"))
    for i in range(1000):
        path = os.path.join(JOBS_DIR, base if i == 0 else "%s-%d" % (base, i + 1))
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            continue
    raise RuntimeError("could not create a unique job dir under %s" % JOBS_DIR)


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def kill_group(p):
    """SIGTERM the process group, wait KILL_GRACE, then SIGKILL the group
    (stragglers included) and reap the leader."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=KILL_GRACE)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


def run_group(argv, cwd, out_fh, timeout, env=None, on_start=None):
    """Run argv in its own session. Returns (returncode, timed_out).
    Raises OSError if the program cannot be started."""
    p = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=out_fh,
                         stderr=subprocess.STDOUT, start_new_session=True, env=env)
    if on_start:
        on_start(p)
    try:
        return p.wait(timeout=timeout), False
    except subprocess.TimeoutExpired:
        kill_group(p)
        return p.returncode, True


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def tail_lines(path, n):
    """Last n lines of a file, reading at most the final 64 KiB."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return data.splitlines()[-n:]


# ------------------------------------------------------------------ git

def git(workdir, *args):
    r = subprocess.run(["git", "-C", workdir] + list(args), stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    return r.returncode, r.stdout


def git_snapshot(workdir):
    """None if D is not inside a git worktree."""
    rc, out = git(workdir, "rev-parse", "--is-inside-work-tree")
    if rc != 0 or out.strip() != "true":
        return None
    rc, head = git(workdir, "rev-parse", "-q", "--verify", "HEAD")
    _, status = git(workdir, "status", "--porcelain", "-uall")
    _, staged = git(workdir, "diff", "--cached", "--name-only")
    return {"head": head.strip() if rc == 0 else None,
            "status": set(l for l in status.splitlines() if l),
            "staged": set(l for l in staged.splitlines() if l)}


def git_report(workdir, before, after):
    """Returns (summary_lines, flag_lines). Flags are reported but do not
    change STATUS."""
    if before is None or after is None:
        return ["git: D is not a git worktree; git checks skipped"], []
    lines, flags = [], []
    # Set difference of porcelain lines: a file already dirty at start whose
    # status string does not change is not listed (documented limitation).
    changed = sorted(before["status"] ^ after["status"])
    lines.append("git changed since start: %d" % len(changed))
    lines += ["    " + c for c in changed[:GIT_LIST_MAX]]
    if len(changed) > GIT_LIST_MAX:
        lines.append("    ... and %d more" % (len(changed) - GIT_LIST_MAX))
    staged_new = sorted(after["staged"] - before["staged"])
    if staged_new:
        flags.append("FLAG staged by worker (workers must not stage): "
                     + ", ".join(staged_new[:5]))
    if after["head"] and after["head"] != before["head"]:
        rng = (after["head"] if before["head"] is None
               else "%s..%s" % (before["head"], after["head"]))
        _, log = git(workdir, "log", "--oneline", rng)
        commits = [l for l in log.splitlines() if l]
        flags.append("FLAG new commits since start (workers must not commit): %d"
                     % len(commits))
        flags += ["    " + c for c in commits[:3]]
    untracked = sorted(l[3:] for l in after["status"] if l.startswith("??"))
    lines.append("untracked: %d" % len(untracked))
    lines += ["    " + u for u in untracked[:UNTRACKED_MAX]]
    if len(untracked) > UNTRACKED_MAX:
        lines.append("    ... and %d more" % (len(untracked) - UNTRACKED_MAX))
    return lines, flags


# -------------------------------------------------------- gpujob window

def line_epoch(hms, ref):
    """Epoch of an HH:MM:SS runner.log stamp (local time). runner.log has no
    date, so take the most recent such time-of-day at or before ref."""
    h, m, s = [int(x) for x in hms.split(":")]
    lt = time.localtime(ref)
    cand = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, m, s, 0, 0, -1))
    if cand > ref + 60:
        cand -= 86400
    return cand


def gpujob_window(t0, t1):
    """gpujob jobs whose runner `start` line falls in [t0, t1]."""
    started, done = [], {}
    if not os.path.isfile(RUNNER_LOG):
        return {"started": [], "failed": [], "running": []}
    with open(RUNNER_LOG) as f:
        for line in f:
            m = RUNNER_LINE.match(line.rstrip("\n"))
            if not m:
                continue
            hms, jid, kind, rest = m.groups()
            if kind == "start":
                ts = line_epoch(hms, t1)
                if t0 - 1 <= ts <= t1 + 1:
                    started.append(jid)
            else:
                rc = re.search(r"rc=(-?\d+)", rest)
                done[jid] = int(rc.group(1)) if rc else None
    failed = [(j, done[j]) for j in started if done.get(j) not in (None, 0)]
    running = [j for j in started if j not in done]
    return {"started": started, "failed": failed, "running": running}


# ------------------------------------------------------- post-check helpers

def check_expect(workdir, path):
    full = path if os.path.isabs(path) else os.path.join(workdir, path)
    if os.path.isfile(full):
        if os.path.getsize(full) > 0:
            return "OK", True
        return "EMPTY", False
    if os.path.isdir(full):
        if any(os.scandir(full)):
            return "OK", True
        return "EMPTY", False
    return "MISSING", False


def run_check(workdir, cmd, idx, job_dir):
    """Returns (passed, rc_or_None, tail_lines)."""
    log = os.path.join(job_dir, "check-%d.log" % idx)
    with open(log, "w") as out:
        try:
            rc, timed_out = run_group(["bash", "-c", cmd], workdir, out, CHECK_TIMEOUT)
        except OSError as e:
            out.write("cxjob: could not run check: %s\n" % e)
            rc, timed_out = None, False
    passed = rc == 0 and not timed_out
    tail = [] if passed else tail_lines(log, CHECK_TAIL)
    if timed_out:
        tail = ["timed out after %d s" % CHECK_TIMEOUT] + tail
    return passed, rc, tail


# ------------------------------------------------------------- summary

def clip(line):
    return line if len(line) <= LINE_MAX else line[:LINE_MAX - 3] + "..."


def finish(job_dir, body, status, meta, meta_path):
    """Write summary.md (<= SUMMARY_MAX lines, STATUS last) and return text."""
    body = [clip(l) for l in body]
    limit = SUMMARY_MAX - 2   # room for the truncation note and STATUS line
    if len(body) > limit:
        body = body[:limit] + ["... %d more lines truncated; see %s"
                               % (len(body) - limit, job_dir)]
    body.append("STATUS: %s" % status)
    text = "\n".join(body) + "\n"
    with open(os.path.join(job_dir, "summary.md"), "w") as f:
        f.write(text)
    if meta is not None:
        meta["status"] = status
        write_json(meta_path, meta)
    return text


def fmt_elapsed(sec):
    sec = int(sec)
    return "%dm%02ds" % (sec // 60, sec % 60)


# --------------------------------------------------------------- commands

def cmd_run(args):
    workdir = os.path.abspath(args.dir)
    task_path = os.path.abspath(args.task)
    job_dir = make_job_dir(args.name)
    meta_path = os.path.join(job_dir, "meta.json")
    meta = {"name": args.name, "worker": args.worker, "dir": workdir,
            "task": task_path, "timeout": args.timeout, "pid": None,
            "start": time.time(), "end": None, "exit_code": None,
            "timed_out": False, "status": None, "argv": None}
    try:
        prompt = preflight(workdir, task_path)
    except Refused as e:
        meta.update(end=time.time(), exit_code=2)
        text = finish(job_dir, ["cxjob %s refused: %s" % (args.name, e),
                                "job dir: %s" % job_dir],
                      "REFUSED", meta, meta_path)
        print(text, end="")
        return 2

    prompt_path = os.path.join(job_dir, "prompt.txt")
    with open(prompt_path, "w") as f:
        f.write(prompt)
    argv = worker_argv(args.worker, workdir, prompt, args.worker_cmd)
    meta["argv"] = argv
    write_json(meta_path, meta)
    env = dict(os.environ, CXJOB_PROMPT_FILE=prompt_path, CXJOB_JOB_DIR=job_dir)
    before = git_snapshot(workdir)

    rc, timed_out, worker_err = None, False, None

    def on_start(p):
        meta["pid"] = p.pid
        write_json(meta_path, meta)

    with open(os.path.join(job_dir, "worker.log"), "w") as out:
        try:
            rc, timed_out = run_group(argv, workdir, out, args.timeout, env=env,
                                      on_start=on_start)
        except OSError as e:
            worker_err = "could not start worker: %s" % e
            out.write("cxjob: %s\n" % worker_err)
    t_end = time.time()
    meta.update(end=t_end, exit_code=rc, timed_out=timed_out)
    write_json(meta_path, meta)
    after = git_snapshot(workdir)

    body = ["cxjob %s | worker=%s | dir=%s" % (args.name, args.worker, workdir),
            "job dir: %s" % job_dir,
            "elapsed: %s" % fmt_elapsed(t_end - meta["start"])]
    if timed_out:
        body.append("worker: TIMEOUT after %d s (process group killed)" % args.timeout)
    elif worker_err:
        body.append("worker: %s" % worker_err)
    else:
        body.append("worker: exit %s" % rc)

    git_lines, flags = git_report(workdir, before, after)
    body += git_lines
    body += flags
    git_broken = any(f.startswith('FLAG') for f in flags)

    win = gpujob_window(meta["start"], t_end)
    body.append("gpujob jobs started in window: %d (running at end: %d)"
                % (len(win["started"]), len(win["running"])))
    for jid, frc in win["failed"]:
        body.append("    FAILED rc=%s %s  log: %s"
                    % (frc, jid, os.path.join(GPU_LOGS, jid + ".log")))

    failures = []
    for path in args.expect:
        state, ok = check_expect(workdir, path)
        body.append("expect %s: %s" % (state, path))
        if not ok:
            failures.append("expect " + path)
    for i, cmd in enumerate(args.check):
        passed, crc, tail = run_check(workdir, cmd, i, job_dir)
        body.append("check %s (rc=%s): %s" % ("PASS" if passed else "FAIL", crc, cmd))
        if not passed:
            failures.append("check " + cmd)
            body += ["    | " + t for t in tail]

    body.append("worker log tail:")
    body += ["    | " + t for t in tail_lines(os.path.join(job_dir, "worker.log"),
                                                WORKER_LOG_TAIL)]

    if timed_out:
        status = "TIMEOUT"
    elif worker_err or rc != 0:
        status = "WORKER_FAILED"
    elif failures or git_broken:
        status = "CHECKS_FAILED"
    else:
        status = "OK"
    text = finish(job_dir, body, status, meta, meta_path)
    print(text, end="")
    return 0 if status == "OK" else 1


def cmd_status(args):
    if not os.path.isdir(JOBS_DIR):
        print("no jobs in %s" % JOBS_DIR)
        return 0
    dirs = [d for d in glob.glob(os.path.join(JOBS_DIR, "*")) if os.path.isdir(d)]
    dirs.sort(key=os.path.getmtime, reverse=True)
    for d in dirs[:args.limit]:
        name = os.path.basename(d)
        try:
            with open(os.path.join(d, "meta.json")) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            print("%-44s (no readable meta.json)" % name)
            continue
        if meta.get("end") is not None:
            state = "exit %s" % meta.get("exit_code")
        elif meta.get("pid") and pid_alive(meta["pid"]):
            state = "running"
        else:
            state = "interrupted"
        status = "-"
        last = tail_lines(os.path.join(d, "summary.md"), 1)
        if last and last[0].startswith("STATUS: "):
            status = last[0]
        print("%-44s %-8s %-14s %s" % (name, meta.get("worker", "?"), state, status))
    return 0


def parser():
    ap = argparse.ArgumentParser(prog="cxjob.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--worker", required=True, choices=WORKERS)
    r.add_argument("--dir", required=True)
    r.add_argument("--task", required=True)
    r.add_argument("--expect", action="append", default=[])
    r.add_argument("--check", action="append", default=[])
    r.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    r.add_argument("--worker-cmd", default=None)
    r.set_defaults(func=cmd_run)
    s = sub.add_parser("status")
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(func=cmd_status)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
