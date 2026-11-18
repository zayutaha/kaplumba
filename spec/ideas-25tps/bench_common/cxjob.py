#!/usr/bin/env python3
"""cxjob: one-shot launcher for coding-CLI workers (codex, copilot, agy).

Tooling only (python3 stdlib). Lives next to gpujob.py. Not engine code.
The coordinator backgrounds `run` and reads ONE summary when it exits.

usage:
  cxjob.py run --name N --worker codex|copilot|agy --dir D --task FILE
               [--expect PATH]... [--check "CMD"]... [--timeout SEC]
               [--worker-cmd "CMD"]
  cxjob.py status

Worker command lines (stdin is /dev/null, cwd is D):
  codex:   codex exec -m gpt-6-luna --dangerously-bypass-approvals-and-sandbox -C D "<prompt>"
  agy:     agy --dangerously-skip-permissions -p "<prompt>"
  copilot: copilot -p "<prompt>" --allow-all-tools --no-ask-user --add-dir D
           (--no-ask-user added: with stdin on /dev/null a question form must not block)
  --worker-cmd: run as `bash -c CMD` in D; the prompt file path is in $CXJOB_PROMPT_FILE.

Prompt sent = "Read WORKER-RULES.md first.\\n\\n" + task file (unless the task already starts with it).
D must contain WORKER-RULES.md.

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


class Refused(Exception):
    """Pre-flight refusal: no worker is started."""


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
                "--no-ask-user", "--add-dir", workdir]
    raise ValueError("unknown worker: %s" % worker)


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


def cmd_run(args):
    workdir = os.path.abspath(args.dir)
    task_path = os.path.abspath(args.task)
    try:
        prompt = preflight(workdir, task_path)
    except Refused as e:
        job_dir = make_job_dir(args.name)
        text = "cxjob %s refused: %s\nSTATUS: REFUSED" % (args.name, e)
        with open(os.path.join(job_dir, "summary.md"), "w") as f:
            f.write(text + "\n")
        print(text)
        print("job dir: %s" % job_dir, file=sys.stderr)
        return 2

    job_dir = make_job_dir(args.name)
    prompt_path = os.path.join(job_dir, "prompt.txt")
    with open(prompt_path, "w") as f:
        f.write(prompt)
    argv = worker_argv(args.worker, workdir, prompt, args.worker_cmd)
    env = dict(os.environ, CXJOB_PROMPT_FILE=prompt_path, CXJOB_JOB_DIR=job_dir)
    meta = {"name": args.name, "worker": args.worker, "dir": workdir,
            "task": task_path, "timeout": args.timeout, "pid": None,
            "start": time.time(), "end": None, "exit_code": None,
            "timed_out": False, "argv": argv}
    meta_path = os.path.join(job_dir, "meta.json")
    write_json(meta_path, meta)

    worker_log = os.path.join(job_dir, "worker.log")
    rc, timed_out = None, False
    with open(worker_log, "w") as out:
        try:
            p = subprocess.Popen(argv, cwd=workdir, stdin=subprocess.DEVNULL,
                                 stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True, env=env)
        except OSError as e:
            out.write("cxjob: could not start worker: %s\n" % e)
            p = None
    if p is not None:
        meta["pid"] = p.pid
        write_json(meta_path, meta)
        try:
            rc = p.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            kill_group(p)
            rc, timed_out = p.returncode, True
    meta.update(end=time.time(), exit_code=rc, timed_out=timed_out)
    write_json(meta_path, meta)
    print("job dir: %s" % job_dir)
    return 0 if rc == 0 and not timed_out else 1


def cmd_status(args):
    raise NotImplementedError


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
    s.set_defaults(func=cmd_status)
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
