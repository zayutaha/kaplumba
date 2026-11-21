#!/usr/bin/env python3
"""hy4pool — run many opencode hy4-flash helper jobs with a RAM gate (spec 73, offline analysis tooling).

jobs.jsonl lines: {"id": "w0-F1-a", "mode": "read"|"math", "file": "assign/W0.md", "section": "F1", "extra": "..."}
Usage: hy4pool.py --jobs work/w0/jobs.jsonl --wave w0 [--read-max 40] [--math-max 4]
Re-running skips jobs that already have a report (resume-safe).
"""
import argparse, json, os, pathlib, re, signal, subprocess, sys, time

MODEL = "opencode/hy4-flash-free"
SPEC = pathlib.Path(__file__).resolve().parent.parent
REPO = SPEC.parents[2]
SB = SPEC / "bin" / "math.sb"
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
UNIT = {"K": 1 / 1024 / 1024, "M": 1 / 1024, "G": 1.0, "T": 1024.0}


def gib(num, unit):
    return float(num) * UNIT[unit]


def mem():
    """(unused GiB, compressor GiB, swap used MiB). top prints K/M/G/T and drops decimals (AGENTS §10.3)."""
    top = subprocess.run(["top", "-l", "1", "-n", "0"], capture_output=True, text=True).stdout
    line = next((l for l in top.splitlines() if l.startswith("PhysMem:")), "")
    u = re.search(r"([\d.]+)([KMGT]) unused", line)
    c = re.search(r"([\d.]+)([KMGT]) compressor", line)
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    s = re.search(r"used = ([\d.]+)M", sw)
    if not (u and s):
        raise RuntimeError(f"cannot parse memory: {line!r} / {sw!r}")
    return gib(*u.groups()), (gib(*c.groups()) if c else 0.0), float(s.group(1))


def service_rss_mb():
    out = subprocess.run(["ps", "-axo", "rss,command"], capture_output=True, text=True).stdout
    return sum(int(l.split()[0]) for l in out.splitlines()[1:] if "opencode serve --service" in l) / 1024


def prompt_for(job, jobdir):
    p = (f"You are hy4 helper `{job['id']}` for spec `{SPEC}`. First read `{SPEC}/WORKER-RULES.md` in full and "
         f"obey it. Then complete assignment section `{job['section']}` of `{SPEC}/{job['file']}`.")
    if job.get("extra"):
        p += f" {job['extra']}"
    if job["mode"] == "math":
        p += f" Your job directory (the only place you may write) is `{jobdir}`."
    else:
        p += " You are read-only: write no files, return everything in your final message."
    p += f" Your final message must be your report between `=== REPORT {job['id']} ===` and `=== END {job['id']} ===`."
    return p


def extract(text, jid):
    text = ANSI.sub("", text)
    a = text.rfind(f"=== REPORT {jid} ===")
    if a < 0:
        return None
    b = text.find(f"=== END {jid} ===", a)
    body = text[a + len(f"=== REPORT {jid} ==="): b if b > 0 else len(text)].strip()
    return body if len(body) > 40 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--wave", required=True)
    ap.add_argument("--read-max", type=int, default=40)
    ap.add_argument("--math-max", type=int, default=4)
    ap.add_argument("--timeout-read", type=int, default=1500)
    ap.add_argument("--timeout-math", type=int, default=2700)
    ap.add_argument("--retries", type=int, default=1)
    a = ap.parse_args()

    out = SPEC / "work" / a.wave
    out.mkdir(parents=True, exist_ok=True)
    status = open(out / "status.jsonl", "a")
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    todo = [j for j in jobs if not (out / f"{j['id']}.md").exists()]
    tries = {j["id"]: 0 for j in todo}
    _, _, swap0 = mem()
    running = {}  # id -> (Popen, job, t0, logfh)
    log = lambda **k: (status.write(json.dumps({"t": round(time.time()), **k}) + "\n"), status.flush())
    log(event="start", jobs=len(jobs), todo=len(todo), swap0_mib=swap0)
    print(f"[hy4pool] {len(todo)}/{len(jobs)} to run, swap0={swap0:.0f} MiB", flush=True)
    paused_until = 0
    backoff = 180

    while todo or running:
        # reap
        for jid, (p, job, t0, fh) in list(running.items()):
            lim = a.timeout_math if job["mode"] == "math" else a.timeout_read
            rc = p.poll()
            if rc is None and time.time() - t0 > lim:
                os.killpg(p.pid, signal.SIGKILL); p.wait(); rc = "timeout"
            if rc is None:
                continue
            fh.close()
            text = open(out / f"{jid}.log", errors="replace").read()
            body = extract(text, jid)
            if body:
                (out / f"{jid}.md").write_text(body + "\n")
                log(event="done", id=jid, rc=rc, secs=round(time.time() - t0))
            elif "Free usage limit reached" in text or "rate limit" in text.lower():
                # provider throttle: not the job's fault — requeue without spending a try, back off launches
                todo.append(job)
                backoff = min(900, backoff * 2) if time.time() < paused_until + 60 else 180
                paused_until = time.time() + backoff
                log(event="throttled", id=jid, backoff_s=backoff, running=len(running) - 1)
            else:
                tries[jid] += 1
                log(event="noreport", id=jid, rc=rc, secs=round(time.time() - t0), tries=tries[jid])
                if tries[jid] <= a.retries:
                    todo.append(job)
            del running[jid]
            print(f"[hy4pool] {jid} rc={rc} report={'yes' if body else 'NO'} running={len(running)} left={len(todo)}", flush=True)

        unused, comp, swap = mem()
        if unused < 1.5 or swap > swap0 + 4096:
            for jid, (p, job, t0, fh) in list(running.items()):
                if job["mode"] == "math":
                    os.killpg(p.pid, signal.SIGKILL); p.wait(); fh.close(); del running[jid]; todo.append(job)
            log(event="critical", unused_gib=unused, swap_mib=swap, comp_gib=comp)
            print(f"[hy4pool] CRITICAL unused={unused:.1f}G swap={swap:.0f}M -> math killed, pause 120s", flush=True)
            paused_until = time.time() + 120
        if time.time() < paused_until:
            time.sleep(5); continue

        svc = service_rss_mb()
        read_cap = a.read_max if svc < 3072 else max(1, a.read_max // 2)
        launched = False
        for job in list(todo):
            n_mode = sum(1 for (_, j, _, _) in running.values() if j["mode"] == job["mode"])
            cap = a.math_max if job["mode"] == "math" else read_cap
            need = 5.0 if job["mode"] == "math" else 3.0
            if n_mode >= cap or unused < need or swap > swap0 + 2048 or comp > 6.0:
                continue
            jobdir = out / job["id"]
            if job["mode"] == "math":
                jobdir.mkdir(parents=True, exist_ok=True)
                cmd = ["sandbox-exec", "-D", f"JOBDIR={jobdir}", "-f", str(SB), "opencode", "run", "--standalone",
                       "--auto", "-m", MODEL, "--agent", "build", "--title", f"73-{job['id']}"]
            else:
                cmd = ["opencode", "run", "-m", MODEL, "--agent", "plan", "--title", f"73-{job['id']}"]
            cmd.append(prompt_for(job, jobdir))
            fh = open(out / f"{job['id']}.log", "w")
            p = subprocess.Popen(cmd, cwd=REPO, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            running[job["id"]] = (p, job, time.time(), fh)
            todo.remove(job)
            log(event="launch", id=job["id"], mode=job["mode"], unused_gib=round(unused, 2), swap_mib=swap)
            launched = True
            break  # re-read memory between launches
        time.sleep(1 if launched else 5)

    done = sum(1 for j in jobs if (out / f"{j['id']}.md").exists())
    log(event="end", done=done, total=len(jobs))
    print(f"[hy4pool] END {done}/{len(jobs)} reports", flush=True)


if __name__ == "__main__":
    main()
