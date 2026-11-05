#!/usr/bin/env python3
"""A/B runner: arm ra-off of /private/tmp/splash-t1/five_theories.py, same binary/env/args/prompt;
only MODEL_DIR differs. Wrapped in disk lockf and /usr/bin/time -l. Evicts shards before each run."""
import hashlib, json, os, re, signal, subprocess, sys, time
sys.path.insert(0, "/private/tmp/splash-t1")
import five_theories as ft   # reuse prompt/env/helpers; main() not invoked

SP = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]; N = int(sys.argv[2]); ORDER = sys.argv[3].split(",")  # e.g. A,B,A,B,A,B
MODELS = {"A": ft.MODEL_DIR, "B": os.path.expanduser("~/.kaplumba/models/splash-iq3-defrag/root/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3")}
SHARDS = [os.path.expanduser("~/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000%d-of-00002.gguf" % i) for i in (1, 2)] + \
         [os.path.expanduser("~/.kaplumba/models/splash-iq3-defrag/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf")]
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
swap = lambda: subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()

def run(tag, idx):
    ev = subprocess.run([SP + "/evict"] + SHARDS, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ); env.update(ft.BASE_ENV); env["SPLASH_EXPERT_READ_AHEAD"] = "off"; env["PYTHONPATH"] = ft.ROOT; env["SPLASH_TIME_OUT"] = os.path.join(OUT, f"{idx:02d}-{tag}.engine.time.txt")
    args = [ft.PYTHON, "-m", "server.server", MODELS[tag], "--model", ft.MODEL_ID, "--port", str(ft.PORT),
            "--binary", ft.BINARY, "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192",
            "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    name = f"{idx:02d}-{tag}"
    logp = os.path.join(OUT, name + ".server.log"); timep = os.path.join(OUT, name + ".time.txt")
    swap0 = swap(); t_launch = time.time()
    cmd = ["/usr/bin/lockf", "-k", LOCK, "/usr/bin/time", "-l", "-o", timep] + args
    srv = subprocess.Popen(cmd, cwd=ft.ROOT, env=env, stdout=open(logp, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    rec = {"run": name, "arm": tag, "evict": ev.replace("\n", " | "), "swap_before": swap0, "n": N}
    try:
        before = ft.wait_ready(); rec["load_s"] = round(time.time() - t_launch, 1)
        s0, t0 = ft.decode_of(before), ft.tiers_of(before)
        elapsed, payload = ft.request(ft.PROSE, N)
        after = ft.status()
        eng = subprocess.run(["pgrep","-f","^"+ft.BINARY+" "],capture_output=True,text=True).stdout.split()
        rec["engine_pids"] = eng
        if eng:
            pf = subprocess.run([SP+"/pfp", eng[0]],capture_output=True,text=True).stdout.split()
            rec["phys_footprint_peak"], rec["phys_footprint_now"] = int(pf[0]), int(pf[1])
        s1 = ft.decode_of(after)
        open(os.path.join(OUT, name + ".sse"), "wb").write(payload)
        text = payload.decode("utf-8", "replace")
        content = ""
        for ln in text.splitlines():
            if ln.startswith("data: ") and ln[6:].strip() != "[DONE]":
                try:
                    j = json.loads(ln[6:])
                    for ch in j.get("choices", []):
                        content += (ch.get("delta") or {}).get("content") or ""
                except Exception: pass
        spec = ft.object_after(text, '"speculation"'); lat = ft.object_after(text, '"request_latency"'); usage = ft.object_after(text, '"usage"')
        done = ft.parse_done(ft.last_done(logp))
        routed = round(ft.num(s1.get("routed")) - ft.num(s0.get("routed"))); read = round(ft.num(s1.get("read")) - ft.num(s0.get("read")))
        demand = round(ft.num(s1.get("demand_read_bytes")) - ft.num(s0.get("demand_read_bytes")))
        ntok = usage.get("completion_tokens") or N; ftd = lat.get("first_token_to_done_ms") or 1
        rec.update(tok_s=done.get("reported_tok_s"), tok_per_cycle=done.get("tokens_per_cycle"), elapsed_s=round(elapsed, 2),
                   ttft_s=done.get("ttft_s"), ftd_ms=ftd, output_tokens=ntok, cycles=spec.get("cycles"),
                   hit_rate=round(1 - read / routed, 4) if routed else None, routed=routed, read=read, demand_bytes=demand,
                   mb_per_token=round(demand / ntok / 1e6, 1), gbs=round(demand / 1e9 / (ftd / 1000), 2),
                   tok_s_calc=round(ntok / (ftd / 1000), 2),
                   content_sha=hashlib.sha256(content.encode()).hexdigest()[:16], content_len=len(content))
        open(os.path.join(OUT, name + ".txt"), "w").write(content)
    except Exception as e:
        rec["error"] = repr(e)
    finally:
        for pid in subprocess.run(["pgrep","-f","^"+ft.PYTHON+" -m server.server"],capture_output=True,text=True).stdout.split():
            if int(pid)!=srv.pid:
                try: os.kill(int(pid), signal.SIGTERM)
                except Exception: pass
        try: srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL); srv.wait()
    time.sleep(3)
    try:
        t = open(timep).read()
        rec["python_footprint_peak"] = int(re.search(r"(\d+)\s+peak memory footprint", t).group(1))
        rec["maxrss"] = int(re.search(r"(\d+)\s+maximum resident set size", t).group(1))
    except Exception as e:
        rec["time_err"] = repr(e)
    rec["swap_after"] = swap()
    rec["resident_after"] = subprocess.run([SP + "/evict"] + SHARDS[:3], capture_output=True, text=True).stdout.strip().replace("\n", " | ")
    return rec

os.makedirs(OUT, exist_ok=True)
for i, tag in enumerate(ORDER, 1):
    r = run(tag, i)
    open(os.path.join(OUT, "runs.jsonl"), "a").write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)
