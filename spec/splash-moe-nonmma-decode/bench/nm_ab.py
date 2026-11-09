#!/usr/bin/env python3
"""nm_ab.py MODE OUTDIR [N] -- A/B of SPLASH_MOE_TILE=staged (off) vs nm (on) on one engine binary, one server per arm.

MODE ident : greedy (temperature 0, SPLASH_DECODE_MODE=target-only-greedy) on the 4 standard prompts (prose, code, repeat,
             long: spec/splash-exactness-recheck/bench/exact_ab.py); token ids from SPLASH_TOKEN_TRACE must be identical and
             the top-5 logits (SPLASH_DUMP_TOPK) of every shared token within 0.11.
MODE tps   : sampled (temp 0.7, top_p 0.8, top_k 20, presence 1.5, seed 42) decode tok/s, N (default 4) interleaved
             off,on,off,on,... runs of 512 tokens; medians and spread (decode tokens / decode wall ms from /status).
MODE ops   : one off and one on run with SPLASH_GPU_OP_TIMES=1 (needs the diagnostics commit in the binary); per-cycle ms of
             every moe_* op from SPLASH_GPU_OP_TIMES_FILE.
Environment: NM_BINARY (default ~/.kaplumba/dev/wt-moe-nm/build/splash), NM_MODEL_DIR (the selection make_selection.py prints),
NM_PACKED (optional SPLASH_EXPERT_PACKED path). Reuses ~/.kaplumba/scratch/harness/t1/five_theories.py (server launch, /status)."""
import json, os, re, signal, statistics, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.expanduser("~/.kaplumba/scratch/harness/t1"))
import five_theories as ft  # noqa: E402

ft.PYTHON = os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python")
ft.ROOT = os.path.expanduser("~/.kaplumba/dev/wt-moe-nm")   # server and engine of one checkout
BINARY = os.environ.get("NM_BINARY", os.path.expanduser("~/.kaplumba/dev/wt-moe-nm/build/splash"))
MODEL_DIR = os.environ["NM_MODEL_DIR"]
LOCK = "/private/tmp/claude-501/kaplumba-disk.lock"
CODE = ("Write a complete Python module implementing a thread-safe LRU cache with per-entry TTL, type hints, docstrings, "
        "and a pytest test suite covering eviction order, expiry, and concurrent access. Show the full code, then explain "
        "the design briefly.")
LONG = "Here is a ledger of shipments.\n" + "".join(
    f"Record {i}: vessel Kestrel-{(i*7)%97} carried {(i*131)%900+100} crates of {['salt','copper','barley','timber','wool','glass'][i%6]} "
    f"from port {chr(65+i%26)}{i%13} to port {chr(65+(i*5)%26)}{(i*3)%11}.\n" for i in range(1, 66)) + \
    "\nQuestion: which three records carried the most crates, and what is the total number of crates of copper? Explain step by step."
PROMPTS = [("prose", ft.PROSE, 1024), ("code", CODE, 512), ("repeat", ft.REPEAT, 512), ("long", LONG, 512)]
SAMPLED = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0)
TILE = {"off": "staged", "on": "nm"}


def request(prompt, n, sampled):
    body = {"model": ft.MODEL_ID, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "seed": 42,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}}
    body.update(SAMPLED if sampled else dict(temperature=0, top_p=1.0))
    r = urllib.request.Request(f"http://127.0.0.1:{ft.PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as f:
        return f.read().decode("utf-8", "replace")


def serve(arm, d, env_extra, work):
    """Starts one server (engine tile = arm), runs work(), always stops it."""
    os.makedirs(d, exist_ok=True)
    env = dict(os.environ); env.update(ft.BASE_ENV); env.update(env_extra)
    env.update(PYTHONPATH=ft.ROOT, SPLASH_EXPERT_READ_AHEAD="off", SPLASH_MOE_TILE=TILE[arm])
    if os.environ.get("NM_PACKED"): env["SPLASH_EXPERT_PACKED"] = os.environ["NM_PACKED"]
    args = [ft.PYTHON, "-m", "server.server", MODEL_DIR, "--model", ft.MODEL_ID, "--port", str(ft.PORT), "--binary", BINARY,
            "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192", "--kv-format", "int8",
            "--state-format", "fp32", "--verify-rows", "auto"]
    srv = subprocess.Popen(["/usr/bin/lockf", "-k", LOCK] + args, cwd=ft.ROOT, env=env, stdout=open(d + "/server.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
    try:
        before = ft.wait_ready()
        return work(before)
    finally:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(srv.pid, sig); srv.wait(timeout=90); break
            except (PermissionError, ProcessLookupError):
                break
            except Exception:
                continue
        time.sleep(3)


def tokens(path):
    reqs = {}
    for ln in open(path):
        j = json.loads(ln)
        if j.get("type") == "tokens":
            reqs.setdefault(int(j["request"]), []).extend(j["tokens"])
    return [reqs[k] for k in sorted(reqs)]


def topk(path):
    rows = {}
    for ln in open(path):
        j = json.loads(ln)
        rows[(j["request"], j["position"])] = (j["token"], {int(i): float(v) for i, v in j["top"]})
    return rows


def ident(out):
    for arm in ("off", "on"):
        d = f"{out}/{arm}"; os.makedirs(d, exist_ok=True)
        for f in ("tokens.jsonl", "topk.jsonl"):
            try: os.remove(f"{d}/{f}")
            except OSError: pass
        def work(_):
            for name, prompt, n in PROMPTS:
                open(f"{d}/{name}.sse", "w").write(request(prompt, n, False))
        serve(arm, d, {"SPLASH_DECODE_MODE": "target-only-greedy", "SPLASH_TOKEN_TRACE": d + "/tokens.jsonl",
                       "SPLASH_DUMP_TOPK": d + "/topk.jsonl"}, work)
    a, b = tokens(out + "/off/tokens.jsonl"), tokens(out + "/on/tokens.jsonl")
    ta, tb = topk(out + "/off/topk.jsonl"), topk(out + "/on/topk.jsonl")
    ok = True
    for i, (name, _, _) in enumerate(PROMPTS):
        same = a[i] == b[i]
        first = next((k for k in range(min(len(a[i]), len(b[i]))) if a[i][k] != b[i][k]), None)
        drift = 0.0
        for key, (tok, top) in ta.items():
            if key[0] != i + 1 and len(ta) and False: continue
            other = tb.get(key)
            if other and other[0] == tok:
                for idx, v in top.items():
                    if idx in other[1]: drift = max(drift, abs(v - other[1][idx]))
        print(f"{name}: tokens {len(a[i])}/{len(b[i])} identical={same} first_diff={first} max top5 logit drift={drift:.4f}")
        ok &= same and drift <= 0.11
    print("RESULT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def tps(out, n):
    res = {"off": [], "on": []}
    for rep in range(n):
        for arm in ("off", "on"):
            d = f"{out}/{arm}{rep}"
            def work(before):
                request(ft.PROSE, 64, True)   # warm
                b = ft.status(); t0 = time.time()
                sse = request(ft.PROSE, 512, True)
                a = ft.status()
                mb, ma = b["metrics"], a["metrics"]
                tok = ma.get("decode_output_tokens", 0) - mb.get("decode_output_tokens", 0)
                wall = ma.get("decode_wall_ms", 0) - mb.get("decode_wall_ms", 0)
                return tok / wall * 1000 if wall else 0.0
            v = serve(arm, d, {}, work)
            res[arm].append(v); print(f"rep {rep} {arm}: {v:.2f} tok/s", flush=True)
    for arm in res:
        s = res[arm]
        print(f"{arm}: median {statistics.median(s):.2f} min {min(s):.2f} max {max(s):.2f} tok/s over {len(s)}")
    print(f"on/off median ratio {statistics.median(res['on'])/statistics.median(res['off']):.3f}")


def parse_table(path):
    cycles, ops = None, {}
    for ln in open(path):
        if ln.startswith("SPLASH_GPU_OP_TIMES"):
            cycles = int(re.search(r"cycles=(\d+)", ln).group(1))
        elif ln.startswith("op "):
            p = ln.split(); ops[p[1]] = (float(p[2]), float(p[4]))   # total_ms, dispatches per cycle
    return cycles, ops


def ops(out):
    """Per arm two runs, 8 and 280 greedy tokens of the same short prompt: the second minus the first is decode only (the
    prefill and the load-time dispatches cancel); ms per decode cycle = delta total_ms / delta cycles."""
    summary = {}
    for arm in ("off", "on"):
        tables = {}
        for n in (8, 280):
            d = f"{out}/{arm}-{n}"; f = d + "/optimes.txt"
            def work(_): request("Write a short story about a lighthouse keeper and a storm.", n, False)
            serve(arm, d, {"SPLASH_GPU_OP_TIMES": "1", "SPLASH_GPU_OP_TIMES_FILE": f, "SPLASH_DECODE_MODE": "target-only-greedy"}, work)
            tables[n] = parse_table(f)
        (c0, t0), (c1, t1) = tables[8], tables[280]
        dc = c1 - c0
        rows = {k: (t1[k][0] - t0.get(k, (0, 0))[0]) / dc for k in t1}
        summary[arm] = (dc, rows)
        with open(f"{out}/decode_only_{arm}.txt", "w") as fh:
            fh.write(f"# tile={TILE[arm]} decode cycles={dc} (run 280 minus run 8); op, ms per decode cycle\n")
            for k, v in sorted(rows.items(), key=lambda r: -r[1]): fh.write(f"{k} {v:.4f}\n")
        moe = sum(v for k, v in rows.items() if k.startswith("moe_"))
        print(f"{arm} (tile={TILE[arm]}): decode cycles {dc}, total attributed {sum(rows.values()):.2f} ms/cycle, moe_* {moe:.2f} ms/cycle")
        for k, v in sorted(rows.items(), key=lambda r: -r[1])[:25]: print(f"   {k} {v:.3f}")
    names = sorted({k for a in summary for k in summary[a][1] if k.startswith("moe_")})
    print("moe_* ms per decode cycle: op off on")
    for k in names: print(f"  {k} {summary['off'][1].get(k, 0):.3f} {summary['on'][1].get(k, 0):.3f}")


if __name__ == "__main__":
    mode, out = sys.argv[1], os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True)
    {"ident": lambda: ident(out), "tps": lambda: tps(out, int(sys.argv[3]) if len(sys.argv) > 3 else 4), "ops": lambda: ops(out)}[mode]()
