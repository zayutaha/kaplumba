#!/usr/bin/env python3
"""Spec 53 quality sweep (from spec 52 ident.py): 8 long prompts, greedy, top-5 logits per token.
Spec 49 greedy identity: usage ident.py <outdir> <label> [--bin PATH] [--verify N] [--ntok N] [--scen s1,s2,..] K=V ...
One fresh server (production env + K=V), temperature 0, --verify-rows N (default all: no adaptive verify rows), prompts:
  short   : 1 short question
  chat4   : 4-turn chat, history carried
  mid     : ~600-token code paste
  paste5k : ~5k-token code paste (slow on the base engine)
Writes <outdir>/<label>.json with the generated text and md5 per prompt."""
import os, sys, json, hashlib, time
sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/52-prefill-gpu-floor/bench")
import run as R
def main():
    a = sys.argv[1:]; out = os.path.abspath(a.pop(0)); label = a.pop(0); binp = R.BASEBIN; verify = "all"; ntok = 64; extra = {}
    scen = ["short", "chat4", "mid", "paste5k"]
    while a:
        x = a.pop(0)
        if x == "--bin": binp = a.pop(0)
        elif x == "--verify": verify = a.pop(0)
        elif x == "--ntok": ntok = int(a.pop(0))
        elif x == "--scen": scen = a.pop(0).split(",")
        else: k, v = x.split("=", 1); extra[k] = v
    os.makedirs(out, exist_ok=True); d = os.path.join(out, label); os.makedirs(d, exist_ok=True)
    # R.start reads --verify-rows auto; patch via sc args
    orig = R.start
    def start(d_, b_, e_):
        import subprocess, signal, time as T
        env = dict(os.environ, PYTHONPATH=R.sc.ROOT, **R.sc.ENGINE_ENV); env.update(e_)
        args = [R.sc.PY, "-m", "server.server", R.sc.MODEL_DIR, "--model", R.sc.MODEL_ID, "--port", str(R.PORT), "--binary", b_,
                "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384", "--kv-format", "int8",
                "--state-format", "fp32", "--verify-rows", verify]
        R.modellock.acquire(who=d_)
        try:
            srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=R.sc.ROOT, env=env, stdout=open(d_ + "/server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
            t0 = T.time()
            while True:
                try:
                    if R.get("/status").get("ready"): break
                except Exception: pass
                if srv.poll() is not None: raise RuntimeError("server died: " + open(d_ + "/server.log", errors="replace").read()[-400:])
                if T.time() - t0 > 900: R.stop(srv); raise TimeoutError("load")
                T.sleep(2)
            return srv
        except BaseException:
            R.modellock.release(); raise
    srv = start(d, binp, extra); res = {}
    try:
        def ask(msgs, n, seed=1):
            r = R.stream(srv, msgs, seed, n, True); return r
        tasks = ["Summarize in three sentences what these excerpts are about.",
                 "List every function name that appears above, in order.",
                 "Which excerpt is most likely to contain a bug, and why? Answer in two sentences.",
                 "Explain what the first excerpt does, step by step."]
        for i, (tok, salt) in enumerate([(5000, 501), (4000, 502), (3000, 503), (2000, 504), (5000, 505), (3500, 506), (1500, 507), (2500, 508)]):
            r = ask([{"role": "user", "content": R.paste(tok, salt) + "\n\n" + tasks[i % 4]}], ntok); res["q%d" % i] = r["text"]; res["q%d_usage" % i] = r["usage"]
    finally:
        R.stop(srv)
    res["md5"] = {k: hashlib.md5(json.dumps(v).encode()).hexdigest() for k, v in res.items() if not k.endswith("_usage")}
    json.dump(res, open(os.path.join(out, label + ".json"), "w"), indent=1)
    print(label, res["md5"], flush=True)
main()
