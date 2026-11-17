#!/usr/bin/env python3
"""Spec 49 greedy identity: usage ident.py <outdir> <label> [--bin PATH] [--verify N] [--ntok N] [--scen s1,s2,..] K=V ...
One fresh server (production env + K=V), temperature 0, --verify-rows N (default all: no adaptive verify rows), prompts:
  short   : 1 short question
  chat4   : 4-turn chat, history carried
  mid     : ~600-token code paste
  paste5k : ~5k-token code paste (slow on the base engine)
  paste8k : paste(8000, 200) with 2 output tokens (same run.py case-1 prompt)
  followup: run.py's 3-turn follow-up scenario for rep 1
Writes <outdir>/<label>.json with the generated text and md5 per prompt."""
import os, sys, json, hashlib, time
sys.path.insert(0, "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p2-r9b/model")
import run as R
def main():
    a = sys.argv[1:]; out = os.path.abspath(a.pop(0)); label = a.pop(0); binp = R.BASEBIN; verify = "all"; ntok = 48; extra = {}
    expert_mem = "9200M"
    scen = ["short", "chat4", "mid", "paste5k"]
    while a:
        x = a.pop(0)
        if x == "--bin": binp = a.pop(0)
        elif x == "--verify": verify = a.pop(0)
        elif x == "--ntok": ntok = int(a.pop(0))
        elif x == "--expert-memory": expert_mem = a.pop(0)
        elif x == "--scen": scen = a.pop(0).split(",")
        else: k, v = x.split("=", 1); extra[k] = v
    os.makedirs(out, exist_ok=True); d = os.path.join(out, label); os.makedirs(d, exist_ok=True)
    # R.start reads --verify-rows auto; patch via sc args
    orig = R.start
    def start(d_, b_, e_):
        import subprocess, signal, time as T
        env = dict(os.environ, PYTHONPATH=R.sc.ROOT, **R.sc.ENGINE_ENV); env.update(e_)
        args = [R.sc.PY, "-m", "server.server", R.sc.MODEL_DIR, "--model", R.sc.MODEL_ID, "--port", str(R.PORT), "--binary", b_,
                "--expert-memory", expert_mem, "--ple-memory", "25165824", "--max-context", "16384", "--kv-format", "int8",
                "--state-format", "fp32", "--verify-rows", verify]
        R.modellock.acquire(who=d_)
        try:
            srv = subprocess.Popen(["caffeinate", "-ims"] + args, cwd=R.sc.ROOT, env=env, stdout=open(d_ + "/server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
            t0 = T.time()
            while True:
                try:
                    if R.get("/status").get("ready"): break
                except Exception: pass
                if R.modellock.pressure_failed(d_ + "/server.log"): R.stop(srv); raise RuntimeError("memory pressure at load: server killed, no retry")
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
        if "short" in scen:
            r = ask([{"role": "user", "content": "Name the planets of the solar system in order."}], ntok); res["short"] = r["text"]
        if "chat4" in scen:
            m = []; txt = []
            for u in ["Write a one-paragraph explanation of how a log-structured merge tree works.", "Compare it with a B-tree in two sentences.",
                      "Give a tiny Rust struct for a key-value store API.", "List three failure modes to test."]:
                m.append({"role": "user", "content": u}); r = ask(m, ntok); m.append({"role": "assistant", "content": r["text"]}); txt.append(r["text"])
            res["chat4"] = txt
        if "mid" in scen:
            r = ask([{"role": "user", "content": R.paste(600, 31) + "\n\nDescribe in detail, as a numbered list, what each of these excerpts does."}], ntok); res["mid"] = r["text"]
        if "paste5k" in scen:
            r = ask([{"role": "user", "content": R.paste(5000, 41) + "\n\nSummarize in three sentences what these excerpts are about."}], ntok); res["paste5k"] = r["text"]
            res["paste5k_usage"] = r["usage"]; res["paste5k_ttft"] = r["ttft"]
        if "paste8k" in scen:
            r = ask([{"role": "user", "content": R.paste(8000, 201)}], 2); res["paste8k"] = r["text"]
        if "followup" in scen:
            m = [{"role": "user", "content": R.paste(420, 7001) + "\n\nSummarize in three bullet points."}]
            first = ask(m, 48, 1); m.append({"role": "assistant", "content": first["text"]}); m.append({"role": "user", "content": R.FOLLOW[0]})
            second = ask(m, 24, 2); m.append({"role": "assistant", "content": second["text"]}); m.append({"role": "user", "content": R.FOLLOW[1]})
            third = ask(m, 24, 3); res["followup"] = [first["text"], second["text"], third["text"]]
    finally:
        try:
            with open(os.path.join(out, "status-off.json"), "w") as status_file:
                json.dump(R.get("/status"), status_file, indent=1)
        except Exception as error:
            print("STATUS_CAPTURE_FAILED", repr(error), flush=True)
        R.stop(srv)
    res["md5"] = {k: hashlib.md5(json.dumps(v).encode()).hexdigest() for k, v in res.items() if not k.startswith("paste5k_")}
    json.dump(res, open(os.path.join(out, label + ".json"), "w"), indent=1)
    print(label, res["md5"], flush=True)
main()
