#!/usr/bin/env python3
"""T4a split diagnostic dump experiment. Run only through gpujob fb59."""
import glob, hashlib, importlib.machinery, importlib.util, json, os, re
import signal, subprocess, sys, time, urllib.error, urllib.request

BENCH_COMMON = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common"
sys.path.insert(0, BENCH_COMMON)
import modellock

_ldr = importlib.machinery.SourceFileLoader("splash_chat", os.path.expanduser("~/.kaplumba/bin/splash-chat"))
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("splash_chat", _ldr))
_ldr.exec_module(sc)

PORT = 19059
SPEC = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/59-followup-ttft-300ms"
OUT = os.path.join(SPEC, "evidence", "t4b1", "runs")
REFBIN = os.path.expanduser("~/.kaplumba/dev/wt-58-int/build-t6/splash")
BUILDBIN = os.path.expanduser("~/.kaplumba/dev/wt-59-fb/build-59/splash")
CORPUS = os.path.expanduser("~/.kaplumba/dev/prefill-corpus")
SRC = sorted(glob.glob(CORPUS + "/runtime/**/*.cpp", recursive=True)
             + glob.glob(CORPUS + "/runtime/**/*.hpp", recursive=True)
             + glob.glob(CORPUS + "/runtime/**/*.metal", recursive=True))
SERVER_ROOT = os.environ.get("SPLASH_SERVER_ROOT") or "/Users/zayaantaha/.kaplumba/dev/wt-59-fb"
PRESET = "greedy"
P0 = None
DUMP_ROOT = None


def post(path, body, timeout=60):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path, timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def start(case_dir, binary, typeahead):
    os.makedirs(case_dir, exist_ok=True)
    log = open(os.path.join(case_dir, "server.log"), "w")
    env = os.environ.copy(); env.update(sc.ENGINE_ENV); env["PYTHONPATH"] = SERVER_ROOT
    env.pop("SPLASH_TYPEAHEAD", None)
    if DUMP_ROOT and typeahead:
        dump_dir = os.path.join(DUMP_ROOT, os.path.basename(case_dir))
        os.makedirs(dump_dir, exist_ok=True)
        env["SPLASH_PREFILL_DUMP"] = dump_dir
        env["SPLASH_PREFILL_DUMP_PROMPT_TOKENS"] = "802"
    else:
        env.pop("SPLASH_PREFILL_DUMP", None)
        env.pop("SPLASH_PREFILL_DUMP_PROMPT_TOKENS", None)
    if typeahead: env["SPLASH_TYPEAHEAD"] = "1"
    argv = ["/usr/bin/lockf", "-k", "-t", "0", sc.LOCK, sc.PY, "-m", "server.server",
        sc.MODEL_DIR, "--model", sc.MODEL_ID, "--port", str(PORT), "--binary", binary,
        "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "16384",
        "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
    modellock.acquire(who="fb59-t3b0")
    srv = subprocess.Popen(["caffeinate", "-ims"] + argv, cwd=SERVER_ROOT, env=env,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    began = time.monotonic(); print("loading " + os.path.basename(case_dir), flush=True)
    try:
        while True:
            try:
                if get("/status").get("ready"): break
            except Exception: pass
            if modellock.pressure_failed(os.path.join(case_dir, "server.log")):
                raise RuntimeError("memory pressure at load")
            if srv.poll() is not None:
                raise RuntimeError("server died: " + open(os.path.join(case_dir, "server.log"), errors="replace").read()[-800:])
            if time.monotonic() - began > 900: raise TimeoutError("model load > 15 min")
            time.sleep(2)
    except BaseException:
        stop(srv, log); raise
    print("ready %.1fs" % (time.monotonic() - began), flush=True)
    return srv, log


def stop(srv, log):
    try:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            try: srv.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(srv.pid, signal.SIGKILL); srv.wait(timeout=30)
    finally:
        log.close(); modellock.release()


def request(messages, max_tokens, private_prefill=False, prefill_tokens=None):
    body = {"model": sc.MODEL_ID, "messages": messages, "max_tokens": max_tokens,
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}, **sc.PRESETS[PRESET]}
    body["reasoning_effort"] = "none"
    if private_prefill:
        body["_splash_prefill_only"] = True
        body["_splash_prefill_tokens"] = prefill_tokens
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; pieces = []; usage = None
    try:
      response_ctx=urllib.request.urlopen(req, timeout=1800)
    except urllib.error.HTTPError as error:
      raise RuntimeError("HTTP %d %s" % (error.code,error.read().decode("utf-8","replace")))
    with response_ctx as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            ev = json.loads(line[5:]); usage = ev.get("usage") or usage
            if "error" in ev: raise RuntimeError("server error " + repr(ev["error"]))
            for choice in ev.get("choices") or []:
                delta = choice.get("delta") or {}; txt = delta.get("content") or delta.get("reasoning_content")
                if txt:
                    if first is None: first = time.monotonic() - t0
                    if delta.get("content"): pieces.append(delta["content"])
    return {"ttft_ms": first * 1000 if first is not None else None,
        "wall_s": time.monotonic() - t0, "text": "".join(pieces), "usage": usage or {},
        "returned_any_content": bool(pieces)}


def turn1_user():
    import random
    rnd = random.Random("t3a-turn1"); out=[]; n=0; target=int(415*3.4)
    for _ in range(10000):
        path=SRC[rnd.randrange(len(SRC))]; lines=open(path, errors="replace").read().splitlines()
        for line in lines[rnd.randrange(max(1,len(lines))):]:
            out.append(line); n += len(line)+1
            if n >= target: break
        if n >= target: break
    return "\n".join(out)[:target] + "\n\nSummarize the following code excerpts in three bullet points."


def followup():
    words=[]
    for path in SRC:
        words.extend(re.findall(r"\S+", open(path, errors="replace").read()))
        if len(words) >= 205: break
    return " ".join(words[:200]) + "\n\nWhat would you change first?"


def messages_for(history, text): return history + [{"role":"user", "content":text}]


def exact_prompt_tokens(messages):
    body={"model":sc.MODEL_ID,"messages":messages,"max_tokens":48,
        "chat_template_kwargs":{"enable_thinking":False},**sc.PRESETS[PRESET],
        "reasoning_effort":"none","_splash_token_ids":True}
    return post("/apply-template", body, timeout=120)["prompt_tokens"]


def run_case(rep, name, d, sabotage=False, binary=BUILDBIN, enabled=True):
    global P0
    suffix="_sabotage" if os.environ.get("T3B0_SABOTAGE")=="1" else ""
    case_dir=os.path.join(OUT, f"rep{rep}_{name}{suffix}"); srv,log=start(case_dir,binary,enabled)
    try:
        history=[{"role":"user","content":turn1_user()}]
        turn1=request(history,96); history.append({"role":"assistant","content":turn1["text"]})
        time.sleep(1)
        real_text=followup(); baseline_case=name.startswith("S0")
        full_tokens=(exact_prompt_tokens(messages_for(history,real_text))
                     if enabled and not baseline_case else [])
        baseline=request(messages_for(history,real_text),48) if baseline_case else None
        failure=None
        if baseline:
            usage=baseline["usage"]; P0=(usage.get("prompt_tokens_details") or {}).get("cached_tokens",0)
            real=baseline
        else:
            if name == "S4_lastword":
                d=max(1,len(full_tokens)-P0-5)
            else:
                pass
            count=P0+d
            partial_tokens=full_tokens[:count]
            if sabotage:
                # Corrupt the last supplied token while keeping its length.
                partial_tokens=partial_tokens[:-1]+[(partial_tokens[-1]+1)]
            hidden=request(messages_for(history,real_text),1,private_prefill=True,
                           prefill_tokens=partial_tokens)
            time.sleep(1)
            try:
                real=request(messages_for(history,real_text),48)
            except Exception as error:
                failure=str(error)
                real={"ttft_ms":None,"wall_s":None,"text":"","usage":{}}
        prompt=real["usage"].get("prompt_tokens")
        cached=(real["usage"].get("prompt_tokens_details") or {}).get("cached_tokens",0)
        result={"rep":rep,"split":name+suffix,"d":d,"p0":P0,"target_end":P0+d if d else None,
            "cut_end":(count if not baseline_case else None),"partial_text_chars":None,
            "full_prompt_tokens":len(full_tokens),"real":{"ttft_ms":real["ttft_ms"],"wall_s":real["wall_s"],
            "text":real["text"],"answer_md5":hashlib.md5(real["text"].encode()).hexdigest() if not failure else None,
            "answer_token_ids":None,"prompt_tokens":prompt,"cached_tokens":cached},
            "hidden":{"ttft_ms":hidden["ttft_ms"],"wall_s":hidden["wall_s"],
            "had_content":hidden["returned_any_content"],"usage":hidden["usage"]} if not baseline_case else None,
            "failure":failure,"server_log":os.path.basename(case_dir)+"/server.log"}
        with open(os.path.join(case_dir,"result.json"),"w") as f: json.dump(result,f,indent=1)
        print(f"rep{rep} {name:10s} answer {result['real']['answer_md5']} TTFT {real['ttft_ms']} cached {cached} partial {result['cut_end']}",flush=True)
        return result
    finally: stop(srv,log)


def main():
    global OUT,P0,DUMP_ROOT
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default=OUT); ap.add_argument("--only",default="all"); ap.add_argument("--reps",type=int,default=1); ap.add_argument("--reference-check",action="store_true"); ap.add_argument("--dump-root"); ap.add_argument("--flag-off-check",action="store_true")
    a=ap.parse_args(); OUT=a.out; DUMP_ROOT=a.dump_root; os.makedirs(OUT,exist_ok=True)
    cases=[("S0",0), ("S1_d32",32), ("S1_d96",96), ("S2_d64",64),
        ("S2_d128",128), ("S3_d37",37), ("S4_lastword",None), ("S5_d382",382)]
    selected = set(a.only.split(",")) if a.only != "all" else None
    results=[]
    for rep in range(1,a.reps+1):
        if selected is not None and "S0" not in selected:
            try:
                previous=json.load(open(os.path.join(OUT,"raw_results.json")))
                P0=next(r["p0"] for r in previous if r["rep"]==rep and r["split"]=="S0")
            except (OSError,StopIteration,KeyError,TypeError):
                try:
                    prior=json.load(open(os.path.join(OUT,f"rep{rep}_S0","result.json")))
                    P0=prior["p0"]
                except (OSError,KeyError,TypeError):
                    raise RuntimeError("run S0 first so this split has a measured P0")
        for name,d in cases:
            if selected is not None and name not in selected: continue
            result=run_case(rep,name,d or 0)
            if name=="S4_lastword":
                # Current layout has one word cut before end; derive actual token offset.
                result["d_actual"]=result["cut_end"]-result["p0"]
            results.append(result)
    with open(os.path.join(OUT,"raw_results.json"),"w") as f: json.dump(results,f,indent=1)
    if a.reference_check:
        off=run_case(0,"S0_flagoff",0,binary=BUILDBIN,enabled=False)
        ref=run_case(0,"S0_reference",0,binary=REFBIN,enabled=False)
        check={"flag_off":off,"reference":ref,"md5_equal":off["real"]["answer_md5"]==ref["real"]["answer_md5"]}
        with open(os.path.join(OUT,"flag_off_reference.json"),"w") as f: json.dump(check,f,indent=1)
        print("flag-off/reference md5",off["real"]["answer_md5"],ref["real"]["answer_md5"],"equal",check["md5_equal"],flush=True)
    if a.flag_off_check:
        off=run_case(0,"S0_flagoff",0,binary=BUILDBIN,enabled=False)
        print("flag-off md5",off["real"]["answer_md5"],flush=True)
    print("wrote",os.path.join(OUT,"raw_results.json"),flush=True)

if __name__=="__main__": main()
