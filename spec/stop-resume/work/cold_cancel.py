"""Cold long prompt: cancel at ~half the prefill, resend identical. Does the engine keep the progress?"""
import json, http.client, time, sys
HOST, PORT = "127.0.0.1", 9321
c = http.client.HTTPConnection(HOST, PORT); c.request("GET", "/v1/models"); MODEL = json.loads(c.getresponse().read())["data"][0]["id"]
SALT = "cold-cancel-%d" % time.time()
frac = 0.5
doc = " ".join(f"Record {i}: item {i} weighs {(i*37)%101} kg at depot {i%17}." for i in range(1400))
msgs = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Doc:\n" + doc + "\n\nWhich depot has item 5? One line."}]
def run(cancel_frac=None):
    body = {"model": MODEL, "messages": msgs, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 32,
            "cache_salt": SALT, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "return_progress": True}
    conn = http.client.HTTPConnection(HOST, PORT, timeout=900)
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse(); buf = b""; last = None; usage = None; t0 = time.time()
    while True:
        ch = r.read1(4096)
        if not ch: break
        buf += ch
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1); line = ev.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            j = json.loads(line[5:])
            if j.get("prompt_progress"):
                last = j["prompt_progress"]
                if cancel_frac and last["processed"] >= cancel_frac * last["total"]:
                    r.close(); conn.close(); return ("cancelled", last, round(time.time()-t0,2))
            if j.get("usage"): usage = j["usage"]
    return ("done", usage["prompt_tokens"], usage["prompt_tokens_details"], round(time.time()-t0,2))
def purges():
    c = http.client.HTTPConnection(HOST, PORT); c.request("GET", "/status"); d = json.loads(c.getresponse().read())["cache"]["purge"]
    return (d["attempts"], d["purges"], d["busy_refusals"])
print("purges before", purges())
print(run(frac))
print("purges after cancel", purges())
time.sleep(1.5)
print("purges before resend", purges())
if len(sys.argv) > 2 and sys.argv[2] == "append":
    msgs.append({"role": "user", "content": "What is 2+2? One line."})
print(run())
