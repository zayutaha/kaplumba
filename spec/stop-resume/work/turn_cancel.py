"""Cold conversation; cancel the newest turn mid-prefill (past the turn boundary); send a different message.
Expect: reuse up to the previous message (turn boundary), and the cancelled turn's KV trimmed."""
import json, http.client, time, sys, urllib.request
HOST, PORT = "127.0.0.1", 9321
c = http.client.HTTPConnection(HOST, PORT); c.request("GET", "/v1/models"); MODEL = json.loads(c.getresponse().read())["data"][0]["id"]
SALT = "turn-cancel-%d" % time.time()
doc = " ".join(f"Record {i}: item {i} weighs {(i*37)%101} kg at depot {i%17}." for i in range(900))
newq = "Now read this second log and summarise it: " + " ".join(f"Entry {i}: valve {i%9} at {(i*13)%97} psi." for i in range(1200))
history = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Doc:\n" + doc}, {"role": "assistant", "content": "Noted."}]
def status():
    d = json.load(urllib.request.urlopen(f"http://{HOST}:{PORT}/status")); return d["kv"]["pages_cache"], d["state"]["entries"]
def run(msgs, cancel_frac=None):
    body = {"model": MODEL, "messages": msgs, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 16,
            "cache_salt": SALT, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "return_progress": True}
    conn = http.client.HTTPConnection(HOST, PORT, timeout=900)
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse(); buf = b""; last = usage = None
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
                    r.close(); conn.close(); return ("cancelled", last)
            if j.get("usage"): usage = j["usage"]
    return ("done", usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens_details"].get("state_source"))
# where does the latest turn open? (token count of history alone, rendered)
def count(msgs):
    b = {"model": MODEL, "messages": msgs, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "_splash_token_ids": True}
    c = http.client.HTTPConnection(HOST, PORT, timeout=120); c.request("POST", "/apply-template", json.dumps(b), {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read()); return len(r["prompt_tokens"]) if "prompt_tokens" in r else None
print("history tokens ~", count(history + [{"role": "user", "content": "x"}]))
p0 = status()
print(run(history + [{"role": "user", "content": newq}], float(sys.argv[1]) if len(sys.argv) > 1 else 0.9))
time.sleep(2); p1 = status(); print("pages_cache/states before", p0, "after cancel", p1)
print(run(history + [{"role": "user", "content": "Which depot has item 5? One line."}]))
