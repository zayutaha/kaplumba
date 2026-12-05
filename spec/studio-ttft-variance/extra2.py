"""R7 probes (long prompts, image follow-ups, image resolution sweep). Spec-local, not product code.
Usage (each call = one locked batch, <=3 live requests):
  python3 -I extra2.py prefill SIZE_TOKENS cold|warm
  python3 -I extra2.py imgchat PHOTO STEP        STEP = first (warm-up + first turn + follow-up 1) | rest (follow-ups 2,3)
  python3 -I extra2.py imgres PHOTO_SCALED_FILE LABEL
Records go to data/r7.jsonl. Images used are scaled copies kept in SCRATCH (not in the repo)."""
import json, os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import extra as E

SCRATCH = os.environ.get("SCRATCH", "/private/tmp/claude-501/-Users-zayaantaha-coding-kaplumba/b643ce9a-08df-48a0-9d5a-a64b857dc000/scratchpad")
STATE = os.path.join(SCRATCH, "r7-state"); os.makedirs(STATE, exist_ok=True)
OUT = os.path.join(H.DATA, "r7.jsonl")

def rec(r):
    with open(OUT, "a") as f: f.write(json.dumps(r) + "\n")
    print(json.dumps(r)[:900], flush=True)

def first_any(addr, body):
    """Time to the first delta of ANY kind (reasoning or content or tool call): the user-facing TTFT."""
    import http.client
    c = http.client.HTTPConnection(*addr, timeout=170)
    t0 = time.monotonic(); c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = c.getresponse(); out = {"status": r.status, "first_any_ms": None, "first_reasoning_ms": None, "first_content_ms": None, "usage": None, "text": "", "reasoning": "", "error": None}
    ms = lambda: round((time.monotonic() - t0) * 1000, 1)
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data:"): continue
        p = line[5:].strip()
        if p == b"[DONE]": break
        ev = json.loads(p)
        if "error" in ev: out["error"] = ev["error"]
        if ev.get("usage"): out["usage"] = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                out["reasoning"] += rc
                if out["first_reasoning_ms"] is None: out["first_reasoning_ms"] = ms()
            if d.get("content"):
                out["text"] += d["content"]
                if out["first_content_ms"] is None: out["first_content_ms"] = ms()
            if (rc or d.get("content") or d.get("tool_calls")) and out["first_any_ms"] is None: out["first_any_ms"] = ms()
    out["done_ms"] = ms(); c.close()
    return out

def splash_delta(m0, m1):
    keys = {"prefill_tokens": "splash_prefill_input_tokens_total", "reused": "splash_cache_reused_tokens_total",
            "prefill_ms": "splash_prefill_wall_milliseconds_total", "img_encodes": "splash_image_encodes_total",
            "img_reuses": "splash_image_embedding_reuses_total"}
    return {k: round(m1.get(v, 0) - m0.get(v, 0), 1) for k, v in keys.items()}

def send(label, body, extra=None):
    m0 = H.metrics(); off = H.gw_log_size()
    res = first_any(("127.0.0.1", 18821), body)
    m1 = H.metrics()
    usage = res["usage"] or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    r = {"label": label, "prompt_tokens": usage.get("prompt_tokens"), "cached_tokens": cached,
         "new_tokens": (usage.get("prompt_tokens") or 0) - (cached or 0) if usage else None,
         "first_any_ms": res["first_any_ms"], "first_reasoning_ms": res["first_reasoning_ms"], "first_content_ms": res["first_content_ms"],
         "done_ms": res["done_ms"], "status": res["status"], "error": res["error"], "body_bytes": len(json.dumps(body)),
         "splash": splash_delta(m0, m1), "gateway_log_lines": len(H.gw_lines_since(off)), "reply": res["text"][:160], "reasoning_full": res["reasoning"]}
    if extra: r.update(extra)
    rec(r)
    return r

def long_user_text(size, nonce):
    """About `size` tokens of user text (Studio's chat text), deterministic from nonce."""
    rng = random.Random(nonce)
    parts = [f"Session {nonce}. Read these records and answer the question at the end."]
    chars = size * 4
    i = 0
    while sum(map(len, parts)) < chars:
        i += 1
        parts.append(f"Record {i}: station {chr(65 + rng.randrange(26))}{rng.randrange(97)} logged reading {rng.randrange(9973)} at {rng.randrange(24)}:{rng.randrange(60):02d}, status {rng.choice(['nominal','degraded','offline','calibrating'])}.")
    parts.append("Question: what is the reading of record 7?")
    return " ".join(parts)

def prefill(size, mode):
    tools = H.load_tools(); policy = H.studio_policy(tools)
    sp = os.path.join(STATE, f"prefill-{size}.json")
    if mode == "cold" or not os.path.exists(sp):
        nonce = f"n{random.randrange(10**9)}"; json.dump({"nonce": nonce}, open(sp, "w"))
    nonce = json.load(open(sp))["nonce"]
    chat = H.Chat(f"prefill-{size}-{mode}", H.DATE); chat.user(long_user_text(size, nonce), policy)
    body = H.build_body(chat, tools, True, "high", 1)   # max_tokens 1: TTFT = prefill + first token
    send(f"prefill target={size} {mode}", body, {"target_tokens": size, "mode": mode})

def image_url(path):
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()

def load_chat(name):
    p = os.path.join(STATE, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None

def imgchat(photo, step):
    """Image in the first user turn, then three follow-ups (Studio history shape, replayed via saved state)."""
    tools = H.load_tools(); policy = H.studio_policy(tools)
    name = "imgchat-" + os.path.basename(photo).split(".")[0]
    sysmsg = {"role": "system", "content": H.studio_system(tools, H.DATE)}
    qs = ["Describe the photo in one sentence.", "What is the main colour?", "Is there any text or a person in it?", "Summarise what we discussed in one line."]
    if step == "first":
        url = image_url(photo)
        warm = {"model": H.MODEL, "messages": [sysmsg, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": E.MEDIA_CONTEXT}]}],
                "stream": False, "cache_salt": "inkling-studio-system-prefix-v1", "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high", "tools": [t["schema"] for t in tools]}
        m0 = H.metrics(); t0 = time.monotonic()
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", 18821, timeout=170); c.request("POST", "/v1/chat/completions", body=json.dumps(warm).encode(), headers={"Content-Type": "application/json"})
        r = c.getresponse(); data = r.read(); c.close(); m1 = H.metrics()
        try: wj = json.loads(data); werr = wj.get("error"); wusage = wj.get("usage")
        except Exception: werr = data[:200].decode(errors="replace"); wusage = None
        rec({"label": "warmup (non-stream, max 8, as prefillMedia)", "status": r.status, "error": werr, "usage": wusage, "wall_ms": round((time.monotonic() - t0) * 1000, 1), "splash": splash_delta(m0, m1), "body_bytes": len(json.dumps(warm))})
        chat = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": E.MEDIA_CONTEXT}, {"type": "text", "text": policy + "\n\n" + qs[0]}]}]
        json.dump({"msgs": chat, "url_sha": H.sha8(url)}, open(os.path.join(STATE, name + ".json"), "w"))
        turns = [0, 1]
    else:
        turns = [2, 3]
    st = load_chat(name)
    msgs = st["msgs"]
    for t in turns:
        if t > 0:
            msgs = msgs + [{"role": "system", "content": policy}, {"role": "user", "content": qs[t]}]
        body = {"model": H.MODEL, "messages": [sysmsg] + msgs, "stream": True, "stream_options": {"include_usage": True}, "cache_salt": "inkling-studio-system-prefix-v1",
                "max_tokens": 96, "temperature": 1.0, "top_p": 1.0, "top_k": 50, "min_p": 0, "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high", "tools": [x["schema"] for x in tools]}
        r = send(f"{name} turn {t+1} ({'image first turn' if t == 0 else 'follow-up'})", body, {"turn": t + 1, "chat": name})
        reply = {"role": "assistant", "content": r["reply"]}
        if r.get("reasoning_full"): reply["reasoning_content"] = r["reasoning_full"]
        msgs = msgs + [reply]
        st["msgs"] = msgs; json.dump(st, open(os.path.join(STATE, name + ".json"), "w"))

def imgres(path, label):
    """Image-token count and prefill cost for a resolution (single-turn, max_tokens 1)."""
    tools = H.load_tools(); policy = H.studio_policy(tools)
    sysmsg = {"role": "system", "content": H.studio_system(tools, H.DATE)}
    content = [{"type": "text", "text": "Describe the photo in one word."}]
    if path != "none":
        content = [{"type": "image_url", "image_url": {"url": image_url(path)}}] + content
    body = {"model": H.MODEL, "messages": [sysmsg, {"role": "user", "content": content}],
            "stream": True, "stream_options": {"include_usage": True}, "cache_salt": "inkling-studio-system-prefix-v1", "max_tokens": 1,
            "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high", "tools": [x["schema"] for x in tools]}
    rec_extra = {"label_res": label, "file_bytes": os.path.getsize(path) if path != "none" else 0}
    send(f"imgres {label}", body, rec_extra)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prefill": prefill(int(sys.argv[2]), sys.argv[3])
    elif cmd == "imgchat": imgchat(sys.argv[2], sys.argv[3])
    elif cmd == "imgres": imgres(sys.argv[2], sys.argv[3])
