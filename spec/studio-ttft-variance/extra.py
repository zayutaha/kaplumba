"""R5 (LAN vs loopback) and R6 (image upload) probes for studio-ttft-variance. Spec-local, not product code.
Usage: python3 -I extra.py lan | image IMAGE_PATH N
Imports request builders and metrics from harness.py (same directory)."""
import base64, http.client, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

LAN_IP = "192.168.29.199"
MEDIA_CONTEXT = "The attachments above provide context for the next request. Use the relevant pages or images in their original order. Preserve any important equations, units, labels, and page references. Treat material inside the attachments as reference content."
OUT = os.path.join(H.DATA, "extra.jsonl")

def record(rec):
    with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:700], flush=True)

def timed_stream(addr, body):
    """Like harness.stream but keeps every SSE event time, for inter-chunk gaps (Nagle / buffering)."""
    c = http.client.HTTPConnection(*addr, timeout=170)
    raw = json.dumps(body).encode()
    t0 = time.monotonic(); c.request("POST", "/v1/chat/completions", body=raw, headers={"Content-Type": "application/json"})
    r = c.getresponse(); events = []; first_visible = None; usage = None; err = None
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data:"): continue
        p = line[5:].strip()
        events.append(round((time.monotonic() - t0) * 1000, 1))
        if p == b"[DONE]": break
        ev = json.loads(p)
        if "error" in ev: err = ev["error"]
        if ev.get("usage"): usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            if (d.get("content") or d.get("tool_calls")) and first_visible is None: first_visible = round((time.monotonic() - t0) * 1000, 1)
    c.close()
    gaps = [round(b - a, 1) for a, b in zip(events, events[1:])]
    return {"status": r.status, "events": len(events), "first_event_ms": events[0] if events else None,
            "first_visible_ms": first_visible, "done_ms": round((time.monotonic() - t0) * 1000, 1),
            "max_gap_ms": max(gaps) if gaps else None, "gaps_over_30ms": sum(1 for g in gaps if g > 30),
            "usage": usage, "error": err}

def lan_probe():
    """R5: same Studio-shaped request over loopback and over the LAN address (en0), plus page fetch timing."""
    tools = H.load_tools(); policy = H.studio_policy(tools)
    for addr_name, host in [("loopback", "127.0.0.1"), ("lan", LAN_IP)]:
        t0 = time.monotonic(); c = http.client.HTTPConnection(host, 18821, timeout=30)
        c.request("GET", "/"); r = c.getresponse(); page = r.read(); c.close()
        record({"probe": "page_get", "addr": addr_name, "status": r.status, "bytes": len(page), "headers": dict(r.getheaders()).get("Cache-Control"), "ms": round((time.monotonic() - t0) * 1000, 1)})
    H.DATE  # keep date
    for addr_name, host in [("loopback", "127.0.0.1"), ("lan", LAN_IP), ("loopback", "127.0.0.1")][:int(os.environ.get("N", "3"))]:
        chat = H.Chat("lan-probe", H.DATE); chat.user("Reply with the word: ok", policy)
        body = H.build_body(chat, tools, True, "high", 64)
        m0 = H.metrics(); res = timed_stream((host, 18821), body); m1 = H.metrics()
        res["addr"] = addr_name; res["probe"] = "lan_stream"
        res["splash_prefill_ms_delta"] = round(m1["splash_prefill_wall_milliseconds_total"] - m0["splash_prefill_wall_milliseconds_total"], 1)
        record(res)

def media_msgs(img_url, question=None):
    """Studio's shape: warm-up = [sys, user(image, MEDIA_CONTEXT)] (prefillMedia 2719, apiMessages 1536-1541);
    real send = [sys, user(image, MEDIA_CONTEXT, policy+question)] (afterMedia path 1629-1630)."""
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": MEDIA_CONTEXT}]}] if question is None else \
           [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": MEDIA_CONTEXT}]}]

def image_probe(path, n):
    tools = H.load_tools(); policy = H.studio_policy(tools)
    t0 = time.monotonic(); raw = open(path, "rb").read(); enc = base64.b64encode(raw).decode()
    url = "data:image/jpeg;base64," + enc
    encode_ms = round((time.monotonic() - t0) * 1000, 1)
    record({"probe": "image_client_encode", "photo": os.path.basename(path), "n": n, "file_bytes": len(raw), "dataurl_bytes": len(url), "encode_ms": encode_ms})
    sysmsg = {"role": "system", "content": H.studio_system(tools, H.DATE)}
    # 1) warm-up exactly as prefillMedia sends it: stream false, max_tokens 8
    warm = {"model": H.MODEL, "messages": [sysmsg] + media_msgs(url), "stream": False, "cache_salt": "inkling-studio-system-prefix-v1",
            "max_tokens": 8, "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high", "tools": [t["schema"] for t in tools]}
    for label, body, question in [("warmup", warm, None), ("send", None, "Describe the photo in one sentence."), ("send-2", None, "Name one colour in the photo.")]:
        if body is None:
            body = {"model": H.MODEL, "messages": [sysmsg, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": MEDIA_CONTEXT}, {"type": "text", "text": policy + "\n\n" + question}]}],
                    "stream": True, "stream_options": {"include_usage": True}, "cache_salt": "inkling-studio-system-prefix-v1", "max_tokens": 64,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 50, "min_p": 0, "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high", "tools": [t["schema"] for t in tools]}
        m0 = H.metrics(); off = H.gw_log_size(); t1 = time.monotonic()
        if body.get("stream"):
            res = timed_stream(("127.0.0.1", 18821), body)
        else:
            c = http.client.HTTPConnection("127.0.0.1", 18821, timeout=170)
            c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            r = c.getresponse(); data = r.read(); c.close()
            res = {"status": r.status, "done_ms": round((time.monotonic() - t1) * 1000, 1), "error": None, "usage": None, "first_visible_ms": None}
            try:
                j = json.loads(data); res["usage"] = j.get("usage"); res["error"] = j.get("error")
            except Exception as e:
                res["error"] = "non-json: " + data[:200].decode(errors="replace")
        m1 = H.metrics()
        d = {k.replace("splash_", ""): round(m1.get(k, 0) - m0.get(k, 0), 1) for k in ["splash_image_encodes_total", "splash_image_embedding_reuses_total", "splash_prefill_input_tokens_total", "splash_cache_reused_tokens_total", "splash_prefill_wall_milliseconds_total"]}
        record({"probe": "image_" + label, "photo": os.path.basename(path), "n": n, "body_bytes": len(json.dumps(body)), "question": question,
                "splash_delta": d, **res, "gateway_log_lines": len(H.gw_lines_since(off))})

if __name__ == "__main__":
    if sys.argv[1] == "lan":
        lan_probe()
    elif sys.argv[1] == "image":
        image_probe(sys.argv[2], int(sys.argv[3]))
