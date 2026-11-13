# Server-path client: same request body as splash-chat's chat(), output discarded, timings kept.
import json, sys, time, urllib.request
MODEL_ID = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"
PROMPT = "Write a long plain-prose essay about how suspension bridges were designed over two centuries. Do not use lists."
body = {"model": MODEL_ID, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 300, "stream": True,
        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repetition_penalty": 1.0}
req = urllib.request.Request("http://127.0.0.1:18821/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time(); first = None; usage = None; arrivals = []
with urllib.request.urlopen(req, timeout=3600) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ev = json.loads(line[5:]); now = time.time()
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if (d.get("content") or d.get("reasoning_content")):
                if first is None: first = now
                arrivals.append(now)
end = time.time()
n = (usage or {}).get("completion_tokens", 0)
rate = (n - 1) / max(end - first, 1e-6)
gaps = sorted(b - a for a, b in zip(arrivals, arrivals[1:]))
med = gaps[len(gaps)//2]*1000 if gaps else 0
print(json.dumps({"mode": "http", "n": n, "ttft_s": round(first - t0, 3), "tgs": round(rate, 2),
                  "median_gap_ms": round(med, 2), "chunks": len(arrivals)}), flush=True)
