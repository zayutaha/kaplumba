"""spec 100 T3: record hidden + routes + predictor traces for one prompt set. usage: record.py <outdir> train|test <splash-bin>"""
import importlib.machinery, importlib.util, json, time, urllib.request, os, sys
out, which, binp = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
P = {"train": ["Explain how a hash map works, with an example in Python.", "Write a short story about a lighthouse keeper.",
               "What caused the French Revolution? Be concise.", "Give me a 3-day workout plan for beginners.",
               "Translate 'good morning, how are you' into Spanish, French and German and explain the grammar.",
               "Solve: a train leaves at 3pm at 80 km/h, another at 4pm at 100 km/h. When does the second catch up?"],
     "test":  ["Explain how TCP congestion control works.", "Write a poem about autumn rain.",
               "Summarize the causes of World War I.", "Suggest a vegetarian dinner menu with recipes.",
               "What is the difference between a virus and a bacterium?", "Write a Rust function that reverses a linked list."]}[which]
p = os.path.expanduser("~/.kaplumba/bin/splash-chat-s93")
sc = importlib.util.module_from_spec(importlib.util.spec_from_loader("sc", importlib.machinery.SourceFileLoader("sc", p))); sc.__spec__.loader.exec_module(sc)
sc.BIN = binp
sc.ENGINE_ENV.update({"SPLASH_HIDDEN_TRACE": out + "/hidden", "SPLASH_HIDDEN_TRACE_LIMIT_BYTES": "4000000000",
                      "SPLASH_MOE_TRACE": out + "/routes.jsonl", "SPLASH_MOE_TRACE_LIMIT_BYTES": "4000000000",
                      "SPLASH_EXPERT_PREDICTOR_TRACE": out + "/pred.jsonl", "SPLASH_EXPERT_PREDICTOR_TRACE_LIMIT_BYTES": "4000000000"})
port = 18893; srv = sc.start_server(port, 16384)
try:
    for q in P:
        body = dict(model=sc.MODEL_ID, messages=[{"role": "user", "content": q}], max_tokens=192, stream=True,
                    stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False}, **sc.PRESETS["nothink"])
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        n = 0; t0 = time.time()
        for line in urllib.request.urlopen(req, timeout=900):
            line = line.decode().strip()
            if line.startswith("data:") and not line.endswith("[DONE]"):
                d = json.loads(line[5:]); n = (d.get("usage") or {}).get("completion_tokens", n)
        print(f"{which} Q: {q[:40]} tokens {n} {time.time()-t0:.0f}s", flush=True)
finally:
    sc.stop_server(srv)
