"""Spec-local TTFT probe for studio-ttft-variance (T2/T3). Not product code.

Replays Studio-shaped chat requests against the live gateway (127.0.0.1:18821) and reads
Splash counters from 127.0.0.1:9321/metrics before/after each request for prefill vs reuse.
Usage: python3 -I harness.py BATCH_NAME   (appends JSON lines to data/samples.jsonl)
Batches are defined at the bottom. Each batch sends at most 3 requests (AGENTS lock rule).
"""
import base64, datetime, hashlib, http.client, json, os, struct, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
GW = ("127.0.0.1", 18821)
SPLASH = ("127.0.0.1", 9321)
GW_LOG = os.path.expanduser("~/.kaplumba/bin/studio-model-manager-gateway.log")
MODEL = "local/inkling-2-mini"
COUNTERS = ["splash_prefill_input_tokens_total", "splash_cache_reused_tokens_total",
            "splash_prefill_wall_milliseconds_total", "splash_decode_output_tokens_total",
            "splash_cache_hits_total", "splash_cache_cold_misses_total",
            "splash_scheduler_prefill_rows_total", "splash_scheduler_decode_batches_total",
            "splash_image_encodes_total", "splash_image_embedding_reuses_total",
            "splash_requests_submitted_total", "splash_requests_completed_total"]

# ---- Studio prompt text, copied from studio.html studioSystemPrompt() (lines 1584-1594) and
# studioControlPolicy() (1573-1583). Verified by hash against the gateway trace (see notes).
P_HONOR = ("Honor the requested format. Default to Markdown and use headings or lists where helpful. "
           "Write LaTeX math as $E=mc^2$ inline, or between separate $$ lines with blank lines around the display. "
           "Keep inline math on one line. Use dollar delimiters only for math and keep math out of backticks and code blocks.")
P_SEARCH = ["For academic questions, including attachments, use find_urls and read_page before answering, even with Search off. Explain each step. Ask to enable search if unavailable. Otherwise search for recent or uncertain facts. Verify snippets with read_page and cite pages you read.",
            "Choose find_urls mode by intent, even through typos. For thorough research, call find_urls first with mode deep and 3–4 distinct queries. To ask about scope, send clarification instead of queries. Continue deep research when the user answers your scope question. Use quick for routine lookups."]
P_DISPLAY = "Keep worked solutions and long guides in Markdown. Use visuals where helpful: charts for trends or exact-value tables, diagrams for connections, svg-drawing for spatial illustrations, structured-guides for short checklists or choices. Call read_skill for the matching schema. Give each visual one purpose, short labels and essential data. Put overflow in Markdown."
P_TOOLS = "Use Python or terminal for computation. Access user files only when asked."

def http_json(addr, method, path, body=None, timeout=30):
    c = http.client.HTTPConnection(*addr, timeout=timeout)
    c.request(method, path, body=json.dumps(body) if body is not None else None,
              headers={"Content-Type": "application/json"})
    r = c.getresponse(); data = r.read(); c.close()
    return r.status, json.loads(data or b"{}")

def metrics():
    c = http.client.HTTPConnection(*SPLASH, timeout=10)
    c.request("GET", "/metrics"); text = c.getresponse().read().decode(); c.close()
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in COUNTERS:
            out[parts[0]] = float(parts[1])
    return out

def load_tools():
    _, d = http_json(GW, "GET", "/studio/tools")
    tools = d["tools"]
    for t in tools:  # toolSchemas() in studio.html:1471-1482 (find_urls gets extra params)
        if t["name"] == "find_urls":
            fn = t["schema"]["function"]
            props = dict(fn["parameters"]["properties"])
            props["mode"] = {"type": "string", "enum": ["quick", "deep"], "description": "Choose quick for a lookup or deep for thorough web research. Set the mode in your first tool round."}
            props["clarification"] = {"type": "string", "description": "For deep mode, send one scope question here instead of queries if you need an answer before researching."}
            t["schema"] = {**t["schema"], "function": {**fn, "parameters": {**fn["parameters"], "properties": props}}}
    return tools

def studio_system(tools, date):
    groups = {t["group"] for t in tools}
    parts = [P_HONOR]
    if "search" in groups: parts += P_SEARCH
    if "display" in groups: parts.append(P_DISPLAY)
    if "tools" in groups: parts.append(P_TOOLS)
    parts.append("Today's date is " + date + ".")
    return "\n\n".join(parts)

def studio_policy(tools):
    display = ", ".join(t["name"] for t in tools if t["group"] == "display")
    return ("The display tools (" + display + ") are always available.") if display else ""

def sha8(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]

def png_data_url(w=64, h=64):
    raw = b"".join(b"\x00" + bytes([(x * 4) % 256, (y * 4) % 256, 128]) * 1 for y in range(h) for x in range(w))
    raw = b"".join(b"\x00" + b"".join(bytes([(x * 4) % 256, (y * 4) % 256, 128]) for x in range(w)) for y in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()

class Chat:
    """Holds the Studio-side message list for one chat (msgs as apiMessages would emit them)."""
    def __init__(self, name, date):
        self.name, self.date, self.msgs = name, date, []
    def user(self, text, policy, image=None):
        content = text if image is None else [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": image}}]
        out = []
        if policy: out.append({"role": "system", "content": policy})
        out.append({"role": "user", "content": content})
        self.msgs += out

def build_body(chat, tools, think, effort, max_tokens):
    msgs = [{"role": "system", "content": studio_system(tools, chat.date)}] + chat.msgs
    body = {"model": MODEL, "messages": msgs, "stream": True, "stream_options": {"include_usage": True},
            "cache_salt": "inkling-studio-system-prefix-v1",
            "temperature": 1.0, "top_p": 1.0, "top_k": 50, "min_p": 0, "repetition_penalty": 1,
            "presence_penalty": 0, "frequency_penalty": 0, "penalty_last_n": 64, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": effort or "high"}
    if tools: body["tools"] = [t["schema"] for t in tools]
    return body

def stream(addr, body, timeout=170):
    """Returns dict with wall-clock offsets (ms from send) and the assembled reply."""
    c = http.client.HTTPConnection(*addr, timeout=timeout)
    raw = json.dumps(body).encode()
    t0 = time.monotonic()
    c.request("POST", "/v1/chat/completions", body=raw, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    res = {"status": r.status, "first_byte_ms": None, "first_reasoning_ms": None, "first_visible_ms": None,
           "first_content_ms": None, "first_tool_ms": None, "done_ms": None, "text": "", "reasoning": "",
           "tool_calls": {}, "usage": None, "delta_keys": set(), "first_chunks": []}
    def ms(): return round((time.monotonic() - t0) * 1000, 1)
    while True:
        line = r.readline()
        if not line: break
        line = line.strip()
        if not line.startswith(b"data:"): continue
        payload = line[5:].strip()
        if res["first_byte_ms"] is None: res["first_byte_ms"] = ms()
        if payload == b"[DONE]": break
        ev = json.loads(payload)
        if len(res["first_chunks"]) < 3: res["first_chunks"].append(ev)
        if ev.get("usage"): res["usage"] = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            res["delta_keys"].update(d.keys())
            rc = d.get("reasoning_content") or d.get("reasoning")
            if rc:
                if res["first_reasoning_ms"] is None: res["first_reasoning_ms"] = ms()
                res["reasoning"] += rc
            if d.get("content"):
                if res["first_content_ms"] is None: res["first_content_ms"] = ms()
                if res["first_visible_ms"] is None: res["first_visible_ms"] = ms()
                res["text"] += d["content"]
            for tc in d.get("tool_calls") or []:
                if res["first_tool_ms"] is None: res["first_tool_ms"] = ms()
                if res["first_visible_ms"] is None: res["first_visible_ms"] = ms()
                slot = res["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                if tc.get("id"): slot["id"] = tc["id"]
                f = tc.get("function") or {}
                slot["name"] += f.get("name") or ""
                slot["arguments"] += f.get("arguments") or ""
    res["done_ms"] = ms()
    res["delta_keys"] = sorted(res["delta_keys"])
    res["tool_calls"] = [v for _, v in sorted(res["tool_calls"].items())]
    return res

def gw_log_size():
    return os.path.getsize(GW_LOG) if os.path.exists(GW_LOG) else 0

def gw_lines_since(off):
    with open(GW_LOG, "rb") as f:
        f.seek(off); return [l.decode(errors="replace").rstrip() for l in f.read().splitlines()]

def run_step(batch, step_no, chat, tools, cfg, label, addr=GW, think=True, effort=None, max_tokens=384, measure=True):
    body = build_body(chat, tools, think, effort, max_tokens)
    m0 = metrics() if addr == GW else metrics()
    off = gw_log_size()
    wall0 = time.time()
    res = stream(addr, body)
    m1 = metrics()
    delta = {k: round(m1.get(k, 0) - m0.get(k, 0), 1) for k in COUNTERS}
    n_msgs = len(body["messages"])
    rec = {"batch": batch, "step": step_no, "label": label, "chat": chat.name, "addr": addr[1],
           "think": think, "effort": body["reasoning_effort"], "tools": bool(tools), "wall_start": round(wall0, 3),
           "prompt_msgs": n_msgs, "body_sha": sha8(body["messages"]), "tools_sha": sha8(body.get("tools")),
           "first_byte_ms": res["first_byte_ms"], "first_reasoning_ms": res["first_reasoning_ms"],
           "first_visible_ms": res["first_visible_ms"], "done_ms": res["done_ms"], "status": res["status"],
           "usage": res["usage"], "splash_delta": delta, "delta_keys": res["delta_keys"],
           "reply_chars": len(res["text"]), "reasoning_chars": len(res["reasoning"]),
           "tool_calls": res["tool_calls"], "gateway_trace_lines": len(gw_lines_since(off)) if addr == GW else None,
           "first_chunk": res["first_chunks"][:1]}
    with open(os.path.join(DATA, "samples.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ("batch", "step", "label", "first_byte_ms", "first_reasoning_ms", "first_visible_ms", "done_ms", "usage", "splash_delta", "reasoning_chars", "reply_chars", "tool_calls")}), flush=True)
    return res

def assistant_msg(res):
    m = {"role": "assistant", "content": res["text"]}
    if res["reasoning"]: m["reasoning_content"] = res["reasoning"]
    return m

def add_reply(chat, res):
    if res["tool_calls"]:
        m = {"role": "assistant", "content": "", "tool_calls": [{"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["arguments"] or "{}"}} for t in res["tool_calls"]]}
        if res["reasoning"]: m["reasoning_content"] = res["reasoning"]
        chat.msgs.append(m)
    else:
        chat.msgs.append(assistant_msg(res))

# Question texts are fixed strings so a rerun reproduces the same prompts.
Q_A = ["Explain in four sentences why the sky is blue.", "Give three tips for keeping a houseplant alive, as a short list.", "What is the boiling point of water at sea level in Fahrenheit?"]
Q_FOLLOW = "Now compare that with why sunsets are red, in two sentences."
POLICY_PLAIN = None  # filled at runtime from tools

def batch_first_turn(tools, policy, i):
    chat = Chat(f"first-{i}", DATE); chat.user(Q_A[i], policy)
    run_step("first_turn", i, chat, tools, None, "first turn of new chat", think=True)

def batch_followup(tools, policy, i):
    chat = Chat(f"follow-{i}", DATE)
    chat.user(Q_A[i], policy)
    r1 = run_step("followup", i, chat, tools, None, "turn 1 (setup)", think=True)
    add_reply(chat, r1)
    chat.user(Q_FOLLOW, policy)
    run_step("followup", i, chat, tools, None, "follow-up same chat", think=True)

def batch_switch(tools, policy, i):
    x = Chat(f"switch-X{i}", DATE); x.user(Q_A[i], policy)
    rx = run_step("switch", i, x, tools, None, "chat X turn 1 (setup)", think=True); add_reply(x, rx)
    y = Chat(f"switch-Y{i}", DATE); y.user("List four prime numbers above 50, one line.", policy)
    run_step("switch", i, y, tools, None, "switch: other chat Y turn 1", think=True)
    x.user(Q_FOLLOW, policy)
    run_step("switch", i, x, tools, None, "switch back to chat X (measured)", think=True)

def batch_tool(tools, policy, i):
    names = [t["name"] for t in tools if t["group"] == "tools"]
    tool = "python" if "python" in names else (names[0] if names else None)
    chat = Chat(f"tool-{i}", DATE)
    chat.user("Use the Python tool to compute 982451653 * 2 mod 1000003, then give only the number.", policy)
    r1 = run_step("tool_round", i, chat, tools, None, "round 1: user asks for a tool call", think=True)
    if not r1["tool_calls"]:
        print("NO TOOL CALL in round 1; tool scenario sample invalid", flush=True); return
    add_reply(chat, r1)
    for tc in r1["tool_calls"]:
        chat.msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": "1966001"})
    run_step("tool_round", i, chat, tools, None, "round 2 after tool result (measured)", think=True)

def batch_think(tools, policy, i):
    q = "In one sentence, what is photosynthesis?"
    for think in ([True, False, True] if i % 2 == 0 else [False, True, False]):
        chat = Chat(f"think-{i}-{int(think)}-{time.time_ns()}", DATE); chat.user(q, policy)
        run_step("thinking_toggle", i, chat, tools, None, "Thinking " + ("on" if think else "off (Instant preset body)"), think=think)

def batch_image(tools, policy, i):
    url = png_data_url()
    chat = Chat(f"image-{i}", DATE)
    chat.user("Describe this image in one short sentence.", policy, image=url)
    run_step("image", i, chat, tools, None, "image turn 1", think=True)

def batch_effort_change(tools, policy, i):
    chat = Chat(f"effort-{i}", DATE); chat.user(Q_A[0], policy)
    r1 = run_step("effort_change", i, chat, tools, None, "setup effort=high", think=True, effort="high"); add_reply(chat, r1)
    chat.user(Q_FOLLOW, policy)
    run_step("effort_change", i, chat, tools, None, "same chat, effort changed to low", think=True, effort="low")

def batch_date_change(tools, policy, i):
    chat = Chat(f"date-{i}", "Fri Dec 04 2026"); chat.user(Q_A[1], policy)
    r1 = run_step("date_change", i, chat, tools, None, "setup, system date=yesterday", think=True); add_reply(chat, r1)
    chat.user(Q_FOLLOW, policy)
    chat.date = DATE   # the same chat resumed today: only the date line in the system prompt changes
    run_step("date_change", i, chat, tools, None, "same chat, date line now today", think=True)

def batch_gateway_overhead(tools, policy, i):
    for addr in ([GW, SPLASH, GW] if i % 2 == 0 else [SPLASH, GW, SPLASH]):
        chat = Chat(f"tiny-{addr[1]}", DATE); chat.user("Reply with the single word: ok", policy)
        run_step("gateway_overhead", i, chat, tools, None, f"tiny request via port {addr[1]}", addr=addr, think=False, effort="minimal", max_tokens=8)


def studio_switch_purge(tools, policy, date):
    """What studio.html purgeSharedPrefix() (2247-2282) does on a chat switch: tokenize the empty-chat
    prefix (system + policy + draft 'x') via /apply-template, then POST /v1/cache/purge for those tokens."""
    probe = Chat("purge-probe", date); probe.user("x", policy)
    body = build_body(probe, tools, True, None, 1)
    body.pop("stream", None); body.pop("stream_options", None); body.pop("max_tokens", None)
    body["_splash_token_ids"] = True
    code, rendered = http_json(GW, "POST", "/apply-template", body, timeout=60)
    tokens = rendered.get("prompt_tokens")
    code2, out = http_json(GW, "POST", "/v1/cache/purge", {"model": MODEL, "tokens": tokens, "cache_salt": body["cache_salt"]}, timeout=60)
    print(json.dumps({"purge_tokens": len(tokens or []), "purge_status": code2, "purge_resp": out}), flush=True)
    return code2

def batch_purge_switch(tools, policy, i):
    x = Chat(f"purge-X{i}", DATE); x.user(Q_A[i], policy)
    rx = run_step("purge_switch", i, x, tools, None, "chat X turn 1 (setup)", think=True); add_reply(x, rx)
    y = Chat(f"purge-Y{i}", DATE); y.user("List four prime numbers above 50, one line.", policy)
    run_step("purge_switch", i, y, tools, None, "switch: other chat Y turn 1", think=True)
    studio_switch_purge(tools, policy, DATE)
    x.user(Q_FOLLOW, policy)
    run_step("purge_switch", i, x, tools, None, "switch back to chat X after Studio purge (measured)", think=True)

DATE = datetime.date.today().strftime("%a %b %d %Y")
BATCHES = {f"{f.__name__[6:]}-{i}": (f, i) for f in [batch_first_turn, batch_followup, batch_switch, batch_tool, batch_think, batch_image, batch_effort_change, batch_date_change, batch_gateway_overhead, batch_purge_switch] for i in range(3)}

if __name__ == "__main__":
    name = sys.argv[1]
    if name == "check":
        tools = load_tools(); pol = studio_policy(tools)
        sysp = studio_system(tools, DATE)
        print(json.dumps({"sys_sha": sha8({"content": sysp, "role": "system"}), "policy_sha": sha8({"content": pol, "role": "system"}), "tools_sha": sha8([t["schema"] for t in tools]), "date": DATE}))
        sys.exit(0)
    fn, i = BATCHES[name]
    tools = load_tools(); pol = studio_policy(tools)
    fn(tools, pol, i)
