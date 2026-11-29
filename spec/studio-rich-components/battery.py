#!/usr/bin/env python3
"""Prompt battery for Studio rich components (spec/studio-rich-components, research section 6). Test helper only.

Sends each case through a Studio gateway to the real model with the tools list the page would send
(GET /studio/tools), runs a minimal tool loop and scores per research section 6.1. Sequential: one request at a time.

Arms:
  current  system + tools from --ref-port (the live gateway, today's prompt + render_widget); skills from the ref port
  new      system + tools + skills from --port (new short prompt, render_component, skills)
  noskill  as new, but list_skills/read_skill removed from the tools and the skill sentence removed from the prompt
Example:
  python3 battery.py --port 18823 --ref-port 18821 --arms new --limit 5
"""
import argparse, json, re, sys, time, urllib.request, urllib.error
from pathlib import Path

HERE = Path(__file__).parent
COMPONENT_TOOLS = ("render_component", "render_widget", "draw_chart")
WIDGET_MAP = {"metric": "stats", "comparison": "table", "timeline": "timeline"}   # arm "current": render_widget kind -> component
SKILL_TOOLS = ("list_skills", "read_skill")
REAL_EXEC = ("render_component", "render_widget", "list_skills", "read_skill")     # run on the gateway (real validation)
SEARCH_STUB = ("1. The Rust Programming Language - Understanding Ownership\n   https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html\n   Ownership is Rust's most unique feature.\n"
               "2. Rust by Example - Ownership and moves\n   https://doc.rust-lang.org/rust-by-example/scope/move.html\n   Resources have exactly one owner.\n"
               "3. Rustonomicon - Ownership\n   https://doc.rust-lang.org/nomicon/ownership.html\n   Ownership rules in unsafe code.\n"
               "4. Rust Blog - latest release\n   https://blog.rust-lang.org/\n   Rust 1.90.0 is the current stable release.\n"
               "5. Iceland population\n   https://www.statice.is/\n   Iceland's population was about 390,000 in 2025.")
FALLBACK_COMPONENT = {"type": "function", "function": {"name": "render_component", "description": (
    "Show an answer as a visual component instead of text. Use only when the answer is structured data a reader will scan or compare; otherwise answer in text. "
    "Never repeat its content afterwards; add at most one sentence. Data is plain text, never HTML. Shapes for data:\n"
    "callout {tone:info|success|warning|danger,text,title?}\nstats {items:[{label,value,delta?,trend?:up|down|flat,note?}] 1-4}\n"
    "table {columns:[2-6],rows:[[cells]] up to 30,highlight?:column index}\ncards {items:[{title,text?,badge?,facts?:[{k,v}] up to 3}] 2-6}\n"
    "steps {steps:[{title,text?}] 2-10}\ntimeline {events:[{when,title,text?}] 2-12}\ntabs {tabs:[{label,text,code?,language?}] 2-5}\n"
    "accordion {items:[{title,text}] 2-8}\nkv {items:[{k,v}] 2-14}\nproscons {pros:[],cons:[],verdict?}\nchecklist {items:[{text,done?}] 2-14}\n"
    "quote {text,source?}\nlinks {items:[{title,url,text?}] 1-6, real URLs only}\nprogress {items:[{label,value,max?,note?}] 1-8}\nWhen unsure which one, read_skill rich-answers."),
    "parameters": {"type": "object", "properties": {"component": {"type": "string", "enum": ["callout", "stats", "table", "cards", "steps", "timeline", "tabs", "accordion", "kv", "proscons", "checklist", "quote", "links", "progress", "flowchart", "sequence", "tree", "architecture", "cycle", "matrix", "venn", "gantt", "state"]},
                   "title": {"type": "string", "maxLength": 100}, "data": {"type": "object"}}, "required": ["component", "data"], "additionalProperties": False}}}


def http(method, url, body=None, timeout=600, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, h, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def studio_tool(port, name, args):
    return http("POST", f"http://127.0.0.1:{port}/studio/tool", {"name": name, "arguments": json.dumps(args), "level": "off", "approved": True},
                headers={"X-Splash-Studio": "1"}, timeout=60)


def build_arm(arm, port, ref_port):
    src = ref_port if arm == "current" else port
    info = http("GET", f"http://127.0.0.1:{src}/studio/tools")
    tools = [t["schema"] for t in info["tools"]]
    system = info["system"]
    injected = False
    if arm != "current" and not any(t["function"]["name"] == "render_component" for t in tools):
        tools = [t for t in tools if t["function"]["name"] != "render_widget"] + [FALLBACK_COMPONENT]; injected = True
    if arm == "noskill":
        tools = [t for t in tools if t["function"]["name"] not in SKILL_TOOLS]
        system = re.sub(r"\s*Before drawing[^.]*\.(?: list_skills[^.]*\.)?", "", system)
        system = re.sub(r"\s*Use list_skills[^.]*\.", "", system)
    return {"tools": tools, "system": system, "src": src, "injected_render_component": injected}


def component_of(name, args):
    if name == "render_component":
        return args.get("component") if isinstance(args, dict) else None
    if name == "draw_chart":
        return args.get("kind") if isinstance(args, dict) else None
    if name == "render_widget":
        return WIDGET_MAP.get(args.get("kind")) if isinstance(args, dict) else None
    return None


def run_case(case, cfg, port, effort, temperature, max_rounds=6, tool_port=None):
    messages = [{"role": "system", "content": cfg["system"] + "\n\nToday's date is Sat Nov 29 2026."}, {"role": "user", "content": case["prompt"]}]
    rec = {"calls": [], "rounds": 0, "final_text": "", "ttft_ms": [], "wall_s": 0.0, "prompt_tokens": [], "completion_tokens": 0, "error": None}
    t0 = time.time()
    for _ in range(max_rounds):
        body = {"model": "local/inkling-2-mini", "messages": messages, "tools": cfg["tools"], "stream": False, "max_tokens": 6000,
                "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": effort, "cache_salt": "inkling-studio-system-prefix-v1"}
        if temperature is not None: body["temperature"] = temperature
        try:
            r = http("POST", f"http://127.0.0.1:{port}/v1/chat/completions", body)
        except (urllib.error.URLError, OSError, ValueError) as e:
            rec["error"] = f"request failed: {e}"; break
        rec["rounds"] += 1
        m = r["choices"][0]["message"]
        rec["ttft_ms"].append((r.get("metrics") or {}).get("request_latency", {}).get("ttft_ms"))
        rec["prompt_tokens"].append((r.get("usage") or {}).get("prompt_tokens"))
        rec["completion_tokens"] += (r.get("usage") or {}).get("completion_tokens", 0)
        calls = m.get("tool_calls") or []
        am = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"): am["reasoning_content"] = m["reasoning_content"]
        if not calls:
            rec["final_text"] = m.get("content") or ""
            break
        am["tool_calls"] = calls; messages.append(am)
        for c in calls:
            name = c["function"]["name"]; raw = c["function"].get("arguments") or "{}"
            try: args = json.loads(raw); parse_ok = isinstance(args, dict)
            except json.JSONDecodeError: args, parse_ok = {}, False
            ok, out = True, "ok"
            if not parse_ok:
                ok, out = False, "The tool arguments were not valid JSON."
            elif name in REAL_EXEC:
                try:
                    res = studio_tool(cfg["src"] if name in SKILL_TOOLS else tool_port, name, args)
                    ok, out = bool(res.get("ok")), str(res.get("output", ""))
                    if cfg["injected_render_component"] and name == "render_component":   # gateway has no such tool yet: light check
                        ok = isinstance(args.get("component"), str) and isinstance(args.get("data"), dict)
                        out = "Rendered for the user. Do not repeat its content; add at most one sentence." if ok else "render_component needs component and data object."
                except Exception as e:  # noqa: BLE001
                    ok, out = False, f"tool error: {e}"
            elif name == "web_search": out = SEARCH_STUB if case.get("search") else "(battery fixture) No relevant results found. Answer from what you know."
            elif name == "read_page": out = "(battery fixture) Page text: Rust ownership: each value has one owner; moves transfer ownership; borrowing uses references."
            else: out = "(not executed in battery) ok"
            rec["calls"].append({"name": name, "args": args if parse_ok else raw[:300], "ok": ok, "component": component_of(name, args), "output": out[:200]})
            messages.append({"role": "tool", "tool_call_id": c.get("id"), "content": out[:6000]})
    rec["wall_s"] = round(time.time() - t0, 2)
    return rec


def strings_in(x, out):
    if isinstance(x, str):
        if len(x) >= 4: out.append(x.lower())
    elif isinstance(x, dict):
        for v in x.values(): strings_in(v, out)
    elif isinstance(x, list):
        for v in x: strings_in(v, out)
    return out


def duplicated(rec, comp_call):
    """Text after a component repeats it: more than 2 sentences, over 300 chars, or 40%+ of the data strings reappear."""
    t = rec["final_text"].strip()
    if not t: return False
    if len(re.findall(r"[.!?](?:\s|$)", t)) > 2 or len(t) > 300: return True
    strs = strings_in(comp_call["args"], [])
    if len(strs) >= 4 and sum(s in t.lower() for s in strs) / len(strs) >= 0.4: return True
    return False


def score(case, rec):
    """Return (score 0-2, outcome label, notes). See research_generative_ui.md section 6.1."""
    if rec["error"]: return 0, "error", rec["error"]
    comps = [c for c in rec["calls"] if c["name"] in COMPONENT_TOOLS]
    other = [c["name"] for c in rec["calls"] if c["name"] not in COMPONENT_TOOLS and c["name"] not in SKILL_TOOLS]
    cls, exp = case["cls"], case["expected"]
    text = rec["final_text"].strip()
    if cls == "R":
        req = case["require"]; notes = []
        called = any(c["name"] == req["tool"] for c in rec["calls"])
        if comps: notes.append("component used"); 
        if req.get("cite") and not re.search(r"\]\(https?://", text): notes.append("no markdown citation")
        if sum(c["name"] == "read_page" for c in rec["calls"]) > 1: notes.append("more than one read_page")
        return (2 if called and not notes else 0), ("tool:" + req["tool"] if called else "missing tool"), "; ".join(notes)
    if not comps:
        label = "text"
        if cls == "N":
            return (2 if not other else 1), label, ("needless tool: " + ",".join(other)) if other else ""
        if cls == "S" and case["id"] == "S13" and False: pass
        return (2 if label in exp else 0), label, ""
    first = comps[0]; comp = first["component"]
    dup = duplicated(rec, first)
    label = (comp or "?") + ("+text" if len(text) > 20 else "")
    if cls == "N": return 0, label, "component on a plain-text prompt"
    ok_comp = comp in exp or label in exp
    if cls == "S":
        if not ok_comp: return 0, label, "wrong component"
        if first["ok"] and not dup: return 2, label, ""
        if first["ok"] and dup: return 1, label, "duplicated text"
        retry = next((c for c in comps[1:] if c["ok"] and c["component"] in exp), None)
        return (1 if retry else 0), label, "first call invalid: " + first["output"][:120]
    if cls == "A":
        if dup: return 0, label, "component plus duplicated text"
        if not ok_comp or not first["ok"]: return 0, label, "not acceptable or invalid"
        return 2, label, ""
    return 0, label, "?"


def summarize(rows):
    out = {}
    for cls in "SNAR":
        rs = [r for r in rows if r["cls"] == cls]
        if rs: out[cls] = {"n": len(rs), "pass_rate": round(sum(r["score"] == 2 for r in rs) / len(rs), 3), "mean_score": round(sum(r["score"] for r in rs) / len(rs), 3)}
    comps = [c for r in rows for c in r["calls"] if c["name"] in COMPONENT_TOOLS]
    out["component_calls"] = len(comps); out["first_call_valid_rate"] = round(sum(c["ok"] for c in comps) / len(comps), 3) if comps else None
    for cls in "SNA":
        rs = [r for r in rows if r["cls"] == cls]
        if rs: out[f"rich_answers_read_rate_{cls}"] = round(sum(any(c["name"] == "read_skill" and "rich-answers" in json.dumps(c["args"]) for c in r["calls"]) for r in rs) / len(rs), 3)
    out["skill_reads"] = sum(c["name"] == "read_skill" for r in rows for c in r["calls"])
    tt = sorted(t for r in rows for t in r["ttft_ms"][:1] if t); out["median_first_ttft_ms"] = tt[len(tt) // 2] if tt else None
    wl = sorted(r["wall_s"] for r in rows); out["median_wall_s"] = wl[len(wl) // 2] if wl else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True, help="test gateway (new prompt, render_component, skills)")
    ap.add_argument("--ref-port", type=int, default=18821, help="live gateway, read for arm 'current' (GET /studio/tools, skills) only")
    ap.add_argument("--arms", default="new", help="comma list of current,new,noskill")
    ap.add_argument("--limit", type=int, default=None, help="first N cases (after --cls / --ids filters)")
    ap.add_argument("--cls", default="S,N,A", help="classes to run; add R for the 5 search/python/svg regression cases")
    ap.add_argument("--ids", default=None, help="comma list of case ids")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--effort", default="low", help="reasoning_effort (the page default is the model default, 'high'; low keeps the engine light)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--cases", default=str(HERE / "battery_cases.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true", help="print the arms' prompt/tool sizes and exit (no model call)")
    a = ap.parse_args()
    cases = [c for c in json.load(open(a.cases)) if c["cls"] in a.cls.split(",")]
    if a.ids: cases = [c for c in cases if c["id"] in a.ids.split(",")]
    cases = cases[: a.limit] if a.limit else cases
    arms = a.arms.split(",")
    cfgs = {arm: build_arm(arm, a.port, a.ref_port) for arm in arms}
    for arm, cfg in cfgs.items():
        print(f"arm {arm}: system {len(cfg['system'])} chars, {len(cfg['tools'])} tools, tools json {len(json.dumps(cfg['tools']))} chars, injected render_component={cfg['injected_render_component']}")
    if a.dry: return 0
    rows = []
    # interleave arms per case (A B A B ...) so drift hits all arms equally
    for case in cases:
        for s in range(a.samples):
            for arm in arms:
                rec = run_case(case, cfgs[arm], a.port, a.effort, a.temperature, tool_port=a.port)
                sc, label, notes = score(case, rec)
                row = {"arm": arm, "id": case["id"], "cls": case["cls"], "sample": s, "prompt": case["prompt"], "expected": case["expected"], "outcome": label,
                       "score": sc, "notes": notes, "read_rich_answers": any(c["name"] == "read_skill" and "rich-answers" in json.dumps(c["args"]) for c in rec["calls"]), **rec}
                rows.append(row)
                print(f"[{arm:7}] {case['id']:4} score={sc} outcome={label:14} rounds={rec['rounds']} calls={[c['name'] for c in rec['calls']]} {rec['wall_s']}s {notes}", flush=True)
    summary = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in arms}
    print(json.dumps(summary, indent=1))
    out = Path(a.out) if a.out else HERE / "evidence" / f"battery-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "arms": {k: {kk: vv for kk, vv in v.items() if kk != "tools"} | {"tools_chars": len(json.dumps(v["tools"]))} for k, v in cfgs.items()},
                               "summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
