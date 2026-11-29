"""AGENTS.md section 3: a coverage claim is not a claim until the code was broken and the test failed.
Copies the package to /tmp/rc-sab, applies ONE mutation at a time, runs the named test class (or the Selenium test),
prints the first failure line, and restores (fresh copy each time). Usage:
    RC_SRC=/tmp/rc-root/server python3 sabotage.py [py|js|all]
Python is allowed here: test/helper script only."""
import os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("RC_SRC", "/tmp/rc-v2/server"))
DST = Path("/tmp/rc-sab/server")
NODE_PATH = os.environ.get("NODE_PATH", "")
PY = [  # (test class, file, old, new, what is broken)
    ("TestValidPerComponent", "studio-assets/component-schemas.json", '"max": 300', '"max": 10', "callout text limit 300 -> 10 (first occurrence)"),
    ("TestInvalidPerComponent", "studio_tools.py", 'if value not in spec["values"] or not isinstance(value, str):', "if False:", "enum check disabled"),
    ("TestEnvelope", "studio_tools.py", "        if extra:\n", "        if False:\n", "unknown envelope fields accepted"),
    ("TestOversize", "studio_tools.py", "    if n > hi:\n", "    if n > hi * 2:\n", "length limit doubled"),
    ("TestXss", "studio_tools.py", 'if parts.scheme not in ("http", "https") or not host:', "if False:", "URL scheme check disabled (javascript: passes)"),
    ("TestXss", "studio_tools.py", 'return (f"Rendered {c[\'component\']} (', 'return (f"Rendered {c[\'component\']} \'{c.get(\'title\', \'\')}\' (', "tool result echoes the model's title"),
    ("TestResultIsShort", "studio_tools.py", '    return (f"Rendered {c[\'component\']} (', '    return json.dumps(c) + (f"Rendered {c[\'component\']} (', "tool result echoes the full payload"),
    ("TestToolDefinition", "studio_tools.py", '"kv {items:[{k,v}] 2-14}\\n"', '""', "kv shape line dropped from the tool description"),
    ("TestToolDefinition", "studio_tools.py", '"kv", "proscons", "links", "progress", "flowchart",', '"proscons", "links", "progress", "flowchart",', "kv dropped from the tool enum"),
    ("TestLegacyAlias", "studio_tools.py", '{"when": e.get("date")', '{"when": e.get("when")', "legacy timeline date no longer mapped"),
    ("TestInvalidPerComponent", "studio_tools.py", "            if len(row) != cols:", "            if False:", "table ragged-row check disabled"),
    ("TestInvalidPerComponent", "studio_tools.py", "            if e[end] not in ids:", "            if False:", "graph edge endpoints not checked"),
    ("TestInvalidPerComponent", "studio_tools.py", '            need(len(s["values"]) == len(labels),', '            need(True or len(s["values"]) == len(labels),', "chart series/label length check disabled"),
    ("TestInvalidPerComponent", "studio_tools.py", '        if state.get(i) == 1:', '        if False:', "gantt loop detection disabled (stack overflow instead of a message)"),
    ("TestOversize", "studio_tools.py", "    if total > 200:", "    if total > 20000:", "chart 200-point cap removed"),
    ("TestGraphsAndCharts", "studio_tools.py", 'data["labels"] = [str(p.get("label", p.get("x", i + 1)))[:24] or "-" for i, p in enumerate(pts)]', 'data["labels"] = ["x"]', "draw_chart alias maps labels wrongly"),
    ("TestOversize", "studio_tools.py", 'cap = comps[name].get("max_chars", schemas["max_data_chars"])', 'cap = 10**9', "size cap removed"),
]
JS = [  # (name, file, old, new)
    ("renderer uses innerHTML (XSS)", "studio-assets/widgets.js", 'if(text!=null)e.textContent=String(text);return e;};\nconst num=x=>', 'if(text!=null)e.innerHTML=String(text);return e;};\nconst num=x=>'),
    ("tabs arrow keys removed", "studio-assets/widgets.js", 'if(e.key==="ArrowRight")k=(i+1)%n;', 'if(false)k=(i+1)%n;'),
    ("accordion aria-expanded not updated", "studio-assets/widgets.js", 'b.setAttribute("aria-expanded",o);p.hidden=!o;', 'p.hidden=!o;'),
    ("skeleton rebuilt on every token", "studio-assets/widgets.js", 'if(!c&&n._rcSkel&&n._rcName===name&&n.firstChild){', 'if(false){'),
    ("component remounted on status change", "studio-assets/widgets.js", 'if(c&&n._rcDrawn===args){', 'if(false){'),
    ("table fallback empty", "studio-assets/widgets.js", 'case"table":{const row', 'case"table":return "";{const row'),
    ("JS validator ignores unknown fields", "studio-assets/widgets.js", 'throw new Error(path+" unknown field "+k);', ';'),
    ("links lose rel=noopener", "studio-assets/widgets.js", 'a.rel="noopener noreferrer nofollow";', 'a.rel="nofollow";'),
    ("progressbar loses aria-valuenow", "studio-assets/widgets.js", 'bar.setAttribute("aria-valuenow",i.value);', ''),
    ("inactive tab panels removed from layout (height jumps)", "studio-assets/widgets.css", '.rc-tabpanel{grid-area:1/1;min-width:0;visibility:hidden;', '.rc-tabpanel{grid-area:1/1;min-width:0;display:none;'),
    ("muted text too light in light theme", "studio-assets/widgets.css", '--rc-muted:#626262;', '--rc-muted:#aaaaaa;'),
    ("danger callout not role=alert", "studio-assets/widgets.js", 'd.tone==="danger"?"alert":"status"', '"status"'),
    ("legacy render_widget conversion dropped", "studio-assets/widgets.js", 'if(p.name==="render_widget")a=legacy(a);else if', 'if(false)a=legacy(a);else if'),
    ("graph layout: long edges get no routing nodes (edges cross nodes)", "studio-assets/widgets-graph.js", "for(let r=rank[e.u]+1;r<rank[e.v];r++){all.push", "for(let r=rank[e.u]+1;r<rank[e.u];r++){all.push"),
    ("graph layout: node gap negative (nodes overlap)", "studio-assets/widgets-graph.js", "const GAP=34,cx=", "const GAP=-40,cx="),
    ("flowchart nodes not keyboard focusable", "studio-assets/widgets-graph.js", "box.tabIndex=0;box.setAttribute(\"role\",\"group\");box.setAttribute(\"aria-label\",label", "box.setAttribute(\"role\",\"group\");box.setAttribute(\"aria-label\",label"),
    ("tree toggle does not hide children", "studio-assets/widgets-graph.js", "b.setAttribute(\"aria-expanded\",o);ul.hidden=!o;", "b.setAttribute(\"aria-expanded\",o);"),
    ("chart tooltips never shown", "studio-assets/widgets.js", 'target.addEventListener("pointerenter",()=>tip.show(target,title,lines));', ''),
    ("chart scale divides by zero (NaN geometry)", "studio-assets/widgets-viz.js", "const iw=W-g.l-g.r,ih=H-g.t-g.b,band=iw/n,y=v=>g.t+(nt.hi-v)/(nt.hi-nt.lo)*ih;", "const iw=W-g.l-g.r,ih=H-g.t-g.b,band=iw/n,y=v=>g.t+(nt.hi-v)/(nt.hi-nt.hi)*ih;"),
    ("SVG text set via innerHTML (XSS in diagrams)", "studio-assets/widgets.js", 'if(text!=null)e.textContent=String(text);return e;};\nfunction sparkline', 'if(text!=null)e.innerHTML=String(text);return e;};\nfunction sparkline'),
    ("legacy draw_chart conversion dropped", "studio-assets/widgets.js", 'else if(p.name==="draw_chart")a=legacyChart(a);', ''),
    ("JS gantt dependency starts at the wrong end", "studio-assets/widgets.js", 'start=go(ids.get(t.after))[1];', 'start=go(ids.get(t.after))[0];'),
    ("studio control policy goes back to a generic 'Tools are disabled'", "studio.html", 'const show=TOOLS.some(t=>t.group==="display")?', 'const show=false?'),
    ("JS pie validation removed", "studio-assets/widgets.js", 'if(t==="pie"||t==="donut"){if(S.length!==1', 'if(false){if(S.length!==1'),
    ("glyph contrast too low", "studio-assets/widgets.css", ".rc-role-none .rc-glyph,.rc-role-neutral .rc-glyph{background:var(--rc-muted)}", ".rc-role-none .rc-glyph,.rc-role-neutral .rc-glyph{background:#dddddd}"),
    ("schema parity: JS table width check removed", "studio-assets/widgets.js", 'if(r.length!==cols)throw new Error(path+".rows["+i+"] width");', ''),
]

def fresh():
    shutil.rmtree(DST.parent, ignore_errors=True)
    DST.parent.mkdir(parents=True)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__", "*.bak*", "*.pre-*"))

def mutate(f, old, new):
    p = DST / f
    s = p.read_text()
    assert s.count(old) >= 1 and (s.count(old) == 1 or f.endswith(".json")), f"mutation target absent/ambiguous in {f}: {old[:50]!r} x{s.count(old)}"
    p.write_text(s.replace(old, new, 1))

def run_py():
    for cls, f, old, new, what in PY:
        fresh(); mutate(f, old, new)
        r = subprocess.run([sys.executable, "-m", "unittest", f"test_components.{cls}"], cwd=HERE, env={**os.environ, "RC_SERVER": str(DST)}, capture_output=True, text=True)
        tail = (r.stderr.strip().splitlines() or ["?"])
        fails = [l for l in tail if l.startswith(("FAIL:", "ERROR:"))]
        msg = next((l.strip() for l in tail if "Error" in l and not l.startswith(("FAIL", "ERROR", "Traceback"))), "")
        print(f"[py] {cls:26s} | {what}\n     -> exit {r.returncode}; {len(fails)} failing; first: {(fails[0][:110] if fails else 'NONE (sabotage survived!)')}\n     -> {msg[:200]}")

def run_js():
    port = 18823
    for name, f, old, new in JS:
        fresh(); mutate(f, old, new)
        env = {**os.environ, "PYTHONPATH": "/tmp/rc-sab"}
        gw = subprocess.Popen([os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python"), "-m", "server.studio_gateway", "--backend", "http://127.0.0.1:9321",
                               "--backend-kind", "splash", "--port", str(port), "--model-name", "sab"], cwd="/tmp/rc-sab", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            import time; time.sleep(2.5)
            r = subprocess.run(["node", "ui_components.cjs"], cwd=HERE.parent / "ui", env={**os.environ, "BASE": f"http://127.0.0.1:{port}", "OUT_DIR": "/tmp/rc-sab/shots", "NOSHOTS": "1"}, capture_output=True, text=True, timeout=400)
            out = r.stdout.splitlines()
            fails = [l for l in out if l.startswith(("FAIL", "ERROR"))]
            print(f"[js] {name}\n     -> exit {r.returncode}; {len(fails)} FAIL lines; first: {(fails[0][:230] if fails else 'NONE (sabotage survived!)')}")
        finally:
            gw.terminate(); gw.wait()

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("py", "all"): run_py()
    if which in ("js", "all"): run_js()
