"""AGENTS.md section 3: a coverage claim is not a claim until the code was broken and the test failed.
Copies the package to /tmp/rc-sab, applies ONE mutation at a time, runs the named test class (or the Selenium test),
prints the first failure line, and restores (fresh copy each time). Usage:
    RC_SRC=/tmp/rc-root/server python3 sabotage.py [py|js|all]
Python is allowed here: test/helper script only."""
import os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("RC_SRC", "/tmp/rc-root/server"))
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
    ("TestToolDefinition", "studio_tools.py", '"kv", "proscons", "links", "progress"]', '"proscons", "links", "progress"]', "kv dropped from the tool enum"),
    ("TestLegacyAlias", "studio_tools.py", '{"when": e.get("date")', '{"when": e.get("when")', "legacy timeline date no longer mapped"),
    ("TestInvalidPerComponent", "studio_tools.py", "            if len(row) != cols:", "            if False:", "table ragged-row check disabled"),
]
JS = [  # (name, file, old, new)
    ("renderer uses innerHTML (XSS)", "studio-assets/widgets.js", 'if(text!=null)e.textContent=String(text);return e;}', 'if(text!=null)e.innerHTML=String(text);return e;}'),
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
    ("legacy render_widget conversion dropped", "studio-assets/widgets.js", 'if(p.name==="render_widget")a=legacy(a);', ''),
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
            r = subprocess.run(["node", "ui_components.cjs"], cwd=HERE.parent / "ui", env={**os.environ, "BASE": f"http://127.0.0.1:{port}", "OUT_DIR": "/tmp/rc-sab/shots"}, capture_output=True, text=True, timeout=400)
            out = r.stdout.splitlines()
            fails = [l for l in out if l.startswith(("FAIL", "ERROR"))]
            print(f"[js] {name}\n     -> exit {r.returncode}; {len(fails)} FAIL lines; first: {(fails[0][:230] if fails else 'NONE (sabotage survived!)')}")
        finally:
            gw.terminate(); gw.wait()

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("py", "all"): run_py()
    if which in ("js", "all"): run_js()
