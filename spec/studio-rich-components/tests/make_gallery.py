"""Builds the standalone gallery page: one realistic sample of every component and chart type, loading widgets.js/widgets.css.
    python3 make_gallery.py <path-from-gallery-to-studio-assets> <out.html> <studio.html for the colour tokens>
Python is allowed here: test/helper script only."""
import json, re, sys
from pathlib import Path
import fixtures as F

assets, out, studio = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
html = studio.read_text()
root = re.search(r"\n:root\{.*?\n\}", html, re.S).group(0)
dark = re.search(r"\n\.dark\{.*?\n\}", html, re.S).group(0)
schema = json.loads((Path(__file__).resolve().parent.parent / "work" / "studio-assets" / "component-schemas.json").read_text()) if len(sys.argv) < 5 else json.loads(Path(sys.argv[4]).read_text())
GROUPS = [
    ("Info and layout", ["callout", "stats", "cards", "tabs", "accordion", "proscons", "kv", "links", "table", "progress"]),
    ("Sequences and processes", ["steps", "timeline", "flowchart", "state", "sequence", "gantt", "cycle"]),
    ("Structure and comparison", ["tree", "architecture", "matrix", "venn"]),
    ("Charts", ["chart"]),
]
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Studio components gallery</title>
<style>
@font-face{{font-family:Hellix;src:url({assets}/hellix-medium.woff2) format("woff2");font-weight:500}}
@font-face{{font-family:Hellix;src:url({assets}/hellix-semibold.woff2) format("woff2");font-weight:600}}
{root}
{dark}
*{{box-sizing:border-box}}
button{{font:inherit;color:inherit;background:none;border:0;padding:0;margin:0;cursor:pointer;display:inline-flex;align-items:center;justify-content:center}}
[hidden]{{display:none!important}}
body{{margin:0;background:var(--bg);color:var(--fg);font:400 16px/24px var(--sans);-webkit-font-smoothing:antialiased}}
main{{max-width:760px;margin:0 auto;padding:24px 16px 64px}}
h1{{font:600 24px/30px var(--head);margin:0 0 4px}}
.lead{{color:var(--muted);margin:0 0 24px;font-size:14px}}
section.grp{{margin-top:32px}}
section.grp>h2{{font:600 13px/18px var(--sans);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);border-bottom:1px solid var(--border);padding-bottom:6px;margin:0 0 4px}}
.item{{margin-top:18px}}
.item>h3{{font:500 12.5px/18px var(--mono);color:var(--muted);margin:0 0 6px}}
.item>h3 b{{color:var(--fg);font-weight:600}}
.tool{{margin:0}}
</style></head><body><main>
<h1>Studio components</h1><p class="lead">One realistic sample of every component and chart type. Drawn by widgets.js from structured JSON; nothing here is HTML written by a model.</p>
<div id="out"></div></main>
<script>window.__RC_SCHEMA={json.dumps(schema)};</script>
<script src="{assets}/widgets.js"></script>
<script>
const GROUPS={json.dumps(GROUPS)},VALID={json.dumps(F.VALID)};
(async()=>{{
  const out=document.getElementById("out");
  const only=new URLSearchParams(location.search).get("only");
  for(const [title,names] of GROUPS){{
    if(only&&!only.split(",").includes(title))continue;
    const g=document.createElement("section");g.className="grp";const h2=document.createElement("h2");h2.textContent=title;g.append(h2);out.append(g);
    for(const name of names){{
      for(const [i,call] of VALID[name].entries()){{
        if(name!=="chart"&&i>0&&!["flowchart","stats","table","callout"].includes(name))continue;
        if(name==="callout"&&i>3)continue;
        if(name==="flowchart"&&i>1)continue;
        if(name==="table"&&i>0)continue;
        await StudioWidgets.whenReady(name);
        const wrap=document.createElement("div");wrap.className="item";const h3=document.createElement("h3");
        h3.innerHTML="<b></b>";h3.firstChild.textContent=name+(name==="chart"?" / "+call.data.type:"");
        const tool=document.createElement("div");tool.className="tool";
        const c=StudioWidgets.validate(call);tool.append(StudioWidgets.render(c));
        wrap.append(h3,tool);g.append(wrap);
      }}
    }}
  }}
  document.body.dataset.ready="1";
}})();
</script></body></html>"""
out.write_text(page)
print("wrote", out, len(page))
