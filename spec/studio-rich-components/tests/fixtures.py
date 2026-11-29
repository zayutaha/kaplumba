"""Shared fixtures for the component tests: the Python validator tests (test_components.py) and the
Selenium renderer test (../ui/ui_components.cjs reads fixtures.json, produced by `python3 fixtures.py`).
Python is allowed here: test/helper scripts only."""
import json
import pathlib

XSS_SHORT = ['<img onerror=x>', '<b onclick=1>x', '"><svg/onload=1', "javascript:1", "</div><i>"]
XSS = ['<img src=x onerror="window.__pwn=1">', "<script>window.__pwn=2</script>",
       '"><svg/onload=window.__pwn=3>', "javascript:window.__pwn=4", "</div><iframe src=x></iframe>"]

# one realistic valid call per component (the screenshot set); each is the full render_component arguments
VALID = {
    "callout": [
        {"component": "callout", "data": {"tone": "warning", "title": "Back up first",
         "text": "Flashing firmware erases all data on the phone. Copy photos and contacts before you start."}},
        {"component": "callout", "data": {"tone": "info", "text": "Plain tone, no title."}},
        {"component": "callout", "data": {"tone": "danger", "text": "Never run this on a production database."}},
        {"component": "callout", "data": {"tone": "success", "title": "All good", "text": "The backup finished."}},
    ],
    "stats": [
        {"component": "stats", "title": "Q3 snapshot", "data": {"items": [
            {"label": "Revenue", "value": "$1.2M", "delta": "+8%", "trend": "up"},
            {"label": "Churn", "value": "3.1%", "delta": "-0.4 pt", "trend": "down", "note": "lowest this year"},
            {"label": "NPS", "value": 52, "delta": "+3", "trend": "up"},
            {"label": "Latency", "value": 118, "unit": "ms", "delta": "0", "trend": "flat"}]}},
        {"component": "stats", "data": {"items": [{"label": "Only one", "value": 7}]}},
    ],
    "cards": [
        {"component": "cards", "title": "Weekend trips from Lisbon", "data": {"items": [
            {"title": "Sintra", "badge": "1 day", "text": "Palaces and forest trails, 40 min by train.", "facts": [{"k": "Cost", "v": "~EUR 40"}, {"k": "Train", "v": "40 min"}]},
            {"title": "Evora", "badge": "2 days", "text": "Roman temple and bone chapel.", "facts": [{"k": "Cost", "v": "~EUR 120"}]},
            {"title": "Comporta", "text": "Rice fields and empty beaches."}]}},
    ],
    "tabs": [
        {"component": "tabs", "title": "Install Node", "data": {"tabs": [
            {"label": "macOS", "text": "Use Homebrew.", "code": "brew install node", "language": "bash"},
            {"label": "Windows", "text": "Use winget, in a normal terminal. This panel is deliberately longer than the others so the card keeps the tallest height and does not jump when switching tabs.", "code": "winget install OpenJS.NodeJS"},
            {"label": "Linux", "text": "Use your package manager."}]}},
    ],
    "accordion": [
        {"component": "accordion", "title": "Mortgage FAQ", "data": {"items": [
            {"title": "What is APR?", "text": "The yearly cost of the loan including fees, as a percentage."},
            {"title": "Fixed or variable?", "text": "Fixed keeps the rate constant; variable can change with the market."},
            {"title": "Can I overpay?", "text": "Usually up to 10% a year without a penalty; check your contract."}]}},
    ],
    "timeline": [
        {"component": "timeline", "title": "Apollo program", "data": {"events": [
            {"when": "1961", "title": "Kennedy sets the Moon goal"},
            {"when": "1969-07-20", "title": "Apollo 11 lands", "text": "Armstrong and Aldrin walk on the Moon."},
            {"when": "1972-12", "title": "Apollo 17, last crewed landing"}]}},
    ],
    "proscons": [
        {"component": "proscons", "title": "Remote work, 10-person startup", "data": {
            "pros": ["Wider hiring pool", "No office rent"], "cons": ["Harder onboarding", "Weaker spontaneous contact"],
            "verdict": "Works if you add a weekly in-person block."}},
    ],
    "progress": [
        {"component": "progress", "title": "Your course", "data": {"items": [
            {"label": "Modules", "value": 7, "max": 12}, {"label": "Projects", "value": 3, "max": 5},
            {"label": "Reading", "value": 40, "note": "percent"}]}},
    ],
    "links": [
        {"component": "links", "title": "Rust ownership", "data": {"items": [
            {"title": "The Rust Book: Understanding Ownership", "url": "https://doc.rust-lang.org/book/ch04-00-understanding-ownership.html", "text": "The official walkthrough."},
            {"title": "Rust by Example: Ownership", "url": "https://doc.rust-lang.org/rust-by-example/scope/move.html"}]}},
    ],
    "kv": [
        {"component": "kv", "title": "Raspberry Pi 5", "data": {"items": [
            {"k": "CPU", "v": "4-core Arm Cortex-A76, 2.4 GHz"}, {"k": "RAM", "v": "4 or 8 GB"}, {"k": "Power", "v": "5 V / 5 A USB-C"}]}},
    ],
    "table": [
        {"component": "table", "title": "Databases for a side project", "data": {
            "columns": ["", "PostgreSQL", "MySQL", "SQLite"],
            "rows": [["License", "PostgreSQL", "GPL / commercial", "Public domain"], ["Setup", "Server", "Server", "None (file)"],
                     ["Max size (TB)", 32, 64, 281], ["Best for", "Growth", "Web apps", "Prototypes"]], "highlight": 3}},
        {"component": "table", "data": {"columns": ["Item", "Qty", "Price"], "rows": [["Pen", 3, 1.5], ["Notebook", 12, 4.25]], "align": ["left", "right", "right"]}},
    ],
    "steps": [
        {"component": "steps", "title": "Python virtual environment", "data": {"steps": [
            {"title": "Create it", "text": "python3 -m venv .venv"}, {"title": "Activate it", "text": "source .venv/bin/activate"},
            {"title": "Install", "text": "pip install requests"}, {"title": "Done"}]}},
    ],
}

S = lambda n, c="x": c * n
# (component, data, substring that must appear in the error)
INVALID = [
    ("callout", {"tone": "purple", "text": "x"}, "callout.tone must be one of info|success|warning|danger"),
    ("callout", {"tone": "info"}, "callout.text is required"),
    ("callout", {"tone": "info", "text": ""}, "callout.text must not be empty"),
    ("callout", {"tone": "info", "text": "x", "colour": "red"}, 'unknown field "colour"'),
    ("callout", {"tone": "info", "text": 5}, "callout.text must be text"),
    ("stats", {"items": []}, "stats.items must have 1-4 items"),
    ("stats", {"items": [{"label": "a", "value": 1}] * 5}, "stats.items must have 1-4 items (got 5)"),
    ("stats", {"items": [{"label": "a", "value": True}]}, "stats.items[0].value"),
    ("stats", {"items": [{"label": "a", "value": 1, "trend": "sideways"}]}, "stats.items[0].trend must be one of up|down|flat"),
    ("stats", {"items": [{"label": "a", "value": float("nan")}]}, "stats.items[0].value must be text or a finite number"),
    ("stats", {"items": [{"label": "a", "value": 1e300}]}, "finite number"),
    ("stats", {"items": [{"lable": "a", "value": 1}]}, 'did you mean "label"'),
    ("cards", {"items": [{"title": "only one"}]}, "cards.items must have 2-6 items"),
    ("cards", {"items": [{"title": "a"}, {"title": "b", "facts": [{"k": "1", "v": "1"}] * 4}]}, "cards.items[1].facts must have 0-3 items"),
    ("cards", {"items": [{"title": "a"}, {"text": "no title"}]}, "cards.items[1].title is required"),
    ("tabs", {"tabs": [{"label": "one", "text": "x"}]}, "tabs.tabs must have 2-5 items"),
    ("tabs", {"tabs": [{"label": "a", "text": "x"}, {"label": "b"}]}, "tabs.tabs[1].text is required"),
    ("accordion", {"items": [{"title": "a", "text": "b"}]}, "accordion.items must have 2-8 items"),
    ("accordion", {"items": [{"title": "a", "answer": "b"}, {"title": "c", "text": "d"}]}, 'unknown field "answer"'),
    ("timeline", {"events": [{"when": "1", "title": "a"}]}, "timeline.events must have 2-12 items"),
    ("timeline", {"events": [{"when": "2023-02-30", "title": "a"}, {"when": "2024", "title": "b"}]}, "not a real calendar date"),
    ("timeline", {"events": [{"date": "1990", "title": "a"}, {"when": "2024", "title": "b"}]}, 'did you mean "when"'),
    ("proscons", {"pros": [], "cons": ["x"]}, "proscons.pros must have 1-6 items"),
    ("proscons", {"pros": ["a"]}, "proscons.cons is required"),
    ("proscons", {"pros": ["a"], "cons": [3]}, "proscons.cons[0] must be text"),
    ("progress", {"items": [{"label": "a", "value": 13, "max": 12}]}, "value must be between 0 and max (12)"),
    ("progress", {"items": [{"label": "a", "value": -1}]}, "value must be between 0 and max (100)"),
    ("progress", {"items": [{"label": "a", "value": 1, "max": 0}]}, "max must be above 0"),
    ("progress", {"items": [{"label": "a", "value": "7"}]}, "progress.items[0].value must be a finite number"),
    ("links", {"items": [{"title": "a", "url": "javascript:alert(1)"}]}, "must be an http or https URL"),
    ("links", {"items": [{"title": "a", "url": "data:text/html,<script>1</script>"}]}, "must be an http or https URL"),
    ("links", {"items": [{"title": "a", "url": "ftp://example.com/x"}]}, "must be an http or https URL"),
    ("links", {"items": [{"title": "a", "url": "https://user:pw@example.com/"}]}, "must not contain credentials"),
    ("links", {"items": [{"title": "a", "url": "https://exa mple.com/"}]}, "without spaces"),
    ("links", {"items": [{"title": "a", "url": "/relative/path"}]}, "must be an http or https URL"),
    ("links", {"items": [{"title": "a", "url": "https://example.com:99999/"}]}, "not a valid URL"),
    ("kv", {"items": [{"k": "a", "v": "b"}]}, "kv.items must have 2-14 items"),
    ("kv", {"items": [{"k": "a", "v": "b"}, {"k": "c"}]}, "kv.items[1].v is required"),
    ("table", {"columns": ["a", "b"], "rows": [["1", "2"], ["3"]]}, "table.rows[1] has 1 cells but 2 columns"),
    ("table", {"columns": ["a", "b", "c", "d"], "rows": [["1", "2", "3"]]}, "table.rows[0] has 3 cells but 4 columns"),
    ("table", {"columns": ["a"], "rows": [["1"]]}, "table.columns must have 2-6 items"),
    ("table", {"columns": ["a", "b"], "rows": []}, "table.rows must have 1-30 items"),
    ("table", {"columns": ["a", "b"], "rows": [["1", "2"]], "highlight": 2}, "highlight must be a column index below 2"),
    ("table", {"columns": ["a", "b"], "rows": [["1", "2"]], "highlight": True}, "table.highlight must be a whole number"),
    ("table", {"columns": ["a", "b"], "rows": [["1", "2"]], "align": ["left"]}, "table.align must have one entry per column"),
    ("table", {"columns": ["a", "b"], "rows": [[None, "2"]]}, "table.rows[0][0] must be text or a number"),
    ("table", {"columns": ["a", "b"], "rows": [[["nested"], "2"]]}, "table.rows[0][0] must be text or a number"),
    ("steps", {"steps": [{"title": "only"}]}, "steps.steps must have 2-10 items"),
    ("steps", {"steps": [{"title": "a"}, {"title": ""}]}, "steps.steps[1].title must not be empty"),
]

# oversize: (component, data, substring)
OVERSIZE = [
    ("callout", {"tone": "info", "text": S(301)}, "callout.text is too long (301 characters, at most 300)"),
    ("callout", {"tone": "info", "title": S(61), "text": "x"}, "callout.title is too long"),
    ("stats", {"items": [{"label": S(41), "value": 1}]}, "stats.items[0].label is too long"),
    ("stats", {"items": [{"label": "a", "value": S(25)}]}, "stats.items[0].value is too long"),
    ("cards", {"items": [{"title": S(61)}, {"title": "b"}]}, "cards.items[0].title is too long"),
    ("tabs", {"tabs": [{"label": "a", "text": S(601)}, {"label": "b", "text": "x"}]}, "tabs.tabs[0].text is too long"),
    ("tabs", {"tabs": [{"label": "a", "text": "x", "code": S(801)}, {"label": "b", "text": "x"}]}, "tabs.tabs[0].code is too long"),
    ("accordion", {"items": [{"title": "a", "text": S(501)}, {"title": "b", "text": "x"}]}, "accordion.items[0].text is too long"),
    ("timeline", {"events": [{"when": S(41), "title": "a"}, {"when": "1", "title": "b"}]}, "timeline.events[0].when is too long"),
    ("proscons", {"pros": [S(121)], "cons": ["x"]}, "proscons.pros[0] is too long"),
    ("progress", {"items": [{"label": S(51), "value": 1}]}, "progress.items[0].label is too long"),
    ("links", {"items": [{"title": "a", "url": "https://example.com/" + S(300)}]}, "links.items[0].url is too long"),
    ("kv", {"items": [{"k": "a", "v": S(121)}, {"k": "b", "v": "x"}]}, "kv.items[0].v is too long"),
    ("table", {"columns": ["a", S(31)], "rows": [["1", "2"]]}, "table.columns[1] is too long"),
    ("table", {"columns": ["a", "b"], "rows": [[S(81), "2"]]}, "table.rows[0][0] is too long"),
    ("table", {"columns": ["a", "b"], "rows": [["1", "2"]] * 31}, "table.rows must have 1-30 items (got 31)"),
    ("steps", {"steps": [{"title": S(81)}, {"title": "b"}]}, "steps.steps[0].title is too long"),
    # every field within its own limit, whole payload over 4000 characters
    ("accordion", {"items": [{"title": S(100), "text": S(500)}] * 8}, "data is too large"),
]



def _n(i, label, **k):
    return {"id": i, "label": label, **k}

VALID.update({
    "flowchart": [
        {"component": "flowchart", "title": "Sign-in flow", "data": {"nodes": [
            _n("start", "User opens app", shape="start", role="primary"), _n("creds", "Enter credentials", sub="email and password", shape="io"),
            _n("check", "Valid?", shape="decision", role="warning"), _n("mfa", "Second factor", sub="code from authenticator app"),
            _n("home", "Show dashboard", role="success"), _n("fail", "Show error", role="danger", sub="3 tries, then lock"), _n("end", "Done", shape="end")],
            "edges": [{"from": "start", "to": "creds"}, {"from": "creds", "to": "check"}, {"from": "check", "to": "mfa", "label": "yes"},
                      {"from": "check", "to": "fail", "label": "no"}, {"from": "fail", "to": "creds", "label": "retry"},
                      {"from": "mfa", "to": "home"}, {"from": "home", "to": "end"}]}},
        {"component": "flowchart", "title": "Build pipeline", "data": {"direction": "LR", "nodes": [
            _n("a", "Commit", role="primary"), _n("b", "Build"), _n("c", "Test", sub="unit + integration"), _n("d", "Deploy", role="success"), _n("e", "Rollback", role="danger")],
            "edges": [{"from": "a", "to": "b"}, {"from": "b", "to": "c"}, {"from": "c", "to": "d", "label": "pass"}, {"from": "c", "to": "e", "label": "fail"}, {"from": "a", "to": "d", "label": "hotfix"}]}},
        {"component": "flowchart", "data": {"nodes": [_n("a", "Alpha"), _n("b", "Beta"), _n("c", "Gamma"), _n("x", "Lonely island")],
            "edges": [{"from": "a", "to": "b"}, {"from": "b", "to": "c"}, {"from": "c", "to": "a", "label": "loop"}, {"from": "a", "to": "a", "label": "self"}]}},
        {"component": "flowchart", "data": {"nodes": [_n("a", "A very long label that goes on and on ok", sub="and a long subtitle that needs wrapping or cutting somewhere"), _n("b", "Short")],
            "edges": [{"from": "a", "to": "b", "label": "a long edge label here"}]}},
    ],
    "state": [
        {"component": "state", "title": "Order lifecycle", "data": {"states": [
            {"id": "s", "kind": "start"}, {"id": "new", "label": "Placed"}, {"id": "paid", "label": "Paid", "role": "primary"},
            {"id": "ship", "label": "Shipped", "sub": "tracking issued"}, {"id": "done", "label": "Delivered", "role": "success"},
            {"id": "canc", "label": "Cancelled", "role": "danger"}, {"id": "e", "kind": "end"}],
            "transitions": [{"from": "s", "to": "new"}, {"from": "new", "to": "paid", "label": "payment ok"}, {"from": "new", "to": "canc", "label": "timeout"},
                            {"from": "paid", "to": "ship", "label": "packed"}, {"from": "ship", "to": "ship", "label": "re-route"}, {"from": "ship", "to": "done"},
                            {"from": "done", "to": "e"}, {"from": "canc", "to": "e"}]}},
    ],
    "sequence": [
        {"component": "sequence", "title": "Load a profile", "data": {"participants": [
            {"id": "u", "label": "Browser"}, {"id": "api", "label": "API", "role": "primary"}, {"id": "db", "label": "Database"}],
            "steps": [{"from": "u", "to": "api", "text": "GET /profile", "activate": True}, {"from": "api", "to": "db", "text": "SELECT user", "activate": True},
                      {"over": "db", "note": "Index lookup, about 2 ms"}, {"from": "db", "to": "api", "text": "row", "reply": True},
                      {"from": "api", "to": "api", "text": "build JSON"}, {"from": "api", "to": "u", "text": "200 OK with the profile payload", "reply": True}]}},
    ],
    "tree": [
        {"component": "tree", "title": "Engineering org", "data": {"root": {"label": "CTO", "sub": "Ada", "role": "primary", "children": [
            {"label": "Platform", "sub": "4 people", "children": [{"label": "Infra"}, {"label": "Data", "role": "success"}]},
            {"label": "Product", "sub": "6 people", "children": [{"label": "Web"}, {"label": "Mobile"}, {"label": "Design", "role": "warning"}]},
            {"label": "Security"}]}}},
    ],
    "architecture": [
        {"component": "architecture", "title": "Web app", "data": {"groups": [
            {"id": "c", "label": "Clients", "nodes": [_n("web", "Web app", sub="React", glyph="W"), _n("ios", "iOS app", glyph="i")]},
            {"id": "b", "label": "Backend", "role": "primary", "nodes": [_n("gw", "API gateway", sub="auth, rate limits"), _n("svc", "Orders service"), _n("q", "Queue", sub="async jobs")]},
            {"id": "d", "label": "Data", "nodes": [_n("pg", "PostgreSQL", glyph="DB"), _n("cache", "Redis cache")]}],
            "links": [{"from": "web", "to": "gw", "label": "HTTPS"}, {"from": "ios", "to": "gw"}, {"from": "gw", "to": "svc"},
                      {"from": "svc", "to": "pg", "label": "SQL"}, {"from": "svc", "to": "cache"}, {"from": "svc", "to": "q"}]}},
    ],
    "cycle": [
        {"component": "cycle", "title": "Release loop", "data": {"center": "Ship weekly", "steps": [
            {"label": "Plan", "sub": "pick the work", "glyph": "1"}, {"label": "Build", "sub": "small changes"}, {"label": "Test"}, {"label": "Release"}, {"label": "Learn", "sub": "metrics and feedback"}]}},
    ],
    "matrix": [
        {"component": "matrix", "title": "Where to start", "data": {"x_label": "Effort", "y_label": "Impact", "x_low": "low", "x_high": "high", "y_low": "low", "y_high": "high",
            "quadrants": ["Quick wins", "Big bets", "Fill-ins", "Skip"], "items": [
            {"label": "Search", "x": 25, "y": 80, "role": "success"}, {"label": "Dark mode", "x": 15, "y": 35}, {"label": "Rewrite", "x": 85, "y": 70, "role": "warning"},
            {"label": "Export", "x": 70, "y": 20}, {"label": "Onboarding", "x": 30, "y": 62}]}},
    ],
    "venn": [
        {"component": "venn", "title": "Skills", "data": {"sets": [{"label": "Design", "items": ["Layout", "Color"]}, {"label": "Code", "items": ["Rust", "Tests"]}, {"label": "Product", "items": ["Roadmap"]}],
            "overlap": {"label": "Unicorn", "items": ["Founder"]}}},
    ],
    "gantt": [
        {"component": "gantt", "title": "Website launch", "data": {"today": "2026-03-12", "tasks": [
            {"id": "d", "name": "Design", "start": "2026-03-02", "end": "2026-03-13", "role": "primary"}, {"id": "b", "name": "Build", "after": "d", "days": 14},
            {"id": "t", "name": "Test", "after": "b", "days": 7, "role": "warning"}, {"name": "Write copy", "start": "2026-03-09", "days": 10},
            {"name": "Launch", "start": "2026-04-03", "days": 1, "role": "success"}]}},
    ],
    "chart": [
        {"component": "chart", "title": "Revenue by quarter", "data": {"type": "bar", "labels": ["Q1", "Q2", "Q3", "Q4"], "y_label": "USD (millions)", "x_label": "Quarter",
            "series": [{"name": "2025", "values": [1.2, 1.8, 1.5, 2.4]}, {"name": "2026", "values": [1.6, 2.1, 2.2, 3.0]}]}},
        {"component": "chart", "title": "Traffic by source", "data": {"type": "stacked", "labels": ["Mon", "Tue", "Wed", "Thu", "Fri"], "y_label": "Visits",
            "series": [{"name": "Search", "values": [120, 140, 135, 160, 150]}, {"name": "Direct", "values": [60, 70, 65, 80, 75]}, {"name": "Social", "values": [30, 45, 40, 55, 90]}]}},
        {"component": "chart", "title": "Languages (users, thousands)", "data": {"type": "hbar", "labels": ["Python", "JavaScript", "Rust", "Go", "Swift"], "series": [{"name": "Users", "values": [820, 760, 210, 330, 150]}]}},
        {"component": "chart", "title": "Temperature", "data": {"type": "line", "labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"], "y_label": "Degrees C", "unit": "C",
            "series": [{"name": "Lisbon", "values": [12, 13, 15, 17, 20, 24, 27, 27]}, {"name": "Oslo", "values": [-4, -3, 1, 6, 12, 16, 19, 18]}]}},
        {"component": "chart", "title": "Storage used", "data": {"type": "area", "labels": ["W1", "W2", "W3", "W4", "W5", "W6"], "y_label": "GB", "series": [{"name": "Photos", "values": [10, 14, 18, 25, 31, 36]}]}},
        {"component": "chart", "title": "Budget split", "data": {"type": "pie", "labels": ["Rent", "Food", "Travel", "Savings"], "series": [{"name": "Share", "values": [45, 25, 10, 20]}]}},
        {"component": "chart", "title": "Browser share", "data": {"type": "donut", "labels": ["Firefox", "Chrome", "Safari", "Other"], "series": [{"name": "Share", "values": [8, 61, 20, 11]}], "unit": "%"}},
        {"component": "chart", "title": "Height vs weight", "data": {"type": "scatter", "x_label": "Height (cm)", "y_label": "Weight (kg)", "series": [
            {"name": "Group A", "points": [[160, 55], [165, 60], [170, 66], [175, 72], [180, 79], [185, 85]]}, {"name": "Group B", "points": [[158, 62], [166, 58], [172, 75], [178, 70], [183, 92]]}]}},
        {"component": "chart", "title": "Response times", "data": {"type": "histogram", "x_label": "ms", "y_label": "Requests", "bins": 8,
            "series": [{"name": "latency", "values": [12, 15, 18, 22, 22, 25, 26, 28, 30, 31, 33, 35, 36, 38, 40, 41, 44, 48, 52, 55, 61, 75, 90, 140]}]}},
        {"component": "chart", "title": "Team skills", "data": {"type": "radar", "labels": ["Speed", "Quality", "Docs", "Tests", "Design"], "max": 10,
            "series": [{"name": "Team A", "values": [8, 6, 4, 7, 5]}, {"name": "Team B", "values": [5, 8, 7, 6, 8]}]}},
        {"component": "chart", "title": "Disk usage", "data": {"type": "gauge", "unit": "%", "max": 100, "series": [{"name": "Disk", "values": [72]}]}},
        {"component": "chart", "title": "Sessions by hour", "data": {"type": "heatmap", "labels": ["9", "12", "15", "18", "21"], "series": [
            {"name": "Mon", "values": [3, 8, 5, 2, 1]}, {"name": "Tue", "values": [4, 9, 6, 3, 2]}, {"name": "Wed", "values": [2, 7, 9, 5, 2]}, {"name": "Thu", "values": [5, 6, 4, 8, 3]}, {"name": "Fri", "values": [1, 4, 3, 9, 7]}]}},
    ],
})
VALID["stats"].append({"component": "stats", "title": "This week", "data": {"items": [
    {"label": "Signups", "value": 482, "delta": "+12%", "trend": "up", "spark": [3, 5, 4, 7, 6, 9, 11]},
    {"label": "Errors", "value": "0.4%", "delta": "-0.1 pt", "trend": "down", "spark": [5, 4, 4, 3, 3, 2, 2]}]}})

G = lambda ids, edges: {"nodes": [_n(i, i.upper()) for i in ids], "edges": [{"from": a, "to": b} for a, b in edges]}
INVALID += [
    ("flowchart", G(["a", "b"], [("a", "z")]), 'flowchart.edges[0].to "z" is not a node id'),
    ("flowchart", {"nodes": [_n("a", "A"), _n("a", "B")], "edges": [{"from": "a", "to": "a"}]}, 'is used twice'),
    ("flowchart", {"nodes": [_n("a b", "A"), _n("c", "B")], "edges": [{"from": "c", "to": "c"}]}, "flowchart.nodes[0].id must be an id"),
    ("flowchart", {"nodes": [_n("a", "A")], "edges": [{"from": "a", "to": "a"}]}, "flowchart.nodes must have 2-24 items"),
    ("flowchart", {"nodes": [_n("a", "A"), _n("b", "B", shape="hexagon")], "edges": [{"from": "a", "to": "b"}]}, "shape must be one of process|decision|start|end|io"),
    ("flowchart", {"nodes": [_n("a", "A"), _n("b", "B")], "edges": []}, "flowchart.edges must have 1-40 items"),
    ("flowchart", {"direction": "diagonal", "nodes": [_n("a", "A"), _n("b", "B")], "edges": [{"from": "a", "to": "b"}]}, "flowchart.direction must be one of TB|LR"),
    ("flowchart", {"nodes": [_n("a", "A"), _n("b", "B")], "edges": [{"from": "a", "to": "b", "text": "x"}]}, 'unknown field "text"'),
    ("state", {"states": [{"id": "a", "label": "A"}, {"id": "b"}], "transitions": [{"from": "a", "to": "b"}]}, "states[1].label is required"),
    ("state", {"states": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "transitions": [{"from": "a", "to": "q"}]}, 'states'),
    ("sequence", {"participants": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "steps": [{"from": "a", "to": "zz", "text": "hi"}]}, 'steps[0].to "zz" is not a participant id'),
    ("sequence", {"participants": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "steps": [{"from": "a", "to": "b"}]}, "steps[0].text is required for a message"),
    ("sequence", {"participants": [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}], "steps": [{"over": "a"}]}, "is a note"),
    ("sequence", {"participants": [{"id": "a", "label": "A"}], "steps": [{"over": "a", "note": "x"}]}, "sequence.participants must have 2-6 items"),
    ("tree", {"root": {"label": "r", "children": [{"label": "1", "children": [{"label": "2", "children": [{"label": "3", "children": [{"label": "4", "children": [{"label": "5"}]}]}]}]}]}}, "nested too deep"),
    ("tree", {"root": {"label": "r", "children": [{"label": str(i)} for i in range(9)]}}, "at most 8 nodes"),
    ("tree", {"root": {"label": "r", "children": [{"label": f"c{i}", "children": [{"label": f"g{i}{j}"} for j in range(6)]} for i in range(7)]}}, "nodes, at most 40"),
    ("tree", {"root": {"title": "r"}}, 'unknown field "title"'),
    ("architecture", {"groups": [{"id": "g", "label": "G", "nodes": [_n("a", "A")]}], "links": [{"from": "a", "to": "nope"}]}, 'is not a node id'),
    ("architecture", {"groups": [{"id": "g", "label": "G", "nodes": [_n("a", "A")]}, {"id": "h", "label": "H", "nodes": [_n("a", "B")]}], "links": []}, "used twice"),
    ("architecture", {"groups": [], "links": []}, "architecture.groups must have 1-5 items"),
    ("cycle", {"steps": [{"label": "a"}, {"label": "b"}]}, "cycle.steps must have 3-8 items"),
    ("matrix", {"x_label": "x", "y_label": "y", "items": [{"label": "a", "x": 101, "y": 5}]}, "matrix.items[0].x must be between 0 and 100"),
    ("matrix", {"x_label": "x", "y_label": "y", "quadrants": ["a", "b"], "items": [{"label": "a", "x": 1, "y": 5}]}, "matrix.quadrants must have 4-4 items"),
    ("venn", {"sets": [{"label": "only"}]}, "venn.sets must have 2-3 items"),
    ("venn", {"sets": [{"label": "a", "items": ["1", "2", "3", "4", "5"]}, {"label": "b"}]}, "venn.sets[0].items must have 0-4 items"),
    ("gantt", {"tasks": [{"name": "a", "start": "2026-02-30", "days": 3}]}, "not a real calendar date"),
    ("gantt", {"tasks": [{"name": "a", "start": "2026-03-03"}]}, "needs end or days"),
    ("gantt", {"tasks": [{"name": "a", "days": 3}]}, "needs start or after"),
    ("gantt", {"tasks": [{"name": "a", "start": "2026-03-03", "end": "2026-03-01"}]}, "ends before it starts"),
    ("gantt", {"tasks": [{"id": "a", "name": "a", "after": "b", "days": 1}, {"id": "b", "name": "b", "after": "a", "days": 1}]}, "loop of after links"),
    ("gantt", {"tasks": [{"name": "a", "after": "ghost", "days": 1}]}, '"ghost" is not a task id'),
    ("gantt", {"tasks": [{"id": "x", "name": "a", "start": "2026-01-01", "days": 1}, {"id": "x", "name": "b", "start": "2026-01-01", "days": 1}]}, "used twice"),
    ("chart", {"type": "pie", "labels": ["a", "b"], "series": [{"name": "s", "values": [1, 2, 3]}]}, "series[0] has 3 values but there are 2 labels"),
    ("chart", {"type": "bar", "series": [{"name": "s", "values": [1, 2]}]}, "labels is required for a bar chart"),
    ("chart", {"type": "bar", "labels": ["a"], "series": [{"name": "s", "points": [[1, 2]]}]}, "needs values"),
    ("chart", {"type": "scatter", "series": [{"name": "s", "values": [1, 2]}]}, "needs points"),
    ("chart", {"type": "scatter", "series": [{"name": f"s{i}", "points": [[1, 2]]} for i in range(4)]}, "at most 3 series for a scatter"),
    ("chart", {"type": "pie", "labels": ["a", "b"], "series": [{"name": "s", "values": [-1, 2]}]}, "non-negative"),
    ("chart", {"type": "pie", "labels": ["a", "b"], "series": [{"name": "s", "values": [0, 0]}]}, "not all zero"),
    ("chart", {"type": "pie", "labels": ["a"], "series": [{"name": "s", "values": [1]}]}, "2-8 slices"),
    ("chart", {"type": "stacked", "labels": ["a"], "series": [{"name": "s", "values": [-1]}]}, "non-negative for a stacked"),
    ("chart", {"type": "radar", "labels": ["a", "b"], "series": [{"name": "s", "values": [1, 2]}]}, "3-8 axes"),
    ("chart", {"type": "gauge", "series": [{"name": "s", "values": [120]}]}, "between 0 and max (100)"),
    ("chart", {"type": "gauge", "series": [{"name": "s", "values": [1, 2]}]}, "exactly one value"),
    ("chart", {"type": "histogram", "series": [{"name": "s", "values": [1]}]}, "at least 2 numbers"),
    ("chart", {"type": "heatmap", "labels": ["a"], "series": [{"name": "s", "values": [1]}]}, "2-12 columns"),
    ("chart", {"type": "donut", "labels": ["a", "b"], "series": [{"name": "s", "values": [float("nan"), 1]}]}, "finite number"),
    ("chart", {"type": "line", "labels": ["a", "b"], "series": [{"name": "s", "values": [1, "2"]}]}, "series[0].values[1] must be a finite number"),
    ("chart", {"type": "pie3d", "labels": ["a", "b"], "series": [{"name": "s", "values": [1, 2]}]}, "chart.type must be one of"),
    ("chart", {"type": "line", "labels": ["a", "b"], "series": [{"name": "s", "values": [1, 2], "colour": "red"}]}, 'unknown field "colour"'),
    ("chart", {"type": "line", "labels": ["a", "b"], "series": [{"name": f"s{i}", "values": [1, 2]} for i in range(9)]}, "chart.series must have 1-8 items"),
]
OVERSIZE += [
    ("flowchart", {"nodes": [_n(f"n{i}", "x") for i in range(25)], "edges": [{"from": "n0", "to": "n1"}]}, "flowchart.nodes must have 2-24 items (got 25)"),
    ("flowchart", {"nodes": [_n("a", S(41)), _n("b", "b")], "edges": [{"from": "a", "to": "b"}]}, "flowchart.nodes[0].label is too long"),
    ("flowchart", {"nodes": [_n("a", "a", sub=S(61)), _n("b", "b")], "edges": [{"from": "a", "to": "b"}]}, "flowchart.nodes[0].sub is too long"),
    ("flowchart", {"nodes": [_n("a", "a"), _n("b", "b")], "edges": [{"from": "a", "to": "b", "label": S(25)}]}, "flowchart.edges[0].label is too long"),
    ("flowchart", {"nodes": [_n("abcdefghijklmnopq", "a"), _n("b", "b")], "edges": [{"from": "b", "to": "b"}]}, "must be an id of 1-16"),
    ("flowchart", {"nodes": [_n(f"n{i:02d}", S(40), sub=S(60), role="primary", shape="process", glyph="abcd") for i in range(24)], "edges": [{"from": "n00", "to": "n01", "label": S(24)}] * 40}, "data is too large"),
    ("sequence", {"participants": [_n("a", "a"), _n("b", "b")], "steps": [{"from": "a", "to": "b", "text": S(61)}]}, "steps[0].text is too long"),
    ("sequence", {"participants": [_n("a", "a"), _n("b", "b")], "steps": [{"over": "a", "note": S(81)}]}, "steps[0].note is too long"),
    ("tree", {"root": {"label": S(41)}}, "tree.root.label is too long"),
    ("architecture", {"groups": [{"id": "g", "label": "G", "nodes": [_n(f"n{i}", "x") for i in range(7)]}], "links": []}, "nodes must have 1-6 items (got 7)"),
    ("cycle", {"steps": [{"label": "x"}] * 9}, "cycle.steps must have 3-8 items (got 9)"),
    ("matrix", {"x_label": S(31), "y_label": "y", "items": [{"label": "a", "x": 1, "y": 1}]}, "matrix.x_label is too long"),
    ("gantt", {"tasks": [{"name": "t", "start": "2026-01-01", "days": 1}] * 21}, "gantt.tasks must have 1-20 items (got 21)"),
    ("gantt", {"tasks": [{"name": "t", "start": "2000-01-01", "end": "2026-01-01"}]}, "spans more than 10 years"),
    ("chart", {"type": "line", "labels": ["a"] * 41, "series": [{"name": "s", "values": [1] * 41}]}, "chart.labels must have 1-40 items (got 41)"),
    ("chart", {"type": "line", "labels": ["a"] * 40, "series": [{"name": f"s{i}", "values": [1] * 40} for i in range(6)]}, "has 240 data points, at most 200"),
    ("chart", {"type": "scatter", "series": [{"name": "s", "points": [[1, 2]] * 201}]}, "chart.series[0].points must have 1-200 items (got 201)"),
    ("chart", {"type": "histogram", "series": [{"name": S(31), "values": [1, 2]}]}, "chart.series[0].name is too long"),
]


def xss_variants():
    """Every free-text field of every sample replaced by each XSS string (still valid: it is only text)."""
    keep = {"tone", "trend", "url", "unit", "id", "from", "to", "over", "after", "type", "direction", "kind", "shape", "role", "start", "end", "today", "glyph", "days", "max", "bins"}   # enum-like fields and the URL stay valid
    out = []
    for comp, calls in VALID.items():
        for payload, short in zip(XSS, XSS_SHORT):
            def sub(o, key=""):
                if isinstance(o, dict):
                    return {k: (x if k in keep else sub(x, k)) for k, x in o.items()}
                if isinstance(o, list):
                    return [sub(x, key) for x in o]
                if isinstance(o, str):
                    return payload if key in ("text", "verdict", "pros", "cons") else short
                return o
            call = json.loads(json.dumps(calls[0]))
            call["data"] = sub(call["data"])
            call["title"] = payload
            if comp == "timeline":   # keep a real date out of the ISO pattern: free text is fine
                pass
            out.append(call)
    return out


def _finite(o):
    if isinstance(o, float):
        return o == o and abs(o) != float("inf")
    if isinstance(o, dict):
        return all(_finite(v) for v in o.values())
    if isinstance(o, list):
        return all(_finite(v) for v in o)
    return True


if __name__ == "__main__":
    print(json.dumps({"valid": VALID, "invalid": [[c, d, m] for c, d, m in INVALID if _finite(d)],
                      "oversize": [[c, d, m] for c, d, m in OVERSIZE], "xss": xss_variants()}, allow_nan=False, indent=1))
