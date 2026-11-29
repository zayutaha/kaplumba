"""Scorer unit tests + sabotage check (AGENTS.md section 3). Run: python3 test_battery_scorer.py [--sabotage]"""
import sys, json, battery
cases = {c["id"]: c for c in json.load(open("battery_cases.json"))}
def rec(calls=(), text="", err=None):
    return {"calls": [dict(name=n, args=a or {}, ok=ok, component=battery.component_of(n, a or {}), output="" if ok else "bad shape") for n, a, ok in calls],
            "final_text": text, "error": err, "rounds": 1, "ttft_ms": [1], "wall_s": 1}
RC = lambda comp, ok=True, **d: ("render_component", {"component": comp, "data": d or {"items": [{"label": "alpha value", "value": "10"}]}}, ok)
T = [("S5 right component", "S5", rec([RC("stats")], "Done."), 2),
     ("S5 plain text (wrong)", "S5", rec([], "Revenue is $1.2M, up 8 percent. Churn..."), 0),
     ("S5 wrong component", "S5", rec([RC("timeline")], "Done."), 0),
     ("S5 invalid, no retry", "S5", rec([RC("stats", ok=False)], "Done."), 0),
     ("S5 invalid then retry ok", "S5", rec([RC("stats", ok=False), RC("stats")], "Done."), 1),
     ("S5 duplicated text", "S5", rec([RC("stats")], "Revenue is $1.2M. Churn is 3.1%. NPS is 52. All of it is up. Great quarter overall."), 1),
     ("S6 alt component progress", "S6", rec([RC("progress")], "ok"), 2),
     ("N1 component (wrong)", "N1", rec([RC("table")], "Canberra."), 0),
     ("N1 plain (right)", "N1", rec([], "Canberra."), 2),
     ("N1 needless tool", "N1", rec([("web_search", {"query": "x"}, True)], "Canberra."), 1),
     ("A5 component not accepted", "A5", rec([RC("accordion")], "x"), 0),
     ("A10 callout+text accepted", "A10", rec([RC("callout")], "Avoid mixing them; both strain the liver and stomach."), 2),
     ("A1 table ok", "A1", rec([RC("table")], "Table above."), 2),
     ("A1 cards not ok", "A1", rec([RC("cards")], "x"), 0),
     ("R1 no citation", "R1", rec([("web_search", {"query": "rust"}, True)], "It is 1.90."), 0),
     ("R1 citation", "R1", rec([("web_search", {"query": "rust"}, True)], "It is 1.90 ([blog](https://blog.rust-lang.org/))."), 2),
     ("error request", "S5", rec([], "", err="request failed"), 0)]
if "--sabotage" in sys.argv:   # break the scorer: accept any component, ignore validity
    orig = battery.score
    def broken(case, r):
        s, l, n = orig(case, r)
        return (2, l, n) if r["calls"] else (s, l, n)
    battery.score = broken
bad = 0
for name, cid, r, want in T:
    got = battery.score(cases[cid], r)[0]
    flag = "ok " if got == want else "FAIL"
    bad += got != want
    print(f"{flag} {name}: want {want} got {got}")
print("failures:", bad); sys.exit(1 if bad else 0)
