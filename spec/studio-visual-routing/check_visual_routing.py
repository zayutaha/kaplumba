#!/usr/bin/env python3
"""Score a run_ab.py receipt against spec/studio-visual-routing/cases.json. Test helper only.

Classes:
  N  no display calls, non-empty answer
  S  one of case["skill"] read (no list_skills) before the first successful render whose component is in
     case["expected"]; more visuals are allowed
  L  long guide: the Markdown across the turn is at least case["min_text"] characters (content not squeezed
     into a box); display calls optional, but any render must follow a read of an allowed skill and validate
Usage: check_visual_routing.py RECEIPT [--cases PATH] [--arm NAME]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
DISPLAY = {"list_skills", "read_skill", "render_component", "render_widget", "draw_chart", "draw_svg"}


def text_of(row):
    return (row.get("all_text") or row.get("final_text") or "").strip()


def check(case, row):
    if row.get("error"):
        return row["error"]
    calls = [c for c in row["calls"] if c["name"] in DISPLAY]
    text = text_of(row)
    cls = case["cls"]
    if cls == "N":
        if calls:
            return "expected Markdown only, got " + ",".join(c["name"] for c in calls)
        return None if text else "empty answer"
    if any(c["name"] == "list_skills" for c in calls):
        return "unexpected list_skills discovery call"
    if any(c["name"] in ("draw_svg", "render_widget", "draw_chart") for c in calls):
        return "unexpected display tool " + ",".join(c["name"] for c in calls if c["name"] not in ("read_skill", "render_component"))
    skills = case["skill"]
    reads = [i for i, c in enumerate(calls) if c["name"] == "read_skill" and c["ok"]
             and isinstance(c["args"], dict) and c["args"].get("id") in skills]
    renders = [i for i, c in enumerate(calls) if c["name"] == "render_component"]
    if cls == "L":
        if len(text) < case["min_text"]:
            return f"guide squeezed: {len(text)} chars of Markdown < {case['min_text']}"
        if renders and (not reads or reads[0] > renders[0]):
            return f"render without reading {skills} first"
        bad = [calls[i] for i in renders if not calls[i]["ok"] and not any(calls[j]["ok"] for j in renders if j > i)]
        if bad:
            return "render never validated: " + str(bad[0].get("output", ""))[:100]
        return None
    good = [i for i in renders if calls[i]["ok"] and calls[i]["component"] in case["expected"]]
    if not good:
        got = [calls[i]["component"] for i in renders]
        return f"expected a valid {case['expected']} render, got {got or 'none'}"
    if not reads or reads[0] > good[0]:
        return f"expected read_skill {skills} before the render"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt")
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--arm", default=None)
    a = ap.parse_args(argv)
    cases = {c["id"]: c for c in json.loads(Path(a.cases).read_text())}
    rows = [r for r in json.loads(Path(a.receipt).read_text())["rows"]
            if r["id"] in cases and (a.arm is None or r.get("arm") == a.arm)]
    if not rows:
        raise SystemExit("no recorded cases")
    fails = 0
    for r in rows:
        err = check(cases[r["id"]], r)
        fails += bool(err)
        print(f"[{r.get('arm', '-'):7}] {r['id']:4} s{r.get('sample', 0)}: {err or 'pass'}")
    print(f"pass {len(rows) - fails}/{len(rows)}")
    return int(bool(fails))


if __name__ == "__main__":
    sys.exit(main())
