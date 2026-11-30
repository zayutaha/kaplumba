#!/usr/bin/env python3
"""Check display routing and skill order using a battery.py receipt."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
DISPLAY = {"list_skills", "read_skill", "render_component", "render_widget", "draw_chart", "draw_svg"}


def check(case, row):
    if row["error"]:
        return row["error"]
    calls = [call for call in row["calls"] if call["name"] in DISPLAY]
    skill = case["skill"]
    if skill is None:
        if calls or not row["final_text"].strip():
            return "expected a Markdown answer with no display calls"
        return None

    if any(call["name"] == "list_skills" for call in calls):
        return "expected the known skill ID without a discovery call"
    if any(call["name"] not in {"read_skill", "render_component"} for call in calls):
        return "unexpected display tool"
    reads = [call for call in calls if call["name"] == "read_skill"]
    if (len(reads) != 1 or not reads[0]["ok"]
            or not isinstance(reads[0]["args"], dict) or reads[0]["args"].get("id") != skill):
        return f"expected one successful read of {skill}"
    renders = [call for call in calls if call["name"] == "render_component" and call["ok"]]
    if len(renders) != 1 or renders[0]["component"] not in case["expected"]:
        return f"expected one successful render from {case['expected']}"
    if calls.index(reads[0]) >= calls.index(renders[0]):
        return "expected the skill before the component"
    return None


def main():
    cases = {case["id"]: case for case in json.loads((ROOT / "cases.json").read_text())}
    rows = json.loads(Path(sys.argv[1]).read_text())["rows"]
    if not rows:
        raise SystemExit("no recorded cases")
    failures = []
    for row in rows:
        case_id = row["id"]
        error = check(cases[case_id], row)
        if error:
            failures.append(case_id)
        print(f"{case_id}: {error or 'pass'}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
