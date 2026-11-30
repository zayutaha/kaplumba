#!/usr/bin/env python3
"""Interleaved A/B over Studio gateways using battery.py's arms and tool loop (unmodified). Test helper only.

Differences from running battery.py directly, all additive:
  * each arm's system prompt starts with the page's fixed formatting line, read from studio.html, so the
    model sees what the page sends (minus the per-turn control policy message);
  * every assistant message's text across the tool loop is kept in row["all_text"] (battery keeps only the
    last round's text), so a long Markdown guide written before a component is still counted.
Arms: current = --ref-port (baseline gateway), new = --port (candidate gateway). Receipts work with both
check_visual_routing.py and spec/studio-rich-routing/check_skill_routing.py.
Example:
  python3 run_ab.py --port 18830 --ref-port 18821 --cases cases.json --effort low --samples 1 --out /tmp/ab.json
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RC = HERE.parent / "studio-rich-components"
sys.path.insert(0, str(RC))
import battery  # noqa: E402

_texts = []
_http = battery.http


def _recording_http(method, url, body=None, timeout=600, headers=None):
    r = _http(method, url, body, timeout, headers)
    if url.endswith("/v1/chat/completions"):
        _texts.append((r["choices"][0]["message"].get("content") or "").strip())
    return r


battery.http = _recording_http


def page_formatting():
    src = (RC / "work" / "studio.html").read_text()
    m = re.search(r'const formatting = "([^"]+)";', src)
    if not m:
        raise SystemExit("formatting line not found in studio.html")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ref-port", type=int, default=18821)
    ap.add_argument("--arms", default="current,new")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cases = json.loads(Path(a.cases).read_text())
    if a.ids:
        cases = [c for c in cases if c["id"] in a.ids.split(",")]
    fmt = page_formatting()
    arms = a.arms.split(",")
    cfgs = {}
    for arm in arms:
        cfg = battery.build_arm(arm, a.port, a.ref_port)
        cfg["system"] = fmt + "\n\n" + cfg["system"]
        cfgs[arm] = cfg
        print(f"arm {arm}: port {cfg['src']}, system {len(cfg['system'])} chars", flush=True)
    rows = []
    for case in cases:
        for s in range(a.samples):
            for arm in arms:
                _texts.clear()
                tool_port = cfgs[arm]["src"]
                rec = battery.run_case(case, cfgs[arm], tool_port, a.effort, None, tool_port=tool_port)
                rec["all_text"] = "\n\n".join(t for t in _texts if t)
                rows.append({"arm": arm, "id": case["id"], "cls": case["cls"], "sample": s, "effort": a.effort,
                             "prompt": case["prompt"], **rec})
                print(f"[{arm:7}] {case['id']:4} s{s} calls={[c['name'] + (':' + str(c['component']) if c['component'] else '') for c in rec['calls']]} "
                      f"text={len(rec['all_text'])} {rec['wall_s']}s {rec['error'] or ''}", flush=True)
                Path(a.out).write_text(json.dumps({"args": vars(a), "rows": rows}, indent=1, ensure_ascii=False))
    print("wrote", a.out, time.strftime("%H:%M:%S"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
