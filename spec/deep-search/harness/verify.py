#!/usr/bin/env python3
"""Coordinator's independent check of harness runs (spec R15/R16).

Reads only the raw run transcripts (harness/runs/<variant>/<id>.json), never
score.py output, and reports per run and per variant/effort:
  effort actually sent, answered, citations, cited-but-never-read URLs,
  searches, distinct queries, repeated queries, repeated reads, search churn,
  tool errors, budget exits, minutes, loop flag, got-result flag,
  and whether a judge file has real per-item judgement text.

usage: verify.py [--runs-dir DIR] [--json OUT] [variant ...]
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
STOCK_REASONS = {
    "compared against the item rubric and its verified reference.",
    "required answer detail or source support was missing or incorrect.",
}
LOOP_DUP_QUERIES = 3     # repeated normalized queries in one run
LOOP_DUP_READS = 2       # same page and range read again
LOOP_CHURN = 4           # consecutive search calls with results but no read between
LINK = re.compile(r"\]\((https?://(?:[^()\s]|\([^()\s]*\))+)\)")  # allows one level of (...) inside URLs


def norm_query(q):
    words = re.findall(r"[a-z0-9]+", q.lower())
    return " ".join(sorted(words))


def norm_url(u):
    u = u.strip().split("#")[0].rstrip("/")
    return re.sub(r"^https?://(www\.)?", "", u).lower()


def args_of(part):
    a = part.get("args") or {}
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            a = {}
    return a if isinstance(a, dict) else {}


def queries_of(a):
    q = a.get("queries")
    q = q if isinstance(q, list) else [q] if isinstance(q, str) else []
    if isinstance(a.get("query"), str):
        q.append(a["query"])
    return [x for x in q if isinstance(x, str) and x.strip()]


def urls_of(a):
    u = a.get("urls")
    u = u if isinstance(u, list) else []
    for k in ("url", "uri", "href", "link"):
        if isinstance(a.get(k), str):
            u.append(a[k])
    return [x for x in u if isinstance(x, str) and x.strip()]


def judge_quality(path):
    """'real' if every line has item-specific text, 'stock' if any reason is boilerplate, None if absent."""
    if not os.path.exists(path):
        return None
    reasons = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            reasons.append(str(json.loads(line).get("reason", "")).strip().lower())
        except ValueError:
            return "unreadable"
    if not reasons:
        return None
    return "stock" if any(r in STOCK_REASONS or len(r) < 40 for r in reasons) else "real"


def check_run(path):
    r = json.load(open(path, encoding="utf-8"))
    parts = [p for m in r.get("messages", []) if m.get("role") == "assistant" for p in m.get("parts", [])]
    tools = [p for p in parts if p.get("type") == "tool"]
    texts = [p.get("text", "") for p in parts if p.get("type") == "text" and str(p.get("text", "")).strip()]
    answer = texts[-1] if texts else ""

    efforts = []
    for x in r.get("request_logs", []):
        body = x.get("request")
        if "chat/completions" in str(x.get("url")) and isinstance(body, dict):
            efforts.append(body.get("reasoning_effort"))

    seen_q, dup_q, n_q = set(), 0, 0
    seen_read, dup_reads, read_urls = set(), 0, set()
    churn = max_churn = searches = reads = errors = 0
    for p in tools:
        a, name = args_of(p), p.get("name")
        status = str(p.get("status", ""))
        if status not in ("done", "") or str(p.get("result", "")).lower().startswith(("error", "search failed")):
            errors += 1
        if name == "find_urls":
            searches += 1
            for q in queries_of(a):
                n_q += 1
                k = norm_query(q)
                dup_q += k in seen_q
                seen_q.add(k)
            churn += 1 if p.get("sources") not in (None, "", "[]", []) else 0
            max_churn = max(max_churn, churn)
        elif name == "read_page":
            reads += 1
            churn = 0
            rng = (a.get("mode") or ("full" if a.get("whole") in (True, "true", 1) else "part"),
                   a.get("start", 0), a.get("end"))
            for u in urls_of(a):
                read_urls.add(norm_url(u))
                k = (norm_url(u), rng)
                dup_reads += k in seen_read
                seen_read.add(k)

    cited = {norm_url(u) for u in LINK.findall(answer)}
    cited_unread = sorted(cited - read_urls)
    budget_exits = r.get("budget_exits") or []
    answered = len(answer.strip()) >= 40
    loop = (dup_q >= LOOP_DUP_QUERIES or dup_reads >= LOOP_DUP_READS or max_churn >= LOOP_CHURN
            or (not answered and (searches or reads)))
    base = os.path.splitext(path)[0]
    return {
        "id": r.get("id") or os.path.basename(base),
        "variant": r.get("variant") or os.path.basename(os.path.dirname(path)),
        # the answer round's level (deep's plan round always sends "low"); instant is sent as "none"
        "effort": [{"none": "instant"}.get(str(efforts[-1]), str(efforts[-1]))] if efforts else ["?"],
        "answered": answered,
        "citations": len(cited),
        "cited_unread": cited_unread,
        "searches": searches,
        "queries": n_q,
        "distinct_queries": len(seen_q),
        "dup_queries": dup_q,
        "reads": reads,
        "dup_reads": dup_reads,
        "max_churn": max_churn,
        "tool_errors": errors,
        "budget_exits": len(budget_exits),
        "minutes": round((r.get("elapsed_seconds") or 0) / 60, 1),
        "loop": loop,
        "got_result": answered and len(cited) > 0 and not cited_unread and not loop,
        "judge": judge_quality(base + ".judge.json"),
    }


def summarize(rows):
    def pct(k):
        return f"{100 * sum(bool(x[k]) for x in rows) / len(rows):.0f}%"
    mins = [x["minutes"] for x in rows]
    return {
        "runs": len(rows),
        "answered": pct("answered"),
        "got_result": pct("got_result"),
        "loop": pct("loop"),
        "runs_with_dup_queries": f"{100 * sum(x['dup_queries'] > 0 for x in rows) / len(rows):.0f}%",
        "runs_citing_unread": f"{100 * sum(bool(x['cited_unread']) for x in rows) / len(rows):.0f}%",
        "searches_median": statistics.median(x["searches"] for x in rows),
        "searches_max": max(x["searches"] for x in rows),
        "reads_median": statistics.median(x["reads"] for x in rows),
        "minutes_median": statistics.median(mins),
        "minutes_max": max(mins),
        "judge_stock_or_missing": sum(x["judge"] != "real" for x in rows),
    }


def main():
    ap = argparse.ArgumentParser(description="Independent check of harness runs (spec R15/R16).")
    ap.add_argument("variants", nargs="*", help="variant dirs under runs/ (default: all but nosearch/plan)")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    ap.add_argument("--json", help="write per-run rows here")
    a = ap.parse_args()
    variants = a.variants or sorted(d for d in os.listdir(a.runs_dir)
                                    if os.path.isdir(os.path.join(a.runs_dir, d)) and d not in ("nosearch", "plan"))
    rows = []
    for v in variants:
        for f in sorted(glob.glob(os.path.join(a.runs_dir, v, "**", "*.json"), recursive=True)):
            if f.endswith(".judge.json"):
                continue
            try:
                rows.append(check_run(f))
            except (ValueError, KeyError) as e:
                print(f"skip {f}: {e}", file=sys.stderr)
    if not rows:
        print("no runs"); return 1
    groups = defaultdict(list)
    for x in rows:
        groups[(x["variant"], "/".join(x["effort"]))].append(x)
    for (v, eff), g in sorted(groups.items()):
        print(f"== {v} · effort {eff}")
        for k, val in summarize(g).items():
            print(f"  {k:24} {val}")
        bad = [x for x in g if x["loop"] or x["cited_unread"] or not x["answered"]]
        for x in bad:
            why = [w for w, c in (("dupQ", x["dup_queries"] >= LOOP_DUP_QUERIES), ("dupRead", x["dup_reads"] >= LOOP_DUP_READS),
                                  ("churn", x["max_churn"] >= LOOP_CHURN), ("noAnswer", not x["answered"]),
                                  ("citesUnread", bool(x["cited_unread"]))) if c]
            print(f"    ! {x['id']:14} {','.join(why):24} searches={x['searches']} dupQ={x['dup_queries']} "
                  f"reads={x['reads']} dupRead={x['dup_reads']} churn={x['max_churn']} {x['minutes']}min")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
