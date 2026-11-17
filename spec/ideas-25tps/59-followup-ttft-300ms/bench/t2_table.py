#!/usr/bin/env python3
"""Turn one traced run into the spec 59 T2 breakdown table.

Reads evidence/t2/run/rep1/server.log (the server's `TTFT_TRACE {"type":"ttft_server"}`
lines and the engine's `TTFT_TRACE {"type":"ttft_prefill"}` lines) plus the harness's
result_all.json, and prints one row per phase in ms with the columns warm40, warm200
and pause200, followed by the total the trace measured, the harness's own TTFT, and the
engine's split of the prefill commands.

The engine's request id is 0 for every request (frame.request_id), so prefill lines are
attributed by position: the lines written between two server lines belong to the request
the later one ends.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = os.path.dirname(HERE)
RUN = os.path.join(SPEC, "evidence", "t2", "run")
COLUMNS = ("warm40", "warm200", "pause200")
PHASES = (("read_parse", "read+JSON parse"), ("template", "chat template"),
          ("tokenize", "tokenize"), ("images", "images (0: none)"),
          ("prepare_other", "prepare, other"), ("cache_admit_replay_wait", "cache lookup+admit+queue"),
          ("prefill", "prefill (new tokens)"), ("first_sample_drafter", "first sample+drafter"),
          ("stream_flush", "SSE flush"))


def lines(path):
    pat = re.compile(r"TTFT_TRACE (\{.*\})\s*$")
    for raw in open(path, errors="replace"):
        m = pat.search(raw)
        if m:
            yield json.loads(m.group(1))


def main():
    log = os.path.join(RUN, "rep1", "server.log")
    reps = json.load(open(os.path.join(RUN, "result_all.json")))
    if reps and isinstance(reps[0], list):
        reps = [row for rep in reps for row in rep]
    client = {r["name"]: r for r in reps}

    servers, pending, prefills = [], [], {}
    for rec in lines(log):
        if rec["type"] == "ttft_server":
            servers.append(rec)
            prefills[len(servers)] = pending
            pending = []
        else:
            pending.append(rec)
    order = [r["name"] for r in reps]
    if len(servers) != len(order):
        sys.exit(f"{len(servers)} server trace lines for {len(order)} requests: cannot pair them")
    traced = {name: rec for name, rec in zip(order, servers)}

    def cell(value, fmt="%.1f"):
        return "n/a" if value is None else fmt % value

    width = 24
    print("| %-*s | %8s | %8s | %8s |" % (width, "phase (ms)", *COLUMNS))
    print("| %s | %s | %s | %s |" % ("-" * width, "-" * 8, "-" * 8, "-" * 8))
    sums = {c: 0.0 for c in COLUMNS}
    for key, label in PHASES:
        vals = []
        for col in COLUMNS:
            v = (traced.get(col) or {}).get("phases_ms", {}).get(key)
            vals.append(v)
            sums[col] += v or 0.0
        print("| %-*s | %s | %s | %s |" % (width, label, *[cell(v) for v in vals]))
    totals = [(traced.get(c) or {}).get("total_ms") for c in COLUMNS]
    ttfts = [(client.get(c) or {}).get("ttft_ms") for c in COLUMNS]
    print("| %-*s | %s | %s | %s |" % (width, "sum of phases", *[cell(v) for v in sums.values()]))
    print("| %-*s | %s | %s | %s |" % (width, "trace total", *[cell(v) for v in totals]))
    print("| %-*s | %s | %s | %s |" % (width, "measured TTFT", *[cell(v) for v in ttfts]))
    ok = True
    for col, s, t in zip(COLUMNS, sums.values(), ttfts):
        err = abs(s - t) / t * 100.0 if t else 100.0
        ok = ok and err <= 5.0
        print(f"{col}: phase sum vs measured TTFT = {err:.2f}%")
    print(f"phases sum to measured TTFT within 5%: {ok}")

    print("\nengine prefill split (sum over the request's prefill command passes):")
    print("| %-*s | %8s | %8s | %8s |" % (width, "prefill command", *COLUMNS))
    print("| %s | %s | %s | %s |" % ("-" * width, "-" * 8, "-" * 8, "-" * 8))
    keys = (("wall_ms", "wall"), ("gpu_ms", "gpu"), ("expert_read_ms", "expert read (SSD)"),
            ("kv_read_ms", "spilled KV read"), ("host_ms", "host outside GPU"))
    for key, label in keys:
        vals = [sum(r[key] for r in prefills.get(order.index(c) + 1, [])) for c in COLUMNS]
        print("| %-*s | %s | %s | %s |" % (width, label, *[cell(v) for v in vals]))
    for key, label in (("passes", "passes"), ("rows", "rows padded")):
        vals = []
        for c in COLUMNS:
            rec = prefills.get(order.index(c) + 1, [])
            vals.append(len(rec) if key == "passes" else sum(r["rows"] for r in rec))
        print("| %-*s | %s | %s | %s |" % (width, label, *[cell(v, "%d") for v in vals]))
    for c in COLUMNS:
        r = client.get(c) or {}
        print("%-9s new tokens %s, traced total %s ms, harness TTFT %s ms"
              % (c, r.get("new_tokens"), cell(traced[c]["total_ms"]), cell(r.get("ttft_ms"))))


if __name__ == "__main__":
    main()
