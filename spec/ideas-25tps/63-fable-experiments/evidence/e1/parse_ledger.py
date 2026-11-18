#!/usr/bin/env python3
"""Parse SPLASH_E1_LEDGER and SPLASH_LOAD_TRACE into compact E1 evidence."""
import csv
import json
import os
import re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERT_BYTES = 2_070_000  # derived nominal bytes per expert from spec 63 (~2.07 MB)

def parse(label):
    log = os.path.join(HERE, f"{label}-server.log")
    loads, waits = [], []
    reads, pool_rows = [], []
    layers = defaultdict(lambda: Counter())
    pools = Counter()
    trace = defaultdict(list)
    for line in open(log, errors="replace"):
        m = re.search(r"SPLASH_E1_LEDGER load layer=(\d+) subset=(\d+) issue_ns=(\d+) complete_ns=(\d+) read_bytes=(\d+) slot_count=(\d+)", line)
        if m:
            layer, subset, issue, complete, read_bytes, slots = map(int, m.groups())
            loads.append(dict(layer=layer, subset=subset, issue_ns=issue, complete_ns=complete,
                              demand_read_bytes=read_bytes, slots=slots))
        m = re.search(r"SPLASH_E1_LEDGER wait ts_ns=(\d+) layer=(\d+) pickup_ms=([\d.]+) load_ms=([\d.]+) resume_ms=([\d.]+) gpu_before_end_s=([\d.]+) gpu_after_start_s=([\d.]+) valid=(\d+)", line)
        if m:
            ts, layer = int(m[1]), int(m[2])
            pickup, work, resume, before, after = map(float, m.groups()[2:7])
            valid = bool(int(m[8]))
            waits.append(dict(ts_ns=ts, layer=layer, pickup_ms=pickup, load_ms=work, resume_ms=resume,
                              gpu_before_end_s=before, gpu_after_start_s=after, valid=valid))
            if valid:
                layers[layer]["expert_gpu_wait_ms"] += (after - before) * 1000
        m = re.search(r"SPLASH_E1_LEDGER read ts_ns=(\d+) layer=(\d+) expert_count=(\d+) bytes=(\d+) speculative=(\d+)", line)
        if m:
            tm, layer, experts, nbytes, speculative = map(int, m.groups())
            reads.append(dict(ts_ns=tm, layer=layer, experts=experts, bytes=nbytes, speculative=bool(speculative)))
        m = re.search(r"SPLASH_E1_LEDGER pool ts_ns=(\d+) pool=(\d+) before_slots=(\d+) after_slots=(\d+)", line)
        if m:
            tm, pool, before, after = map(int, m.groups())
            pool_rows.append(dict(ts_ns=tm, pool=pool, before=before, after=after,
                                  kind="shrink" if after < before else "grow"))
        m = re.search(r"SPLASH_LOAD_TRACE phase=(prefill_chunk_(?:wall|gpu_compute|expert_wait|wait_wall)) ts_ms=([\d.]+) ms=([\d.]+)", line)
        if m:
            trace[m[1]].append(float(m[3]))
    run_result = json.load(open(os.path.join(HERE, f"{label}-result.json")))
    request_start = run_result["prefill_start_monotonic_ns"]
    request_end = run_result["prefill_first_token_monotonic_ns"]
    loads = [x for x in loads if request_start <= x["issue_ns"] <= request_end]
    waits = [x for x in waits if request_start <= x["ts_ns"] <= request_end]
    reads = [x for x in reads if request_start <= x["ts_ns"] <= request_end]
    relevant_pools = [x for x in pool_rows if request_start <= x["ts_ns"] <= request_end]
    for x in loads:
        layers[x["layer"]]["slot_loads"] += x["slots"]
        layers[x["layer"]]["load_events"] += 1
    for x in reads:
        c = layers[x["layer"]]
        key = "speculative_read_bytes" if x["speculative"] else "demand_read_bytes"
        c[key] += x["bytes"]
        c["read_events"] += 1
        c["read_expert_count"] += x["experts"]
    for x in relevant_pools:
        pools[x["kind"]] += 1
    if len(loads) != len(waits):
        raise RuntimeError(f"{label}: request-window load/wait record counts differ ({len(loads)} vs {len(waits)})")
    waits.sort(key=lambda x: x["ts_ns"])
    loads.sort(key=lambda x: x["issue_ns"])
    if any(a["layer"] != b["layer"] for a, b in zip(loads, waits)):
        raise RuntimeError(f"{label}: load and wait records do not pair by layer/order")
    # Between host steps in the same Metal completion batch, callbacks are
    # emitted within 1 ms. Larger callback gaps are command boundaries; do not
    # call GPU idle/queue gaps compute.
    for i, row in enumerate(loads):
        w = waits[i]
        row.update({k: w[k] for k in ("gpu_before_end_s", "gpu_after_start_s", "valid", "pickup_ms", "load_ms", "resume_ms")})
        row["compute_start_s"] = w["gpu_after_start_s"] if w["valid"] else ""
        row["compute_end_s"] = ""
        row["compute_interval_ms"] = ""
        row["compute_interval_in_same_command"] = False
        if i + 1 < len(waits) and w["valid"] and waits[i + 1]["valid"] and (waits[i + 1]["ts_ns"] - w["ts_ns"]) <= 1_000_000:
            end = waits[i + 1]["gpu_before_end_s"]
            duration = (end - w["gpu_after_start_s"]) * 1000
            if duration >= 0:
                row["compute_end_s"] = end
                row["compute_interval_ms"] = duration
                row["compute_interval_in_same_command"] = True
                layers[row["layer"]]["gpu_compute_ms_between_loads"] += duration
                layers[row["layer"]]["compute_intervals"] += 1
    read_total = sum(x["demand_read_bytes"] + x["speculative_read_bytes"] for x in layers.values())
    slot_total = sum(x["slot_loads"] for x in layers.values())
    physical = run_result["prefill_disk_read_bytes"]
    elapsed_s = run_result["prefill_elapsed_ms"] / 1000
    summary = {
        "label": label, "pid": run_result["pid"], "prompt_tokens": run_result["prompt_tokens"],
        "prefill_elapsed_ms": run_result["prefill_elapsed_ms"], "physical_disk_read_bytes": physical,
        "physical_disk_read_GB": physical / 1e9, "achieved_physical_read_GB_s": physical / 1e9 / elapsed_s,
        "slot_load_count": slot_total, "slot_load_bytes_derived": slot_total * EXPERT_BYTES,
        "slot_load_GB_derived": slot_total * EXPERT_BYTES / 1e9,
        "expert_read_request_bytes": read_total, "expert_read_request_GB": read_total / 1e9,
        "request_minus_physical_GB_not_attributable": (read_total - physical) / 1e9,
        "expert_host_wait_ms": sum(x["expert_gpu_wait_ms"] for x in layers.values()),
        "expert_host_wait_percent_of_prefill": 100 * sum(x["expert_gpu_wait_ms"] for x in layers.values()) / run_result["prefill_elapsed_ms"],
        "expert_host_wait_valid_steps": sum(1 for x in waits if x["valid"]),
        "expert_host_wait_invalid_steps": sum(1 for x in waits if not x["valid"]),
        "pool_events_in_request_window": dict(pools),
        "pool_events_full_server_lifecycle": dict(Counter(x["kind"] for x in pool_rows)),
        "pool_event_rows": pool_rows,
        "load_events": len(loads), "read_events": sum(x["read_events"] for x in layers.values()),
        "same_command_gpu_compute_intervals": sum(x["compute_intervals"] for x in layers.values()),
        "same_command_gpu_compute_ms": sum(x["gpu_compute_ms_between_loads"] for x in layers.values()),
        "trace_chunk_count": len(trace.get("prefill_chunk_wall", [])),
        "trace_chunk_command_wall_sum_ms": sum(trace.get("prefill_chunk_wall", [])),
        "trace_chunk_gpu_sum_ms": sum(trace.get("prefill_chunk_gpu_compute", [])),
        "trace_chunk_host_wait_sum_ms": sum(trace.get("prefill_chunk_expert_wait", [])),
        "trace_chunk_wait_wall_sum_ms": sum(trace.get("prefill_chunk_wait_wall", [])),
        "output_md5": run_result["text_md5"],
    }
    with open(os.path.join(HERE, f"{label}-ledger.csv"), "w", newline="") as f:
        cols = ["layer", "subset", "issue_ns", "complete_ns", "demand_read_bytes", "slots",
                "gpu_before_end_s", "gpu_after_start_s", "valid", "pickup_ms", "load_ms", "resume_ms",
                "compute_start_s", "compute_end_s", "compute_interval_ms", "compute_interval_in_same_command"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(loads)
    with open(os.path.join(HERE, f"{label}-per-layer.csv"), "w", newline="") as f:
        cols = ["layer", "slot_load_count", "slot_load_GB_derived", "load_events", "demand_read_GB",
                "speculative_read_GB", "all_expert_read_request_GB", "read_events", "expert_gpu_wait_ms",
                "gpu_compute_ms_between_loads", "compute_intervals"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for layer, c in sorted(layers.items()):
            w.writerow({"layer": layer, "slot_load_count": c["slot_loads"],
                        "slot_load_GB_derived": c["slot_loads"] * EXPERT_BYTES / 1e9,
                        "load_events": c["load_events"], "demand_read_GB": c["demand_read_bytes"] / 1e9,
                        "speculative_read_GB": c["speculative_read_bytes"] / 1e9,
                        "all_expert_read_request_GB": (c["demand_read_bytes"] + c["speculative_read_bytes"]) / 1e9,
                        "read_events": c["read_events"], "expert_gpu_wait_ms": round(c["expert_gpu_wait_ms"], 6),
                        "gpu_compute_ms_between_loads": round(c["gpu_compute_ms_between_loads"], 6),
                        "compute_intervals": c["compute_intervals"]})
    return summary

summaries = [parse("run1"), parse("run2")]
with open(os.path.join(HERE, "ledger-summary.json"), "w") as f:
    json.dump({"measurement": "E1", "expert_bytes_derived_per_slot": EXPERT_BYTES, "runs": summaries}, f, indent=2)
print(json.dumps(summaries, indent=2))
