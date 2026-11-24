#!/usr/bin/env python3
import json
import os
import sys

def analyze(trace_path, iostat_path=None):
    if not os.path.exists(trace_path):
        print(f"Error: trace file {trace_path} not found.")
        sys.exit(1)

    cycles = []
    routes_by_cycle = {}
    reads_by_cycle = {}

    print(f"Reading {trace_path}...")
    with open(trace_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue

            t = ev.get("type")
            if t == "cycle":
                cycles.append(ev)
            elif t == "route":
                cid = ev["cycle"]
                routes_by_cycle.setdefault(cid, []).append(ev)
            elif t == "read":
                cid = ev["cycle"]
                reads_by_cycle.setdefault(cid, []).append(ev)

    print(f"Loaded {len(cycles)} cycles, {sum(len(v) for v in routes_by_cycle.values())} routes, {sum(len(v) for v in reads_by_cycle.values())} reads.")

    # Filter for steady-state cycles: skip first 50 tokens of each turn
    # Condition: tokens_before >= 50
    # Also require valid timing: end_ns > start_ns and wall_ms > 0
    steady_cycles = []
    for c in cycles:
        if c.get("tokens_before", 0) >= 50 and c.get("end_ns", 0) > c.get("start_ns", 0) and c.get("wall_ms", 0) > 0:
            steady_cycles.append(c)

    print(f"Steady-state cycles (tokens_before >= 50): {len(steady_cycles)}")
    if len(steady_cycles) < 10:
        print("Warning: very few steady-state cycles found. Showing all cycles for debugging:")
        for c in cycles[:10]:
            print(" ", c)

    # Metrics accumulators
    n_cyc = len(steady_cycles)
    if n_cyc == 0:
        print("No steady-state cycles to analyze.")
        return

    wall_ms_list = []
    emitted_tokens_list = []
    ssd_demand_bytes_list = []
    ssd_prefetch_bytes_list = []
    ssd_total_bytes_list = []
    ssd_busy_ms_list = []
    busy_fraction_list = []
    achieved_gbps_list = []

    # Idle gap causes
    gap_a_ms_list = [] # GPU compute wait
    gap_b_ms_list = [] # all needed reads complete / nothing to read
    gap_c_ms_list = [] # queue/thread latency
    gap_d_ms_list = [] # other

    for c in steady_cycles:
        cid = c["cycle"]
        c_start = c["start_ns"]
        c_end = c["end_ns"]
        wall_ms = (c_end - c_start) / 1e6
        tokens = c["emitted_tokens"]

        wall_ms_list.append(wall_ms)
        emitted_tokens_list.append(tokens)

        # Collect reads in this cycle
        # We look at reads associated with this cid, and also check timestamps
        cyc_reads = reads_by_cycle.get(cid, [])

        ssd_demand_b = 0
        ssd_prefetch_b = 0
        intervals = []

        for r in cyc_reads:
            if r.get("is_ssd") == 1:
                b = r.get("bytes", 0)
                if r.get("is_demand") == 1:
                    ssd_demand_b += b
                else:
                    ssd_prefetch_b += b

                # Read active span clipped to cycle boundaries
                r_start = max(c_start, r["start_ns"])
                r_end = min(c_end, r["end_ns"])
                if r_end > r_start:
                    intervals.append((r_start, r_end))

        ssd_tot_b = ssd_demand_b + ssd_prefetch_b
        ssd_demand_bytes_list.append(ssd_demand_b)
        ssd_prefetch_bytes_list.append(ssd_prefetch_b)
        ssd_total_bytes_list.append(ssd_tot_b)

        # Merge intervals to find union
        intervals.sort()
        merged = []
        for s, e in intervals:
            if not merged or s > merged[-1][1]:
                merged.append([s, e])
            else:
                merged[-1][1] = max(merged[-1][1], e)

        busy_ns = sum(e - s for s, e in merged)
        busy_ms = busy_ns / 1e6
        busy_frac = busy_ms / wall_ms if wall_ms > 0 else 0.0

        achieved_gbps = (ssd_tot_b / 1e9) / (busy_ms / 1000.0) if busy_ms > 0 else 0.0

        ssd_busy_ms_list.append(busy_ms)
        busy_fraction_list.append(busy_frac)
        achieved_gbps_list.append(achieved_gbps)

        # Find idle gaps within [c_start, c_end]
        idle_gaps = []
        cur = c_start
        for s, e in merged:
            if s > cur:
                idle_gaps.append((cur, s))
            cur = max(cur, e)
        if cur < c_end:
            idle_gaps.append((cur, c_end))

        # Filter gaps > 0.5 ms (500,000 ns)
        large_gaps = [(s, e) for s, e in idle_gaps if (e - s) > 500_000]

        # Classify each large gap
        # Routes in this cycle
        cyc_routes = routes_by_cycle.get(cid, [])
        routes_sorted = sorted(cyc_routes, key=lambda x: x["route_ns"])

        # Determine when all demand reads ended
        demand_read_ends = [r["end_ns"] for r in cyc_reads if r.get("is_ssd") == 1 and r.get("is_demand") == 1]
        all_reads_done_ns = max(demand_read_ends) if demand_read_ends else c_start

        # For queue latency: mapping from layer -> (route_ns, earliest_demand_start_ns)
        layer_demand_starts = {}
        for r in cyc_reads:
            if r.get("is_demand") == 1:
                lyr = r["layer"]
                layer_demand_starts[lyr] = min(layer_demand_starts.get(lyr, float('inf')), r["start_ns"])

        gap_a_ns = 0
        gap_b_ns = 0
        gap_c_ns = 0
        gap_d_ns = 0

        for gs, ge in large_gaps:
            # Check overlap of [gs, ge] with known causes
            # Sample at 50us steps across the gap to accurately apportion time
            step_ns = 50_000
            t = gs
            while t < ge:
                t_mid = t + step_ns / 2
                dt = min(step_ns, ge - t)

                if t_mid >= all_reads_done_ns and all_reads_done_ns > c_start:
                    # All needed reads complete, nothing left to read
                    gap_b_ns += dt
                else:
                    # Find which layer we are waiting on or processing
                    # Is there a layer whose expert IDs are known, but read hasn't started yet?
                    in_c = False
                    for rt in cyc_routes:
                        r_ns = rt["route_ns"]
                        lyr = rt["layer"]
                        d_start = layer_demand_starts.get(lyr, rt.get("demand_issue_ns", float('inf')))
                        if r_ns <= t_mid < d_start:
                            in_c = True
                            break

                    if in_c:
                        gap_c_ns += dt
                    elif t_mid < (routes_sorted[-1]["route_ns"] if routes_sorted else c_end):
                        # Waiting on GPU router to produce expert IDs
                        gap_a_ns += dt
                    else:
                        gap_d_ns += dt

                t += step_ns

        gap_a_ms_list.append(gap_a_ns / 1e6)
        gap_b_ms_list.append(gap_b_ns / 1e6)
        gap_c_ms_list.append(gap_c_ns / 1e6)
        gap_d_ms_list.append(gap_d_ns / 1e6)

    # Means
    mean_wall_ms = sum(wall_ms_list) / n_cyc
    mean_tokens = sum(emitted_tokens_list) / n_cyc
    mean_demand_b = sum(ssd_demand_bytes_list) / n_cyc
    mean_prefetch_b = sum(ssd_prefetch_bytes_list) / n_cyc
    mean_ssd_b = sum(ssd_total_bytes_list) / n_cyc
    mean_busy_ms = sum(ssd_busy_ms_list) / n_cyc
    mean_busy_frac = sum(busy_fraction_list) / n_cyc
    mean_gbps = sum(achieved_gbps_list) / n_cyc

    mean_gap_a_ms = sum(gap_a_ms_list) / n_cyc
    mean_gap_b_ms = sum(gap_b_ms_list) / n_cyc
    mean_gap_c_ms = sum(gap_c_ms_list) / n_cyc
    mean_gap_d_ms = sum(gap_d_ms_list) / n_cyc

    base_tok_s = (mean_tokens / (mean_wall_ms / 1000.0)) if mean_wall_ms > 0 else 0.0

    print("\n" + "="*70)
    print("                    SPEC 104 MEASURED RESULTS")
    print("="*70)
    print(f"Steady-state cycles analyzed: {n_cyc}")
    print(f"R1: Wall ms per cycle:           {mean_wall_ms:.2f} ms")
    print(f"R1: Emitted tokens per cycle:    {mean_tokens:.2f} tokens")
    print(f"R1: Baseline tok/s:              {base_tok_s:.2f} tok/s")
    print(f"R1: SSD Demand bytes:            {mean_demand_b / 1e6:.2f} MB/cyc")
    print(f"R1: SSD Prefetch bytes:          {mean_prefetch_b / 1e6:.2f} MB/cyc")
    print(f"R1: Total SSD bytes:             {mean_ssd_b / 1e6:.2f} MB/cyc")
    print(f"R1: SSD busy time per cycle:     {mean_busy_ms:.2f} ms")
    print(f"R1: Busy fraction:               {mean_busy_frac * 100:.1f}%")
    print(f"R1: Achieved GB/s while busy:    {mean_gbps:.2f} GB/s")
    print("-"*70)
    print("R3: Idle gap (>0.5 ms) classification (ms per cycle):")
    print(f"  (a) Waiting on GPU compute:    {mean_gap_a_ms:.2f} ms/cyc")
    print(f"  (b) All reads complete:        {mean_gap_b_ms:.2f} ms/cyc")
    print(f"  (c) Queue/thread latency:      {mean_gap_c_ms:.2f} ms/cyc")
    print(f"  (d) Other:                     {mean_gap_d_ms:.2f} ms/cyc")
    print(f"  Total idle time (>0.5 ms):     {mean_gap_a_ms + mean_gap_b_ms + mean_gap_c_ms + mean_gap_d_ms:.2f} ms/cyc")
    print("-"*70)

    # R4 Ceilings
    # tok/s if (c) removed:
    wall_no_c = max(1e-3, mean_wall_ms - mean_gap_c_ms)
    tps_no_c = mean_tokens / (wall_no_c / 1000.0)

    # tok/s if (a)+(c) fully overlapped:
    wall_no_ac = max(1e-3, mean_wall_ms - (mean_gap_a_ms + mean_gap_c_ms))
    tps_no_ac = mean_tokens / (wall_no_ac / 1000.0)

    # Measured peak sequential & expert-pattern from spec 85
    peak_seq_gbps = 4.78
    peak_expert_gbps = 4.78 # 4.48 - 4.78 GB/s

    # tok/s if SSD ran at measured peak GB/s for whole cycle:
    # Time needed to read mean_ssd_b at peak_expert_gbps:
    t_peak_ms = (mean_ssd_b / (peak_expert_gbps * 1e9)) * 1000.0
    tps_peak_continuous = mean_tokens / (t_peak_ms / 1000.0) if t_peak_ms > 0 else 0.0

    print("R4: DERIVED Ceilings:")
    print(f"  - Baseline measured tok/s:                     {base_tok_s:.2f} tok/s")
    print(f"  - If (c) queue gaps were removed:              {tps_no_c:.2f} tok/s  (cycle: {wall_no_c:.2f} ms)")
    print(f"  - If (a)+(c) were fully overlapped:            {tps_no_ac:.2f} tok/s  (cycle: {wall_no_ac:.2f} ms)")
    print(f"  - If SSD ran at peak GB/s for whole cycle:     {tps_peak_continuous:.2f} tok/s  (cycle: {t_peak_ms:.2f} ms)")
    print(f"  - Measured peak sequential read GB/s (spec 85): {peak_seq_gbps:.2f} GB/s")
    print(f"  - Measured peak expert-pattern GB/s (spec 85):  {peak_expert_gbps:.2f} GB/s")
    print("-"*70)

    # R5 Verdict
    if mean_busy_frac >= 0.85:
        verdict = "SATURATED"
        verdict_desc = "Busy fraction >= 85%. 20 tok/s is not reachable without cutting bytes."
    elif mean_busy_frac <= 0.70:
        verdict = "ROOM"
        verdict_desc = "Busy fraction <= 70%. Significant room exists to overlap gaps."
    else:
        verdict = "IN BETWEEN"
        verdict_desc = f"Busy fraction is {mean_busy_frac*100:.1f}%, between 70% and 85%."

    print(f"R5: Verdict: {verdict}")
    print(f"    {verdict_desc}")
    print("="*70)

    # Parse iostat if present
    iostat_mbps_list = []
    if iostat_path and os.path.exists(iostat_path):
        with open(iostat_path, "r") as f:
            lines = f.readlines()
        # Skip header lines, parse MB/s column (3rd column)
        for line in lines[2:]:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    val = float(parts[2])
                    if val > 0: # filter active decode seconds
                        iostat_mbps_list.append(val)
                except ValueError:
                    pass

    iostat_avg_mbps = (sum(iostat_mbps_list) / len(iostat_mbps_list)) if iostat_mbps_list else 0.0
    iostat_gbps = iostat_avg_mbps / 1000.0

    print(f"\nR2: OS-level iostat -d -w 1 disk0:")
    print(f"    Active samples: {len(iostat_mbps_list)}")
    print(f"    Average disk0 throughput: {iostat_avg_mbps:.2f} MB/s ({iostat_gbps:.2f} GB/s)")
    app_wall_gbps = (mean_ssd_b / 1e9) / (mean_wall_ms / 1000.0) if mean_wall_ms > 0 else 0.0
    print(f"    App-measured average throughput over wall time: {app_wall_gbps * 1000.0:.2f} MB/s ({app_wall_gbps:.2f} GB/s)")
    if app_wall_gbps > 0 and iostat_gbps > 0:
        gap_pct = abs(iostat_gbps - app_wall_gbps) / app_wall_gbps * 100.0
        print(f"    Gap between iostat and app measurement: {gap_pct:.1f}%")

    # Save summary JSON for report generation
    summary = {
        "steady_cycles": n_cyc,
        "mean_wall_ms": mean_wall_ms,
        "mean_tokens": mean_tokens,
        "base_tok_s": base_tok_s,
        "mean_demand_b": mean_demand_b,
        "mean_prefetch_b": mean_prefetch_b,
        "mean_ssd_b": mean_ssd_b,
        "mean_busy_ms": mean_busy_ms,
        "mean_busy_frac": mean_busy_frac,
        "mean_gbps": mean_gbps,
        "gap_a_ms": mean_gap_a_ms,
        "gap_b_ms": mean_gap_b_ms,
        "gap_c_ms": mean_gap_c_ms,
        "gap_d_ms": mean_gap_d_ms,
        "tps_no_c": tps_no_c,
        "tps_no_ac": tps_no_ac,
        "tps_peak_continuous": tps_peak_continuous,
        "peak_seq_gbps": peak_seq_gbps,
        "peak_expert_gbps": peak_expert_gbps,
        "verdict": verdict,
        "verdict_desc": verdict_desc,
        "iostat_gbps": iostat_gbps,
        "app_wall_gbps": app_wall_gbps
    }
    with open("out104/analysis_summary.json", "w") as out_f:
        json.dump(summary, out_f, indent=2)
    print("\nSaved summary to out104/analysis_summary.json")

if __name__ == "__main__":
    t_path = sys.argv[1] if len(sys.argv) > 1 else "out104/trace.jsonl"
    io_path = sys.argv[2] if len(sys.argv) > 2 else "out104/iostat.log"
    analyze(t_path, io_path)
