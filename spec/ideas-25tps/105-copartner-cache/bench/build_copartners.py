#!/usr/bin/env python3
"""Offline Top-K Co-Partner Table Generator (Spec 105).
Reads routing traces and outputs a compact binary table:
  Layout: [48 layers][512 experts][8 partners] as uint16_t
  Total size: 48 * 512 * 8 * 2 = 393,216 bytes (384 KiB).
"""
import json, os, struct, sys
import numpy as np

K = 8
NLAYERS = 48
NEXPERTS = 512

def process_traces(trace_paths):
    co = np.zeros((NLAYERS, NEXPERTS, NEXPERTS), dtype=np.int32)
    total_cycles = 0
    for p in trace_paths:
        if not os.path.exists(p):
            print(f"Skipping missing trace: {p}")
            continue
        print(f"Reading {p}...")
        for line in open(p):
            if not line.startswith('{"type":"routes"'):
                continue
            r = json.loads(line)
            if r.get("phase") != "decode":
                continue
            L = r.get("block", 0)
            if not (0 <= L < NLAYERS):
                continue
            raw = r.get("selected", [])
            sel = sorted({e for e in raw if 0 <= e < NEXPERTS})
            if len(sel) > 1:
                idx = np.asarray(sel, dtype=int)
                co[L, idx[:, None], idx] += 1
            total_cycles += 1

    print(f"Processed {total_cycles} decode routes across {len(trace_paths)} files.")
    
    # Exclude self-partner
    for L in range(NLAYERS):
        np.fill_diagonal(co[L], -1)

    # For each layer and expert, take top K partners
    out_table = np.zeros((NLAYERS, NEXPERTS, K), dtype=np.uint16)
    for L in range(NLAYERS):
        for e in range(NEXPERTS):
            row = co[L, e]
            top_k = np.argpartition(-row, K)[:K]
            # Sort top_k descending by count
            top_k = top_k[np.argsort(-row[top_k])]
            out_table[L, e] = top_k.astype(np.uint16)

    return out_table

def main():
    traces = [
        os.path.expanduser("~/.kaplumba/dev/r95/traces/sc1.routes.jsonl"),
        os.path.expanduser("~/.kaplumba/dev/r95/traces/sc2.routes.jsonl"),
    ]
    table = process_traces(traces)
    out_dir = os.path.expanduser("~/.kaplumba/data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "copartners.bin")
    table.tofile(out_path)
    sz = os.path.getsize(out_path)
    print(f"Wrote {sz} bytes to {out_path} (expected {NLAYERS * NEXPERTS * K * 2} bytes).")
    assert sz == NLAYERS * NEXPERTS * K * 2, f"Size mismatch: {sz}"
    print("Verification OK.")

if __name__ == "__main__":
    main()
