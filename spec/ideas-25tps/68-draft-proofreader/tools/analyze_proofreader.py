#!/usr/bin/env python3
"""Analysis of drafter dump: Failure Anatomy (R2), Oracle Bounds (R3), Cost Model (R4), and GO/NO-GO Verdict (R5)."""

import argparse
import glob
import json
import math
import os
import struct
import sys
from collections import defaultdict

CHUNK_MAGIC = 0x53504446
DRAFT_MAGIC = 0x53504452
CHUNK_RECORD_BYTES = 25880
DRAFT_RECORD_BYTES = 1364

def analyze(dump_dir, out_dir="out"):
    print(f"Loading dataset from {dump_dir}...")
    index_file = os.path.join(dump_dir, "index.json")
    if not os.path.exists(index_file):
        raise FileNotFoundError(f"Missing {index_file}")

    with open(index_file, "r") as f:
        meta = json.load(f)

    # 1. Load committed chunk records
    chunk_records = {} # (req_id, pos) -> dict
    chunk_files = sorted(glob.glob(os.path.join(dump_dir, "chunk-*.bin")))
    total_decode_tokens = 0

    for cp in chunk_files:
        with open(cp, "rb") as f:
            hdr = f.read(64)
            magic, ver, h_bytes, r_bytes, layers, h_size, topk_cnt, rec_cnt = struct.unpack("<IIIIIIII", hdr[:32])
            for _ in range(rec_cnt):
                rec = f.read(CHUNK_RECORD_BYTES)
                req_id, pos, tok_id, stage, res = struct.unpack("<QQIHH", rec[:24])
                if stage == 1: # decode
                    total_decode_tokens += 1
                    topk_offset = 24 + 12800 * 2
                    topk_tokens = struct.unpack("<32I", rec[topk_offset : topk_offset + 32 * 4])
                    topk_probs = struct.unpack("<32f", rec[topk_offset + 32 * 4 : topk_offset + 64 * 4])
                    target_dist = {t: p for t, p in zip(topk_tokens, topk_probs) if p > 0}
                    chunk_records[(req_id, pos)] = {
                        "tok_id": tok_id,
                        "target_dist": target_dist,
                        "max_p": max(topk_probs) if topk_probs else 0.0
                    }

    print(f"Loaded {total_decode_tokens} decode tokens across {len(chunk_records)} records.")

    # 2. Load draft reference records
    draft_file = os.path.join(dump_dir, "draft_reference.bin")
    cycles = [] # list of cycles
    cycles_by_req = defaultdict(list)

    with open(draft_file, "rb") as f:
        dhdr = f.read(64)
        dmagic, dver, dh_bytes, dr_bytes, dcand_cnt, dpos, dcand_per_pos, drec_cnt = struct.unpack("<IIIIIIII", dhdr[:32])
        for _ in range(drec_cnt):
            rbytes = f.read(DRAFT_RECORD_BYTES)
            req_id, anchor_pos, cand_cnt = struct.unpack("<QQI", rbytes[:20])
            cands = struct.unpack("<112I", rbytes[20 : 20 + 112 * 4])
            logits = struct.unpack("<112f", rbytes[20 + 112 * 4 : 20 + 224 * 4])
            q_probs = struct.unpack("<112f", rbytes[20 + 224 * 4 : 20 + 336 * 4])

            # Parse per-position candidates (7 positions x 16 candidates)
            pos_cands = []
            for k in range(7):
                pos_cands.append(cands[k * 16 : (k + 1) * 16])

            cycle_data = {
                "req_id": req_id,
                "anchor_pos": anchor_pos,
                "candidates": pos_cands
            }
            cycles.append(cycle_data)
            cycles_by_req[req_id].append(cycle_data)

    print(f"Loaded {len(cycles)} draft cycles across {len(cycles_by_req)} requests.")

    # 3. Associate cycles with committed tokens
    # For each request, sort cycles by anchor_pos
    processed_cycles = []
    for req_id, req_cycles in cycles_by_req.items():
        req_cycles.sort(key=lambda c: c["anchor_pos"])
        for idx, c in enumerate(req_cycles):
            anchor = c["anchor_pos"]
            next_anchor = req_cycles[idx + 1]["anchor_pos"] if idx + 1 < len(req_cycles) else None
            
            # Find committed tokens following this anchor
            committed = []
            k = 1
            while True:
                pos = anchor + k
                if (req_id, pos) in chunk_records:
                    committed.append((pos, chunk_records[(req_id, pos)]["tok_id"], chunk_records[(req_id, pos)]["target_dist"]))
                    if next_anchor is not None and pos >= next_anchor:
                        break
                    k += 1
                else:
                    break

            if next_anchor is not None:
                committed_len = next_anchor - anchor
                committed = committed[:committed_len]
            
            c["committed"] = committed
            c["committed_tokens"] = [tok for _, tok, _ in committed]
            processed_cycles.append(c)

    print(f"Processed {len(processed_cycles)} cycles with committed tokens.")

    # 4. R2: Failure Anatomy
    # For k=1..7:
    # Condition: earlier positions 1..k-1 were accepted (i.e. committed_len >= k)
    # Total reaching k: N_k
    # Accepted at k: N_k_acc (committed_tokens[k-1] == candidates[k-1][0])
    # Rejected at k: N_k - N_k_acc
    # When rejected: check if committed_tokens[k-1] in top-1, 2, 4, 8, 16
    N_k = [0] * 8
    N_k_acc = [0] * 8
    N_k_rej = [0] * 8
    rej_in_top = {k: {1: 0, 2: 0, 4: 0, 8: 0, 16: 0} for k in range(1, 8)}

    # Also track exact target distribution coverage and max prob
    top_prob_sum = {k: {1: [], 2: [], 4: [], 8: [], 16: []} for k in range(1, 8)}
    top_max_prob = {k: {1: [], 2: [], 4: [], 8: [], 16: []} for k in range(1, 8)}
    target_max_prob_list = {k: [] for k in range(1, 8)}

    total_committed_tokens = 0
    total_accepted_proposals = 0

    for c in processed_cycles:
        comm = c["committed"]
        comm_toks = c["committed_tokens"]
        cands = c["candidates"]
        M = len(comm_toks) # number of tokens committed in this cycle
        total_committed_tokens += M
        
        # In speculative decoding, if M tokens are committed, M-1 were accepted proposals
        accepted_in_cycle = max(0, M - 1)
        total_accepted_proposals += accepted_in_cycle

        for k in range(1, 8):
            # Did this cycle reach position k?
            # It reaches position k if all earlier positions 1..k-1 were accepted,
            # meaning at least k-1 proposals were accepted, so M >= k.
            if M >= k:
                N_k[k] += 1
                pos_cands = cands[k - 1]
                actual_tok = comm_toks[k - 1]
                tdist = comm[k - 1][2] # target dist

                # Check if position k was accepted
                # Position k was accepted if M >= k + 1 and actual_tok == pos_cands[0]
                if M >= k + 1 and actual_tok == pos_cands[0]:
                    N_k_acc[k] += 1
                else:
                    # Position k was rejected!
                    N_k_rej[k] += 1
                    for K in [1, 2, 4, 8, 16]:
                        if actual_tok in pos_cands[:K]:
                            rej_in_top[k][K] += 1

                # Target distribution stats
                for K in [1, 2, 4, 8, 16]:
                    c_set = pos_cands[:K]
                    psum = sum(tdist.get(t, 0.0) for t in c_set)
                    pmax = max((tdist.get(t, 0.0) for t in c_set), default=0.0)
                    top_prob_sum[k][K].append(psum)
                    top_max_prob[k][K].append(pmax)
                
                t_max = max(tdist.values()) if tdist else 0.0
                target_max_prob_list[k].append(t_max)

    print("\n=== R2: Failure Anatomy ===")
    r2_table = []
    alpha_as_is = {}
    for k in range(1, 8):
        alpha = N_k_acc[k] / N_k[k] if N_k[k] > 0 else 0.0
        alpha_as_is[k] = alpha
        rej_total = N_k_rej[k]
        top1_pct = (rej_in_top[k][1] / rej_total * 100) if rej_total > 0 else 0.0
        top2_pct = (rej_in_top[k][2] / rej_total * 100) if rej_total > 0 else 0.0
        top4_pct = (rej_in_top[k][4] / rej_total * 100) if rej_total > 0 else 0.0
        top8_pct = (rej_in_top[k][8] / rej_total * 100) if rej_total > 0 else 0.0
        top16_pct = (rej_in_top[k][16] / rej_total * 100) if rej_total > 0 else 0.0
        row = {
            "pos": k,
            "reached": N_k[k],
            "accepted": N_k_acc[k],
            "rejected": rej_total,
            "acc_rate": alpha,
            "rej_in_top1_pct": top1_pct,
            "rej_in_top2_pct": top2_pct,
            "rej_in_top4_pct": top4_pct,
            "rej_in_top8_pct": top8_pct,
            "rej_in_top16_pct": top16_pct
        }
        r2_table.append(row)
        print(f"Pos {k}: N={N_k[k]}, Acc={N_k_acc[k]} ({alpha*100:.2f}%), Rej={rej_total} | In Top-2: {top2_pct:.1f}%, Top-4: {top4_pct:.1f}%, Top-8: {top8_pct:.1f}%, Top-16: {top16_pct:.1f}%")

    # 5. R3: Oracle Proofreader Bounds
    # Acceptance probability for an oracle choosing among top-K candidates:
    # When position k is evaluated:
    # (a) drafter as-is: alpha_as_is[k]
    # (b) oracle picking from top-K:
    #     The committed token is captured from the target distribution.
    #     If the oracle could choose ANY candidate from top-K, it would choose the candidate
    #     that matches the target distribution sample, which succeeds whenever the target sample is in top-K!
    #     Probability = alpha_k + (1 - alpha_k) * (rej_in_topK / rej_total)
    #     Notice: this equals total cycles reaching k where target token in top-K / N_k!
    alpha_oracle = {K: {} for K in [2, 4, 8, 16]}
    for K in [2, 4, 8, 16]:
        for k in range(1, 8):
            if N_k[k] > 0:
                acc = N_k_acc[k] + rej_in_top[k][K]
                alpha_oracle[K][k] = acc / N_k[k]
            else:
                alpha_oracle[K][k] = 0.0

    # (c) full oracle: always matches target sample -> alpha = 1.0
    alpha_full = {k: 1.0 for k in range(1, 8)}

    # Compute emitted tokens per cycle at verify widths W in [2, 3, 5, 8]:
    # Width W has W-1 proposal positions (k=1..W-1).
    # Emitted = 1 + sum_{j=1}^{W-1} prod_{k=1}^j alpha_k
    widths = [2, 3, 5, 8]
    def calc_tau(alphas, W):
        tau = 1.0
        cum = 1.0
        for k in range(1, W):
            cum *= alphas.get(k, 0.0)
            tau += cum
        return tau

    tau_as_is = {W: calc_tau(alpha_as_is, W) for W in widths}
    tau_oracle = {K: {W: calc_tau(alpha_oracle[K], W) for W in widths} for K in [2, 4, 8, 16]}
    tau_full = {W: calc_tau(alpha_full, W) for W in widths}

    print("\n=== R3: Emitted Tokens Per Cycle (tau) ===")
    print(f"{'Arm':<20} | {'W=2':<8} | {'W=3':<8} | {'W=5':<8} | {'W=8':<8}")
    print("-" * 62)
    print(f"{'(a) drafter as-is':<20} | {tau_as_is[2]:<8.3f} | {tau_as_is[3]:<8.3f} | {tau_as_is[5]:<8.3f} | {tau_as_is[8]:<8.3f}")
    for K in [2, 4, 8, 16]:
        print(f"{(f'(b) oracle top-{K}'):<20} | {tau_oracle[K][2]:<8.3f} | {tau_oracle[K][3]:<8.3f} | {tau_oracle[K][5]:<8.3f} | {tau_oracle[K][8]:<8.3f}")
    print(f"{'(c) full-oracle ceiling':<20} | {tau_full[2]:<8.3f} | {tau_full[3]:<8.3f} | {tau_full[5]:<8.3f} | {tau_full[8]:<8.3f}")

    # 6. R4: Cost Model
    # Spec 30 evidence:
    # auto: 2.28 rows, 112.4 ms cycle time
    # all:  7.97 rows, 237.3 ms cycle time
    # Linear fit: T(W) = intercept + slope * W
    slope = (237.3 - 112.4) / (7.97 - 2.28) # ms/row
    intercept = 112.4 - slope * 2.28
    print(f"\nR4 Cost Model: T(W) = {intercept:.2f} ms + {slope:.2f} ms * W")
    
    cost_ms = {}
    for W in widths:
        cost_ms[W] = intercept + slope * W

    # Convert R3 yields to tok/s:
    # tok/s = tau / (T(W) / 1000)
    tgs_as_is = {W: tau_as_is[W] / (cost_ms[W] / 1000.0) for W in widths}
    tgs_oracle = {K: {W: tau_oracle[K][W] / (cost_ms[W] / 1000.0) for W in widths} for K in [2, 4, 8, 16]}
    tgs_full = {W: tau_full[W] / (cost_ms[W] / 1000.0) for W in widths}

    print("\n=== R4: Projected tok/s ===")
    print(f"{'Arm':<20} | {'W=2 (106ms)':<12} | {'W=3 (128ms)':<12} | {'W=5 (172ms)':<12} | {'W=8 (238ms)':<12}")
    print("-" * 75)
    print(f"{'(a) drafter as-is':<20} | {tgs_as_is[2]:<12.2f} | {tgs_as_is[3]:<12.2f} | {tgs_as_is[5]:<12.2f} | {tgs_as_is[8]:<12.2f}")
    for K in [2, 4, 8, 16]:
        print(f"{(f'(b) oracle top-{K}'):<20} | {tgs_oracle[K][2]:<12.2f} | {tgs_oracle[K][3]:<12.2f} | {tgs_oracle[K][5]:<12.2f} | {tgs_oracle[K][8]:<12.2f}")
    print(f"{'(c) full-oracle ceiling':<20} | {tgs_full[2]:<12.2f} | {tgs_full[3]:<12.2f} | {tgs_full[5]:<12.2f} | {tgs_full[8]:<12.2f}")

    # 7. R5: GO / NO-GO Verdict
    # Criterion: "GO for training only if bound (b) at k<=8 reaches >= 4 emitted tokens/cycle at a width whose R4 cost still gives >= +50% tok/s."
    # Baseline: live auto ~15.2 tok/s (or 14.63 tok/s from spec 30). +50% is 22.8 tok/s.
    baseline_tgs = 15.2
    target_tgs = baseline_tgs * 1.50 # 22.8 tok/s

    qualifying_configs = []
    for K in [2, 4, 8]: # k <= 8
        for W in widths:
            tau = tau_oracle[K][W]
            tgs = tgs_oracle[K][W]
            tau_ok = (tau >= 4.0)
            tgs_ok = (tgs >= target_tgs)
            if tau_ok and tgs_ok:
                qualifying_configs.append((K, W, tau, tgs))

    verdict = "GO" if qualifying_configs else "NO-GO"
    print(f"\n=== R5: Verdict ===")
    print(f"Baseline tok/s: {baseline_tgs} tok/s | +50% target: {target_tgs:.2f} tok/s | Target tau: >= 4.0")
    print(f"Qualifying configs for bound (b) with k<=8: {qualifying_configs}")
    print(f"VERDICT: {verdict}")

    # Export results dictionary
    results = {
        "dataset_location": dump_dir,
        "total_decode_tokens": total_decode_tokens,
        "total_cycles": len(processed_cycles),
        "mean_emitted_per_cycle": total_committed_tokens / len(processed_cycles) if processed_cycles else 0.0,
        "r2_anatomy": r2_table,
        "alpha_as_is": alpha_as_is,
        "alpha_oracle": alpha_oracle,
        "tau_as_is": tau_as_is,
        "tau_oracle": tau_oracle,
        "tau_full": tau_full,
        "cost_model": {"slope_ms_per_row": slope, "intercept_ms": intercept, "costs_ms": cost_ms},
        "tgs_as_is": tgs_as_is,
        "tgs_oracle": tgs_oracle,
        "tgs_full": tgs_full,
        "verdict": verdict,
        "qualifying_configs": qualifying_configs
    }

    with open(os.path.join(out_dir, "analysis_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=os.path.expanduser("~/.kaplumba/data/draft-proofreader"))
    parser.add_argument("--out-dir", default="out")
    args = parser.parse_args()
    analyze(args.dump_dir, args.out_dir)
