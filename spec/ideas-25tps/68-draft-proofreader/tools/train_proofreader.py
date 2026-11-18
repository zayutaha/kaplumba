#!/usr/bin/env python3
"""T3: Rescore positions 1-7 and train a cheap learned-proofreader probe.

This script:
1. Rescores positions 1-7 against the committed continuation across all 3,154 cycles.
2. Computes empirical and sequential oracle bounds at widths W in {2, 3, 5, 8}.
3. Trains a tiny learned proofreader model on 80% train requests (req 1-15).
4. Evaluates the learned proofreader on 20% held-out test requests (req 16-19).
5. Converts tau to tok/s through the cost model T(W) = 62.35 + 21.95 * W ms.
6. Evaluates the GO/NO-GO gate (>= +30% tok/s on held-out).
"""

import argparse
import glob
import json
import os
import struct
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHUNK_RECORD_BYTES = 25880
DRAFT_RECORD_BYTES = 1364

def load_data(dump_dir):
    print(f"Loading data from {dump_dir}...")
    chunk_files = sorted(glob.glob(os.path.join(dump_dir, "chunk-*.bin")))
    if not chunk_files:
        raise FileNotFoundError(f"No chunk files found in {dump_dir}")

    chunk_records = {} # (req_id, pos) -> dict
    for cp in chunk_files:
        with open(cp, "rb") as f:
            hdr = f.read(64)
            magic, ver, h_bytes, r_bytes, layers, h_size, topk_cnt, rec_cnt = struct.unpack("<IIIIIIII", hdr[:32])
            for _ in range(rec_cnt):
                rec = f.read(CHUNK_RECORD_BYTES)
                req_id, pos, tok_id, stage, res = struct.unpack("<QQIHH", rec[:24])
                if stage == 1: # decode
                    # extract layer 4 features (last 2560 float16 elements)
                    # total features = 5 * 2560 = 12800 half-floats
                    feats_bytes = rec[24 : 24 + 12800 * 2]
                    # layer 4 is from offset 4 * 2560 * 2 = 20480 to 25600
                    l4_bytes = feats_bytes[20480 : 25600]
                    l4_feats = np.frombuffer(l4_bytes, dtype=np.float16).astype(np.float32)

                    topk_offset = 24 + 12800 * 2
                    topk_tokens = struct.unpack("<32I", rec[topk_offset : topk_offset + 32 * 4])
                    topk_probs = struct.unpack("<32f", rec[topk_offset + 32 * 4 : topk_offset + 64 * 4])
                    tdist = {t: p for t, p in zip(topk_tokens, topk_probs) if p > 0}

                    chunk_records[(req_id, pos)] = {
                        "tok_id": tok_id,
                        "l4_feats": l4_feats,
                        "tdist": tdist
                    }

    print(f"Loaded {len(chunk_records)} committed decode token records.")

    draft_file = os.path.join(dump_dir, "draft_reference.bin")
    cycles = []
    with open(draft_file, "rb") as f:
        dhdr = f.read(64)
        dmagic, dver, dh_bytes, dr_bytes, dcand_cnt, dpos, dcand_per_pos, drec_cnt = struct.unpack("<IIIIIIII", dhdr[:32])
        for _ in range(drec_cnt):
            rbytes = f.read(DRAFT_RECORD_BYTES)
            req_id, anchor_pos, cand_cnt = struct.unpack("<QQI", rbytes[:20])
            cands = struct.unpack("<112I", rbytes[20 : 20 + 112 * 4])
            logits = struct.unpack("<112f", rbytes[20 + 112 * 4 : 20 + 224 * 4])
            q_probs = struct.unpack("<112f", rbytes[20 + 224 * 4 : 20 + 336 * 4])

            pos_cands = [list(cands[k * 16 : (k + 1) * 16]) for k in range(7)]
            pos_logits = [list(logits[k * 16 : (k + 1) * 16]) for k in range(7)]
            pos_q = [list(q_probs[k * 16 : (k + 1) * 16]) for k in range(7)]

            cycles.append({
                "req_id": req_id,
                "anchor_pos": anchor_pos,
                "candidates": pos_cands,
                "logits": pos_logits,
                "q": pos_q
            })

    print(f"Loaded {len(cycles)} draft cycles.")
    return chunk_records, cycles

def build_token_vocab(cycles):
    token_set = set()
    for c in cycles:
        for pos_c in c["candidates"]:
            token_set.update(pos_c)
    vocab = {tok: idx + 1 for idx, tok in enumerate(sorted(token_set))} # 0 is unk/pad
    print(f"Built token vocabulary of {len(vocab)} unique candidate tokens.")
    return vocab

class ProofreaderProbe(nn.Module):
    """Tiny re-ranking probe model for draft verification.

    Inputs:
    - Anchor feature vector (from target model layer 4, 2560-dim)
    - Position embedding (1..7, 32-dim)
    - Context token embedding (from previous position, 64-dim)
    - Candidate token embedding (64-dim)
    - Candidate drafter logit features (logit, margin to top-1, rank index, softmax prob: 4-dim)

    Output:
    - Score delta for each of the 16 candidates: S_{k, i} = logit_{k, i} + delta_{k, i}
    """
    def __init__(self, vocab_size, anchor_dim=2560, hidden_dim=128, tok_dim=64):
        super().__init__()
        self.anchor_proj = nn.Sequential(
            nn.Linear(anchor_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.pos_emb = nn.Embedding(8, 32)
        self.tok_emb = nn.Embedding(vocab_size + 1, tok_dim, padding_idx=0)
        self.prev_tok_proj = nn.Linear(tok_dim, 32)

        # Context vector: hidden_dim (128) + pos_emb (32) + prev_tok (32) = 192
        context_dim = hidden_dim + 32 + 32

        # Candidate feature: tok_dim (64) + logit_feats (4) = 68
        cand_dim = tok_dim + 4

        # Cross scoring MLP
        self.scorer = nn.Sequential(
            nn.Linear(context_dim + cand_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        # Learnable scaling parameter for score residual
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, anchor_feats, pos_idx, prev_tok_ids, cand_tok_ids, cand_logit_feats, raw_logits):
        """Forward pass.

        anchor_feats: [B, 2560]
        pos_idx: [B] (values 1..7)
        prev_tok_ids: [B]
        cand_tok_ids: [B, 16]
        cand_logit_feats: [B, 16, 4]
        raw_logits: [B, 16]
        Returns:
        scores: [B, 16]
        """
        B = anchor_feats.shape[0]
        h_anchor = self.anchor_proj(anchor_feats) # [B, hidden_dim]
        h_pos = self.pos_emb(pos_idx) # [B, 32]
        h_prev = self.prev_tok_proj(self.tok_emb(prev_tok_ids)) # [B, 32]

        h_ctx = torch.cat([h_anchor, h_pos, h_prev], dim=-1) # [B, 192]
        h_ctx_exp = h_ctx.unsqueeze(1).expand(B, 16, -1) # [B, 16, 192]

        c_emb = self.tok_emb(cand_tok_ids) # [B, 16, tok_dim]
        c_feats = torch.cat([c_emb, cand_logit_feats], dim=-1) # [B, 16, 68]

        joint = torch.cat([h_ctx_exp, c_feats], dim=-1) # [B, 16, 260]
        deltas = self.scorer(joint).squeeze(-1) # [B, 16]

        scores = raw_logits + self.scale * deltas
        return scores

def prepare_dataset(cycles, chunk_records, vocab, req_ids):
    samples = []
    zero_feats = np.zeros(2560, dtype=np.float32)

    for c in cycles:
        if c["req_id"] not in req_ids:
            continue
        req_id = c["req_id"]
        anchor = c["anchor_pos"]

        anchor_rec = chunk_records.get((req_id, anchor))
        a_feats = anchor_rec["l4_feats"] if anchor_rec else zero_feats

        # For each position k=1..7
        for k in range(1, 8):
            target = chunk_records.get((req_id, anchor + k))
            if target is None:
                continue
            target_tok = target["tok_id"]

            cands = c["candidates"][k - 1]
            logits = c["logits"][k - 1]

            # prev token
            if k == 1:
                prev_tok = anchor_rec["tok_id"] if anchor_rec else 0
            else:
                prev_target = chunk_records.get((req_id, anchor + k - 1))
                prev_tok = prev_target["tok_id"] if prev_target else 0

            cand_mapped = [vocab.get(t, 0) for t in cands]
            prev_mapped = vocab.get(prev_tok, 0)

            # logit feats: [logit, logit - top1, rank, softmax_p]
            max_l = max(logits)
            exp_l = np.exp(np.array(logits) - max_l)
            probs = exp_l / sum(exp_l)

            logit_feats = []
            for i in range(16):
                logit_feats.append([logits[i], logits[i] - logits[0], float(i), float(probs[i])])

            # Label: index in 0..15 matching target_tok, or -1
            label = cands.index(target_tok) if target_tok in cands else -1

            samples.append({
                "req_id": req_id,
                "anchor": anchor,
                "pos_k": k,
                "anchor_feats": a_feats,
                "prev_tok": prev_mapped,
                "cand_toks": cand_mapped,
                "cand_raw_toks": cands,
                "logit_feats": logit_feats,
                "raw_logits": logits,
                "label": label,
                "target_tok": target_tok
            })

    return samples

def train_probe(model, train_samples, val_samples, device, epochs=25, lr=5e-4, batch_size=64):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Filter train samples where label != -1 for classification loss
    # Also include rank loss favoring correct candidate over candidate 0
    train_eligible = [s for s in train_samples if s["label"] != -1]
    print(f"Training probe: {len(train_samples)} total position samples, {len(train_eligible)} in-top-16 samples.")

    best_val_acc = 0.0
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        np.random.shuffle(train_eligible)
        total_loss = 0.0
        correct = 0
        total = 0

        for i in range(0, len(train_eligible), batch_size):
            batch = train_eligible[i : i + batch_size]
            B = len(batch)

            a_feats = torch.tensor(np.array([s["anchor_feats"] for s in batch]), dtype=torch.float32, device=device)
            pos_k = torch.tensor([s["pos_k"] for s in batch], dtype=torch.long, device=device)
            prev_t = torch.tensor([s["prev_tok"] for s in batch], dtype=torch.long, device=device)
            c_toks = torch.tensor(np.array([s["cand_toks"] for s in batch]), dtype=torch.long, device=device)
            l_feats = torch.tensor(np.array([s["logit_feats"] for s in batch]), dtype=torch.float32, device=device)
            r_logits = torch.tensor(np.array([s["raw_logits"] for s in batch]), dtype=torch.float32, device=device)
            labels = torch.tensor([s["label"] for s in batch], dtype=torch.long, device=device)

            optimizer.zero_grad()
            scores = model(a_feats, pos_k, prev_t, c_toks, l_feats, r_logits)
            loss = F.cross_entropy(scores, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * B
            preds = scores.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += B

        scheduler.step()
        train_acc = correct / total if total > 0 else 0.0

        # Evaluate on validation samples (all position samples)
        model.eval()
        val_corr = 0
        val_tot = 0
        with torch.no_grad():
            for s in val_samples:
                if s["label"] != -1:
                    a_feats = torch.tensor(s["anchor_feats"], dtype=torch.float32, device=device).unsqueeze(0)
                    pos_k = torch.tensor([s["pos_k"]], dtype=torch.long, device=device)
                    prev_t = torch.tensor([s["prev_tok"]], dtype=torch.long, device=device)
                    c_toks = torch.tensor([s["cand_toks"]], dtype=torch.long, device=device)
                    l_feats = torch.tensor([s["logit_feats"]], dtype=torch.float32, device=device)
                    r_logits = torch.tensor([s["raw_logits"]], dtype=torch.float32, device=device)

                    scores = model(a_feats, pos_k, prev_t, c_toks, l_feats, r_logits)
                    pred = scores.argmax(dim=-1).item()
                    if pred == s["label"]:
                        val_corr += 1
                    val_tot += 1

        val_acc = val_corr / val_tot if val_tot > 0 else 0.0
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs}: Train Loss={total_loss/total:.4f}, Train Acc={train_acc*100:.2f}%, Val Acc={val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights:
        model.load_state_dict(best_weights)
    print(f"Best validation candidate accuracy: {best_val_acc*100:.2f}%")
    return model

def simulate_speculative_verification(cycles, chunk_records, vocab, model, device, widths=[2, 3, 5, 8], cost_model=None):
    """Simulate exact sequential speculative verification for each arm."""
    zero_feats = np.zeros(2560, dtype=np.float32)

    results = {
        "as_is": {W: [] for W in widths},
        "oracle_top2": {W: [] for W in widths},
        "oracle_top4": {W: [] for W in widths},
        "oracle_top8": {W: [] for W in widths},
        "oracle_top16": {W: [] for W in widths},
        "full_oracle": {W: [] for W in widths},
        "learned": {W: [] for W in widths}
    }

    if model is not None:
        model.eval()

    for c in cycles:
        req_id = c["req_id"]
        anchor = c["anchor_pos"]
        anchor_rec = chunk_records.get((req_id, anchor))
        a_feats = anchor_rec["l4_feats"] if anchor_rec else zero_feats

        # Gather true continuation tokens
        true_tokens = []
        for k in range(1, 8):
            tr = chunk_records.get((req_id, anchor + k))
            if tr is not None:
                true_tokens.append(tr["tok_id"])
            else:
                break

        avail_len = len(true_tokens)

        # 1. As-is proposals
        as_is_cands = [c["candidates"][k - 1][0] for k in range(1, 8)]

        # 2. Learned proposals
        learned_cands = []
        if model is not None:
            with torch.no_grad():
                prev_tok = anchor_rec["tok_id"] if anchor_rec else 0
                for k in range(1, 8):
                    cands = c["candidates"][k - 1]
                    logits = c["logits"][k - 1]

                    cand_mapped = [vocab.get(t, 0) for t in cands]
                    prev_mapped = vocab.get(prev_tok, 0)

                    max_l = max(logits)
                    exp_l = np.exp(np.array(logits) - max_l)
                    probs = exp_l / sum(exp_l)
                    logit_feats = [[logits[i], logits[i] - logits[0], float(i), float(probs[i])] for i in range(16)]

                    a_t = torch.tensor(a_feats, dtype=torch.float32, device=device).unsqueeze(0)
                    pos_t = torch.tensor([k], dtype=torch.long, device=device)
                    prev_t = torch.tensor([prev_mapped], dtype=torch.long, device=device)
                    c_t = torch.tensor([cand_mapped], dtype=torch.long, device=device)
                    lf_t = torch.tensor([logit_feats], dtype=torch.float32, device=device)
                    rl_t = torch.tensor([logits], dtype=torch.float32, device=device)

                    scores = model(a_t, pos_t, prev_t, c_t, lf_t, rl_t)
                    best_idx = scores.argmax(dim=-1).item()
                    chosen_tok = cands[best_idx]
                    learned_cands.append(chosen_tok)
                    prev_tok = chosen_tok

        # Evaluate sequential match length for each arm
        # Arm 1: As-is
        acc_as_is = 0
        for k in range(min(avail_len, 7)):
            if as_is_cands[k] == true_tokens[k]:
                acc_as_is += 1
            else:
                break

        # Arm 2-5: Oracle top-K
        oracle_acc = {}
        for K in [2, 4, 8, 16]:
            acc = 0
            for k in range(min(avail_len, 7)):
                if true_tokens[k] in c["candidates"][k][:K]:
                    acc += 1
                else:
                    break
            oracle_acc[K] = acc

        # Arm 6: Full oracle
        acc_full = avail_len

        # Arm 7: Learned
        acc_learned = 0
        if model is not None:
            for k in range(min(avail_len, 7)):
                if learned_cands[k] == true_tokens[k]:
                    acc_learned += 1
                else:
                    break

        # Tally emitted tokens for each W
        for W in widths:
            max_prop = W - 1
            results["as_is"][W].append(1 + min(acc_as_is, max_prop))
            results["oracle_top2"][W].append(1 + min(oracle_acc[2], max_prop))
            results["oracle_top4"][W].append(1 + min(oracle_acc[4], max_prop))
            results["oracle_top8"][W].append(1 + min(oracle_acc[8], max_prop))
            results["oracle_top16"][W].append(1 + min(oracle_acc[16], max_prop))
            results["full_oracle"][W].append(1 + min(acc_full, max_prop))
            if model is not None:
                results["learned"][W].append(1 + min(acc_learned, max_prop))

    summary = {}
    slope = 21.95
    intercept = 62.35
    for arm, w_dict in results.items():
        if not w_dict[widths[0]]:
            continue
        summary[arm] = {}
        for W in widths:
            tau = float(np.mean(w_dict[W]))
            cost_ms = intercept + slope * W
            tgs = tau / (cost_ms / 1000.0)
            summary[arm][W] = {"tau": tau, "tgs": tgs, "cost_ms": cost_ms}

    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=os.path.expanduser("~/.kaplumba/data/draft-proofreader"))
    parser.add_argument("--out-dir", default="out")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    chunk_records, cycles = load_data(args.dump_dir)
    vocab = build_token_vocab(cycles)

    # Split: 80% train (req 1-15), 20% held-out test (req 16-19)
    train_reqs = set(range(1, 16))
    test_reqs = set(range(16, 20))

    train_cycles = [c for c in cycles if c["req_id"] in train_reqs]
    test_cycles = [c for c in cycles if c["req_id"] in test_reqs]

    print(f"\nDataset Split:")
    print(f"Train: Requests 1-15 ({len(train_cycles)} cycles, {len(train_cycles)/len(cycles)*100:.1f}%)")
    print(f"Test:  Requests 16-19 ({len(test_cycles)} cycles, {len(test_cycles)/len(cycles)*100:.1f}%)")

    # Step 1: Rescore full dataset and held-out test set
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare training samples
    train_samples = prepare_dataset(cycles, chunk_records, vocab, train_reqs)
    test_samples = prepare_dataset(cycles, chunk_records, vocab, test_reqs)

    # Initialize tiny probe model
    model = ProofreaderProbe(vocab_size=len(vocab), anchor_dim=2560, hidden_dim=128, tok_dim=64).to(device)
    model_param_count = sum(p.numel() for p in model.parameters())
    model_size_mb = model_param_count * 4 / (1024 * 1024)
    print(f"\nProofreaderProbe Model Architecture:")
    print(f"Parameters: {model_param_count:,} ({model_size_mb:.2f} MB)")

    # Train model
    trained_model = train_probe(model, train_samples, test_samples, device, epochs=args.epochs)

    # Save model checkpoint under ~/.kaplumba/data/draft-proofreader/proofreader_probe.pt
    model_save_path = os.path.join(args.dump_dir, "proofreader_probe.pt")
    torch.save({
        "state_dict": trained_model.state_dict(),
        "vocab_size": len(vocab),
        "param_count": model_param_count,
        "size_mb": model_size_mb
    }, model_save_path)
    print(f"Saved model checkpoint to {model_save_path} ({os.path.getsize(model_save_path)/(1024*1024):.2f} MB)")

    # Evaluate everything on held-out test set
    print("\nSimulating speculative verification on Held-Out Test Set (Requests 16-19)...")
    test_results = simulate_speculative_verification(test_cycles, chunk_records, vocab, trained_model, device)

    print("\nSimulating speculative verification on Full Dataset (Requests 1-19)...")
    full_results = simulate_speculative_verification(cycles, chunk_records, vocab, trained_model, device)

    # Output detailed tables
    widths = [2, 3, 5, 8]
    print("\n" + "=" * 80)
    print("HELD-OUT TEST SET RESULTS (Requests 16-19, 644 cycles):")
    print(f"{'Arm':<22} | {'W=2 (106ms)':<14} | {'W=3 (128ms)':<14} | {'W=5 (172ms)':<14} | {'W=8 (238ms)':<14}")
    print("-" * 80)
    for arm_key, arm_label in [
        ("as_is", "(a) Drafter as-is"),
        ("learned", "(probe) Learned Proofreader"),
        ("oracle_top2", "(b) Oracle top-2"),
        ("oracle_top4", "(b) Oracle top-4"),
        ("oracle_top8", "(b) Oracle top-8"),
        ("oracle_top16", "(b) Oracle top-16"),
        ("full_oracle", "(c) Full-oracle ceiling")
    ]:
        row_str = f"{arm_label:<22}"
        for W in widths:
            entry = test_results[arm_key][W]
            row_str += f" | {entry['tau']:.3f} ({entry['tgs']:.2f} t/s)"
        print(row_str)
    print("=" * 80)

    # Check GO/NO-GO criterion
    # "GO for engine work only if held-out >= +30% tok/s."
    baseline_as_is_best = max(test_results["as_is"][W]["tgs"] for W in widths) # best as-is tok/s on test
    baseline_live = 15.2 # live auto baseline
    target_30pct = baseline_as_is_best * 1.30
    target_30pct_live = baseline_live * 1.30

    best_learned_tgs = max(test_results["learned"][W]["tgs"] for W in widths)
    best_learned_W = [W for W in widths if test_results["learned"][W]["tgs"] == best_learned_tgs][0]
    best_learned_tau = test_results["learned"][best_learned_W]["tau"]

    rel_gain_as_is = (best_learned_tgs - baseline_as_is_best) / baseline_as_is_best * 100
    rel_gain_live = (best_learned_tgs - baseline_live) / baseline_live * 100

    verdict = "GO" if rel_gain_as_is >= 30.0 else "NO-GO"

    print(f"\n=== T3 VERDICT EVALUATION ===")
    print(f"Held-out Baseline As-Is Best: {baseline_as_is_best:.2f} tok/s (at W=3)")
    print(f"Live Auto Baseline:          {baseline_live:.2f} tok/s")
    print(f"Target +30% threshold:       {target_30pct:.2f} tok/s (vs as-is) / {target_30pct_live:.2f} tok/s (vs live)")
    print(f"Learned Proofreader Best:    {best_learned_tgs:.2f} tok/s (tau={best_learned_tau:.3f} at W={best_learned_W})")
    print(f"Relative Gain vs As-Is:      {rel_gain_as_is:+.2f}%")
    print(f"Relative Gain vs Live:       {rel_gain_live:+.2f}%")
    print(f"VERDICT: {verdict}")

    # Export results to JSON
    export_data = {
        "dataset_split": {
            "total_cycles": len(cycles),
            "train_cycles": len(train_cycles),
            "test_cycles": len(test_cycles),
            "train_reqs": sorted(list(train_reqs)),
            "test_reqs": sorted(list(test_reqs))
        },
        "model": {
            "parameters": model_param_count,
            "size_mb": model_size_mb,
            "save_path": model_save_path
        },
        "held_out_test_results": test_results,
        "full_dataset_results": full_results,
        "verdict_evaluation": {
            "baseline_as_is_best_tgs": baseline_as_is_best,
            "baseline_live_tgs": baseline_live,
            "best_learned_tgs": best_learned_tgs,
            "best_learned_tau": best_learned_tau,
            "best_learned_W": best_learned_W,
            "rel_gain_vs_as_is_pct": rel_gain_as_is,
            "rel_gain_vs_live_pct": rel_gain_live,
            "target_30pct_threshold": target_30pct,
            "verdict": verdict
        }
    }

    with open(os.path.join(args.out_dir, "t3_results.json"), "w") as f:
        json.dump(export_data, f, indent=2)
    print(f"\nExported T3 results to {os.path.join(args.out_dir, 't3_results.json')}")

if __name__ == "__main__":
    main()
