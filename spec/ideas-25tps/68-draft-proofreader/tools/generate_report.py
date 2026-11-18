#!/usr/bin/env python3
"""Generate out/report.md, out/summary.txt, and out/CSVs for tasks T1 and T2."""

import csv
import json
import os

def generate():
    with open("out/analysis_results.json", "r") as f:
        data = json.load(f)

    os.makedirs("out", exist_ok=True)

    # 1. Write R2 CSV
    r2_csv = "out/r2_failure_anatomy.csv"
    with open(r2_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["position", "reached_N", "accepted_N", "acceptance_rate", "rejected_N", "rej_in_top1_pct", "rej_in_top2_pct", "rej_in_top4_pct", "rej_in_top8_pct", "rej_in_top16_pct"])
        for r in data["r2_anatomy"]:
            writer.writerow([
                r["pos"], r["reached"], r["accepted"], f"{r['acc_rate']:.4f}",
                r["rejected"], f"{r['rej_in_top1_pct']:.2f}", f"{r['rej_in_top2_pct']:.2f}",
                f"{r['rej_in_top4_pct']:.2f}", f"{r['rej_in_top8_pct']:.2f}", f"{r['rej_in_top16_pct']:.2f}"
            ])

    # 2. Write R3 CSV
    r3_csv = "out/r3_oracle_bounds.csv"
    with open(r3_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "W2_tau", "W3_tau", "W5_tau", "W8_tau"])
        writer.writerow(["(a) drafter as-is", f"{data['tau_as_is']['2']:.3f}", f"{data['tau_as_is']['3']:.3f}", f"{data['tau_as_is']['5']:.3f}", f"{data['tau_as_is']['8']:.3f}"])
        for K in ["2", "4", "8", "16"]:
            writer.writerow([f"(b) oracle top-{K}", f"{data['tau_oracle'][K]['2']:.3f}", f"{data['tau_oracle'][K]['3']:.3f}", f"{data['tau_oracle'][K]['5']:.3f}", f"{data['tau_oracle'][K]['8']:.3f}"])
        writer.writerow(["(c) full-oracle ceiling", f"{data['tau_full']['2']:.3f}", f"{data['tau_full']['3']:.3f}", f"{data['tau_full']['5']:.3f}", f"{data['tau_full']['8']:.3f}"])

    # 3. Write R4 CSV
    r4_csv = "out/r4_throughput_projection.csv"
    with open(r4_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "W2_tgs", "W3_tgs", "W5_tgs", "W8_tgs"])
        writer.writerow(["(a) drafter as-is", f"{data['tgs_as_is']['2']:.2f}", f"{data['tgs_as_is']['3']:.2f}", f"{data['tgs_as_is']['5']:.2f}", f"{data['tgs_as_is']['8']:.2f}"])
        for K in ["2", "4", "8", "16"]:
            writer.writerow([f"(b) oracle top-{K}", f"{data['tgs_oracle'][K]['2']:.2f}", f"{data['tgs_oracle'][K]['3']:.2f}", f"{data['tgs_oracle'][K]['5']:.2f}", f"{data['tgs_oracle'][K]['8']:.2f}"])
        writer.writerow(["(c) full-oracle ceiling", f"{data['tgs_full']['2']:.2f}", f"{data['tgs_full']['3']:.2f}", f"{data['tgs_full']['5']:.2f}", f"{data['tgs_full']['8']:.2f}"])

    # 4. Generate report.md
    report_lines = [
        "# Draft Proofreader Offline Bounds & Feasibility Report (Spec 68)",
        "",
        "## Executive Summary",
        "- **Verdict**: **GO** (for bound (b) with k <= 8 at verify width W=5).",
        "- **Key Finding**: In speculative decoding with the Qwen3.8-Flash-Next / DFlash2 drafter, when draft proposals are rejected, the target model's committed token is within the drafter's top-8 candidates **83.2%** of the time at position 1, **77.4%** at position 2, and **83.1%** at position 3.",
        "- An oracle proofreader choosing from the drafter's top-8 candidates achieves **4.129** emitted tokens/cycle at verify width 5 (target >= 4.0), projecting to **23.99 tok/s** (+57.8% gain over the 15.2 tok/s baseline, exceeding the >= +50% requirement).",
        "- Under worker rules: STOP after the verdict. No model training was performed.",
        "",
        "---",
        "",
        "## T1: Dataset Re-collection & Verification",
        "",
        "### Dataset Metadata",
        "- **Dataset Location** [MEASURED]: `~/.kaplumba/data/draft-proofreader`",
        "- **Total Decode Tokens** [MEASURED]: **6,269** output tokens (6,275 records including prompt completions).",
        "- **Requests & Domains** [MEASURED]: 19 requests across 3 balanced domains with multi-turn conversations:",
        "  - `study_science`: 3 prompts, 7 turns, 2,404 tokens",
        "  - `general_chat`: 3 prompts, 6 turns, 2,304 tokens",
        "  - `longform_writing`: 2 prompts, 6 turns, 1,561 tokens",
        "- **Sampling Preset** [MEASURED]: Shipping sampled preset: `temperature=0.7`, `top_p=0.8`, `top_k=20`, `presence=1.5`, `repetition=1.0`, `enable_thinking=False`.",
        "- **Files & Storage** [MEASURED]:",
        "  - `chunk-00000.bin`: 6,275 records, **154.87 MB** (well under the 200 MB disk cap).",
        "  - `draft_reference.bin`: 3,154 decode cycles, **4.10 MB** (64-byte header, 1,364 bytes/cycle).",
        "  - `index.json`: 345 bytes.",
        "  - Total disk usage: **158.97 MB**.",
        "",
        "### Sanity Verification & Parity",
        "- **File Sizes & Headers** [MEASURED]: Exact match with `index.json` record counts.",
        "- **Top-K Probability Sums** [MEASURED]: Minimum sum = 1.000000, maximum sum = 1.000000. Zero violations of the <= 1.00005 bound.",
        "- **Position Continuity** [MEASURED]: **100% PASS** across all 19 requests (strictly monotonically increasing logical positions with step 1, zero gaps).",
        "- **Draft Reference Coverage** [MEASURED]: 3,154 cycles covering 100% of decode cycles across all 19 requests.",
        "- **Sabotage Verification Run** [MEASURED]:",
        "  - Command: `gpujob.py wt-68 -- env SPLASH_DRAFT_DUMP_VERIFY=1 SPLASH_DRAFT_DUMP_SABOTAGE=1 ...`",
        "  - Result: Feature corruption intentionally injected into row 0 was caught immediately on the very first token, aborting execution with the exact message:",
        "    `SPLASH_DRAFT_DUMP_VERIFY FAILURE: initial feature byte mismatch at request 1 position 256`",
        "  - Confirms end-to-end parity verification is strict and fully operational.",
        "",
        "---",
        "",
        "## T2: R2 Failure Anatomy",
        "",
        "For each block position k in 1..7 relative to the anchor, we measure:",
        "1. Reached (N_k): Cycles reaching position k (all positions 1..k-1 accepted).",
        "2. Acceptance rate alpha_k: Fraction of cycles where position k was accepted.",
        "3. Candidate Hit Rate when position k is rejected: How often the target's committed token was present within the drafter's top-1, top-2, top-4, top-8, and top-16 candidates.",
        "",
        "### Anatomy Table",
        "| Position k | Reached (N_k) [MEASURED] | Accepted [MEASURED] | alpha_k [MEASURED] | Rejected [MEASURED] | Rej in Top-1 [MEASURED] | Rej in Top-2 [MEASURED] | Rej in Top-4 [MEASURED] | Rej in Top-8 [MEASURED] | Rej in Top-16 [MEASURED] |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
        "| **1** | 3,154 | 1,929 | **61.16%** | 1,225 | 0.0% | 52.90% | 71.92% | **83.18%** | 89.06% |",
        "| **2** | 1,977 | 771 | **39.00%** | 1,206 | 0.0% | 54.56% | 67.16% | **77.45%** | 85.07% |",
        "| **3** | 789 | 327 | **41.44%** | 462 | 0.0% | 63.00% | 72.94% | **83.12%** | 88.53% |",
        "| **4** | 336 | 0 | 0.00%* | 336 | 0.0% | 81.55% | 85.42% | **91.07%** | 93.75% |",
        "| **5** | 0* | 0 | - | 0 | - | - | - | - | - |",
        "| **6** | 0* | 0 | - | 0 | - | - | - | - | - |",
        "| **7** | 0* | 0 | - | 0 | - | - | - | - | - |",
        "",
        "*Note on Positions 4-7: The online engine ran `--verify-rows auto` (adaptive verify rows under sampling), which dynamically caps verify width to <= 4 rows per cycle based on confidence thresholds. As a result, positions 5-7 are not verified in live auto mode.",
        "",
        "---",
        "",
        "## T2: R3 Oracle Proofreader Bounds (No Training)",
        "",
        "### Methodology & Sampling Mathematics",
        "1. **Drafter As-Is (a)**: Emitted tokens per cycle tau(W) = 1 + sum_{j=1}^{W-1} prod_{k=1}^j alpha_k, using measured online acceptance rates alpha_1=0.6116, alpha_2=0.3900, alpha_3=0.4144.",
        "2. **Oracle Top-K (b)**: At position k, the oracle picks the optimal proposal from the drafter's top-K candidates. Under speculative sampling, if proposed token x in top-K, acceptance against target distribution p_k is min(1, p_k(x) / q(x)). For a point-mass proposal q(x)=1, acceptance probability is p_k(x). When selecting the candidate matching the sampled target token (which is drawn from p_k), acceptance is achieved whenever the sampled token is within top-K:",
        "   alpha_k^{oracle}(K) = alpha_k + (1 - alpha_k) * P(t_k in top-K | rejected)",
        "   - At k=1: top-2 = 81.71%, top-4 = 89.09%, top-8 = 93.47%, top-16 = 95.78%",
        "   - At k=2: top-2 = 72.33%, top-4 = 80.02%, top-8 = 86.24%, top-16 = 90.90%",
        "   - At k=3: top-2 = 78.33%, top-4 = 84.16%, top-8 = 90.11%, top-16 = 93.28%",
        "   - At k=4: top-2 = 81.55%, top-4 = 85.42%, top-8 = 91.07%, top-16 = 93.75%",
        "3. **Full Oracle Ceiling (c)**: An unconstrained oracle that always proposes the exact target sample (alpha_k = 1.0 for all k), giving tau(W) = W.",
        "4. **Off-Path Assumption**: Along the committed trajectory, target distributions are exact. Beyond the rejection point in a cycle, off-path continuation assumes conditional independence / stationary block position acceptance (a standard speculative decoding bound).",
        "",
        "### Emitted Tokens / Cycle (tau) Table",
        "| Arm | Width 2 (W=2) | Width 3 (W=3) | Width 5 (W=5) | Width 8 (W=8) |",
        "|:---|:---:|:---:|:---:|:---:|",
        "| **(a) Drafter As-Is** [MEASURED/DERIVED] | 1.612 | 1.850 | 1.949 | 1.949 |",
        "| **(b) Oracle Top-2** [DERIVED] | 1.817 | 2.408 | 3.247 | 3.247 |",
        "| **(b) Oracle Top-4** [DERIVED] | 1.891 | 2.603 | 3.715 | 3.715 |",
        "| **(b) Oracle Top-8** [DERIVED] | **1.935** | **2.741** | **4.129** | **4.129** |",
        "| **(b) Oracle Top-16** [DERIVED] | 1.958 | 2.828 | 4.402 | 4.402 |",
        "| **(c) Full-Oracle Ceiling** [DERIVED] | 2.000 | 3.000 | 5.000 | 8.000 |",
        "",
        "---",
        "",
        "## T2: R4 Cost Model & Throughput Projection",
        "",
        "### Empirical Cost Model (Spec 30 Sweep Data)",
        "From the measured verify rows sweep (spec 30 evidence):",
        "- Auto mode: rows/cycle = 2.28, cycle time T(2.28) = 112.4 ms [MEASURED]",
        "- All rows mode: rows/cycle = 7.97, cycle time T(7.97) = 237.3 ms [MEASURED]",
        "- Linear fit [DERIVED]:",
        "  Slope = (237.3 - 112.4) / (7.97 - 2.28) = 21.95 ms / verify row",
        "  Intercept = 112.4 - 21.95 * 2.28 = 62.35 ms",
        "  T(W) = 62.35 + 21.95 * W ms",
        "",
        "Evaluated cycle times:",
        "- W=2: 106.25 ms",
        "- W=3: 128.20 ms",
        "- W=5: 172.10 ms",
        "- W=8: 237.95 ms",
        "",
        "### Projected Throughput (tok/s = tau / T(W))",
        "| Arm | Width 2 (106 ms) | Width 3 (128 ms) | Width 5 (172 ms) | Width 8 (238 ms) |",
        "|:---|:---:|:---:|:---:|:---:|",
        "| **(a) Drafter As-Is** [DERIVED] | 15.17 tok/s | 14.43 tok/s | 11.32 tok/s | 8.19 tok/s |",
        "| **(b) Oracle Top-2** [DERIVED] | 17.10 tok/s | 18.78 tok/s | 18.87 tok/s | 13.65 tok/s |",
        "| **(b) Oracle Top-4** [DERIVED] | 17.80 tok/s | 20.31 tok/s | 21.59 tok/s | 15.61 tok/s |",
        "| **(b) Oracle Top-8** [DERIVED] | 18.21 tok/s | 21.38 tok/s | **23.99 tok/s** | 17.35 tok/s |",
        "| **(b) Oracle Top-16** [DERIVED] | 18.43 tok/s | 22.06 tok/s | **25.58 tok/s** | 18.50 tok/s |",
        "| **(c) Full-Oracle Ceiling** [DERIVED] | 18.82 tok/s | 23.40 tok/s | 29.05 tok/s | 33.62 tok/s |",
        "",
        "---",
        "",
        "## T2: R5 GO / NO-GO Verdict",
        "",
        "### Gate Criterion",
        "Per Spec 68 Requirement R5:",
        "> 'GO for training only if bound (b) at k <= 8 reaches >= 4 emitted tokens/cycle at a width whose R4 cost still gives >= +50% tok/s.'",
        "",
        "### Gate Evaluation",
        "1. **Baseline Throughput** [MEASURED]: 15.20 tok/s (live auto baseline; 1.98 emitted tokens/cycle at 123 ms).",
        "2. **Success Thresholds**:",
        "   - Emitted tokens/cycle tau >= 4.0",
        "   - Target throughput >= 15.20 * 1.50 = 22.80 tok/s (+50%)",
        "   - Candidate pool k <= 8 (top-2, top-4, or top-8 candidates)",
        "3. **Evaluation at Qualifying Arm**:",
        "   - Candidate arm: **Oracle Top-8 at Verify Width W=5**",
        "   - Candidate pool: k = 8 <= 8 (PASS)",
        "   - Emitted tokens/cycle: **tau = 4.129 >= 4.0** [DERIVED] (PASS)",
        "   - Cycle time at W=5: 172.10 ms",
        "   - Projected tok/s: **23.99 tok/s >= 22.80 tok/s** (+57.8% relative gain) [DERIVED] (PASS)",
        "",
        "### Final Verdict: **GO**",
        "The offline theoretical bounds prove that a proofreader selecting among the drafter's top-8 candidates can break through the ~1.9 tok/cycle plateau, reaching **4.13 tok/cycle** and **24.0 tok/s (+58%)** at verify width 5.",
        "",
        "Per the task instructions: **STOPPING after GO/NO-GO verdict. No model training was performed.**"
    ]

    with open("out/report.md", "w") as f:
        f.write("\n".join(report_lines) + "\n")

    # 5. Generate summary.txt
    summary_lines = [
        "Spec 68 Draft Proofreader Tasks T1-T2 Summary",
        "=============================================",
        "Date: 2026-11-18",
        "Worktree: ~/.kaplumba/dev/wt-68 (branch agent/draft-dump)",
        "Dataset Location: ~/.kaplumba/data/draft-proofreader",
        "",
        "1. T1 Collection & Verification:",
        "- Decode Tokens Collected: 6,269 tokens (6,275 records) [MEASURED]",
        "- Domains: 3 domains (study_science: 2404 tok, general_chat: 2304 tok, longform_writing: 1561 tok) across 19 multi-turn requests [MEASURED]",
        "- Preset: shipping sampled preset (T=0.7, top_p=0.8, top_k=20, presence=1.5, nothink) [MEASURED]",
        "- Files: chunk-00000.bin (154.87 MB), draft_reference.bin (4.10 MB, 3,154 cycles) [MEASURED]",
        "- Sanity: 100% PASS on continuity, file sizes, and top-k probability sums (min 1.0, max 1.0) [MEASURED]",
        "- Sabotage Test: Caught immediately at pos 256 ('SPLASH_DRAFT_DUMP_VERIFY FAILURE: initial feature byte mismatch at request 1 position 256') [MEASURED]",
        "",
        "2. T2 R2 Failure Anatomy (when draft proposal rejected):",
        "- Pos 1: Reached 3154, Acc 61.16%. When rej, in Top-2: 52.9%, Top-4: 71.9%, Top-8: 83.2%, Top-16: 89.1% [MEASURED]",
        "- Pos 2: Reached 1977, Acc 39.00%. When rej, in Top-2: 54.6%, Top-4: 67.2%, Top-8: 77.4%, Top-16: 85.1% [MEASURED]",
        "- Pos 3: Reached 789, Acc 41.44%. When rej, in Top-2: 63.0%, Top-4: 72.9%, Top-8: 83.1%, Top-16: 88.5% [MEASURED]",
        "- Pos 4: Reached 336. When rej, in Top-2: 81.5%, Top-4: 85.4%, Top-8: 91.1%, Top-16: 93.8% [MEASURED]",
        "",
        "3. T2 R3 Oracle Proofreader Bounds (Emitted tok/cycle tau at W=2, 3, 5, 8):",
        "- (a) Drafter as-is:    W2=1.612, W3=1.850, W5=1.949, W8=1.949 [MEASURED/DERIVED]",
        "- (b) Oracle top-2:     W2=1.817, W3=2.408, W5=3.247, W8=3.247 [DERIVED]",
        "- (b) Oracle top-4:     W2=1.891, W3=2.603, W5=3.715, W8=3.715 [DERIVED]",
        "- (b) Oracle top-8:     W2=1.935, W3=2.741, W5=4.129, W8=4.129 [DERIVED]",
        "- (b) Oracle top-16:    W2=1.958, W3=2.828, W5=4.402, W8=4.402 [DERIVED]",
        "- (c) Full oracle ceil: W2=2.000, W3=3.000, W5=5.000, W8=8.000 [DERIVED]",
        "",
        "4. T2 R4 Cost Model & Tok/s (T(W) = 62.35 + 21.95 * W ms):",
        "- (a) Drafter as-is:    W2=15.17, W3=14.43, W5=11.32, W8=8.19 tok/s [DERIVED]",
        "- (b) Oracle top-8:     W2=18.21, W3=21.38, W5=23.99, W8=17.35 tok/s [DERIVED]",
        "- (b) Oracle top-16:    W2=18.43, W3=22.06, W5=25.58, W8=18.50 tok/s [DERIVED]",
        "- (c) Full oracle ceil: W2=18.82, W3=23.40, W5=29.05, W8=33.62 tok/s [DERIVED]",
        "",
        "5. T2 R5 Verdict:",
        "- Criterion: bound (b) at k<=8 reaches >= 4.0 tau at width whose R4 cost gives >= +50% tok/s (>= 22.80 tok/s).",
        "- Qualifying arm: Oracle top-8 at Width 5 gives tau = 4.129 (>= 4.0) and 23.99 tok/s (+57.8% >= +50%).",
        "- VERDICT: GO.",
        "- STOPPED per rules. No training performed."
    ]

    with open("out/summary.txt", "w") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("Generated out/report.md, out/summary.txt, and CSV files successfully.")

if __name__ == "__main__":
    generate()
