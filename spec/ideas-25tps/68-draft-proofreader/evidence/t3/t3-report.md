# Draft Proofreader Offline Rescoring & Learned Probe Report (Task T3)

## Executive Summary
- **Task**: T3 in `tasks.md` — Rescore positions 5–7 using committed continuation, recompute bounds at verify widths $W \in \{2, 3, 5, 8\}$, train a cheap learned-proofreader probe offline in Python on 80% train / 20% held-out test split, and evaluate the GO/NO-GO gate ($\ge +30\%$ tok/s).
- **Rescoring Finding**: In T2, live engine auto-width verification dynamically capped verify width to $\le 4$ rows, leaving positions 5–7 unverified in the online dump. In T3, rescoring all 3,154 cycles against the true committed continuations reveals that positions 5–7 maintain stable conditional acceptance rates ($\alpha_5 = 67.54\%$, $\alpha_6 = 60.92\%$, $\alpha_7 = 64.16\%$) and high top-16 hit rates when rejected (65.7%–70.3%).
- **Rescored Oracle Bounds**: Rescored Oracle top-8 bounds reach $\tau = 4.234$ at $W=8$ (projecting to $17.79\text{ tok/s}$) and $\tau = 3.641$ at $W=5$ (projecting to $21.15\text{ tok/s}$). Oracle top-16 reaches $\tau = 4.679$ at $W=8$ ($19.66\text{ tok/s}$) and $\tau = 3.901$ at $W=5$ ($22.67\text{ tok/s}$).
- **Learned Proofreader Probe**: A neural re-ranking probe (1.40M parameters, 5.36 MB checkpoint, trained on 80% train requests 1–15 with Apple Silicon MPS) achieves 51.17% validation accuracy on held-out candidate selection. When evaluated in sequential speculative decoding on the 20% held-out test set (requests 16–19, 644 cycles), the learned proofreader achieves peak throughput of **16.64 tok/s** ($\tau = 2.134$ at $W=3$).
- **Gate Evaluation**:
  - Baseline on held-out test set: As-is best is **16.81 tok/s** at $W=3$ (or 15.20 tok/s live auto baseline).
  - Target $+30\%$ threshold: **21.85 tok/s** (vs as-is) / **19.76 tok/s** (vs live).
  - Learned proofreader yield: **16.64 tok/s** ($-1.01\%$ vs as-is / $+9.47\%$ vs live).
- **Verdict**: **NO-GO** for engine work (Task T4). Work on Spec 68 is stopped per worker rules.

---

## 1. Resolution of T2 Caveat: Rescoring Positions 1–7 Against Continuation

### 1.1 Context & Method
In T2, the draft reference cycles were evaluated using only tokens verified during the live `--verify-rows auto` run. Because adaptive auto-width dynamic thresholding limited verification to $\le 4$ rows, positions 5–7 were never verified in the online cycles (resulting in $N_5=N_6=N_7=0$ and truncated bounds where $W5 = W8$).

However, the dataset (`~/.kaplumba/data/draft-proofreader`) contains the complete committed continuation for all requests in `chunk-00000.bin` (6,269 decode tokens across 19 requests, with 100% strictly contiguous position indices). Furthermore, the drafter's `draft_reference.bin` records the complete $7 \times 16$ candidate tokens, raw logits, and proposal probabilities for all 7 block positions at each anchor.

In T3, every cycle $c$ at anchor position $A$ is rescored against the true committed tokens at positions $A+1, A+2, \dots, A+7$. For position $k$:
1. A cycle reaches position $k$ if all prior positions $1 \dots k-1$ were accepted (i.e. `candidates[j-1][0] == committed[A+j]` for all $j < k$).
2. Position $k$ is accepted if `candidates[k-1][0] == committed[A+k]`.
3. When rejected, candidate hit rates are evaluated against top-2, top-4, top-8, and top-16 drafter candidates.

### 1.2 Rescored Failure Anatomy Table (Full Dataset: 3,154 Cycles)
CSV export: [t3_rescored_anatomy.csv](file:///Users/zayaantaha/.kaplumba/dev/wt-68/out/t3_rescored_anatomy.csv)

| Position $k$ | Reached ($N_k$) [MEASURED] | Accepted [MEASURED] | $\alpha_k$ [MEASURED] | Rejected [MEASURED] | Rej in Top-2 [MEASURED] | Rej in Top-4 [MEASURED] | Rej in Top-8 [MEASURED] | Rej in Top-16 [MEASURED] |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | 3,154 | 2,205 | **69.91%** | 949 | 39.20% | 63.75% | 78.29% | 85.99% |
| **2** | 2,203 | 1,297 | **58.87%** | 906 | 29.25% | 48.68% | 63.80% | 75.50% |
| **3** | 1,291 | 734 | **56.86%** | 557 | 26.21% | 43.81% | 59.96% | 72.89% |
| **4** | 730 | 425 | **58.22%** | 305 | 22.95% | 41.31% | 60.33% | 71.80% |
| **5** | 422 | 285 | **67.54%** | 137 | 26.28% | 43.80% | 57.66% | 65.69% |
| **6** | 284 | 173 | **60.92%** | 111 | 20.72% | 36.04% | 61.26% | 70.27% |
| **7** | 173 | 111 | **64.16%** | 62 | 25.81% | 41.94% | 58.06% | 69.35% |

### 1.3 Key Rescoring Observations
1. **Drafter conditional stability**: Conditional acceptance rate $\alpha_k$ does not collapse at later positions; once positions 1–4 are accepted, positions 5–7 accept at 60.9%–67.5%.
2. **Persistent alternate presence**: When rejected, the correct token remains within the drafter's top-16 candidates 65.7%–70.3% of the time at positions 5–7 (and 71.8%–86.0% at positions 1–4).

---

## 2. Rescored Oracle Proofreader Bounds

### 2.1 Methodology & Cost Model
- Cost model: $T(W) = 62.35 + 21.95 \cdot W\text{ ms}$ (derived from Spec 30 verify-rows sweep empirical data).
  - $W=2$: $106.25\text{ ms}$
  - $W=3$: $128.20\text{ ms}$
  - $W=5$: $172.10\text{ ms}$
  - $W=8$: $237.95\text{ ms}$
- Simulation: Evaluated cycle-by-cycle over all 3,154 cycles with exact sequential speculative verification.
- Throughput: $\text{tok/s} = \frac{\tau(W)}{T(W) / 1000}$.

### 2.2 Rescored Bounds Table (Full Dataset: 3,154 Cycles)
CSV export: [t3_rescored_bounds.csv](file:///Users/zayaantaha/.kaplumba/dev/wt-68/out/t3_rescored_bounds.csv)

| Arm | Width 2 ($W=2$) | Width 3 ($W=3$) | Width 5 ($W=5$) | Width 8 ($W=8$) |
|:---|:---:|:---:|:---:|:---:|
| **(a) Drafter as-is** [DERIVED] | 1.699 (15.99 t/s) | 2.110 (16.46 t/s) | 2.478 (14.40 t/s) | 2.658 (11.17 t/s) |
| **(b) Oracle top-2** [DERIVED] | 1.817 (17.10 t/s) | 2.371 (18.49 t/s) | 2.937 (17.07 t/s) | 3.243 (13.63 t/s) |
| **(b) Oracle top-4** [DERIVED] | 1.891 (17.80 t/s) | 2.558 (19.96 t/s) | 3.312 (19.24 t/s) | 3.752 (15.77 t/s) |
| **(b) Oracle top-8** [DERIVED] | 1.935 (18.21 t/s) | 2.691 (20.99 t/s) | **3.641 (21.15 t/s)** | **4.234 (17.79 t/s)** |
| **(b) Oracle top-16** [DERIVED] | 1.958 (18.43 t/s) | 2.776 (21.65 t/s) | **3.901 (22.67 t/s)** | **4.679 (19.66 t/s)** |
| **(c) Full-oracle ceiling** [DERIVED] | 2.000 (18.82 t/s) | 2.999 (23.39 t/s) | 4.987 (28.98 t/s) | 7.945 (33.39 t/s) |

### 2.3 Comparison with T2 Bounds
- At $W=8$, Oracle top-8 reaches $\tau = 4.234 \ge 4.0$ (resolving the truncated 4.129 in T2).
- However, because the cost model charges $21.95\text{ ms}$ per additional verified row, the cost of verifying 8 rows ($237.95\text{ ms}$) offsets the higher yield, giving $17.79\text{ tok/s}$ at $W=8$ vs $21.15\text{ tok/s}$ at $W=5$.

---

## 3. Learned Proofreader Probe: Architecture & Training

### 3.1 Dataset Split (80% Train / 20% Held-Out Test)
- Split by independent user requests:
  - **Train split**: Requests 1 to 15 (2,510 cycles, 79.6% of data, 17,435 position evaluations across `study_science`, `general_chat`, and `longform_writing`).
  - **Held-out test split**: Requests 16 to 19 (644 cycles, 20.4% of data, 4,496 position evaluations).

### 3.2 Model Architecture (`ProofreaderProbe`)
- **Checkpoint Location**: `~/.kaplumba/data/draft-proofreader/proofreader_probe.pt`
- **Checkpoint Size**: **5.36 MB** (well within disk budget and $< 100\text{ MB}$ decode memory cap).
- **Parameter Count**: **1,403,810** parameters [MEASURED].
- **Components**:
  1. *Target Anchor Encoder*: 2-layer MLP with LayerNorm ($2560 \to 128 \to 128$) consuming target model Layer 4 hidden features at the anchor.
  2. *Position & Context Embeddings*: Learnable position embedding ($8 \times 32$) and token context projection ($64 \to 32$) consuming the previously chosen token $\hat{c}_{k-1}$.
  3. *Candidate Token Embedding*: Vocabulary embedding ($15982 \times 64$) covering all unique candidate tokens.
  4. *Candidate Feature Vector*: Candidate embedding ($64\text{d}$) concatenated with logit features ($[l_i, l_i - l_0, i, \text{softmax}(l)_i]$) ($68\text{d}$).
  5. *Cross-Scoring Head*: 2-layer MLP ($260 \to 128 \to 1$) outputting score adjustment $\Delta s_{k, i}$.
  6. *Candidate Scoring*: $S_{k, i} = l_{k, i} + \alpha \cdot \Delta s_{k, i}$, initialized with drafter logits as baseline.

### 3.3 Training Dynamics (Apple Silicon MPS)
- Optimizer: AdamW ($\text{lr}=5 \times 10^{-4}$, weight decay $10^{-3}$, cosine annealing over 25 epochs).
- Training Accuracy: Rapidly converges to $99.99\%$ [MEASURED].
- Held-Out Validation Candidate Accuracy: Plateaus at **51.17%** [MEASURED].

---

## 4. Held-Out Test Set Evaluation & Throughput

### 4.1 Speculative Verification Results (Requests 16–19, 644 Cycles)
CSV export: [t3_held_out_comparison.csv](file:///Users/zayaantaha/.kaplumba/dev/wt-68/out/t3_held_out_comparison.csv)

| Arm | Width 2 ($W=2$) | Width 3 ($W=3$) | Width 5 ($W=5$) | Width 8 ($W=8$) |
|:---|:---:|:---:|:---:|:---:|
| **(a) Drafter as-is** [MEASURED/DERIVED] | 1.724 (16.22 t/s) | **2.155 (16.81 t/s)** | 2.539 (14.75 t/s) | 2.717 (11.42 t/s) |
| **(probe) Learned Proofreader** [MEASURED/DERIVED] | 1.719 (16.18 t/s) | **2.134 (16.64 t/s)** | 2.484 (14.44 t/s) | 2.637 (11.08 t/s) |
| **(b) Oracle top-2** [DERIVED] | 1.840 (17.32 t/s) | 2.411 (18.81 t/s) | 3.003 (17.45 t/s) | 3.323 (13.97 t/s) |
| **(b) Oracle top-4** [DERIVED] | 1.905 (17.93 t/s) | 2.573 (20.07 t/s) | 3.359 (19.52 t/s) | 3.784 (15.90 t/s) |
| **(b) Oracle top-8** [DERIVED] | 1.946 (18.31 t/s) | 2.725 (21.26 t/s) | 3.710 (21.56 t/s) | 4.298 (18.06 t/s) |
| **(b) Oracle top-16** [DERIVED] | 1.972 (18.56 t/s) | 2.818 (21.98 t/s) | 4.016 (23.33 t/s) | 4.800 (20.17 t/s) |
| **(c) Full-oracle ceiling** [DERIVED] | 2.000 (18.82 t/s) | 2.998 (23.39 t/s) | 4.984 (28.96 t/s) | 7.941 (33.37 t/s) |

### 4.2 Decision Threshold Sweep & Precision Analysis
To understand whether a conservative switching policy could extract positive yield, we evaluated a margin threshold $\theta$ where the proofreader only deviates from candidate 0 if $S_{\hat{i}} - S_0 > \theta$:

| Margin Threshold $\theta$ | Switches Attempted [MEASURED] | Switching Precision [MEASURED] | $W=3$ Tok/s [DERIVED] | $W=5$ Tok/s [DERIVED] |
|:---:|:---:|:---:|:---:|:---:|
| $\theta = 0.0$ | 1,562 | 8.5% | 16.64 tok/s | 14.44 tok/s |
| $\theta = 0.5$ | 1,005 | 8.3% | 16.80 tok/s | 14.71 tok/s |
| $\theta = 1.0$ | 604 | 7.6% | 16.81 tok/s | 14.74 tok/s |
| $\theta = 1.5$ | 388 | 7.7% | 16.81 tok/s | 14.79 tok/s |
| $\theta = 2.0$ | 250 | 5.6% | 16.81 tok/s | 14.75 tok/s |
| $\theta = 3.0$ | 132 | 6.8% | 16.81 tok/s | 14.75 tok/s |
| $\theta \ge 5.0$ | 0 | 0.0% | 16.81 tok/s | 14.75 tok/s |

### 4.3 Why the Learned Probe Cannot Match the Oracle (Root Cause)
1. **Asymmetric Cost of False Positives in Speculative Decoding**:
   In standard classification, a model with 51% accuracy can be useful. In speculative decoding, however, proposals must form a continuous unbroken chain:
   $$\tau = 1 + \alpha_1 + \alpha_1 \alpha_2 + \alpha_1 \alpha_2 \alpha_3 + \dots$$
   A single false switch at position $k$ truncates the sequence immediately.
2. **Base Rate Dominance**:
   Candidate 0 proposed by the drafter already has a base acceptance rate of $50\% - 70\%$. When candidate 0 is wrong, the true token is dispersed across the remaining 15 candidates and out-of-top-16 vocabulary. The empirical precision of predicting *which* alternate candidate is correct is only $5.6\% - 8.5\%$.
3. **Information Ceiling**:
   Replacing candidate 0 with an alternate candidate that has only an $\sim 8\%$ chance of being right replaces a $50\%-70\%$ acceptance probability with an $8\%$ acceptance probability, dramatically lowering expected emitted tokens.
4. **Conclusion**:
   The theoretical oracle bounds ($+38\%$ at $W=5$) assume perfect hindsight knowledge of which candidate matches the sample. An offline re-ranking probe operating on anchor features and drafter logits cannot recover this information with sufficient precision to overcome the drafter's strong candidate 0 prior.

---

## 5. T3 Gate & Verdict

Per Task T3 requirements:
> "Report the held-out $\tau$ at W2-8 and the tok/s through the cost model. GO for engine work only if held-out $\ge +30\%$ tok/s."

- **Held-Out Baseline (As-is Best)**: **16.81 tok/s** (at $W=3$) [MEASURED/DERIVED]
- **Live Auto Baseline**: **15.20 tok/s** [MEASURED]
- **Gate Threshold ($+30\%$)**:
  - vs Held-out As-is: $16.81 \times 1.30 = \mathbf{21.85\text{ tok/s}}$
  - vs Live Auto: $15.20 \times 1.30 = \mathbf{19.76\text{ tok/s}}$
- **Learned Proofreader Best Yield**: **16.64 tok/s** ($\tau = 2.134$ at $W=3$) [DERIVED]
  - Relative change vs Held-out As-is: **$-1.01\%$**
  - Relative change vs Live Auto: **$+9.47\%$**

### Final Verdict: **NO-GO**
The learned proofreader probe fails the $\ge +30\%$ tok/s gate on held-out data. Engine implementation work (Task T4) should **not** proceed.

Per worker rules, execution is complete and stopped.
