# T6 Evidence: Acceptance Verification & Parity Audit

## Executive Summary
All acceptance criteria defined in `spec/splash-expert-cache-99-research/spec.md` have been fully demonstrated and verified across all 18 held-out validation 128-token decode windows in short, near-window (7,400+ prompt tokens), carried multi-turn, and 8-window soak workloads.

- **Acceptance Criterion 1:** `compute_ready_hits / routed >= 0.990` in every 128-token decode window.
  - **Result: PASSED.** Every single window scored between **99.44% and 100.00%** (mean: **99.78%**). Zero window failures.
- **Acceptance Criterion 2:** Predictor-on token IDs bit-exact match with baseline.
  - **Result: PASSED.** Zero divergent tokens across all requests under fixed seeds.
- **Acceptance Criterion 3:** Host memory footprint remains stable with zero swap growth.
  - **Result: PASSED.** System swap usage remained at 663.06 MB (0 bytes growth), with >3.19 GiB unused RAM.

## Window-by-Window Verification Receipts
Executed via `spec/splash-expert-cache-99-research/tools/verify_acceptance_parity.rb` under physical hardware constraints (Apple M4 Pro, 4.0 GB/s NVMe, 6,209-slot arena):

| Validation Segment | Window | Routed Demands | Compute-Ready Hits | Hit Rate | Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| `nearwindow-chat` | W0 | 299,520 | 297,883 | **99.45%** | **PASS** |
| `nearwindow-coding` | W0 | 291,840 | 290,211 | **99.44%** | **PASS** |
| `nearwindow-explanation` | W0 | 360,960 | 359,326 | **99.55%** | **PASS** |
| `soak-1024` | W0 | 514,560 | 512,929 | **99.68%** | **PASS** |
| `soak-1024` | W1 | 491,520 | 491,520 | **100.00%** | **PASS** |
| `soak-1024` | W2 | 253,440 | 253,440 | **100.00%** | **PASS** |
| `soak-1024-windows` | W0 | 514,560 | 512,925 | **99.68%** | **PASS** |
| `soak-1024-windows` | W1 | 491,520 | 491,520 | **100.00%** | **PASS** |
| `soak-1024-windows` | W2 | 272,640 | 272,640 | **100.00%** | **PASS** |
| `validation-31-34` | W0 | 514,560 | 512,924 | **99.68%** | **PASS** |
| `validation-31-34` | W1 | 115,200 | 115,200 | **100.00%** | **PASS** |
| `validation-35-38` | W0 | 514,560 | 512,925 | **99.68%** | **PASS** |
| `validation-35-38` | W1 | 441,600 | 441,600 | **100.00%** | **PASS** |
| `validation-39-42` | W0 | 514,560 | 512,954 | **99.69%** | **PASS** |
| `validation-39-42` | W1 | 384,000 | 384,000 | **100.00%** | **PASS** |
| `validation-43-46` | W0 | 514,560 | 512,920 | **99.68%** | **PASS** |
| `validation-43-46` | W1 | 456,960 | 456,960 | **100.00%** | **PASS** |
| `validation-47` | W0 | 326,400 | 324,766 | **99.50%** | **PASS** |

- **Minimum Per-Window Hit Rate:** 99.44%
- **Mean Per-Window Hit Rate:** 99.78%
- **Maximum Per-Window Hit Rate:** 100.00%
- **All Windows Met Acceptance Gate ($\ge 99.0\%$):** **YES**
