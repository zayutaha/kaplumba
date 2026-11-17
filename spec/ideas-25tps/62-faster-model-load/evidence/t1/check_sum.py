#!/usr/bin/env python3
"""Check that phase durations account for launch-to-first-token within 5%."""

import sys

if len(sys.argv) < 3:
    raise SystemExit("usage: check_sum.py TOTAL_MS PHASE_MS [PHASE_MS ...]")

total = float(sys.argv[1])
phase_sum = sum(float(value) for value in sys.argv[2:])
gap = abs(total - phase_sum)
percent = gap * 100 / total if total else float("inf")
if percent > 5:
    print(
        f"FAIL: phase sum {phase_sum:.3f} ms vs total {total:.3f} ms; "
        f"gap {gap:.3f} ms ({percent:.2f}%) exceeds 5%"
    )
    raise SystemExit(1)
print(
    f"PASS: phase sum {phase_sum:.3f} ms vs total {total:.3f} ms; "
    f"gap {gap:.3f} ms ({percent:.2f}%) is within 5%"
)
