#!/usr/bin/env python3
"""T3 sabotage check: transcribes two row-count rules from the engine source and runs them.

This is NOT a GPU run. It re-states, in Python, two decisions the engine makes from the row count, so the
sabotage can be shown to change the result. Source of each rule is cited next to it.

Rule A (verify attention, device side): runtime/metal/kernels/common/paged_attention_tile.h:196-197
  causal_end = committed_tokens + min(query_row, active_rows - 1) + 1
  Sabotage A: causal_end = committed_tokens + active_rows + 0   (every row sees the whole batch)

Rule B (dense GGUF projection tile on Apple9, e.g. M4 Pro): runtime/ops/LinearGguf.cpp
  apple9Stages(): quantized && faster && stagedTileRows(w.rows) == w.rows     (lines 197-205)
  stagedTileRows(r) = 8 if r <= 8, 16 if r <= 16, else 32                   (line 28)
  faster is true only for apple9StagesFormat formats (line 845+) or Q2_K from two lanes; Q4_K is not in the list.
"""

ROWS = (8, 16, 24, 32)  # verify workloads are lanes * 8 rows (SPLASH_TARGET_VERIFY_ROWS = 8)
COMMITTED = 100
VERIFY_ROWS = 8


def causal_end_correct(committed, query_row, active_rows):
    return committed + min(query_row, active_rows - 1) + 1


def causal_end_sabotaged(committed, query_row, active_rows):
    return committed + active_rows


def stage_rows(r):
    return 8 if r <= 8 else 16 if r <= 16 else 32


def apple9_tile(rows, fmt_faster):
    """Returns 'staged' or 'register' for a quantized segment, per apple9Stages (quantized assumed true)."""
    staged = fmt_faster and stage_rows(rows) == rows
    return "staged" if staged else "register"


def main():
    print("RULE A  verify attention visible-token count for query row i (committed=%d)" % COMMITTED)
    for name, fn in (("correct  ", causal_end_correct), ("sabotage ", causal_end_sabotaged)):
        for active in ROWS:
            counts = [fn(COMMITTED, i, active) - COMMITTED for i in range(VERIFY_ROWS)]
            print("  %s active_rows=%2d  row0..row7 visible = %s" % (name, active, counts))
    same = all(causal_end_correct(COMMITTED, i, a) == causal_end_correct(COMMITTED, i, 8)
               for a in ROWS for i in range(min(a, VERIFY_ROWS)))
    diff = all(causal_end_sabotaged(COMMITTED, i, a) == causal_end_sabotaged(COMMITTED, i, 8)
               for a in ROWS for i in range(min(a, VERIFY_ROWS)))
    print("  row i independent of active_rows: correct=%s  sabotage=%s" % (same, diff))
    print()
    print("RULE B  Apple9 dense projection tile kind by workload rows")
    for label, faster in (("IQ2_XXS-class (apple9StagesFormat)", True), ("Q4_K-class (not listed)", False)):
        kinds = {r: apple9_tile(r, faster) for r in ROWS}
        print("  %-34s %s" % (label, kinds))


if __name__ == "__main__":
    main()
