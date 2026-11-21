# W1b — de-duplicate W1 idea records (one helper per lens group; read mode)

Input: every `work/w1/w1-<lens>-<stance>.md` for the lenses in your group (5 stances per lens). Output: one merged list
of UNIQUE ideas for your group. Rules:
- Merge ideas with the same mechanism, even if worded differently. Keep the best-argued version of the gain arithmetic
  and list every source report id.
- Drop an idea when it (a) is non-exact (changes greedy tokens or the sampling distribution), (b) raises total memory
  above 10.7 GB, (c) needs new hardware, or (d) is on the dead list (FACTS.md §Dead + the F8 reports) without naming a
  changed condition with numbers. Put each dropped idea in a "Dropped" table with the reason and the source id.
- Do not invent ideas, and do not improve the arithmetic. Copy each source's numbers with its labels.
- Rank the kept ideas by claimed bytes/token reduction (or equivalent ms/token), largest first.

Output format:
```
## Kept
| gid | title | mechanism (≤3 lines) | claimed gain (as stated, with label) | memory delta | exactness argument (1 line) | sources |
## Dropped
| title | reason (a/b/c/d + 1 line) | sources |
```
Use gid = `<group letter><nn>` (e.g. A01).

Amended 2026-11-21: groups split to ≤5 lenses (≤25 reports) per helper. Use gid = `<group>-<nn>` (e.g. GA1-03).
If a source report for your lenses is missing or under 200 bytes, list it under `## Missing` at the end.

## GA1 — lenses L01–L05
## GA2 — lenses L06–L09
## GB1 — lenses L10–L13
## GB2 — lenses L14–L16
## GC1 — lenses L17–L20
## GC2 — lenses L21–L24
## GD — lenses L25–L29
## GE — lenses L30–L32
## GF1 — lenses L33–L37
## GF2 — lenses L38–L41
## GF3 — lenses L42–L45
