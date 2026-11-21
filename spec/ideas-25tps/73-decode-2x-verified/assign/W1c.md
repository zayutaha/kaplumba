# W1c — global merge of the 11 W1b group tables into one IDEAS list (read mode, ONE helper)

Inputs: `work/w1b/w1b-*.md` (11 files: GA1 GA2 GB1 GB2 GC1 GC2 GD GE GF1 GF2 GF3), FACTS.md (read §Frame and §P0
first: P0 is a NEW live measurement that supersedes the guesses some W1 reports made about the 10.7 GB SSD ledger).

Rules:
- Merge Kept ideas with the same mechanism across groups (e.g. "cut unused prefetch" appears in GB1, GC1 and GC2).
  Keep every source gid. Do not invent ideas and do not change anyone's arithmetic. You MAY add one column,
  `P0 note`: one line on whether FACTS §P0 strengthens, weakens or does not touch the idea, with the number.
- Give each merged idea an id `I01…` and a family tag:
  - R: SSD rate while busy;
  - H: fill SSD idle / hide fixed work;
  - F: page-cache share;
  - X: fewer bytes per token;
  - T: more tokens per cycle;
  - E: enabler/measurement;
  - G: guard rule (no gain claim).
- Put families E and G in a separate short table at the end; they do not go to kill tests.
- Carry over the Dropped tables in one combined table (title, reason, sources).
- Rank the gain ideas within each family by the stated tok/s or ms/cycle, largest first.

Output `work/w1c/IDEAS.md`:
```
## Gain ideas
| id | family | title | mechanism (≤3 lines) | claimed gain (as stated + label) | memory delta | exactness (1 line) | P0 note | sources (gids) |
## Enablers and guard rules
| id | family | title | what it decides or forbids | sources |
## Dropped (combined)
| title | reason | sources |
```
Then reply `DONE w1c`.
