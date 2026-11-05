# Implementation notes

Append as work proceeds. Facts, numbers, paths, dead ends.

## 2026-11-05 — registry created

Draft state: `spec.md`, `plan.md`, `tasks.md`, `ideas.md` (74 ideas across 8
families), `theories.md` (5 verified). No model was loaded. No Splash code was
changed for this spec; T8a's cold-score implementation lives in the read-ahead
spec and its own worktree.

### Interview status

`AGENTS.md` §2 requires an interview before a spec. The user's instruction was
"write a completely new spec that explores all the ideas you can think of", i.e.
maximal breadth was the answer to the scope question. The questions that remain
are written as §Open questions in `spec.md` (primary metric, training budget,
arena-growth approval, DFlash scope, quality levers, model-load ownership) with
the assumption used for each. **They are not silently resolved**: each one flips
the ranking if answered differently, and none has been confirmed.

### Data provenance — two different datasets, do not mix them

| Source | Predictor | Corpus | Headline |
|---|---|---|---|
| `miss-join-results.json` / `miss-state-results.json` | route-context-history (r16) | 109,680 decode groups, 327,984 rows | incremental precision ≤ 40%, strict capture 2.2–27.4% |
| `current-target-score-capture-20261104/cold-score-v1/` | cold-score SCM1 epoch 13 | its own capture | 24.34% strict-miss byte recall, 64.60% precision (T8a) |

Both are real; they are not the same model or the same workload. H1/H5 use the
first; the cold-score figure appears only as a second data point. Any future
summary must keep the labels.

### Verified arithmetic (recompute these; do not trust the prose)

Run from the Kaplumba root. Byte counters are decimal (1e9) units.

```bash
awk 'BEGIN{
  cb[1]=595686886400;  mb[1]=190707916800;
  cb[2]=1154802124800; mb[2]=359428147200;
  cb[4]=2222887552000; mb[4]=645055667200;
  cb[10]=5172931763200; mb[10]=1200887219200;
  cb[20]=9605871283200; mb[20]=1631080192000;
  split("1 2 4 10 20",K," ");
  for(i=1;i<=5;i++){k=K[i];
    printf "k=%s added=%.1fGB precision=%.3f\n",k,(cb[k]-mb[k])/1e9,mb[k]/cb[k];}
}'
```

Results (H1): added bytes 405.0 / 795.4 / 1,577.8 / 3,972.0 / 7,974.8 GB for
k = 1 / 2 / 4 / 10 / 20; precision 0.320 / 0.311 / 0.290 / 0.232 / 0.170;
marginal efficiency 0.432 / 0.365 / 0.232 / 0.107.

```bash
awk 'BEGIN{
  dem=30.2; orc=dem*(1-0.854)/(1-0.700);
  printf "oracle=%.2fGB budget2.16=%.2fGB budget4.8=%.2fGB deficit=%.2fx\n",
    orc,3.048*2.16,3.048*4.8,orc/(3.048*2.16);
  printf "compute=%.2f read=%.2f measured=9.53\n",1000/108.3,128/(28.208/2.16);
}'
```

Results (H2–H4): oracle 14.70 GB; budgets 6.58 GB at 2.16 GB/s and 14.63 GB at
4.8 GB/s; deficit 2.23x at the measured rate and 1.005x at the assumed rate;
compute ceiling 9.23 tok/s; effective-read ceiling 9.80 tok/s; measured 9.53.

H5 numbers come directly from `miss-state-results.json`
(`resident_filter_removed`, `incremental_precision`,
`incremental_strict_capture`); no transformation was applied.

### Decisions taken

- **Registry, not implementation.** Each surviving idea gets its own spec
  folder before code changes, per `AGENTS.md` §3. `ideas.md` decides order only.
- **Theories precede the catalogue.** H1/H5 change what a "good" predictor is;
  writing the ranking first would have ranked recall, which is the metric that
  H5 shows is inflated.
- **No 42 tok/s claim anywhere.** H2/H3 show the target was an oracle-plus-rate
  coincidence; a cache-only programme cannot claim it.
- **M1 before everything.** If exposed read wait is near zero, S/R ideas are
  worth only their byte savings (H1 makes that zero for prediction) and the
  programme should go straight to capacity + verify width.

### Dead ends recorded before spending time

- Prediction cannot reduce bytes (H1). Any future note claiming otherwise must
  show `matched > wasted`, which the committed evidence contradicts at every k.
- Candidate count above ~4 is counterproductive on bytes: marginal efficiency
  falls below 0.25 and precision below 0.30.
- Raw recall/precision is not a cache metric (H5). Evaluations must be
  incremental.

### Environment facts

- Live arm needs the engine lock; exit 75 means busy. Never run two model
  processes (`AGENTS.md` §10).
- Splash worktrees in use: `/private/tmp/splash-t8a-coldscore` (T8a, branch
  `agent/t8a-cold-score`, commits `a79d9a7`, `287f3b4`). This spec's work must
  use a new worktree and a new build directory.
- Do not edit `spec/splash-shared-expert-cache-efficiency/evidence/**`; copy
  tools out before modifying them.
