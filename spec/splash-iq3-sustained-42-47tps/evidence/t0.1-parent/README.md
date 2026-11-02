# Parent replay evidence carried into the 42/47 spec

All replay outputs use the paired request-1 trace:
`spec/splash-iq3-expert-prefetch-50tps/evidence/t5a2-paired-128/slot-events.jsonl.gz`.
The scripts and exact reproduction checks are in `../../tools/` and
`../../test/`.

The retained snapshots are the two-tier LRU sweeps, synthetic lookahead rows,
adjacent-ID spatial screen, and exact-ARC-eviction victim-cache replay. They are
offline projections only. In particular, lookahead samples future routes with
chosen coverage/precision, and the L2 replays assume immediate service without
payload-copy or scheduling costs.

Key historical results used while drafting the spec:

- L2 retention replay: 60/3,400 with synthetic 61.5/54.75 candidates gives
  7,014 SSD misses / 14.7294 GB; 60/3,500 gives 6,740 / 14.154 GB; 60/3,584
  gives 6,345 / 13.3245 GB.
- Synthetic 80/70 at 60/3,584 gives 6,164 misses / 12.9444 GB. The 12.8205 GB
  result is the 90/80 row. The 60/3,500 80/70 result is 13.8621 GB.
- Victim-cache replay cuts SSD misses by 22.6%, 45.6%, and 58.9% at 2.15, 4.30,
  and 6.45 GB respectively. It assumes immediate L2 service.
- Adjacent-ID grouping is a negative result: 5/6/8-wide windows amplify reads
  by 4.098x / 4.709x / 5.819x. Learned co-routed grouping is a separate,
  unproven path.

The parent raw run evidence remains under
`spec/splash-iq3-expert-prefetch-50tps/evidence/`:

- `t73af2-prefetch-admission-20261102/`
- `t7.3x2-extent-bandwidth-20261102/`

These files do not establish live L2 retention, 42/47 tok/s, or external-drive
performance. No model is loaded by the replay tools or tests.
