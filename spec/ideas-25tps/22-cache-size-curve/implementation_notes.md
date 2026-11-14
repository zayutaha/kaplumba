# 22 cache-size-curve implementation notes
- Offline only. No model run, no engine process. Trace: ~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl (reused from spec 17).
- Simulator: spec/ideas-25tps/17-cache-policy-simulator/tools/sim17.rb, invoked with SCOPES=layer ONLY=lru,belady nice -n 19. Slots/layer 93,116,140,163,186,233 (= +0/25/50/75/100/150 %).
- Expert bytes: sim17 BYTES = 51153731584/(48*512) = 2.082 MB per (layer,expert). One slot/layer across 48 layers = 0.0999 GB. Extra GB = (slots-93)*0.0999.
- MB/token = MB/decode_cycle / 2.46 (tokens per cycle, assumed from draft-ft full_run.log, same as spec 17).
- Projection (spec-20-style cycle): cycle_ms = 50 fixed (38 kernels + 12 other) + 50 * (MB_token / 458.3); tg/s = 2.46 / cycle. Baseline at 93 slots gives 100 ms cycle -> 24.6 tok/s, consistent with the measured ~25 tok/s regime.
- Caveats: SSD wait assumed linear in bytes read (no overlap change, no read-size effects); 2.46 tokens/cycle held constant across sizes; cache-size does not change acceptance (verify-gated spec decoding unaffected). These are model numbers, not measurements.
- Results: evidence/curve.tsv (summary), evidence/sweep-*.tsv + .stderr (raw). Sim rows: 1,013,398 scored accesses per run.
- Sabotage: not rerun for this spec; the sim sabotage check from spec 17 (Belady inverted -> 0.03% hit) still covers the Belady path.
