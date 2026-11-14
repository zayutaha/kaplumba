# plan
Reuse spec/ideas-25tps/17-cache-policy-simulator/tools/sim17.rb and the same routes.jsonl. Sweep slots per layer: today 93, and +25%, +50%, +75%, +100%, +150% (compute GB per step from expert bytes). Report LRU hit rate and MB/token for each; convert to projected tg/s with the per-cycle model from spec 20 (SSD wait 50 ms scales with MB/token; kernels 38 ms fixed; other 12 ms).
