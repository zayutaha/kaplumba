Read-only, under 500 words. Your arithmetic says the only route to 2x is fewer SSD bytes per token: ≤149 useful
MB/token vs ~177 today, and much lower for real margin. Without drafts, layouts or quantisation changes, the only lever
for bytes is the cache's REPLACEMENT POLICY at the SAME size.
1. What is the Belady/oracle-optimal hit rate at today's slot count, vs today's live policy (LRU ~75%? layer-aware
   eviction?)? Check specs 07-layer-aware-eviction, 17-cache-policy-simulator, 22-cache-size-curve, 28-per-layer-slots,
   37-cache-hit-rate, 47-cache-99-bound. Convert the gap into MB/token and ms/cycle.
2. Which realisable (non-oracle) policies were tried, and how close did they get? Is there a learnable signal (routing
   frequency, per-layer reuse distance, the token-table predictor) that could close, say, half the oracle gap? Name the
   cheapest offline replay for it.
3. Final answer: under ALL the constraints, the maximum exact decode speed-up you'd defend, and the single spec you'd
   write.
