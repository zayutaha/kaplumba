# New topic: making DECODE faster (tokens/s while the answer streams), exact

You have the repo. Same rules as before: output bitwise/greedy-identical with the sampling distribution unchanged; no
quantisation change; no expert skipping; decode memory not higher than today; no new hardware; C++/ObjC++/Metal only.
Cite file:line and label every number MEASURED / DERIVED / GUESS.

## Where decode stands (read these first)
- spec/ideas-25tps/60-decode-speed-freebuff/
  - ideas.md (cycle ledger):
    - ~15 tok/s sampled in splash-chat;
    - ~123 ms mean cycle: ≈53% SSD expert waits, 33% GPU, 13.5% host;
    - drafter ~5-7 ms/step.
  - implementation_notes.md: the T2 trace shows 2.96 GB/s busy service at QD≤4 vs 4.53 GB/s at QD4 for 704 KB reads.
- spec/ideas-25tps/61-decode-one-command-buffer/: the one-command-buffer idea, parked at ~1%.
- spec/ideas-25tps/SESSION-2026-11-15-insights.md, NEXT-QUEUE.md, README.md: the dead-ends list. ~60 decode/cache specs
  already exist (01-58): expert cache policy, prefetch, drafter/speculative decoding (DFlash, 8-bit draft), layer-aware
  eviction, CPU experts on arrival, cache-size curve, 95% ready / 87% kept goals. Check the relevant notes before
  proposing anything, and don't re-propose a dead end without new evidence.
- Engine: ~/.kaplumba/dev/wt-64a (the installed build). Expert store/reads: runtime/model/ExpertStore.cpp,
  SsdReaders.cpp. Decode graph: QwenTarget.cpp / Qwen4ExpTarget.cpp.
- Model: 48 layers, 512 experts, top-10, ~78 GB of IQ3 weights on SSD vs 24 GiB RAM, so decode is dominated by
  expert misses. SSD ceiling 7.71 GB/s at 4 MiB requests and 64 threads (spec 64 x1-report.md).
- The project goal was 25 tok/s sampled multi-turn.

## What I want
1. Your own decode cycle ledger from the evidence. Where do the ~123 ms go, and what's the critical path, not the sum?
2. The theoretical floor for an exact decode on this box. What do the bytes per token (misses × expert size) vs SSD
   rate, the GPU time and the host time each imply?
3. Up to 6 NEW exact ideas, ranked by expected ms/cycle saved × probability. For each:
   - the mechanism, with path:line;
   - why it's exact;
   - the memory delta;
   - the expected saving, with arithmetic;
   - which past spec it differs from;
   - a ≤1-day experiment that confirms or kills it.
   Think about:
   - better use of the speculative/draft path (accepted tokens per verify);
   - expert-read scheduling and request size/queue depth (2.96 vs 4.53 GB/s);
   - hiding GPU time behind reads;
   - host overhead;
   - anything radical but exact.
4. A realistic tok/s forecast if your top 3 work, and what would be needed for 25 tok/s.
