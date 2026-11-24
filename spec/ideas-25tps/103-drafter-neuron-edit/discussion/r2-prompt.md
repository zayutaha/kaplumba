Selector edit result (your plan, on existing 3.1k cycles): train ledger 10.59->10.73, held-out 10.14->10.13. The random-rows control was the same, so it is overfit. Full retrain is forbidden; 1M-token data would cost ~26 h.

New question: step back from the drafter. Propose 3 NEW ideas (not on the killed list) to go from 14.1 to 20 tok/s.
Rules: exact output; no RAM increase; software only on this M4 Pro (24 GB, 273 GB/s, SSD ~5-6 GB/s).

MEASURED cycle anatomy (one draft+verify cycle, ~190 ms):
- Expert lookups: 40% hit the locked 4.3 GB arena, 30% the OS page cache (31 ms wait), 30% the SSD (148 ms wait = 82% of all waiting).
- Prefetch is 87% useful. The OS page cache holds 4.6-4.8 GB of experts; free RAM is ~0.1 GB.
- Lookahead (router_{L+1} on h_L) recall: 66.6% @top10, 79.5% @top16. The limit is SSD bytes, not prediction.
- Each verify row costs ~196 MB of expert reads.

KILLED (live measured):
- learned eviction -13%;
- page-cache admission control -21..-31%;
- smaller arena 3.5 GB -4%;
- "fast lane" -13%;
- more SSD readers: worse;
- elastic extra cache tier -24%;
- trained expert predictor: no gain;
- drafter steering / neuron edits: 0.
Already ON: mlock arena, lookahead prefetch, penalty window, 8-bit drafter.

For each idea give:
- the mechanism;
- why it cuts SSD bytes per accepted token or overlaps them better;
- a cheap <=15 min test with a go/kill number;
- your expected gain.
<=500 words.
