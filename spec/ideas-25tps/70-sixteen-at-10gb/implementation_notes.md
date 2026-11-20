# 70 implementation notes
- 2026-11-20 spec written. Baseline: splash-chat 10 GB config, 12.19 tok/s @ 10.7 GB (69/t9/tenGB).
- Engine source: ~/.kaplumba/dev/wt-stack @ dfcca31. No tree/multi-candidate verify exists today
  (kSampledMaxRows=4 in VerifyBudget.hpp:77).
- SSD facts: decode avg 4.4 GB/s @ 452 MB/token (69 notes); microbench 2.2 MB random 5.56 GB/s (8 thr) /
  6.94 GB/s (16 thr) (49 notes:61). Reader count alone was flat in 69.
