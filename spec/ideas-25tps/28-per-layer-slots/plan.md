# Plan
sim28.rb: per-layer independent LRU sims at many sizes in one pass (stack-distance histogram per layer gives all sizes at once). Allocate greedily. Evaluate split.
R1->T1, R2->T2, R3->T1, R4->T3, R5->T4.
