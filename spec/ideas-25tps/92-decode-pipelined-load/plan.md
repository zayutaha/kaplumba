# plan
Touchpoints (read first): ExpertStore.cpp addLoad (~4100-4215: rounds loop, hostDeferred round 0, addExpertLoad per
round, ResidentSplitOverlap), Impl::load (~3377: per-round staging, completeStaged, stage(index, roundPlaces...)),
stage() (~2000: waits on reads), roundPlaces (1020), grid/jobs indirect dispatch, routed compute per round
(MoE::addRouted* in runtime/ops/MoE.cpp). Prefill already uses multiple rounds (places/2) — reuse that machinery.
Steps: (1) read and write the exactness argument; (2) flag + decode roundPlaces split; (3) make round 0 submit ALL
rounds' demand reads (not just its own), later rounds only wait; (4) order experts so already-landed ones go first;
(5) tests. Risks: rounds are sized from routable (upper bound) not actual misses — empty rounds must cost ~nothing;
host-step count per block rises (each host step ~tens of µs) — measure pickup/resume in stepTimes.
Mapping: R1→steps 2-4, R2→1, R3/R4/R5→5.
