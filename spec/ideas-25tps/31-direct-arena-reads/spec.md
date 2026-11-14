# 31 Direct-to-arena expert reads + GPU-side read completion (from MoEShift)
## Goal
Spec 29: per 123 ms cycle, host expert work (excl. read wait) 10.8 ms, GPU idle on host 3.5 ms, plus a GPU copy/repack kernel per loaded expert (staging -> arena). MoEShift (same model, same Mac) preadv's straight into the Metal buffer slot and gates GPU work with MTLSharedEvent waits. Measure what our staging+copy path costs, then (if >=4 ms/cycle) implement the direct path flag-gated.
## Restrictions
Bit-exact output; memory must not increase (staging may shrink); no quant change; flag default off; one model process at a time.
## Requirements
R1 Audit: why staging exists (IQ3_S repack? alignment? F_NOCACHE alignment?), citing ExpertStore.cpp:412-430, SlotFile.cpp:470, MoE addExpertLoad vs moeshift llama-moe-slot.cpp:1486-1549 (/var/folders/tp/wz3877_s1z756p1kcsz3_d4h0000gn/T/opencode/moeshift).
R2 Measure per cycle: copy-kernel GPU ms, host staging handling ms (spec 29 stamps, agent/rc29).
R3 If repack is a pure memcpy/layout identity achievable on disk, implement direct preadv into arena (SPLASH_DIRECT_ARENA=1); if repack is real, evaluate a one-time on-disk repacked expert file (same bytes/quant, layout only) — report size and do not write >1 GB without coordinator approval.
R4 Greedy token identity; ABAB x3 sampled tg/s vs production.
## Acceptance
Gain >= +4% median ABAB, or written kill with measured copy cost.
## Open questions
none
