Thanks. Read-only again, under 700 words. Pushback:

- Idea 3's ceiling is the 16.7 ms MoE GPU bucket, so it can't hide 20 ms. Treat it as ≤8 ms unless you show otherwise.
- At 5%, the plan isn't strong enough. I want the levers with the BIGGEST ceilings, judged on their ceilings first.
  Please evaluate these four against the code and the evidence (cite the spec folders), and add any I've missed:
  A. **Bigger reads.** Demand reads are ~704 KB pieces at ~4.5 GB/s; 4 MiB reads reach 7.7 GB/s (spec 64 x1). A
     co-activation disk layout: a second packed file ordering experts so the experts one token typically needs are
     contiguous, giving fewer, larger reads. Disk space is OK (68 GB free). See spec 08-hot-core-layout and
     31-direct-arena-reads for what was tried. What's the ceiling in ms/cycle, given the route traces?
  B. **A better drafter** (a fine-tune of the same-size drafter is approved by the user, if ≥+30% tok/s). What
     acceptance length is realistic? Use spec 43/44 and the 1.88 tokens/cycle today.
  C. **Tree/multi-candidate verification,** where the routes' union shares reads across rows. Does a byte-per-token
     curve vs verify width exist in the evidence (30-verify-rows-sweep)?
  D. **More cache from the same memory** (34-memory-split, 24-memory-overhead-audit, 47-cache-99-bound): is there a
     measured hit-rate vs cache-size curve (22-cache-size-curve), and how many MB could move to the expert cache?
- For each: the ceiling (ms/cycle or tokens/cycle) with arithmetic from MEASURED numbers, what killed it before (if
  anything), and the cheapest offline replay that bounds it.
- Then give the combination with the highest probability of reaching 30 tok/s, and the probability.
