Read-only, under 600 words. The user has now RULED OUT: any drafter change or extra draft/candidate/tree rows (so the
yield stays ~1.88 emitted/cycle), and any plan that depends on more SSD throughput or a new disk layout (A).

So 2x = 61.7 ms/cycle at today's yield. Today: 65.8 ms demand wait, 41.0 GPU, 10.8 host, 3.5 pickup/signal, 2.3 submit.

1. Is 61.7 ms reachable at all? It means hiding almost all demand wait AND host time behind the 41 ms GPU. Use the
   evidence on prediction/prefetch: specs 05, 09, 11, 35, 36, 38, 46 ("95% ready"), and 14 (idle-turn prefetch). What
   fraction of demanded bytes could be known early enough (one or more layers ahead), with what accuracy, and what does
   over-prefetch cost in bandwidth? Give the best-case cycle with arithmetic.
2. If 2x isn't reachable, what IS the best realistic target under these constraints (e.g. +30%, +50%)? Name the 2-3
   changes that get there, each with its code location, why it's exact, its memory, ms/cycle, and the cheapest offline
   replay that bounds it.
Be blunt.
