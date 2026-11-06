# memtrim test: cand-mem 19cfcdf, SPLASH_VERIFY_ROWS=fixed2, 1024 tok, sampled
run | tok/s | TTFT | hash | device current B | device peak B
mem_new | 13.69 | 12.3 s | 96b1babdabe7 | 14,797,717,504 | 15,313,240,064
mem_legacy | 13.75 | 12.5 s | 96b1babdabe7 | 15,001,485,312 | 15,517,007,872
mem_ch2 | 13.70 | 12.3 s | 96b1babdabe7 | 14,797,717,504 | 15,289,155,584
mem_ch1 | 13.51 | 12.1 s | 96b1babdabe7 | 14,797,717,504 | 15,161,311,232
Exactness: mem_new = mem_legacy (hash-equal); mem_ch2 and mem_ch1 are hash-equal to mem_new.
Memory: mem_new current is 203.8 MB below legacy (decode 15,001,485,312 -> 14,797,717,504); peak 204 MB below legacy.
Chunking: ch2 and ch1 lower peak by 28 MB and 356 MB vs mem_new, so chunking engaged. shared_prefill_bytes absent from status JSON.
Speed: all four within 13.5-13.75 tok/s, spread 0.24 tok/s, within noise.
Run logs: ~/.kaplumba/scratch/bogus0/mem_{new,legacy,ch2,ch1}/
