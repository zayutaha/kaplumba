# Implementation notes — spec 80
- 2026-11-22 created; user picked the smaller pilot. Disk 24 GB free.
- Smoke: 817 records (726 decode, 91 prefill), 20.2 MB → ~29 KB/decode token → 300k ≈ 8.7 GB. Free 17.8 GiB; abort <8 GB. Collector uses --expert-memory 9200M, like the 200k run (data collection, not a benchmark).
- Prompts are templated/synthetic (make_prompts80.py); held-out = 60 real prompts from the 200k spec.
