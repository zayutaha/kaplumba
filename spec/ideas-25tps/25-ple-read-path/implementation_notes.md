# implementation_notes.md (25-ple-read-path)

- Engine source is C++/ObjC under `runtime/` and `dev/`, not Rust. Grep for "ple" misses the table name `per_layer_token_embd`; use that as well.
- The spec-20 run used `--ple-memory 25165824` (24 MiB) and `--expert-memory 9200M`
  (`dev/gap20-harness/splash_gap20.py:63`). Its log reports `Table per_layer_token_embd.weight streams from its file: 27465 MiB ...; row cache of 63608 rows in 23 MiB` (`server-cycle-trace.log`, 05:19:27).
- The `RD block=... read_ms=... stage_pre_ms=...` records (`ExpertStore.cpp:1899`) are expert reads only. Mean read_ms 0.80 over 29193 records. No PLE-tagged timing exists in the spec-20 trace.
- Cache row cost: `cacheBytesFor` gives row bytes + 12 B per row + buckets (`SparseRowStore.cpp:125-131`). 63608 rows in 23 MiB is about 380 B per row, larger than 90 B + 12 B. The allocation accounting is not reconciled here; flagged as unexplained.
- Spec-20 trace does not log hit rate; `/status` `streamed_table` does (DEVELOPMENT.md:~1517).
