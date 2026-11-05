# Plan
Single file `bench/ssd_ceiling.c` (modes: dump, run, sanity, summarize).
- GGUF v3 parse (KVs skipped, tensor infos read; sizes from a type table, offset-diff fallback). Experts: per tensor `nbytes/512` per expert; layers mix IQ3_XXS/IQ2_S/IQ4_NL-ish types, so per-expert range sizes vary (about 0.46-0.92 MB per range).
- Executor: N pthreads on one mutex/condvar queue; plans are lists of (off,len) with optional barrier group size; a main thread stops the run when >= min secs and >= min GB; per-op latency recorded from the worker around the pread loop.
- Cache defeat: `mincore` on a PROT_READ mmap of the shard; any candidate with a resident 16 KiB page is resampled. F_NOCACHE alone does NOT bypass already-cached pages (verified in sanity).
- Order: rep -> {F_NOCACHE on configs, then off configs} so cached pollution from the off runs is filtered by mincore.
Requirement -> task: R1,R2,R3,R5 -> T1; R7 -> T2; R4,R6 -> T3; R8 -> T4.
Risks: SSD thermal/SLC variance (3 interleaved reps); other system I/O (check processes, record sysinfo).
