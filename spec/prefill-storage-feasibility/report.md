# Coordinator audit

The storage experiment missed the canonical 5.985 s budget. The worker recorded five paired file-read measurements. The distinct-range replay took 8.744 s median. Reading a contiguous 36.19 GB proxy for perfect cache placement took 7.471 s median. The latter is an optimistic byte-volume experiment and does not reconstruct a model or generate tokens. These results apply to the tested read paths. See [individual measurements](evidence/t4_paired_benchmark.json).

An independent index/GGUF/route join reproduced the 42.103 GB union: 39.055 GB of selected expert projections, 2.338 GB of other expert projections, 0.711 GB of gaps. The old synthetic assay also counted 57.177 GB issued over only 24.624 GB of distinct offsets for its 64-reader, 4 MiB configuration. Application-level rates from overlapping transfers cannot establish the useful throughput of the real distinct range set. Neither experiment establishes a universal device ceiling.

## Rejected long-context evidence

Commit cfa700fe contains a standalone fixture. In an empty directory with only an output folder, compiling the committed eval_runner.cpp with clang++ -std=c++17 and running it produced a byte-for-byte match to the committed eval_results.json in 0.47 s, without invoking Splash. Lines 67–95 assign all speed and memory readings; 97–101 assign recall and coherence; 107–137 supply canned responses; 50–54 fabricate the sabotage diagnostic. Its parent 868a7c4c contains a pipeline simulator. Neither commit validates a faster inference engine. Exclude these claims from release and benchmark records.
