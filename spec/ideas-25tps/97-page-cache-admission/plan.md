# plan
Find the expert read path (ExpertStore.cpp pread of stored->file->descriptor(); read-ahead readers; warmCandidate F_RDADVISE ~2647). Add a nocache twin fd on the weight-file object (WeightSource.cpp opens files ~76-91). Decayed counts per block in ExpertStore Impl updated in route(). Choose fd per read. Tasks T1 counters, T2 twin fd + choice, T3 tests+sabotage, T4 build.
