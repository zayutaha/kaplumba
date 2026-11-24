# plan
Part A first (worker 1): find long-lived allocations (runtime/metal backend allocateBuffer, weights load, ExpertStore arena / SlotFile, drafter), add a registry of host-addressable regions + lock pass after load. Part B second (worker 2) after A is measured: ExpertStore eviction hook -> elastic tier blit; miss path lookup before file read.
