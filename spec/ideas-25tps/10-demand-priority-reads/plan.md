# plan
Measure demand-read latency with speculative/lookahead reads disabled vs enabled (one run each, same prompt). If latency rises with speculation on, split into two queues: demand reads bypass to the front (or a dedicated reader thread); lookahead/speculative reads are cancellable when the step passes their layer. Flag-gated; ABAB.
