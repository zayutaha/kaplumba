| phase (ms)               |   warm40 |  warm200 | pause200 |
| ------------------------ | -------- | -------- | -------- |
| read+JSON parse          | 0.1 | 0.1 | 1.1 |
| chat template            | 0.3 | 0.3 | 2.1 |
| tokenize                 | 0.9 | 1.5 | 11.5 |
| images (0: none)         | 0.0 | 0.0 | 0.0 |
| prepare, other           | 0.3 | 0.2 | 2.3 |
| cache lookup+admit+queue | 0.3 | 0.4 | 5.2 |
| prefill (new tokens)     | 2991.2 | 5048.4 | 5063.4 |
| first sample+drafter     | 0.0 | 0.0 | 0.0 |
| SSE flush                | 0.1 | 0.2 | 0.6 |
| sum of phases            | 2993.2 | 5051.1 | 5086.2 |
| trace total              | 2993.2 | 5051.1 | 5086.2 |
| measured TTFT            | 2994.1 | 5052.2 | 5105.4 |
warm40: phase sum vs measured TTFT = 0.03%
warm200: phase sum vs measured TTFT = 0.02%
pause200: phase sum vs measured TTFT = 0.38%
phases sum to measured TTFT within 5%: True

engine prefill split (sum over the request's prefill command passes):
| prefill command          |   warm40 |  warm200 | pause200 |
| ------------------------ | -------- | -------- | -------- |
| wall                     | 2946.6 | 4998.3 | 4970.9 |
| gpu                      | 2943.6 | 4995.1 | 4946.4 |
| expert read (SSD)        | 1666.3 | 3050.2 | 2976.8 |
| spilled KV read          | 0.0 | 0.0 | 0.0 |
| host outside GPU         | 2.9 | 3.3 | 24.5 |
| passes                   | 6 | 7 | 7 |
| rows padded              | 312 | 1463 | 1449 |
warm40    new tokens 52, traced total 2993.2 ms, harness TTFT 2994.1 ms
warm200   new tokens 209, traced total 5051.1 ms, harness TTFT 5052.2 ms
pause200  new tokens 207, traced total 5086.2 ms, harness TTFT 5105.4 ms
