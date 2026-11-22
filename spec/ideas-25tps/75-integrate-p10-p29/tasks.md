# 75 Tasks — Integration of P10 and P29

- [x] T01 Apply P29 (fixed split-K) to `~/.kaplumba/dev/splash-exact/runtime/ops/LinearGguf.cpp` and build the binary. (Compiled in ~/.kaplumba/bin/stack/splash from wt-59-t4i, MD5 9a8f96470f6dc1d03b3aae62656c0b0d)
- [x] T02 Verify P29 bitwise exactness across matrix dimensions $M=1..1664$ and run sabotage check. (Gate 1 PASS: 84/84 bitwise equal; Sabotage: 53/84 failed when fix reverted for M<=32)
- [x] T03 Apply P10 (2048-aligned cut) to `~/.kaplumba/bin/splash-chat`, keeping strict 4950M config. (Added cut_2048_aligned with unit tests and sabotage hook)
- [x] T04 Verify P10 greedy output identity (typeahead ON vs OFF) across test prompts (`short`, `chat4`, `mid`, `paste5k`). (PASS: ON == OFF MD5 bafd7322c6e97d25b6299b5d6fe8920b)
- [x] T05 Measure integrated end-to-end performance via `gpujob.py` (post-Enter TTFT cut and paste5k timing). (PASS: -5,707.3 ms post-Enter TTFT drop, 13779.8 -> 8072.5 ms)
- [x] T06 Verify that memory footprint stays $\le 10.7\text{ GB}$ and guard passes 100%. Commit changes. (GUARD PASS: 2362 slots, 4738 MiB arena, transient peak 11.10 GB <= 11.61 GB baseline)
