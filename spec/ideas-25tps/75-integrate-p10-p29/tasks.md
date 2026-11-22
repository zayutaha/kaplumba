# 75 Tasks — Integration of P10 and P29

- [ ] T01 Apply P29 (fixed split-K) to `~/.kaplumba/dev/splash-exact/runtime/ops/LinearGguf.cpp` and build the binary.
- [ ] T02 Verify P29 bitwise exactness across matrix dimensions $M=1..1664$ and run sabotage check.
- [ ] T03 Apply P10 (2048-aligned cut) to `~/.kaplumba/bin/splash-chat`, keeping strict 4950M config.
- [ ] T04 Verify P10 greedy output identity (typeahead ON vs OFF) across test prompts (`short`, `chat4`, `mid`, `paste5k`).
- [ ] T05 Measure integrated end-to-end performance via `gpujob.py` (post-Enter TTFT cut and paste5k timing).
- [ ] T06 Verify that memory footprint stays $\le 10.7\text{ GB}$ and guard passes 100%. Commit changes.
