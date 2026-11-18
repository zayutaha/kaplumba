You are a read-only design reviewer. Do NOT edit files, build, or run the model. Read only what you need; keep the
answer under 900 words. Cite file:line and label numbers MEASURED/DERIVED/GUESS.

Goal: DOUBLE exact decode speed (sampled tok/s) of the chat engine on this Mac (M4 Pro, 24 GiB unified memory, 7.7 GB/s
SSD), from 15.2 to ~30 tok/s.

Rules:
- greedy-identical output and the sampling distribution unchanged (speculative decoding must be verify-gated);
- no quantisation change, no expert skipping;
- decode memory not higher than today;
- no new hardware; C++/ObjC++/Metal only.

Model: 48-layer MoE, 512 experts, top-10, ~78 GB of IQ3 weights on SSD, so most expert weights stream from the SSD.

Read first:
- /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/67-decode-2x/discussion/00-fable-decode-answer.md (cycle ledger:
  123 ms/cycle, 1.88 tokens/cycle, 66 ms demand-read wait, 41 ms GPU, 11 ms host, 95 MB read per emitted token);
- spec/ideas-25tps/SESSION-2026-11-15-insights.md and spec/ideas-25tps/README.md for the dead ends.
Engine: /Users/zayaantaha/.kaplumba/dev/wt-64a/runtime (ExpertStore.cpp, SsdReaders.cpp, DFlashDraft.cpp,
QwenTarget.cpp).

The arithmetic says 2x needs BOTH more tokens per cycle (e.g. ~3 emitted) AND fewer exposed read ms. Small 1 ms tweaks
won't do it. Give me your 3 strongest structural ideas that could plausibly reach 2x together. For each:
- mechanism and code location;
- why it's exact;
- memory;
- tokens/cycle and ms/cycle effect, with arithmetic;
- what past spec it differs from;
- the single cheapest experiment that would kill it.
Then name the one combination you'd bet on, and your honest probability of reaching 2x.
