# plan — spec 104
- Worktree: ~/.kaplumba/dev/wt-98-split. It already has spec 98's flag-gated L2 split instrumentation (ExpertStore.cpp,
  WeightSource.*) and build-98. Its base is agent/93-pen 40bd760; the deployed s101 adds only SPLASH_MLOCK. Pass
  SPLASH_MLOCK=1 in the arm env so the config matches.
- Add per-read timestamps (start/end ns, bytes, class ssd|pagecache, demand|prefetch, layer, cycle id) to a
  flag-gated binary/jsonl trace. Add cycle boundaries (wall start/end, emitted tokens) and the time each layer's expert ids
  become known.
- Run: python3 spec/ideas-25tps/bench_common/gpujob.py <name> --timeout 1200 -- python3 -u
  spec/ideas-25tps/69-ten-gb-no-loss/bench/run69q93.py OUT 1 --scen tg4 --bin <build>/splash
  "BASE:EXPM=4540M;SPLASH_MLOCK=1;<trace flag>=..." with Q_TURNS=3 Q_TOKENS=400 (run69q93 records per-chunk stamps).
  Run `iostat -d -w 1 disk0` alongside.
- Do the analysis in a script under out104/; gap classification uses the "ids known" timestamps vs read issue times.
- Risk: the trace overhead distorts timing. Compare tok/s with the flag on vs off (one run each) and report it.
