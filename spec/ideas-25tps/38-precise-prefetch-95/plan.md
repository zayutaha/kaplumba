# plan
- Code: ~/.kaplumba/dev/wt-stack runtime/model/{ExpertStore.cpp, ExpertLookahead.hpp, ExpertPredictor.cpp, ColdScorePredictor.*,
  TokenExpertTable.hpp, SlotRecycler.cpp, SsdReaders.*}. Trace: SsdTrace.hpp on agent/ssd-fill 7255791 (+ agent/latetrace if landed).
- Harness: spec/ideas-25tps/34-memory-split/bench (footprint in bytes, prod env incl. SLOTS_BY_LAYER=optimal, KEEP_LANE, etc.).
- Offline tools (Ruby/JS, outside repo): ~/.kaplumba/scratch/r38. Reuse r37/sim37.rb, r35/lead.py ideas.
- agy r42 turn5 predictor ideas: ~/.kaplumba/scratch/research/agy/r42/turn5*.md (coordinator will add verdicts to notes).
