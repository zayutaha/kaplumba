Concrete job in spec/deep-search: T3, part A (the deep mode itself, WITHOUT the plan-confirmation flow, which is part B later). Read WORKER-RULES.md and spec/deep-search/spec.md R3, R5, R6. Start editing immediately; no report until the steps are done.

File: spec/deep-search/work/server/studio.html (the wide rename from T2 is already in; keep it and its test passing).

Step 1: separate deep state. In generate(), alongside busy.wide add busy.deep with its own counters { find_urls, read_page } and a deadline (Date.now() + 10 min) set when deep starts. Deep budgets: 40 find_urls, 60 read_page, 10 minutes. A deep turn may run up to 80 rounds (wide keeps MAX_ROUNDS 14). When any deep budget is used up, reuse the existing researchDone path so the model is told to answer with what it has. The `tools` group stays blocked in deep (toolOff), as in wide. find_urls during deep keeps the wide fan-out per call (wideFindUrls) but is labelled "Deep search N×"/"Deep searching" (searchMode "deep2" or a version field; old "deep" parts must still render as wide; document the choice in implementation_notes.md).

Step 2: entry. (a) Settings key `deepSearch` (persisted like `search`) with a "Deep search" pill next to the Search pill; when on, the next send runs as a deep turn from round 0. (b) Without the pill, a model call of find_urls with mode "deep" switches the turn into deep (where today mode "deep" is an alias for wide: change that alias so "deep" now means the new deep mode, but saved history still renders as wide).

Step 3: skill. Create spec/deep-search/work/server/skills/deep-research/SKILL.md (a short placeholder headed "# Deep research", marked "UNTUNED placeholder" in a comment line). For every deep turn, fetch it once via GET /studio/skills/deep-research and add its content to that turn's system note (the per-turn note pushed before the user message), so the model always has it. Remaining budget (searches/reads/minutes left) is appended to the tool results of find_urls/read_page during deep.

Step 4: Answer now in deep must end research and produce the answer (check syncAnswerNow / the existing answer-now path works when busy.deep).

Step 5: tests in spec/deep-search/tests/test_deep_mode.mjs (node; extract functions as test_rename.mjs does, stub what you must): deep budgets end research at 40/60/deadline; mode "deep" call enters deep, mode "wide" stays wide; the deepSearch setting forces deep; toolOff blocks the tools group in deep; skill content lands in the deep turn note. Also keep test_rename.mjs passing (update it if "deep" semantics changed, keeping the old-chat-renders-as-wide checks). Sabotage-check each new assertion group once, record failure messages in implementation_notes.md.

Step 6: tick progress for T3 (part A) in tasks.md, notes, rewrite worker_report.md.
