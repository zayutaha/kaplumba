Finish T3 part A in spec/deep-search (read WORKER-RULES.md; worker_report.md lists what is missing). Start editing immediately. Exactly three gaps, in spec/deep-search/work/server/studio.html:

1. Skill injection for model-chosen deep: when a turn switches into deep because the model called find_urls with mode "deep" (not via the toggle), fetch GET /studio/skills/deep-research (cache per page load) and make sure its content is in the context of every following round of that turn (append it to the next round's system/turn note or tool result once). Toggle-started deep turns already get it; verify they do.
2. Remaining budget: during deep, append one line to every find_urls and read_page tool result: "Deep search budget left: N searches, M page reads, K min." (K rounded down; computed from busy.deep counters and deadline).
3. Tests + sabotage: extend spec/deep-search/tests/test_deep_mode.mjs to assert 1 and 2 and the earlier budget exits (40/60/deadline) and toggle forcing. For EACH assertion group: break the code, run, see it fail, restore. Record each failure message in implementation_notes.md.

Then update tasks.md (tick T3 part A), notes, worker_report.md. All of test_deep_mode.mjs, test_rename.mjs, test_test_mode.py must pass.
