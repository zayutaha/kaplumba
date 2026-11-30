# Tasks

- [x] T1 (a23436be) Spec folder (spec, plan, tasks, notes). Test: review.
- [x] T2 New cases + `check_visual_routing.py` + self-test with sabotaged receipts; `run_ab.py` driver. Test: `python3 -m unittest test_check_visual_routing`.
- [x] T3 Rewrite `GUIDANCE["display"]` and render_component description head; mirror reference txt files. Test: offline unit tests, `GET /studio/tools` on candidate gateway.
- [x] T4 Restore skill details (charts, structured-guides, diagrams, svg-drawing, code-tools). Test: `read_skill` via candidate gateway; component tests.
- [ ] T5 A/B baseline vs candidate, low and high effort, old + new cases; iterate T3/T4 on failures. Test: both checkers on receipts.
- [ ] T6 Deploy with backup, restart gateway, verify live guidance/skills, offline tests.
