# tasks — splash-overlap-expert-wait
## Phase A (Haiku research)
- [x] A1 dependency map with file:line (R1) → implementation_notes.md "A1" (research/report.md not written: research agents return findings as text; see notes)
- [x] A2 headroom numbers from existing evidence, tg/s upper bound (R2) → implementation_notes.md "A2"
- [x] A3 ranked designs + go/kill (R3) → implementation_notes.md "A3". Verdict: KILL as scoped (GPU-side bound 2.7-4.2% tg/s est.); conditional reopen only for D1 (pre-read host planning), needs 6.2 ms/cycle movable. Commit: `git log -1 --oneline` on the A1-A3 commit.
## Phase B (Sonnet, after A and after splash-gpu-step-diet finishes)
- [ ] B1 worktree ~/.kaplumba/dev/wt-overlap (agent/overlap) on latest agent/stack, builds clean
- [ ] B2 implement top design behind env flag
- [ ] B3 greedy identity 2 prompts x 256 tok + sabotage check
- [ ] B4 ABAB >=3 pairs, medians + ranges, phys_footprint_peak
- [ ] B5 keep (default-on + deploy with backup) or kill with numbers
