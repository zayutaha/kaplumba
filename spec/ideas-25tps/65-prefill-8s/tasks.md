# Tasks
- [ ] S1a expert-kernel microbench variant (agy, wt-64b)
- [ ] S1a2 Fable "quad" design (implementation_notes "Fable follow-up 5"): descriptor census (singles/pairs/eligible
  quads, time-weighted) + down-only quad kernel benchmark replaying real lists, bitwise vs m32l. Run after S1a.
- [ ] S1b integrate behind flag
- [ ] S2 whole CPU jobs
- [ ] S3 slot copy / conversions
- [ ] S4 scale check
- [ ] R1 Re-read audit (measure only, for 800 stretch): physical ranges read twice in paste5k; savable bytes within the slot budget. Target ~40 GB.
- [ ] S3 options: (a) repack on a separate queue overlapping the next subset; (b) pre-repacked plane bytes on disk.
