# implementation notes
- Dumps: record = req,pos,tok,stage (stage 0 prefill, 1 decode). Extract reads 6 GB train + heldout dump; 272 + 111 requests.
- Req->prompt mapping unresolved: done_prompts has 210 entries, dump 272 reqs; output_tokens do not match decode counts. Per-class results need a fixed mapping.
- Scripts run with ~/.kaplumba/splash-runtime/.venv/bin/python -I under nice -n 19; outputs in ~/.kaplumba/scratch/prompt-lookup-23 (not committed).
- Cycle model is an approximation (see report.md Method).
