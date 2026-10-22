# T17 exact K4 decode candidate audit

No new K4 decode kernel was implemented. The clean T16 full-model profile at
19,872 tokens supplies the measured budget: down/up/gate projections use
14.949/14.304/14.292 ms (43.545 ms combined, 49.1% of 88.665 ms stamped
kernel-own time); q/o projections use 6.977/7.125 ms. These profile shares
identify the affected work but are attribution only, not stopwatch rates.

Existing candidate results rule out promotion under the requested constraints:

- K4 SIMD-row: `spec/4bpw-load-pressure-and-speed/evidence/t13/summary.md`
  records 176,844 of 262,144 full-model logits changing; baseline A/A had zero
  differences. Rejected for quality mismatch.
- Fused QKV: `evidence/t14/summary.md` records exact prefill/decode logits and
  same-seed output, but only +0.99% decode and +0.08% prefill; below the 5%
  retention threshold.
- PV pipeline: `spec/decode-18tps-sustained/implementation_notes.md` records
  +1.0% decode with overlapping A/B/A spread and system swap growth; not a
  repeatable gain.
- K4 64x64 Direct-A: `evidence/t15/summary.md` records exact logits and
  +8.50% prefill throughput at 19,872 tokens, but the candidate run left
  57,819,136 B of eligible hot weights unlocked. It is prefill-only and does
  not meet the retained hot-weight lock requirement, so it remains test-only.

The largest measured decode block is the MLP projection family, but no new
bit-exact mechanism with a predicted >5% application gain survived this audit.
No shader/default change is justified. T18 should keep the current routes and
report the qualified results and unmet gates honestly.
