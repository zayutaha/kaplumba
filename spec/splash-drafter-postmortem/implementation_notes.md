# notes
- Research only. No model loads, no training. Analysis: evidence/decode_topk_stats.py (pure stdlib) on ~/.kaplumba/scratch/draft-ft/data/pilot/.
- SPDF v1 record: 24 B header (u64 req, u64 pos, u32 token, u16 stage, u16 pad), 25,600 B bf16 features, 32 x u32 top-k tokens, 32 x f32 top-k probs. Stage 0 = prefill (5,797 records, probs zero); stage 1 = decode (20,289).
- Decode target top-1: mean 0.906, median 1.000, 74% > 0.9. Mean prob of realized token 0.878.
- Gate inconsistency in T5b notes: threshold 2.40 vs +15%. Verdict NO-GO under both.
- Open questions: evidence/postmortem.md.
