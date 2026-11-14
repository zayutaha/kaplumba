# tasks
- [x] T1 GGUF tensor-size table by quant (offline). Done; see implementation_notes.md "T1".
- [ ] T2 one run: process table + engine breakdown + Python RSS. DEFERRED until drafter training finishes (coordinator rule: no engine/server start while training runs). Note: one run was launched before the rule and was stopped by SIGTERM (server/engine PIDs only); its partial evidence in evidence/ is unanalysed.
- [x] T3 requant projections (offline): quantized dense projections at q6_K 3.78 GiB, q5_K 3.17 GiB, q4_K 2.59 GiB (see implementation_notes.md "T3").
- [ ] T4 report.md, commit. Blocked on T2 for the measured map; opportunity list can be written from T1/T3 only.
