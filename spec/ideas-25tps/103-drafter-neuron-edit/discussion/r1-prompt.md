You are advising on a speculative-decoding speedup. READ-ONLY: do not edit files or run heavy jobs. Reply in <=450 words.

Setup: we are running Qwen3.8-Flash-Next (MoE, IQ3_S GGUF) on an M4 Pro with 24 GB. Experts stream from the SSD through a 4.3 GB expert cache. Decode today is ~14.1 tok/s sampled (T0.7, top_p 0.8, top_k 20), with an exact, distribution-exact verify. The goal is 20 tok/s. No memory increase, no new hardware.

Drafter: DFlash2 block drafter, 5 layers, hidden 2560, MLP 7680, conditioned on target hidden features.
- Draft logits over 16 candidates = final_hidden . target output.weight rows + an edge term (pred_codebook * selector(h) * succ_codebook).
- Ledger: tok/s = tau*1000/((222+196K)/4.25+25.3).
- Held-out alpha1..4 = 0.722/0.616/0.694/0.660; ledger 10.14.

The user forbids full retraining of the drafter. Allowed: sparse "neuron editing" (ROME/steering-style small edits).

Tried so far (all on 2171 train / 983 held-out cycles, loss = (1-alpha)+0.1*KL through the real unary path):
- Top-256 grad-attributed neurons in the layer 4 MLP (up/gate/down), Adam lr1e-4: held-out 10.14 -> 9.96..10.07 (worse).
- Random 256 neurons: 10.08..10.11.
- Top-64 down_proj columns only, lr3e-5, accum 8: train300 10.59 -> 10.66, held-out flat at 10.14.
- Closed-form dynamic steering: oracle alpha1 0.95, but no closed-form predictor of the steering vector (0 gain).
- An earlier full fine-tune got +0.8%. Its loss used the stored unary logits, so the body got little gradient.

Data: only ~3.1k cycles of dumps. More can be collected cheaply via engine dumps.

Question: give ONE concrete plan most likely to raise the held-out ledger by >= +5% within these rules. Be specific about:
- which parameters to edit;
- the objective;
- the data size;
- regularization;
- how to verify it is not overfit;
- a kill criterion.

Also say plainly if you think the neuron-edit route is a dead end, and name the best alternative under the same rules.
