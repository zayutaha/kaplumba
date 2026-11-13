# plan
T1 trainer audit on ft4 code (batch, LR, loss sign/scale, label split). T2 reveal-objective data pipeline (block sampling with random k; embeddings for revealed tokens from the drafter/target embedding table). T3 LR sweep on slice, full run on data200k+train_dump, early stop on heldout. T4 offline eval + round simulation. T5 report.
Risk: the drafter architecture may not have an input path for revealed-token embeddings without target hidden states; if DFlash feeds mask embeddings, revealed tokens use the embedding table at the same slot — document the choice.
