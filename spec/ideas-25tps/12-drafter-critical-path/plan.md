# plan
Instrument: ms per step spent in DFlash drafting (16 candidates/position), candidate selection, sampling, detokenize — all serial after verify. Then: overlap drafting with the verify tail where legal, batch candidate scoring, trim candidates 16->8 if tau unchanged, move sampling/detokenize off the critical path. Each change ABAB.
