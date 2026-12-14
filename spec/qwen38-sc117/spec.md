# Goal
Run SC117 Qwen3.8 Flash Next IQ3_S with the incoai DFlash2 Q4_K_M and Q8_0 variants in Studio using the local Strata configuration.
## Restrictions
One model at a time. Keep the engine lock and 18 GiB guard. No precision changes to target, unverified decoding, cloud or additional hardware. Restore Inkling.
## Requirements
1. Verify all four files by SHA256.
2. Expose independent prepared variants sharing target storage.
3. Measure actual memory and speed at the existing approximately 10 GB setting and test safe tuning.
## Acceptance
Verified files, working picker, generated answers and comparable timings and memory for each variant, restore verified.
## Open questions
None.
