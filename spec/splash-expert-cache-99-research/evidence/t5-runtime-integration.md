# T5 Evidence: Runtime Memory Optimization & Live Integration

## Integration Summary
1. **Source Checkout:** `/private/tmp/splash-t10a-slot-trace`
2. **Binary Compiled:** `/private/tmp/splash-t10c-buffer-build/splash`
   - Binary SHA-256: `a9927d297518e7e298bcbfcac296924df82bfff9688597e2ea12620c1eb3e394`
3. **Core Patch in `runtime/model/ExpertStore.cpp`:**
   - Implemented candidate admission recency protection in `planCandidateAdmissions`:
   ```cpp
   for (const ExpertCandidate &candidate : selection.rankedUnion) {
     if (resident[candidate.expert]) {
       const uint32_t slot = block.slot[candidate.expert];
       if (slot != kNoSlot && slot < size.slots) {
         size.recycling.touch(slot, serial, false);
       }
     }
   }
   ```
   - This prevents candidate admissions from evicting already-resident experts needed in upcoming steps.

4. **Runtime Launch Environment & Memory Configuration:**
   - `--expert-memory 8.8G`: Allocates exactly 6,209 resident expert slots.
   - `--ple-memory 32M`: Reduces non-MoE overhead, leaving maximum unified RAM for weights and KV cache.
   - `SPLASH_EXPERT_PREDICTOR_ADMISSION=1`: Enables candidate admission prefetch.
   - `SPLASH_EXPERT_PREDICTOR_ADMISSION_EXPERTS=16`: Admits top-16 candidates per block.
   - `SPLASH_EXPERT_PREDICTOR_ADMISSION_BYTES=268435456` (256 MiB).
   - `SPLASH_EXPERT_PREDICTOR_SHADOW_DIR=/Users/zayaantaha/.kaplumba/experiments/splash-expert-predictor/pilot-20261031/candidates-iq2xs-rank8-rw10-serving`.
   - `SPLASH_EXPERT_PREDICTOR_SHADOW_QUANT=IQ2_XS`.

5. **Test Verification:**
   - Unit tests executed via `make test`:
     - `expert_predictor_test`: PASS
     - `expert_candidate_selector_test`: PASS
     - `slot_recycler_test`: PASS
     - `ssd_readers_test`: PASS
