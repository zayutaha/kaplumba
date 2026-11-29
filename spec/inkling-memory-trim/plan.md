# Plan
Facts (runtime/model/Runtime.cpp, ModelFactory.cpp, WeightImages.hpp, engine/ReleasableMemory.hpp):
- Vision weights are one image of the shared `WeightImages` (loadVisionWeights in loadModel), so they are resident with everything else and counted in the fixed account.
- The encoder scratch (ops::ImageEncoder arena, `vision_arena` account) is already created on demand in Runtime::activate and dropped when idle/under pressure.
- WeightImages already supports release()/restore() of its images with stable handles (a command that binds released memory fails).

Design for R1: load the vision image into its OWN WeightImages (`visionImages`), released at load. Runtime::activate restores it (synchronously, bounded) before ImageEncoder::make; the vision_arena release path also releases visionImages when the encoder is dropped (use_count==1 && visionIdle()). Memory accounting: remove the vision weights from the fixed account and report them through an elastic account (like vision_arena), so the budget is not reserved for them.
Risks: the engine loop must answer status within 30 s (restore is ~0.64 GB sequential write: measure); admission of the restore; whole-engine idle release also restores/releases `images` — vision must not be restored by it.
R2: read Model.hpp SPLASH_PREFILL_TOKEN_BUDGET sizing and ModelSizing; measure what is touched while decoding; only release what is untouched between prefills if the (re)allocation cost is measured to be below noise.
