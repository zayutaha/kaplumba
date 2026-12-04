# Plan

T1: Pin HF revision 3f74bdfa4a1b9deaaa56cc7c1377440ec5095fad. Reuse Splash's safetensors reader to validate this draft's tensor contract and create synthetic tests. The model and private artifacts stay under ~/.kaplumba/models.

T2: Add an explicit DSpark descriptor and weight-load route. Retain the expanded Qwen capture stream mean and use DSpark's trained layer inputs. Give DSpark independent KV geometry and mask token. Reuse Metal projection, RMS and target-verification machinery; implement ordinary residuals in place of DFlash2 dynamic convolution and the chained rank-256 vocabulary correction in place of the DFlash2 selector. Validate the full output projection, previous-token progression and confidence against an independent reference fixture. Bound supported context by actual DSpark KV allocation; reject larger configurations.

T3: Verify identical greedy IDs with fixed decoding settings, then run interleaved DFlash2/DSpark on the same IQ3 target and prompts below the stated context limit. Use the engine lock and separate build directories. Record TTFT, prefill/decode throughput, accepted proposals and physical footprint. Do not treat differences within repeat spread as a speed gain.

Requirements 1 → T1/T2. Requirement 2 → T2. Requirement 3 → T2/T3. Requirement 4 → T1–T3.

T2a isolates the output head from the draft backbone. Give each proposal its base full-vocabulary logits, previous token's rank-256 embedding, and final hidden row. Compute the correction against every candidate and reduce to a stable greedy winner. Compute confidence from the same previous-token embedding and final hidden. Later stages consume the winning token in the next proposal, and the target verifier remains the output authority.

T2b prepares an image plan without registering a served drafter yet. The configuration check validates the architecture, projection, full-attention mode, rotary parameters, capture layers, mask, and the confidence/Markov options. The image planner reuses the native packer for decoder projections with the same packing as DFlash2, omits convolutions and the DFlash2 selector, and keeps the two Markov matrices and confidence parameters in BF16.

T2c implements draft attention over committed context and the real proposal rows using the existing prepared Q/K/V layouts. Validate online softmax against a CPU oracle with grouped heads, invalid padding lanes and different keys and values. This operator is independent of target verifier attention and should not change its output.

T2d reads the planned DSpark images with a typed format. Use a separate weight-image namespace, omit convolution sections, and read confidence tensors after the two Markov matrices. Selection remains disabled until the draft graph and verifier are connected.

T2e connects the pinned DSpark configuration to the native Splash loader and verifier. Qwen4Exp captures block outputs, so trained layer inputs 1/12/23/34/45 use outputs 0/11/22/33/44. This first route uses the existing 2,048-slot BF16 draft cache as full history and caps serving at 2,048 tokens. It emits a greedy chain into the existing verifier. Sampled requests stay on target sampling, and forced host chains still take precedence. On developer machines without the offline Metal compiler, a compile-time build option loads the repository's DSpark shader sources next to the baseline metallib.
