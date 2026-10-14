# Research handover — 2026-10-14

Base: `3b1df1c51a166cea3e9fe1226de1b9a70709201f`, branch stepwise-clean-3724c01. Project code unchanged. Temporary Swift/Metal probes lived outside the repository. No model loaded by this research session. User's earlier chat process exited; no process was terminated by the agent. Model runs stayed deferred because top-unused remained well below the prescribed ~14 GiB threshold; observed swap about 2.8 GiB after chat closed. This does not prevent small model-free probes, but makes full-model claims unavailable.

Environment: Apple M4 Pro, 20 GPU cores, 24 GiB unified RAM; macOS 27.0 build 26A5425a; Swift 6.4 arm64. AC mode already 2. Metal libraries compiled through MTLDevice, fastMathEnabled=true; this standalone compilation context is not proof of identical production compilation. Command-line metal IR/disassembly failed due missing MetalToolchain. No instruction counts, occupancy or hardware counters obtained.

## Commands

Extract the source fences in `probes.md` into a fresh scratch directory outside the project, then run:

```sh
swiftc -O /tmp/research/codebook_analysis.swift -o /tmp/research/codebook_analysis
/tmp/research/codebook_analysis
/tmp/research/codebook_analysis --sabotage
/tmp/research/codebook_analysis --sabotage-product
/tmp/research/codebook_analysis --sabotage-walsh
swiftc -O /tmp/research/ring_check.swift -o /tmp/research/ring_check
/tmp/research/ring_check
/tmp/research/ring_check --sabotage
swiftc -O /tmp/research/lut_probe.swift -o /tmp/research/lut_probe
scripts/gpuq status
scripts/gpuq try -- /tmp/research/lut_probe "$PWD"
scripts/gpuq try -- /tmp/research/lut_probe "$PWD" --arith
scripts/gpuq try -- /tmp/research/lut_probe "$PWD" --pipeline
scripts/gpuq try -- /tmp/research/lut_probe "$PWD" --search-order
scripts/gpuq try -- /tmp/research/lut_probe "$PWD" --search-tree
scripts/gpuq try -- /tmp/research/lut_probe "$PWD" --timing-rejected
swiftc -O /tmp/research/alignment_probe.swift -o /tmp/research/alignment_probe
scripts/gpuq try -- /tmp/research/alignment_probe "$PWD"
swiftc -O /tmp/research/contig_probe.swift -o /tmp/research/contig_probe
scripts/gpuq try -- /tmp/research/contig_probe "$PWD"
```

Probe GPU processes take the engine's same nonblocking flock and release it on exit; gpuq is only a wrapper. Rejected-candidate timing is explicitly diagnostic and invalid for acceptance. The contig probe prints REJECT and skips timing when identity fails, although its final process exits successfully after reporting all fixtures: inspect CHECK/REJECT lines, not exit alone. The original first-fixture run exited 1 on identity failure.

## Probe scope and sensitivity

Independent CPU ring basis test: 768 basis bits ×32 lanes ×8 states =196608 comparisons. This exhausts linear extractor behavior for the actual lane schedule, not arbitrary kernel rounding. Wrap sabotage failed `bit=0 lane=0 state=0 expected=4 got=0`. Pasted block-zero schedule yields 0x8000 versus actual lane-zero 0x0004 on that basis fixture.

MCG CPU reconstruction covers all65536 states using an independent half-bit arithmetic reference. Sabotaging XOR failed at state0001; product constant sabotage also failed at state0001; skipping Walsh butterfly failed the affine control (32 instead of17 nonzero). This is CPU evidence, not a 65536-state independent GPU gate.

Every arithmetic/specialization candidate got an injected v[0]+=1 shader control after the actual extraction call. Large fixture changed10752 outputs, tail128. Alignment wrong-buffer-offset control changed43008 outputs. LUT mutation compared against the clean LUT candidate (not merely baseline, which already differed):10752 large/128 tail. Contig mutation versus clean two-quad candidate changed10752/2688/128 across three fixtures. Raw logs retain these diagnostics.

## Timing protocol and limitations

Large FFN probe K5376,N21504 uses N/32 groups and stride_x5376 (actual separate gate/up inputs), plus stride0 control. Tail K592,N256 exercises37 Ktiles. Early run1 used wrong N/16 grid and produced no timing; it is excluded. Timed qualified arithmetic/alignment/static candidates:64 alternating warmup batches,4 dispatches/batch,16 ABBA pairs and8 A/A controls. ABBA is an interleaved paired protocol exceeding ten pairs, not a full model binary A/B. Synthetic packed weights and bounded buffers can stay in a different cache regime; never scale their milliseconds directly into token/s.

## Repository and external provenance

- Current `crates/kernels/src/linear_repacked.metal:53` eight-state H/L helper and `:2019` contig4; `crates/kernels/src/linear.rs:2322` distinct-name-only trace.
- `crates/engine/src/model.rs:3140` compares full SUH vectors; `:2318` distinct input transform flow. Checkpoint all60 gate/up pairs differ in magnitude. Same sign is insufficient to share transformed activations.
- Historical `spec/decode-17tps-16k/implementation_notes.md`: gate/up26.12ms, down13.47ms, QKV11.84ms, O7.1ms, head4ms and utility/attention costs on an earlier build. Historical ≈15 tok/s short-chat is not a refreshed baseline. Existing F9 instruction-derived “ceiling” is not a universal hardware bound.
- EXL3 MIT read-only checkout pinned `3a513ac9f91aae777f317ca2341b8e445b62c64e`, `exllamav3/exllamav3_ext/quant/codebook.cuh:5–10,77–85`: multiply/mask/xor and half2 addition. [Pinned source](https://github.com/turboderp-org/exllamav3/blob/3a513ac9f91aae777f317ca2341b8e445b62c64e/exllamav3/exllamav3_ext/quant/codebook.cuh). No AGPL code ported.
- Durable `reference/omlx/omlx/custom_kernels/bonsai/csrc/quantized.h:1–65`: general quantized types; does not establish EXL3 affine decode.
- [Apple 16-bit guidance](https://developer.apple.com/videos/play/tech-talks/111373/) motivated narrowed integer experiments; local limb arithmetic was slower. [Apple feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf):4KiB setBytes limit must not be generalized into a constant-buffer-size prohibition.
- [LUT-GEMM](https://arxiv.org/html/2206.09557v4) uses a binary coding decomposition; [T-MAC](https://arxiv.org/html/2407.00088v2) uses CPU lookup/bitplanes. Neither establishes an exact EXL3 MCG speedup on this GPU. Our full Walsh spectrum rejects an affine decomposition of the original16 statebits, not every conceivable LUT representation.

## Status

D0 research complete after documentation checks. T1–T5 remain unimplemented/unproven. No qualified large-gain algorithm was found. Do not implement the pasted contig4 proposal as if it were new 64→32bit work: current source already has that structure, and the tested alternative failed raw identity.

D0 commit: `af0a845`. Documentation verification passed: six required handover documents, five preserved sources byte-identical to tested scratch sources, four CPU mutation-failure logs and three GPU rejection fixtures. Staged whitespace check passed; implementation paths unchanged. Temporary research executables/sources/reference checkout removed after preservation; no probe process left running.
