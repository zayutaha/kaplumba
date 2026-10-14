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

Large D0 FFN probe K5376,N21504 used N/32 groups and stride_x5376 (separate gate/up inputs), plus stride0 control. **D1 correction:** the current default dispatcher launches `(tiles_a+tiles_b)/2 = N/16 =1344` groups, not672. D0's shader loop still produced all outputs with the smaller grid, but those timings do not represent the default grid. Earlier run1's N/16 grid was not intrinsically wrong; it supplied no timings. Tail K592,N256 exercises37 Ktiles. Timed qualified arithmetic/alignment/static candidates:64 alternating warmup batches,4 dispatches/batch,16 ABBA pairs and8 A/A controls. ABBA is an interleaved paired protocol exceeding ten pairs, not a full model binary A/B. Synthetic packed weights and bounded buffers can stay in a different cache regime; never scale their milliseconds directly into token/s.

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

## D1 running log

Second investigation base: `d8bc773`. Product code unchanged. See `second_audit.md` for outcomes and `second_audit_probes.md` for tested source. A load-only prefetch rewrite fails the fast-math raw gate; changing only compilation to strict math removes its mismatch relative to a strict reference. The original fast and strict references themselves differ (36362/43008 large-fixture outputs). The masked matrix prototype matches the strict reference exactly, but differs from current outputs, including71 rounded FP16 values. Thus prior raw mismatch counts did not establish an incorrect integer extractor. They established failure of the agreed compiled-output contract.

The isolated release build completed in45.65s: `cargo build --offline --release -p kaplumba-cli --target-dir /tmp/kaplumba-second-audit/cargo-target -j 2`. No shared target binary was rebuilt. User explicitly instructed “just load it” after the memory warning; this overrides the normal available-memory gate for these requested model runs. First run started at3.2GiB top-unused and1379.56MiB existing swap, through gpuq and the engine lock. Model outcomes are appended below as collected; low-memory concerns must not be substituted for measured results.

D1 measured model result: first load6.699s; baseline14.91 tok/s with64 tokens; three unprofiled reset turns14.91/14.98/15.01 (median14.98). Global swap1379.56MiB before/after first run and1371.56MiB before/after the repeat, no increase. Model mlock12046221312bytes. OS max RSS12653608960 and charged footprint695887472 on repeat are both recorded; the charged figure excludes substantial clean mapped weight accounting and is not the whole model working set. GPU profile15 actual single-row decodes excludes load warmups and41-row prefill. Full raw logs preserved.

Commands for the pinned model runs (user explicitly authorized ignoring the memory threshold):

```sh
scripts/gpuq status
KAPLUMBA_TRACE_GEMV=1 KAPLUMBA_TOKEN_TIMING=1 scripts/gpuq try -- /usr/bin/time -l /tmp/kaplumba-second-audit/cargo-target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked --chat --max-new-tokens 64 --temperature 0 --seed 42 < /tmp/chat-input.txt
KAPLUMBA_GPU_PROFILE=1 KAPLUMBA_GPU_PROFILE_DECODE=1 KAPLUMBA_TRACE_GEMV=1 scripts/gpuq try -- /usr/bin/time -l /tmp/kaplumba-second-audit/cargo-target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked --chat --max-new-tokens 16 --temperature 0 --seed 42 < /tmp/chat-input.txt
scripts/gpuq try -- /usr/bin/time -l /tmp/kaplumba-second-audit/cargo-target/release/kaplumba --model ~/.kaplumba/models/Gxma-repacked --chat --max-new-tokens 64 --temperature 0 --seed 42 < /tmp/chat-repeat.txt
```

Input contains the exact counting prompt in second_audit.md followed by `/exit`; repeat input contains the same prompt three times separated by `/reset`, then `/exit`. No Python, no model downloads, no concurrent model instances. The profile rate13.20 is instrumented and not a performance result.

Indexed quad candidate:196608 independent CPU basis comparisons; wrong lane3 neighbor fails at a specific ring bit. GPU raw equality on four fixtures and an actual selected-candidate mutation pass. The original exploratory nonuniform XOR variants are invalid per Apple MSL§6.10.3 despite one passing on this device; indexed quad_shuffle is defined for differing lane IDs. Valid indexed median local gain4.688%,15/16 paired wins with one−.473% pair; A/A median−.109%. No claimed application gain or20 tok/s qualification. Old variable whole-SIMD negative evidence does not retire local quads.

D1 verification/commit ledger is appended after preservation and whitespace checks. T1 context baselines, T2 large candidate, Q1–Q3 and application acceptance remain incomplete.

D1 commit: `789822c`. Verified all preserved Swift sources against tested scratch files, two independent196608-case basis positives and their actual mutation failures, four indexed-quad GPU fixtures, and three real64-token reset turns. Evidence text strips trailing spaces only; values and lines otherwise preserved. Documentation whitespace checks pass. No production implementation paths changed. Temporary probes, downloaded MSL PDF and isolated cargo target removed after preserving sources/results. GPU is free; no model or probe process remains.
