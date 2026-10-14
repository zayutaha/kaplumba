# Findings: no qualified 20 tok/s candidate

## Latest pasted contig4 proposal

The four-state MSB extractor is locally correct. Its assumed kernel geometry is not current: contig4 unrolls four K tiles; each lane consumes eight states and offsets already hoisted outside the reduction loop. The existing helper already uses 32-bit H/L windows. Actual shifts3,11,19,27 never shift by32. User-described offsets0,4,8,…28 and their guards are not this lane schedule.

An independent basis test proved a corrected two-quad eight-state extractor, including ring wrap, over196608 comparisons. Deliberate wrap corruption failed at bit0/lane0/state0. On GPU, with the actual contig4 body and unchanged source accumulation expressions:

| Fixture K,N | Raw FP32 output differences | Mutated versus clean candidate |
|---|---:|---:|
| 5376,21504 | 8627 /21504 | 10752 |
| 21504,5376 | 2477 /5376 | 2688 |
| 592,256 (tail) | 20 /256 | 128 |

**Rejected.** No timing performed for these failing fixtures. Integer equivalence does not establish floating-point output equivalence after compilation; the root cause has not been isolated. This is not a measured speedup and does not justify implementation.

## Other exact ALU and layout experiments

Actual-input FFN stride5376 fixture, 16 ABBA pairs, medians. Positive percentages mean baseline/candidate−1. Times are isolated synthetic GPU dispatch milliseconds; model latency is not measured.

| Candidate | Baseline → candidate ms | Median paired gain | Pair range | Verdict |
|---|---|---:|---|---|
| 16-bit limb MCG multiply | .431318 → .846880 | −48.551% | −50.736…−46.733% | Exact on fixtures, much slower |
| mul24 reconstruction | .430784 → .430245 | +.239% | −3.908…+3.803% | Exact, within noise |
| ushort range hint | .433273 → .430359 | +.460% | −5.237…+5.793% | Exact, within noise |
| Static K,N, default unroll | .431742 → .429117 | +.671% | −3.107…+4.641% | Exact, within noise |
| Static unroll1 | .431589 → .427849 | +.953% | −4.784…+10.888% | Exact; does not support large gain |
| Static unroll2 | .431552 → .427534 | +.968% | −5.572…+8.522% | Same |
| Static unroll3 | .431526 → .429763 | +.486% | −3.131…+11.002% | Same |
| Static unroll7 | .431380 → .446120 | −3.314% | −9.555…+.460% | Slower |
| Static unroll21 | .432138 → .778313 | −44.336% | −47.013…−42.903% | Much slower |
| Tensor start offset4/16/28/64/128 | ≈.431 → ≈.431 | −.135…+.109% | individual ranges several percent | Exact, no useful alignment win |

Arithmetic identities separately passed all65536 CPU states with mutation failures. Arithmetic GPU gates used shared/independent input vectors and K592 tail. Static shapes used large fixtures only. A/A controls overlap tiny positive gains; raw logs include every pair and spread. No instruction, register-count or occupancy evidence available.

## Direct codebook LUTs

Float table256KiB, half128KiB, packed half2 uint256KiB and texture variants all failed raw FP32 equality. Large independent-input fixture:17302/43008 outputs differ, maxabs4.5776367e−5,28 rounded FP16 differences. Tail:51/512 raw differences, even though rounded FP16 differences were zero. Thus the stricter gate catches a regression the rounded gate misses.

Diagnostic timing of invalid candidates: float4.391826ms, half2.315865ms, packed4.406635ms, texture9.933927ms versus baselines .445–.466ms. These are approximately5–21× slower and cannot be accepted.48 FMA order variants,105 addition trees, and disabling reassociation in the threadgroup sum failed to recover identity. Floating-point contraction is a hypothesis, not an established explanation.

## Budgets and larger directions

Illustrative14→20 tok/s requires71.428571→50ms, saving21.428571ms (30% latency reduction,42.857% throughput increase). At accelerated fraction.8 the local kernel must improve1.6×; at.55 it must improve2.2×. Sub-percent noise or a4% local improvement cannot meet this target.

Safetensors header inventory found12,039,487,488 text trellis bytes: FFN gate/up5,202,247,680, down2,601,123,840, LM head1,056,964,608, attention3,179,151,360. This is useful packed-weight inventory, not measured DRAM traffic or a final dispatch numerator. At20 tok/s, streaming this inventory needs240.790GB/s before other costs. At250 usefulGB/s this inventory alone takes48.158ms, leaving only1.842ms in a50ms token budget. Whether utility/attention work overlaps is a measurement question.

The MCG codebook has10746 distinct FP32 outputs; its exact Walsh transform has65536 nonzero coefficients. This rules out treating the original statebits as a simple exact affine sum; it does not prove every alternative representation impossible. Sampled2,555,904 packed bytes also did not compress under zlib9 (ratio1.000397); not a universal compression impossibility.

A fresh critical path is the next useful experiment. Exact fusion of distinct gate/up input transforms, coordinated tiling across fused projections, or a genuinely different exact decoder representation remain possible research avenues. None currently has measured evidence sufficient to recommend a20 tok/s implementation. Hardware impossibility is also not established.
