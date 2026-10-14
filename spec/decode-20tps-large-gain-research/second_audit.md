# Second audit: a valid quad load and a compiler-dependent arithmetic contract

Base: `d8bc773`. Project code unchanged. This continues the requested search for ordinary decode20 tok/s. **A new incremental candidate was found; no20 tok/s candidate was qualified.**

## Fresh model evidence

After the user explicitly instructed loading despite the memory warning, the isolated release build loaded Gxma-repacked in6.699s with3.2GiB top-unused. Existing swap was1379.56MiB before and after. Repeated cached loading took1.363s. The engine reported12046221312 bytes successfully mlocked, with no locking failure.

Short chat, fixed counting prompt,41 prefill+64 generated tokens, greedy,seed42: traced run14.91 tok/s. Three unprofiled reset turns:14.91,14.98,15.01 tok/s; median14.98 (range.10). `/reset` resets session statistics, so the final printed session average is the last turn, not the average of these three. These are baseline repeats, not implementation A/B. Need1000/14.98−50 ≈16.76ms/token saved for20 tok/s.

These numbers use the CLI convention. `chat.rs:370,479,503` starts the decode timer after prefill, counts its first token in generated tokens, and executes63 one-row forwards for a budget64 turn (15 for the profiled16-token turn). The completed-forward rate normalized from the median is therefore≈14.75/s. Use actual completed forwards for useful weight bytes; do not inflate the numerator by multiplying the64 emitted tokens by one full decode-weight pass. Target budgets must state whether they refer to printed chat rate or steady forward rate.

The current default route is fused3_sk2/fused2_sk2 for QKV/QK, fused2_2col for MLP, colmajor_1col_sk2 for O/down, and the generic6-bit head. Some trace names originate in load warmup or prefill; trace alone cannot assign decode frequencies.

Fifteen real one-row decode profiles after load/prefill, median stage GPU own time (ms):gate/up26.291;down13.532;QKV9.236;QK2.091;O7.115;head4.021;attention2.204;input norm/transform1.230;pre-FFN norm/transform1.151;post-attention norm/residual.894;post-FFN.520. Profiler commits at boundaries and changes performance: its13.20 tok/s is not baseline throughput. Use the attribution to prioritize FFN, not to predict exact wall time by summing rows.

Memory accounting also changed with clean mapped weights: `/usr/bin/time -l` reports roughly12.61–12.65GB peak RSS but only.67–.70GB charged peak footprint. The latter cannot be presented as total model working memory: more than12GB of weight pages were explicitly locked. Preserve both OS readings and the locking summary; the old assertion that one accounting field always captures all weight memory is insufficient for this mapped path. The runs reported0 swaps; global swap did not grow.

## Candidate: one word per lane, indexed quad sharing

Current extraction begins at `(755+24*lane)%768`. Each four-lane group needs four consecutive ring words. Load them once:

```metal
uint local = lane & 3u;
uint word = 3u * (lane >> 2u) + local + 23u;
word = word >= 24u ? word - 24u : word;
uint own = tile[word];
uint target = local == 3u ? 2u : local + 1u;
uint neighbor = quad_shuffle(own, ushort(target));
uint wa = local == 3u ? neighbor : own;
uint wb = local == 3u ? own : neighbor;
// Pass wa/wb to the existing extractor; keep its shifts, MCG and FP code.
```

At quad0 these loaded words are23,0,1,2; desired pairs are(23,0),(0,1),(1,2),(1,2). At quad1 they are2,3,4,5; pairs are(2,3),(3,4),(4,5),(4,5). This extends through quad7. There is no layout expansion. Source-level word loads decrease64→32 per tile, although this is not a claim that physical DRAM traffic halves or that compiler instruction count was disassembled.

Independent CPU basis test:196608 state comparisons; deliberately changing lane3's target2→0 fails with a specific bit/lane/state diagnostic. GPU fixtures K16,N64;K256,N256;K592,N256;K5376,N21504 all match original raw FP32 outputs, with the real separate gate/up inputs and original1344-group large grid. Injected v[0]+=1 in the actual indexed candidate changed32,128,128,10752 outputs respectively.

Large synthetic fixture,64 alternating warmup batches,4 dispatches/batch,16 ABBA pairs,8 A/A controls:

| Valid variant | Median A→B ms | Median paired speedup | Pair range | A/A median |
|---|---|---:|---|---:|
| Fixed quad up/down | .427979→.412148 |3.854% |1.201…5.883% |.014% |
| Indexed quad | .428344→.409320 |4.688% |−.473…7.575% |−.109% |
| Fixed SIMD up/down | .427852→.410258 |4.348% |1.716…10.007% |−.159% |
| Indexed whole-SIMD | .428091→.454615 |−5.848% |−7.364…−3.549% |−.072% |

The older negative whole-SIMD variable-index test does not close the local quad technique. Conversely, these synthetic results do not establish end-to-end speedup. If4.688% transfers to the26.291ms FFN gate/up stage alone, conditional saving is≈1.18ms/token, taking14.98 to≈15.25 tok/s, not20. Production-library raw checks, loaded-weight tests, same-seed tokens, interleaved application A/B and longer contexts remain unrun for the candidate.

**Important rejected prototype:** nonuniform `quad_shuffle_xor` happened to pass on this GPU and produced4.76%, while nonuniform SIMD XOR was numerically wrong. The official MSL specification requires the XOR mask to be identical within the group. Neither nonuniform XOR variant is a valid implementation. Use indexed `quad_shuffle`, whose lane ID may differ per thread, or fixed up/down. See [Apple MSL specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf), §6.10.3, PDF pages228–230. Raw early logs are kept as rejected evidence, not endorsements.

## Why several exact rewrites failed the compiled-output gate

Weight prefetch leaves every source FP expression unchanged. In the fast-math build it differs in36609/43008 outputs (weights only) or36804 (weights+activations). With only fastMathEnabled=false changed, both are exact relative to the strict reference across all four fixtures. The unchanged fast and strict reference kernels themselves differ:0/128 atK16;50/512 atK256;201/512 atK592;36362/43008 atK5376. Thus the compiler's FP optimization settings are material. No disassembly was obtained, so the precise association/contraction sequence remains unknown.

Masked SIMDgroup matrix arithmetic preserves four separate partial-dot rows for one activation vector. Its four-term primitive matches131072 scalar GPU results with varied half exponents and MCG weights. A genuinely sabotaged MMA kernel substitutingA forB changes131072 outputs. The complete GEMV matches the strict reference in every raw bit across the four fixtures. Against current fast math it differs by the same50/201/36362 counts, including71 rounded FP16 values in the large fixture. Carry-in MMA and24 permutations also fail current raw identity. This is a viable arithmetic primitive, not an accepted current-engine optimization. Do not call these failures incorrect integer extraction; do not remove the user's output gate to install them.

Strict-reference-only prefetch timing shows≈2.85–2.92% weights-only paired gain; candidate and strict reference match each other but fail identity with the current build. These are diagnostic comparisons under a different arithmetic contract. Weights+input prefetch≈−.4%. Neither qualifies20 tok/s.

## Other measured paths

- Rotated byte ring: all196608 basis comparisons and GPU raw outputs match, but packed/scalar loads are6.05%/3.74% slower. Four pad bytes increase tile size96→100. Window union is768 global ring bits;37 is per lane. The old structural-ceiling proof was overstated.
- Packed half2/half4 decoder arithmetic: exact fixtures, median gains+.149%/+.051%/−.330%; within noise.
- Pipeline max-thread limits256/512/1024 and multiple-of-SIMD promise: exact fixtures, −.113…+.119%; within noise. Current default reports max1024, width32. [Apple descriptor documentation](https://developer.apple.com/documentation/metal/mtlcomputepipelinedescriptor/maxtotalthreadsperthreadgroup) calls for profiling, not an assumed benefit.
- Same original shader with grid20/40/80/160/240/320/480/640/960/2688 versus1344: exact outputs; wrong up-input binding changes21504 outputs. Small grids lose58%,40%,11%,5%,3%,2%; large grids are within noise. Default grid is sensible on this fixture.
- `extract_bits` applies to contiguous16-bit state fields despite the separate noncontiguous MCG mask. It was exact and neutral (−.078%); ushort state truncation was exact with+.565% within noise. No claimed instruction saving.

## Next implementation handover

Treat indexed quad sharing as an incremental candidate, not a20 tok/s solution. Change only the integer-ring loader at the current fused2_2col sites first; retain signature, layout, activations, helper reconstruction and all FP expressions. Require actual production-library raw gates with loaded weights, a bad-neighbor shader mutation, full token identity and ten interleaved A/B pairs. Only then extend to matching3-bit families after proving their lane schedule. Do not apply this24-word indexing to other integer rates or fractional rates.

The larger target remains open: current compiled FP order must be recovered before tensor or prefetch arithmetic can be made compatible, and an exact macro mechanism still needs a≈16.8ms saving. No tested mechanism here demonstrates that.
