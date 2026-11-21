# w1-L03-lite — L03 (lossless in-RAM expert compaction), stance: literature

Read: WORKER-RULES.md, FACTS.md, LENSES.md, spec.md, README.md (ideas-25tps),
SIXTY_SHORTLIST.md, 72/tasks.md, F8a-b/c kill tables, SIXTY_LOG.md D01,
`61-decode-one-command-buffer/agy-crazy.md` Idea 5, `reference/llama.cpp` IQ3_S code,
`reference/exllamav3` device code. No model, no build, no edits outside this file.

## Literature survey first (why only one idea survives)

Named methods checked, and why they do not transfer to already-3-bit IQ3_S experts:

| method | source | verdict for L03 |
|---|---|---|
| Deep Compression — Huffman coding of quantised weights (Han et al., ICLR 2016) | canonical; on-disk remnant `61…/agy-crazy.md:29-33` (Idea 5, "lossless exponent packing", marked SURVIVES offline) | Huffman is lossless and would be exact here, but its win came from non-uniform *integer* weight codes. IQ3_S indices are drawn from a 512-entry, roughly Gaussian-optimal grid (`reference/llama.cpp/ggml/src/ggml-common.h:1052`, decode at `ggml-quants.c:2608-2645`), so the code distribution is near-uniform by construction — little entropy left. Idea 5 itself was later killed by D01 (`SIXTY_LOG.md:14-22`: engine requantises HC to Q8_0, no BF16 exponents remain). |
| ZipNN — lossless exponent-bit packing of FP32/BF16 checkpoints (2024/25) | no local copy; technique described in `SIXTY_LOG.md:14-22` and `agy-crazy.md:29-33` | targets float exponents. IQ3_S has a per-block fp16 `d` (2 B / 256 weights) and 4-bit `scales` — the exponent redundancy ZipNN exploits is <0.1 bpw here. Wrong redundancy. |
| zstd / xz generic compression of expert reads | KILLED: 3.9% / 3.5% (`F8a-b.md:32`, `SESSION:57`; `F8a-c.md:55`) | Strongest on-disk negative: generic coding already found only ~3.9%. Field-wise coding might beat it, but the ceiling is low. |
| KQuant requantisation | KILLED, no number recorded (`README.md:28`, `F8a-b.md:32`, `F8a-c.md:55`) | lossy by nature; forbidden by spec.md:16. |
| EdgeMoE / Fiddler / MoE-Infinity / MoE-Lightning / DAOP / PowerInfer-2 / Klotski (2023–25) | known methods, no local copies | All attack offload with *lossy* quantisation, hot-expert placement, prefetch or scheduling. None do lossless bit recoding of already-quantised weights in RAM, so none is a new exact idea for this lens. |
| EXL3 `cp.async`/int4 staging (`reference/exllamav3/exllamav3/exllamav3_ext/dsv4_compress.cu` etc.) | on disk | EXL3 is a *new* quant format (lossy vs IQ3_S) and its `.cu` compressor is for KV, not weights. Repack-as-layout is already in our engine (`gguf_repack.metal:1-80`). |
| Page-cache / mlock / file-backed arena | KILLED (`F8a-b.md:36`, FACTS §Dead:118) | forbidden by spec.md:31-32. |

Conclusion: literature offers exactly one exact, genuinely new mechanism for L03, and it has a small ceiling.

### IDEA field-wise lossless recoding of IQ3_S grid indices in the arena, decoded by LUT in the repack/matvec kernels
- lens / stance: L03 (lossless in-RAM compaction) / literature (Deep Compression Huffman coding; ZipNN-style lossless packing, adapted to already-quantised grid codes).
- mechanism: `gguf_repack.metal` currently copies each quant field into plane0/plane1/meta planes unchanged (`gguf_repack.metal:29-45,55-80`) and `moe_gguf.metal` decodes those planes with per-simdgroup `half2` lookup tables (`moe_gguf.metal:150-183,218-231`). Change the repack output: (a) count which of the 512 `iq3s_grid` codes a layer actually uses and remap used codes to dense ranks (9→ceil(log2 Nused) bits); (b) apply a static Huffman/rANS table over the rank stream (built once offline from the checkpoint's weights); store the coded stream + tiny table in the arena slot; (c) in `moe_gguf.metal`, before the existing `tl[kQuantPairTableEntries]` lookup, decode the code back to the exact original 9-bit grid index. Signs and scales are left byte-for-byte unchanged. Arena slot count rises at fixed 4738 MiB.
- exact because: code→grid-index is a bijection, so the decoded index, sign and scale are bit-identical to today's; dequant (`ggml-quants.c:2608-2645`), matvec and logits are unchanged, hence greedy tokens and the sampling distribution are unchanged. On-disk quant format and model weights are untouched — this is an in-RAM layout only. **Rule tension:** spec.md:16 says "no change to quantisation or compression format"; a recoded RAM layout with decode-in-matvec may be read as a format change and needs explicit user confirmation before implementation (R7 rule-bend).
- memory delta: negative per slot by (9 − entropy) bits / 4 weights on the grid field (≈26.5 bits/weight total). Slots scale as 1/(1−s) with s = fractional compaction, at constant 4.969 GB arena. The tiny decode table (512 entries + Huffman table, <8 KB) is one shared allocation, not per slot. Net footprint unchanged or slightly down; no other ledger component moves (FACTS §Memory ledger:53-62).
- gain arithmetic (DERIVED from FACTS §Cache simulators:91 and §Frame:131-145): Belady@2362 = LRU@4464 = 74.2% vs LRU@2362 = 53.0%, i.e. ≈+21.2 pt per +2102 slots ≈ +0.010 pt hit/slot. With `wall = 32.73 + B·(1−f)/R` (G=32.73 ms, R=4.84 GB/s, f=0.301, B=971 MB/cycle, τ=2.055, BASE 12.19 tok/s):
  - s=10% → +262 slots → +2.6 pt hit → B 971→918 MB → wall 172.9→165.4 ms → **12.42 tok/s (+1.9%)**.
  - s=20% → +590 slots → +5.9 pt → B→851 → wall→155.6 ms → **13.2 tok/s (+8%)**.
  - s=30% → +1012 slots → +10.1 pt → B→767 → wall→143.5 ms → **14.3 tok/s (+17%)**.
  Even 30% compaction (a GUESS with no supporting evidence) reaches only 14.3 tok/s, far short of 24.4. Realistic s from the zstd 3.9% figure (`F8a-b.md:32`) is ~4–8% → +0.5–1.5% tok/s, inside the ±1 tok/s run spread (FACTS §Baseline:12). This is at best a small exact stackable gain, not a path to 2x.
- dead-list check: closest kills are zstd 3.9% (`F8a-b.md:32`; `F8a-c.md:55`) and KQuant (`README.md:28`), plus D01 "lossless BF16 exponent coding" (`SIXTY_LOG.md:14-22`) and spec-61 Idea 5 (`61…/agy-crazy.md:29-33`). Changed condition claimed: field-wise (not generic) coding applied to the *quantised grid indices* with LUT decode inside the matvec, which zstd/D01 never did. **This does not rescue the idea:** the run-length/entropy headroom of a near-uniform 512-entry Gaussian grid (`ggml-common.h:1052`) is small, and generic compression's 3.9% is a strong negative prior. No new measurement contradicts the kills, so by WORKER-RULES §7 the honest verdict is KILL-pending-entropy-proof.
- cheapest offline test: Python stdlib (no model load). Read one layer's IQ3_S quant tensors straight from the GGUF on disk (`~/.kaplumba/models/...`), extract the 9-bit grid indices (`qs` + `qh`, per `ggml-quants.c:2623-2624`), and print (a) number of distinct codes used out of 512, (b) empirical entropy H(code) in bits vs 9, (c) saving = 1 − H/9 for the grid field and the resulting whole-expert saving s. KILL if s < 5% (would give <+1% tok/s, inside noise). No engine change, no model run; <10 min.
- confidence: **low**. Exactness is straightforward, but the byte-saving premise is contradicted by the on-disk zstd result (3.9%) and by the near-uniform design of the ggml IQ grid; even a generous 20% gives only +8% tok/s, and the in-RAM "format change" may need a user waiver.

## Recommendation to coordinator
Do not fund this as a 2x lever. It is a low-confidence, ≤+8% exact stackable item gated first on a 10-minute entropy measurement and then on a user ruling about spec.md:16. The literature (lossless coding of *quantised* weights) and the on-disk kills agree that the remaining redundancy in IQ3_S is a rounding error on the 10.7 GB decode ledger.
