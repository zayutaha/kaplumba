# Notes

## T1 offline audit (agent, no model load, no build)

Source audited: `~/.kaplumba/dev/wt-stack` (branch `agent/stack` at 61474c7; `agent/rc29` also exists, not checked out here). MoEShift: `/var/folders/.../T/opencode/moeshift/src/llama-moe-slot.cpp`.

### What the "staging -> arena copy" really is

It is NOT a memcpy. It is a GPU repack, in two steps:

1. Host: `ExpertStore::Impl::readPiece` (`runtime/model/ExpertStore.cpp:1640-1700`) reads **native GGUF rows** into the staging buffer (Shared Metal buffer). Two cases:
   - file stores the rows as-is (`storedRepackRows`, ExpertStore.cpp:1565-1600): `readFile`/`readFileGather` straight from the GGUF / packed file into staging, page-aligned.
   - otherwise (`readRepackRows`, `runtime/model/GgufPreparation.cpp:584`): host builds the rows into staging.
2. GPU: `moe_expert_load` (`runtime/metal/kernels/shared/gguf_repack.metal:203-216`, dispatched by `ops::MoE::addExpertLoad`, `runtime/ops/MoE.cpp:598`) runs `gguf_repack_group` (gguf_repack.metal:38) per (row, 32-wide K group) and writes the **MDGG0001 planes** into the arena slot.

The arena does not hold native bytes. Per `runtime/metal/abi/QuantFormat.h:4-12`, each projection is stored as tiles of QUANT_TILE_ROWS rows: `plane0 [N/T][G][T][plane0_bytes]`, `plane1 [N/T][G][T][plane1_bytes]`, `meta [N/T][G/meta_groups][T][meta_bytes]`. Lane-owned chunk order inside a group (QuantFormat.h:20+).

Per format (gguf_repack.metal:~150-200):
- **IQ3_S** (the expert format in `splash-iq3-packed`): REAL transform. Plane0 word c is assembled from qs bytes, a per-chunk 8-bit slice of the 32 sign bytes (`signs` gathered by bit, lines ~176-185), a ninth index bit spread out of qh, and the 4-bit scale nibble moved to bits 26..29. Meta is copied once per block.
- **IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M** (`gguf_copy_native`, gguf_repack.metal:30-35): byte gather per group plus tile-major interleave. Not an identity either.
- **IQ2_S**: real split of qs/signs/scales into planes (lines ~170-173).
- **Q4_K etc.**: nibble/bit re-packing via gguf_store_bits / gguf_store_pairs.

Conclusion: for every format the arena bytes differ from the native GGUF bytes, both in per-group bit content and in tile-major order. There is no format for which the repack is a layout identity.

### Why staging exists (R1 answer)

- **Not for a repack-free path**: the repack is needed for every format. Staging exists because the GPU repack reads native bytes from a host-visible buffer.
- **F_NOCACHE alignment**: `kPageBytes = 16 KiB` (`ExpertStore.cpp:275`, comment 270-274). A read goes straight into memory only when both file offset and memory address are page-aligned. Hence `Places` (ExpertStore.cpp:412-430): each place starts on a page, width = alignUp(native, 16 KiB) + 16 KiB, so a run of consecutive experts reads widened to whole pages and fits. This is an alignment reason, not a repack reason.
- **Packed file** (`SPLASH_EXPERT_PACKED`, ExpertStore.cpp:277-290): "same bytes, read adjacent". It holds native bytes, not planes, so it does not remove the GPU repack either.
- **SlotFile.cpp:470** is `SlotFile::Backing::load` (pread via moveChunk). SlotFile is the disk-backed slot file; grep shows it is NOT referenced from ExpertStore.cpp. It is not on the expert staging path, so it is not the reason for the staging.

### MoEShift comparison (llama-moe-slot.cpp:1486-1549, preadv at 1473/1486)

MoEShift preadv's the packed gate|up|down span straight into the slot tensor (lines ~754-766 require host-visible slots and a packed layer). That is valid only because llama.cpp's expert tensors are native GGUF bytes and its kernels read native bytes. Our kernels (GEMV/GEMM, moe_expert_load consumers) read MDGG planes. The premise does not carry over.

### Can preadv go straight into the arena slot?

No, not in the current engine. Three independent reasons:
1. Bytes differ. A raw native read in the slot would hand the GEMV kernels the wrong bytes (IQ3_S bit fields, sign bytes, scale nibble, tile order).
2. Scatter granularity. preadv scatters contiguous iovecs only. The tile-major layout puts each native row's per-group pieces at stride T*plane_bytes, and each piece is rearranged internally. Expressing this needs one iovec per (row, group) per plane, far beyond IOV_MAX (1024 on Darwin) per call for a 2048-row expert.
3. Alignment: slot-layout planes are not page-aligned per row, so the F_NOCACHE direct-read property would be lost for those pieces.

What would make a direct path possible (not in T1 scope, record for T2/T3):
- (a) a native-layout expert GEMV kernel that reads the arena as native GGUF blocks, which is a kernel change across all formats and is not a preadv change; or
- (b) a one-time on-disk file that already stores MDGG planes per expert (layout-only, same bytes as the planes, read as contiguous slot-sized blocks). Size equals the expert total bytes (not larger). The R3 >1 GB approval rule still applies.

### Implication for T2

The copy cost to measure is the moe_expert_load GPU time (gguf_repack.metal:203) plus host readPiece/staging handling. Direct preadv into the arena is ruled out for the current kernels; the measurement is still needed to size the cost, but the expected gain path is (a) or (b), not preadv.

Evidence: static audit only; no build, no model load.
