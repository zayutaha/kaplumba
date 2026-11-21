# T1 layout facts (2026-11-21, read-only; nothing written under ~/.kaplumba/models)

Sources: `~/.kaplumba/models/splash-iq3-packed/experts.idx` (73,728 lines), GGUF headers in
`~/.kaplumba/models/splash-iq3/*.gguf` via `69-ten-gb-no-loss/bench/gguf_expert_inventory.py`, engine
`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/model/{ExpertStore.cpp,PackedMerge.hpp,WeightSource.cpp}`.

## Tensor order per block (GGUF names)
Within a block the idx order is `blk.N.ffn_down_exps`, `ffn_gate_exps`, `ffn_up_exps`
(e.g. blk.0: down type 20 iq4nl 921600 B, gate type 18 iq3xxs 627200, up type 18 627200).
So idx tensor index t: 0 = down, 1 = gate, 2 = up. Engine z order is gate, up, down (ExpertStore.cpp:494), so the
expert-major z order is idx tensors [1, 2, 0] (tool default `--order 1,2,0`).
Line n: block = n // 1536, t = (n % 1536) // 512, expert = n % 512.

## Checks run on the real idx (python, script inline in implementation_notes)
- 73,728 lines = 48 x 3 x 512; every dst is a multiple of 16384; within each tensor src steps by exactly `bytes`
  (experts adjacent in the GGUF) and dst steps by align16K(bytes); src strictly increasing.
- Per tensor all 512 projections have the same byte size. Per block the (down, gate, up) sizes seen across the 48
  blocks: (921600,870400,870400) (921600,704000,704000) (921600,524800,524800) (460800,627200,627200)
  (921600,627200,627200) (460800,524800,524800) (460800,704000,704000).
- Block regions are contiguous and non-overlapping: region[b].end == region[b+1].start for all 47 joins; region 0
  starts at 0; sizes 0.797 GB .. 1.384 GB (NOT <= 1.2 GB as the plan said: journal needs 1.384 GB free).
- New-placement region size == old region size for all 48 blocks (asserted, `512 * sum(align16K(size_t))`).
- File size 51,153,717,248 == unpadded end of the last projection (blk47 up e511). Aligned region end is
  51,153,731,584 (+14,336). Under the new layout the last projection is down e511 (921,600 B): unpadded end
  51,153,719,296 (+2,048 over today's size).

## Engine (ExpertStore.cpp) - no engine change needed
- `.idx` is loaded into an `unordered_map<src, (dst, bytes)>` (:317-324); line order and dst monotonicity are
  irrelevant. Lookup is per expert: `packed->at.find(stored->offset + k*native)` (:1793) and requires only
  `bytes == native` (:1794). So any dst assignment is accepted.
- Run `bytes = (count-1)*native + alignUp(native)` (:1801) is only the staging size; each expert is read from its own
  `where[k]` (:1774). No assumption that experts of a tensor are adjacent or ascending.
- Non-merged reads: one pread per projection, last expert of a group reads `alignUp(native)` bytes (:1766).
- `SPLASH_PACKED_MERGE` (PackedMerge.hpp:63-80, ExpertStore.cpp:1752,1838): expert k merges iff
  `where[k][z+1] >= where[k][z] + native[z]` and gap <= 16384, for z = 0,1 in z order gate, up, down. The
  expert-major layout with 16 KiB aligned projections gives gap = align(native)-native < 16384, so every expert
  merges (one preadv). Padding gaps land in the run's tail slack (PackedMerge.hpp:46-50).
- Latent hazard (existing, not caused by us): `readWeightBytes` throws "truncated weight file" on a read that hits
  EOF with zero bytes (WeightSource.cpp:28-40). Today the file ends 14,336 B short of the aligned end of the last
  projection, so a last-in-group read of blk47's expert 511 up would be short. The tool therefore pads the file
  up to the aligned region end in forward mode (zeros) and truncates back to the unpadded end in reverse mode.
- `WeightSource::checkUnchanged` (WeightSource.cpp:~196) throws if size/mtime changed while loaded: confirms the
  engine must not run during the repack.
