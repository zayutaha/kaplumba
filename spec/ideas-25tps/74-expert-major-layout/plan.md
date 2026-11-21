# Plan — spec 74

## Facts (verified 2026-11-21)
- `~/.kaplumba/models/splash-iq3-packed/experts.{bin,idx}`: the .bin is 51,153,717,248 B; the .idx has 73,728
  lines `src dst bytes`.
  - dst is monotonic and every dst is 16 KiB aligned.
  - Line n: tensor t = n // 512, expert = n % 512. The tensors are in GGUF order, so t = 3·block + {0,1,2} in GGUF
    tensor order (down, gate, up per spec 73 FACTS; CONFIRM from the GGUF names via
    `69…/bench/gguf_expert_inventory.py`).
  - Per-block region 0.77–1.11 GB. Projection bytes: 460,800…921,600 (`69…/bench/rebuild_packed_experts.py`
    BYTES table).
- Engine: `PackedExperts.at` maps src → (packed dst, bytes) (`ExpertStore.cpp:303-330`). Projection order inside an
  expert is z = gate, up, down (`:494`). `SPLASH_PACKED_MERGE` reads z0..z2 as one preadv with padding gaps
  (`:869-870`, `:1752+`).
- The shipped launcher sets `SPLASH_EXPERT_PACKED` (`~/.kaplumba/bin/splash-chat:29`).
- Engine source: `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/model/ExpertStore.cpp` (read-only).

## Design
1. Tool: `bench/repack_expert_major.py` (Python, stdlib only).
   - Inputs: `--prefix`, `--mode forward|reverse`, `--journal-dir`, `--hashes`, `--dry-run`.
   - Per block:
     1. read the block's region into the journal file and fsync it;
     2. write the state `{block, phase: journaled}`;
     3. compute the new placement (expert-major, gate/up/down, 16 KiB aligned; same region bytes, assert equal);
     4. write it in place from the journal and fsync;
     5. state `{block, phase: written}`;
     6. verify the block's projections against the pre-recorded hashes;
     7. state `{block, phase: verified}`.
   - Resume reads the state: if `journaled` and not `written`, redo the write from the journal. The journal is
     deleted only after `verified`.
   - Pre-pass: hash all 73,728 projections through the OLD .idx (`--hashes` file) before touching any byte.
2. idx consistency (R3): do NOT let the engine run during the repack (gpujob/engine lock is not held by the tool, so
   the coordinator guarantees no model run). Write the new .idx as `experts.idx.new`, then rename atomically after
   the full verify. Keep `experts.idx.tensor-major` as the rollback record.
3. Tests: `bench/test_repack.py` on synthetic files. Use 3 blocks × 8 experts with odd projection sizes; the files
   can be big enough to need padding, while staying tiny on disk. Cases:
   - forward round trip, with hashes equal;
   - reverse(forward(x)) == x byte-for-byte;
   - simulated crash after each phase (inject an exception at a named phase), then resume, then the file verifies;
   - a corrupted byte in the journal or file makes verify fail with a clear message;
   - `--dry-run` writes nothing;
   - sabotage: break the placement (swap two experts) and show the hash check FAILS.
4. Live measurement:
   - Gate 0 (coordinator, before any repack): BASE ×3 sampled tg4, one greedy run (token reference), one traced run
     (SSD rate).
   - After the repack: the same three on the new layout.
   - Sequential A then B, because both layouts cannot coexist on disk. Drift control: if the gain is < 2× the
     spread, transpose back (reverse mode) and run A ×2 again (A-B-A).

## Risks
- The in-place write corrupts the only copy. Mitigations: journal + fsync + resumable states + full hash verify;
  rollback via reverse mode or GGUF rebuild (GGUF present at `~/.kaplumba/models/splash-iq3/`).
- The repack runs ~51 GB read + 51 GB write. Allow ~1 h. Run it on an idle box (no keepers, no model).
- The gain may be below the forecast. The pilot gate then stops (R6).

## Requirement → task map
R1 → T1, T2, T4 · R2 → T2 · R3 → T4 · R4 → T3, T4 · R5 → T2 · R6 → T0, T5
