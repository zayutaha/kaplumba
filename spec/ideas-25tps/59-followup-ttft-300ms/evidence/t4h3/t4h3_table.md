# T4h3: diagnostic stop — attention inputs differ

**Plain-language summary:** The flagged matrix still differs, but the same-fixture stage dump finds that the gathered V values already differ before P×V runs. The host source arrays and page-pool geometry match for the 5-row and 2048-row calls; the device V tile does not. The first input mismatch is at sparse step 0, token 3, dimension 0. A later Q×K difference is for a future token that row 0 masks. Because the first real mismatch is in the KV data presented to attention, I stopped without a product fix and did not run gates 2–6.

## Same-fixture stage comparison

Both captures come from M=4699, with `SPLASH_SPLIT_INVARIANT=1`, one split, and the same fixture page pool. The first call processes 5 rows; the reference first call processes 2048 rows.

| Input / stage | 5 rows vs 2048 rows | Detail |
|---|---:|---|
| Host query row 0 | identical | `query-row0.bin` byte-equal |
| Host source K/V prefix | identical | First 69 rows byte-equal |
| Pool geometry / page-table entries | identical | 149 entries; 160 pages per extent; one extent |
| Sparse list block IDs | identical | 18 entries, blocks 0–17 in the same order |
| Sparse row-mask bits | differ for other rows | Entries 0–16 have masks `0x1f` / `0xff`; entry 17 has `0x10` / `0xf0`. Row 0's bit is identical for every entry. |
| **Gathered V stage, step 0** | **differs** | First mismatch: staged token 3, dimension 0: `-0.033203125` vs `-0.103515625` |
| Q×K scores, steps 0–3 | identical | Row 0, all 12 query heads |
| Per-step running max / sum / previous scale | identical | Row 0, all 12 query heads, all five BF16 sparse steps |
| Probabilities | identical | Row 0, all 12 query heads, all five steps |
| P×V running accumulation, steps 0–3 | identical | Row 0, all 12 query heads |
| Q×K scores, step 4 | differs | 36 score values; first at row 0/head 0, token slot 5 (`0` vs `-0.007250786`) |
| Gathered V stage, step 4 | differs | Includes current-call future rows absent from the 5-row call |
| P×V running accumulation, step 4 | differs | First at row 0/head 0, dimension 8 |
| Final normalized row 0 | differs | Differing-column span 8–6143 (reported span 6136); first column 8 |

Step 4 score slot 5 maps to KV position 69. Row 0's causal end is 65, and row 0's bit for block 17 is clear; this score is masked. Its max/sum/scale and probability remain unchanged, so it is not the first effective difference.

The initial effective difference is the V tile gathered from KV storage before P×V. The test writes the same source prefix and uses the same page-pool geometry in these two captures, but the actual device V tile does not match. This places the mismatch at or before the store/cache input to attention, outside a row-reduction-only diagnosis. See [first_differing_stage.md](first_differing_stage.md) and [stage_table.md](stage_table.md).

## Gate 1: flagged attention matrix

The matrix remains nonzero under the existing one-split flag. Repeated unsplit M=4699 is deterministic (0 mismatching rows).

| M | Split 5 | Split 32 | Split 64 | Split 323 |
|---:|---:|---:|---:|---:|
| 4699 | 4699 mismatching rows | 4699 | 4699 | 4699 |
| 387 | 387 | 387 | 387 | 387 |
| 64 | 64 | 64 | skipped | skipped |
| 5 | skipped | skipped | skipped | skipped |

For M=4699, row 0 first differs at output column 8 against the 2048-row first call. Gate 1 is **FAIL**. The requested sabotage/revert sequence was not run because the clean baseline is already nonzero and the stage comparison stops at differing KV inputs. Exact matrix output: `attention-matrix-same-fixture.txt`.

## Gates 2–6

| Gate | Result | Reason |
|---|---|---|
| 2. Layer-3 d=64 dump | NOT RUN | Gate 1 did not pass; diagnostic stop condition reached. |
| 3. Flag-off md5s | NOT RUN | Gate 1 did not pass. |
| 4. Flag-on identity | NOT RUN | Gate 1 did not pass. |
| 5. ABAB timing | NOT RUN | Gate 1 did not pass. |
| 6. Workspace / phys_footprint | NOT RUN | Gate 1 did not pass. T4h2 previously reported a 50,724,864-byte planner bound; no T4h3 allocation or footprint measurement was made. |

## Suspects checked

- **KV split count / reduction order:** ruled out for this pair; both plans have one split.
- **Sparse list length / block order:** ruled out as the first difference; both first-tile lists contain 18 entries with the same block IDs in the same order.
- **Row 0 list mask:** ruled out; row 0's bit is equal for all entries. Other rows' mask bits differ because the 5-row tile has five active rows and the 2048-row tile has eight.
- **Query row 0 / first position / scale:** ruled out; the query bytes match, both start at position 64, and the head-dimension-256 score scale is the same constant (`0.0625`).
- **Future masked KV values:** a later raw Q×K score differs at KV position 69, but row 0 masks it; its running statistics and probabilities remain equal.
- **P×V / final normalise as the original cause:** not established. The gathered V input already differs before those stages, so a reduction fix would be premature.

## Fix decision

No product fix. A temporary rowwise P×V experiment was discarded after it failed the matrix and the same-fixture dump exposed the earlier gathered-V mismatch. The final source retains only the default-off diagnostic capture. Decode and verify code was not changed.

## gpujob logs

- Final diagnostic build: `~/.kaplumba/gpujobs/logs/1794944420478-96447-fb59.log`
- Same-fixture diagnostic plus flagged matrix: `~/.kaplumba/gpujobs/logs/1794944494987-1143-fb59.log`
- Earlier flagged matrix before the same-fixture capture correction: `~/.kaplumba/gpujobs/logs/1794943245704-81060-fb59.log`
- Temporary rowwise attempt (failed matrix; experiment removed): `~/.kaplumba/gpujobs/logs/1794944023769-94333-fb59.log`
- Initial oversized diagnostic attempt (GPU hang; capture was subsequently restricted): `~/.kaplumba/gpujobs/logs/1794942192556-62093-fb59.log`

All raw captures were written under `/private/tmp/claude-501/t4h3/` and removed after this evidence was saved.
