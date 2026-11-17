# T4h6: attention input and layout checks

**Plain-language summary:** The 5-row and 323-row row-0 attention outputs differ from the 2048-row reference across nearly every BF16 value, with relative differences up to 2.0 and ULP distances above 30,000. Q row 0 is byte-identical in all arms, and the test packs it with the same head-major layout and padded stride as production. Forcing every arm to the same 528-entry list stride also leaves row-0 outputs byte-identical to the natural-stride results. The query and tile-0 list layout checks do not explain the attention failure. No product fix was justified; gate 1 remains failed and gates 2–6 were not run.

## Results

- Difference sizes: [row0_size_table.md](row0_size_table.md)
- Kernel Q bytes and strides: [q_layout_table.md](q_layout_table.md)
- Test/production packing: [packing_comparison.md](packing_comparison.md)
- Controlled list-stride matrix and kernel read location: [list_stride_matrix.md](list_stride_matrix.md)
- Attention matrix gate: [gate1_table.md](gate1_table.md)
- gpujob logs: [gpujob_logs.md](gpujob_logs.md)
- Raw BF16 Q/output captures: [`raw/baseline/`](raw/baseline/) and [`raw/fixed-list-stride/`](raw/fixed-list-stride/)

No cause was proven by T4h6. The remaining first-row discrepancy is correctness-relevant at the operator output, but neither Q packing nor list stride is its cause. No source-level product behavior changed. The test gained opt-in capture and list-stride controls only.
