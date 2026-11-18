# X1 storage assay

**Model (MEASURED):** `splash-chat` selects `Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S`; the two GGUF shards are the files listed in `tensor_selection.csv`. The assay sampled 1,610,612,736 bytes from every fourth layer and found all required expert quant types: IQ2_S, IQ3_XXS, and IQ4_NL. Full routed-expert tensor headers give the byte mixture IQ4_NL 18,402,508,800 (62.9%), IQ3_XXS 10,918,297,600 (37.3%), IQ2_S 537,395,200 (1.84%); these counts and the selected sample are recorded in `tensor_selection.csv`.

**Entropy (MEASURED):** Per-field order-0 byte entropy is in `entropy.csv`. Across the sampled tensors, the base fp16-scale fields were 5.96–6.63 bits/byte, grid/code fields 7.68–7.93 bits/byte, and IQ2_S high/scale fields 7.68–7.78 bits/byte. The field split is reversible byte-plane/block-field separation, and `codecs.csv` records every case.

**Compression (MEASURED):** Apple Compression Framework was exercised at 64 KiB, 256 KiB, and 1 MiB, both raw and reversible byte-shuffled. All 216 cases round-tripped bitwise; all 216 one-byte sabotage cases were detected (`roundtrip=True`, `sabotage_caught=True`). At 1 MiB after shuffle, the best tested codec per type was zlib: IQ4_NL 1.0108x, IQ3_XXS 1.0052x, IQ2_S 1.0302x. The routed-byte-weighted estimate is **c = 1.0091x (DERIVED)**. LZFSE was also measured as the second practical codec; its weighted ratio was 1.0007x.

**Read ceiling (MEASURED):** `ssd.csv` used `F_NOCACHE` and fresh non-overlapping regions, 64 KiB–4 MiB requests and 1–64 worker threads, totaling over 20 GB per pass. The best decoder-running result was 4 MiB, 64 threads, 57,176,752,128 bytes in 7.417 s: **S = 7.7087 GB/s (DERIVED)**. The concurrent CPU load repeatedly decoded a 1 MiB LZFSE buffer using Apple Compression. No `ri_diskio_bytesread` counter was available to this standalone assay, so physical-I/O confirmation is not claimed.

The measured compression ratio is effectively unity; therefore the compression design does not approach the required storage reduction. The evidence files are `entropy.csv`, `codecs.csv`, `ssd.csv`, `tensor_selection.csv`, and `assay.json`.

Design A: (3.25 + 49.951/1.0091)/7.7087 = 6.843 s > 5.61 s — **FAIL**
Design B/C: (3.25 + 49.951/1.0091)/7.7087 = 6.843 s > 5.21 s — **FAIL**
Raw-only: 7.7087 GB/s < 8.3 GB/s — **FAIL**
