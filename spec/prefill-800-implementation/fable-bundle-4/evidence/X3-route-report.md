# X3 expert class report

All numbers are **MEASURED** from the route trace and GGUF headers unless marked **DERIVED**. No engine behavior was changed.

- Trace records: 41472; rows: 294912; selected entries: 3244032.
- Routed selections (excluding shared expert 512): 2949120; shared expert 512 entries: 294912.
- All 512 routed expert IDs occur in the capture.
- Quantization is read from the routed `ffn_gate_exps`, `ffn_up_exps`, and `ffn_down_exps` tensor headers.

## Sorted class table

| rank | class | layers | unique routed experts | routed selections | share |
|---:|---|---:|---:|---:|---:|
| 1 | `gate_up=IQ2_S;down=IQ4_NL` | 15 | 512 | 921600 | 31.25% **DERIVED** |
| 2 | `gate_up=IQ3_XXS;down=IQ4_NL` | 14 | 512 | 860160 | 29.17% **DERIVED** |
| 3 | `gate_up=IQ3_S;down=IQ4_NL` | 9 | 512 | 552960 | 18.75% **DERIVED** |
| 4 | `gate_up=IQ2_S;down=Q2_0` | 5 | 512 | 307200 | 10.42% **DERIVED** |
| 5 | `gate_up=IQ3_XXS;down=Q2_0` | 3 | 511 | 184320 | 6.25% **DERIVED** |
| 6 | `gate_up=IQ3_S;down=Q2_0` | 1 | 455 | 61440 | 2.08% **DERIVED** |
| 7 | `gate_up=IQ4_XS;down=IQ4_NL` | 1 | 401 | 61440 | 2.08% **DERIVED** |

Sorted by routed selections descending, then class name. See `class-table.csv` and raw logs for auditability.

## Per-layer detail

| class | layer | routed selections | unique experts | max/expert | min/expert |
|---|---:|---:|---:|---:|---:|
| `gate_up=IQ2_S;down=IQ4_NL` | 2 | 61440 | 462 | 2111 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 3 | 61440 | 409 | 2711 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 4 | 61440 | 415 | 3824 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 5 | 61440 | 442 | 1864 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 6 | 61440 | 454 | 1713 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 9 | 61440 | 428 | 2669 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 11 | 61440 | 432 | 1687 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 15 | 61440 | 386 | 2613 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 19 | 61440 | 436 | 1837 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 23 | 61440 | 444 | 2390 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 24 | 61440 | 429 | 2104 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 26 | 61440 | 453 | 2297 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 32 | 61440 | 438 | 2774 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 34 | 61440 | 430 | 1916 | 1 |
| `gate_up=IQ2_S;down=IQ4_NL` | 39 | 61440 | 425 | 2789 | 1 |
| `gate_up=IQ2_S;down=Q2_0` | 1 | 61440 | 457 | 2502 | 1 |
| `gate_up=IQ2_S;down=Q2_0` | 8 | 61440 | 419 | 1870 | 1 |
| `gate_up=IQ2_S;down=Q2_0` | 10 | 61440 | 435 | 2379 | 1 |
| `gate_up=IQ2_S;down=Q2_0` | 13 | 61440 | 443 | 1917 | 1 |
| `gate_up=IQ2_S;down=Q2_0` | 36 | 61440 | 405 | 2034 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 17 | 61440 | 451 | 2288 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 25 | 61440 | 443 | 2308 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 27 | 61440 | 442 | 1897 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 28 | 61440 | 457 | 2189 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 29 | 61440 | 441 | 2065 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 35 | 61440 | 434 | 2185 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 40 | 61440 | 425 | 2626 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 44 | 61440 | 414 | 2242 | 1 |
| `gate_up=IQ3_S;down=IQ4_NL` | 45 | 61440 | 407 | 2269 | 1 |
| `gate_up=IQ3_S;down=Q2_0` | 21 | 61440 | 455 | 2341 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 0 | 61440 | 462 | 2391 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 7 | 61440 | 443 | 1546 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 14 | 61440 | 451 | 1573 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 16 | 61440 | 417 | 2774 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 18 | 61440 | 441 | 1394 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 22 | 61440 | 465 | 1739 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 31 | 61440 | 431 | 2512 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 33 | 61440 | 453 | 2157 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 37 | 61440 | 387 | 2331 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 38 | 61440 | 432 | 1992 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 41 | 61440 | 450 | 1995 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 42 | 61440 | 415 | 1964 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 43 | 61440 | 431 | 2500 | 1 |
| `gate_up=IQ3_XXS;down=IQ4_NL` | 46 | 61440 | 398 | 2137 | 1 |
| `gate_up=IQ3_XXS;down=Q2_0` | 12 | 61440 | 443 | 1746 | 1 |
| `gate_up=IQ3_XXS;down=Q2_0` | 20 | 61440 | 435 | 1836 | 1 |
| `gate_up=IQ3_XXS;down=Q2_0` | 30 | 61440 | 459 | 1771 | 1 |
| `gate_up=IQ4_XS;down=IQ4_NL` | 47 | 61440 | 401 | 2296 | 1 |

No timing ranking is claimed: this is a route/quant class table, not an ABAB timing comparison.

## GPU time by kernel class

MEASURED / BLOCKED: The per-dispatch GPU trace and paste5k runs could not be executed because this session cannot start `gpujob.py` outside an interactive approval session. The source implementation for `SPLASH_OP_TRACE=<path>` is present, default-off, but no timing table or TTFT reconciliation is fabricated.

MEASURED oddity: The route trace is a route-capture run with 6,144 rows: 6,144 × 10 routed selections = 61,440 selections per traced layer. Paste5k executes 4,788 tokens, so the 61,440/layer route trace was not the paste5k run; it was the earlier route-only capture.
