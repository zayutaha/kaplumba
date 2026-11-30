#!/usr/bin/env python3
"""Offline page-shaped codec timing; no model, private text, or GPU is used."""
import json
import time
import tracemalloc

from codec import decode, decode_block, encode, generated_words

LAYERS, KV_HEADS, HEAD_DIM, PAGE_TOKENS = 48, 8, 128, 32
BLOCK_WORDS = 1024
WORDS_PER_TENSOR = LAYERS * KV_HEADS * HEAD_DIM * PAGE_TOKENS


def timed(fn):
    start = time.perf_counter()
    value = fn()
    return value, time.perf_counter() - start


def run_tensor(name, seed):
    raw = generated_words(WORDS_PER_TENSOR, seed)
    (packed, stats), encode_seconds = timed(lambda: encode(raw, BLOCK_WORDS))
    restored, decode_seconds = timed(lambda: decode(packed))
    if restored != raw:
        raise RuntimeError(f"{name}: round trip mismatch")
    # The selected block is the largest block's output; directory is resident.
    last_index = stats.block_count - 1
    tracemalloc.start()
    tile, tile_seconds = timed(lambda: decode_block(packed, last_index))
    _, tile_peak_alloc = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if tile != raw[-len(tile):]:
        raise RuntimeError(f"{name}: tile decode mismatch")
    return {
        "tensor": name,
        "raw_bytes": stats.raw_bytes,
        "encoded_bytes_including_directory_headers_alignment": stats.encoded_bytes,
        "saving_bytes": stats.raw_bytes - stats.encoded_bytes,
        "saving_percent": 100 * (1 - stats.encoded_bytes / stats.raw_bytes),
        "blocks": stats.block_count,
        "raw_blocks": stats.raw_blocks,
        "coded_blocks": stats.coded_blocks,
        "encode_seconds": encode_seconds,
        "whole_decode_seconds": decode_seconds,
        "whole_decode_gib_s": stats.raw_bytes / decode_seconds / 2**30,
        "single_block_bytes": len(tile),
        "single_block_decode_seconds": tile_seconds,
        "single_block_python_peak_alloc_bytes": tile_peak_alloc,
        "decoder_scratch_estimate_bytes": stats.decoder_scratch_bytes,
    }


if __name__ == "__main__":
    result = {
        "device": "host CPU; no GPU",
        "fixture": "seeded synthetic BF16 values; public generic test text seeds the generator; not model-captured KV",
        "layout": {"layers": LAYERS, "kv_heads": KV_HEADS, "head_dimension": HEAD_DIM,
                   "page_tokens": PAGE_TOKENS, "block_words": BLOCK_WORDS},
        "per_tensor": [run_tensor("K", 101), run_tensor("V", 202)],
    }
    result["page_totals"] = {
        "raw_bytes": sum(x["raw_bytes"] for x in result["per_tensor"]),
        "encoded_bytes": sum(x["encoded_bytes_including_directory_headers_alignment"] for x in result["per_tensor"]),
        "decoder_scratch_estimate_bytes": sum(x["decoder_scratch_estimate_bytes"] for x in result["per_tensor"]),
    }
    result["page_totals"]["saving_percent"] = 100 * (1 - result["page_totals"]["encoded_bytes"] / result["page_totals"]["raw_bytes"])
    print(json.dumps(result, indent=2))
