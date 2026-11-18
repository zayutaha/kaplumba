#!/usr/bin/env python3
"""Verification tool for draft dump and reference files.
Validates sizes, header counts, position continuity, and top-k probability sums.
"""

import argparse
import glob
import json
import math
import os
import struct
import sys

CHUNK_MAGIC = 0x53504446  # 'SPDF'
DRAFT_MAGIC = 0x53504452  # 'SPDR'
CHUNK_RECORD_BYTES = 25880
DRAFT_RECORD_BYTES = 1364

def verify_dump(dump_dir):
    print(f"=== Verifying Draft Dump at {dump_dir} ===")
    index_path = os.path.join(dump_dir, "index.json")
    if not os.path.exists(index_path):
        print(f"FAIL: index.json not found in {dump_dir}")
        return False

    with open(index_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    print(f"index.json metadata: magic={meta.get('magic')} version={meta.get('version')} total_records={meta.get('total_records')} total_decode_records={meta.get('total_decode_records')}")
    
    # 1. Verify chunk files
    chunk_files = sorted(glob.glob(os.path.join(dump_dir, "chunk-*.bin")))
    if not chunk_files:
        print(f"FAIL: No chunk files found in {dump_dir}")
        return False

    total_records = 0
    total_decode_records = 0
    requests_positions = {}
    topk_sum_violations = 0
    min_topk_sum = 1e9
    max_topk_sum = -1e9

    for chunk_p in chunk_files:
        cname = os.path.basename(chunk_p)
        csize = os.path.getsize(chunk_p)
        with open(chunk_p, "rb") as cf:
            hdr = cf.read(64)
            if len(hdr) < 64:
                print(f"FAIL: Chunk {cname} header too short ({len(hdr)} B)")
                return False
            magic, ver, hdr_bytes, rec_bytes, layers, h_size, topk_cnt, rec_cnt = struct.unpack("<IIIIIIII", hdr[:32])
            if magic != CHUNK_MAGIC:
                print(f"FAIL: Chunk {cname} bad magic: {hex(magic)} != {hex(CHUNK_MAGIC)}")
                return False
            if rec_bytes != CHUNK_RECORD_BYTES:
                print(f"FAIL: Chunk {cname} bad record_bytes: {rec_bytes} != {CHUNK_RECORD_BYTES}")
                return False
            expected_size = 64 + rec_cnt * CHUNK_RECORD_BYTES
            if csize != expected_size:
                print(f"FAIL: Chunk {cname} file size mismatch: actual {csize} != expected {expected_size} ({rec_cnt} records)")
                return False

            print(f"Chunk {cname}: {rec_cnt} records, {csize / (1024*1024):.2f} MB (PASS header & size)")

            for r_idx in range(rec_cnt):
                rec_data = cf.read(CHUNK_RECORD_BYTES)
                if len(rec_data) < CHUNK_RECORD_BYTES:
                    print(f"FAIL: Chunk {cname} record {r_idx} truncated")
                    return False
                req_id, pos, tok_id, stage, res = struct.unpack("<QQIHH", rec_data[:24])
                total_records += 1
                if stage == 1:
                    total_decode_records += 1

                if req_id not in requests_positions:
                    requests_positions[req_id] = []
                requests_positions[req_id].append((pos, stage, tok_id))

                # Check topk probs (at offset 24 + 12800*2 + 32*4 = 25752)
                topk_probs_offset = 24 + 12800 * 2 + 32 * 4
                topk_probs = struct.unpack("<32f", rec_data[topk_probs_offset : topk_probs_offset + 32 * 4])
                psum = sum(topk_probs)
                min_topk_sum = min(min_topk_sum, psum)
                max_topk_sum = max(max_topk_sum, psum)
                if psum > 1.00005:
                    topk_sum_violations += 1

    print(f"Total chunk records: {total_records} (decode: {total_decode_records})")
    print(f"Top-k sum min: {min_topk_sum:.6f}, max: {max_topk_sum:.6f}, violations (>1.00005): {topk_sum_violations}")
    if topk_sum_violations > 0:
        print(f"FAIL: {topk_sum_violations} records violated top-k probability sum bound")
        return False

    # 2. Verify continuity per request
    discontinuities = 0
    for req_id, p_list in requests_positions.items():
        p_list.sort(key=lambda x: x[0])
        for i in range(1, len(p_list)):
            prev_pos = p_list[i-1][0]
            curr_pos = p_list[i][0]
            if curr_pos != prev_pos + 1:
                print(f"DISCONTINUITY in req {req_id}: pos {prev_pos} -> {curr_pos}")
                discontinuities += 1

    if discontinuities > 0:
        print(f"FAIL: {discontinuities} position discontinuities found")
        return False
    print(f"Position continuity: 100% PASS across {len(requests_positions)} requests")

    # 3. Verify draft reference file
    draft_p = os.path.join(dump_dir, "draft_reference.bin")
    if not os.path.exists(draft_p):
        print(f"FAIL: draft_reference.bin not found")
        return False

    draft_size = os.path.getsize(draft_p)
    with open(draft_p, "rb") as df:
        dhdr = df.read(64)
        if len(dhdr) < 64:
            print(f"FAIL: draft_reference header too short ({len(dhdr)} B)")
            return False
        dmagic, dver, dhdr_bytes, drec_bytes, dcand_cnt, dpos, dcand_per_pos, drec_cnt = struct.unpack("<IIIIIIII", dhdr[:32])
        if dmagic != DRAFT_MAGIC:
            print(f"FAIL: draft_reference bad magic: {hex(dmagic)}")
            return False
        if drec_bytes != DRAFT_RECORD_BYTES:
            print(f"FAIL: draft_reference bad record_bytes: {drec_bytes} != {DRAFT_RECORD_BYTES}")
            return False
        expected_dsize = 64 + drec_cnt * DRAFT_RECORD_BYTES
        if draft_size != expected_dsize:
            print(f"FAIL: draft_reference size mismatch: actual {draft_size} != expected {expected_dsize} ({drec_cnt} records)")
            return False

        print(f"draft_reference.bin: {drec_cnt} cycles, {draft_size / (1024*1024):.2f} MB (PASS header & size)")

        # Spot check records
        draft_requests = set()
        for i in range(drec_cnt):
            rbytes = df.read(DRAFT_RECORD_BYTES)
            req_id, anchor_pos, cand_cnt = struct.unpack("<QQI", rbytes[:20])
            draft_requests.add(req_id)
            if cand_cnt != 112:
                print(f"FAIL: draft_reference record {i} cand_cnt {cand_cnt} != 112")
                return False

    print(f"Draft reference covers {len(draft_requests)} requests ({drec_cnt} total cycles)")
    print("ALL SANITY CHECKS PASSED")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", default=os.path.expanduser("~/.kaplumba/data/draft-proofreader"))
    args = parser.parse_args()
    ok = verify_dump(args.dump_dir)
    sys.exit(0 if ok else 1)
