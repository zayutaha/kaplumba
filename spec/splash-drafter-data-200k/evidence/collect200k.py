#!/usr/bin/env python3
"""Pilot data collector for DFlash2 fine-tuning (spec/splash-draft-finetune Task T3).

Runs ONE engine server session, streaming requests sequentially through it.
Feeds back the model's own reply for multi-turn conversations.
Tracks completed prompts in a done-list for resumability.
"""

import argparse
import itertools
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

PYTHON = os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python")
ROOT = "/Users/zayaantaha/.kaplumba/scratch/harness/coldscore"
MODEL_DIR = "/Users/zayaantaha/Library/Application Support/Splash/models/.selections/67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3"
MODEL_ID = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"
BINARY = os.path.expanduser("~/.kaplumba/bin/cand-dump/splash-engine")
PORT = 18811

BASE_ENV = {
    # Engine base & memory
    "SPLASH_FORCE_LOAD": "1",
    "SPLASH_EXPERT_EXECUTION": "overlap",
    "SPLASH_WEIGHT_NOCACHE": "1",
    "SPLASH_MOE_TILE": "staged",
    "SPLASH_EXPERT_STAGING_LANES": "1",
    # Experts & cache
    "SPLASH_EXPERT_ISOLATE_BLOCKS": "1",
    "SPLASH_EXPERT_PACKED": "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts",
    "SPLASH_EXPERT_EARLY_AHEAD": "1",
    "SPLASH_EXPERT_PREFETCH_LIMIT": "10",
    "SPLASH_SSD_READERS": "8",
    "SPLASH_AHEAD_READERS": "4",
    "SPLASH_EXPERT_DEFER_AHEAD_WAIT": "1",
    "SPLASH_EXPERT_CACHE_POLICY": "lrfu",
    # Shipping flags (T3 brief)
    "SPLASH_DRAFT_MATCH_SAMPLER": "1",
    "SPLASH_VERIFY_ADAPTIVE_SAMPLED": "1",
    "SPLASH_LOOKAHEAD_PARTIAL": "1",
    "SPLASH_LOOKAHEAD_REUSE_DOWN": "1",
    "SPLASH_KEEP_LANE": "1",
    "SPLASH_IDLE_REPLAY": "1",
    "SPLASH_EXPERT_READ_AHEAD": "baseline",
    # Service timing
    "SPLASH_EXPERT_SERVICE_TIMING": "1",
}

def get_status(port=PORT):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return {}

def wait_ready(port=PORT, timeout=300):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            s = get_status(port)
            if s.get("ready"):
                return s
        except Exception as e:
            last_err = e
        time.sleep(2)
    raise RuntimeError(f"Server on port {port} not ready after {timeout}s: {last_err}")

def send_chat_completion(messages, max_tokens=600, seed=42, port=PORT):
    """Sends a chat completion request to the server with shipping preset sampling."""
    body = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none"
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    first_token_time = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line_raw in r:
            line = line_raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if "usage" in event and event["usage"]:
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content = delta.get("content")
                if content:
                    if first_token_time is None:
                        first_token_time = time.monotonic()
                    chunks.append(content)
    t1 = time.monotonic()
    reply = "".join(chunks)
    ttft_s = (first_token_time - t0) if first_token_time else (t1 - t0)
    gen_time_s = (t1 - first_token_time) if first_token_time else 0.0
    completion_tokens = (usage or {}).get("completion_tokens", 0)
    return reply, ttft_s, gen_time_s, completion_tokens

def parse_server_log(log_path):
    """Parse all 'Done ·' lines from server.log."""
    if not os.path.exists(log_path):
        return []
    results = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Done ·" in line:
                m_out = re.search(r"output ([\d,]+)", line)
                m_ttft = re.search(r"TTFT ([\d.]+)s", line)
                m_tgs = re.search(r"([\d.]+) tok/s", line)
                m_tpc = re.search(r"([\d.]+) tok/cycle", line)
                rec = {
                    "line": line.strip(),
                    "output": int(m_out.group(1).replace(",", "")) if m_out else 0,
                    "ttft_s": float(m_ttft.group(1)) if m_ttft else 0.0,
                    "tgs": float(m_tgs.group(1)) if m_tgs else 0.0,
                    "tok_per_cycle": float(m_tpc.group(1)) if m_tpc else 0.0,
                }
                results.append(rec)
    return results

def stash_existing_dump(dump_dir):
    """If dump_dir already has chunks from an earlier run, move them to a stash subdirectory."""
    if not os.path.isdir(dump_dir):
        return None
    chunk_files = [f for f in os.listdir(dump_dir) if f.startswith("chunk-") and f.endswith(".bin")]
    if not chunk_files:
        return None
    # Find next stash name
    idx = 0
    while os.path.exists(os.path.join(dump_dir, f"_stash_{idx}")):
        idx += 1
    stash_dir = os.path.join(dump_dir, f"_stash_{idx}")
    os.makedirs(stash_dir, exist_ok=True)
    for fname in os.listdir(dump_dir):
        if fname.startswith("_stash_"):
            continue
        src = os.path.join(dump_dir, fname)
        if os.path.isfile(src):
            shutil.move(src, os.path.join(stash_dir, fname))
    print(f"Preserved previous dump files in {stash_dir}")
    return stash_dir

def merge_stashes(dump_dir):
    """Merge stashed chunks and index with the current run's chunks into a unified dump.
    Adjusts requestId across separate server runs so request IDs remain globally unique.
    """
    stashes = sorted([os.path.join(dump_dir, d) for d in os.listdir(dump_dir) if d.startswith("_stash_")])
    if not stashes:
        return
    print(f"Merging {len(stashes)} stashed dump(s) into {dump_dir}...")

    part_dirs = stashes + [dump_dir]

    total_decode = 0
    total_prefill = 0
    record_bytes = 25880
    topk_count = 32

    temp_dir = os.path.join(dump_dir, "_merge_temp")
    os.makedirs(temp_dir, exist_ok=True)

    chunk_meta_list = []
    chunk_index = 0
    req_id_offset = 0

    all_draft_records = []
    draft_ref_header_bytes = None

    for p_dir in part_dirs:
        idx_file = os.path.join(p_dir, "index.json")
        if os.path.exists(idx_file):
            try:
                with open(idx_file, "r") as f:
                    meta = json.load(f)
                    total_decode += meta.get("decode_records") or meta.get("decodeRecords", 0)
                    total_prefill += meta.get("prefill_records") or meta.get("prefillRecords", 0)
                    record_bytes = meta.get("record_bytes") or meta.get("recordBytes", record_bytes)
                    topk_count = meta.get("topk") or meta.get("topkCount", topk_count)
            except Exception as e:
                print(f"Warning reading {idx_file}: {e}")

        # Process chunks in this part
        chunks = sorted([f for f in os.listdir(p_dir) if f.startswith("chunk-") and f.endswith(".bin")])
        part_max_req_id = 0

        for c in chunks:
            c_path = os.path.join(p_dir, c)
            new_name = f"chunk-{chunk_index:05d}.bin"
            dst_path = os.path.join(temp_dir, new_name)
            chunk_index += 1

            with open(c_path, "rb") as fin, open(dst_path, "wb") as fout:
                hdr = bytearray(fin.read(64))
                fout.write(hdr)
                recs_in_chunk = 0
                while True:
                    rec = bytearray(fin.read(record_bytes))
                    if len(rec) < record_bytes:
                        break
                    recs_in_chunk += 1
                    orig_req = struct.unpack_from("<Q", rec, 0)[0]
                    if orig_req > part_max_req_id:
                        part_max_req_id = orig_req
                    if req_id_offset > 0:
                        struct.pack_into("<Q", rec, 0, orig_req + req_id_offset)
                    fout.write(rec)

            size = os.path.getsize(dst_path)
            chunk_meta_list.append({"name": new_name, "records": recs_in_chunk, "bytes": size})

        # Process draft_reference.bin in this part
        dr_file = os.path.join(p_dir, "draft_reference.bin")
        if os.path.exists(dr_file) and os.path.getsize(dr_file) >= 64:
            with open(dr_file, "rb") as f:
                hdr = f.read(64)
                if draft_ref_header_bytes is None:
                    draft_ref_header_bytes = hdr
                rec_bytes = struct.unpack_from("<I", hdr, 12)[0]
                rec_cnt = struct.unpack_from("<I", hdr, 28)[0]
                for _ in range(rec_cnt):
                    drec = bytearray(f.read(rec_bytes))
                    if len(drec) < rec_bytes:
                        break
                    if req_id_offset > 0:
                        orig_req = struct.unpack_from("<Q", drec, 0)[0]
                        struct.pack_into("<Q", drec, 0, orig_req + req_id_offset)
                    all_draft_records.append(drec)

        req_id_offset += part_max_req_id

    # Write merged draft_reference.bin
    if all_draft_records and draft_ref_header_bytes:
        merged_dr_path = os.path.join(temp_dir, "draft_reference.bin")
        new_hdr = bytearray(draft_ref_header_bytes)
        struct.pack_into("<I", new_hdr, 28, len(all_draft_records))
        with open(merged_dr_path, "wb") as f:
            f.write(new_hdr)
            for d in all_draft_records:
                f.write(d)

    # Write merged index.json
    total_recs = sum(c["records"] for c in chunk_meta_list)
    unified_index = {
        "version": 1,
        "magic": "SPDF",
        "record_semantics": "record at position p: token_id is token at position p; features are target capture produced while processing position p-1",
        "layers": [5, 15, 25, 35, 45],
        "layer_count": 5,
        "hidden_size": 2560,
        "feature_dtype": "bfloat16",
        "feature_shape": [5, 2560],
        "feature_bytes_per_record": 25600,
        "topk": topk_count,
        "record_bytes": record_bytes,
        "total_records": total_recs,
        "decode_records": total_decode,
        "prefill_records": total_prefill,
        "committed_tokens": total_decode,
        "total_bytes": total_recs * record_bytes,
        "draft_reference": {
            "enabled": True,
            "file": "draft_reference.bin",
            "magic": "SPDR",
            "record_bytes": 1364,
            "total_records": len(all_draft_records)
        },
        "chunks": chunk_meta_list
    }
    with open(os.path.join(temp_dir, "index.json"), "w") as f:
        json.dump(unified_index, f, indent=2)

    # Clean up stashes and move merged files into dump_dir
    for p in part_dirs:
        if p != dump_dir and os.path.isdir(p):
            shutil.rmtree(p)
    for f in os.listdir(dump_dir):
        if f.startswith("chunk-") or f in ("index.json", "draft_reference.bin"):
            os.remove(os.path.join(dump_dir, f))
    for f in os.listdir(temp_dir):
        shutil.move(os.path.join(temp_dir, f), os.path.join(dump_dir, f))
    os.rmdir(temp_dir)
    print(f"Merge complete: {len(chunk_meta_list)} chunks, {total_recs} total records across {req_id_offset} requests.")

def main():
    parser = argparse.ArgumentParser(description="Pilot data collection for splash draft fine-tune.")
    parser.add_argument("--prompts", default=os.path.expanduser("~/.kaplumba/scratch/draft-ft/collect/pilot_prompts.jsonl"))
    parser.add_argument("--dump-dir", default=os.path.expanduser("~/.kaplumba/scratch/draft-ft/data/pilot"))
    parser.add_argument("--done-file", default=os.path.expanduser("~/.kaplumba/scratch/draft-ft/collect/done_prompts.jsonl"))
    parser.add_argument("--server-log", default=os.path.expanduser("~/.kaplumba/scratch/draft-ft/collect/server.log"))
    parser.add_argument("--max-tokens", type=int, default=600)
    parser.add_argument("--target-tokens", type=int, default=20000)
    parser.add_argument("--limit-prompts", type=int, default=0, help="Limit number of prompts to run (0 for all)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--binary", default=BINARY)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.done_file), exist_ok=True)
    os.makedirs(args.dump_dir, exist_ok=True)

    # Load done prompts
    done_ids = set()
    total_tokens_collected = 0
    if os.path.exists(args.done_file):
        with open(args.done_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_ids.add(rec["id"])
                total_tokens_collected += rec.get("output_tokens", 0)
    print(f"Loaded {len(done_ids)} previously completed prompts ({total_tokens_collected} decode tokens).")

    # Load prompt subset
    with open(args.prompts, "r", encoding="utf-8") as f:
        all_prompts = [json.loads(line) for line in f]
    print(f"Total prompts in pool: {len(all_prompts)}")

    prompts_to_run = [p for p in all_prompts if p["id"] not in done_ids]
    if args.limit_prompts > 0:
        prompts_to_run = prompts_to_run[:args.limit_prompts]

    if not prompts_to_run:
        print("All requested prompts already completed! Nothing to run.")
        return

    print(f"Prompts remaining to run in this invocation: {len(prompts_to_run)}")

    # If resuming and dump_dir already has chunks, stash them so the engine doesn't truncate them
    stash_existing_dump(args.dump_dir)

    # Prepare environment for the engine server
    server_env = dict(os.environ)
    server_env.update(BASE_ENV)
    server_env["SPLASH_DRAFT_DUMP"] = args.dump_dir
    server_env["SPLASH_DRAFT_DUMP_PREFILL"] = "1"
    server_env["SPLASH_DRAFT_DUMP_TOPK"] = "32"
    server_env["SPLASH_DRAFT_DUMP_DRAFT"] = "1"
    server_env["SPLASH_DRAFT_DUMP_LIMIT_BYTES"] = "8000000000"
    server_env["PYTHONPATH"] = ROOT

    server_args = [
        PYTHON, "-m", "server.server", MODEL_DIR,
        "--model", MODEL_ID,
        "--port", str(args.port),
        "--binary", args.binary,
        "--expert-memory", "9200M",
        "--ple-memory", "25165824",
        "--max-context", "8192",
        "--kv-format", "int8",
        "--state-format", "fp32",
        "--verify-rows", "auto"
    ]

    print(f"Starting engine server with binary {args.binary} on port {args.port}...")
    log_file = open(args.server_log, "w", encoding="utf-8")
    srv = subprocess.Popen(
        server_args,
        cwd=ROOT,
        env=server_env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    try:
        print("Waiting for server to be ready...")
        st = wait_ready(args.port, timeout=300)
        print("Server is ready! Beginning sequential request streaming...")

        # Check server log for address collision
        with open(args.server_log, "r", encoding="utf-8", errors="replace") as f:
            log_head = f.read()
            if "Address already in use" in log_head:
                raise RuntimeError("Server reported 'Address already in use' on port " + str(args.port))

        for idx, prompt in enumerate(prompts_to_run, 1):
            p_id = prompt["id"]
            p_domain = prompt.get("domain", "unknown")
            user_turns = [m["content"] for m in prompt["messages"] if m["role"] == "user"]
            num_turns = len(user_turns)
            print(f"\n[{idx}/{len(prompts_to_run)}] Prompt {p_id} ({p_domain}, {num_turns} turn{'s' if num_turns > 1 else ''}):")

            history = []
            prompt_tokens = 0
            prompt_wall_s = 0.0

            for turn_idx, user_text in enumerate(user_turns, 1):
                history.append({"role": "user", "content": user_text})
                seed = 42 + idx * 100 + turn_idx
                t_start = time.monotonic()
                try:
                    reply, ttft_s, gen_time_s, completion_tokens = send_chat_completion(
                        messages=history,
                        max_tokens=args.max_tokens,
                        seed=seed,
                        port=args.port
                    )
                except Exception as e:
                    print(f"  Error on turn {turn_idx}: {e}")
                    raise

                turn_wall = time.monotonic() - t_start
                prompt_tokens += completion_tokens
                prompt_wall_s += turn_wall
                tgs = completion_tokens / max(1e-4, gen_time_s)

                print(f"  Turn {turn_idx}/{num_turns}: {completion_tokens} tokens generated in {turn_wall:.1f}s (TTFT {ttft_s:.2f}s, {tgs:.1f} tok/s)")
                # Feed back model's own reply
                history.append({"role": "assistant", "content": reply})

            total_tokens_collected += prompt_tokens
            # Record done prompt
            done_record = {
                "id": p_id,
                "domain": p_domain,
                "turns": num_turns,
                "output_tokens": prompt_tokens,
                "wall_s": round(prompt_wall_s, 2),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            }
            with open(args.done_file, "a", encoding="utf-8") as f_done:
                f_done.write(json.dumps(done_record) + "\n")

            print(f"Prompt {p_id} finished: {prompt_tokens} tokens (Total collected: {total_tokens_collected}/{args.target_tokens})")

            if args.target_tokens > 0 and total_tokens_collected >= args.target_tokens:
                print(f"Target token budget reached ({total_tokens_collected} >= {args.target_tokens}). Stopping.")
                break

    finally:
        print("\nShutting down engine server gracefully (SIGTERM)...")
        try:
            os.killpg(srv.pid, signal.SIGTERM)
            srv.wait(timeout=60)
            print("Engine server exited cleanly.")
        except subprocess.TimeoutExpired:
            print("Server did not exit within 60s, sending SIGKILL...")
            os.killpg(srv.pid, signal.SIGKILL)
            srv.wait(timeout=10)
        except Exception as e:
            print(f"Error during shutdown: {e}")
        finally:
            log_file.close()

    # Check for any remaining processes on port or orphaned engines
    subprocess.run(["pkill", "-f", "^" + args.binary], capture_output=True)

    # Merge stashes if any
    merge_stashes(args.dump_dir)

    # Parse and display server log performance summary
    done_lines = parse_server_log(args.server_log)
    if done_lines:
        tot_tok = sum(d["output"] for d in done_lines)
        weighted_tgs = sum(d["output"] for d in done_lines if d["tgs"] > 0) / max(1e-9, sum(d["output"] / d["tgs"] for d in done_lines if d["tgs"] > 0))
        mean_tpc = sum(d["tok_per_cycle"] for d in done_lines) / len(done_lines)
        print("\n================= COLLECTION SUMMARY =================")
        print(f"Requests completed in this session: {len(done_lines)}")
        print(f"Total decode output tokens: {tot_tok}")
        print(f"Token-weighted speed: {weighted_tgs:.2f} tok/s")
        print(f"Average tokens/cycle: {mean_tpc:.2f} tok/cycle")
        print("======================================================")

if __name__ == "__main__":
    main()
