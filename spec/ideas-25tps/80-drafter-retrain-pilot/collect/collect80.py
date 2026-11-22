#!/usr/bin/env python3
"""Spec 80 data collector for DFlash2 retraining (adapted from collect200k.py).

Runs ONE Splash engine server session, streams requests sequentially, feeds the
model's own reply back for multi-turn prompts, and tracks completed prompts in a
done-list so an interrupted run resumes without recounting tokens.

Changes vs collect200k.py
  * all outputs under ~/.kaplumba/data/draft-ft80/ (scratch gets wiped);
  * --target-tokens default 300000 (train pool);
  * disk-space abort: < 8 GiB free or >= 10 GiB already collected stops the run;
  * --smoke collects 3 prompts into separate smoke paths;
  * --set heldout collects the 60 held-out prompts into a SEPARATE dump;
  * --selftest / plain imports exercise prompt loading, done-list resume and the
    disk check without starting a server or loading a model.

The GPU run is wrapped in gpujob.py by the coordinator; this script does NOT
call gpujob itself.  Standard library only, so `python3 -I` works.
"""

import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import urllib.request

# ---------------------------------------------------------------------------
# Defaults.  SPEC_DIR is this spec folder; DATA_DIR is the durable scratch area.
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
SPEC_DIR = os.path.normpath(os.path.join(HERE, ".."))
DATA_DIR = os.path.expanduser("~/.kaplumba/data/draft-ft80")

TRAIN_PROMPTS = os.path.join(SPEC_DIR, "prompts", "train_prompts80.jsonl")
HELD_PROMPTS = os.path.join(SPEC_DIR, "prompts", "heldout60.jsonl")

# collect200k.py used ~/.kaplumba/scratch/harness/coldscore, which no longer
# exists (scratch is wiped).  server-src-9513de3 is the live checked-out server
# source; both this and the python may be overridden on the command line.
SERVER_SRC = os.path.expanduser("~/.kaplumba/splash-runtime/server-src-9513de3")
PYTHON = os.path.expanduser("~/.kaplumba/splash-runtime/.venv/bin/python")
MODEL_DIR = ("/Users/zayaantaha/Library/Application Support/Splash/models/"
             ".selections/67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3")
MODEL_ID = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S"
BINARY = os.path.expanduser("~/.kaplumba/bin/cand-dump/splash-engine")
PORT = 18811

MIN_FREE_GB = 8.0       # spec 80: abort collection below this much free space
DATA_BUDGET_GB = 10.0   # spec 80: at most this much dump data on disk
ENGINE_DUMP_LIMIT_BYTES = 9000000000  # engine-side cap, inside the 10 GiB budget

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


class DiskSpaceError(RuntimeError):
    """Raised when the run must stop to protect the disk budget."""


# ---------------------------------------------------------------------------
# Pure helpers (no model, no network) -- these are what `python3 -I` tests.
# ---------------------------------------------------------------------------

def load_prompt_pool(path):
    """Read a JSONL prompt pool. Returns a list of {id, domain, messages}."""
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "id" not in rec or "messages" not in rec:
                raise ValueError("%s:%d: missing id or messages" % (path, lineno))
            if not any(m.get("role") == "user" for m in rec["messages"]):
                raise ValueError("%s:%d: no user turn" % (path, lineno))
            prompts.append(rec)
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("%s: duplicate prompt ids" % path)
    return prompts


def pool_stats(prompts):
    """Return (domain counts, user-turn-count counts) for a loaded pool."""
    domains, turns = {}, {}
    for p in prompts:
        d = p.get("domain", "unknown")
        domains[d] = domains.get(d, 0) + 1
        n = sum(1 for m in p["messages"] if m.get("role") == "user")
        turns[n] = turns.get(n, 0) + 1
    return domains, turns


def load_done(done_file):
    """Return (set of completed ids, total decode tokens already collected)."""
    done_ids, total_tokens = set(), 0
    if os.path.exists(done_file):
        with open(done_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_ids.add(rec["id"])
                total_tokens += rec.get("output_tokens", 0)
    return done_ids, total_tokens


def select_prompts(prompts, done_ids, limit=0):
    """Filter out completed prompts, then apply an optional first-N limit."""
    todo = [p for p in prompts if p["id"] not in done_ids]
    if limit > 0:
        todo = todo[:limit]
    return todo


def disk_free_bytes(path):
    """Free bytes on the filesystem that owns `path` (path need not exist)."""
    target = os.path.abspath(path)
    while not os.path.exists(target):
        parent = os.path.dirname(target)
        if parent == target:
            target = os.path.sep
            break
        target = parent
    return shutil.disk_usage(target).free


def dump_bytes(dump_dir):
    """Bytes currently held by this collector's dump files in dump_dir."""
    total = 0
    if os.path.isdir(dump_dir):
        for name in os.listdir(dump_dir):
            if name.startswith("chunk-") or name in ("index.json", "draft_reference.bin"):
                p = os.path.join(dump_dir, name)
                if os.path.isfile(p):
                    total += os.path.getsize(p)
    return total


def check_disk_space(dump_dir, min_free_gb=MIN_FREE_GB, data_budget_gb=DATA_BUDGET_GB):
    """Abort unless free space >= min_free_gb and dump bytes < data_budget_gb.

    Returns a dict of MEASURED values.  GiB (2**30) is used throughout; it is
    slightly stricter than the decimal GB in the spec.
    """
    free = disk_free_bytes(dump_dir)
    used = dump_bytes(dump_dir)
    free_gb = free / float(1 << 30)
    used_gb = used / float(1 << 30)
    info = {
        "free_bytes": free, "free_gib": round(free_gb, 3),
        "dump_bytes": used, "dump_gib": round(used_gb, 3),
        "min_free_gib": min_free_gb, "data_budget_gib": data_budget_gb,
    }
    if free_gb < min_free_gb:
        raise DiskSpaceError(
            "only %.2f GiB free (need >= %.2f GiB) on %s" % (free_gb, min_free_gb, dump_dir))
    if used_gb >= data_budget_gb:
        raise DiskSpaceError(
            "dump already %.2f GiB (budget %.2f GiB) in %s" % (used_gb, data_budget_gb, dump_dir))
    return info


def resolve_paths(args):
    """Turn CLI args into the concrete paths/numbers for this invocation."""
    label = ("smoke-" if args.smoke else "") + args.set_name
    if args.prompts:
        prompts_path = args.prompts
    else:
        prompts_path = TRAIN_PROMPTS if args.set_name == "train" else HELD_PROMPTS
    return {
        "label": label,
        "prompts_path": prompts_path,
        "dump_dir": args.dump_dir or os.path.join(DATA_DIR, "data", label),
        "done_file": args.done_file or os.path.join(DATA_DIR, "collect", "done_%s.jsonl" % label),
        "server_log": args.server_log or os.path.join(DATA_DIR, "collect", "server_%s.log" % label),
        "target_tokens": (args.target_tokens if args.target_tokens is not None
                          else (300000 if args.set_name == "train" and not args.smoke else 0)),
        "limit": 3 if args.smoke else args.limit_prompts,
    }


# ---------------------------------------------------------------------------
# Server plumbing (only used by real collection, never by --selftest).
# ---------------------------------------------------------------------------

def get_status(port=PORT):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/status" % port, timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return {}


def wait_ready(port=PORT, timeout=300):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            if get_status(port).get("ready"):
                return True
        except Exception as e:
            last_err = e
        time.sleep(2)
    raise RuntimeError("Server on port %d not ready after %ds: %s" % (port, timeout, last_err))


def send_chat_completion(messages, max_tokens, seed, port):
    """Send one chat completion with the 200k collector's shipping sampling."""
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
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        "http://127.0.0.1:%d/v1/chat/completions" % port,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first_token_time, chunks, usage = None, [], None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line_raw in r:
            line = line_raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    if first_token_time is None:
                        first_token_time = time.monotonic()
                    chunks.append(content)
    t1 = time.monotonic()
    ttft = (first_token_time - t0) if first_token_time else (t1 - t0)
    gen = (t1 - first_token_time) if first_token_time else 0.0
    return "".join(chunks), ttft, gen, (usage or {}).get("completion_tokens", 0)


def stash_existing_dump(dump_dir):
    """Move any existing chunks into _stash_N so the engine does not truncate them."""
    if not os.path.isdir(dump_dir):
        return None
    if not any(f.startswith("chunk-") and f.endswith(".bin") for f in os.listdir(dump_dir)):
        return None
    idx = 0
    while os.path.exists(os.path.join(dump_dir, "_stash_%d" % idx)):
        idx += 1
    stash_dir = os.path.join(dump_dir, "_stash_%d" % idx)
    os.makedirs(stash_dir, exist_ok=True)
    for name in os.listdir(dump_dir):
        if name.startswith("_stash_"):
            continue
        src = os.path.join(dump_dir, name)
        if os.path.isfile(src):
            shutil.move(src, os.path.join(stash_dir, name))
    print("Preserved previous dump files in %s" % stash_dir)
    return stash_dir


def merge_stashes(dump_dir):
    """Merge stashed chunks with the latest ones, offsetting request ids."""
    stashes = sorted(os.path.join(dump_dir, d) for d in os.listdir(dump_dir)
                     if d.startswith("_stash_")) if os.path.isdir(dump_dir) else []
    if not stashes:
        return
    print("Merging %d stashed dump(s) into %s..." % (len(stashes), dump_dir))
    part_dirs = stashes + [dump_dir]
    record_bytes, topk = 25880, 32
    total_decode = total_prefill = req_id_offset = chunk_index = 0
    temp_dir = os.path.join(dump_dir, "_merge_temp")
    os.makedirs(temp_dir, exist_ok=True)
    chunk_meta, all_draft, draft_hdr = [], [], None

    for p_dir in part_dirs:
        idx_file = os.path.join(p_dir, "index.json")
        if os.path.exists(idx_file):
            try:
                with open(idx_file, "r") as f:
                    meta = json.load(f)
                total_decode += meta.get("decode_records") or meta.get("decodeRecords", 0)
                total_prefill += meta.get("prefill_records") or meta.get("prefillRecords", 0)
                record_bytes = meta.get("record_bytes") or meta.get("recordBytes", record_bytes)
                topk = meta.get("topk") or meta.get("topkCount", topk)
            except Exception as e:
                print("Warning reading %s: %s" % (idx_file, e))
        part_max_req = 0
        for name in sorted(f for f in os.listdir(p_dir)
                           if f.startswith("chunk-") and f.endswith(".bin")):
            dst = os.path.join(temp_dir, "chunk-%05d.bin" % chunk_index)
            chunk_index += 1
            with open(os.path.join(p_dir, name), "rb") as fin, open(dst, "wb") as fout:
                hdr = bytearray(fin.read(64))
                fout.write(hdr)
                n = 0
                while True:
                    rec = bytearray(fin.read(record_bytes))
                    if len(rec) < record_bytes:
                        break
                    n += 1
                    orig = struct.unpack_from("<Q", rec, 0)[0]
                    part_max_req = max(part_max_req, orig)
                    if req_id_offset:
                        struct.pack_into("<Q", rec, 0, orig + req_id_offset)
                    fout.write(rec)
            chunk_meta.append({"name": os.path.basename(dst), "records": n,
                               "bytes": os.path.getsize(dst)})
        dr_file = os.path.join(p_dir, "draft_reference.bin")
        if os.path.exists(dr_file) and os.path.getsize(dr_file) >= 64:
            with open(dr_file, "rb") as f:
                hdr = f.read(64)
                if draft_hdr is None:
                    draft_hdr = hdr
                rec_bytes = struct.unpack_from("<I", hdr, 12)[0]
                rec_cnt = struct.unpack_from("<I", hdr, 28)[0]
                for _ in range(rec_cnt):
                    drec = bytearray(f.read(rec_bytes))
                    if len(drec) < rec_bytes:
                        break
                    if req_id_offset:
                        orig = struct.unpack_from("<Q", drec, 0)[0]
                        struct.pack_into("<Q", drec, 0, orig + req_id_offset)
                    all_draft.append(drec)
        req_id_offset += part_max_req

    if all_draft and draft_hdr:
        hdr = bytearray(draft_hdr)
        struct.pack_into("<I", hdr, 28, len(all_draft))
        with open(os.path.join(temp_dir, "draft_reference.bin"), "wb") as f:
            f.write(hdr)
            for d in all_draft:
                f.write(d)
    total_recs = sum(c["records"] for c in chunk_meta)
    index = {
        "version": 1, "magic": "SPDF",
        "record_semantics": "record at position p: token_id is token at position p; features are target capture produced while processing position p-1",
        "layers": [5, 15, 25, 35, 45], "layer_count": 5,
        "hidden_size": 2560, "feature_dtype": "bfloat16",
        "feature_shape": [5, 2560], "feature_bytes_per_record": 25600,
        "topk": topk, "record_bytes": record_bytes,
        "total_records": total_recs, "decode_records": total_decode,
        "prefill_records": total_prefill, "committed_tokens": total_decode,
        "total_bytes": total_recs * record_bytes,
        "draft_reference": {"enabled": True, "file": "draft_reference.bin",
                            "magic": "SPDR", "record_bytes": 1364,
                            "total_records": len(all_draft)},
        "chunks": chunk_meta,
    }
    with open(os.path.join(temp_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=2)
    for p in part_dirs:
        if p != dump_dir and os.path.isdir(p):
            shutil.rmtree(p)
    for name in os.listdir(dump_dir):
        if name.startswith("chunk-") or name in ("index.json", "draft_reference.bin"):
            os.remove(os.path.join(dump_dir, name))
    for name in os.listdir(temp_dir):
        shutil.move(os.path.join(temp_dir, name), os.path.join(dump_dir, name))
    os.rmdir(temp_dir)
    print("Merge complete: %d chunks, %d records." % (len(chunk_meta), total_recs))


def parse_server_log(log_path):
    """Parse 'Done ·' performance lines from the server log."""
    results = []
    if not os.path.exists(log_path):
        return results
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "Done ·" not in line:
                continue
            m_out = re.search(r"output ([\d,]+)", line)
            m_ttft = re.search(r"TTFT ([\d.]+)s", line)
            m_tgs = re.search(r"([\d.]+) tok/s", line)
            m_tpc = re.search(r"([\d.]+) tok/cycle", line)
            results.append({
                "line": line.strip(),
                "output": int(m_out.group(1).replace(",", "")) if m_out else 0,
                "ttft_s": float(m_ttft.group(1)) if m_ttft else 0.0,
                "tgs": float(m_tgs.group(1)) if m_tgs else 0.0,
                "tok_per_cycle": float(m_tpc.group(1)) if m_tpc else 0.0,
            })
    return results


# ---------------------------------------------------------------------------
# Non-model self-test: exercises exactly the three testable parts named in R2.
# ---------------------------------------------------------------------------

def run_selftest():
    """Prompt loading + done-list resume + disk check. No server, no model."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print("=== collect80 selftest (non-model) %s ===" % stamp)
    root = os.path.join(DATA_DIR, "_selftest_%d" % os.getpid())
    try:
        # 1. prompt loading
        train = load_prompt_pool(TRAIN_PROMPTS)
        held = load_prompt_pool(HELD_PROMPTS)
        td, tt = pool_stats(train)
        hd, ht = pool_stats(held)
        print("[1] prompt loading: train=%d heldout=%d" % (len(train), len(held)))
        print("    train domains: %s" % json.dumps(td, sort_keys=True))
        print("    train user-turns: %s" % json.dumps(tt, sort_keys=True))
        print("    heldout domains: %s" % json.dumps(hd, sort_keys=True))
        print("    heldout user-turns: %s" % json.dumps(ht, sort_keys=True))
        assert len(train) >= 400 and len(held) == 60

        # 2. done-list resume, using a scratch done-file under draft-ft80
        os.makedirs(root, exist_ok=True)
        done_file = os.path.join(root, "done_selftest.jsonl")
        for rec in [
            {"id": train[0]["id"], "output_tokens": 411},
            {"id": train[3]["id"], "output_tokens": 289},
        ]:
            with open(done_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        done_ids, total_tokens = load_done(done_file)
        remaining = select_prompts(train, done_ids, 0)
        todo = select_prompts(train, done_ids, 5)
        assert done_ids == {train[0]["id"], train[3]["id"]}
        assert total_tokens == 700
        assert len(remaining) == len(train) - 2
        assert all(p["id"] not in done_ids for p in remaining)
        assert len(todo) == 5 and all(p["id"] not in done_ids for p in todo)
        print("[2] done-list resume: ids=%d tokens=%d remaining=%d next5=%s ok" %
              (len(done_ids), total_tokens, len(remaining), [p["id"] for p in todo]))

        # 3. disk check: real measurement, then prove the abort path fires
        info = check_disk_space(os.path.join(DATA_DIR, "data", "train"))
        print("[3] disk check: free=%.3f GiB dump=%.3f GiB -> ok" %
              (info["free_gib"], info["dump_gib"]))
        aborted = False
        try:
            check_disk_space(os.path.join(DATA_DIR, "data", "train"), min_free_gb=1e9)
        except DiskSpaceError as e:
            aborted = True
            print("    abort path fires as expected: %s" % e)
        assert aborted, "disk-space abort did not fire"
        print("=== SELFTEST OK ===")
        return 0
    finally:
        if os.path.isdir(root):
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Real collection
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Spec 80 DFlash2 data collector.")
    p.add_argument("--set-name", dest="set_name", choices=("train", "heldout"), default="train",
                   help="train pool (300k stop) or the 60 held-out prompts (separate dump)")
    p.add_argument("--set", dest="set_name", choices=("train", "heldout"), help=argparse.SUPPRESS)
    p.add_argument("--smoke", action="store_true", help="collect 3 prompts into separate smoke paths")
    p.add_argument("--selftest", action="store_true", help="non-model checks only; no server or model")
    p.add_argument("--prompts", default=None, help="override prompt JSONL path")
    p.add_argument("--dump-dir", default=None, help="override SPDF/SPDR dump directory")
    p.add_argument("--done-file", default=None, help="override done-list JSONL path")
    p.add_argument("--server-log", default=None, help="override server log path")
    p.add_argument("--max-tokens", type=int, default=1024, help="max generated tokens per user turn")
    p.add_argument("--target-tokens", type=int, default=None,
                   help="stop after this many decode tokens (default 300000 train, 0 heldout/smoke)")
    p.add_argument("--limit-prompts", type=int, default=0, help="run at most N prompts (0 = all)")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--binary", default=BINARY)
    p.add_argument("--python", default=PYTHON, help="Splash venv python that runs server.server")
    p.add_argument("--server-src", default=SERVER_SRC, help="directory containing the server/ package")
    p.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    p.add_argument("--data-budget-gb", type=float, default=DATA_BUDGET_GB)
    args = p.parse_args(argv)

    if args.selftest:
        return run_selftest()

    paths = resolve_paths(args)
    print("run=%s prompts=%s dump=%s done=%s" %
          (paths["label"], paths["prompts_path"], paths["dump_dir"], paths["done_file"]))
    print("target=%d tokens; max_tokens=%d; limit=%d" %
          (paths["target_tokens"], args.max_tokens, paths["limit"]))

    # Disk abort BEFORE writing anything or starting the server.
    try:
        info = check_disk_space(paths["dump_dir"], args.min_free_gb, args.data_budget_gb)
    except DiskSpaceError as e:
        print("ABORT (disk): %s" % e, file=sys.stderr)
        return 3
    print("disk: %.3f GiB free, %.3f GiB already in dump." % (info["free_gib"], info["dump_gib"]))

    os.makedirs(os.path.dirname(paths["done_file"]), exist_ok=True)
    os.makedirs(paths["dump_dir"], exist_ok=True)

    done_ids, total_tokens = load_done(paths["done_file"])
    print("Loaded %d previously completed prompts (%d decode tokens)." % (len(done_ids), total_tokens))
    all_prompts = load_prompt_pool(paths["prompts_path"])
    print("Total prompts in pool: %d" % len(all_prompts))
    todo = select_prompts(all_prompts, done_ids, paths["limit"])
    if not todo:
        print("All requested prompts already completed! Nothing to run.")
        return 0
    print("Prompts remaining to run in this invocation: %d" % len(todo))

    stash_existing_dump(paths["dump_dir"])

    env = dict(os.environ)
    env.update(BASE_ENV)
    env["SPLASH_DRAFT_DUMP"] = paths["dump_dir"]
    env["SPLASH_DRAFT_DUMP_PREFILL"] = "1"
    env["SPLASH_DRAFT_DUMP_TOPK"] = "32"
    env["SPLASH_DRAFT_DUMP_DRAFT"] = "1"
    env["SPLASH_DRAFT_DUMP_LIMIT_BYTES"] = str(ENGINE_DUMP_LIMIT_BYTES)
    env["PYTHONPATH"] = args.server_src

    server_args = [
        args.python, "-m", "server.server", MODEL_DIR,
        "--model", MODEL_ID,
        "--port", str(args.port),
        "--binary", args.binary,
        "--expert-memory", "9200M",
        "--ple-memory", "25165824",
        "--max-context", "8192",
        "--kv-format", "int8",
        "--state-format", "fp32",
        "--verify-rows", "auto",
    ]
    print("Starting engine server (binary %s) on port %d..." % (args.binary, args.port))
    log_file = open(paths["server_log"], "w", encoding="utf-8")
    srv = subprocess.Popen(server_args, cwd=args.server_src, env=env,
                           stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
    rc = 0
    try:
        wait_ready(args.port, timeout=300)
        with open(paths["server_log"], "r", encoding="utf-8", errors="replace") as f:
            if "Address already in use" in f.read():
                raise RuntimeError("Server reported 'Address already in use' on port %d" % args.port)

        for idx, prompt in enumerate(todo, 1):
            check_disk_space(paths["dump_dir"], args.min_free_gb, args.data_budget_gb)
            p_id = prompt["id"]
            p_domain = prompt.get("domain", "unknown")
            user_turns = [m["content"] for m in prompt["messages"] if m["role"] == "user"]
            print("\n[%d/%d] Prompt %s (%s, %d turn%s)" %
                  (idx, len(todo), p_id, p_domain, len(user_turns),
                   "s" if len(user_turns) > 1 else ""))
            history, prompt_tokens, prompt_wall = [], 0, 0.0
            for turn_idx, user_text in enumerate(user_turns, 1):
                history.append({"role": "user", "content": user_text})
                seed = 42 + idx * 100 + turn_idx
                t0 = time.monotonic()
                try:
                    reply, ttft, gen, completion_tokens = send_chat_completion(
                        history, args.max_tokens, seed, args.port)
                except Exception as e:
                    print("  Error on turn %d: %s" % (turn_idx, e))
                    raise
                wall = time.monotonic() - t0
                prompt_tokens += completion_tokens
                prompt_wall += wall
                tgs = completion_tokens / max(1e-4, gen)
                print("  Turn %d/%d: %d tokens in %.1fs (TTFT %.2fs, %.1f tok/s)" %
                      (turn_idx, len(user_turns), completion_tokens, wall, ttft, tgs))
                history.append({"role": "assistant", "content": reply})

            total_tokens += prompt_tokens
            with open(paths["done_file"], "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "id": p_id, "domain": p_domain, "turns": len(user_turns),
                    "output_tokens": prompt_tokens, "wall_s": round(prompt_wall, 2),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }) + "\n")
            print("Prompt %s finished: %d tokens (Total: %d/%d)" %
                  (p_id, prompt_tokens, total_tokens, paths["target_tokens"]))
            if paths["target_tokens"] > 0 and total_tokens >= paths["target_tokens"]:
                print("Target token budget reached (%d >= %d). Stopping." %
                      (total_tokens, paths["target_tokens"]))
                break
    except DiskSpaceError as e:
        print("ABORT (disk): %s" % e, file=sys.stderr)
        rc = 3
    except Exception as e:
        print("ERROR: %s" % e, file=sys.stderr)
        rc = 1
    finally:
        print("\nShutting down engine server (SIGTERM)...")
        try:
            os.killpg(srv.pid, signal.SIGTERM)
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
            srv.wait(timeout=10)
        except Exception as e:
            print("Error during shutdown: %s" % e)
        finally:
            log_file.close()

    subprocess.run(["pkill", "-f", "^" + args.binary], capture_output=True)
    merge_stashes(paths["dump_dir"])
    if rc == 0:
        lines = parse_server_log(paths["server_log"])
        if lines:
            tot = sum(d["output"] for d in lines)
            wtd = sum(d["output"] for d in lines if d["tgs"] > 0) / max(
                1e-9, sum(d["output"] / d["tgs"] for d in lines if d["tgs"] > 0))
            print("\n============ COLLECTION SUMMARY (%s) ============" % paths["label"])
            print("Requests this session: %d" % len(lines))
            print("Decode output tokens: %d" % tot)
            print("Token-weighted speed: %.2f tok/s" % wtd)
            print("==================================================")
    return rc


if __name__ == "__main__":
    sys.exit(main())
