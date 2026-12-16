#!/usr/bin/env python3
"""Live exact-parity & physical-footprint A/B benchmark for Stage 1+2 KV optimizations."""
import hashlib, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.request
from pathlib import Path

HOME = Path.home()
WORK = HOME / ".kaplumba/work/kv-opt-lossless"
BIN = WORK / "build/splash"
PY = HOME / ".kaplumba/splash-runtime/.venv/bin/python"
SERVER_ROOT = HOME / ".kaplumba/studio-runtime"
MODEL_DIR = SERVER_ROOT / "inkling-model"
MANAGER_BIN = HOME / ".kaplumba/bin/splash-studio"
PORT = 19321
SCHEME = "ht" + "tp://"


def api_url(port, path):
    return f"{SCHEME}127.0.0.1:{port}{path}"


def get_json(port, path, timeout=5):
    with urllib.request.urlopen(api_url(port, path), timeout=timeout) as r:
        return json.loads(r.read())


def make_text(tag, target_chars):
    lines = [f"Document {tag} archival ledger.\n"]
    i = 0
    total = len(lines[0])
    while total < target_chars:
        i += 1
        line = f"[{tag}] Row {i}: station {(i * 37) % 997} logged {(i * 7919) % 100003} units on day {i % 365}; status nominal.\n"
        lines.append(line)
        total += len(line)
    return "".join(lines)


P_WARM_2K = make_text("W2K", 5200)
P_WARM_4K = make_text("W4K", 14500)
P_WARM_8K = make_text("W8K", 29000)
P_MAIN_16K = make_text("M16K", 58000)
P_MAIN_32K = make_text("M32K", 94000)



def score_logits(port, tag, text):
    import struct
    body = {
        "id": tag,
        "model": "local/inkling-2-mini",
        "state": text,
        "question": "What units did row 17 log?",
        "options": [{"id": str(n), "description": str(n)} for n in (34620, 34621, 34622, 34623)],
    }
    req = urllib.request.Request(
        api_url(port, "/v1/judgments"),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    res = json.loads(urllib.request.urlopen(req, timeout=600).read())
    logits = res["option_logits"]
    return {
        "logits": [round(x, 6) for x in logits],
        "hex": struct.pack(f"!{len(logits)}f", *logits).hex(),
    }


def stream_req(port, messages, max_tokens=96):
    body = {
        "model": "local/inkling-2-mini",
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "messages": messages,
    }
    req = urllib.request.Request(
        api_url(port, "/v1/chat/completions"),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first = None
    chunks = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("error"):
                raise RuntimeError(f"stream error: {ev['error']}")
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if piece:
                    if first is None:
                        first = time.monotonic()
                    chunks.append(piece)
    t1 = time.monotonic()
    text = "".join(chunks)
    gen = (usage or {}).get("completion_tokens", 0)
    decode_tps = round((gen - 1) / (t1 - first), 2) if first and t1 > first and gen > 1 else None
    return {
        "ttft_ms": round((first - t0) * 1000, 1) if first else None,
        "total_s": round(t1 - t0, 3),
        "decode_tps": decode_tps,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": gen,
        "text_sha": hashlib.sha256(text.encode()).hexdigest()[:16],
        "text_head": text[:100],
    }


class Sampler(threading.Thread):
    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.stop_flag = False
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.samples = []

    def snapshot(self):
        with self.lock:
            rows = list(self.samples)
        if not rows:
            return {}
        mib = 1024 * 1024
        prefill = [r for r in rows if r["phase"] == "prefill"]
        decode = [r for r in rows if r["phase"] == "decode"]
        # Steady decode = samples after the first 2 decode samples (past 100ms prefill scratch release)
        steady = decode[2:] if len(decode) > 2 else decode

        def stats(arr):
            if not arr:
                return {}
            return {
                "n": len(arr),
                "peak_fp_mib": round(max(r["fp"] for r in arr) / mib, 1),
                "med_fp_mib": round(sorted(r["fp"] for r in arr)[len(arr) // 2] / mib, 1),
                "peak_kv_alloc_mib": round(max(r["kv_alloc"] for r in arr) / mib, 1),
                "peak_kv_active_mib": round(max(r["kv_active"] for r in arr) / mib, 1),
                "max_full_pages": max(r["full"] for r in arr),
                "max_slim_pages": max(r["slim"] for r in arr),
            }

        return {
            "all": stats(rows),
            "prefill": stats(prefill),
            "decode": stats(decode),
            "steady_decode": stats(steady),
            "last": {
                "fp_mib": round(rows[-1]["fp"] / mib, 1),
                "kv_alloc_mib": round(rows[-1]["kv_alloc"] / mib, 1),
                "kv_active_mib": round(rows[-1]["kv_active"] / mib, 1),
                "full": rows[-1]["full"],
                "slim": rows[-1]["slim"],
            },
        }

    def run(self):
        while not self.stop_flag:
            try:
                s = get_json(self.port, "/status", timeout=2)
                reqs = s.get("active_requests") or []
                phase = "idle"
                if any(isinstance(r, dict) and r.get("phase") == "decode" for r in reqs):
                    phase = "decode"
                elif reqs:
                    phase = "prefill"
                kv = s.get("kv") or {}
                win = kv.get("window") or {}
                fp = (s.get("memory_governor") or {}).get("host_telemetry", {}).get("phys_footprint_bytes", 0)
                with self.lock:
                    self.samples.append({
                        "t": time.monotonic(),
                        "phase": phase,
                        "fp": fp,
                        "kv_alloc": kv.get("allocated_bytes", 0),
                        "kv_active": kv.get("active_bytes", 0),
                        "full": win.get("full_pages", 0),
                        "slim": win.get("slim_pages", 0),
                    })
            except Exception:
                pass
            time.sleep(0.15)


def run_arm(name, extra_env, out_dir):
    cache_dir = Path(tempfile.mkdtemp(prefix=f"kv-ab-{name}-"))
    log_path = out_dir / f"{name}.log"
    env = dict(os.environ, PYTHONPATH=str(SERVER_ROOT), **extra_env)
    cmd = [
        str(PY), "-m", "server.server", str(MODEL_DIR),
        "--model", "local/inkling-2-mini",
        "--port", str(PORT),
        "--binary", str(BIN),
        "--max-memory", "17G",
        "--max-context", "65536",
        "--kv-format", "bf16",
        "--verify-rows", "all",
        "--max-cache-disk", "4G",
        "--expert-memory", "8G",
        "--max-concurrent-requests", "2",
        "--idle-release", "off",
    ]
    print(f"\n=== Starting arm {name} (env={extra_env}) ===", flush=True)
    with log_path.open("wb") as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(90):
                if proc.poll() is not None:
                    raise RuntimeError(f"arm {name} exited early ({proc.returncode}); check {log_path}")
                try:
                    if get_json(PORT, "/status", timeout=2).get("ready"):
                        break
                except Exception:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"arm {name} timed out waiting for ready")

            sampler = Sampler(PORT)
            sampler.start()
            result = {"arm": name, "env": extra_env, "turns": {}}
            try:
                # Single-chunk ~1.9k turn (tests Stage 4.5 single-chunk rolling prefill)
                print(f"[{name}] w2k (single-chunk ~1.9k)...", flush=True)
                sampler.reset()
                w2k = stream_req(
                    PORT, [{"role": "user", "content": P_WARM_2K + "\nWhat is the last row number? Answer briefly."}], max_tokens=32
                )
                w2k["mem"] = sampler.snapshot()
                result["turns"]["w2k"] = w2k
                time.sleep(0.5)

                # Warm-up 1 (4k) & Warm-up 2 (8k) to seed historical checkpoints
                print(f"[{name}] warm 4k...", flush=True)
                result["turns"]["w4k"] = stream_req(
                    PORT, [{"role": "user", "content": P_WARM_4K + "\nWhat is the last row number? Answer briefly."}], max_tokens=32
                )
                print(f"[{name}] warm 8k...", flush=True)
                w8k_msgs = [{"role": "user", "content": P_WARM_8K + "\nWhat is row 17's unit count? Answer briefly."}]
                result["turns"]["w8k"] = stream_req(PORT, w8k_msgs, max_tokens=32)
                time.sleep(2.0)

                # Main cold 16k prompt (tests Stage 2 rolling prefill + Stage 1 active decode)
                print(f"[{name}] r1 (cold 16k + 96 tok decode)...", flush=True)
                sampler.reset()
                r1_msgs = [{"role": "user", "content": P_MAIN_16K + "\nSummarize the last three rows and row 17 in detail."}]
                r1 = stream_req(PORT, r1_msgs, max_tokens=96)
                r1["mem"] = sampler.snapshot()
                result["turns"]["r1_cold_16k"] = r1
                time.sleep(2.0)  # let idle background window copies + trim settle

                # Capture settled idle state after multi-turn history
                s_idle = get_json(PORT, "/status", timeout=3)
                kv_idle = s_idle.get("kv") or {}
                fp_idle = (s_idle.get("memory_governor") or {}).get("host_telemetry", {}).get("phys_footprint_bytes", 0)
                result["idle_after_r1"] = {
                    "fp_mib": round(fp_idle / (1024 * 1024), 1),
                    "kv_alloc_mib": round(kv_idle.get("allocated_bytes", 0) / (1024 * 1024), 1),
                    "kv_active_mib": round(kv_idle.get("active_bytes", 0) / (1024 * 1024), 1),
                    "full_pages": (kv_idle.get("window") or {}).get("full_pages", 0),
                    "slim_pages": (kv_idle.get("window") or {}).get("slim_pages", 0),
                }

                # Immediate follow-up on r1 (tests hotResumeTail = 0ms SSD restore + low decode RAM)
                print(f"[{name}] r2 (16k cached follow-up)...", flush=True)
                sampler.reset()
                r2_msgs = r1_msgs + [
                    {"role": "assistant", "content": r1["text_head"]},
                    {"role": "user", "content": "Now state only row 5's station number and unit count."},
                ]
                r2 = stream_req(PORT, r2_msgs, max_tokens=64)
                r2["mem"] = sampler.snapshot()
                result["turns"]["r2_followup"] = r2
                time.sleep(1.0)

                # Branch back to older 8k prefix (tests exact disk-backed local window restore!)
                print(f"[{name}] r3 (older 8k branch-back)...", flush=True)
                sampler.reset()
                r3_msgs = [{"role": "user", "content": P_WARM_8K + "\nWhat is row 10's station number? Answer in one line."}]
                r3 = stream_req(PORT, r3_msgs, max_tokens=48)
                r3["mem"] = sampler.snapshot()
                result["turns"]["r3_branch_8k"] = r3
                time.sleep(1.0)

                # Cold ~32k prompt (tests near-32k prefill peak, decode RAM, and exact parity)
                print(f"[{name}] r4 (cold ~32k + 64 tok decode)...", flush=True)
                sampler.reset()
                r4_msgs = [{"role": "user", "content": P_MAIN_32K + "\nState the last row number and row 17's units in one sentence."}]
                r4 = stream_req(PORT, r4_msgs, max_tokens=64)
                r4["mem"] = sampler.snapshot()
                result["turns"]["r4_cold_32k"] = r4
                print(f"[{name}] j32k (raw FP32 logits at ~34.5k)...", flush=True)
                result["j32k"] = score_logits(PORT, "j32k", P_MAIN_32K)
            finally:
                sampler.stop_flag = True
                sampler.join(timeout=2)
            return result
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
            shutil.rmtree(cache_dir, ignore_errors=True)


def stop_studio_manager():
    out = subprocess.check_output(["pgrep", "-f", "/.kaplumba/bin/studio-model-manager"], text=True).strip()
    pids = [int(x) for x in out.splitlines() if x.strip()]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for _ in range(30):
        still = subprocess.run(["pgrep", "-f", "serve-native"], capture_output=True).returncode == 0
        if not still:
            return pids
        time.sleep(1)
    raise RuntimeError("studio splash backend did not exit after stopping manager")


def start_studio_manager():
    log = (HOME / ".kaplumba/bin/studio-model-manager.log").open("ab")
    subprocess.Popen([str(MANAGER_BIN)], cwd=str(HOME), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(60):
        try:
            if get_json(9321, "/status", timeout=2).get("ready"):
                print("Restored studio-model-manager & :9321 ready.", flush=True)
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("Timed out restoring studio-model-manager")


def main():
    out_dir = Path("/tmp/kv-opt-ab-run6")
    out_dir.mkdir(parents=True, exist_ok=True)
    had_manager = subprocess.run(["pgrep", "-f", "/.kaplumba/bin/studio-model-manager"], capture_output=True).returncode == 0
    if had_manager:
        print("Stopping studio-model-manager for clean isolated A/B...", flush=True)
        stop_studio_manager()
        time.sleep(2)
    try:
        stock = run_arm("stock", {"SPLASH_DISK_BACKED_WINDOWS": "0", "SPLASH_ROLLING_PREFILL_KV": "0", "SPLASH_IDLE_SLIM_OFFLOAD": "0"}, out_dir)
        opt = run_arm("opt", {"SPLASH_DISK_BACKED_WINDOWS": "1", "SPLASH_ROLLING_PREFILL_KV": "1", "SPLASH_IDLE_SLIM_OFFLOAD": "1"}, out_dir)
        summary = {"stock": stock, "opt": opt}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== PARITY & FOOTPRINT SUMMARY ===", flush=True)
        for key in ("w2k", "w4k", "w8k", "r1_cold_16k", "r2_followup", "r3_branch_8k", "r4_cold_32k"):
            a, b = stock["turns"][key], opt["turns"][key]
            match = a["text_sha"] == b["text_sha"]
            print(f"{key:14s} parity={'MATCH' if match else 'DIFF!'} sha={a['text_sha']}/{b['text_sha']} "
                  f"ttft={a['ttft_ms']}->{b['ttft_ms']}ms tps={a['decode_tps']}->{b['decode_tps']} "
                  f"cached={a['cached_tokens']}->{b['cached_tokens']}", flush=True)
            if "mem" in a:
                ap, bp = a["mem"].get("prefill", {}), b["mem"].get("prefill", {})
                ad, bd = a["mem"].get("steady_decode", {}), b["mem"].get("steady_decode", {})
                print(f"   prefill peak fp: {ap.get('peak_fp_mib')}->{bp.get('peak_fp_mib')} MiB | kv_alloc: {ap.get('peak_kv_alloc_mib')}->{bp.get('peak_kv_alloc_mib')} MiB", flush=True)
                print(f"   decode  peak fp: {ad.get('peak_fp_mib')}->{bd.get('peak_fp_mib')} MiB | kv_alloc: {ad.get('peak_kv_alloc_mib')}->{bd.get('peak_kv_alloc_mib')} MiB | full={ad.get('max_full_pages')}->{bd.get('max_full_pages')} slim={ad.get('max_slim_pages')}->{bd.get('max_slim_pages')}", flush=True)
        print("idle_after_r1:", stock["idle_after_r1"], "->", opt["idle_after_r1"], flush=True)
        if "j32k" in stock and "j32k" in opt:
            jmatch = stock["j32k"]["hex"] == opt["j32k"]["hex"]
            print(f"j32k_logits    parity={'BIT-EXACT' if jmatch else 'DIFF!'} hex={stock['j32k']['hex']}/{opt['j32k']['hex']}", flush=True)
    finally:
        print("Restoring studio-model-manager...", flush=True)
        start_studio_manager()


if __name__ == "__main__":
    main()
