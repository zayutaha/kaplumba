"""Usage: python3 reproduce.py /absolute/Splash-checkout /absolute/new-result-dir"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.request import Request, urlopen

# Import the frozen prompt generator and the installed launcher's environment.
common = Path(__file__).resolve().parents[3] / "ideas-25tps"
sys.path.insert(0, str(common / "58-prefill-800-exact/evidence/p2-r9b/model"))
import run as harness

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=False)
binary = root / "build/splash"
port = 19791
harness.PORT = port
read_usage = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
read_usage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]


def disk_bytes(pid):
    usage = ctypes.create_string_buffer(512)
    if read_usage(pid, 4, usage) != 0:
        raise OSError("proc_pid_rusage failed")
    return ctypes.c_uint64.from_buffer(usage, 144).value


def measure(pid):
    prompt = harness.paste(5000, 41) + "\n\nSummarize in three sentences what these excerpts are about."
    body = dict(model=harness.sc.MODEL_ID, messages=[dict(role="user", content=prompt)],
                max_tokens=48, seed=1, stream=True, stream_options=dict(include_usage=True),
                reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False),
                **harness.sc.PRESETS["greedy"])
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    initial = disk_bytes(pid)
    start_us = time.time_ns() // 1000
    start = time.monotonic()
    first = None
    chunks = []
    usage = {}
    with urlopen(req, timeout=300) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or delta.get("reasoning_content")
                if text:
                    if first is None:
                        first = time.monotonic() - start
                        first_us = time.time_ns() // 1000
                        read_to_first = disk_bytes(pid) - initial
                    chunks.append(text)
    answer = "".join(chunks)
    if first is None or usage.get("prompt_tokens") != 4788 or usage["prompt_tokens_details"]["cached_tokens"]:
        raise RuntimeError(f"unexpected benchmark request or empty answer: {usage}")
    return dict(start_us=start_us, first_us=first_us, usage=usage, ttft=first, end_to_end_pps=4788 / first, first_disk_bytes=read_to_first,
                output_md5=hashlib.md5(answer.encode()).hexdigest(),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())


env = {**os.environ, **harness.sc.ENGINE_ENV, "PYTHONPATH": str(root)}
args = [harness.sc.PY, "-m", "server.server", harness.sc.MODEL_DIR, "--model", harness.sc.MODEL_ID,
        "--port", str(port), "--binary", str(binary), "--expert-memory", "9200M",
        "--ple-memory", "25165824", "--max-context", "16384", "--state-format", "fp32", "--verify-rows", "all"]
with (out / "server.log").open("w") as log:
    server = subprocess.Popen(args, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError("server exited during load; see server.log")
            try:
                if harness.get("/status").get("ready"):
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("model load")
        pids = subprocess.check_output(["pgrep", "-P", str(server.pid), "-f", re.escape(str(binary)) + " serve-native"]).split()
        if len(pids) != 1:
            raise RuntimeError(f"expected one native child, found {pids}")
        result = measure(int(pids[0]))
        (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=90)
