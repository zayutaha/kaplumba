#!/usr/bin/env python3
"""SC117 benchmark harness (T3a): interleaved arms, streaming metrics, gate & identity."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import http.client
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

DEFAULT_PORT = 19117
DEFAULT_MAX_TOKENS = 768
MIN_COMPLETION_TOKENS = 512
GATE_DECODE_TPS = 30.0
READY_TIMEOUT_S = 900.0
EX_TEMPFAIL = 75
GUARD_BYTES = 18 * 2**30  # mandatory per-process 18 GiB guard (AGENTS.md §10)

DEFAULT_PYTHON_CANDIDATES = (
    "~/.kaplumba/studio-runtime/python/bin/python3",
)
DEFAULT_STUDIO_BINARY = "~/.kaplumba/bin/stack-s110/splash"
DEFAULT_RESOLVED_DIR = "~/Library/Application Support/Splash/models/.resolved"
DEFAULT_PROMPTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts.json")

GREEDY_PARAMS = {"temperature": 0.0, "top_k": 1, "top_p": 1.0}
SAMPLED_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}


class LockBusyError(RuntimeError):
    """Raised when the engine exits with code 75 (lock busy)."""


@dataclass(frozen=True)
class ArmConfig:
    name: str
    selection_hash: str
    env: dict[str, str] = field(default_factory=dict)

    @property
    def model_id(self) -> str:
        return f"local/sc117-{self.name.lower()}"


def parse_arm_spec(spec: str) -> ArmConfig:
    """Parse NAME=HASH[:ENV=VAL,...] into an ArmConfig."""
    if "=" not in spec:
        raise ValueError(f"Invalid arm spec {spec!r}: expected NAME=HASH[:ENV=VAL,...]")
    name, rest = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Invalid arm spec {spec!r}: empty arm name")
    if ":" in rest:
        hash_part, env_str = rest.split(":", 1)
    else:
        hash_part, env_str = rest, ""
    hash_part = hash_part.strip()
    if not hash_part:
        raise ValueError(f"Invalid arm spec {spec!r}: empty selection hash")
    env: dict[str, str] = {}
    if env_str:
        for item in env_str.split(","):
            if "=" not in item:
                raise ValueError(f"Invalid env pair {item!r} in arm {name!r}: expected KEY=VAL")
            k, v = item.split("=", 1)
            k = k.strip()
            if not k:
                raise ValueError(f"Empty env key in arm {name!r}")
            env[k] = v
    return ArmConfig(name=name, selection_hash=hash_part, env=env)


def resolve_selection_path(hash_or_path: str) -> str:
    """Resolve a selection hash to its .resolved path unless already a path."""
    if "/" in hash_or_path:
        return os.path.expanduser(hash_or_path)
    return os.path.join(os.path.expanduser(DEFAULT_RESOLVED_DIR), hash_or_path)


def default_python_bin() -> str:
    """Return the sc117 wrapper python path if present, else the installed Studio wrapper."""
    for candidate in DEFAULT_PYTHON_CANDIDATES:
        expanded = os.path.expanduser(candidate)
        if os.path.exists(expanded):
            return expanded
    return os.path.expanduser(DEFAULT_PYTHON_CANDIDATES[0])


def build_server_command(
    arm: ArmConfig,
    port: int = DEFAULT_PORT,
    python_bin: str | None = None,
    studio_binary: str | None = None,
    base_env: dict[str, str] | None = None,
    kv_format: str = "bf16",
    max_context: str = "65536",
) -> tuple[list[str], dict[str, str]]:
    """Build exact Studio-compatible server command and environment for an arm."""
    py = os.path.expanduser(python_bin) if python_bin else default_python_bin()
    binary = os.path.expanduser(studio_binary or DEFAULT_STUDIO_BINARY)
    selection = resolve_selection_path(arm.selection_hash)
    cmd = [
        py,
        "-m",
        "server.server",
        selection,
        "--model",
        arm.model_id,
        "--port",
        str(port),
        "--binary",
        binary,
        "--max-memory",
        "17G",
        "--max-context",
        max_context,
        "--kv-format",
        kv_format,
        "--verify-rows",
        "auto",
        "--max-cache-disk",
        "4G",
        "--expert-memory",
        "8G",
        "--max-concurrent-requests",
        "2",
        "--idle-release",
        "off",
    ]
    env = dict(os.environ if base_env is None else base_env)
    env.update(arm.env)
    return cmd, env


def build_chat_body(
    model_id: str,
    prompt_text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    sampled: bool = False,
    seed: int = 42,
) -> dict:
    """Construct /v1/chat/completions streaming payload with thinking disabled."""
    params = dict(SAMPLED_PARAMS, seed=seed) if sampled else dict(GREEDY_PARAMS)
    return {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        **params,
    }


def compute_request_metrics(
    prompt_tokens: int,
    completion_tokens: int,
    t_req: float,
    t_first_chunk: float | None,
    t_last_chunk: float | None,
    text: str,
    finish_reason: str | None,
    min_tokens: int = MIN_COMPLETION_TOKENS,
) -> dict:
    """Compute TTFT, pp/s, decode tok/s, e2e tok/s, MD5, and completeness."""
    ttft_s = (t_first_chunk - t_req) if t_first_chunk is not None else 0.0
    pp_s = (prompt_tokens / ttft_s) if ttft_s > 0 and prompt_tokens > 0 else 0.0

    if (
        completion_tokens > 1
        and t_first_chunk is not None
        and t_last_chunk is not None
        and t_last_chunk > t_first_chunk
    ):
        decode_s = t_last_chunk - t_first_chunk
        decode_tok_s = (completion_tokens - 1) / decode_s
    else:
        decode_s = 0.0
        decode_tok_s = 0.0

    e2e_s = (t_last_chunk - t_req) if t_last_chunk is not None and t_last_chunk > t_req else 0.0
    e2e_tok_s = (completion_tokens / e2e_s) if e2e_s > 0 else 0.0

    complete = completion_tokens >= min_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "pp_s": pp_s,
        "decode_s": decode_s,
        "decode_tok_s": decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "text_md5": hashlib.md5(text.encode("utf-8")).hexdigest(),
        "finish_reason": finish_reason,
        "complete": complete,
        "status": "OK" if complete else "INCOMPLETE",
    }


def stream_chat(
    port: int,
    body: dict,
    conn_factory=None,
    clock=time.monotonic,
    min_tokens: int = MIN_COMPLETION_TOKENS,
) -> dict:
    """Send a streaming chat completion request and return text + timing metrics."""
    conn = (
        conn_factory("127.0.0.1", port, timeout=1800)
        if conn_factory is not None
        else http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    )
    text_parts: list[str] = []
    t_first: float | None = None
    t_last: float | None = None
    finish_reason: str | None = None
    prompt_tokens = 0
    completion_tokens = 0
    t_req = clock()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_body = resp.read().decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {resp.status}: {err_body[:400]}")
        while True:
            raw = resp.fp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if "error" in ev:
                raise RuntimeError(f"Stream error: {ev['error']}")
            for ch in ev.get("choices", []):
                delta = ch.get("delta") or {}
                content = delta.get("content")
                if content:
                    now = clock()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    text_parts.append(content)
                if ch.get("finish_reason") is not None:
                    finish_reason = ch["finish_reason"]
            usage = ev.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
    finally:
        conn.close()

    text = "".join(text_parts)
    metrics = compute_request_metrics(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        t_req=t_req,
        t_first_chunk=t_first,
        t_last_chunk=t_last,
        text=text,
        finish_reason=finish_reason,
        min_tokens=min_tokens,
    )
    metrics["text"] = text
    return metrics


def parse_footprint(text: str) -> dict[str, int]:
    """Parse `footprint -p PID -f bytes --noCategories` output."""
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(phys_footprint(?:_peak)?)\s*:\s*(\d+)", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def find_engine_pids(run_fn=subprocess.run) -> list[str]:
    """Return PIDs matching `splash serve-native`."""
    res = run_fn(
        ["pgrep", "-f", "^[^ ]*/splash serve-native"],
        capture_output=True,
        text=True,
    )
    return [p.strip() for p in res.stdout.splitlines() if p.strip()]


def read_footprint(pids: list[str], run_fn=subprocess.run) -> dict[str, int]:
    """Read max phys_footprint and phys_footprint_peak across engine PIDs."""
    cur_max = 0
    peak_max = 0
    for pid in pids:
        res = run_fn(
            ["footprint", "-p", str(pid), "-f", "bytes", "--noCategories"],
            capture_output=True,
            text=True,
        )
        parsed = parse_footprint(res.stdout)
        cur_max = max(cur_max, parsed.get("phys_footprint", 0))
        peak_max = max(peak_max, parsed.get("phys_footprint_peak", 0))
    return {"phys_footprint": cur_max, "phys_footprint_peak": peak_max}


def fetch_status(port: int, urlopen_fn=urllib.request.urlopen) -> dict:
    """GET /status JSON from the running server."""
    with urlopen_fn(f"http://127.0.0.1:{port}/status", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_vm_swap(run_fn=subprocess.run) -> str:
    res = run_fn(["sysctl", "vm.swapusage"], capture_output=True, text=True)
    return res.stdout.strip()


def read_memory_pressure(run_fn=subprocess.run) -> str:
    res = run_fn(["memory_pressure", "-Q"], capture_output=True, text=True)
    return res.stdout.strip()


def start_server(
    cmd: list[str],
    env: dict[str, str],
    log_path: str,
    popen_fn=subprocess.Popen,
):
    """Launch the backend server in its own session with cwd='/' and stdin=/dev/null."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    proc = popen_fn(
        cmd,
        cwd="/",
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc, log_file


def stop_server(proc, timeout: float = 60.0, killpg_fn=os.killpg) -> None:
    """Terminate only the process group started by this harness."""
    if proc is None or proc.poll() is not None:
        return
    killpg_fn(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        killpg_fn(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)


def wait_for_ready(
    port: int,
    proc,
    log_path: str,
    timeout: float = READY_TIMEOUT_S,
    status_fn=None,
    sleep_fn=time.sleep,
    clock=time.monotonic,
) -> dict:
    """Poll /status until ready; abort immediately on exit 75 (lock busy) or crash."""
    status_fn = status_fn or (lambda p: fetch_status(p))
    deadline = clock() + timeout
    while True:
        rc = proc.poll()
        if rc is not None:
            if rc == EX_TEMPFAIL:
                raise LockBusyError(f"Engine exited with code {EX_TEMPFAIL} (lock busy); aborting.")
            tail = ""
            if log_path and os.path.exists(log_path):
                with open(log_path, errors="replace") as fh:
                    tail = fh.read()[-800:]
            raise RuntimeError(f"Server exited early with code {rc}: {tail}")
        try:
            st = status_fn(port)
            if st.get("ready"):
                return st
        except Exception:
            pass
        if clock() >= deadline:
            raise TimeoutError(f"Server not ready within {timeout}s")
        sleep_fn(0.5)


def compute_stats(values: list[float]) -> dict[str, float]:
    """Return median, min, max, and spread for a non-empty list of numbers."""
    if not values:
        raise ValueError("compute_stats requires at least one value")
    lo = min(values)
    hi = max(values)
    return {
        "median": statistics.median(values),
        "min": lo,
        "max": hi,
        "spread": hi - lo,
    }


def evaluate_gate(
    records: list[dict],
    threshold: float = GATE_DECODE_TPS,
    min_tokens: int = MIN_COMPLETION_TOKENS,
) -> dict:
    """PASS iff every timed record is complete (>= min_tokens) and >= threshold tok/s."""
    if not records:
        return {
            "passed": False,
            "status": "FAIL",
            "total": 0,
            "failures": [{"reason": "no_records"}],
        }
    failures: list[dict] = []
    for rec in records:
        tokens = int(rec.get("completion_tokens", 0))
        rate = float(rec.get("decode_tok_s", 0.0))
        reasons: list[str] = []
        if tokens < min_tokens:
            reasons.append("INCOMPLETE")
        if rate < threshold:
            reasons.append(f"BELOW_{threshold}")
        if reasons:
            failures.append(
                {
                    "arm": rec.get("arm"),
                    "round": rec.get("round"),
                    "prompt_id": rec.get("prompt_id"),
                    "completion_tokens": tokens,
                    "decode_tok_s": rate,
                    "reasons": reasons,
                }
            )
    passed = len(failures) == 0
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "total": len(records),
        "failures": failures,
    }


def compare_identity(records: list[dict], reference_arm: str | None = None) -> dict:
    """Compare text_md5 per prompt_id across arms against a reference arm."""
    if not records:
        return {"status": "MATCH", "reference_arm": reference_arm, "prompts": {}}
    arms = list(dict.fromkeys(r["arm"] for r in records))
    ref = reference_arm
    if ref is None:
        for r in records:
            if "target-only" in r.get("arm", "").lower() or "target_only" in r.get("arm", "").lower():
                ref = r["arm"]
                break
        if ref is None:
            ref = arms[0]

    by_prompt: dict[str, dict[str, set[str]]] = {}
    for r in records:
        pid = r["prompt_id"]
        arm = r["arm"]
        by_prompt.setdefault(pid, {}).setdefault(arm, set()).add(r["text_md5"])

    prompt_results: dict[str, dict] = {}
    any_diff = False
    for pid, arm_hashes in by_prompt.items():
        ref_hashes = arm_hashes.get(ref, set())
        all_hashes = set().union(*arm_hashes.values())
        match = len(ref_hashes) == 1 and all_hashes == ref_hashes
        if not match:
            any_diff = True
        prompt_results[pid] = {
            "status": "MATCH" if match else "DIFF",
            "hashes_by_arm": {a: sorted(h) for a, h in arm_hashes.items()},
        }
    return {
        "status": "DIFF" if any_diff else "MATCH",
        "reference_arm": ref,
        "prompts": prompt_results,
    }


def rotate_prompts(prompts: list[dict], round_idx: int) -> list[dict]:
    """Rotate prompt order by round index."""
    if not prompts:
        return []
    k = round_idx % len(prompts)
    return prompts[k:] + prompts[:k]


def load_prompts(path: str, selection: str) -> tuple[dict, list[dict]]:
    """Load warmup prompt and requested prompt set (timed|heldout|all)."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    warmup = data["warmup"]
    if selection == "timed":
        prompts = list(data["timed"])
    elif selection == "heldout":
        prompts = list(data["heldout"])
    elif selection == "all":
        prompts = list(data["timed"]) + list(data["heldout"])
    else:
        raise ValueError(f"Unknown prompts selection: {selection!r}")
    return warmup, prompts


def format_summary_table(summary: dict) -> str:
    """Render a human-readable summary table of arm rates, spread, and gate."""
    lines = [
        f"{'ARM':14} {'N':>3} {'MEDIAN':>8} {'MIN':>8} {'MAX':>8} {'SPREAD':>8} {'GATE':>6}",
        "-" * 61,
    ]
    for arm_name, info in summary["arms"].items():
        st = info["decode_stats"]
        gate = info["gate"]["status"]
        lines.append(
            f"{arm_name:14} {info['count']:>3} "
            f"{st['median']:>8.2f} {st['min']:>8.2f} {st['max']:>8.2f} {st['spread']:>8.2f} {gate:>6}"
        )
    lines.append(f"OVERALL GATE: {summary['overall_gate']['status']}")
    if "identity" in summary and summary["identity"] is not None:
        lines.append(
            f"IDENTITY (ref={summary['identity']['reference_arm']}): {summary['identity']['status']}"
        )
    return "\n".join(lines)


def summarize_records(records: list[dict], check_identity: bool = False, reference_arm: str | None = None) -> dict:
    """Build summary dict with per-arm stats, per-arm gate, overall gate, and identity."""
    by_arm: dict[str, list[dict]] = {}
    for rec in records:
        by_arm.setdefault(rec["arm"], []).append(rec)

    arms_summary: dict[str, dict] = {}
    for arm_name, arm_recs in by_arm.items():
        rates = [float(r["decode_tok_s"]) for r in arm_recs]
        arms_summary[arm_name] = {
            "count": len(arm_recs),
            "rates": rates,
            "decode_stats": compute_stats(rates),
            "gate": evaluate_gate(arm_recs),
        }

    return {
        "arms": arms_summary,
        "overall_gate": evaluate_gate(records),
        "identity": compare_identity(records, reference_arm) if check_identity else None,
    }


def run_benchmark(args: argparse.Namespace) -> int:
    arms = [parse_arm_spec(s) for s in args.arms]
    if args.dry_run:
        for arm in arms:
            cmd, env = build_server_command(arm, port=args.port, python_bin=args.python, kv_format=args.kv_format, max_context=args.max_context, studio_binary=args.binary)
            print(f"[DRY-RUN] arm={arm.name} model={arm.model_id}")
            print(f"  cwd: /")
            print(f"  cmd: {' '.join(cmd)}")
            print(f"  extra_env: {json.dumps(arm.env, sort_keys=True)}")
        return 0

    warmup, base_prompts = load_prompts(args.prompts_file, args.prompts)
    os.makedirs(args.out, exist_ok=True)
    raw_path = os.path.join(args.out, "records.jsonl")
    sys_path = os.path.join(args.out, "sys_snapshots.jsonl")
    summary_path = os.path.join(args.out, "summary.json")

    active_proc = None
    active_log = None

    def _cleanup_handler(signum, _frame):
        stop_server(active_proc)
        if active_log is not None:
            active_log.close()
        raise SystemExit(128 + signum)

    prev_sigint = signal.signal(signal.SIGINT, _cleanup_handler)
    prev_sigterm = signal.signal(signal.SIGTERM, _cleanup_handler)

    all_records: list[dict] = []
    try:
        for round_idx in range(args.rounds):
            prompts = rotate_prompts(base_prompts, round_idx)
            for arm in arms:
                log_path = os.path.join(args.out, f"server_{arm.name}_r{round_idx}.log")
                cmd, env = build_server_command(arm, port=args.port, python_bin=args.python, kv_format=args.kv_format, max_context=args.max_context, studio_binary=args.binary)
                swap_before = read_vm_swap()
                pressure_before = read_memory_pressure()
                active_proc, active_log = start_server(cmd, env, log_path)
                try:
                    wait_for_ready(args.port, active_proc, log_path, timeout=args.timeout)
                    # Untimed warm-up
                    warm_body = build_chat_body(
                        arm.model_id,
                        warmup["prompt"],
                        max_tokens=32,
                        sampled=args.sampled,
                        seed=args.seed,
                    )
                    warm = stream_chat(args.port, warm_body, min_tokens=1)
                    if args.probe:
                        fp = read_footprint(find_engine_pids())
                        print(f"PROBE {arm.name} ready; warm-up {warm['completion_tokens']} tokens: {warm['text'][:80]!r}; footprint {fp}")
                        prompts = []

                    for prompt in prompts:
                        body = build_chat_body(
                            arm.model_id,
                            prompt["prompt"],
                            max_tokens=args.max_tokens,
                            sampled=args.sampled,
                            seed=args.seed,
                        )
                        m = stream_chat(args.port, body)
                        pids = find_engine_pids()
                        fp = read_footprint(pids)
                        status_snap = fetch_status(args.port)
                        rec = {
                            "round": round_idx,
                            "arm": arm.name,
                            "prompt_id": prompt["id"],
                            "category": prompt["category"],
                            "sampled": args.sampled,
                            **{k: v for k, v in m.items() if k != "text"},
                            "engine_pids": pids,
                            "footprint": fp,
                            "status_snapshot": status_snap,
                        }
                        with open(os.path.join(args.out, f"text_{arm.name}_r{round_idx}_{prompt['id']}.txt"), "w", encoding="utf-8") as fh:
                            fh.write(m["text"])
                        all_records.append(rec)
                        if fp["phys_footprint_peak"] > GUARD_BYTES or fp["phys_footprint"] > GUARD_BYTES:
                            raise RuntimeError(f"18 GiB guard exceeded: {fp}")
                        with open(raw_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
                finally:
                    stop_server(active_proc)
                    active_proc = None
                    if active_log is not None:
                        active_log.close()
                        active_log = None
                    swap_after = read_vm_swap()
                    pressure_after = read_memory_pressure()
                    with open(sys_path, "a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps(
                                {
                                    "round": round_idx,
                                    "arm": arm.name,
                                    "swap_before": swap_before,
                                    "swap_after": swap_after,
                                    "pressure_before": pressure_before,
                                    "pressure_after": pressure_after,
                                }
                            )
                            + "\n"
                        )
    except Exception as exc:  # keep partial results; report the abort honestly
        aborted = f"{type(exc).__name__}: {exc}"
        print(f"ABORTED: {aborted}", file=sys.stderr)
    else:
        aborted = None
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if not all_records:
        print("no records", file=sys.stderr)
        return 4 if aborted else (0 if args.probe else 3)
    summary = summarize_records(all_records, check_identity=args.identity, reference_arm=args.reference)
    summary["aborted"] = aborted
    if aborted:
        summary["overall_gate"] = {**summary["overall_gate"], "passed": False, "status": "FAIL"}
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(format_summary_table(summary))
    if aborted:
        print(f"ABORTED: {aborted}")
        return 4
    return 0 if summary["overall_gate"]["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sc117_bench.py")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run interleaved benchmark arms")
    run_p.add_argument(
        "--arms",
        nargs="+",
        required=True,
        help="Arm specs: NAME=HASH[:ENV=VAL,...]",
    )
    run_p.add_argument("--rounds", type=int, default=3)
    run_p.add_argument("--prompts", choices=("timed", "heldout", "all"), default="timed")
    run_p.add_argument("--prompts-file", default=DEFAULT_PROMPTS_PATH)
    run_p.add_argument("--out", required=True)
    run_p.add_argument("--identity", action="store_true")
    run_p.add_argument("--sampled", action="store_true")
    run_p.add_argument("--dry-run", action="store_true")
    run_p.add_argument("--port", type=int, default=DEFAULT_PORT)
    run_p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--timeout", type=float, default=READY_TIMEOUT_S)
    run_p.add_argument("--kv-format", default="bf16", help="Studio passes bf16")
    run_p.add_argument("--max-context", default="65536", help="Studio passes 65536")
    run_p.add_argument("--binary", default=None, help="engine passed as --binary (the SC117 wrapper replaces it with stack-s110)")
    run_p.add_argument("--probe", action="store_true", help="load + warm-up only")
    run_p.add_argument("--python", default=None, help="launcher wrapper (default: installed Studio wrapper)")
    run_p.add_argument("--reference", default=None, help="identity reference arm (e.g. the target-only arm)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_benchmark(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
