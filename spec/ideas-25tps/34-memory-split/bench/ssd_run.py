#!/usr/bin/env python3
"""SSD stall probe: runs the stack harness (splash-stack-wins/bench/stack_ab.py) against the
agent/gpu-diet worktree binary. usage: ssd_run.py <arm> <reps> <outdir>
Arms come from stack_ab.ARMS (c = packed+lookahead, the stack config; a = GGUF baseline)."""
import os, sys, json, time, statistics
sys.path.insert(0, os.path.expanduser("~/.kaplumba/dev/wt-stack/spec/splash-stack-wins/bench"))
import stack_ab as S

WT = os.path.expanduser("~/.kaplumba/dev/wt-stack")
S.ROOT = WT
S.BINARY = os.environ.get("MS_BINARY", WT + "/build/splash")

import subprocess as _sp
_Popen = _sp.Popen
def _popen(args, *a, **k):
    env = k.get("env") or {}
    if env.get("MS_EXPERT_MEMORY"):
        args = [env["MS_EXPERT_MEMORY"] if x == "9200M" else x for x in args]
    return _Popen(args, *a, **k)
_sp.Popen = _popen

def run(arm, rep, outroot, extra=None):
    d = os.path.join(outroot, f"{arm}_{rep}")
    def work(before):
        t0 = time.time()
        e, payload = S.request(S.PROSE, 1024, sampled=True, seed=42)
        after = S.status()
        os.makedirs(d, exist_ok=True)
        json.dump(before, open(d + "/status-before.json", "w"))
        json.dump(after, open(d + "/status-after.json", "w"))
        open(d + "/out.sse", "wb").write(payload)
        mb, ma = before["metrics"], after["metrics"]
        tok = ma["decode_output_tokens"] - mb["decode_output_tokens"]
        wall = ma["decode_wall_ms"] - mb["decode_wall_ms"]
        return dict(arm=arm, rep=rep, tgs=round(tok / wall * 1000, 2), tok=tok, wall_ms=round(wall, 1),
                    client_s=round(time.time() - t0, 1), dir=d)
    return S.serve(arm, d, extra or {}, work)

if __name__ == "__main__":
    # usage: ssd_run.py <arm> <reps> <outdir> [KEY=VAL ...]  (extra env overrides the arm)
    arm, reps, outroot = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    extra = dict(kv.split("=", 1) for kv in sys.argv[4:])
    os.makedirs(outroot, exist_ok=True)
    for r in range(1, reps + 1):
        res = run(arm, r, outroot, extra)
        print("RUN", json.dumps(res), flush=True)
