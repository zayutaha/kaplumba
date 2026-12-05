"""CPU-only: time Splash's own image preparation (decode + resize into the patch grid) and count image tokens.
Runs with the Splash runtime's venv python, imports the served images.py. No model, no live request, no lock needed.
Usage: ~/.kaplumba/splash-runtime/.venv/bin/python -I cpu_prepare.py FILE..."""
import sys, time, json
sys.path.insert(0, "/Users/zayaantaha/.kaplumba/studio-runtime")
from server import images as I
for path in sys.argv[1:]:
    payload = open(path, "rb").read()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter(); p = I.prepare_inkling(payload, I.MAX_PIXELS); ts.append((time.perf_counter() - t0) * 1000)
    print(json.dumps({"file": path.split("/")[-1], "bytes": len(payload), "prepare_ms_min": round(min(ts), 1), "prepare_ms_all": [round(x, 1) for x in ts],
                      "grid_h": p.grid_height, "grid_w": p.grid_width, "tokens": p.tokens,
                      "content_hw": [p.content_height, p.content_width]}), flush=True)
