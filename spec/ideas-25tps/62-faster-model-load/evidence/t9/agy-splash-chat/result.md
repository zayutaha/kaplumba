# Readiness Polling & Engine Environment Optimization Results

## Overview

1. **Readiness Polling Interval Optimization**:
   In `start_server()`, the readiness polling loop now polls `/status` every 0.1s instead of every 2s, significantly reducing readiness detection delay while preserving server-exit detection via `srv.poll()`, printing progress dots at most every 2s (avoiding 20x output spam), and maintaining the "ready in Ns" completion message.
2. **ENGINE_ENV Additions**:
   Added `"SPLASH_WARMUP_ALLOC_ONLY": "1"` and `"SPLASH_SKIP_COMPOSITE_WARMUP": "1"` to `ENGINE_ENV` in `splash-chat`, keeping all existing configuration entries unchanged.
3. **Verification via `test_poll.py`**:
   - Asserts `ENGINE_ENV` updates and parity with `splash-chat.orig`.
   - Tests detection delay with a mock `/status` HTTP server on a dynamically assigned free port.
   - Demonstrates that `splash-chat.orig` suffers a detection delay of > 0.5s (measured ~0.705s) for $T = 1.3\text{s}$.
   - Demonstrates that `splash-chat` achieves a detection delay of < 0.3s for both $T = 1.3\text{s}$ (measured ~0.075s) and $T = 3.7\text{s}$ (measured ~0.049s).

---

## Full Diff

```diff
--- /Users/zayaantaha/.kaplumba/scratch/research/agy/r64/splash-chat.orig	2026-11-18 04:19:21
+++ /Users/zayaantaha/.kaplumba/scratch/research/agy/r64/splash-chat	2026-11-18 06:36:40
@@ -38,6 +38,7 @@
     "SPLASH_EXPERT_SLOTS_BY_LAYER": "optimal",
     # spec/ideas-25tps/42-ttft-gap: prefill rows/command = (min slots - 8)/10 = 5 instead of 2 (TTFT -30..-50%).
     "SPLASH_PREFILL_SLOT_MARGIN": "8",
+    "SPLASH_WARMUP_ALLOC_ONLY": "1", "SPLASH_SKIP_COMPOSITE_WARMUP": "1",
 }
 
 # Recommended sampling for Qwen3.8-Flash-Next (Unsloth model docs).
@@ -72,13 +73,16 @@
                            start_new_session=True)
     print(f"{DIM}loading model (log: {LOG}) ", end="", flush=True)
     t0 = time.time()
+    last_dot = t0
     while not ready(port):
         if srv.poll() is not None:
             print(RESET)
             sys.exit(f"server exited ({srv.returncode}). If another model run holds the lock, wait and retry. "
                      f"Tail of log:\n" + "".join(open(LOG).readlines()[-8:]))
-        print(".", end="", flush=True)
-        time.sleep(2)
+        if time.time() - last_dot >= 2:
+            print(".", end="", flush=True)
+            last_dot = time.time()
+        time.sleep(0.1)
     print(f" ready in {time.time() - t0:.0f}s{RESET}")
     return srv
 
```

---

## Test Execution Output

Command run: `python3 test_poll.py`

```text
test_engine_env (__main__.TestSplashChat)
Test ENGINE_ENV additions and parity with splash-chat.orig. ... 
[ENGINE_ENV Test] Verified SPLASH_WARMUP_ALLOC_ONLY=1 and SPLASH_SKIP_COMPOSITE_WARMUP=1
[ENGINE_ENV Test] All other 22 keys matched splash-chat.orig exactly
ok
test_poll_delay_copy_1_3s (__main__.TestSplashChat)
Verify copy detects ready in < 0.3s for T=1.3s. ... 
[Copy T=1.3s] elapsed=1.375s, target=1.3s, delay=0.075s, dots=0
               output: '\x1b[2mloading model (log: /dev/null)  ready in 1s\x1b[0m\n'
ok
test_poll_delay_copy_3_7s (__main__.TestSplashChat)
Verify copy detects ready in < 0.3s for T=3.7s. ... 
[Copy T=3.7s] elapsed=3.749s, target=3.7s, delay=0.049s, dots=1
               output: '\x1b[2mloading model (log: /dev/null) . ready in 4s\x1b[0m\n'
ok
test_poll_delay_orig_1_3s (__main__.TestSplashChat)
Show original splash-chat.orig has delay > 0.5s for T=1.3s. ... 
[Orig T=1.3s] elapsed=2.005s, target=1.3s, delay=0.705s, dots=1
               output: '\x1b[2mloading model (log: /dev/null) . ready in 2s\x1b[0m\n'
ok

----------------------------------------------------------------------
Ran 4 tests in 7.638s

OK
```
