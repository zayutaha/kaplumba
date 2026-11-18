Small edit task. Work ONLY on the copy /Users/zayaantaha/.kaplumba/scratch/research/agy/r64/splash-chat (copy it from
splash-chat.orig in the same folder first). Do NOT edit ~/.kaplumba/bin/splash-chat. No builds, no model, no engine
binary, no gpujob, no git writes. No new hardware ideas.

Task (spec/ideas-25tps/62-faster-model-load T5): in start_server() the readiness loop polls /status every 2 s
(`time.sleep(2)` near line 81), so a ready engine can wait up to 2 s before splash-chat notices. Change it to poll every
0.1 s, keeping the existing behaviour otherwise (server-exit detection via srv.poll(), the dots/progress printing must
not print 20x more often: print progress at most every 2 s, and the "ready in Ns" message). Keep the change minimal.

Test (write test_poll.py next to it, run it with python3): start a fake HTTP server on a free port whose /status
returns {"ready": false} until T seconds after start and {"ready": true} after; import the copy's start_server/ready
logic (or extract the loop) and measure the detection delay. It must be <0.3 s for T=1.3 s and 3.7 s. Also show the
original (splash-chat.orig) has a delay of >0.5 s for T=1.3 s, so the test can fail. Write results to result.md
(diff, test output). Stop when done.

Second edit in the same copy: add "SPLASH_WARMUP_ALLOC_ONLY": "1" and "SPLASH_SKIP_COMPOSITE_WARMUP": "1" to the
ENGINE_ENV dict (keep all existing entries unchanged). Add a test in test_poll.py that imports the copy and asserts both
keys are "1" and that every other ENGINE_ENV entry equals splash-chat.orig's. Include the full diff in result.md.
