import os, subprocess, sys, signal, time
sys.path.insert(0, "/private/tmp/splash-t1")
import five_theories as ft
tag = sys.argv[1]
M = {"A": ft.MODEL_DIR, "B": os.path.expanduser("~/.kaplumba/models/splash-iq3-defrag/root/.resolved/df8b34305bdfc565c86e56b347e27073f883a472b5601e6936ef4c6aa7184cf3")}[tag]
env = dict(os.environ); env.update(ft.BASE_ENV); env["SPLASH_EXPERT_READ_AHEAD"] = "off"; env["PYTHONPATH"] = ft.ROOT
args = [ft.PYTHON, "-m", "server.server", M, "--model", ft.MODEL_ID, "--port", str(ft.PORT), "--binary", ft.BINARY, "--expert-memory", "9200M", "--ple-memory", "25165824", "--max-context", "8192", "--kv-format", "int8", "--state-format", "fp32", "--verify-rows", "auto"]
srv = subprocess.Popen(["/usr/bin/lockf", "-k", "/private/tmp/claude-501/kaplumba-disk.lock"] + args, cwd=ft.ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
try:
    ft.wait_ready()
    pid = subprocess.run(["pgrep", "-f", "^" + ft.BINARY + " "], capture_output=True, text=True).stdout.split()[0]
    out = subprocess.run(["lsof", "-p", pid], capture_output=True, text=True).stdout
    for l in out.splitlines():
        if "gguf" in l: print(tag, l[:200])
finally:
    for p in subprocess.run(["pgrep", "-f", "^" + ft.PYTHON + " -m server.server"], capture_output=True, text=True).stdout.split(): os.kill(int(p), signal.SIGTERM)
    srv.wait(60)
