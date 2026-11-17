"""One model process on this Mac at a time, across every harness (coordinator, agents, worktrees).
The Splash engine has no single-instance lock, and polling `pgrep serve-native` races: on 2026-11-16 two harnesses
both saw "free" in the same second, loaded two models into 24 GB and hung the machine.
acquire() takes an exclusive flock on ~/.kaplumba/model-run.lock (held by the harness process, close-on-exec, so the
server child never holds it; released by release() or when the harness exits), then waits for any stray serve-native
(one not started under the lock) to exit and settle."""
import fcntl, os, subprocess, time
PATH = os.path.expanduser("~/.kaplumba/model-run.lock")
_fd = None
def _stray(): return subprocess.run("pgrep -f '^[^ ]*/splash serve-native' >/dev/null", shell=True).returncode == 0
def acquire(limit=2700, who="", runner=False):
    global _fd
    if _fd is not None: return
    if os.environ.get("GPURUNNER_JOB") == "1": return   # the single GPU runner holds the lock for this job
    if not runner: raise RuntimeError("model/GPU runs must go through bench_common/gpujob.py (the single GPU runner)")
    fd = os.open(PATH, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644); t0 = time.time(); said = False
    while True:
        try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); break
        except BlockingIOError:
            if time.time() - t0 > limit: os.close(fd); raise RuntimeError("model lock busy for > %d s: %s" % (limit, open(PATH).read().strip()))
            if not said: print("model lock held by: %s; waiting" % open(PATH).read().strip(), flush=True); said = True
            time.sleep(5)
    while _stray():   # a model process not started under the lock
        if time.time() - t0 > limit: fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd); raise RuntimeError("stray serve-native for > %d s" % limit)
        print("stray serve-native running; waiting 20s", flush=True); time.sleep(20)
        if not _stray(): time.sleep(15)   # let it return its memory
    os.ftruncate(fd, 0); os.write(fd, ("pid %d %s %s\n" % (os.getpid(), who, time.strftime("%H:%M:%S"))).encode()); _fd = fd
def release(runner=False):
    global _fd
    if os.environ.get("GPURUNNER_JOB") == "1": return
    if _fd is None: return
    fcntl.flock(_fd, fcntl.LOCK_UN); os.close(_fd); _fd = None

PRESSURE_MARKS = ("system pressure critical", "not enough free memory")   # memory only: other bootstrap failures (e.g. "not finite") are real results
def pressure_failed(log_path):
    """True when the server log shows the loader hit memory pressure: the caller must kill the server at once,
    never let it retry (2026-11-17 08:16: retries under 'system pressure critical' froze the Mac)."""
    try: text = open(log_path, errors="replace").read()
    except OSError: return False
    return any(m in text for m in PRESSURE_MARKS)
