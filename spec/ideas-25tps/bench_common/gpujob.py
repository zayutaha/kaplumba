#!/usr/bin/env python3
"""Run a GPU microbenchmark or engine build under the shared model lock (modellock), so it never overlaps a model run.
usage: python3 gpujob.py <who> -- <command ...>
NEVER wrap the engine/server itself with this: the harness (run.py/ident.py) takes the lock for those."""
import sys, subprocess, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modellock
a = sys.argv[1:]
if len(a) < 3 or a[1] != "--": sys.exit("usage: gpujob.py <who> -- <command ...>")
if any("serve-native" in x or "server.server" in x for x in a[2:]): sys.exit("gpujob: refusing to wrap a model process")
modellock.acquire(who="gpujob " + a[0])
try: rc = subprocess.call(a[2:])
finally: modellock.release()
sys.exit(rc)
