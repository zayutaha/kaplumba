"""Spec 23 T1a: extract per-request token streams from draft-ft dumps. Reads dumps only; no model.
Output: ~/.kaplumba/scratch/prompt-lookup-23/{train200k,heldout}.npz with req,pos,tok,stage sorted by (req,pos).
"""
import json, os
import numpy as np

REC = 25880
ROOT = os.path.expanduser("~/.kaplumba/scratch/draft-ft")
SOURCES = {"train200k": f"{ROOT}/data200k/dump", "heldout": f"{ROOT}/ft4/heldout_dump"}
OUT = os.path.expanduser("~/.kaplumba/scratch/prompt-lookup-23")
DT = np.dtype({"names": ["req", "pos", "tok", "stage"], "formats": ["<u8", "<u8", "<u4", "<u2"],
               "offsets": [0, 8, 16, 20], "itemsize": REC})


def load(D):
    meta = json.load(open(os.path.join(D, "index.json")))
    assert meta["record_bytes"] == REC
    cols = {k: [] for k in ("req", "pos", "tok", "stage")}
    for c in meta["chunks"]:
        p = os.path.join(D, c["name"])
        n = (os.path.getsize(p) - 64) // REC
        a = np.memmap(p, dtype=DT, mode="r", offset=64, shape=(n,))
        for k in cols:
            cols[k].append(np.array(a[k]))
        del a
    return {k: np.concatenate(v) for k, v in cols.items()}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, D in SOURCES.items():
        r = load(D)
        o = np.lexsort((r["pos"], r["req"]))
        r = {k: v[o] for k, v in r.items()}
        keep = np.ones(len(o), bool)
        keep[1:] = (np.diff(r["req"]) != 0) | (np.diff(r["pos"]) != 0)  # drop duplicate (req,pos)
        r = {k: v[keep] for k, v in r.items()}
        np.savez(f"{OUT}/{name}.npz", **r)
        st, cnt = np.unique(r["stage"], return_counts=True)
        print(name, "records", len(r["req"]), "reqs", len(np.unique(r["req"])),
              "stages", dict(zip(st.tolist(), cnt.tolist())))
