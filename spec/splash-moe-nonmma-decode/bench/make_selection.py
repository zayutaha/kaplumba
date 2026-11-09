#!/usr/bin/env python3
"""make_selection.py GGUF_SHARD1 [OUT_NAME] -> prints a Splash model-selection directory for the abliterated Flash-Next GGUF.

Clones the installed Flash-Next selection (tokenizer, config, DFlash2 draft) and points `target/` at the new GGUF shards
(symlinks), with a model.json whose file entries (bytes, mtime, ctime, sha256) describe them, as install/models.py writes.
Untested until the model is on disk: run `make_selection.py --check` first (no hashing)."""
import hashlib, json, os, shutil, sys

SEL = os.path.expanduser("~/Library/Application Support/Splash/models/.selections")
BASE = os.path.join(SEL, "67b829a2f5d4acfe96c1a0de207fee7f56b1906c5ddd3c9ea6105e585c9808d3")  # the installed IQ3_S selection


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    if not args:
        sys.exit(__doc__)
    first = os.path.abspath(args[0])
    d = os.path.dirname(first)
    stem = os.path.basename(first).replace("-00001-of-00002.gguf", "")
    shards = [os.path.join(d, f"{stem}-0000{i}-of-00002.gguf") for i in (1, 2)]
    for s in shards:
        if not os.path.exists(s) or os.path.exists(s + ".aria2"):
            sys.exit(f"shard missing or still downloading: {s}")
    with open(first, "rb") as f:
        if f.read(4) != b"GGUF":
            sys.exit("first shard is not a GGUF")
    base = json.load(open(os.path.join(BASE, "model.json")))
    out_name = args[1] if len(args) > 1 else "nm-validate-" + stem
    out = os.path.join(SEL, out_name)
    if check:
        print("ok:", shards, "->", out)
        return
    files = {k: v for k, v in base["files"].items() if not k.startswith("target/")}
    os.makedirs(os.path.join(out, "target"), exist_ok=True)
    for s in shards:
        st = os.stat(s)
        name = "target/" + os.path.basename(s)
        files[name] = {"bytes": st.st_size, "ctime_ns": st.st_ctime_ns, "mtime_ns": st.st_mtime_ns, "digest": sha256(s), "path": s}
        link = os.path.join(out, name)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(s, link)
    for entry in os.listdir(BASE):
        if entry in ("target", "model.json"):
            continue
        dst = os.path.join(out, entry)
        if not os.path.lexists(dst):
            shutil.copytree(os.path.join(BASE, entry), dst, symlinks=True)
    model = dict(base, files=files, model=shards[0])
    model["sources"] = dict(base["sources"], target={"repo": shards[0], "revision": None})
    json.dump(model, open(os.path.join(out, "model.json"), "w"), indent=2, sort_keys=True)
    print(out)


main()
