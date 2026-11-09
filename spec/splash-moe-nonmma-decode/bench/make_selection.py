#!/usr/bin/env python3
"""make_selection.py [--check] GGUF_SHARD1 -> prints the model directory Splash prepares for the abliterated Flash-Next GGUF.

Uses the installer's public interface (install.local.prepare_local_model, ~/.kaplumba/scratch/harness/coldscore checkout, the one
the harness server runs) with the DFlash2 draft ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2. (Run from the same checkout as the server.) The tokenizer files come
from the GGUF itself or the Hugging Face cache; no network request is made. --check only verifies the shards."""
import os, sys

ROOT = os.path.expanduser("~/.kaplumba/dev/wt-moe-nm")   # the checkout whose engine (build/splash) inspects the GGUF
DRAFT = os.path.expanduser("~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    first = os.path.abspath(args[0])
    second = first.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    for s in (first, second):
        if not os.path.exists(s) or os.path.exists(s + ".aria2"):
            sys.exit(f"shard missing or still downloading: {s}")
    if "--check" in sys.argv:
        print("ok:", first, second)
        return
    sys.path.insert(0, ROOT)
    from install.local import prepare_local_model
    print(prepare_local_model(first, DRAFT))


main()
