#!/usr/bin/env python3
"""Build per-dump manifests and compare T4a last-row snapshots."""
import argparse, hashlib, json, pathlib, re

NAME = re.compile(r"layer-(\d+)-(.+)-start-(\d+)-rows-(\d+)\.bin$")

def dtype(op):
    if op == "moe_router_selected": return "uint32"
    if op == "moe_router_logits" or op == "moe_router_weights" or op == "first-token-logits" or op == "hidden_state_streams" or op == "attention_residual_streams": return "float32"
    return "fp16"

def manifest(directory):
    records = []
    for path in sorted(pathlib.Path(directory).glob("*.bin")):
        match = NAME.match(path.name)
        if match:
            layer, op, start, rows = int(match[1]), match[2], int(match[3]), int(match[4])
        elif path.name.startswith("first-token-logits-lane-"):
            parts = re.search(r"-start-(\d+)-rows-(\d+)\.bin$", path.name)
            if not parts: continue
            layer, op, start, rows = -1, "first-token-logits", int(parts[1]), int(parts[2])
        else:
            continue
        data = path.read_bytes()
        kind = dtype(op)
        item_bytes = 2 if kind == "fp16" or op in ("input_norm_hyper", "ffn_norm_hyper") else 4
        records.append({"layer": layer, "op": op, "call_start": start, "call_rows": rows,
                        "dtype": kind, "element_count": len(data) // item_bytes,
                        "bytes": len(data), "md5": hashlib.md5(data).hexdigest(), "file": path.name})
    out = pathlib.Path(directory) / "manifest.jsonl"
    out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    return records

def compare(a, b):
    left = {(r["layer"], r["op"]): r for r in manifest(a)}
    right = {(r["layer"], r["op"]): r for r in manifest(b)}
    diffs = []
    for key in sorted(set(left) | set(right), key=lambda k: (9999 if k[0] < 0 else k[0], k[1])):
        l, r = left.get(key), right.get(key)
        if l is None or r is None or l["md5"] != r["md5"]:
            diffs.append((key, l, r))
    return diffs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left"); ap.add_argument("right"); ap.add_argument("--sabotage", action="store_true")
    args = ap.parse_args()
    if args.sabotage:
        candidates = sorted(pathlib.Path(args.right).glob("layer-*.bin"))
        if not candidates: raise SystemExit("no layer dump to sabotage")
        victim = candidates[0]
        original = victim.read_bytes()
        victim.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        try:
            diffs = compare(args.left, args.right)
            print("sabotage victim", victim.name)
            print("comparator mismatch", diffs[0][0] if diffs else "NONE")
        finally:
            victim.write_bytes(original)
    else:
        diffs = compare(args.left, args.right)
        print("equal" if not diffs else "first mismatch", diffs[0][0] if diffs else "all snapshots equal")
        for key, l, r in diffs:
            print(json.dumps({"layer_op": key, "left_md5": None if l is None else l["md5"],
                              "right_md5": None if r is None else r["md5"]}, sort_keys=True))

if __name__ == "__main__": main()
