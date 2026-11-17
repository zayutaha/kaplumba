#!/usr/bin/env python3
"""Build per-dump manifests and compare T4a last-row snapshots."""
import argparse, hashlib, json, pathlib, re

NAME = re.compile(r"layer-(\d+)-(.+)-start-(\d+)-rows-(\d+)\.bin$")
TENSOR = re.compile(r"layer-(\d+)-(.+?)-?(start-(\d+)-rows-(\d+)|row-(\d+)|static)\.bin$")

def dtype(op):
    if op == "moe_router_selected": return "uint32"
    if op == "moe_router_logits" or op == "moe_router_weights" or op == "first-token-logits" or op == "hidden_state_streams" or op == "attention_residual_streams": return "float32"
    return "fp16"

def manifest(directory):
    records = []
    for path in sorted(pathlib.Path(directory).glob("*.bin")):
        tensor = TENSOR.match(path.name)
        if tensor:
            layer, op = int(tensor[1]), tensor[2]
            if layer > 4 or (not op.startswith("gdn_") and op not in ("hidden_after_block", "input_norm_all")) or op in ("gdn_input_projection", "gdn_output_projection"):
                continue
            data = path.read_bytes()
            kind = ("fp32" if op in ("gdn_decay", "gdn_decay_weights", "gdn_recurrent_state", "gdn_norm_weights_f32")
                    else "bf16")
            if tensor[4] is not None:
                start, rows = int(tensor[4]), int(tensor[5])
                stride = len(data) // rows
                for row in range(rows):
                    piece = data[row * stride:(row + 1) * stride]
                    records.append({"layer": layer, "row": start + row, "op": op, "dtype": kind,
                                    "element_count": len(piece) // (4 if kind == "fp32" else 2),
                                    "md5": hashlib.md5(piece).hexdigest(), "file": path.name})
            elif tensor[6] is not None:
                row = int(tensor[6])
                records.append({"layer": layer, "row": row, "op": op, "dtype": kind,
                                "element_count": len(data) // (4 if kind == "fp32" else 2),
                                "md5": hashlib.md5(data).hexdigest(), "file": path.name})
            else:
                records.append({"layer": layer, "row": "static", "op": op, "dtype": kind,
                                "element_count": len(data) // (4 if kind == "fp32" else 2),
                                "md5": hashlib.md5(data).hexdigest(), "file": path.name})
            continue
        match = NAME.match(path.name)
        if match:
            # These are T4a's final-row records; T4a2 uses the row/boundary
            # records above and does not treat partial legacy dumps as rows.
            continue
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
    left = {(r["layer"], r.get("row"), r["op"]): r for r in manifest(a)}
    right = {(r["layer"], r.get("row"), r["op"]): r for r in manifest(b)}
    diffs = []
    for key in sorted(set(left) | set(right), key=lambda k: (9999 if k[0] < 0 else k[0], k[2], str(k[1]))):
        l, r = left.get(key), right.get(key)
        if l is None or r is None or l["md5"] != r["md5"]:
            diffs.append((key, l, r))
    return diffs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("left"); ap.add_argument("right"); ap.add_argument("--sabotage", action="store_true")
    args = ap.parse_args()
    if args.sabotage:
        candidates = sorted(pathlib.Path(args.right).glob("layer-*-gdn_k_projection-row-797.bin"))
        if not candidates: raise SystemExit("no layer-0 K projection row 797 to sabotage")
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
