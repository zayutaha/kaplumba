#!/usr/bin/env python3
"""Overlay production split Q/output captures onto the cold full-prompt K/V dump."""
import argparse, array, pathlib, shutil

def read_u16(path):
    values = array.array("H")
    with open(path, "rb") as f:
        values.fromfile(f, pathlib.Path(path).stat().st_size // 2)
    return values

def stride(meta):
    for field in pathlib.Path(meta).read_text().split():
        if field.startswith("stride="):
            return int(field.split("=", 1)[1])
    raise ValueError("metadata has no stride: " + str(meta))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cold", type=pathlib.Path)
    ap.add_argument("split", type=pathlib.Path)
    ap.add_argument("output", type=pathlib.Path)
    ap.add_argument("--arm", choices=("S0", "S2_d64"), required=True)
    a = ap.parse_args()
    start_rows = [(415, 387)] if a.arm == "S0" else [(415, 64), (479, 323)]
    a.output.mkdir(parents=True, exist_ok=True)
    q_name = "layer-3-attention_q-start-0-rows-802.bin"
    o_name = "layer-3-attention_raw_output-start-0-rows-802.bin"
    cold_q = read_u16(a.cold / q_name)
    cold_out = read_u16(a.cold / o_name)
    q, out = array.array("H", cold_q), array.array("H", cold_out)
    full_stride = stride(a.cold / q_name.replace(".bin", ".meta"))
    k_name = "layer-3-attention_k-start-0-rows-802.bin"
    v_name = "layer-3-attention_v-start-0-rows-802.bin"
    k, v = read_u16(a.cold / k_name), read_u16(a.cold / v_name)
    kv_heads, group, dim = 2, 12, 256
    mismatches = {"q": 0, "k": 0, "v": 0}
    for begin, rows in start_rows:
        stem = f"layer-3-attention_q-start-{begin}-rows-{rows}"
        call_stride = stride(a.split / (stem + ".meta"))
        for kind in ("q", "k", "v"):
            name = f"layer-3-attention_{kind}-start-{begin}-rows-{rows}.bin"
            current = read_u16(a.split / name)
            cold_kind = read_u16(a.cold / f"layer-3-attention_{kind}-start-0-rows-802.bin")
            for row in range(rows):
                for kvh in range(kv_heads):
                    if kind == "q":
                        src = (kvh * call_stride + row) * group * dim
                        dst = (kvh * full_stride + begin + row) * group * dim
                        width = group * dim
                    elif kind == "k":
                        src = (kvh * call_stride + row) * dim
                        dst = (kvh * full_stride + begin + row) * dim
                        width = dim
                    else:
                        width = dim
                    if kind == "v":
                        for d in range(dim):
                            src_v = (kvh * dim + d) * call_stride + row
                            dst_v = (kvh * dim + d) * full_stride + begin + row
                            mismatches[kind] += current[src_v] != cold_kind[dst_v]
                            v[dst_v] = current[src_v]
                    else:
                        mismatches[kind] += sum(x != y for x, y in zip(current[src:src+width], cold_kind[dst:dst+width]))
                    if kind == "q":
                        q[dst:dst+width] = current[src:src+width]
                    elif kind == "k":
                        k[dst:dst+width] = current[src:src+width]
        out_name = f"layer-3-attention_raw_output-start-{begin}-rows-{rows}.bin"
        current_out = read_u16(a.split / out_name)
        current_meta = stride(a.split / out_name.replace(".bin", ".meta"))
        for row in range(rows):
            for kvh in range(kv_heads):
                src = (kvh * current_meta + row) * group * dim
                dst = (kvh * full_stride + begin + row) * group * dim
                width = group * dim
                out[dst:dst+width] = current_out[src:src+width]
    # K/V are reconstructed from the real cold prompt's cached source rows;
    # retain them unchanged and replace only the queried rows and engine output.
    for name, values in ((k_name, k), (v_name, v)):
        with open(a.output / name, "wb") as f:
            values.tofile(f)
        shutil.copy2(a.cold / name.replace(".bin", ".meta"), a.output / name.replace(".bin", ".meta"))
    for name, values in ((q_name, q), (o_name, out)):
        with open(a.output / name, "wb") as f:
            values.tofile(f)
        shutil.copy2(a.cold / name.replace(".bin", ".meta"), a.output / name.replace(".bin", ".meta"))
    for cache_file in a.split.glob("layer-3-kv-*-end-802*"):
        shutil.copy2(cache_file, a.output / cache_file.name)
    print(f"arm={a.arm} q_kv_mismatches={mismatches['q']} k_mismatches={mismatches['k']} v_mismatches={mismatches['v']}")

if __name__ == "__main__":
    main()
