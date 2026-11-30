"""Compare reversible storage on BF16 attention tensors from omlx-probe.py."""
import array
import collections
import json
import struct
import sys
import zlib
from pathlib import Path


def measure(folder):
    totals = collections.defaultdict(lambda: [0, 0, 0])
    for path in sorted(folder.glob("?/*.safetensors")):
        with path.open("rb") as stream:
            header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
            data_start = stream.tell()
            if header.pop("__metadata__")["model_name"] != "Inkling-2-Mini-oQ3e-mtp":
                raise ValueError("unexpected fixture model")
            for name, item in header.items():
                if item["dtype"] != "BF16" or len(item["shape"]) != 4:
                    continue
                begin, end = item["data_offsets"]
                stream.seek(data_start + begin)
                kind = {"0": "key", "1": "value"}[name.rsplit("_", 1)[1]]
                for offset in range(begin, end, 8192):
                    raw = stream.read(min(end - offset, 8192))
                    values = array.array("H", raw)
                    if sys.byteorder != "little":
                        values.byteswap()
                    # Partition into literal sign/mantissa and exponent streams.
                    literal = bytes((v & 127) | ((v >> 8) & 128) for v in values)
                    exponent = bytes((v >> 7) & 255 for v in values)
                    packed = zlib.compress(exponent, 1)
                    restored = array.array("H", (
                        ((s & 128) << 8) | (e << 7) | (s & 127)
                        for s, e in zip(literal, zlib.decompress(packed), strict=True)
                    ))
                    if restored != values:
                        raise ValueError(f"bit mismatch in {name}")
                    # 32-bit index per block (flag in its high bit), 16-byte alignment.
                    payload = min(len(raw), len(literal) + len(packed))
                    row = totals[kind]
                    row[0] += len(raw)
                    row[1] += (payload + 15) // 16 * 16 + 4
                    row[2] += 1
    return dict(totals)


if __name__ == "__main__":
    print(json.dumps(measure(Path(sys.argv[1]))))
