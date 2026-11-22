"""Read a few rows of a GGUF token_embd.weight without loading the target model.

The engine dequantizes the target's quantized embedding table at gather time and
rounds each fp32 value once to bf16 (reference/splash
runtime/metal/kernels/common/gguf_embedding_formats.h:7-15, :144-153).  This
module reproduces that for the rows the DFlash2 draft block needs: the anchor
token's row and the mask token's row.  Only the requested 1280-byte rows are
read from the (very large, read-only) GGUF; peak RAM stays tiny.

The shipped IQ3_S target's embedding is GGML_TYPE_IQ4_XS (23).  Decode order
and the kIQ4NL grid are from reference/splash
runtime/metal/abi/QuantTables.h:19 and gguf_embedding_formats.h:144-153; the
llama.cpp reference is ggml/src/ggml-quants.c:2744 dequantize_row_iq4_xs.
"""
import os
import struct

import numpy as np

IQ4NL_VALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32)
IQ4XS = 23  # GGML_TYPE_IQ4_XS (llama.cpp ggml.h:412)


class GgufEmbedding:
    """A tiny reader for one embedding tensor of a read-only GGUF file."""

    def __init__(self, path, tensor_name="token_embd.weight"):
        self.path = os.path.expanduser(path)
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError("not a GGUF: %s" % self.path)
            version, tensor_count, meta_count = struct.unpack("<IQQ", f.read(20))
            self.meta = {}
            for _ in range(meta_count):
                key = self._rdstr(f)
                vt, = struct.unpack("<I", f.read(4))
                self.meta[key] = self._rdval(f, vt)
            self.tensors = []
            for _ in range(tensor_count):
                name = self._rdstr(f)
                nd, = struct.unpack("<I", f.read(4))
                dims = struct.unpack("<%dQ" % nd, f.read(8 * nd)) if nd else ()
                tt, = struct.unpack("<I", f.read(4))
                off, = struct.unpack("<Q", f.read(8))
                self.tensors.append((name, dims, tt, off))
            header_end = f.tell()
        align = int(self.meta.get("general.alignment", 32))
        self.data_base = (header_end + align - 1) // align * align
        found = [t for t in self.tensors if t[0] == tensor_name]
        if len(found) != 1:
            raise ValueError("expected one %s in %s, got %d" % (tensor_name, self.path, len(found)))
        name, dims, tt, off = found[0]
        if tt != IQ4XS:
            raise ValueError("embedding GGUF type %d, this reader handles IQ4_XS only" % tt)
        self.hidden, self.vocab = int(dims[0]), int(dims[1])
        self.bytes_per_row = self.hidden // 256 * 136  # IQ4_XS block = 256 weights / 136 bytes
        self.row_off = self.data_base + off
        self.rows_in_file = (os.path.getsize(self.path) - self.row_off) // self.bytes_per_row

    @staticmethod
    def _rdstr(f):
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    @staticmethod
    def _rdval(f, vt):
        if vt == 0: return struct.unpack("<B", f.read(1))[0]
        if vt == 1: return struct.unpack("<b", f.read(1))[0]
        if vt == 2: return struct.unpack("<H", f.read(2))[0]
        if vt == 3: return struct.unpack("<h", f.read(2))[0]
        if vt == 4: return struct.unpack("<I", f.read(4))[0]
        if vt == 5: return struct.unpack("<i", f.read(4))[0]
        if vt == 6: return struct.unpack("<f", f.read(4))[0]
        if vt == 7: return struct.unpack("<B", f.read(1))[0]
        if vt == 8: return GgufEmbedding._rdstr(f)
        if vt == 10: return struct.unpack("<Q", f.read(8))[0]
        if vt == 11: return struct.unpack("<q", f.read(8))[0]
        if vt == 12: return struct.unpack("<d", f.read(8))[0]
        if vt == 9:
            et, = struct.unpack("<I", f.read(4))
            n, = struct.unpack("<Q", f.read(8))
            if et == 8:
                return [GgufEmbedding._rdstr(f) for _ in range(n)]
            sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}.get(et, 4)
            fmt = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'B',10:'Q',11:'q',12:'d'}.get(et,'I')
            return list(struct.unpack('<' + fmt * n, f.read(n * sz))) if n < 10_000_000 else ["<%d values>" % n]
        raise ValueError("GGUF value type %d" % vt)

    def read_rows(self, token_ids):
        """Return bf16-rounded embedding rows as float32 ndarray [n, hidden]."""
        ids = np.asarray(token_ids, dtype=np.int64).ravel()
        if np.any(ids < 0) or np.any(ids >= self.vocab):
            raise ValueError("token id out of range")
        out = np.empty((len(ids), self.hidden), dtype=np.float32)
        with open(self.path, "rb") as f:
            for r, tid in enumerate(ids):
                f.seek(self.row_off + int(tid) * self.bytes_per_row)
                raw = np.frombuffer(f.read(self.bytes_per_row), dtype=np.uint8)
                out[r] = self._dequant_row(raw)
        return out

    def _dequant_row(self, raw):
        nb = self.hidden // 256
        blocks = raw.reshape(nb, 136)
        out = np.empty((nb, 256), dtype=np.float32)
        d = blocks[:, 0:2].copy().view("<f2").astype(np.float32).reshape(nb, 1)
        high = blocks[:, 2].astype(np.int64) | (blocks[:, 3].astype(np.int64) << 8)
        low = blocks[:, 4:8]
        qs = blocks[:, 8:136].reshape(nb, 8, 16)
        for j in range(8):
            ls = ((low[:, j // 2].astype(np.int64) >> (4 * (j % 2))) & 0xF) | (((high >> (2 * j)) & 3) << 4)
            dl = d[:, 0] * (ls - 32).astype(np.float32)
            q = qs[:, j].astype(np.int64)
            out[:, 32*j:32*j+16] = dl[:, None] * IQ4NL_VALUES[q & 0xF][None, :]
            out[:, 32*j+16:32*j+32] = dl[:, None] * IQ4NL_VALUES[(q >> 4) & 0xF][None, :]
        return out.reshape(-1)


def bf16_round(x):
    """Round float32 array to bf16 and back to float32 (matches engine gather)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = ((u >> 16) & 1) + 0x7FFF
    bf = (u + r) >> 16
    return (bf.astype(np.uint32) << 16).view(np.float32)
