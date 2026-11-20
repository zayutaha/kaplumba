#!/usr/bin/env python3
"""Inventory expert tensors in the GGUF shards (spec 69 R7 repack tool prep)."""
import struct
import sys

T = {0:'f32',1:'f16',2:'q4_0',3:'q4_1',6:'q5_0',7:'q5_1',8:'q8_0',10:'q2k',11:'q3k',12:'q4k',
     13:'q5k',14:'q6k',15:'q8k',16:'iq2xxs',17:'iq2xs',18:'iq3xxs',19:'iq1s',20:'iq4nl',
     21:'iq3s',22:'iq2s',23:'iq4xs',24:'i8',25:'i16',26:'i32',27:'i64',28:'f64',29:'iq1m',30:'bf16'}


def inventory(path):
    f = open(path, 'rb')
    r = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))

    def s():
        n, = r('Q')
        return f.read(n).decode('utf8', 'replace')

    def val(t):
        if t in (0, 1): return r('B' if t == 0 else 'b')[0]
        if t in (2, 3): return r('H' if t == 2 else 'h')[0]
        if t in (4, 5): return r('I' if t == 4 else 'i')[0]
        if t == 6: return r('f')[0]
        if t == 7: return r('?')[0]
        if t == 8: return s()
        if t == 9:
            et, n = r('IQ')
            return [val(et) for _ in range(n)]
        if t in (10, 11): return r('Q' if t == 10 else 'q')[0]
        if t == 12: return r('d')[0]
        raise ValueError('metadata type %d' % t)

    mg, ver, nt, nkv = r('IIQQ')
    for _ in range(nkv):
        k = s(); t, = r('I'); v = val(t)
    out = []
    for _ in range(nt):
        name = s(); nd, = r('I'); dims = r('Q' * nd); tt, = r('I'); off, = r('Q')
        out.append((name, dims, tt, off))
    f.close()
    return out


if __name__ == '__main__':
    for path in sys.argv[1:]:
        tensors = inventory(path)
        exps = [t for t in tensors if 'exps' in t[0]]
        print(f'{path}: {len(tensors)} tensors, {len(exps)} expert tensors')
        for name, dims, tt, off in exps[:6]:
            print(f'  {name}  dims={dims} type={T.get(tt, tt)} off={off}')
        print('  ...')
        for name, dims, tt, off in exps[-3:]:
            print(f'  {name}  dims={dims} type={T.get(tt, tt)} off={off}')
