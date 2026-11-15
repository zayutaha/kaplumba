"""Parse SPLASH_PRECISE_TRACE binary. load(path) -> dict cyc -> dict block -> {X:..., E:..., P:{depth:...}, I:[...]}"""
import struct, numpy as np, sys
def load(path, scores=True):
    d = open(path, 'rb').read(); o = 0; cyc = {}
    n = len(d)
    while o + 8 <= n:
        tag, ln = struct.unpack_from('<II', d, o); o += 8
        if o + ln > n: break
        b = d[o+8:o+ln]; ns = struct.unpack_from('<Q', d, o)[0]; o += ln
        t = chr(tag)
        if t == 'X':
            c, blk, rows, lanes = struct.unpack_from('<4I', b, 0); p = 16
            lv = list(struct.unpack_from('<%dI' % lanes, b, p)); p += 4*lanes
            routes = (len(b) - p - 64) // (2*rows)
            sel = np.frombuffer(b, '<u2', rows*routes, p).reshape(rows, routes); p += 2*rows*routes
            res = np.unpackbits(np.frombuffer(b, np.uint8, 64, p), bitorder='little').astype(bool)
            r = cyc.setdefault(c, {}).setdefault(blk, {}); r['X'] = dict(ns=ns, rows=rows, lanes=lv, sel=sel, res=res)
        elif t == 'E':
            c, blk, k = struct.unpack_from('<3I', b, 0); p = 12
            lst = [struct.unpack_from('<HB', b, p + 3*i) for i in range(k)]
            cyc.setdefault(c, {}).setdefault(blk, {})['E'] = lst; cyc[c][blk]['Ens'] = ns
        elif t == 'P':
            c, blk, depth, rows, routes, width = struct.unpack_from('<6I', b, 0); p = 24
            m = rows*routes
            ex = np.frombuffer(b, '<u2', m, p).reshape(rows, routes); p += 2*m
            w = np.frombuffer(b, '<f4', m, p).reshape(rows, routes); p += 4*m
            sc = None
            if width and scores: sc = np.frombuffer(b, '<f2', rows*width, p).reshape(rows, width)
            p += 2*rows*width
            res = np.unpackbits(np.frombuffer(b, np.uint8, 64, p), bitorder='little').astype(bool)
            r = cyc.setdefault(c, {}).setdefault(blk, {}).setdefault('P', {})
            r[depth] = dict(ns=ns, ex=ex, w=w, sc=sc, res=res)
        elif t == 'I':
            c, blk, spec, k = struct.unpack_from('<4I', b, 0)
            lst = list(struct.unpack_from('<%dH' % k, b, 16))
            cyc.setdefault(c, {}).setdefault(blk, {}).setdefault('I', []).append((spec, lst)); cyc[c][blk].setdefault('Ins', []).append(ns)
    return cyc
if __name__ == '__main__':
    c = load(sys.argv[1], scores=False)
    print(len(c), 'cycles'); k = sorted(c)[len(c)//2]; print(k, {b: list(v.keys()) for b, v in list(c[k].items())[:4]})
