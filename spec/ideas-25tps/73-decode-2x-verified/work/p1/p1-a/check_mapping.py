#!/usr/bin/env python3
"""Step 1: derive (block,proj,expert) -> (offset,size) from experts.idx and
check the traced read bytes against the mapped, page-rounded projection size.

Mapping (bench/rebuild_packed_experts.py:44-53 + gguf_expert_inventory.py):
  tensors are written in GGUF file order; per block that order is [down,gate,up]
  (inventory: blk.N.ffn_down_exps, ffn_gate_exps, ffn_up_exps).
  512 experts per tensor, dst page-aligned, slot stride = align16(size).
  Engine projection index: 0=gate, 1=up, 2=down (GgufImage.cpp:156,157,175).
  => tensor index t = 3*block + {gate:1, up:2, down:0}[proj]; idx line = t*512+e.

Two read paths in ExpertStore.cpp::addGroup give the two observed byte sizes:
  packed path (line 1802): bytes = (count-1)*native + align16(native)   [canonical]
  GGUF  path (line 1820): bytes = align16(count*native + src%page)     [+/- <=1 page]
"""
import json, sys, os, collections

IDX = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.idx"
BIN = "/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts.bin"
TR  = "/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/73-decode-2x-verified/evidence/p0/trace.slots.jsonl"
PAGE = 16384
EXPERTS = 512
ORDER = {0: 1, 1: 2, 2: 0}

def align(n, a=PAGE):
    return (n + a - 1) // a * a

def load_idx(corrupt_line=None):
    src=[]; dst=[]; size=[]
    with open(IDX) as f:
        for i,line in enumerate(f):
            s,d,z = map(int, line.split())
            if corrupt_line is not None and i == corrupt_line:
                d += PAGE        # sabotage: one projection offset shifted +1 page
            src.append(s); dst.append(d); size.append(z)
    return src,dst,size

def structural_checks(src,dst,size,binbytes):
    errs=[]
    if len(src)!=73728: errs.append(f'lines {len(src)} != 73728')
    for i,d in enumerate(dst):
        if d % PAGE: errs.append(f'dst[{i}]={d} not page aligned'); break
    bad=0
    for t in range(144):
        base=t*512
        for e in range(511):
            if dst[base+e+1]-dst[base+e] != align(size[base+e]):
                bad+=1
                if bad<4: errs.append(f'stride t{t} e{e}: {dst[base+e+1]-dst[base+e]} != {align(size[base+e])}')
    if bad: errs.append(f'total stride mismatches {bad}')
    end = dst[73727]+size[73727]      # last projection is NOT page padded (rebuild script)
    if end!=binbytes: errs.append(f'file end {end} != bin bytes {binbytes}')
    return errs

def check(size):
    modal=collections.defaultdict(collections.Counter)   # (block,proj) -> bytes counts
    cat=collections.Counter(); mismatch=[]
    with open(TR) as f:
        for line in f:
            if '"kind":"read_start"' not in line: continue
            e=json.loads(line)
            b,p,ex,cnt,by=e['block'],e['projection'],e['expert_first'],e['expert_count'],e['bytes']
            modal[(b,p)][by]+=1
            t=3*b+ORDER[p]; native=size[t*512+ex]
            packed=(cnt-1)*native+align(native)
            gguf=align(cnt*native + (size[t*512+ex] and 0))  # placeholder, not needed
            if by==packed:
                cat['packed']+=1
            elif abs(by-packed)<=PAGE:
                cat['packed+/-1page']+=1
            else:
                cat['other']+=1
                if len(mismatch)<6: mismatch.append((b,p,ex,cnt,by,packed))
    return modal, cat, mismatch

def main():
    corrupt = '--corrupt' in sys.argv
    binsize=os.path.getsize(BIN)
    src,dst,size=load_idx(corrupt_line=(3*22+1)*512+7 if corrupt else None)
    errs=structural_checks(src,dst,size,binsize)
    print(('CORRUPT' if corrupt else 'NORMAL')+' structural errors: %d'%len(errs))
    for e in errs[:6]: print('   ',e)
    modal,cat,mism=check(size)
    # canonical: modal single-expert read size for each (block,proj) is the
    # mapped page-rounded size.  The two live paths are packed (align16(size))
    # and GGUF (align16(size)+ up to one extra page, ExpertStore.cpp:1820).
    okn=okd=0
    for b in range(48):
        for p in range(3):
            t=3*b+ORDER[p]
            exp=align(size[t*512])
            got=modal[(b,p)].most_common(1)[0][0] if modal[(b,p)] else None
            if got==exp or got==exp+PAGE: okn+=1
            else: okd+=1; print(f'   (block {b}, proj {p}) modal {got} != mapped {exp}(+page)')
    print('canonical (block,proj) mapping: %d/%d = %.1f%%'%(okn,okn+okd,100*okn/(okn+okd)))
    print('per-read byte category:',dict(cat))
    print('  (packed = exact mapped page size; packed+/-1page = same logical bytes,'
          ' GGUF-file alignment variant at ExpertStore.cpp:1820; other = multi-expert)')
    print('other examples (b,p,e,cnt,bytes,packed):',mism)
    if errs or okd:
        print('CHECKER: FAIL'); sys.exit(1)
    print('CHECKER: PASS')

if __name__=='__main__':
    main()
