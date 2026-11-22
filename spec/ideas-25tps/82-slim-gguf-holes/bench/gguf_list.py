import struct, sys, os, json
def rd(f, fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))
def rstr(f): (n,)=rd(f,'Q'); return f.read(n).decode('utf-8','replace')
SZ={0:4,1:4,2:2,3:1,4:1,5:1,6:4,7:8,8:1,9:2,10:2,11:4,12:8}
def rval(f,t):
    if t in (0,1): return rd(f,'b' if t==1 else 'B')[0]
    if t in (2,3): return rd(f,'h' if t==3 else 'H')[0]
    if t in (4,5): return rd(f,'i' if t==5 else 'I')[0]
    if t==6: return rd(f,'f')[0]
    if t==7: return rd(f,'?')[0]
    if t==8: return rstr(f)
    if t==9:
        (et,n)=rd(f,'IQ'); return [rval(f,et) for _ in range(n)] if n<64 else [rval(f,et) for _ in range(n)] and None
    if t==10: return rd(f,'Q')[0]
    if t==11: return rd(f,'q')[0]
    if t==12: return rd(f,'d')[0]
def parse(p):
    f=open(p,'rb'); assert f.read(4)==b'GGUF'; (v,nt,nk)=rd(f,'IQQ'); kv={}
    for _ in range(nk):
        k=rstr(f); (t,)=rd(f,'I'); kv[k]=rval(f,t)
    ts=[]
    for _ in range(nt):
        name=rstr(f); (nd,)=rd(f,'I'); dims=rd(f,'Q'*nd); (ty,off)=rd(f,'IQ'); ts.append([name,dims,ty,off])
    al=kv.get('general.alignment',32); pos=f.tell(); ds=(pos+al-1)//al*al
    end=os.path.getsize(p); ts.sort(key=lambda t:t[3])
    out=[]
    for i,t in enumerate(ts):
        nxt=ts[i+1][3] if i+1<len(ts) else end-ds
        out.append(dict(name=t[0],dims=t[1],type=t[2],start=ds+t[3],bytes=nxt-t[3]))
    return ds,out
if __name__=='__main__':
    res={}
    for p in sys.argv[1:]:
        ds,ts=parse(p); exp=[t for t in ts if '_exps' in t['name']]
        print(os.path.basename(p),'data_start',ds,'tensors',len(ts),'expert_tensors',len(exp),'expert_bytes',sum(t['bytes'] for t in exp),'other_bytes',sum(t['bytes'] for t in ts if t not in exp))
        res[p]=dict(data_start=ds,tensors=ts)
    json.dump(res,open(os.environ['OUT'],'w'))
