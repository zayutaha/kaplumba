"""Live metrics from a capture dir: class mix, issued/cyc, precision/recall of I lists vs nonresident-needed T, plus status deltas."""
import sys, json, collections, numpy as np, ptparse
cap=sys.argv[1]
c=ptparse.load(cap+'/precise.bin', scores=False); cycs=sorted(c); n=len(cycs)
cl=collections.Counter(); iss=tp=0
for cy in cycs:
    for b,v in c[cy].items():
        E=v.get('E',[]); T={e for e,k in E if k>0}
        for e,k in E: cl[k]+=1
        for spec,l in v.get('I',[]):
            if spec: iss+=len(l); tp+=len(T.intersection(l))
tot=sum(cl.values())
a=json.load(open(cap+'/c_1/status-after.json')); b=json.load(open(cap+'/c_1/status-before.json'))
da=a['streamed_experts']['decode']; db=b['streamed_experts']['decode']
ma,mb=a['metrics'],b['metrics']; tok=ma['decode_output_tokens']-mb['decode_output_tokens']
print(cap,'cycles',n,'tok',tok,'tok/cyc %.2f'%(tok/n))
print(' class mix: resident %.3f source-ready %.3f late %.3f unpredicted %.3f | no-wait(0+1) %.3f'%(cl[0]/tot,cl[1]/tot,cl[2]/tot,cl[3]/tot,(cl[0]+cl[1])/tot))
print(' issued/cyc %.0f precision %.3f recall %.3f'%(iss/n,tp/max(iss,1),tp/max(sum(1 for cy in cycs for v in c[cy].values() for e,k in v.get('E',[]) if k>0),1)))
print(' MB/token demand %.1f spec %.1f total %.1f ; unused spec %.1f MB/token'%tuple(x/tok/1e6 for x in (da['demand_read_bytes']-db['demand_read_bytes'],da['prefetch_read_bytes']-db['prefetch_read_bytes'],da['read_bytes']-db['read_bytes'],da['prefetch_unused_bytes']-db['prefetch_unused_bytes'])))
print(' tg/s %.2f'%(tok/(ma['decode_wall_ms']-mb['decode_wall_ms'])*1000))
