import sys,json,collections
from collections import OrderedDict
pools={}; blockpool={}; seq=[]  # (phase, block, expert)
routephase={}
cyc=set()
for l in sys.stdin:
    try: e=json.loads(l)
    except: continue
    k=e.get('kind')
    if k=='pool_init':
        pools[e['pool']]=(e['slots'], e['arena_bytes']/e['slots'])
        for b in e['blocks']: blockpool[b]=e['pool']
    elif k=='route_begin':
        routephase[e['route']]=e['phase']
        if e['phase']!='prefill': cyc.add((e['request'],e['cycle']))
    elif k in ('route_hit','route_miss'):
        seq.append((routephase.get(e['route'],'?')!='prefill', e['block'], e['expert']))
json.dump({'pools':{str(k):v for k,v in pools.items()},'blockpool':{str(k):v for k,v in blockpool.items()},'seq':seq,'ncyc':len(cyc)},open(sys.argv[1],'w'))
print(len(seq),'accesses', len(cyc),'decode cycles', collections.Counter(p for p,_,_ in seq))
