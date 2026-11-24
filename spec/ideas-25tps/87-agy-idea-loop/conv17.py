import json,sys,collections
routes={}; order=[]
for line in open(sys.argv[1]):
    if '"route_begin"' in line:
        d=json.loads(line); routes[d['route']]={'block':d['block'],'phase':d['phase'],'rows':d.get('rows',8),'top_k':10,'selected':[]}; order.append(d['route'])
    elif '"route_hit"' in line or '"route_miss"' in line:
        d=json.loads(line); r=routes.get(d['route'])
        if r is not None and d['expert'] not in r['selected']: r['selected'].append(d['expert'])
with open(sys.argv[2],'w') as f:
    for k in order:
        r=routes[k]
        if r['selected']: f.write(json.dumps({"type":"routes",**r},separators=(",",":"))+"\n")
print(len(order))
