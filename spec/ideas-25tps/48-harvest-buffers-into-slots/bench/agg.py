import json,sys,glob,statistics as st,os,re
for arm in sys.argv[2:]:
    R=[json.load(open(f)) for f in sorted(glob.glob(f"{sys.argv[1]}/{arm}_*/result.json"))]
    if not R: continue
    def m(v): return f"{st.median(v):.4g} [{min(v):.4g}-{max(v):.4g}]"
    t65=[st.mean([p['t65'] for p in r['per_turn'] if p['t65']]) for r in R]
    f64=[st.mean([p['first64'] for p in r['per_turn'] if p['first64']]) for r in R]
    tok=[sum(p['tok'] for p in r['per_turn'])/sum(p['total_s'] for p in r['per_turn']) for r in R]
    D=[]
    for f in sorted([x.replace("result.json","server.log") for x in sorted(glob.glob(f"{sys.argv[1]}/{arm}_*/result.json"))]):
        L=[re.search(r"([\d.]+) tok/s . ([\d.]+) tok/cycle",l) for l in open(f,errors='replace') if 'Done ·' in l]
        L=[x for x in L if x]; D.append((st.mean(float(x.group(1)) for x in L),st.mean(float(x.group(2)) for x in L)))
    mbt=[st.mean([p['mb_tok'] for p in r['per_turn'] if p.get('mb_tok')]) for r in R if all('mb_tok' in p for p in r['per_turn'])]
    print(arm,"SERVER tg/s",m([d[0] for d in D]),"tau tok/cycle",m([d[1] for d in D]),"MB/tok",m(mbt) if mbt else None)
    print(arm,len(R),"kept",m([r['kept'] for r in R]),"ready",m([r['ready'] for r in R]),"t65 tg/s",m(t65),"first64",m(f64),"tok/total_s",m(tok),
      "ttft_t1",m([r['per_turn'][0]['ttft_s'] for r in R]),"ttft_t4",m([r['per_turn'][-1]['ttft_s'] for r in R]),"fp_steady",m([r['fp_steady'] for r in R]),"fp_peak",m([r['fp_peak'] for r in R]))
