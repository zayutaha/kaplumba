#!/usr/bin/env python3
"""Add reproducible citation, effort, budget, and R11 give-up metrics to saved runs."""
import json, re, sys
from pathlib import Path
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'harness'/'runs'

def loadjson(path):
    try: return json.loads(path.read_text())
    except Exception: return {}
def arg_obj(value):
    if isinstance(value,dict): return value
    if isinstance(value,str):
        try: return json.loads(value)
        except Exception: return {}
    return {}
def normq(value): return re.sub(r'\s+',' ',str(value)).strip().casefold()
def score(q,run,path):
    from score import score as score_run
    return score_run(q,run,path)[0]
def is_early_give_up(answer,correct,budget_remains,distinct_query_count,research_timed_out=False):
    if research_timed_out or not str(answer).strip() or not budget_remains:
        return False
    unable=bool(re.search(r"\b(?:could not|couldn't|cannot|can't|unable to) (?:find|verify|confirm|access)\b",answer,re.I))
    return bool(not correct or (unable and distinct_query_count<3))
def main():
    questions={q['id']:q for q in (json.loads(x) for x in (ROOT/'battery/questions.jsonl').read_text().splitlines() if x.strip())}
    variants=sys.argv[1:] or ['wide','deep-min']
    summary={}
    for variant in variants:
        files=sorted((RUNS/variant).glob('*.json')) if (RUNS/variant).exists() else []
        rows=[]
        for path in files:
            if path.name.endswith('.judge.json'): continue
            if path.stem not in questions: continue
            run=loadjson(path); q=questions.get(run.get('id'))
            if not q: continue
            from score import final_answer
            if run.get('answer') and 'studio_visible_answer' not in run: run['studio_visible_answer']=run['answer']
            answer=final_answer(run)
            run['answer']=answer
            answer_citations=list(dict.fromkeys(re.findall(r'\]\((https?://[^)\s]+)\)',answer)))
            run['citation_urls']=answer_citations
            calls=run.get('tool_calls',[]); searches=[c for c in calls if c.get('name')=='find_urls']; reads=[c for c in calls if c.get('name')=='read_page']
            queries=[]; read_urls=[]
            for call in searches:
                args=arg_obj(call.get('args')); batch=args.get('queries',[])
                if isinstance(batch,str): batch=[batch]
                queries.extend(str(x) for x in batch if x)
                queries.extend(str(args[k]) for k in ('query','q','search_query','search') if isinstance(args.get(k),str) and args[k])
            for call in reads:
                args=arg_obj(call.get('args'))
                if args.get('url'): read_urls.append(args['url'])
            query_set={normq(x) for x in queries if normq(x)}
            citations=run.get('citation_urls') or []
            if isinstance(citations,str): citations=[citations]
            relevant=any(c.rstrip('/')==u.rstrip('/') for c in citations for u in read_urls)
            correct=score(q,run,path)
            is_deep=variant.startswith('deep')
            budget_remains=(len(searches)<=30 or len(reads)<=45) if is_deep else (len(searches)<12 or len(reads)<12)
            unable=bool(re.search(r"\b(?:could not|couldn't|cannot|can't|unable to) (?:find|verify|confirm|access)\b",answer,re.I))
            early=is_early_give_up(answer,correct,budget_remains,len(query_set),run.get('research_timed_out',False))
            run['metrics']={
                'correct':correct,'citation_present':bool(citations),'citation_relevant_to_read_page':relevant,
                'searches':len(searches),'distinct_queries':len(query_set),'reads':len(reads),
                'elapsed_minutes':round(float(run.get('elapsed_seconds',0))/60,2),
                'budget_exit':bool(run.get('budget_exits')),'plan_source':run.get('plan',{}).get('source'),
                'early_give_up':early,'early_give_up_reason':(('budget remained and answer incomplete/incorrect' if not correct else 'could not find/verify after fewer than 3 distinct queries') if early else None),
                'budget_remained_at_answer':budget_remains,
            }
            path.write_text(json.dumps(run,indent=2,ensure_ascii=False)+'\n')
            rows.append((q,run['metrics']))
        areas={}
        for area in sorted({q['area'] for q,_ in rows}):
            group=[m for q,m in rows if q['area']==area]
            areas[area]={'correct':sum(m['correct'] for m in group),'runs':len(group),'citations_present':sum(m['citation_present'] for m in group),'citations_relevant':sum(m['citation_relevant_to_read_page'] for m in group),'searches':sum(m['searches'] for m in group),'reads':sum(m['reads'] for m in group),'minutes':round(sum(m['elapsed_minutes'] for m in group),2),'budget_exits':sum(m['budget_exit'] for m in group),'early_give_up':sum(m['early_give_up'] for m in group),'plan_sources':{s:sum(m['plan_source']==s for m in group) for s in sorted({m['plan_source'] for m in group})}}
        summary[variant]={'areas':areas,'runs':len(rows),'correct':sum(m['correct'] for _,m in rows),'citations_present':sum(m['citation_present'] for _,m in rows),'citations_relevant':sum(m['citation_relevant_to_read_page'] for _,m in rows),'searches':sum(m['searches'] for _,m in rows),'reads':sum(m['reads'] for _,m in rows),'minutes':round(sum(m['elapsed_minutes'] for _,m in rows),2),'budget_exits':sum(m['budget_exit'] for _,m in rows),'early_give_up':sum(m['early_give_up'] for _,m in rows),'plan_sources':{s:sum(m['plan_source']==s for _,m in rows) for s in sorted({m['plan_source'] for _,m in rows})}}
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
