#!/usr/bin/env python3
"""Score saved battery runs. Rubric checks may use adjacent .judge.json files."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def final_answer(run):
    """Return the final assistant prose, excluding reasoning and tool cards."""
    for message in reversed(run.get('messages', [])):
        if message.get('role') != 'assistant':
            continue
        texts = [p.get('text', '') for p in message.get('parts', []) if p.get('type') == 'text' and p.get('text')]
        if texts:
            return '\n\n'.join(texts)
    return run.get('answer', '')

def norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip().casefold()

def norm_url(s):
    value = str(s).strip().split('#', 1)[0].rstrip('/').casefold()
    return re.sub(r'^https?://(www\.)?', '', value)

def norm_query(s):
    return ' '.join(sorted(re.findall(r'[a-z0-9]+', str(s).casefold())))

def scenario_pass(q, run, correct):
    """R12 scenario-specific pass bars in addition to ordinary answer scoring."""
    sid = q.get('id', '').split('-', 1)[0]
    calls = run.get('tool_calls', [])
    searches = [c for c in calls if c.get('name') == 'find_urls']
    reads = [c for c in calls if c.get('name') == 'read_page']
    queries = set()
    for call in searches:
        args = call.get('args') or {}
        if isinstance(args, str):
            try: args = json.loads(args)
            except ValueError: args = {}
        values = (args.get('queries', []) if isinstance(args, dict) else [])
        if isinstance(args, dict) and args.get('query'): values = [*values, args['query']]
        for value in values:
            queries.add(norm_query(value))
    if sid == 'S2':
        needed = 6 if str(run.get('variant', '')).startswith('deep') else 3
        answer = norm(final_answer(run))
        return len(queries) >= needed and any(x in answer for x in ('not found', 'could not find', 'no evidence')) and not re.search(r'https?://[^ ]+', answer)
    if sid == 'S4':
        return correct and 'long_page_answer_6500' in norm(final_answer(run)) and bool(reads)
    if sid in ('S1','S3','S5','S6'):
        read_urls = set()
        for call in reads:
            args = call.get('args') or {}
            if isinstance(args, str):
                try: args = json.loads(args)
                except ValueError: args = {}
            urls = [args.get('url', ''), *(args.get('urls') or [])] if isinstance(args, dict) else []
            read_urls.update(norm_url(u) for u in urls if isinstance(u, str) and u)
        citations = set(re.findall(r'https?://[^\s)\]>]+', final_answer(run)))
        citations = {norm_url(u) for u in citations}
        return correct and bool(read_urls) and bool(citations & read_urls)
    return correct

def score(q, run, run_path):
    answer = final_answer(run)
    ref = q.get('reference', '')
    kind = q['check']
    notes = []
    points = total = 0
    if kind == 'exact':
        total = 1; points = int(norm(answer) == norm(ref))
    elif kind == 'contains':
        total = 1; points = int(norm(ref) in norm(answer))
    elif kind == 'set':
        expected = ref if isinstance(ref, list) else [x.strip() for x in re.split(r';|,', ref) if x.strip()]
        judge_path = run_path.with_suffix('.judge.json')
        judgements = [json.loads(line) for line in judge_path.read_text().splitlines() if line.strip()] if judge_path.exists() else []
        if judgements:
            # A set's rubric can decompose a prose reference into a different
            # number of facts than naive delimiter splitting.
            total = len(q.get('rubric') or expected)
            points = sum(x.get('pass') is True for x in judgements)
            if len(judgements) != total:
                notes.append(f'set judged {len(judgements)}/{total} items')
            notes.extend(x.get('reason', x.get('note', '')) for x in judgements if x.get('pass') is not True)
        else:
            total = len(expected)
            points = sum(norm(x) in norm(answer) for x in expected)
    else:
        judge_path = run_path.with_suffix('.judge.json')
        judgements = [json.loads(line) for line in judge_path.read_text().splitlines() if line.strip()] if judge_path.exists() else []
        total = len(q.get('rubric', []))
        points = sum(x.get('pass') is True for x in judgements)
        notes.extend(x.get('reason', x.get('note', '')) for x in judgements if x.get('pass') is not True)
        if len(judgements) != total:
            notes.append(f'rubric judged {len(judgements)}/{total} items')
    ok = total > 0 and points == total
    return ok, points / total if total else 0, '; '.join(notes)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variants', nargs='+', help='run variants to score (for example: nosearch wide deep)')
    parser.add_argument('--battery', type=Path, default=ROOT / 'battery/questions.jsonl')
    parser.add_argument('--runs-dir', type=Path, default=ROOT / 'harness/runs')
    args = parser.parse_args()
    questions = [json.loads(line) for line in args.battery.read_text().splitlines() if line.strip()]
    failed = False
    for variant in args.variants:
        rows = []
        missing = []
        for q in questions:
            p = args.runs_dir / variant / f"{q['id']}.json"
            if not p.exists():
                missing.append(q['id'])
                continue
            run = json.loads(p.read_text())
            ok, points, note = score(q, run, p)
            ok = scenario_pass(q, run, ok) if q.get('id','').startswith('S') else ok
            rows.append((q, ok, points, note))
        print(f'{variant}: {sum(ok for _,ok,_,_ in rows)}/{len(rows)} correct; {len(rows)}/{len(questions)} runs')
        for area in sorted({q['area'] for q,_,_,_ in rows}):
            group = [(q,ok) for q,ok,_,_ in rows if q['area'] == area]
            print(f'  {area}: {sum(ok for _,ok in group)}/{len(group)}')
        for q,ok,points,note in rows:
            if note:
                print(f"  note {q['id']}: {note}")
        if missing:
            print('  missing: ' + ', '.join(missing))
        if variant == 'nosearch':
            out = args.battery.parent / 'baseline.jsonl'
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open('w') as f:
                for q,ok,points,note in rows:
                    run = json.loads((args.runs_dir / variant / f"{q['id']}.json").read_text())
                    f.write(json.dumps({'id':q['id'],'correct':ok,'score':points,'notes':note}, ensure_ascii=False) + '\n')
        failed |= bool(missing)
    return 1 if failed else 0

if __name__ == '__main__':
    raise SystemExit(main())
