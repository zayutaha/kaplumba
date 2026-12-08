#!/usr/bin/env python3
"""Score saved battery runs. Rubric checks may use adjacent .judge.json files."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip().casefold()

def score(q, run, run_path):
    answer = run.get('answer', '')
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
        total = len(expected); points = sum(norm(x) in norm(answer) for x in expected)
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
