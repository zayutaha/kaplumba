import json, glob, os, statistics, sys

def med(xs):
    return statistics.median(xs) if xs else None

def summarize(path):
    d = json.load(open(path))
    turns = d.get('steps', [])
    tgs = [t.get('tgs') for t in turns if t.get('tgs') is not None]
    # last turn status_delta has cumulative deltas across all turns; use sum over turns of decode read bytes
    read_bytes = 0
    routed = 0
    loads = 0
    outtok = 0
    for t in turns:
        sd = t.get('status_delta', {})
        read_bytes += sd.get('streamed_experts.decode.read_bytes', 0)
        routed += sd.get('streamed_experts.decode.routed', 0)
        loads += sd.get('streamed_experts.decode.loads', 0)
        use = t.get('usage', {})
        outtok += use.get('completion_tokens', 0)
    mbpt = read_bytes / outtok / 1e6 if outtok else None
    rdpt = loads / outtok if outtok else None
    # hit rate: use decode hit_rate from last turn (cumulative) if present
    hit = None
    if turns:
        hit = turns[-1].get('status_delta', {}).get('streamed_experts.decode.hit_rate')
    # cycle ms: from done_lines tokens/cycle and tgs -> ms/token = 1000/tgs
    mspt = [1000.0/tg for tg in tgs if tg]
    return dict(tgs=tgs, tgs_med=med(tgs), mbpt=mbpt, rdpt=rdpt,
                hit=hit, fp_steady=d.get('fp_steady'), fp_peak=d.get('fp_peak'),
                outtok=outtok, mspt_med=med(mspt))

files = sys.argv[1:]
for p in files:
    try:
        s = summarize(p)
        print(os.path.relpath(p, '/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps'), '|',
              'tgs', s['tgs'], '| med %.2f'%s['tgs_med'] if s['tgs_med'] else '| med NA',
              '| MB/tok %.1f'%s['mbpt'] if s['mbpt'] else '| MB/tok NA',
              '| rd/tok %.0f'%s['rdpt'] if s['rdpt'] else '| rd/tok NA',
              '| hit %s'%s['hit'],
              '| ms/tok %.2f'%s['mspt_med'] if s['mspt_med'] else '| ms/tok NA',
              '| fp %.2fG'%(s['fp_steady']/1e9) if s['fp_steady'] else '')
    except Exception as e:
        print(p, 'ERROR', e)
