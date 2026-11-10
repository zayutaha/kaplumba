#!/usr/bin/env python3
"""Writes a learn/predict script (C/L/P lines) from a replay pickle using the Python twin of
TokenExpertTable, for dev/tests/engine/token_expert_table_test.cpp to replay. Usage:
token_table_script.py out.txt layers entries permille pkl..."""
import pickle, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from token_table_replay import Table
out, layers, entries, permille = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tabs = [Table(permille, entries) for _ in range(layers)]
n = 0
with open(out, 'w') as f:
    f.write(f'C {layers} {entries} {permille}\n')
    for path in sys.argv[5:]:
        for cyc in pickle.load(open(path, 'rb')):
            for L in range(layers):
                for tok, valid, exps in cyc['rows']:
                    f.write(f'P {L} {tok} ' + ' '.join(map(str, tabs[L].predict(tok))) + '\n'); n += 1
            for L in range(layers):
                for tok, valid, exps in cyc['rows']:
                    tabs[L].learn(tok, exps[L])
                    f.write(f'L {L} {tok} ' + ' '.join(map(str, exps[L])) + '\n')
print(out, n, 'predictions; python evictions', sum(t.evictions for t in tabs))
