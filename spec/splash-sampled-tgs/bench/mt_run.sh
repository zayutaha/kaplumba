#!/bin/zsh
# Usage: mt_run.sh <tag> '<extra json pairs>'
cd ~/.kaplumba/scratch/bogus0
P=~/.kaplumba/splash-runtime/.venv/bin/python
BASE='"SPLASH_EXPERT_ISOLATE_BLOCKS":"1","SPLASH_EXPERT_READ_AHEAD":"baseline","SPLASH_EXPERT_PACKED":"/Users/zayaantaha/.kaplumba/models/splash-iq3-packed/experts","SPLASH_EXPERT_EARLY_AHEAD":"1","SPLASH_EXPERT_PREFETCH_LIMIT":"10","SPLASH_SSD_READERS":"8","SPLASH_AHEAD_READERS":"4","SPLASH_EXPERT_DEFER_AHEAD_WAIT":"1","SPLASH_EXPERT_CACHE_POLICY":"lrfu","SPLASH_DRAFT_MATCH_SAMPLER":"1","SPLASH_VERIFY_ADAPTIVE_SAMPLED":"1"'
t=$1; rm -rf $t
/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $P mt_probe.py $t "{$BASE${2:+,$2}}" 2>&1 | grep -v -i zoxide
