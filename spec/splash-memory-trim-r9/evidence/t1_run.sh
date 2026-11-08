#!/bin/zsh
# Usage: run.sh <tag> <flag 0|1>  — one greedy 1024-token run, wt-memtrim9 binary, splash-chat ENGINE_ENV.
cd ~/.kaplumba/scratch/memtrim9
P=~/.kaplumba/splash-runtime/.venv/bin/python
source <(sed -n '/^hashof()/,/^}/p' ~/.kaplumba/scratch/bogus0/s_driver.sh)
H=$HOME/.kaplumba
X="{\"_BIN\":\"$H/dev/wt-memtrim9/build/splash\",\"_SAMPLING\":\"greedy\",\"SPLASH_FORCE_LOAD\":\"1\",\"SPLASH_EXPERT_EXECUTION\":\"overlap\",\"SPLASH_WEIGHT_NOCACHE\":\"1\",\"SPLASH_MOE_TILE\":\"staged\",\"SPLASH_EXPERT_STAGING_LANES\":\"1\",\"SPLASH_EXPERT_ISOLATE_BLOCKS\":\"1\",\"SPLASH_EXPERT_READ_AHEAD\":\"bounded:4\",\"SPLASH_EXPERT_PACKED\":\"$H/models/splash-iq3-packed/experts\",\"SPLASH_EXPERT_EARLY_AHEAD\":\"1\",\"SPLASH_EXPERT_PREFETCH_LIMIT\":\"10\",\"SPLASH_SSD_READERS\":\"8\",\"SPLASH_AHEAD_READERS\":\"4\",\"SPLASH_EXPERT_DEFER_AHEAD_WAIT\":\"1\",\"SPLASH_EXPERT_CACHE_POLICY\":\"lrfu\",\"SPLASH_DRAFT_MATCH_SAMPLER\":\"1\",\"SPLASH_VERIFY_SEQUENTIAL_SAMPLED\":\"1\",\"SPLASH_KEEP_LANE\":\"1\",\"SPLASH_IDLE_REPLAY\":\"1\""
[ "$2" = 1 ] && X="$X,\"SPLASH_MEMORY_BREAKDOWN\":\"1\""
X="$X}"
t=$1; rm -rf $t
/usr/bin/lockf -k /private/tmp/claude-501/kaplumba-disk.lock $P ~/.kaplumba/scratch/bogus0/probe3.py $t 1024 "$X" > $t.out 2>&1
echo "$t hash $(hashof $t/out.sse) | $(grep -h Done $t/server.log | tail -1 | sed 's/.*output/output/')"
