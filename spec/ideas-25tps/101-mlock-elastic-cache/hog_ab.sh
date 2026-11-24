#!/bin/zsh
# usage: hog_ab.sh <outdir> <hogGB>  — runs OFF/LOCK quick A/B while a memory hog holds <hogGB> GB (0 = no hog)
O=$1; G=$2; R=/Users/zayaantaha/coding/kaplumba/spec/ideas-25tps; B=$HOME/.kaplumba/dev/wt-101-lock/build-101/splash
if [ "$G" != 0 ]; then /usr/bin/python3 -c "
import time,sys
a=bytearray(int($G*2**30))
for i in range(0,len(a),16384): a[i]=1
print('hog ready',flush=True); time.sleep(7200)" > $O/hog.log 2>&1 & HOG=$!; sleep 20; fi
python3 -u $R/69-ten-gb-no-loss/bench/run69q93.py $O 2 --scen tg4 --bin $B "OFF:EXPM=4540M" "LOCK:EXPM=4540M;SPLASH_MLOCK=1"
[ -n "$HOG" ] && kill $HOG
