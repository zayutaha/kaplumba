#!/bin/sh
trap '' TERM INT
/usr/bin/time -l /Users/zayaantaha/.kaplumba/dev/wt-800-p3a/build-p3a/splash "$@" 2>> /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/58-prefill-800-exact/evidence/p3.1/footprint/time-off3.stderr
exit $?
