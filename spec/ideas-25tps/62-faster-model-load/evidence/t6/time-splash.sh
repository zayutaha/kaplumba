#!/bin/sh
/usr/bin/time -l /Users/zayaantaha/.kaplumba/dev/wt-62/build-62/splash "$@" <&0 &
time_pid=$!
forward_signal() {
  child_pid=$(pgrep -P "$time_pid" | head -1)
  if [ -n "$child_pid" ]; then
    kill -TERM "$child_pid"
  fi
  wait "$time_pid"
  exit $?
}
trap forward_signal TERM INT
wait "$time_pid"
