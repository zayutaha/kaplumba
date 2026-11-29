#!/bin/sh
exec /usr/bin/time -l -o "$TA1_TIME_LOG" "$TA1_REAL_BIN" "$@"
