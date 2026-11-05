#!/bin/bash
# exit 0 if another disk test (read-ab driver/replay), ssd_*, kaplumba/splash proc is running
ps -axww -o args= | grep -E 'read-ab/driver\.sh|read-ab/replay|(^|/)ssd_(ceiling|probe)( |$)|(^|/)(kaplumba|splash)( |$)' | grep -v -E 'grep|busy\.sh|zsh -c' >/dev/null
