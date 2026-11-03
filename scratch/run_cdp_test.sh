#!/bin/bash
set -e

./target/debug/examples/mock_web 3300 &
MOCK_PID=$!

cleanup() {
    kill $CHROME_PID 2>/dev/null || true
    kill $MOCK_PID 2>/dev/null || true
}
trap cleanup EXIT

sleep 1

"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
    --headless=new \
    --remote-debugging-port=9222 \
    --window-size=1440,1000 \
    http://127.0.0.1:3300/chat &
CHROME_PID=$!

sleep 2

node scratch/test_pause.mjs
