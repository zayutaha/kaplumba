#!/bin/zsh
# usage: run.sh <tag> <draft_n_max> <ngl> [n_predict]
tag=$1; N=$2; NGL=$3; NP=${4:-200}
D=~/.kaplumba/scratch/mtpacc/$tag; mkdir -p $D
T=~/.kaplumba/models/splash-iq3/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
M=/Users/zayaantaha/Downloads/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/mtp-Qwen3.8-Flash-Next-Q8_0.gguf
S=~/.kaplumba/scratch/llamabuild/bin/llama-server
sysctl -n vm.swapusage > $D/swap-before.txt
LLAMA_ARG_LOAD_MODE=mmap $S -m $T -md $M --spec-type draft-mtp --spec-draft-n-max $N -ngl $NGL -ngld $NGL -c 4096 -nr --no-warmup -fit off --port 18431 -np 1 --temp 0 > $D/server.log 2>&1 &
P=$!
# watchdog: kill on swap growth > 1.5 GB or after 40 min
( base=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'); for i in $(seq 1 2400); do sleep 1; kill -0 $P 2>/dev/null || exit; u=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'); if (( u - base > 1500 )); then echo "SWAP KILL $u" >> $D/server.log; kill -9 $P; exit; fi; done; echo TIMEOUT >> $D/server.log; kill -9 $P ) &
W=$!
for i in $(seq 1 600); do curl -sf localhost:18431/health >/dev/null && break; kill -0 $P 2>/dev/null || break; sleep 1; done
python3 - $NP > $D/resp.json <<'PY'
import json,sys,urllib.request
p="Write a comprehensive field guide for a systems engineer designing a reliable, high-performance single-user AI inference server. Cover model loading, memory budgeting, file-backed expert weights, speculative decoding, exact token verification, SSD read scheduling, concurrency, observability, failure recovery, and performance testing. Use 12 numbered sections. For every section, explain the key design choices, give a concrete example, and list at least three failure modes with mitigations. Write at least 1,500 words, continue through every section, and do not end with a short summary."
b=json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":int(sys.argv[1]),"temperature":0,"top_k":1,"chat_template_kwargs":{"enable_thinking":False}}).encode()
r=urllib.request.urlopen(urllib.request.Request("http://localhost:18431/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=3600)
print(r.read().decode())
PY
kill $P 2>/dev/null; sleep 2; kill -9 $P 2>/dev/null; kill $W 2>/dev/null
sysctl -n vm.swapusage > $D/swap-after.txt
grep -E "draft acceptance|eval time|SWAP|TIMEOUT|error|failed" $D/server.log | tail -6
python3 -c "import json;d=json.load(open('$D/resp.json'));print(d.get('timings'));print(repr(d['choices'][0]['message'].get('content','')[:200]))" 2>&1 | tail -2
