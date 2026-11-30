# Plan

## Data flow (unchanged)

```text
studio.html  system = [user system] + formatting line ("Default to Markdown …")
                      + GET /studio/tools .system (= studio_tools.GUIDANCE) + date
             per-turn system = studio control policy
             tools = studio_tools.TOOLS (render_component description lists all shapes)
model -> read_skill(id) -> skills/<id>/SKILL.md -> render_component -> validator -> page renderer
```

## Touchpoints

| Path | Change |
|---|---|
| `spec/studio-rich-components/work/studio_tools.py` | `GUIDANCE["display"]` rewritten as a trigger table; render_component description's first sentences and routing tail aligned. No code change. |
| `spec/studio-rich-components/work/GUIDANCE_constant.txt`, `system_prompt_short.txt` | Mirror the new guidance (reference copies). |
| `spec/studio-rich-components/work/skills/{charts,structured-guides,diagrams,svg-drawing,code-tools}/SKILL.md` | Restore limits, examples and SVG guidance; add "accompany, never replace". |
| `spec/studio-visual-routing/cases.json` | New cases (additive). |
| `spec/studio-visual-routing/check_visual_routing.py` + `test_check_visual_routing.py` | New checker over battery receipts; self-test with sabotaged receipts. |
| `spec/studio-visual-routing/run_ab.py` | Thin driver: imports `battery`, prepends the page's formatting line (read from `studio.html`) to each arm's system so the test prompt matches the page; interleaves arms. Does not modify battery. |

## Test setup

- Backend: the Studio stack started by `~/.kaplumba/bin/studio-model-manager` (backend 9321, live gateway 18821).
- Baseline arm `current` = live gateway 18821 (repo HEAD files).
- Candidate arm `new` = a second gateway on 18830 run from a scratch copy of `~/.kaplumba/bin/stack-s93/root/server` with candidate files, same backend. One model process only.
- Effort low and high; arms interleaved per case.

## Risks

- Over-eager components on N cases: guarded by N cases in both suites.
- Long system prompt change invalidates the cached prefix once per chat (expected, one-time).
- The battery omits the per-turn control policy message; noted in implementation notes.

## Requirement → task

R1,R2 → T3 · R3 → T4 · R4,R6 → T5 · R5 → T2 · R7 → T6

## T5 runbook (tester)

Rules: do not edit any prompt, skill, harness or Studio file (`spec/studio-rich-components/**`, `~/.kaplumba/bin/**`). Do not start, stop or restart the model backend (9321) or the live gateway (18821). Never run two A/B runs at once. Do not commit.

1. Check the stack: `curl -s localhost:9321/health` and `curl -s localhost:18821/health` both return ok. If not, stop and report.
2. Candidate gateway (S = the scratchpad dir given in the prompt):
   ```bash
   rm -rf $S/cand-root && mkdir -p $S/cand-root
   cp -R ~/.kaplumba/bin/stack-s93/root/server $S/cand-root/server
   W=spec/studio-rich-components/work
   cp $W/studio_tools.py $S/cand-root/server/studio_tools.py
   rm -rf $S/cand-root/server/skills && cp -R $W/skills $S/cand-root/server/skills
   cd $S/cand-root && PYTHONPATH=$S/cand-root ~/.kaplumba/splash-runtime/.venv/bin/python -m server.studio_gateway \
       --backend http://127.0.0.1:9321 --backend-kind splash --port 18830 --model-name local/inkling-2-mini   # background
   ```
   Verify `curl -s localhost:18830/studio/tools` system contains "Pick the display from what the answer contains" and 18821's does not.
3. Runs, from `spec/studio-visual-routing/`, one after another (each prints a line per case; receipts in $S):
   ```bash
   python3 run_ab.py --port 18830 --ref-port 18821 --cases cases.json --effort low --samples 2 --out $S/new-low.json
   python3 run_ab.py --port 18830 --ref-port 18821 --cases cases.json --effort high --samples 1 --out $S/new-high.json
   python3 run_ab.py --port 18830 --ref-port 18821 --cases ../studio-rich-routing/cases.json --effort low --samples 1 --out $S/old-low.json
   python3 run_ab.py --port 18830 --ref-port 18821 --cases ../studio-rich-routing/cases.json --effort high --samples 1 --out $S/old-high.json
   ```
4. Score each receipt per arm:
   `python3 check_visual_routing.py $S/new-low.json --arm current` / `--arm new` (and new-high);
   `python3 ../studio-rich-routing/check_skill_routing.py` needs one arm per receipt, so split first:
   `python3 -c "import json,sys;d=json.load(open(sys.argv[1]));d['rows']=[r for r in d['rows'] if r['arm']==sys.argv[2]];json.dump(d,open(sys.argv[3],'w'))" $S/old-low.json new $S/old-low-new.json` (same for `current`, and old-high).
5. Report: a pass-count table (suite × effort × arm), every candidate failure with the checker message and the first 300 characters of `all_text` plus the call list, and the median `wall_s` per arm. Append the table and receipt paths to `implementation_notes.md` under a "T5 run N" heading.
6. Stop the candidate gateway (kill its PID) when done; leave 9321 and 18821 running.
