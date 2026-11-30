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
