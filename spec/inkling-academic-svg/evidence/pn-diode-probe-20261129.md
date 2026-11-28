# Forward-biased p-n diode live Studio probe — 2026-11-29

Tested through the real Studio UI in isolated headless Firefox, with the existing single model process. Prompt requested a forward-biased p-n junction circuit; test cap was raised from the UI default 256 to 4,096 tokens. A test-only request wrapper forced `tool_choice=draw_svg` to isolate the draw route, then the exact same content still did not yield an SVG.

Request sent `chat_template_kwargs.enable_thinking=false`, `reasoning_effort=none`, `max_tokens=4096`, and forced draw tool choice. Response completed without error but used 4,096 completion tokens, of which 4,094 were classified as reasoning; it had no tool calls. Studio displayed no assistant text/image. Screenshot: `pn-diode-no-render-20261129.png`.

This is a failed acceptance probe. It does not establish that the SVG sanitizer/render path is broken; the model never called the tool. Repeating with a still larger output cap would spend more time without proving the requirement, so first inspect the served model/template’s reasoning behavior and source provenance. The live service reports `reasoning_switch=false`; the UI request value alone does not prove the model stopped reasoning.
