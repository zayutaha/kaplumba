# Implementation notes

- 2026-11-29: User confirmed multiple PDFs with one shared 64-page cap; show only the first-page cover with a circular loader; keep Send disabled until successful processing; send every rendered page plus the existing extracted page text.
- Live UI currently excludes `.pdf` from `#file` and `addFiles()` only handles images and text. Drag/drop routes through the same `addFiles()` function.
- Existing backend path is present: `server/api_shapes.py::_user_content()` accepts `type:"file"`; `server/documents.py::file_content()` and `pdf_content()` render bounded pages, include extracted page text and PNG page images, enforce size/page/render limits, and cache output by PDF digest. `server/frontend.py::apply_template()` calls `_prepare_prompt()`, so `/apply-template` should pre-render/cache without model inference.
- Live system renderer cap is `MAX_IMAGE_SPANS=64`; document request budget shares remaining pages across inline PDFs. Source input is capped at 64 MiB and worker footprint at 1 GiB with a 30 s worker timeout.
- Live Studio page is `~/.kaplumba/bin/stack-s93/root/server/studio.html`; editable UI source worktree is `~/.kaplumba/dev/wt-rebuild/server/studio.html` and contains unrelated dirty changes. Patch narrowly; never overwrite or stage unrelated edits.
- No implementation started yet; T1-T3 remain unchecked until tests pass and each task is committed.
