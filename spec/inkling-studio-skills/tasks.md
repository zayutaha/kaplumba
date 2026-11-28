# Tasks

- [ ] T1 — Add read-only bundled `skills/svg-drawing/SKILL.md` with contrast, viewBox, layering, safe SVG, and transparent-canvas guidance. File: external Studio server skill asset. Verify content and catalog metadata.
- [ ] T2 — Add a safe skill registry plus model `list_skills` and `read_skill` tools. Files: external `studio_tools.py`. Verify built-in/user listing and reject traversal, unknown ids, and symlink escapes.
- [ ] T3 — Add bounded local skill CRUD routes with atomic writes under `~/.kaplumba/studio-skills/`. File: external `studio_gateway.py`. Verify create/read/update/delete, restart persistence, duplicate ids, bad UTF-8/frontmatter, wrong suffix, size boundary, and write rollback.
- [ ] T4 — Add a Studio Skills view with list, editor, `.md` upload, edit, delete, and refresh. File: external `studio.html`. Verify built-in read-only controls, user skill CRUD, and screenshots.
- [ ] T5 — Show the compact skill index in model guidance and have Inkling read the SVG skill before drawing. Files: external `studio_tools.py` and `studio.html`. Verify the tool sequence and rendered output through the existing Studio UI.
- [ ] T6 — Run integration/security checks, restart only the gateway, and capture screenshots for the skills view, editor/upload, and SVG drawing. Files: external service and notes. Verify current Studio chat/image/search/tool flows remain intact.
