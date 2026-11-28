# Plan

## Architecture and data flow

Studio owns a local skill catalog. The bundled `svg-drawing/SKILL.md` lives beside the existing Studio server assets and is read-only. User-added skills live in `~/.kaplumba/studio-skills/<skill-id>/SKILL.md`, outside the versioned app bundle. The existing localhost Studio gateway exposes bounded list/create/update/delete endpoints for the UI. Its tool endpoint adds `list_skills` and `read_skill`; these can resolve only ids in the registry and return Markdown, never a caller-provided path. `/studio/tools` includes a compact current skill index in the system guidance. Full skill text enters a conversation only as the result of `read_skill`.

Data flow:

```text
Studio Skills view ── list/create/update/delete ──> local gateway ──> user skills dir
Inkling ── list_skills/read_skill(id) ────────────> tool runner ──> registered SKILL.md
                 compact catalog in prompt ───────> choose relevant skill
```

## Touchpoints

- `~/.kaplumba/bin/stack-s93/root/server/skills/svg-drawing/SKILL.md`: built-in, read-only SVG authoring instructions.
- `~/.kaplumba/bin/stack-s93/root/server/studio_gateway.py`: local skill-management routes with strict id/content validation and atomic writes.
- `~/.kaplumba/bin/stack-s93/root/server/studio_tools.py`: compact catalog, `list_skills` and `read_skill` schemas, safe id resolver, and built-in/user skill enumeration.
- `~/.kaplumba/bin/stack-s93/root/server/studio.html`: Skills navigation/view; list, editor, upload, edit/delete interactions; update skill list without model reload.
- `~/.kaplumba/studio-skills/`: user-owned persistent data only. Each directory contains one `SKILL.md`.

## Interfaces and formats

- Skill id: lowercase kebab-case `[a-z0-9]+(?:-[a-z0-9]+)*`, 1–64 chars; generated from the name, unique across bundled and user skills.
- Markdown upload: `.md` only, UTF-8, maximum 65,536 bytes. Optional frontmatter provides `name` and `description`; the editor exposes those fields separately from Markdown content.
- Catalog response: stable id, name, description, built-in/read-only flag, and content byte count; never returns all user content in the catalog.
- `read_skill` accepts only a registered id and returns at most 64 KiB of text. Resolve root and candidate paths, reject symlinks and any path outside the allowed root.
- Writes use a temporary file in the target directory followed by atomic replace; reject duplicates instead of silently overwriting. Editing uses an explicit update operation.

## Sequencing

1. T1: Add the bundled SVG drawing skill and validate its content/metadata.
2. T2: Add registry and model list/read tools with allowlisted path resolution.
3. T3: Add bounded local CRUD routes and failure-path checks.
4. T4: Add Studio Skills navigation, list, editor, upload, edit, delete, and refresh.
5. T5: Add compact model-facing skill index and usage instructions; read SVG skill then draw in Studio.
6. T6: Run security/API checks, restart the gateway (not Splash), and verify editor/upload/read/draw via browser screenshots.

## Risks and fallbacks

- Large or volatile skill indexes increase every system prefix. Keep summaries short and omit full skill bodies until requested.
- Bad frontmatter must not break listing. Treat missing/invalid metadata as a validation error for uploads and show it to the user.
- A malicious skill id must not escape the storage root, including through symlinks. Resolve paths and reject any canonical path outside the root.
- Atomic save failures leave the previous file intact; report the error without deleting existing skill data.
- Browser local storage is not the source of truth; a gateway restart must not remove user skills.

## Requirement mapping

| Requirement | Task |
|---|---|
| R1 built-in SVG skill | T1 |
| R2 catalog in Studio | T2, T4 |
| R3 editor/upload/edit/delete | T3, T4 |
| R4 local persistence | T3 |
| R5 list/read model tools | T2, T5 |
| R6 path/content security | T2, T3, T6 |
| R7 existing chat behavior | T4, T6 |
