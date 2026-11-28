# Studio skills for Inkling

## Goal

Add a built-in skill catalog to the existing Unsloth-style Studio, starting with a detailed SVG drawing skill, and let the user create, edit, upload, and remove skills in Studio. Keep user skills on this Mac so they are available across all chats. Inkling should see the catalog in its available instructions and read a relevant skill only when needed.

## Non-goals / restrictions

- Do not read arbitrary paths from the user's Mac through the skill tools.
- Do not execute skill contents; they are plain Markdown instructions.
- Do not change model weights, sampler values, KV format, or the Splash launcher.
- Do not expose another user's skills or add multi-user behavior.
- Built-in skills are read-only. User-created skills are stored separately and can be edited or deleted.
- Accept Markdown only; cap each skill file at 64 KiB UTF-8.
- Keep model-facing skill listing compact: do not inject full skill contents into every chat prompt.

## Requirements

1. Bundle a read-only `svg-drawing` skill with practical composition, color contrast, transparent-by-default canvas, explicit-background preservation, SVG safety, and one-call rendering guidance.
2. Show the available skills list in Studio, initially including the built-in SVG drawing skill.
3. Provide a Studio Skills view with an editor and Markdown file upload. Users can create, edit, and delete their own skills; built-in skills cannot be changed or deleted.
4. Store user skills on this Mac under `~/.kaplumba/studio-skills/`, available to every Studio chat and retained across gateway restarts.
5. Give Inkling tools to list available skill names/descriptions and read a selected skill by stable id. The prompt carries the compact index; full instructions are loaded only when a skill is relevant.
6. Restrict read/list tools to the bundled skill and registered files under the Studio skills directory. Reject path traversal, symlink escapes, duplicate ids, invalid UTF-8, non-Markdown uploads, and files over 64 KiB.
7. Keep current chat, attachment, drawing, search, and tool behavior working while the Skills view is added.

## Acceptance criteria

- Studio displays the built-in `svg-drawing` skill and its description.
- An SVG skill file can be opened and read through the model tool; Inkling then calls `draw_svg` and Studio renders the result.
- A user can create a skill in the editor, upload a `.md` skill, edit it, delete it, and see the list update without reloading the model.
- A user skill remains after gateway restart and is available in a different chat.
- Built-in content stays read-only; traversal, symlink, malformed, duplicate-id, non-Markdown, and oversize requests fail without modifying stored skills.
- Browser screenshots show the Skills view, editor/upload path, and built-in SVG skill. A drawing screenshot confirms the loaded skill can guide a visible drawing.

## Open questions

None. The user selected a built-in catalog starting with SVG drawing, both an editor and file upload, and Mac-local persistence across all chats.
