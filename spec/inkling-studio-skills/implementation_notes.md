# Implementation notes

## 2026-11-28

- User chose a built-in skill catalog starting with SVG drawing.
- User chose both an in-Studio editor and Markdown file upload.
- User chose Mac-local persistence shared across chats.
- Storage is planned at `~/.kaplumba/studio-skills/`, separate from the app bundle; built-in skill files stay read-only in the server assets.
- No implementation has started. Commit the spec before dispatching a Luna worker.
