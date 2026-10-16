# Third-party notices

## Unsloth Studio visual reference

The chat shell was implemented after inspecting Unsloth Studio at repository
`https://github.com/unslothai/unsloth`, commit
`ec411c3f74495cabbe9236be9e1b6ad32d4960ba`. The retained screen follows the
chat layout, colors, typography, and interaction pattern. The current compact
Kaplumba React components and stylesheet are independently written; upstream
Studio TSX components and stylesheet are not shipped in the runtime bundle.
The upstream license text is retained at `LICENSE.AGPL-3.0` for provenance.

## Fonts and dependencies

The interface uses Figtree from `@fontsource-variable/figtree`. Markdown is
rendered with `marked` and sanitized with DOMPurify. Dependency versions are
pinned in `package-lock.json`; their license files remain in the npm packages.
