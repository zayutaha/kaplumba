# Implementation screenshot

`kaplumba-chat-new-dark-1440x900.png` is the new Vite chat shell rendered at
1440×900 in headless Chrome. The Rust server was not running, so the header
shows the expected unavailable API status and the composer is disabled. It is a
layout check, not a real-model interaction or parity proof.

Compared with `upstream-chat-new-dark-1440x900.png`, the retained shell keeps the
280 px sidebar, centered greeting/composer, 744 px composer width, dark surfaces,
and Figtree/Space Grotesk typography. The Kaplumba build omits Studio's model
selector, Projects, Model Hub, Library, Images, Train, Search, tools, voice and
attachment actions; it exposes Sampling in the header and recent saved chats in
the sidebar. API/model readiness differs because the two screenshots do not
share a running backend fixture.

The runtime component and stylesheet are currently a compact React adaptation,
not copied Unsloth TSX/CSS files. The pinned upstream source audit and screenshot
are retained to make that implementation deviation explicit. Exact source-level
component parity remains unmet.
