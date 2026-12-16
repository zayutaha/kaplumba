# Studio Memory & Personalization

## Goal

Let the user manage personal and project memories locally in Settings or by asking Studio in chat. Preserve the memory context of conversations that have already started.

## Restrictions

- Serve memory and project endpoints only to loopback peers using the gateway's own origin.
- Default to on for new regular chats. Temporary chats cannot use memory.
- Editing or deleting saved memories must affect future chats only.
- Shared prefix caching must distinguish memory snapshots and ordinary chats.

## Requirements and acceptance

1. Persist project and memory CRUD across gateway restarts. Test exact scope listing, personal plus project resolution, concurrent writes and cascading delete.
2. Expose the local API and provide Projects, composer Memory and Settings Personalization controls. Exercise CRUD and request validation without opening a socket.
3. Freeze the applicable memory block and cache salt on first send. Test default on, opt-out, private mode, persistence, project separation and changes between conversations.
4. Preserve the same configurable store through model switches. Run the model-manager unit tests.
5. Offer a memory tool in memory-enabled chats on tool-capable models. Let it save, update and delete Personal notes or notes in the chat's project through the local store. Use Studio's existing tool approval settings. Test rejected requests, scoped writes, and the changed prompt and cache salt in a new chat.
6. Purge old conversation data on New Chat while preserving the reusable prefix for the destination's current memory scope. Consecutive new chats with unchanged memories must pass the same digest salt and matching prefix tokens to the purge endpoint. Verify that the next chat can reuse the retained prefix in the Node cache mock.

## Open questions

None.
