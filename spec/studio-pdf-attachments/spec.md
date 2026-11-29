# PDF attachments in Studio

## Goal

Let users attach one or more PDFs in the Unsloth-style Studio composer. Show only the first page as a cover preview with a circular loading indicator while the existing server renderer prepares all pages. Enable Send only after preparation succeeds, then send the original PDF through the existing request path so every page screenshot and extracted page text reaches the model.

## Non-goals / restrictions

- Keep the existing server-side PDFium renderer and its bounded worker; do not add another PDF renderer or a new Python path.
- Preserve exact model weights and KV values. Keep prior saved message ordering unchanged; for newly attached images, place the image before the prompt text so the image prefix can be prepared first.
- Do not render every page in the browser or display a page-thumbnail grid.
- Do not send a user query while a PDF is still processing or has failed processing.
- Keep saved-chat PDF follow-ups working without storing large base64 PDFs in localStorage: persist the source Blob in a dedicated IndexedDB object store and keep only its id/name in the chat record. Delete stored PDFs with their chat and revoke temporary object URLs when removed or sent.
- Do not exceed the server's existing 64-page-per-request limit; multiple PDFs share that limit.
- Keep server limits and error responses authoritative (64 MiB source budget, rendered-size/time limits, password-protected PDFs rejected).

## Requirements

1. Studio's file picker and drag/drop accept `application/pdf` and `.pdf`, including files whose MIME type is missing but whose extension is `.pdf`.
2. Studio allows multiple PDF attachments, but preparation and the final request enforce the existing shared limit of 64 pages.
3. Each PDF attachment displays a first-page cover preview and a circular loading indicator while a preflight request passes the PDF through `/apply-template` and the existing bounded server renderer.
4. Once all attached PDFs preflight successfully, replace the spinner with a ready state and enable Send. If processing fails, show the server error beside the PDF and keep Send disabled until the failed PDF is removed or successfully retried.
5. The final Studio chat request includes the original PDF(s) as inline `file` content parts in their original attachment order. The server renders all page screenshots and extracted page text through its existing cached pipeline.
6. Existing text and image attachment behavior, prompt construction, streaming, stop, and follow-up behavior continue to work.
7. Removing a PDF cancels any stale preflight where possible and revokes its preview URL. A preflight completion from a removed/replaced attachment must not mark another attachment ready.
8. The visible cover/loading state is accessible: useful status text is exposed to assistive technology, and the spinner is decorative.
9. Saved chats retain local PDF attachments across reloads through IndexedDB; chat message records in localStorage contain only attachment ids and filenames. Missing or quota-failed attachment storage is reported clearly and never silently sends a chat without its PDF.
10. Deleting one chat or clearing all chats deletes its stored PDF Blobs; temporary chats do not persist PDFs.
11. Selecting or dropping an image starts a silent image-only model prefill before Enter. Show a small circular preparation state and do not enable Send until preparation succeeds; removing/replacing the image cancels or invalidates stale work.
12. A newly composed message serializes attached image parts before the user's typed text. Existing saved image turns keep their prior text/image order so their cached prefix is not rewritten.

## Acceptance criteria

- A test proves PDF MIME and extension detection, multiple-PDF shared page-limit behavior, and that Send remains disabled for processing/failed attachments and becomes enabled after all PDFs succeed.
- A test proves Studio serializes the PDF as an inline `file` content part while retaining adjacent text and image parts in order.
- A storage test proves PDF Blobs survive a saved-chat reload, are absent from the localStorage chat record, and are removed when the chat is deleted.
- A live gateway test preflights a PDF, then submits a query with that PDF; all pages are accepted and the request uses the existing document rendering path.
- Negative tests cover malformed, encrypted, over-size, and over-page-limit PDFs; errors are visible and do not permit accidental send.
- A browser-level check confirms only the first page is previewed, a circular spinner appears during processing, and it clears on success or error.
- A gateway test confirms image prefill starts after attachment without query text, and the final prompt reuses the prepared image prefix with image parts before prompt text.
- Existing relevant Studio attachment, server document, and protocol tests pass.

## Open questions

None. The user confirmed a shared 64-page cap, multiple PDFs, cover-only preview, circular loading state, send gating, and reuse of the server's current page-image plus page-text behavior.
