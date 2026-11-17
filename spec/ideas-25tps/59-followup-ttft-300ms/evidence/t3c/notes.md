# T3c: splash-chat client typeahead prefill

## Summary

Implemented client-side type-ahead prefill for `splash-chat` behind the environment flag `SPLASH_CHAT_TYPEAHEAD=1` (default OFF, preserving byte-for-byte identical behavior to `splash-chat.orig`).

Files delivered in `/Users/zayaantaha/.kaplumba/scratch/research/agy/r61/`:
- `splash-chat.new`: Complete executable client with raw-mode line editor and background prefill client.
- `test_typeahead.py`: CPU-only test suite with simulated pty terminal driving and a mock HTTP server.
- `notes.md`: This implementation and verification report.

No files were created or modified outside `/Users/zayaantaha/.kaplumba/scratch/research/agy/r61/`. `~/.kaplumba/bin/splash-chat` was NOT modified.

---

## Technical Design & Behavior

### 1. Opt-In Flag & Server Environment (`SPLASH_CHAT_TYPEAHEAD`)
- Defaults to OFF (`0` or unset).
- When OFF:
  - `start_server` does NOT set `SPLASH_TYPEAHEAD=1`.
  - Line reading falls back to Python's standard `input("\n>>> ")`.
  - Requests sent to `/v1/chat/completions` are byte-for-byte identical to `splash-chat.orig`.
- When ON (`SPLASH_CHAT_TYPEAHEAD=1`):
  - `start_server` passes `SPLASH_TYPEAHEAD=1` in the child server's environment.
  - Active chat loop uses the raw-mode line editor when stdin is a TTY (falls back to `input()` when stdin is redirected or non-TTY).

### 2. Raw-Mode Line Editor (`termios`/`tty`)
- Uses `tty.setraw()` and restores terminal settings in a `try ... finally` block with `termios.tcsetattr(..., termios.TCSANOW, old_settings)`.
- Features supported:
  - **Printable characters**: inserted into buffer, rendered with ANSI column positioning.
  - **Backspace** (`\x7f` / `\x08`): deletes preceding character and redraws prompt + buffer.
  - **Ctrl-U** (`\x15`): clears line buffer and resets display.
  - **Ctrl-C** (`\x03`): raises `KeyboardInterrupt`, cleanly stops background worker, restores terminal.
  - **Ctrl-D** (`\x04`): raises `EOFError` when buffer is empty to exit chat loop.
  - **Enter** (`\r` / `\n`): submits buffer to chat.
  - **Bracketed paste** (`\033[200~` ... `\033[201~`): parses enclosed text and inserts characters as typed text without special delimiters.
  - **Arrow keys & cursor**: Left/Right arrows, Home/End supported without emitting escape garbage.

### 3. Typing Pause & Word Boundary Logic
- Pause duration is configurable via `SPLASH_TYPEAHEAD_PAUSE_MS` (default `300` ms).
- Evaluated via `select.select([fd], [], [], sel_timeout)` on `sys.stdin`.
- While typing continues within the pause window, typing is completely unblocked and zero requests are dispatched.
- Once typing pauses for $\ge 300$ ms, `cut_before_last_word(text)` calculates the stable prefix:
  - Locates the last word boundary (whitespace ` `, `\t`, `\n`).
  - Cuts strictly *before* the last (possibly incomplete) word.
  - Returns `""` if only 0 or 1 word has been typed.
  - Never leaks the trailing partial word into prefill.

### 4. Background Concurrency & Lifecycle (`TypeaheadClient`)
- **Non-blocking**: Requests run in a daemon thread; key events are processed immediately by the main loop.
- **At most one in flight**: A mutex protects request submission. If the user continues typing while a prefill is in flight, the latest cut text is stored in `pending_text`. Upon completion of the in-flight request, the worker automatically fires the latest pending text if it differs from the last sent text.
- **Rewinds & Edits**: If text before the cut is edited (e.g., via backspace or Ctrl-U), the next send covers the new prefix; the engine/server handles kept-lane prefix reuse and rewinds.
- **On Enter**: `client.wait_finished()` waits for any in-flight prefill request to complete (or cancel) before `chat()` submits the normal completion request with full text.

---

## Sabotage Verification

As required by `AGENTS.md` and the task specification:
- Function `cut_after_last_word(text)` implements the sabotaged behavior by including the last (partial) word in the prefill request.
- Sabotage is enabled via `_SPLASH_TYPEAHEAD_SABOTAGE=1`.
- `test_typeahead.py` includes `test_sabotage_detection()`:
  - In normal mode: asserts that prefill requests contain only stable prefix text and *never* contain the partial word being typed.
  - In sabotage mode: asserts that the test failure is triggered.
  - Observed output:
    ```
    Sabotage verification: 'world' was leaked: 'hello world'
    ```
  - Confirms the test suite accurately detects partial-word leakage.

---

## Test Execution Results

Run command: `python3 /Users/zayaantaha/.kaplumba/scratch/research/agy/r61/test_typeahead.py`

```text
=== Starting T3c splash-chat typeahead test suite ===
Fake HTTP server listening on 127.0.0.1:51666
Testing unit cut_before_last_word...
  -> PASS: unit cut_before_last_word works as specified.
Testing server env SPLASH_TYPEAHEAD additions...
  -> PASS: start_server env sets SPLASH_TYPEAHEAD only when flag is enabled.
Testing flag OFF produces byte-for-byte identical chat requests...
Simulated reply.
[5 tok · TTFT 0.0s · 382.7 tok/s · greedy]
Simulated reply.
[5 tok · TTFT 0.0s · 265.5 tok/s · greedy]
  -> PASS: flag OFF requests are byte-for-byte identical to original script.
Testing typeahead flow via pty (Flag ON)...
Simulated reply.
[5 tok · TTFT 0.0s · 328.5 tok/s · nothink]
     Recorded 3 requests during typing and completion.
  -> PASS: typeahead prefill carried cut-before-last-word, no partial words, max 1 in flight.
Testing backspace editing and rewind handling...
  -> PASS: backspace and editing correctly update prefill request.
Testing Ctrl-U line clearing...
  -> PASS: Ctrl-U cleanly discards line.
Testing Ctrl-C cancellation...
  -> PASS: Ctrl-C properly raises KeyboardInterrupt and stops client.
Testing Ctrl-D EOF behavior...
  -> PASS: Ctrl-D raises EOFError on empty buffer.
Testing bracketed paste...
  -> PASS: bracketed paste handled as typed text.
Testing non-TTY fallback to input()...
>>>   -> PASS: non-TTY stdin falls back to plain input().
Testing sabotage detection (cut_after_last_word leaks partial word)...
  -> Sabotage successfully detected by test! Observed failure: Sabotage verification: 'world' was leaked: 'hello world'
  -> PASS: sabotage test proves test suite detects partial word leakage.

ALL 11 TESTS PASSED SUCCESSFULLY!
```
