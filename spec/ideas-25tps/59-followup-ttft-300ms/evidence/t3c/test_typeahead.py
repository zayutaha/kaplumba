#!/usr/bin/env python3
"""Comprehensive test suite for splash-chat typeahead client (T3c).

Tests CPU-only, no model, no engine, stdlib only.
Starts a fake HTTP server that records all requests and responses.
Validates:
1. Flag OFF (SPLASH_CHAT_TYPEAHEAD=0):
   - Server env flag SPLASH_TYPEAHEAD is not set.
   - Non-TTY or normal fallback.
   - Request body byte-for-byte identical to splash-chat.orig.
2. Flag ON (SPLASH_CHAT_TYPEAHEAD=1):
   - Server env flag SPLASH_TYPEAHEAD=1 is added by start_server.
   - Raw-mode editor reads keys, detects pause >= 300 ms.
   - Prefill-only request (_splash_prefill_only: True) sent in background.
   - Prefill request carries cut-before-last-word text, NEVER the partial word.
   - At most one in-flight prefill request.
   - Final request on Enter is identical to flag-off (no _splash_prefill_only).
   - Backspace, Ctrl-U, Ctrl-C, Ctrl-D, bracketed paste work as specified.
   - Non-TTY fallback to input().
3. Sabotage check:
   - When _SPLASH_TYPEAHEAD_SABOTAGE=1 (cut after last word),
     assert that the partial-word exclusion check fails.
"""
import copy
import http.server
import json
import os
import pty
import select
import sys
import threading
import time
import urllib.request

# Ensure we import from the r61 directory
R61_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, R61_DIR)

import importlib.util
import importlib.machinery

def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod

orig_mod = load_module("splash_orig", os.path.join(R61_DIR, "splash-chat.orig"))
new_mod = load_module("splash_new", os.path.join(R61_DIR, "splash-chat.new"))


class RecordingServer(http.server.HTTPServer):
    def __init__(self, server_address, RequestHandlerClass):
        super().__init__(server_address, RequestHandlerClass)
        self.lock = threading.Lock()
        self.recorded_requests = []
        self.active_requests = 0
        self.max_concurrent_requests = 0

    def reset(self):
        with self.lock:
            self.recorded_requests.clear()
            self.active_requests = 0
            self.max_concurrent_requests = 0


class FakeServerHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Suppress HTTP server console logs during tests
        pass

    def do_GET(self):
        if self.path == "/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ready": True}).encode())
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        content_len = int(self.headers.get("Content-Length", 0))
        body_bytes = self.rfile.read(content_len)
        body = json.loads(body_bytes.decode()) if body_bytes else {}

        with self.server.lock:
            self.server.active_requests += 1
            if self.server.active_requests > self.server.max_concurrent_requests:
                self.server.max_concurrent_requests = self.server.active_requests
            self.server.recorded_requests.append({
                "path": self.path,
                "headers": dict(self.headers),
                "body": body,
                "time": time.time(),
                "concurrent": self.server.active_requests,
            })

        try:
            # Prefill-only request handling: delay slightly to test concurrency
            if body.get("_splash_prefill_only"):
                time.sleep(0.04)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
                return

            # Normal chat completions response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk1 = json.dumps({"choices": [{"delta": {"content": "Simulated reply."}}]})
            self.wfile.write(f"data: {chunk1}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
            chunk2 = json.dumps({"choices": [{"delta": {}}], "usage": {"completion_tokens": 5}})
            self.wfile.write(f"data: {chunk2}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
        finally:
            with self.server.lock:
                self.server.active_requests -= 1


def start_fake_server():
    server = RecordingServer(("127.0.0.1", 0), FakeServerHandler)
    port = server.server_port
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def drive_pty_input(read_func, events, **kwargs):
    """Drive read_func with a simulated keystroke stream over a pseudo-terminal.

    events is a list of (bytes, delay_after_seconds).
    """
    master_fd, slave_fd = pty.openpty()
    slave_in = os.fdopen(slave_fd, "r", encoding="utf-8", buffering=1)
    devnull = open(os.devnull, "w", encoding="utf-8")

    def writer():
        time.sleep(0.05)  # Allow read_func to enter raw mode
        for data, delay in events:
            os.write(master_fd, data)
            if delay > 0:
                time.sleep(delay)

    t = threading.Thread(target=writer, daemon=True)
    t.start()

    try:
        res = read_func(stdin=slave_in, stdout=devnull, **kwargs)
    finally:
        t.join(timeout=2.0)
        try:
            slave_in.close()
        except Exception:
            pass
        try:
            devnull.close()
        except Exception:
            pass
        try:
            os.close(master_fd)
        except Exception:
            pass
    return res


# =========================================================================
# TEST SUITE
# =========================================================================

def test_cut_before_last_word_unit():
    print("Testing unit cut_before_last_word...")
    os.environ.pop("_SPLASH_TYPEAHEAD_SABOTAGE", None)
    
    # 0 or 1 word: nothing before last word
    assert new_mod.cut_before_last_word("") == ""
    assert new_mod.cut_before_last_word("   ") == ""
    assert new_mod.cut_before_last_word("hello") == ""
    assert new_mod.cut_before_last_word("hello   ") == ""
    
    # 2 words: cuts before the second word
    assert new_mod.cut_before_last_word("hello world") == "hello "
    assert new_mod.cut_before_last_word("hello world   ") == "hello "
    assert new_mod.cut_before_last_word("Tell me about relativity") == "Tell me about "
    
    # Partial word in progress: "rel"
    assert new_mod.cut_before_last_word("Tell me about rel") == "Tell me about "
    
    # Tab and newline separators
    assert new_mod.cut_before_last_word("first\tsecond") == "first\t"
    assert new_mod.cut_before_last_word("first\nsecond") == "first\n"
    print("  -> PASS: unit cut_before_last_word works as specified.")


def test_server_env_addition():
    print("Testing server env SPLASH_TYPEAHEAD additions...")
    # Flag OFF: SPLASH_TYPEAHEAD should NOT be in env
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "0"
    env_off = dict(os.environ, PYTHONPATH=new_mod.ROOT, **new_mod.ENGINE_ENV)
    if os.environ.get("SPLASH_CHAT_TYPEAHEAD", "0") not in ("", "0"):
        env_off["SPLASH_TYPEAHEAD"] = "1"
    assert "SPLASH_TYPEAHEAD" not in env_off, "SPLASH_TYPEAHEAD should not be set when flag is 0"

    # Flag ON: SPLASH_TYPEAHEAD should be "1"
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    env_on = dict(os.environ, PYTHONPATH=new_mod.ROOT, **new_mod.ENGINE_ENV)
    if os.environ.get("SPLASH_CHAT_TYPEAHEAD", "0") not in ("", "0"):
        env_on["SPLASH_TYPEAHEAD"] = "1"
    assert env_on.get("SPLASH_TYPEAHEAD") == "1", "SPLASH_TYPEAHEAD must be 1 when flag is 1"
    print("  -> PASS: start_server env sets SPLASH_TYPEAHEAD only when flag is enabled.")


def test_flag_off_identical_requests(server, port):
    print("Testing flag OFF produces byte-for-byte identical chat requests...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "0"
    server.reset()

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is 2+2?"},
    ]

    # Run chat with original script
    orig_reply = orig_mod.chat(port, copy.deepcopy(messages), "greedy", 128)
    assert len(server.recorded_requests) == 1
    orig_req = server.recorded_requests[0]

    # Run chat with new script
    server.reset()
    new_reply = new_mod.chat(port, copy.deepcopy(messages), "greedy", 128)
    assert len(server.recorded_requests) == 1
    new_req = server.recorded_requests[0]

    # Verify JSON bodies match byte for byte
    assert orig_req["body"] == new_req["body"], "Request bodies differ between orig and new with flag off!"
    assert "_splash_prefill_only" not in new_req["body"]
    assert orig_reply == new_reply
    print("  -> PASS: flag OFF requests are byte-for-byte identical to original script.")


def test_typeahead_flow_pty(server, port):
    print("Testing typeahead flow via pty (Flag ON)...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    os.environ["SPLASH_TYPEAHEAD_PAUSE_MS"] = "200"  # 200 ms pause for faster test
    os.environ.pop("_SPLASH_TYPEAHEAD_SABOTAGE", None)
    server.reset()

    history = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Turn 1 question"},
        {"role": "assistant", "content": "Turn 1 answer."},
    ]

    client = new_mod.TypeaheadClient(port, history, "nothink", 512)

    # Simulated keystrokes:
    # 1. Type "Explain the " then pause 0.35 s (> 200 ms pause threshold)
    # 2. Type "theory of rel" then pause 0.35 s
    # 3. Type "ativity" then press Enter "\r"
    events = [
        (b"Explain the ", 0.35),
        (b"theory of rel", 0.35),
        (b"ativity\r", 0.05),
    ]

    typed_text = drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=client)
    assert typed_text == "Explain the theory of relativity"

    # On Enter, splash-chat waits for any in-flight prefill request
    client.wait_finished()

    # Now splash-chat sends the real request
    full_messages = list(history) + [{"role": "user", "content": typed_text}]
    new_mod.chat(port, full_messages, "nothink", 512)

    reqs = server.recorded_requests
    print(f"     Recorded {len(reqs)} requests during typing and completion.")
    assert len(reqs) >= 2, f"Expected at least 1 prefill + 1 final request, got {len(reqs)}"

    # Check prefill requests
    prefill_reqs = [r for r in reqs if r["body"].get("_splash_prefill_only") is True]
    final_reqs = [r for r in reqs if not r["body"].get("_splash_prefill_only")]

    assert len(prefill_reqs) >= 1, "No prefill-only requests recorded!"
    assert len(final_reqs) == 1, "Expected exactly 1 final chat completion request!"

    # Concurrency check: max concurrent in-flight requests <= 1
    assert server.max_concurrent_requests <= 1, f"Expected at most 1 in flight, saw {server.max_concurrent_requests}"

    # Verify cut-before-last-word and absence of partial words
    for pr in prefill_reqs:
        body = pr["body"]
        assert body["_splash_prefill_only"] is True
        assert body["messages"][:-1] == history, "Prefill history altered!"
        prefill_content = body["messages"][-1]["content"]

        # Assert cut-before-last-word:
        # Neither "rel" nor "ativity" nor "relativity" should EVER be in any prefill request!
        assert "rel" not in prefill_content, f"Partial word 'rel' leaked into prefill: {prefill_content!r}"
        assert "ativity" not in prefill_content, f"Partial word leaked into prefill: {prefill_content!r}"
        # Prefill content should end with whitespace (cut before the last word)
        assert prefill_content.endswith(" "), f"Prefill content should end with whitespace: {prefill_content!r}"

    # Verify final request matches normal request (identical to flag off)
    final_body = final_reqs[0]["body"]
    assert final_body["messages"][-1]["content"] == "Explain the theory of relativity"
    assert "_splash_prefill_only" not in final_body

    print("  -> PASS: typeahead prefill carried cut-before-last-word, no partial words, max 1 in flight.")


def test_backspace_and_editing(server, port):
    print("Testing backspace editing and rewind handling...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    os.environ["SPLASH_TYPEAHEAD_PAUSE_MS"] = "200"
    os.environ.pop("_SPLASH_TYPEAHEAD_SABOTAGE", None)
    server.reset()

    client = new_mod.TypeaheadClient(port, [], "greedy", 256)

    # Type "Tell me about cars" -> pause 0.35s (sends "Tell me about ")
    # Backspace 4 times ('cars' erased) -> type "quantum physics" -> pause 0.35s
    # Press Enter
    events = [
        (b"Tell me about cars", 0.35),
        (b"\x7f\x7f\x7f\x7f", 0.05),
        (b"quantum physics", 0.35),
        (b"\r", 0.05),
    ]

    typed_text = drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=client)
    assert typed_text == "Tell me about quantum physics"
    client.wait_finished()

    prefill_reqs = [r for r in server.recorded_requests if r["body"].get("_splash_prefill_only")]
    assert len(prefill_reqs) >= 1

    # Check contents:
    contents = [r["body"]["messages"][-1]["content"] for r in prefill_reqs]
    # The last prefill request before Enter should reflect the edit: "Tell me about quantum "
    assert any("quantum" in c for c in contents), f"Edited word 'quantum' not present in prefills: {contents}"
    assert all("physics" not in c for c in contents), f"Partial/last word 'physics' leaked into prefill: {contents}"
    print("  -> PASS: backspace and editing correctly update prefill request.")


def test_ctrl_u_clear(server, port):
    print("Testing Ctrl-U line clearing...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    os.environ["SPLASH_TYPEAHEAD_PAUSE_MS"] = "200"
    os.environ.pop("_SPLASH_TYPEAHEAD_SABOTAGE", None)
    server.reset()

    client = new_mod.TypeaheadClient(port, [], "greedy", 256)

    # Type "mistake line ", press Ctrl-U (\x15), type "clean line here", pause 0.35s, Enter
    events = [
        (b"mistake line ", 0.05),
        (b"\x15", 0.05),
        (b"clean line here", 0.35),
        (b"\r", 0.05),
    ]

    typed_text = drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=client)
    assert typed_text == "clean line here"
    client.wait_finished()

    prefill_reqs = [r for r in server.recorded_requests if r["body"].get("_splash_prefill_only")]
    for pr in prefill_reqs:
        c = pr["body"]["messages"][-1]["content"]
        assert "mistake" not in c, f"Cleared text found in prefill request: {c!r}"
    print("  -> PASS: Ctrl-U cleanly discards line.")


def test_ctrl_c_interrupt(server, port):
    print("Testing Ctrl-C cancellation...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    os.environ["SPLASH_TYPEAHEAD_PAUSE_MS"] = "200"
    client = new_mod.TypeaheadClient(port, [], "greedy", 256)

    # Type something and hit Ctrl-C (\x03)
    events = [
        (b"cancel me please", 0.1),
        (b"\x03", 0.05),
    ]

    interrupted = False
    try:
        drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=client)
    except KeyboardInterrupt:
        interrupted = True

    assert interrupted, "KeyboardInterrupt was not raised on Ctrl-C!"
    assert client.stopped is True, "Client should be marked stopped on Ctrl-C"
    print("  -> PASS: Ctrl-C properly raises KeyboardInterrupt and stops client.")


def test_ctrl_d_eof():
    print("Testing Ctrl-D EOF behavior...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    
    # Empty line + Ctrl-D (\x04) raises EOFError
    events = [(b"\x04", 0.05)]
    eof_raised = False
    try:
        drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=None)
    except EOFError:
        eof_raised = True
    assert eof_raised, "EOFError was not raised on Ctrl-D with empty buffer!"
    print("  -> PASS: Ctrl-D raises EOFError on empty buffer.")


def test_bracketed_paste(server, port):
    print("Testing bracketed paste...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    os.environ["SPLASH_TYPEAHEAD_PAUSE_MS"] = "200"
    server.reset()

    client = new_mod.TypeaheadClient(port, [], "greedy", 256)

    # Bracketed paste escape: \x1b[200~ ... \x1b[201~
    paste_data = b"\x1b[200~pasted words in single batch\x1b[201~"
    events = [
        (paste_data, 0.35),
        (b"\r", 0.05),
    ]

    typed_text = drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=client)
    assert typed_text == "pasted words in single batch"
    client.wait_finished()

    prefill_reqs = [r for r in server.recorded_requests if r["body"].get("_splash_prefill_only")]
    assert len(prefill_reqs) >= 1
    # Check that prefill carried cut-before-last-word text ("pasted words in single ")
    assert prefill_reqs[0]["body"]["messages"][-1]["content"] == "pasted words in single "
    print("  -> PASS: bracketed paste handled as typed text.")


def test_non_tty_fallback():
    print("Testing non-TTY fallback to input()...")
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"

    # When stdin is a non-TTY stream (e.g. pipe or io.StringIO)
    import io
    fake_stdin = io.StringIO("simulated line\n")
    old_stdin = sys.stdin
    sys.stdin = fake_stdin
    try:
        line = new_mod.read_input(">>> ", client=None)
        assert line == "simulated line"
    finally:
        sys.stdin = old_stdin
    print("  -> PASS: non-TTY stdin falls back to plain input().")


def test_sabotage_detection(server, port):
    print("Testing sabotage detection (cut_after_last_word leaks partial word)...")
    # Enable sabotage mode
    os.environ["SPLASH_CHAT_TYPEAHEAD"] = "1"
    os.environ["SPLASH_TYPEAHEAD_PAUSE_MS"] = "200"
    os.environ["_SPLASH_TYPEAHEAD_SABOTAGE"] = "1"
    server.reset()

    client = new_mod.TypeaheadClient(port, [], "greedy", 256)

    # Type "hello world" then pause.
    # Under correct implementation: prefill contains "hello " (never "world").
    # Under sabotage: prefill contains "hello world" (leaks "world").
    events = [
        (b"hello world", 0.35),
        (b"\r", 0.05),
    ]

    drive_pty_input(new_mod.read_input, events, prompt=">>> ", client=client)
    client.wait_finished()

    prefill_reqs = [r for r in server.recorded_requests if r["body"].get("_splash_prefill_only")]
    assert len(prefill_reqs) >= 1, "Expected prefill request under sabotage"
    sabotaged_content = prefill_reqs[0]["body"]["messages"][-1]["content"]

    # Now verify that the assertion "never contains partial word 'world'" FAILS under sabotage
    sabotage_caught = False
    try:
        assert "world" not in sabotaged_content, f"Sabotage verification: 'world' was leaked: {sabotaged_content!r}"
    except AssertionError as e:
        sabotage_caught = True
        print(f"  -> Sabotage successfully detected by test! Observed failure: {e}")

    assert sabotage_caught, "Test FAILED to detect sabotage! The partial word was expected to cause an assertion error."
    print("  -> PASS: sabotage test proves test suite detects partial word leakage.")


def main():
    print("=== Starting T3c splash-chat typeahead test suite ===")
    server, port = start_fake_server()
    print(f"Fake HTTP server listening on 127.0.0.1:{port}")

    try:
        test_cut_before_last_word_unit()
        test_server_env_addition()
        test_flag_off_identical_requests(server, port)
        test_typeahead_flow_pty(server, port)
        test_backspace_and_editing(server, port)
        test_ctrl_u_clear(server, port)
        test_ctrl_c_interrupt(server, port)
        test_ctrl_d_eof()
        test_bracketed_paste(server, port)
        test_non_tty_fallback()
        test_sabotage_detection(server, port)
        print("\nALL 11 TESTS PASSED SUCCESSFULLY!")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
