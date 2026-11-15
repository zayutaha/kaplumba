#!/usr/bin/env python3
"""
Comprehensive verification and sabotage tests for elastic-context-memory & 16k sliding window.
Complies with AGENTS.md §3.4 (sabotage testing and failure confirmation).
"""
import sys
import copy

def trim_sliding_window(messages, max_tokens=16384, log_warning=True):
    """If conversation history approaches max_tokens, warn and trim oldest user/assistant pairs."""
    has_sys = 1 if messages and messages[0].get("role") == "system" else 0
    trimmed = False
    while len(messages) > has_sys + 2:
        total_chars = sum(len(m.get("content", "")) for m in messages)
        est_tokens = total_chars // 3.5
        if est_tokens <= max_tokens - 1024:
            break
        del messages[has_sys:has_sys + 2]
        trimmed = True
    if trimmed and log_warning:
        print(f"[warning: context exceeded {max_tokens} tokens; applying sliding window eviction to oldest messages]")
    return trimmed

def simulate_chat_with_server_error(messages, max_context=16384):
    """Simulates client receiving a context-length error from the server and performing reactive eviction."""
    calls = []
    def fake_server_call(msgs):
        calls.append(len(msgs))
        total_chars = sum(len(m.get("content", "")) for m in msgs)
        if total_chars > max_context * 3.5:
            return {"error": f"Prompt plus generation exceeds context limit {max_context}"}
        return {"choices": [{"delta": {"content": "Simulated assistant reply."}}]}

    # Client retry loop matching splash-chat chat()
    while True:
        resp = fake_server_call(messages)
        if "error" in resp:
            err_msg = str(resp["error"])
            if "context" in err_msg.lower():
                print(f"[warning: context reached {max_context} tokens; applying sliding window eviction]")
                has_sys = 1 if messages and messages[0].get("role") == "system" else 0
                if len(messages) > has_sys + 2:
                    del messages[has_sys:has_sys + 2]
                    continue
            return "[error: context exceeded]"
        return resp["choices"][0]["delta"]["content"]

def run_tests(sabotage=None):
    print(f"--- Running tests (sabotage={sabotage}) ---")
    
    # 1. Normal small conversation
    msgs_small = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello world!"},
        {"role": "assistant", "content": "Hello! How can I help you today?"}
    ]
    trimmed = trim_sliding_window(msgs_small, 16384, log_warning=False)
    assert not trimmed, "Small chat must not be trimmed"
    assert len(msgs_small) == 3, "Small chat message count must be 3"

    # 2. Huge conversation exceeding 16k tokens (~56,000 characters)
    # Each turn has 15,000 chars (~4.3k tokens)
    chunk = "A" * 15000
    msgs_large = [
        {"role": "system", "content": "System prompt index 0"},
        {"role": "user", "content": "Turn 1: " + chunk},
        {"role": "assistant", "content": "Reply 1: " + chunk},
        {"role": "user", "content": "Turn 2: " + chunk},
        {"role": "assistant", "content": "Reply 2: " + chunk},
        {"role": "user", "content": "Turn 3: " + chunk},
        {"role": "assistant", "content": "Reply 3: " + chunk},
        {"role": "user", "content": "Turn 4: " + chunk},
    ] # ~120,000 characters (~34k tokens)

    msgs_test = copy.deepcopy(msgs_large)
    if sabotage == "disable_trim":
        # Sabotage: simulate bug where trimming is disabled or no-op
        trimmed = False
    else:
        trimmed = trim_sliding_window(msgs_test, 16384, log_warning=True)

    assert trimmed, "Large chat must trigger trim"
    assert msgs_test[0]["role"] == "system", "System prompt must stay at index 0"
    assert "Turn 1" not in msgs_test[1]["content"], "Turn 1 should have been evicted"
    total_remaining = sum(len(m["content"]) for m in msgs_test)
    est = total_remaining // 3.5
    assert est <= 16384 - 1024, f"Remaining estimated tokens ({est}) must be <= 15360"

    # 3. No system message scenario
    msgs_no_sys = [
        {"role": "user", "content": "Turn 1: " + chunk},
        {"role": "assistant", "content": "Reply 1: " + chunk},
        {"role": "user", "content": "Turn 2: " + chunk},
        {"role": "assistant", "content": "Reply 2: " + chunk},
        {"role": "user", "content": "Turn 3: " + chunk},
        {"role": "assistant", "content": "Reply 3: " + chunk},
    ]
    trimmed_no_sys = trim_sliding_window(msgs_no_sys, 16384, log_warning=False)
    assert trimmed_no_sys, "No-sys large chat must be trimmed"
    assert "Turn 1" not in msgs_no_sys[0]["content"], "Turn 1 must be evicted in no-sys chat"

    # 4. Reactive server error handling and recovery
    msgs_server_test = copy.deepcopy(msgs_large)
    reply = simulate_chat_with_server_error(msgs_server_test, max_context=16384)
    assert reply == "Simulated assistant reply.", f"Server retry failed, got: {reply}"
    assert len(msgs_server_test) < len(msgs_large), "Server error must trigger message eviction"

    print("All tests passed successfully.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--sabotage":
        try:
            run_tests(sabotage="disable_trim")
            print("ERROR: Sabotage test failed to catch broken code!")
            sys.exit(1)
        except AssertionError as e:
            print(f"PASS: Sabotage caught as expected: {e}")
            sys.exit(0)
    else:
        run_tests()
