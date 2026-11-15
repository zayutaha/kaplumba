#!/usr/bin/env python3
import sys

def trim_sliding_window(messages, max_tokens=16384):
    has_sys = 1 if messages and messages[0].get("role") == "system" else 0
    trimmed = False
    while len(messages) > has_sys + 2:
        total_chars = sum(len(m.get("content", "")) for m in messages)
        est_tokens = total_chars // 3.5
        if est_tokens <= max_tokens - 1024:
            break
        del messages[has_sys:has_sys + 2]
        trimmed = True
    return trimmed

def test():
    # 1. Normal small chat
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi there! How can I help?"}
    ]
    assert not trim_sliding_window(msgs, 16384), "Small chat should not trigger trim"
    assert len(msgs) == 3, "Length should remain 3"

    # 2. Huge chat exceeding 16k tokens (16k * 3.5 = 56,000 chars)
    big_content = "x" * 20000
    msgs = [
        {"role": "system", "content": "System prompt."},
        {"role": "user", "content": "Turn 1: " + big_content},
        {"role": "assistant", "content": "Reply 1: " + big_content},
        {"role": "user", "content": "Turn 2: " + big_content},
        {"role": "assistant", "content": "Reply 2: " + big_content},
        {"role": "user", "content": "Turn 3: " + big_content},
        {"role": "assistant", "content": "Reply 3: " + big_content},
    ]
    # Total chars = ~120,000 chars (~34k tokens) -> exceeds 16k limit!
    trimmed = trim_sliding_window(msgs, 16384)
    assert trimmed, "Should trigger trim"
    assert msgs[0]["role"] == "system", "System prompt must be preserved"
    # Oldest turns (Turn 1, Reply 1, etc.) must have been dropped
    assert "Turn 1" not in msgs[1]["content"], "Turn 1 should be evicted"
    print("PASS: Sliding window unit test successful!")

if __name__ == "__main__":
    test()
