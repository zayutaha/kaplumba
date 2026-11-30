"""Exercise live Studio's PDF page limits with synthetic images."""
import argparse
import base64
import io
import json
import time
import urllib.error
import urllib.request
from contextlib import ExitStack

from PIL import Image, ImageDraw

CODE_BASE = 72309


def pdf_parts():
    with ExitStack() as stack:
        pages = []
        for number in range(1, 130):
            page = stack.enter_context(Image.new("RGB", (612, 792), "white"))
            draw = ImageDraw.Draw(page)
            draw.text((64, 85), f"Page {number}", fill="black", font_size=42)
            draw.text((64, 164), f"Access code: {CODE_BASE + number}", fill="black", font_size=42)
            pages.append(page)
        parts = {}
        for count in (2, 64, 65, 128, 129):
            with io.BytesIO() as output:
                pages[0].save(output, "PDF", save_all=True, append_images=pages[1:count], resolution=72)
                encoded = base64.b64encode(output.getvalue()).decode("ascii")
            parts[count] = {
                "type": "file",
                "file": {"filename": f"pages-{count}.pdf", "file_data": "data:application/pdf;base64," + encoded},
            }
    return parts


def send(url, body):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    start = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=540)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.code, json.load(response), time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18821")
    parser.add_argument("--model", default="local/inkling-2-mini")
    args = parser.parse_args()
    parts = pdf_parts()
    for counts, expected in [((2,), 200), ((65,), 200), ((128,), 200), ((129,), 400),
                             ((64, 64), 200), ((64, 65), 400)]:
        body = {
            "model": args.model,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": [parts[count] for count in counts]}],
        }
        status, result, elapsed = send(args.url + "/apply-template", body)
        error = result.get("error", {})
        print(f"Preflight {counts}: HTTP {status} in {elapsed:.2f}s {error}", flush=True)
        assert status == expected, (counts, status, error)
        if status == 200:
            assert len(result["covers"]) == len(counts)
        else:
            assert "page" in error["message"].lower(), error
    body.update(
        max_tokens=512,
        temperature=0,
        reasoning_effort="low",
        chat_template_kwargs={"enable_thinking": False},
        messages=[{"role": "user", "content": [
            parts[128],
            {"type": "text", "text": "Read page 128 of the attached PDF. What access code is written on that exact page? Give just the code."},
        ]}],
    )
    status, result, elapsed = send(args.url + "/v1/chat/completions", body)
    print(f"Page 128 recall: HTTP {status} in {elapsed:.2f}s", result.get("usage"), flush=True)
    assert status == 200, result.get("error")
    answer = result["choices"][0]["message"]["content"]
    assert answer and str(CODE_BASE + 128) in answer, answer
    print("Page 128 code:", answer, flush=True)


if __name__ == "__main__":
    main()
