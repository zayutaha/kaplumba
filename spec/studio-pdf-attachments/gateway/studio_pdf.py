"""Token-lean PDF input for the Studio gateway (spec/studio-pdf-attachments, T6).

Splash's own PDF input sends every page twice: the extracted text AND a ~700-token screenshot of the page.
On a text page the screenshot repeats what the text already says and costs 50-66% of the prompt, and the engine
reads about 470-590 tokens a second, so every page costs seconds. This module expands a `file` part itself,
with the same bounded renderer (server/documents.py, one PDFium worker, shared 128-page / 64 MiB budget), and:

  * keeps the page screenshot only where it can add something: the page has an image, a lot of drawing
    (tables, diagrams, formulas drawn as paths) or almost no extractable text (scans);
  * tidies the extracted text (CRLF, trailing blanks, runs of blank lines) so it tokenizes shorter.

Nothing is lossy for a pure-text page. STUDIO_PDF_IMAGES=all restores Splash's behaviour exactly (every page
image), =auto (default) is the lean mode. The expansion of one PDF is deterministic and cached by SHA-256, so a
/apply-template preflight and every later chat request carry byte-identical parts (the engine's prefix cache
depends on that).
"""
import base64
import hashlib
import os
import re
import subprocess
import sys
import threading
import time

from . import documents
from .errors import APIError
from .lru import LRUCache

MIN_TEXT_CHARS = 200      # fewer extractable characters: a scan or a figure page, keep the screenshot
MAX_PATH_OBJECTS = 40     # more vector drawing than this: table / diagram, keep the screenshot
PLAN_TIMEOUT = 30

# Page objects are only counted, never rendered, in a short-lived child process so a malformed PDF cannot take
# the gateway down (the renderer itself is already isolated the same way).
_PLAN = r"""
import sys, json
import pypdfium2 as pdfium, pypdfium2.raw as raw
doc = pdfium.PdfDocument(sys.stdin.buffer.read())
out = []
for i in range(len(doc)):
    page = doc[i]
    text = page.get_textpage()
    chars = text.count_chars()
    images = paths = 0
    for obj in page.get_objects(max_depth=2):
        if obj.type == raw.FPDF_PAGEOBJ_IMAGE: images += 1
        elif obj.type == raw.FPDF_PAGEOBJ_PATH: paths += 1
    out.append([chars, images, paths])
print(json.dumps(out))
"""

_lock = threading.Lock()
_cache = LRUCache(96 * 1024 * 1024, 16)


def mode():
    """images = every page as an image of the page, NO extracted text (default, what the user asked for);
    all = Splash's stock (text + image of every page); auto = text, with an image only where it adds something;
    fast = auto with the kept images smaller."""
    value = os.environ.get("STUDIO_PDF_IMAGES", "images").lower()
    return value if value in ("all", "auto", "fast") else "images"


# Linear scale applied to page images (Splash renders at most ~1 megapixel). 1.0 = as rendered (26.4k tokens for the
# 38-page test PDF); 0.7 x 0.7 is about half the pixels, so about half an image's tokens (13.0k).
IMAGE_SCALE = float(os.environ.get("STUDIO_PDF_IMAGE_SCALE", "0.7"))   # measured: 38 pages 39.4k -> 13.0k tokens (3.0x), text still easy to read


def _shrink(url):
    if IMAGE_SCALE >= 1.0:
        return url
    import io
    from PIL import Image
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    image = image.resize((max(1, int(image.width * IMAGE_SCALE)), max(1, int(image.height * IMAGE_SCALE))), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _plan(payload):
    """[(characters, images, paths)] per page, or None when it cannot be planned (keep every screenshot)."""
    try:
        done = subprocess.run([sys.executable, "-I", "-c", _PLAN], input=payload, capture_output=True, timeout=PLAN_TIMEOUT)
        if done.returncode == 0:
            import json
            return json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def _cover(url):
    """A small JPEG of page 1 for the composer card (about 10-20 KB): the page shows an <img>, not a PDF viewer."""
    import io
    from PIL import Image
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    image.thumbnail((360, 480), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def _tidy(text):
    # \x02 / soft hyphens are what the extractor leaves where a word was hyphenated at a line end ("re\x02stricts").
    text = text.replace("\x02", "").replace("\xad", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def _keep_image(stats):
    chars, images, paths = stats
    return chars < MIN_TEXT_CHARS or images > 0 or paths > MAX_PATH_OBJECTS


def _expand(file, budget):
    data = file.get("file_data") if isinstance(file, dict) else None
    if not isinstance(data, str):
        raise APIError(400, "file_data must contain a base64 PDF")
    encoded = data[len(documents.PDF_DATA_URL_PREFIX):] if data.startswith(documents.PDF_DATA_URL_PREFIX) else data
    key = (hashlib.sha256(encoded.encode("ascii", "ignore")).digest(), mode(), IMAGE_SCALE)
    with _lock:
        hit = _cache.get(key)
    # The shared budget is charged exactly as the stock path charges it, hit or miss.
    pages = documents._pages(encoded, budget)
    if hit is not None:
        return hit[0], hit[1]
    if mode() == "images":   # an image of every page and nothing else but a page label
        parts = []
        for index, page in enumerate(pages):
            parts.append({"type": "text", "text": f"PDF page {index + 1}:\n"})
            parts.append({"type": "image_url", "image_url": {"url": _shrink(page.image_url)}})
        cover = _cover(pages[0].image_url) if pages else ""
        size = sum(len(p.get("text", "")) + len(p.get("image_url", {}).get("url", "")) for p in parts) + len(cover)
        with _lock:
            _cache.put(key, (parts, cover), size)
        return parts, cover
    plan = _plan(base64.b64decode(encoded, validate=False)) if mode() != "all" else None
    if plan is not None and len(plan) != len(pages):
        plan = None
    parts = []
    for index, page in enumerate(pages):
        text = _tidy(page.text) if plan is not None else page.text
        parts.append({"type": "text", "text": text})
        if plan is None or _keep_image(plan[index]):
            url = _shrink(page.image_url) if mode() == "fast" else page.image_url
            parts.append({"type": "image_url", "image_url": {"url": url}})
    cover = _cover(pages[0].image_url) if pages else ""
    size = sum(len(p.get("text", "")) + len(p.get("image_url", {}).get("url", "")) for p in parts) + len(cover)
    with _lock:
        _cache.put(key, (parts, cover), size)
    return parts, cover


def expand_documents(body, covers=None):
    """Replace every `file` part of a chat/apply-template body by its pages, in place. `covers`, when given,
    receives one small page-1 image per PDF, in order."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    has = lambda p: isinstance(p, dict) and p.get("type") == "file"
    if not any(has(p) for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list) for p in m["content"]):
        return
    budget = documents.DocumentBudget(deadline=time.monotonic() + 120)
    for m in messages:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            out = []
            for p in m["content"]:
                if has(p):
                    parts, cover = _expand(p.get("file"), budget)
                    out.extend(parts)
                    if covers is not None:
                        covers.append(cover)
                else:
                    out.append(p)
            m["content"] = out
