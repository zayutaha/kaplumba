"""Tools for the Studio web page (studio.html): web search, Python and a terminal.

The page runs the tool loop: it offers these schemas to the model, shows each
call, asks for approval when the permission level says so, and posts the call
to /studio/tool, which runs it here. Standard library only.

Permission levels (as Unsloth Studio names them):
  ask   Ask for approval    the page asks before every call
  auto  Approve for me      runs routine calls, asks when a call looks risky
  off   Run automatically   runs every call; Python and terminal stay sandboxed
  full  Full access         runs every call without the sandbox

Python and terminal run under macOS sandbox-exec unless the level is "full":
writes are confined to the workspace and temp folders, and credential folders
cannot be read. SPLASH_STUDIO_TOOLS=0 turns code execution off (search stays),
SPLASH_STUDIO_TOOLS=none turns every tool off, and SPLASH_STUDIO_WORKSPACE moves
the workspace (default ~/.kaplumba/studio-workspace).
"""

import html
import ipaddress
import math
import gzip
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from datetime import date
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from xml.etree import ElementTree
from pathlib import Path

HOME = Path.home()
WORKSPACE = Path(
    os.environ.get("SPLASH_STUDIO_WORKSPACE") or HOME / ".kaplumba" / "studio-workspace"
).expanduser()
MODE = os.environ.get("SPLASH_STUDIO_TOOLS", "1").strip().lower()
LEVELS = ("ask", "auto", "off", "full")
RUN_TIMEOUT = 60.0
OUTPUT_LIMIT = 16_000          # characters of stdout/stderr returned to the model
PAGE_LIMIT = 6_000             # characters of page text per read_page call (about 1.7k tokens): every
                               # character returned is prompt the engine must prefill before replying
FETCH_BYTES = 2_000_000        # bytes read from a fetched page
# A generic browser User-Agent: DuckDuckGo's HTML endpoint refuses unknown clients.
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Safari/605.1.15"
)

# Skills are local Markdown documents. Bundled skills live beside this module;
# user skills are confined to this one directory in the user's home folder.
BUILTIN_SKILLS = Path(__file__).parent / "skills"
USER_SKILLS = HOME / ".kaplumba" / "studio-skills"
SKILL_LIMIT = 64 * 1024
_SKILL_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SKILLS_LOCK = threading.RLock()

# ---------------------------------------------------------------------------
# Schemas. The page reads them from GET /studio/tools; nothing is hardcoded there.

TOOLS = [
    {
        "group": "tools",
        "label": "Draw SVG",
        "schema": {
            "type": "function",
            "function": {
                "name": "draw_svg",
                "description": "Draw one polished SVG illustration. Choose a viewBox that fits the whole subject with breathing room. Build back-to-front from clear silhouettes, simple paths and shapes; use deliberate contrast, balanced spacing and a few helpful details. On a transparent canvas, make the subject bright and clearly visible on a dark chat surface; avoid black or very dark fills for the main subject. Leave the canvas transparent unless the user requests a background color. The svg argument must contain only one complete SVG document, under 50 KB. Supported elements: svg, g, path, rect, circle, ellipse, line, polyline, polygon, text, tspan. Supported attributes: viewBox, width, height, fill, stroke, stroke-width, stroke-linecap, stroke-linejoin, opacity, cx, cy, r, rx, ry, x, y, x1, y1, x2, y2, d, points, transform, font-size, text-anchor. Do not include code fences, explanatory prose, XML comments, unsupported attributes (including role, aria-label, font-weight, fill-opacity, stroke-dasharray), styles, scripts, images, foreign objects, links, or external references.",
                "parameters": {
                    "type": "object",
                    "properties": {"svg": {"type": "string", "description": "Only one complete SVG document, maximum 50 KB; no code fences or surrounding prose. Allowed tags: svg, g, path, rect, circle, ellipse, line, polyline, polygon, text, tspan. Allowed attributes: viewBox, width, height, fill, stroke, stroke-width, stroke-linecap, stroke-linejoin, opacity, cx, cy, r, rx, ry, x, y, x1, y1, x2, y2, d, points, transform, font-size, text-anchor. No comments, unsupported attributes, styles, scripts, images, foreign objects, links, or external references."}},
                    "required": ["svg"],
                },
            },
        },
    },
    {
        "group": "tools", "label": "Draw chart",
        "schema": {
            "type": "function",
            "function": {
                "name": "draw_chart",
                "description": "Create a readable, high-contrast bar, line, or scatter chart from labeled numeric data. The result is rendered as an image.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["bar", "line", "scatter"]},
                        "title": {"type": "string", "maxLength": 120},
                        "x_label": {"type": "string", "maxLength": 60},
                        "y_label": {"type": "string", "maxLength": 60},
                        "data": {"type": "array", "minItems": 1, "maxItems": 40,
                                 "items": {"type": "object", "properties": {
                                     "label": {"type": "string", "maxLength": 32},
                                     "x": {"type": "number"}, "y": {"type": "number"}},
                                     "required": ["y"], "additionalProperties": False}},
                    },
                    "required": ["kind", "data"], "additionalProperties": False,
                },
            },
        },
    },
    {
        "group": "tools", "label": "Render widget",
        "schema": {"type": "function", "function": {
            "name": "render_widget",
            "description": ("Render a compact metric, comparison, or timeline. Use only when comparing structured "
                            "options/results, showing a sequence, or highlighting a meaningful metric. Use plain "
                            "text for simple facts and short explanations. Fields are data, never HTML."),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["metric", "comparison", "timeline"]},
                    "title": {"type": "string", "minLength": 1, "maxLength": 100},
                    "label": {"type": "string", "minLength": 1, "maxLength": 60},
                    "value": {"oneOf": [{"type": "string", "minLength": 1, "maxLength": 80}, {"type": "number"}]},
                    "detail": {"type": "string", "maxLength": 160},
                    "items": {"type": "array", "minItems": 2, "maxItems": 4, "items": {"type": "object",
                        "properties": {"label": {"type": "string", "minLength": 1, "maxLength": 60},
                                       "value": {"oneOf": [{"type": "string", "minLength": 1, "maxLength": 80}, {"type": "number"}]},
                                       "description": {"type": "string", "maxLength": 120}},
                        "required": ["label", "value"], "additionalProperties": False}},
                    "events": {"type": "array", "minItems": 1, "maxItems": 12, "items": {"type": "object",
                        "properties": {"date": {"type": "string", "minLength": 1, "maxLength": 40},
                                       "title": {"type": "string", "minLength": 1, "maxLength": 100},
                                       "detail": {"type": "string", "maxLength": 160}},
                        "required": ["date", "title"], "additionalProperties": False}},
                },
                "required": ["kind", "title"], "additionalProperties": False,
            },
        }},
    },
    {
        "group": "tools", "label": "List skills",
        "schema": {"type": "function", "function": {"name": "list_skills",
            "description": "List available built-in and user drawing skills. Use read_skill to load one when relevant.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    },
    {
        "group": "tools", "label": "Read skill",
        "schema": {"type": "function", "function": {"name": "read_skill",
            "description": "Read a skill by its id from the registered skills list. Never accepts a file path.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string", "maxLength": 80}},
                            "required": ["id"], "additionalProperties": False}}},
    },
    {
        "group": "search",
        "label": "Web search",
        "schema": {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": (
                    "Search the web. Returns the title, URL and a short snippet of the top "
                    "results. To cover several angles at once, pass up to 4 different queries "
                    "in queries: they run in parallel in one call. Snippets are brief: call "
                    "read_page on the most relevant URLs when you need details."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "One search query"},
                        "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                                    "description": "Up to 4 search queries, run in parallel"},
                    },
                    "required": [],
                },
            },
        },
    },
    {
        "group": "search",
        "label": "Read page",
        "schema": {
            "type": "function",
            "function": {
                "name": "read_page",
                "description": (
                    "Read the main text of web pages (HTML, plain text or JSON). Use it on "
                    "URLs from web_search results, or on a URL the user gives. To compare "
                    "sources, pass up to 4 URLs in urls: they are read in parallel and each "
                    "comes back as a shorter excerpt. One url comes in parts of about 6,000 "
                    "characters: pass start to continue where the previous part ended."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "One page's http or https URL"},
                        "urls": {"type": "array", "items": {"type": "string"}, "maxItems": 4,
                                 "description": "Up to 4 page URLs, read in parallel"},
                        "start": {"type": "integer", "description": "Character offset to read from, for one url (default 0)"},
                    },
                    "required": [],
                },
            },
        },
    },
    {
        "group": "tools",
        "label": "Python",
        "schema": {
            "type": "function",
            "function": {
                "name": "python",
                "description": (
                    "Execute Python 3 code and return stdout/stderr. Use print() for "
                    "results. Each call is a fresh process; files persist in the "
                    "working directory."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "description": "The Python code to run"}},
                    "required": ["code"],
                },
            },
        },
    },
    {
        "group": "tools",
        "label": "Terminal",
        "schema": {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": (
                    "Execute a shell command (zsh on macOS) and return stdout/stderr. "
                    "The working directory persists between calls as files, not state."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string", "description": "The command to run"}},
                    "required": ["command"],
                },
            },
        },
    },
]
CODE_TOOLS = {"python", "terminal"}


def available():
    """The tools this server offers, for GET /studio/tools."""
    if MODE in ("none", "off-all"):
        return []
    tools = [t for t in TOOLS if MODE not in ("0", "false", "no", "off") or t["group"] == "search"]
    return [
        {"name": t["schema"]["function"]["name"], "group": t["group"], "label": t["label"], "schema": t["schema"]}
        for t in tools
    ]


# Appended to the system prompt by the page whenever tools are offered. It is fixed text (the page adds the
# chat's start date), so it never changes the prompt's prefix between turns.
GUIDANCE = {
    "search": (
        "You can search the web with web_search and read pages with read_page. Answer directly "
        "when you already know the answer or the question is about the conversation itself; search "
        "only for recent events, specific facts you are unsure of, or when the user asks you to "
        "look something up. Use one web_search query by default. Add multiple queries only when "
        "the question needs distinct searches to cover separate aspects or compare sources; do not "
        "split one straightforward lookup into several queries. Keep it short: after searching, "
        "use at most one read_page call with the 2-3 best URLs, then answer. Read a "
        "further part of a page only when the part you have is cut off before the answer. Cite the "
        "pages you used as markdown links. If a tool says it is turned off, answer from what you know."
    ),
    "tools": (
        "You can run Python with the python tool and shell commands with the terminal tool, in a "
        "working folder on the user's Mac. Use them only when the task needs computation, data work "
        "or running code. Never look through the user's files or folders unless they ask you to. "
        "You can also create and display vector artwork with draw_svg, or a bar, line, or scatter "
        "chart with draw_chart using labeled numeric data. Use render_widget with metric, comparison, or timeline "
        "only when comparing structured options/results, showing a sequence, or highlighting a meaningful metric. "
        "Keep simple facts and short explanations as plain text, and use text as a fallback if a widget is not useful. "
        "Use list_skills and read_skill to load the bundled svg-drawing skill when it is available and relevant. "
        "When the user explicitly asks to draw, illustrate, or visualize something, route the request through "
        "draw_svg; its svg argument must be exactly one complete, self-contained SVG document, not markup in prose. "
        "Allowed tags: svg, g, path, rect, circle, ellipse, line, polyline, polygon, text, tspan. "
        "Allowed attributes: viewBox, width, height, fill, stroke, stroke-width, stroke-linecap, stroke-linejoin, opacity, "
        "cx, cy, r, rx, ry, x, y, x1, y1, x2, y2, d, points, transform, font-size, text-anchor. "
        "Never include code fences, explanatory prose in the argument, XML comments, unsupported attributes such as "
        "role, aria-label, font-weight, fill-opacity, or stroke-dasharray, styles, scripts, images, foreign objects, "
        "links, or external references. Make a complete, self-contained SVG "
        "with a viewBox, deliberate colors, and a clear composition; use simple shapes and paths, "
        "unless the user asks for a background color, leave the canvas transparent by omitting any "
        "full-canvas background shape so the drawing preview matches the Studio chat theme; honor "
        "an explicitly requested background color, "
        "no scripts, stylesheets, embedded content, or external assets. Call draw_svg only once; "
        "the Studio renders its result, so do not call it again or repeat the SVG in text. After the "
        "tool returns, give at most one short sentence. Some calls need the user's approval; if one is denied, don't retry it."
    ),
}


def guidance():
    groups = {t["group"] for t in available()}
    return "\n\n".join(text for group, text in GUIDANCE.items() if group in groups)


def info():
    return {
        "tools": available(),
        "system": guidance(),
        "levels": list(LEVELS),
        "workspace": str(WORKSPACE),
        "sandbox": bool(shutil.which("sandbox-exec")),
    }


_SVG_TAGS = {"svg", "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "tspan"}
_SVG_ATTRS = {
    "viewBox", "width", "height", "fill", "stroke", "stroke-width", "stroke-linecap",
    "stroke-linejoin", "opacity", "cx", "cy", "r", "rx", "ry", "x", "y", "x1", "y1",
    "x2", "y2", "d", "points", "transform", "font-size", "text-anchor",
}
_SVG_COLOR = re.compile(r"^(?:none|#[0-9a-fA-F]{3,8}|[a-zA-Z]{1,20})$")
_SVG_NUMBER = re.compile(r"^[0-9.,% +eE-]{1,160}$")
_SVG_PATH = re.compile(r"^[MmZzLlHhVvCcSsQqTtAa0-9., +eE-]{1,12000}$")


def sanitize_svg(source):
    """Keep a deliberately small, inert SVG subset suitable for an img preview."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("SVG must be non-empty and no larger than 50 KB.")
    try:
        if len(source.encode("utf-8", "strict")) > 50_000:
            raise ValueError("SVG must be non-empty and no larger than 50 KB.")
    except UnicodeEncodeError as error:
        raise ValueError("SVG must contain valid Unicode text.") from error
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)", source, re.I):
        raise ValueError("SVG document types and entities are not allowed.")
    try:
        root = ElementTree.fromstring(source)
    except ElementTree.ParseError as error:
        raise ValueError("The drawing was not valid SVG XML.") from error

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    if local(root.tag) != "svg":
        raise ValueError("The drawing root must be <svg>.")
    count = 0

    def clean(node, depth=0):
        nonlocal count
        count += 1
        if count > 1500 or depth > 32:
            raise ValueError("SVG has too many elements or is nested too deeply.")
        tag = local(node.tag)
        if tag not in _SVG_TAGS:
            raise ValueError(f"SVG element <{tag}> is not allowed.")
        out = ElementTree.Element(tag)
        for key, value in node.attrib.items():
            key = local(key)
            value = value.strip()
            if key.lower().startswith("on") or key.lower() in {"href", "src", "style"}:
                raise ValueError(f"SVG attribute {key!r} is not allowed.")
            if key not in _SVG_ATTRS or len(value) > 12000 or re.search(r"url\s*\(|javascript:|data:", value, re.I):
                if re.search(r"url\s*\(|javascript:|data:", value, re.I):
                    raise ValueError("SVG references and active content are not allowed.")
                continue
            if key in {"fill", "stroke"} and not _SVG_COLOR.fullmatch(value):
                continue
            if key == "d" and not _SVG_PATH.fullmatch(value):
                continue
            if key in {"transform"} and not re.fullmatch(r"[A-Za-z0-9(),. +\-]{1,256}", value):
                continue
            if key not in {"fill", "stroke", "d", "transform"} and not _SVG_NUMBER.fullmatch(value) and key not in {"stroke-linecap", "stroke-linejoin", "text-anchor"}:
                continue
            if key in {"stroke-linecap", "stroke-linejoin", "text-anchor"} and not re.fullmatch(r"[A-Za-z-]{1,24}", value):
                continue
            out.set(key, value)
        if node.text:
            out.text = node.text[:4000]
        for child in node:
            kept = clean(child, depth + 1)
            if kept is not None:
                out.append(kept)
        return out

    safe = clean(root)
    if "viewBox" not in safe.attrib:
        safe.set("viewBox", "0 0 512 512")
    rendered = ElementTree.tostring(safe, encoding="unicode", short_empty_elements=True)
    return rendered.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)


def draw_chart(args):
    """Validate bounded chart data and render a self-contained sanitized SVG."""
    kind = args.get("kind")
    if kind not in ("bar", "line", "scatter"):
        raise ValueError("kind must be bar, line, or scatter")
    data = args.get("data")
    if not isinstance(data, list) or not 1 <= len(data) <= 40:
        raise ValueError("data must contain between 1 and 40 points")
    title = _chart_text(args.get("title", ""), "title", 120)
    xlabel = _chart_text(args.get("x_label", ""), "x_label", 60)
    ylabel = _chart_text(args.get("y_label", ""), "y_label", 60)
    pts = []
    for i, point in enumerate(data):
        if not isinstance(point, dict) or set(point) - {"label", "x", "y"}:
            raise ValueError("each data point must contain only label, x, and y")
        label = _chart_text(point.get("label", str(i + 1)), "point label", 32)
        y = _chart_value(point.get("y"), "y")
        x = _chart_value(point.get("x", i + 1), "x")
        pts.append((label, x, y))
    if kind == "bar" and any(not p[0] for p in pts):
        raise ValueError("bar data points need labels")
    if kind in ("line", "scatter"):
        pts.sort(key=lambda p: p[1])
    ymin, ymax = min(0.0, min(p[2] for p in pts)), max(0.0, max(p[2] for p in pts))
    if ymin == ymax:
        ymin, ymax = ymin - 1, ymax + 1
    left, right, top, bottom = 88, 730, 82, 385
    px = lambda i: left + (i + .5) * (right - left) / len(pts)
    py = lambda v: bottom - (v - ymin) * (bottom - top) / (ymax - ymin)
    esc = lambda s: html.escape(s, quote=True)
    bits = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 480" role="img">',
            '<rect x="0" y="0" width="760" height="480" fill="none"/>']
    if title:
        bits.append(f'<text x="380" y="34" text-anchor="middle" font-size="22" fill="#ffffff">{esc(title)}</text>')
    # Grid and axes use a palette legible on dark Studio surfaces.
    for tick in range(5):
        val = ymin + (ymax - ymin) * tick / 4
        yy = py(val)
        bits.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{right}" y2="{yy:.2f}" stroke="#607080" stroke-width="1" opacity="0.65"/>')
        bits.append(f'<text x="{left-10}" y="{yy+5:.2f}" text-anchor="end" font-size="12" fill="#d7e1ea">{val:.3g}</text>')
    bits.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#d7e1ea" stroke-width="2"/>')
    bits.append(f'<line x1="{left}" y1="{py(0):.2f}" x2="{right}" y2="{py(0):.2f}" stroke="#d7e1ea" stroke-width="2"/>')
    if kind == "bar":
        slot = (right-left) / len(pts)
        for i, (label, _, y) in enumerate(pts):
            yy, zero = py(y), py(0)
            bits.append(f'<rect x="{px(i)-slot*.31:.2f}" y="{min(yy,zero):.2f}" width="{slot*.62:.2f}" height="{max(1,abs(zero-yy)):.2f}" rx="4" fill="#58d6c8"/>')
            bits.append(f'<text x="{px(i):.2f}" y="{bottom+23}" text-anchor="middle" font-size="12" fill="#e6edf3">{esc(label)}</text>')
    else:
        xs = [p[1] for p in pts]
        xmin, xmax = min(xs), max(xs)
        if xmin == xmax: xmin, xmax = xmin-1, xmax+1
        xcoord = lambda x: left + 8 + (x-xmin)*(right-left-16)/(xmax-xmin)
        coords = [(xcoord(x), py(y)) for _, x, y in pts]
        if kind == "line":
            path = " ".join(("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}" for i, (x,y) in enumerate(coords))
            bits.append(f'<path d="{path}" fill="none" stroke="#58d6c8" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
        for (label, x, y), (xx, yy) in zip(pts, coords):
            bits.append(f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="6" fill="#ffbf69" stroke="#17212b" stroke-width="2"/>')
            if label:
                bits.append(f'<text x="{xx:.2f}" y="{bottom+23}" text-anchor="middle" font-size="12" fill="#e6edf3">{esc(label)}</text>')
    if xlabel:
        bits.append(f'<text x="409" y="452" text-anchor="middle" font-size="15" fill="#ffffff">{esc(xlabel)}</text>')
    if ylabel:
        bits.append(f'<text x="20" y="230" text-anchor="middle" font-size="15" fill="#ffffff" transform="rotate(-90 20 230)">{esc(ylabel)}</text>')
    bits.append('</svg>')
    return sanitize_svg("".join(bits))


def _chart_text(value, field, limit):
    if not isinstance(value, str) or len(value) > limit or any(ord(c) < 32 for c in value):
        raise ValueError(f"{field} must be text of at most {limit} characters")
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError as error:
        raise ValueError(f"{field} must contain valid Unicode text") from error
    return value.strip()


def _chart_value(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (-1e9 <= value <= 1e9):
        raise ValueError(f"{field} values must be finite numbers between -1e9 and 1e9")
    return float(value)


def _widget_text(value, field, limit, optional=False):
    if not isinstance(value, str) or len(value) > limit or (not optional and not value.strip()):
        raise ValueError(f"{field} must be non-empty text of at most {limit} characters")
    if any(ord(c) < 32 and c not in "\t\n\r" for c in value):
        raise ValueError(f"{field} contains control characters")
    try:
        value.encode("utf-8", "strict")
    except UnicodeEncodeError as error:
        raise ValueError(f"{field} must contain valid Unicode text") from error
    return value


def _widget_value(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be text or a finite number")
    if isinstance(value, str):
        return _widget_text(value, field, 80)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    raise ValueError(f"{field} must be text or a finite number")


def render_widget(args):
    """Validate and compactly normalize one allowlisted widget payload."""
    if not isinstance(args, dict):
        raise ValueError("arguments must be an object")
    kind = args.get("kind")
    fields = {"metric": {"kind", "title", "label", "value", "detail"},
              "comparison": {"kind", "title", "items"},
              "timeline": {"kind", "title", "events"}}
    if kind not in fields:
        raise ValueError("kind must be metric, comparison, or timeline")
    if set(args) - fields[kind]:
        raise ValueError("unknown field for widget kind")
    result = {"kind": kind, "title": _widget_text(args.get("title"), "title", 100)}
    if kind == "metric":
        if not {"label", "value"} <= set(args):
            raise ValueError("metric needs label and value")
        result["label"] = _widget_text(args["label"], "label", 60)
        result["value"] = _widget_value(args["value"], "value")
        if "detail" in args:
            result["detail"] = _widget_text(args["detail"], "detail", 160, optional=True)
    elif kind == "comparison":
        items = args.get("items")
        if not isinstance(items, list) or not 2 <= len(items) <= 4:
            raise ValueError("items must contain between 2 and 4 comparisons")
        normalized = []
        for item in items:
            if not isinstance(item, dict) or set(item) - {"label", "value", "description"} or not {"label", "value"} <= set(item):
                raise ValueError("each item needs label and value, with optional description")
            entry = {"label": _widget_text(item["label"], "item label", 60),
                     "value": _widget_value(item["value"], "item value")}
            if "description" in item:
                entry["description"] = _widget_text(item["description"], "description", 120, optional=True)
            normalized.append(entry)
        result["items"] = normalized
    else:
        events = args.get("events")
        if not isinstance(events, list) or not 1 <= len(events) <= 12:
            raise ValueError("events must contain between 1 and 12 entries")
        normalized = []
        for event in events:
            if not isinstance(event, dict) or set(event) - {"date", "title", "detail"} or not {"date", "title"} <= set(event):
                raise ValueError("each event needs date and title, with optional detail")
            label = _widget_text(event["date"], "event date or sequence label", 40)
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", label):
                try:
                    date.fromisoformat(label)
                except ValueError as error:
                    raise ValueError("event date is not a valid calendar date") from error
            entry = {"date": label, "title": _widget_text(event["title"], "event title", 100)}
            if "detail" in event:
                entry["detail"] = _widget_text(event["detail"], "event detail", 160, optional=True)
            normalized.append(entry)
        result["events"] = normalized
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def _safe_skill_root():
    """Create and resolve the user skill directory without following a symlink."""
    parent = USER_SKILLS.parent
    if USER_SKILLS.is_symlink():
        raise ValueError("user skills directory may not be a symlink")
    USER_SKILLS.mkdir(parents=True, exist_ok=True)
    root = USER_SKILLS.resolve(strict=True)
    if root != USER_SKILLS.absolute() or root.parent != parent.resolve(strict=True):
        raise ValueError("user skills directory escapes its configured location")
    return root


def normalize_skill_id(value):
    if not isinstance(value, str):
        raise ValueError("skill id must be text")
    if "/" in value or "\\" in value or value.strip() in (".", ".."):
        raise ValueError("skill id may not contain path separators or traversal components")
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    if not value or len(value) > 80 or not _SKILL_ID.fullmatch(value):
        raise ValueError("skill id must normalize to a short lowercase slug")
    return value


def _skill_index():
    entries = {}
    if BUILTIN_SKILLS.exists():
        for f in BUILTIN_SKILLS.glob("*/SKILL.md"):
            sid = normalize_skill_id(f.parent.name)
            content = _read_skill_file(f)
            name, description = _skill_metadata(content, sid)
            entries[sid] = {"id": sid, "name": name, "description": description, "builtin": True, "path": f}
    root = _safe_skill_root()
    for f in root.glob("*.md"):
        if f.is_symlink() or not f.is_file():
            continue
        sid = normalize_skill_id(f.stem)
        if sid in entries:
            raise ValueError(f"duplicate skill id: {sid}")
        content = _read_skill_file(f, root)
        name, description = _skill_metadata(content, sid)
        entries[sid] = {"id": sid, "name": name, "description": description, "builtin": False, "path": f}
    return entries


def _read_skill_file(path, root=None):
    if path.is_symlink():
        raise ValueError("skill files may not be symlinks")
    resolved = path.resolve(strict=True)
    if root is not None and root not in resolved.parents:
        raise ValueError("skill path escapes the skills directory")
    raw = resolved.read_bytes()
    if len(raw) > SKILL_LIMIT:
        raise ValueError("skill Markdown exceeds 64 KiB")
    try:
        content = raw.decode("utf-8", "strict")
    except UnicodeDecodeError as error:
        raise ValueError("skill must be valid UTF-8") from error
    if not content.lstrip().startswith("#") or "\x00" in content:
        raise ValueError("skill content must be Markdown")
    return content


def _skill_metadata(content, sid):
    lines = content.splitlines()
    name = next((line.lstrip("# ").strip() for line in lines if line.startswith("# ")), sid.replace("-", " ").title())
    description = next((line.strip() for line in lines if line.strip() and not line.startswith("#")), "")[:240]
    return name[:120], description


def skills_list():
    with _SKILLS_LOCK:
        return [{k: item[k] for k in ("id", "name", "description", "builtin")} for item in _skill_index().values()]


def skill_read(skill_id):
    sid = normalize_skill_id(skill_id)
    with _SKILLS_LOCK:
        item = _skill_index().get(sid)
        if not item:
            raise KeyError("skill not found")
        content = _read_skill_file(item["path"], item["path"].parent if not item["builtin"] else None)
        return {k: item[k] for k in ("id", "name", "description", "builtin")} | {"content": content}


def skill_create(payload):
    if not isinstance(payload, dict) or set(payload) != {"id", "name", "description", "content"}:
        raise ValueError("body must contain id, name, description, and content")
    sid = normalize_skill_id(payload["id"])
    if sid != payload["id"].strip().lower():
        raise ValueError("id must be a normalized lowercase slug")
    name, description, content = payload["name"], payload["description"], payload["content"]
    if not isinstance(name, str) or not name.strip() or len(name) > 120 or not isinstance(description, str) or len(description) > 240:
        raise ValueError("name or description is invalid")
    if not isinstance(content, str):
        raise ValueError("content must be Markdown text")
    try:
        raw = content.encode("utf-8", "strict")
    except UnicodeEncodeError as error:
        raise ValueError("content must be valid UTF-8") from error
    if len(raw) > SKILL_LIMIT or not content.lstrip().startswith("#") or "\x00" in content:
        raise ValueError("content must be Markdown and no larger than 64 KiB")
    with _SKILLS_LOCK:
        root = _safe_skill_root()
        target = root / f"{sid}.md"
        existing = _skill_index().get(sid)
        if existing and existing["builtin"]:
            raise PermissionError("built-in skills are read-only")
        if target.is_symlink() or (target.exists() and target.resolve(strict=True).parent != root):
            raise ValueError("skill target escapes the skills directory")
        # Existing user ids are updated; creation with a new id rejects collisions.
        fd, tmp = tempfile.mkstemp(prefix=".skill-", suffix=".tmp", dir=root)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    return skill_read(sid)


def skill_delete(skill_id):
    sid = normalize_skill_id(skill_id)
    with _SKILLS_LOCK:
        item = _skill_index().get(sid)
        if not item: raise KeyError("skill not found")
        if item["builtin"]: raise PermissionError("built-in skills are read-only")
        path = item["path"]
        root = _safe_skill_root()
        if path.is_symlink() or path.resolve(strict=True).parent != root:
            raise ValueError("skill path escapes the skills directory")
        path.unlink()


# ---------------------------------------------------------------------------
# Risk check for "Approve for me": routine calls run, these ask first.

RISKY = [
    (r"\brm\s+(-\w*[rf]\w*\s+)+", "deletes files recursively or forcibly"),
    (r"\bsudo\b|\bsu\s+-|\bdoas\b", "asks for administrator rights"),
    (r"\b(mkfs|diskutil\s+(erase|partition|unmount)|dd\s+if=)", "can erase a disk"),
    (r"\b(shutdown|reboot|halt)\b|launchctl\s+(unload|bootout|remove)", "changes system services or power"),
    (r"(curl|wget)[^|;&]*\|\s*(ba|z)?sh\b", "pipes a download straight into a shell"),
    (r"\bchmod\s+-R|\bchown\b", "changes file permissions"),
    (r"\bkill(all)?\s+-9|\bpkill\b", "kills processes"),
    (r"git\s+push\b.*(--force|-f\b)|git\s+(reset\s+--hard|clean\s+-\w*f)", "rewrites or discards git history"),
    (r"(\.ssh|id_rsa|id_ed25519|\.aws|\.gnupg|\.netrc|Keychains|\.config/gh|security\s+find-)", "reads credentials"),
    (r"\bshutil\.rmtree|os\.(remove|unlink|rmdir|removedirs)\b|Path\([^)]*\)\.unlink", "deletes files"),
    (r"\bos\.system\b|subprocess\.|\bpty\.spawn", "starts other programs"),
    (r":\(\)\s*\{.*\};\s*:", "is a fork bomb"),
    (r">\s*/dev/(disk|rdisk|sd)", "writes to a raw disk"),
]


def risk(name, args):
    """Why a call looks risky, or None."""
    if name not in CODE_TOOLS:
        return None
    text = args.get("code") or args.get("command") or ""
    for pattern, reason in RISKY:
        if re.search(pattern, text):
            return f"This {name} call {reason}."
    return None


# ---------------------------------------------------------------------------
# Web search (DuckDuckGo's HTML endpoints) and page fetching.


class _Text(HTMLParser):
    """Visible text of a page, without scripts, styles and navigation chrome."""

    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe", "template"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre", "blockquote"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.title, self._in_title = [], 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.out.append(data)

    def text(self):
        raw = "".join(self.out)
        lines = (re.sub(r"[ \t ]+", " ", line).strip() for line in raw.splitlines())
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _public_host(host):
    """Refuse loopback, private and link-local addresses: the model must not
    reach this machine's own services or the LAN through the fetch tool."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as error:
        raise ValueError(f"cannot resolve {host}") from error
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global:
            raise ValueError(f"{host} is a local or private address")


class _NoRedirectToPrivate(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _public_host(urllib.parse.urlsplit(newurl).hostname or "")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_NoRedirectToPrivate)


try:  # the bundled CA list where the venv has one; some Python installs ship an incomplete store
    import certifi
    _SSL = ssl.create_default_context(cafile=certifi.where())
except Exception:  # noqa: BLE001
    _SSL = ssl.create_default_context()
_opener.add_handler(urllib.request.HTTPSHandler(context=_SSL))
HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip",
}
RETRY_STATUSES = (429, 503)
BLOCKED_STATUSES = (401, 403, 429, 451, 503)
CHALLENGE = re.compile(r"Just a moment\.\.\.|cf-challenge|challenge-platform|captcha|Attention Required", re.I)


class Blocked(Exception):
    """The site refused an automated reader (bot protection, rate limit, network filter)."""


def _get(url, data=None, timeout=15):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http and https URLs can be fetched")
    _public_host(parts.hostname)
    body_data = urllib.parse.urlencode(data).encode() if data else None
    for attempt in range(3):
        request = urllib.request.Request(url, data=body_data, headers=HEADERS)
        try:
            with _opener.open(request, timeout=timeout) as response:
                raw = response.read(FETCH_BYTES)
                if response.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                charset = response.headers.get_content_charset() or "utf-8"
                return raw.decode(charset, "replace"), response.headers.get_content_type(), response.geturl()
        except urllib.error.HTTPError as error:
            if error.code in RETRY_STATUSES and attempt < 2:
                wait = error.headers.get("Retry-After", "")
                time.sleep(min(float(wait) if wait.replace(".", "", 1).isdigit() else 1.5 * (attempt + 1), 6.0))
                continue
            if error.code in BLOCKED_STATUSES:
                raise Blocked(f"{parts.hostname} refused the request (HTTP {error.code})") from error
            raise
        except urllib.error.URLError as error:
            if isinstance(error.reason, ssl.SSLCertVerificationError):
                raise Blocked(f"{parts.hostname} could not be verified; a network filter or DNS block "
                              "(such as NextDNS or a firewall) is likely blocking it on this network") from error
            raise
    raise Blocked(f"{parts.hostname} kept answering 'too many requests'")


def _clean(fragment):
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _unwrap(href):
    """DuckDuckGo's redirect links carry the target in uddg."""
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
    return query.get("uddg", [href])[0]


_SEARCHES = {}


def search(query, limit=5):
    key = query.strip().lower()
    hit = _SEARCHES.get(key)
    if hit and time.monotonic() - hit[0] < PAGE_TTL:
        return hit[1]
    result = _search(query, limit)
    if result.get("sources"):
        _SEARCHES[key] = (time.monotonic(), result)
        while len(_SEARCHES) > 64:
            _SEARCHES.pop(min(_SEARCHES, key=lambda k: _SEARCHES[k][0]))
    return result


def _search(query, limit):
    results = []
    try:
        page, _, _ = _get("https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query}))
        for block in re.split(r'<div class="result results_links', page)[1:]:
            link = re.search(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S) or re.search(
                r'href="([^"]+)"[^>]*class="result__a"[^>]*>(.*?)</a>', block, re.S
            )
            if not link or "result--ad" in block[:200]:
                continue
            snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
            results.append({"title": _clean(link.group(2)), "url": _unwrap(link.group(1)),
                            "snippet": _clean(snippet.group(1)) if snippet else ""})
    except Exception:
        results = []
    if not results:   # the lite endpoint as a fallback
        page, _, _ = _get("https://lite.duckduckgo.com/lite/", data={"q": query})
        links = re.findall(r"<a[^>]*href=\"([^\"]+)\"[^>]*class='result-link'[^>]*>(.*?)</a>", page, re.S)
        snippets = re.findall(r"<td class='result-snippet'>(.*?)</td>", page, re.S)
        for i, (href, title) in enumerate(links):
            results.append({"title": _clean(title), "url": _unwrap(href),
                            "snippet": _clean(snippets[i]) if i < len(snippets) else ""})
    results = [r for r in results if r["url"].startswith("http")][:limit]
    if not results:
        return {"ok": True, "output": f"No results for {query!r}.", "sources": []}
    clip = lambda t, n: t if len(t) <= n else t[: n - 1].rsplit(" ", 1)[0] + "…"  # noqa: E731
    text = "\n".join(
        f"[{i}] {clip(r['title'], 90)} | {r['url']}\n{clip(r['snippet'], 180)}" for i, r in enumerate(results, 1)
    )
    return {"ok": True, "output": f"Search results for {query!r}:\n\n{text}", "sources": results}


# Pages read recently, so reading a long page part by part downloads it once (no "too many requests").
_PAGES, _PAGES_LOCK, PAGE_TTL = {}, threading.Lock(), 600.0
ARCHIVE = "https://web.archive.org/web/2026id_/"


def _page(url):
    """(title, text, final_url, note) for url, from the cache, the site, or the Internet Archive's copy
    when the site blocks automated readers (Cloudflare checks, rate limits)."""
    now = time.monotonic()
    with _PAGES_LOCK:
        hit = _PAGES.get(url)
        if hit and now - hit[0] < PAGE_TTL:
            return hit[1]
    note = ""
    try:
        body, kind, final = _get(url)
        if kind in ("text/html", "application/xhtml+xml") and CHALLENGE.search(body[:20000]) and len(body) < 60000:
            raise Blocked(f"{urllib.parse.urlsplit(url).hostname} showed a bot check")
    except Blocked as blocked:
        if "network filter" in str(blocked):
            raise
        try:
            body, kind, _ = _get(ARCHIVE + url, timeout=12)
            final, note = url, f"(The site blocked automated reading, so this is the Internet Archive's latest copy: {blocked}.)"
        except Exception as error:  # noqa: BLE001
            raise Blocked(f"{blocked}; no Internet Archive copy either ({error})") from error
    if kind in ("text/html", "application/xhtml+xml"):
        parser = _Text()
        parser.feed(body)
        entry = (parser.title.strip(), parser.text(), final, note)
    elif kind.startswith("text/") or kind in ("application/json", "application/xml"):
        entry = ("", body, final, note)
    else:
        raise ValueError(f"{final} is {kind}, not a text page")
    with _PAGES_LOCK:
        _PAGES[url] = (now, entry)
        while len(_PAGES) > 24:
            _PAGES.pop(min(_PAGES, key=lambda k: _PAGES[k][0]))
    return entry


def fetch(url, start=0, limit=None):
    limit = limit or PAGE_LIMIT
    try:
        title, text, final, note = _page(url)
    except (Blocked, ValueError) as error:
        return {"ok": False, "output": f"Could not read the page: {error}. Try another result."}
    total = len(text)
    start = max(0, min(int(start or 0), total))
    end = min(total, start + limit)
    part = text[start:end]
    if start or end < total:
        more = f" Call read_page again with start={end} for the next part." if end < total else " This is the end of the page."
        part = f"[Characters {start:,}–{end:,} of {total:,}.{more}]\n\n{part}"
    return {"ok": True, "output": f"{title}\n{final}\n{note}\n\n{part}".replace("\n\n\n", "\n\n").strip(),
            "sources": [{"title": title or final, "url": final, "snippet": ""}]}


# ---------------------------------------------------------------------------
# Python and terminal.


def _sandbox_profile():
    writable = [WORKSPACE, Path(tempfile.gettempdir()).resolve(), Path("/private/tmp"), Path("/private/var/folders")]
    secret = [".ssh", ".aws", ".gnupg", ".netrc", ".config/gh", ".docker/config.json", "Library/Keychains",
              "Library/Cookies", "Library/Application Support/Google/Chrome", "Library/Safari"]
    q = lambda p: json.dumps(str(p))  # noqa: E731  (an SBPL string literal is a JSON string)
    return "\n".join([
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        "(allow file-write* " + " ".join(f"(subpath {q(p)})" for p in writable)
        + ' (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper") (regex #"^/dev/fd/"))',
        "(deny file-read* " + " ".join(f"(subpath {q(HOME / s)})" for s in secret) + ")",
    ])


def _run(argv, sandboxed, stdin=None):
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    if sandboxed:
        if not shutil.which("sandbox-exec"):
            return {"ok": False, "output": "The OS sandbox (sandbox-exec) is unavailable; choose Full access to run unsandboxed."}
        argv = ["sandbox-exec", "-p", _sandbox_profile(), *argv]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SPLASH_", "PYTORCH_", "METAL_"))}
    env.update(PYTHONUNBUFFERED="1", TERM="dumb", PAGER="cat", GIT_PAGER="cat")
    started = time.monotonic()
    proc = subprocess.Popen(argv, cwd=WORKSPACE, env=env, stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        out, _ = proc.communicate(stdin.encode() if stdin else None, timeout=RUN_TIMEOUT)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        timed_out = True
    text = out.decode("utf-8", "replace")
    if len(text) > OUTPUT_LIMIT:
        half = OUTPUT_LIMIT // 2
        text = text[:half] + f"\n\n[... {len(text) - OUTPUT_LIMIT} characters cut ...]\n\n" + text[-half:]
    status = f"[timed out after {RUN_TIMEOUT:.0f}s]" if timed_out else f"[exit code {proc.returncode}]"
    return {"ok": not timed_out and proc.returncode == 0,
            "output": (text.rstrip() + "\n" if text.strip() else "") + status,
            "seconds": round(time.monotonic() - started, 2)}


def python_tool(code, sandboxed):
    return _run([sys.executable, "-I", "-"], sandboxed, stdin=code)


def terminal_tool(command, sandboxed):
    shell = "/bin/zsh" if Path("/bin/zsh").exists() else "/bin/sh"
    return _run([shell, "-c", command], sandboxed)


# ---------------------------------------------------------------------------


MAX_PARALLEL = 4
MULTI_PAGE_LIMIT = 3_000       # characters per page when several are read at once
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="studio-tool")


def _many(args, list_key, *keys):
    """The call's items: a list under list_key (or a lone string there), plus a single value under keys."""
    items = args.get(list_key)
    items = [items] if isinstance(items, str) else items if isinstance(items, list) else []
    items = [x.strip() for x in items if isinstance(x, str) and x.strip()]
    one = _first(args, *keys)
    if one and one not in items:
        items.insert(0, one)
    return list(dict.fromkeys(items))[:MAX_PARALLEL]


def _parallel(fn, items):
    def safe(item):
        try:
            return fn(item)
        except Exception as error:  # noqa: BLE001
            return {"ok": False, "output": f"{item}: {error}"}
    return list(_POOL.map(safe, items))


def _combine(results, label, dedupe=False):
    seen, sources, blocks = set(), [], []
    for i, r in enumerate(results, 1):
        out = r.get("output", "")
        if dedupe:   # drop results another query already returned
            keep = [s for s in r.get("sources", []) if s["url"] not in seen]
            seen.update(s["url"] for s in keep)
            if r.get("sources"):
                out = out.split("\n", 1)[0] + "\n" + "\n".join(
                    f"- {s['title'][:90]} | {s['url']}\n  {s['snippet'][:180]}" for s in keep) if keep else out.split("\n", 1)[0] + "\n(no new results)"
            sources += keep
        else:
            sources += r.get("sources", [])
        blocks.append(f"=== {label} {i} ===\n{out}")
    return {"ok": any(r.get("ok") for r in results), "output": "\n\n".join(blocks), "sources": sources}


def _first(args, *keys):
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def run(body):
    """Answer one /studio/tool request: {name, arguments, level, approved}."""
    name = body.get("name")
    args = body.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            return {"ok": False, "output": "The tool arguments were not valid JSON."}
    if not isinstance(args, dict):
        return {"ok": False, "output": "The tool arguments must be a JSON object."}
    level = body.get("level", "ask")
    if level not in LEVELS:
        return {"ok": False, "output": f"unknown permission level {level!r}"}
    if name not in {t["name"] for t in available()}:
        return {"ok": False, "output": f"The tool {name!r} is not available."}
    approved = body.get("approved") is True
    if not approved:
        reason = risk(name, args) if level == "auto" else None
        if level == "ask" or reason:
            return {"needs_approval": True, "reason": reason or "Approval is required for every tool call."}
    started = time.monotonic()
    try:
        if name == "draw_svg":
            try:
                output = sanitize_svg(args.get("svg", ""))
                result = {"ok": True, "output": output}
            except ValueError as error:
                result = {"ok": False, "output": f"Could not draw SVG: {error}"}
        elif name == "draw_chart":
            try:
                result = {"ok": True, "output": draw_chart(args)}
            except (ValueError, TypeError) as error:
                result = {"ok": False, "output": f"Could not draw chart: {error}"}
        elif name == "render_widget":
            try:
                result = {"ok": True, "output": render_widget(args)}
            except (ValueError, TypeError) as error:
                result = {"ok": False, "output": f"Could not render widget: {error}"}
        elif name == "list_skills":
            result = {"ok": True, "output": json.dumps(skills_list(), ensure_ascii=False)}
        elif name == "read_skill":
            try:
                skill = skill_read(args.get("id", ""))
                result = {"ok": True, "output": skill["content"]}
            except (ValueError, KeyError) as error:
                result = {"ok": False, "output": f"Could not read skill: {error}"}
        elif name == "read_page" or (name == "web_search" and _first(args, "url", "uri", "href", "link")):
            urls = _many(args, "urls", "url", "uri", "href", "link")
            try:
                start = int(args.get("start") or 0)
            except (TypeError, ValueError):
                start = 0
            if not urls:
                result = {"ok": False, "output": "read_page needs a url or urls."}
            elif len(urls) == 1:
                result = fetch(urls[0], start)
            else:
                result = _combine(_parallel(lambda u: fetch(u, 0, MULTI_PAGE_LIMIT), urls), "Page")
        elif name == "web_search":
            queries = _many(args, "queries", "query", "q", "search_query", "search", "text")
            if not queries:
                result = {"ok": False, "output": "web_search needs a query or queries."}
            elif len(queries) == 1:
                result = search(queries[0])
            else:
                result = _combine(_parallel(search, queries), "Search", dedupe=True)
        elif name == "python":
            result = python_tool(_first(args, "code", "source", "script"), sandboxed=level != "full")
        elif name == "terminal":
            result = terminal_tool(_first(args, "command", "cmd", "script"), sandboxed=level != "full")
        else:
            result = {"ok": False, "output": f"unknown tool {name!r}"}
    except Exception as error:  # noqa: BLE001  (the model reads the failure and can recover)
        result = {"ok": False, "output": f"{name} failed: {error}"}
    result.setdefault("seconds", round(time.monotonic() - started, 2))
    return result
