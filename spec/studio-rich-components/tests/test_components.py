"""Unit tests for render_component (studio_tools.py). Run:
    RC_SERVER=/tmp/rc-root/server python3 -m unittest -v test_components     (default RC_SERVER = ../work)
Python is allowed here: test/helper scripts only."""
import copy
import json
import math
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("RC_SERVER") or str(HERE.parent / "work"))
import studio_tools as T          # noqa: E402
import fixtures as F              # noqa: E402

COMPONENTS = list(T.component_schemas()["components"])


def call(component, data, title=None):
    c = {"component": component, "data": copy.deepcopy(data)}
    if title is not None:
        c["title"] = title
    return c


class TestValidPerComponent(unittest.TestCase):
    def test_every_component_has_a_valid_fixture(self):
        self.assertEqual(sorted(F.VALID), sorted(COMPONENTS))

    def test_valid_calls_are_accepted_and_normalized(self):
        for comp, calls in F.VALID.items():
            for i, c in enumerate(calls):
                with self.subTest(component=comp, sample=i):
                    out = T.validate_component(copy.deepcopy(c))
                    self.assertEqual(out["component"], comp)
                    self.assertEqual(out["data"], c["data"])     # nothing dropped, nothing invented

    def test_valid_calls_render_a_short_result(self):
        for comp, calls in F.VALID.items():
            for c in calls:
                with self.subTest(component=comp):
                    out = T.render_component(copy.deepcopy(c))
                    self.assertTrue(out.startswith(f"Rendered {comp}"))
                    self.assertIn("Do not repeat its content", out)


class TestInvalidPerComponent(unittest.TestCase):
    def test_every_component_has_invalid_fixtures(self):
        self.assertEqual({c for c, _, _ in F.INVALID}, set(COMPONENTS))

    def test_invalid_data_is_rejected_with_the_field_named(self):
        for comp, data, needle in F.INVALID:
            with self.subTest(component=comp, expect=needle):
                with self.assertRaises(ValueError) as cm:
                    T.validate_component(call(comp, data))
                msg = str(cm.exception)
                self.assertIn(needle, msg)
                self.assertIn(f"Shape for {comp}:", msg)              # the model is told the shape
                self.assertIn("answer in text", msg)                   # and the way out

    def test_nan_and_infinity_are_rejected(self):
        for v in (math.nan, math.inf, -math.inf):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    T.validate_component(call("stats", {"items": [{"label": "a", "value": v}]}))
                with self.assertRaises(ValueError):
                    T.validate_component(call("progress", {"items": [{"label": "a", "value": v}]}))


class TestEnvelope(unittest.TestCase):
    def test_unknown_component(self):
        with self.assertRaises(ValueError) as cm:
            T.validate_component({"component": "carousel", "data": {}})
        self.assertIn("component must be one of", str(cm.exception))

    def test_fields_outside_data_get_a_pointed_error(self):
        with self.assertRaises(ValueError) as cm:
            T.validate_component({"component": "callout", "tone": "info", "text": "x"})
        self.assertIn('inside "data"', str(cm.exception))

    def test_data_as_a_json_string_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            T.validate_component({"component": "callout", "data": '{"tone":"info","text":"x"}'})
        self.assertIn("not a JSON string", str(cm.exception))

    def test_missing_data_and_wrong_types(self):
        for bad in ({"component": "callout"}, {"component": "callout", "data": []}, {"component": "callout", "data": None},
                    {"component": 5, "data": {}}, [], "x", None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                T.validate_component(bad)

    def test_extra_envelope_field(self):
        with self.assertRaises(ValueError) as cm:
            T.validate_component({"component": "callout", "data": {"tone": "info", "text": "x"}, "style": "x"})
        self.assertIn('unknown field "style"', str(cm.exception))

    def test_title_rules(self):
        ok = T.validate_component(call("callout", {"tone": "info", "text": "x"}, title="T"))
        self.assertEqual(ok["title"], "T")
        blank = T.validate_component(call("callout", {"tone": "info", "text": "x"}, title="  "))
        self.assertNotIn("title", blank)
        for bad in ("x" * 101, 5, "a\x00b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                T.validate_component(call("callout", {"tone": "info", "text": "x"}, title=bad))

    def test_control_characters_rejected_but_newline_tab_allowed(self):
        with self.assertRaises(ValueError) as cm:
            T.validate_component(call("callout", {"tone": "info", "text": "a\x07b"}))
        self.assertIn("control characters", str(cm.exception))
        T.validate_component(call("callout", {"tone": "info", "text": "line one\nline\ttwo"}))

    def test_lone_surrogate_rejected(self):
        with self.assertRaises(ValueError):
            T.validate_component(call("callout", {"tone": "info", "text": "bad \ud800 text"}))

    def test_unicode_counts_characters_not_bytes(self):
        T.validate_component(call("callout", {"tone": "info", "text": "é" * 300}))
        T.validate_component(call("callout", {"tone": "info", "text": "\U0001F600" * 300}))
        with self.assertRaises(ValueError):
            T.validate_component(call("callout", {"tone": "info", "text": "\U0001F600" * 301}))


class TestOversize(unittest.TestCase):
    def test_every_limit_trips_with_the_limit_in_the_message(self):
        for comp, data, needle in F.OVERSIZE:
            with self.subTest(component=comp, expect=needle):
                with self.assertRaises(ValueError) as cm:
                    T.validate_component(call(comp, data))
                self.assertIn(needle, str(cm.exception))

    def test_exactly_at_the_limit_passes(self):
        T.validate_component(call("callout", {"tone": "info", "text": "x" * 300}))
        T.validate_component(call("table", {"columns": ["a", "b"], "rows": [["1", "2"]] * 30}))

    def test_whole_payload_cap_is_4000(self):
        big = {"items": [{"title": "t" * 100, "text": "x" * 500}] * 8}     # 4,000+ with keys, each field in range
        with self.assertRaises(ValueError) as cm:
            T.validate_component(call("accordion", big))
        self.assertIn("too large", str(cm.exception))


class TestXss(unittest.TestCase):
    """The validator keeps hostile strings as plain text (the page draws them with textContent: see the Selenium
    test); what it must NOT do is let them become a URL, a tag name, or leak into the tool result."""

    def test_html_strings_are_accepted_as_plain_text_unchanged(self):
        for c in F.xss_variants():
            with self.subTest(component=c["component"], title=c["title"]):
                out = T.validate_component(copy.deepcopy(c))
                self.assertEqual(out["data"], c["data"])

    def test_tool_result_never_echoes_model_text(self):
        for c in F.xss_variants():
            result = T.render_component(copy.deepcopy(c))
            for needle in ("<", ">", "onerror", "onload", "javascript:"):
                self.assertNotIn(needle, result)

    def test_script_urls_never_validate(self):
        for url in ("javascript:window.__pwn=4", "JaVaScRiPt:alert(1)", "data:text/html;base64,PHNjcmlwdD4=", "vbscript:x",
                    "file:///etc/passwd", "//evil.example/x", "https://u:p@evil.example/", " https://x.example/", "https://x .example/",
                    "https://x.example/\x00", "blob:https://x.example/1"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                T.validate_component(call("links", {"items": [{"title": "a", "url": url}]}))

    def test_good_urls_validate(self):
        for url in ("https://example.com", "http://example.com/a?b=c#d", "https://sub.example.co.uk:8443/p"):
            with self.subTest(url=url):
                T.validate_component(call("links", {"items": [{"title": "a", "url": url}]}))

    def test_prototype_pollution_style_keys_are_unknown_fields(self):
        for key in ("__proto__", "constructor", "toString"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                T.validate_component(call("callout", {"tone": "info", "text": "x", key: "y"}))


class TestResultIsShort(unittest.TestCase):
    def test_result_does_not_contain_payload_text(self):
        for comp, calls in F.VALID.items():
            c = calls[0]
            out = T.render_component(copy.deepcopy(c))
            self.assertLess(len(out), 220, out)
            leaves = []
            def walk(o):
                if isinstance(o, str) and len(o) > 12:
                    leaves.append(o)
                elif isinstance(o, dict):
                    [walk(v) for v in o.values()]
                elif isinstance(o, list):
                    [walk(v) for v in o]
            walk(c["data"])
            for text in leaves:
                self.assertNotIn(text, out)

    def test_run_wraps_ok_and_error(self):
        good = T.run({"name": "render_component", "arguments": json.dumps(F.VALID["kv"][0]), "level": "off"})
        self.assertTrue(good["ok"])
        self.assertLess(len(good["output"]), 220)
        bad = T.run({"name": "render_component", "arguments": json.dumps({"component": "kv", "data": {"items": []}}), "level": "off"})
        self.assertFalse(bad["ok"])
        self.assertIn("kv.items must have 2-14 items", bad["output"])
        junk = T.run({"name": "render_component", "arguments": "{not json", "level": "off"})
        self.assertFalse(junk["ok"])


class TestToolDefinition(unittest.TestCase):
    def setUp(self):
        self.tool = next(t for t in T.available() if t["name"] == "render_component")["schema"]["function"]

    def test_enum_matches_the_schema_file(self):
        # spec/studio-prompt-rewrite: only chart and diagram shapes are offered; the validator keeps every shape
        offered = self.tool["parameters"]["properties"]["component"]["enum"]
        self.assertEqual(offered, T.OFFERED_COMPONENTS)
        self.assertTrue(set(offered) <= set(COMPONENTS), set(offered) - set(COMPONENTS))
        for gone in ("table", "cards", "steps", "callout", "tabs", "accordion", "proscons", "links", "kv"):
            self.assertNotIn(gone, offered)

    def test_description_has_one_shape_line_per_component(self):
        for comp in T.OFFERED_COMPONENTS:
            with self.subTest(component=comp):
                self.assertRegex(self.tool["description"], rf"(?m)(^|\| ){comp} \{{")

    def test_envelope_is_strict(self):
        p = self.tool["parameters"]
        self.assertFalse(p["additionalProperties"])
        self.assertEqual(p["required"], ["component", "data"])

    def test_display_tools_are_always_available(self):
        names = {t["name"]: t["group"] for t in T.available()}
        for n in ("render_component", "read_skill", "list_skills", "draw_svg"):
            self.assertEqual(names.get(n), "display", n)
        self.assertNotIn("draw_chart", names)
        old = T.MODE
        try:
            T.MODE = "0"            # code tools off: display and search must stay
            off = {t["name"] for t in T.available()}
            self.assertTrue({"render_component", "read_skill", "list_skills", "draw_svg", "find_urls", "read_page"} <= off)
            self.assertNotIn("python", off)
            self.assertEqual(T.guidance(), "")   # the page writes the whole system prompt (studio.html STUDIO-PROMPT block)
        finally:
            T.MODE = old

    def test_render_widget_is_not_offered_but_still_runs(self):
        self.assertNotIn("render_widget", [t["name"] for t in T.available()])
        r = T.run({"name": "render_widget", "level": "off",
                   "arguments": {"kind": "metric", "title": "Speed", "label": "tok/s", "value": 4.2}})
        self.assertTrue(r["ok"], r)
        self.assertIn("Rendered stats", r["output"])


class TestGraphsAndCharts(unittest.TestCase):
    def test_cyclic_disconnected_and_long_label_graphs_are_valid(self):
        for i, c in enumerate(F.VALID["flowchart"]):
            with self.subTest(sample=i):
                T.validate_component(copy.deepcopy(c))

    def test_gantt_resolution(self):
        spans = T.gantt_resolve(F.VALID["gantt"][0]["data"]["tasks"])
        self.assertEqual(str(spans[0][0]), "2026-03-02")
        self.assertEqual(str(spans[1][0]), "2026-03-13")     # Build starts when Design ends
        self.assertEqual(str(spans[1][1]), "2026-03-27")
        self.assertEqual(str(spans[2][0]), "2026-03-27")

    def test_exactly_200_points_pass_and_201_fail(self):
        ok = {"type": "scatter", "series": [{"name": "s", "points": [[i, i] for i in range(100)]}, {"name": "t", "points": [[i, i] for i in range(100)]}]}
        T.validate_component(call("chart", ok))
        bad = copy.deepcopy(ok); bad["series"][0]["points"].append([1, 1])
        with self.assertRaises(ValueError) as cm:
            T.validate_component(call("chart", bad))
        self.assertIn("at most 200", str(cm.exception))

    def test_chart_samples_cover_every_type(self):
        types = {c["data"]["type"] for c in F.VALID["chart"]}
        self.assertEqual(types, {"bar", "stacked", "hbar", "line", "area", "pie", "donut", "scatter", "histogram", "radar", "gauge", "heatmap"})

    def test_draw_chart_alias(self):
        r = T.run({"name": "draw_chart", "level": "off", "arguments": {"kind": "bar", "title": "T", "x_label": "x", "y_label": "y", "data": [{"label": "a", "y": 1}, {"label": "b", "y": 2}]}})
        self.assertTrue(r["ok"], r)
        self.assertIn("Rendered chart", r["output"])
        r = T.run({"name": "draw_chart", "level": "off", "arguments": {"kind": "scatter", "data": [{"x": 1, "y": 2}, {"x": 2, "y": 3}]}})
        self.assertTrue(r["ok"], r)
        self.assertNotIn("draw_chart", [t["name"] for t in T.available()])

    def test_graph_id_typos_get_a_hint(self):
        with self.assertRaises(ValueError) as cm:
            T.validate_component(call("flowchart", {"nodes": [{"id": "login", "label": "L"}, {"id": "home", "label": "H"}], "edges": [{"from": "logn", "to": "home"}]}))
        self.assertIn('did you mean "login"', str(cm.exception))


class TestLegacyAlias(unittest.TestCase):
    def test_all_three_legacy_kinds(self):
        cases = [
            {"kind": "metric", "title": "Speed", "label": "tok/s", "value": 4.2, "detail": "median"},
            {"kind": "comparison", "title": "Cmp", "items": [{"label": "A", "value": 1, "description": "d"}, {"label": "B", "value": "2"}]},
            {"kind": "timeline", "title": "TL", "events": [{"date": "2020", "title": "x", "detail": "y"}, {"date": "2021-03-04", "title": "z"}]},
        ]
        for c in cases:
            with self.subTest(kind=c["kind"]):
                self.assertIn("Rendered", T.render_widget(c))

    def test_legacy_errors_are_still_errors(self):
        for bad in ({"kind": "bogus"}, {"kind": "metric", "title": "x"}, {"kind": "timeline", "title": "x", "events": [{"date": "2023-02-30", "title": "a"}, {"date": "2024", "title": "b"}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                T.render_widget(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
