"""Self-test for check_visual_routing.py with good and sabotaged receipts. Run from this folder:
    python3 -m unittest -v test_check_visual_routing"""
import unittest

from check_visual_routing import check

S = {"id": "S", "cls": "S", "skill": ["charts"], "expected": ["chart"]}
N = {"id": "N", "cls": "N", "skill": None, "expected": ["text"]}
L = {"id": "L", "cls": "L", "skill": ["structured-guides"], "expected": ["steps"], "min_text": 100}


def read(sid, ok=True):
    return {"name": "read_skill", "args": {"id": sid}, "ok": ok, "component": None, "output": ""}


def render(comp, ok=True):
    return {"name": "render_component", "args": {"component": comp, "data": {}}, "ok": ok, "component": comp, "output": "bad" if not ok else "ok"}


def row(calls, text="Answer.", **kw):
    return {"error": None, "calls": calls, "final_text": text, **kw}


class Visual(unittest.TestCase):
    def test_s_pass(self):
        self.assertIsNone(check(S, row([read("charts"), render("chart")])))

    def test_s_retry_after_invalid_passes(self):
        self.assertIsNone(check(S, row([read("charts"), render("chart", False), render("chart")])))

    def test_s_extra_visual_allowed(self):
        self.assertIsNone(check(S, row([read("charts"), render("chart"), render("table")])))

    def test_s_text_only_fails(self):
        self.assertIn("expected a valid", check(S, row([])))

    def test_s_wrong_component_fails(self):
        self.assertIn("got ['table']", check(S, row([read("charts"), render("table")])))

    def test_s_render_before_read_fails(self):
        self.assertIn("before the render", check(S, row([render("chart"), read("charts")])))

    def test_s_wrong_skill_fails(self):
        self.assertIn("before the render", check(S, row([read("diagrams"), render("chart")])))

    def test_s_list_skills_fails(self):
        self.assertIn("list_skills", check(S, row([{"name": "list_skills", "args": {}, "ok": True}, read("charts"), render("chart")])))

    def test_s_svg_fails(self):
        self.assertIn("draw_svg", check(S, row([read("charts"), render("chart"), {"name": "draw_svg", "args": {}, "ok": True}])))

    def test_n_pass_and_fail(self):
        self.assertIsNone(check(N, row([])))
        self.assertIn("Markdown only", check(N, row([read("charts")])))
        self.assertEqual(check(N, row([], text="  ")), "empty answer")

    def test_l_long_markdown_passes(self):
        self.assertIsNone(check(L, row([], text="x" * 150)))
        self.assertIsNone(check(L, row([read("structured-guides"), render("steps")], text="x" * 150)))

    def test_l_all_text_counts(self):
        self.assertIsNone(check(L, row([], text="short", all_text="x" * 150)))

    def test_l_squeezed_fails(self):
        self.assertIn("squeezed", check(L, row([read("structured-guides"), render("steps")], text="See the steps above.")))

    def test_l_unread_render_fails(self):
        self.assertIn("without reading", check(L, row([render("steps")], text="x" * 150)))

    def test_l_never_valid_fails(self):
        self.assertIn("never validated", check(L, row([read("structured-guides"), render("steps", False)], text="x" * 150)))

    def test_error_row_fails(self):
        self.assertEqual(check(N, {"error": "request failed", "calls": [], "final_text": ""}), "request failed")


if __name__ == "__main__":
    unittest.main()
