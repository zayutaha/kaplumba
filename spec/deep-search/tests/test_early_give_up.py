import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
from annotate_metrics import is_early_give_up


class EarlyGiveUpTests(unittest.TestCase):
    def test_incomplete_answer_with_budget_remaining_is_early(self):
        self.assertTrue(is_early_give_up('I found only two of the requested items.', False, True, 5))

    def test_no_final_answer_is_not_a_give_up_answer(self):
        self.assertFalse(is_early_give_up('', False, True, 1))

    def test_timeout_with_plan_text_is_not_a_final_answer(self):
        self.assertFalse(is_early_give_up('Plan: check authoritative sources.', False, True, 1, True))

    def test_cannot_verify_after_too_few_queries_is_early(self):
        self.assertTrue(is_early_give_up("I couldn't verify this.", True, True, 2))

    def test_exhausted_budget_is_not_early(self):
        self.assertFalse(is_early_give_up('I could not verify this.', False, False, 1))


if __name__ == '__main__':
    unittest.main()
