import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
from score import final_answer

class FinalAnswerTests(unittest.TestCase):
    def test_uses_final_prose_without_reasoning_or_tool_results(self):
        run = {
            'answer': 'visible card includes links from tool output',
            'messages': [{'role': 'assistant', 'parts': [
                {'type': 'reasoning', 'text': 'private thought'},
                {'type': 'tool', 'name': 'read_page', 'result': 'tool page text'},
                {'type': 'text', 'text': 'Final answer [source](https://example.com)'}
            ]}]
        }
        self.assertEqual(final_answer(run), 'Final answer [source](https://example.com)')

    def test_falls_back_for_legacy_runs_without_parts(self):
        self.assertEqual(final_answer({'answer': 'legacy answer'}), 'legacy answer')

if __name__ == '__main__': unittest.main()
