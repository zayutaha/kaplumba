import json
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
from score import score


class SetScoreTests(unittest.TestCase):
    def test_set_judge_overrides_whole_sentence_substring(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_path = Path(tmp) / 'recent-08.json'
            judge_path = run_path.with_suffix('.judge.json')
            judge_path.write_text('\n'.join(json.dumps(x) for x in [
                {'pass': True, 'reason': 'Answer gives 1.2 billion tobacco users in the October trends report.'},
                {'pass': True, 'reason': 'Answer gives 6.1 billion and three-quarters protected in the separate June MPOWER report.'},
            ]))
            q = {'check': 'set', 'reference': 'WHO October report: 1.2 billion users; June report: 6.1 billion protected; separate reports; neither is law', 'rubric': ['October user count', 'June protected count']}
            run = {'messages': [{'role': 'assistant', 'parts': [{'type': 'text', 'text': 'Two separate reports give these figures.'}]}]}
            self.assertEqual(score(q, run, run_path), (True, 1.0, ''))

    def test_set_judge_must_cover_the_rubric(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_path = Path(tmp) / 'product-04.json'
            run_path.with_suffix('.judge.json').write_text(json.dumps({'pass': True, 'reason': 'First criterion.'}) + '\n')
            q = {'check': 'set', 'reference': 'one prose sentence, with several; semicolon-separated facts', 'rubric': ['first', 'second']}
            run = {'answer': 'The sentence includes the facts.'}
            self.assertEqual(score(q, run, run_path), (False, 0.5, 'set judged 1/2 items'))

    def test_set_substring_scoring_remains_default_without_judgement(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_path = Path(tmp) / 'recent-02.json'
            q = {'check': 'set', 'reference': ['over 4x', '10-core GPU', '153']}
            run = {'messages': [{'role': 'assistant', 'parts': [{'type': 'text', 'text': 'over 4x, 10-core GPU, 153 GB/s'}]}]}
            self.assertEqual(score(q, run, run_path), (True, 1.0, ''))


if __name__ == '__main__':
    unittest.main()
