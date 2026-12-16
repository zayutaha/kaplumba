import importlib.util, os, random, unittest
_s = importlib.util.spec_from_file_location("cr", os.path.join(os.path.dirname(__file__), "cache_replay.py"))
cr = importlib.util.module_from_spec(_s); _s.loader.exec_module(cr)

class T(unittest.TestCase):
    def test_belady_hand_example(self):
        # classic: refs a b c a d a b, 2 slots -> OPT misses a b c d b = 5 ; LRU misses a b c a d a(hit?) ...
        seq = [{x} for x in "abcadab"]
        self.assertEqual(cr.simulate(seq, 2, "OPT")[1], 5)
        self.assertEqual(cr.simulate(seq, 2, "LRU")[1], 6)
    def test_opt_never_worse(self):
        random.seed(2)
        seq = [set(random.sample(range(80), 6)) for _ in range(400)]
        for slots in (12, 24, 48):
            o = cr.simulate(seq, slots, "OPT")[1]
            self.assertLessEqual(o, cr.simulate(seq, slots, "LRU")[1])
            self.assertLessEqual(o, cr.simulate(seq, slots, "LFU")[1])
    def test_full_cache_only_cold_misses(self):
        seq = [{1, 2}, {2, 3}, {1, 3}]
        self.assertEqual(cr.simulate(seq, 3, "OPT")[1], 3)
        self.assertEqual(cr.simulate(seq, 3, "LRU")[1], 3)

if __name__ == "__main__":
    unittest.main()
