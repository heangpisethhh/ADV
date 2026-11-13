import math
import unittest
from bleu_core import calculate_bleu, tokenize, ngrams

class BLEUTests(unittest.TestCase):
    def test_perfect_match(self):
        r = calculate_bleu('the cat sat on the mat', 'the cat sat on the mat')
        self.assertAlmostEqual(r.score, 1.0)
        self.assertAlmostEqual(r.bp, 1.0)

    def test_shorter_gets_brevity_penalty(self):
        r = calculate_bleu('the cat', 'the cat sat on the mat')
        self.assertLess(r.bp, 1)
        self.assertAlmostEqual(r.bp, math.exp(1-6/2))

    def test_no_unigrams_no_bleu_without_smoothing(self):
        r = calculate_bleu('fish swim', 'cats sleep', smoothing='none')
        self.assertEqual(r.score, 0)

    def test_clipping_repeated_words(self):
        r = calculate_bleu('cat cat cat', 'cat', max_order=1, smoothing='none')
        self.assertEqual(r.details[0].matched, 1)
        self.assertEqual(r.details[0].total, 3)
        self.assertAlmostEqual(r.score, 1/3)

    def test_effective_order_for_short_sentence(self):
        r = calculate_bleu('hello', 'hello', max_order=4)
        self.assertEqual(r.effective_order, 1)
        self.assertAlmostEqual(r.score, 1)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            calculate_bleu('...','hello')

if __name__ == '__main__':
    unittest.main()
