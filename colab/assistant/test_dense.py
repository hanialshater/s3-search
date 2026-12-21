import unittest
from colab.assistant.fusion import rrf
from colab.assistant.dense_report import complement


class DenseTest(unittest.TestCase):
    def test_equal_budget(self):
        left = list(range(100))
        right = list(range(100, 200))
        result = rrf(left, right)
        self.assertEqual(result[:4], [0, 100, 1, 101])
        scores = complement(left, right, result, {0, 99, 101, 199})
        self.assertEqual(scores["potential"], .5)
        self.assertEqual(scores["net"], 0)
        self.assertEqual(scores["promoted"], 1)
        self.assertEqual(scores["displaced"], 1)

    def test_overlap_and_short_list(self):
        left = [80, 90]
        right = list(range(100))
        result = rrf(left, right)
        self.assertEqual(result[:2], left)
        scores = complement(left, right, result, {80, 1})
        self.assertEqual(scores["overlap"], 2)
        self.assertEqual(scores["net"], .5)
