import unittest
from itertools import product

import numpy as np

from gordon_ramsay.localize import decode, fit, mask, spans


class LocalizationTests(unittest.TestCase):
    def test_decoder_matches_exhaustive_search(self):
        scores = np.array([1, -0.1, 0.7, -0.3, -0.1])
        change = np.array([0, 0, 0, 0.3, 0])

        def objective(sequence):
            switches = np.diff(np.asarray(sequence, dtype=bool))
            costs = 0.6 * np.maximum(0, 1 - change[1:] / (55 / 255))
            return np.where(sequence, scores, -scores).sum() - costs @ switches

        best = max(map(objective, product([False, True], repeat=len(scores))))
        prediction = decode(scores, change)
        self.assertAlmostEqual(objective(prediction), best)
        self.assertEqual(prediction.tolist(), [True, True, True, False, False])

    def test_final_partial_interval_and_gaps(self):
        times = np.arange(0, 2.1, 0.5)
        truth = [True, False, True, True, True]
        events = spans(times, 2.1, truth)
        self.assertEqual(events[-1]["end_seconds"], 2.1)
        self.assertEqual(mask(times, events).tolist(), truth)

    def test_constant_feature_and_unbalanced_classes(self):
        x = np.array([[0, 1], [0, 1], [0, 1], [1, 1]])
        y = np.array([False, False, False, True])
        slope, bias = fit(x, y)
        np.testing.assert_array_equal(x @ slope + bias > 0, y)
