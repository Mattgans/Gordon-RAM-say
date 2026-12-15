import unittest

from gordon_ramsay.evaluate import evaluate
from gordon_ramsay.experiment import variants
from gordon_ramsay.visual import frying_spans, temporal_frying_spans


class VisualTimingTests(unittest.TestCase):
    def test_frying_needs_overlapping_egg_and_ingredient_needs_two_frames(self):
        egg = dict(kind="ingredient", label="egg", start_seconds=2, end_seconds=2)
        pasta = dict(kind="ingredient", label="pasta", start_seconds=5, end_seconds=6)
        early = dict(kind="action", action_id="fry", start_seconds=1, end_seconds=3)
        late = dict(early, start_seconds=4, end_seconds=8)
        result = variants([egg, pasta, early, late], [], [])
        self.assertEqual(result["yolo"], [egg, pasta])
        self.assertEqual(result["repeated"], [pasta])
        self.assertEqual(result["gated"], [pasta, early])

    def test_temporal_spans_extend_near_clear_detections_only(self):
        candidates = list(range(10))
        self.assertEqual(list(temporal_frying_spans(candidates, [5])), [])
        span, = temporal_frying_spans(candidates, [5, 6])
        self.assertEqual((span["start_seconds"], span["end_seconds"]), (3, 8))

    def test_observations_bridge_short_gaps_and_drop_isolated_detections(self):
        spans = list(frying_spans([0, 15, 16, 19, 30]))
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]["start_seconds"], spans[0]["end_seconds"]), (15, 19))

    def test_a_cut_prevents_joining_short_runs_into_a_long_detection(self):
        observations = [15, 16, 17, 18, 19, 20]
        self.assertEqual(len(list(frying_spans(observations, minimum_seconds=4))), 1)
        self.assertEqual(list(frying_spans(observations, cuts=[18], minimum_seconds=4)), [])

    def test_localization_counts_visual_overlap_and_excludes_speech_times(self):
        action = {"kind": "action", "label": "Fry the egg", "action_id": "fry"}
        reference = {
            "duration_seconds": 49.9,
            "events": [dict(action, start_seconds=13, end_seconds=34)],
        }
        predicted = {
            "duration_seconds": 49.9,
            "events": [
                dict(action, start_seconds=15, end_seconds=36, source="visual"),
                dict(action, start_seconds=15, end_seconds=36, source="asr"),
                dict(action, start_seconds=40, end_seconds=47, source="visual"),
            ],
        }
        metrics = evaluate(predicted, reference)
        self.assertEqual(metrics["actions"]["predicted"], 3)
        self.assertEqual(metrics["localized_ordered_steps"]["predicted"], 2)
        self.assertEqual(metrics["localized_ordered_steps"]["matched"], 1)
