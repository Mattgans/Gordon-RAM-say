import unittest

from gordon_ramsay.benchmark import frying_overlap_metrics
from gordon_ramsay.evaluate import evaluate
from gordon_ramsay.experiment import variants
from gordon_ramsay.visual import frying_spans, temporal_frying_spans, window_frying_spans


def _obs(
    timestamp, *, strong=True, cx=0.5, cy=0.5, ring_dark=0.4,
    gray_corr=0.9, hist_corr=0.95, stability=0.8, candidates=None,
):
    if candidates is None:
        candidates = [{"cx": cx, "cy": cy, "strong": strong, "ring_dark": ring_dark}] if strong is not None else []
    return {
        "timestamp": timestamp,
        "gray_corr": gray_corr,
        "hist_corr": hist_corr,
        "stability": stability,
        "candidates": candidates,
    }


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

    def test_window_detector_accepts_stable_frying_and_rejects_rapid_montage(self):
        montage = [
            _obs(0.0, cx=0.2, cy=0.2),
            _obs(0.5, cx=0.8, cy=0.8, gray_corr=0.05, hist_corr=0.4, stability=0.05),
            _obs(1.0, cx=0.3, cy=0.7, gray_corr=0.10, hist_corr=0.4, stability=0.05),
            _obs(1.5, cx=0.7, cy=0.2, gray_corr=0.05, hist_corr=0.4, stability=0.05),
            _obs(2.0, strong=None, gray_corr=0.10, hist_corr=0.3, stability=0.05),
        ]
        frying = [_obs(4.0 + 0.5 * k, cx=0.5, cy=0.5) for k in range(11)]
        spans = list(window_frying_spans(montage + frying))
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]["start_seconds"], spans[0]["end_seconds"]), (4.0, 9.0))

    def test_window_detector_splits_at_transfer_transition_and_drops_short_tail(self):
        frying = [_obs(0.5 * k, ring_dark=0.45) for k in range(12)]  # 0..5.5 s
        plate_tail = [
            _obs(6.0, gray_corr=0.10, hist_corr=0.5, stability=0.05, ring_dark=0.40),
            _obs(6.5, stability=0.10, ring_dark=0.40),
            _obs(7.0, stability=0.05, ring_dark=0.40),
            _obs(7.5, stability=0.60, ring_dark=0.40),
            _obs(8.0, stability=0.60, ring_dark=0.40),
            _obs(8.5, stability=0.60, ring_dark=0.40),
        ]
        spans = list(window_frying_spans(frying + plate_tail))
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]["start_seconds"], spans[0]["end_seconds"]), (0.0, 5.5))

    def test_window_detector_bridges_multi_angle_dark_pan_cuts(self):
        angle_a = [_obs(0.5 * k, cx=0.45, cy=0.50, ring_dark=0.75) for k in range(6)]
        angle_b = [
            _obs(3.0, cx=0.62, cy=0.60, ring_dark=0.75, gray_corr=0.05, hist_corr=0.60, stability=0.05),
            *[_obs(3.5 + 0.5 * k, cx=0.62, cy=0.60, ring_dark=0.75) for k in range(5)],
        ]
        spans = list(window_frying_spans(angle_a + angle_b))
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]["start_seconds"], spans[0]["end_seconds"]), (0.0, 5.5))

    def test_frying_overlap_metrics_tracks_iou_and_false_positives(self):
        action = {"kind": "action", "label": "Fry the egg", "action_id": "fry", "source": "visual"}
        reference = {"duration_seconds": 30.0, "events": [dict(action, start_seconds=10.0, end_seconds=20.0)]}
        predicted = {
            "duration_seconds": 30.0,
            "events": [
                dict(action, start_seconds=2.0, end_seconds=5.0),
                dict(action, start_seconds=10.0, end_seconds=22.0),
            ],
        }
        metrics = frying_overlap_metrics(predicted, reference)
        self.assertEqual(metrics["false_positive_spans"], 1)
        self.assertEqual(metrics["false_positive_seconds"], 5.0)
        self.assertAlmostEqual(metrics["mean_iou"], 10.0 / 12.0, places=4)
