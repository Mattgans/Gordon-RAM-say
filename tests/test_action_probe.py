import unittest
from unittest.mock import patch

import numpy as np

from gordon_ramsay.action_probe import (
    IGNORE, frame_labels, probe_probabilities, probe_spans, run_probe_benchmark,
    temporal_features, train_probe,
)
from gordon_ramsay.actions import BACKGROUND, clip_action_spans


IDS = [BACKGROUND, "crack", "fry", "plate"]


def _toy(labels, noise=0.05, seed=0):
    """Unit vectors near the one-hot direction of each frame's class (4-D space)."""
    rng = np.random.default_rng(seed)
    emb = np.eye(len(IDS))[labels] + noise * rng.standard_normal((len(labels), len(IDS)))
    return (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)


class TemporalFeatureTests(unittest.TestCase):
    def test_only_held_out_clips_share_a_fit(self):
        clips = [
            dict(id=str(i), split=split, embeddings=_toy([2, 2, 2]), timestamps=[0, 0.5, 1],
                 reference_json={"duration_seconds": 1.5, "events": []})
            for i, split in enumerate(["test", "development", "challenge"])
        ]
        with patch("gordon_ramsay.action_probe.train_probe", wraps=train_probe) as fit:
            result = run_probe_benchmark(clips, IDS, np.eye(4), motion_lag=1,
                                         train_splits={"development"}, probe={"epochs": 1})
        self.assertEqual(fit.call_count, 2)
        self.assertEqual([c["trained_on"] for c in result["clips"]], [1, 0, 1])
        self.assertEqual(result["splits"]["held_out"]["probe_only"]["clips"], 2)

    def test_change_is_directional_and_clamped_to_clip(self):
        x = np.array([[1.], [4.], [2.]])
        self.assertIs(temporal_features(x, 0), x)
        np.testing.assert_array_equal(temporal_features(x, 1), [[1, 3], [4, 1], [2, -2]])
        np.testing.assert_array_equal(temporal_features(x[:1], 4), [[1, 0]])
        with self.assertRaises(ValueError):
            temporal_features(x, -1)


class FrameLabelTests(unittest.TestCase):
    def test_shortest_covering_span_wins_and_gaps_are_background(self):
        reference = {"events": [
            {"kind": "action", "label": "Fry", "action_id": "fry", "start_seconds": 1.0, "end_seconds": 4.0},
            {"kind": "action", "label": "Crack", "action_id": "crack", "start_seconds": 1.0, "end_seconds": 2.0},
            {"kind": "ingredient", "label": "egg", "start_seconds": 0.0, "end_seconds": 5.0},
        ]}
        labels = frame_labels([0.0, 1.0, 1.5, 2.0, 3.5, 4.0], reference, IDS)
        self.assertEqual([IDS[i] for i in labels], [BACKGROUND, "crack", "crack", "fry", "fry", BACKGROUND])

    def test_unknown_action_ids_are_ignored(self):
        reference = {"events": [{"kind": "action", "label": "Turn", "action_id": "turn", "start_seconds": 0.0, "end_seconds": 1.0}]}
        self.assertEqual(frame_labels([0.5, 1.5], reference, IDS), [IGNORE, 0])


class TrainProbeTests(unittest.TestCase):
    def test_strong_anchor_keeps_zero_shot_weights(self):
        anchor = np.eye(len(IDS), dtype=np.float32)
        labels = [0, 2, 2, 1]
        weights, bias = train_probe(_toy([1, 1, 1, 1]), labels, anchor, l2=1e6, epochs=20)
        np.testing.assert_allclose(weights, anchor, atol=1e-3)

    def test_probe_corrects_a_misleading_text_classifier(self):
        # Text weights swap crack and fry; the probe should learn the true mapping.
        anchor = np.eye(len(IDS), dtype=np.float32)[[0, 2, 1, 3]]
        labels = [0] * 10 + [1] * 10 + [2] * 10
        emb = _toy(labels)
        self.assertLess((probe_probabilities(emb, anchor, np.zeros(4)).argmax(1) == labels).mean(), 0.5)
        weights, bias = train_probe(emb, labels, anchor, l2=0.0, epochs=200, learning_rate=0.01)
        self.assertGreater((probe_probabilities(emb, weights, bias).argmax(1) == labels).mean(), 0.95)

    def test_unseen_classes_stay_frozen(self):
        anchor = np.eye(len(IDS), dtype=np.float32)
        weights, bias = train_probe(_toy([0, 1, 2] * 5), [0, 1, 2] * 5, anchor, l2=0.0, epochs=50, learning_rate=0.01)
        np.testing.assert_array_equal(weights[3], anchor[3])
        self.assertEqual(float(bias[3]), 0.0)

    def test_ignored_frames_and_empty_training_are_safe(self):
        anchor = np.eye(len(IDS), dtype=np.float32)
        weights, bias = train_probe(_toy([1, 2]), [IGNORE, IGNORE], anchor)
        np.testing.assert_array_equal(weights, anchor)
        self.assertFalse(bias.any())


class ProbeSpanTests(unittest.TestCase):
    def test_full_zero_shot_weight_matches_clip_action_spans(self):
        labels = [0] * 4 + [1] * 4 + [2] * 12 + [0] * 4
        emb = _toy(labels)
        timestamps = [0.5 * i for i in range(len(labels))]
        text = np.eye(len(IDS), dtype=np.float32)
        decoder = {"smooth_seconds": 1.0, "switch_penalty": 2.0, "minimum_seconds": 1.0, "min_confidence": 0.15}
        expected = clip_action_spans(timestamps, emb, IDS, text, center_weight=0.5, **decoder)
        events = probe_spans(
            timestamps, emb, IDS, np.zeros_like(text), np.zeros(4),
            text_weights=text, zero_shot_weight=1.0, center_weight=0.5, **decoder,
        )
        self.assertEqual([(e["action_id"], e["start_seconds"], e["end_seconds"]) for e in events],
                         [(e["action_id"], e["start_seconds"], e["end_seconds"]) for e in expected])
        self.assertTrue(all(e["source"] == "clip" and e["model"] == "probe" for e in events))
        self.assertTrue(all(type(e["start_seconds"]) is float for e in events))


if __name__ == "__main__":
    unittest.main()
