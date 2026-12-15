import unittest
from unittest.mock import patch

import numpy as np

from gordon_ramsay.actions import (
    ACTION_PROMPTS, BACKGROUND, available_actions, clip_action_spans,
    fuse_action_events, viterbi_labels,
)
from gordon_ramsay.extract import extract_evidence


def _onehot_embeddings(labels, classes, noise=0.0, seed=0):
    """Unit vectors that point at class ``labels[i]`` in a 3-class toy space."""
    rng = np.random.default_rng(seed)
    eye = np.eye(len(classes), dtype=np.float32)
    emb = np.stack([eye[classes.index(label)] for label in labels]) + noise * rng.standard_normal((len(labels), len(classes)))
    return (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)


class ActionSegmentationTests(unittest.TestCase):
    classes = [BACKGROUND, "crack", "fry"]

    def test_vocabulary_has_labels_and_prompts(self):
        self.assertNotIn(BACKGROUND, available_actions())
        for action in available_actions():
            label, prompts = ACTION_PROMPTS[action]
            self.assertTrue(label and prompts)

    def test_viterbi_suppresses_single_frame_flicker(self):
        probs = np.array([[0.9, 0.1]] * 4 + [[0.4, 0.6]] + [[0.9, 0.1]] * 4)
        self.assertEqual(viterbi_labels(probs, switch_penalty=4.0), [0] * 9)
        self.assertEqual(viterbi_labels(probs, switch_penalty=0.0)[4], 1)

    def test_spans_follow_label_changes_and_skip_background(self):
        labels = [BACKGROUND] * 4 + ["crack"] * 4 + ["fry"] * 12 + [BACKGROUND] * 4
        timestamps = [0.5 * i for i in range(len(labels))]
        emb = _onehot_embeddings(labels, self.classes)
        events = clip_action_spans(
            timestamps, emb, self.classes, np.eye(3, dtype=np.float32),
            smooth_seconds=0.5, center_weight=0.0,
        )
        self.assertEqual([e["action_id"] for e in events], ["crack", "fry"])
        self.assertEqual((events[0]["start_seconds"], events[0]["end_seconds"]), (2.0, 4.0))
        self.assertEqual((events[1]["start_seconds"], events[1]["end_seconds"]), (4.0, 10.0))
        self.assertTrue(all(e["source"] == "clip" and e["kind"] == "action" for e in events))
        self.assertTrue(all(type(e["start_seconds"]) is float for e in events))

    def test_spans_drop_short_and_low_confidence_segments(self):
        labels = [BACKGROUND] * 6 + ["crack"] + [BACKGROUND] * 6
        timestamps = [0.5 * i for i in range(len(labels))]
        emb = _onehot_embeddings(labels, self.classes)
        events = clip_action_spans(
            timestamps, emb, self.classes, np.eye(3, dtype=np.float32),
            smooth_seconds=0.5, switch_penalty=0.0, minimum_seconds=1.0, center_weight=0.0,
        )
        self.assertEqual(events, [])

    def test_empty_input_returns_no_events(self):
        self.assertEqual(clip_action_spans([], np.zeros((0, 3)), self.classes, np.eye(3)), [])


class FusionTests(unittest.TestCase):
    def _clip(self, action, start, end):
        return {"kind": "action", "action_id": action, "label": f"{action}.", "source": "clip",
                "start_seconds": start, "end_seconds": end}

    def test_text_instruction_folds_into_overlapping_clip_span(self):
        events = [
            self._clip("fry", 4.0, 12.0),
            {"kind": "action", "action_id": "fry", "label": "fry until the whites set", "source": "asr",
             "start_seconds": 6.0, "end_seconds": 8.0},
            {"kind": "ingredient", "label": "egg", "source": "vlm", "start_seconds": 1.0, "end_seconds": 9.0},
        ]
        fused = fuse_action_events(events)
        actions = [e for e in fused if e["kind"] == "action"]
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["label"], "fry until the whites set")
        self.assertEqual(actions[0]["text_sources"], ["asr"])
        self.assertEqual(sum(e["kind"] == "ingredient" for e in fused), 1)

    def test_overlapping_dedicated_span_is_deduplicated(self):
        window = {"kind": "action", "action_id": "fry", "label": "Fry the egg", "source": "visual",
                  "start_seconds": 5.0, "end_seconds": 11.0}
        clip = self._clip("fry", 4.0, 12.0)
        self.assertEqual([e["source"] for e in fuse_action_events([window, clip])], ["clip"])
        self.assertEqual([e["source"] for e in fuse_action_events([window, clip], prefer="dedicated")], ["visual"])

    def test_distinct_actions_are_kept_in_time_order(self):
        events = [self._clip("plate", 20.0, 22.0), self._clip("crack", 1.0, 2.0),
                  {"kind": "action", "action_id": "flip", "label": "flip", "source": "ocr",
                   "start_seconds": 15.0, "end_seconds": 15.0}]
        self.assertEqual([e["action_id"] for e in fuse_action_events(events)], ["crack", "flip", "plate"])


class _FakeActionModel:
    classes = [BACKGROUND, "crack", "fry"]

    def encode_images(self, images):
        return _onehot_embeddings(images, self.classes)

    def encode_prompts(self, actions=None):
        return list(self.classes), np.eye(3, dtype=np.float32)


class ExtractIntegrationTests(unittest.TestCase):
    def test_extract_adds_clip_action_spans(self):
        labels = [BACKGROUND] * 4 + ["crack"] * 4 + ["fry"] * 12
        frames = [(0.5 * i, label) for i, label in enumerate(labels)]

        class _FakeVideo:
            def __enter__(self):
                return 10.0, iter(frames)

            def __exit__(self, *args):
                return False

        with patch("gordon_ramsay.extract.sampled_video", return_value=_FakeVideo()):
            evidence = extract_evidence("clip.mp4", 0.5, action_model=_FakeActionModel())
        self.assertEqual([e["action_id"] for e in evidence["events"]], ["crack", "fry"])
        self.assertEqual(evidence["duration_seconds"], 10.0)


if __name__ == "__main__":
    unittest.main()
