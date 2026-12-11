import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gordon_ramsay.extract import build_open_vocab_prompts, extract_evidence


class _FakeBoxes:
    def __init__(self, cls_ids, confs=None):
        self._cls_ids = cls_ids
        self._confs = confs

    @property
    def cls(self):
        return SimpleNamespace(tolist=lambda: list(self._cls_ids))

    @property
    def conf(self):
        if self._confs is None:
            return None
        return SimpleNamespace(tolist=lambda: list(self._confs))


class _FakeDetector:
    def __init__(self, names, per_call_cls, per_call_confs=None):
        self.names = names
        self._calls = iter(per_call_cls)
        self._conf_calls = iter(per_call_confs) if per_call_confs is not None else None

    def predict(self, image, conf=None, verbose=False):
        cls_ids = next(self._calls, [])
        confs = next(self._conf_calls, []) if self._conf_calls is not None else None
        return [SimpleNamespace(names=self.names, boxes=_FakeBoxes(cls_ids, confs))]


class ExtractIngredientTests(unittest.TestCase):
    def test_build_open_vocab_prompts_expands_known_and_custom_ingredients(self):
        prompts, mapping = build_open_vocab_prompts(["egg", "custom herb"])
        self.assertIn("fried egg", prompts)
        self.assertIn("custom herb", prompts)
        self.assertEqual(mapping["fried egg"], "egg")
        self.assertEqual(mapping["custom herb"], "custom herb")

    def test_extract_evidence_filters_transient_visual_hits_and_maps_vlm_prompts(self):
        # 4 frames: egg appears twice (persistent), garlic once (transient flicker)
        frames = [(0.0, None), (0.5, None), (1.0, None), (1.5, None)]

        class _FakeVideo:
            def __enter__(self):
                return 2.0, iter(frames)

            def __exit__(self, *args):
                return False

        vlm = _FakeDetector(
            {0: "fried egg", 1: "garlic clove"},
            [[0, 1], [0], [], []],
        )
        with patch("gordon_ramsay.extract.sampled_video", return_value=_FakeVideo()):
            ev = extract_evidence(
                "dummy.mp4",
                0.5,
                open_vocab_detector=vlm,
                prompt_map={"fried egg": "egg", "garlic clove": "garlic"},
                ingredients=["egg", "garlic"],
                min_visual_hits=2,
            )

        labels = [(e["label"], e["source"]) for e in ev["events"] if e["kind"] == "ingredient"]
        self.assertEqual(labels, [("egg", "vlm")])
        by_label = {g["label"]: g for g in ev["ingredient_guesses"]}
        self.assertEqual(by_label["egg"]["status"], "confirmed")
        self.assertEqual(by_label["garlic"]["status"], "below_min_hits")

    def test_extract_records_low_confidence_and_single_hit_guesses(self):
        frames = [(0.0, None), (0.5, None), (1.0, None)]

        class _FakeVideo:
            def __enter__(self):
                return 1.5, iter(frames)

            def __exit__(self, *args):
                return False

        # egg crosses 0.20 once (below min_visual_hits=2); rice crosses 0.05 twice (low_confidence)
        vlm = _FakeDetector(
            {0: "fried egg", 1: "rice"},
            [[0, 1], [1], []],
            [[0.25, 0.14], [0.16], []],
        )
        with patch("gordon_ramsay.extract.sampled_video", return_value=_FakeVideo()):
            ev = extract_evidence(
                "dummy.mp4",
                0.5,
                open_vocab_detector=vlm,
                prompt_map={"fried egg": "egg", "rice": "rice"},
                ingredients=["egg", "rice"],
                open_vocab_conf=0.20,
                min_visual_hits=2,
                guess_conf=0.05,
            )

        self.assertEqual([e for e in ev["events"] if e["kind"] == "ingredient"], [])
        guesses = {g["label"]: g for g in ev["ingredient_guesses"]}
        self.assertEqual(guesses["egg"]["status"], "below_min_hits")
        self.assertEqual(guesses["egg"]["max_confidence"], 0.25)
        self.assertEqual(guesses["egg"]["frame_hits"], 1)
        self.assertEqual(guesses["rice"]["status"], "low_confidence")
        self.assertEqual(guesses["rice"]["max_confidence"], 0.16)
        self.assertEqual(guesses["rice"]["frame_hits"], 2)

    def test_extract_skips_asr_when_video_has_no_audio_stream(self):
        class _FakeVideo:
            def __enter__(self):
                return 2.0, iter([])

            def __exit__(self, *args):
                return False

        class _NoAudioSpeech:
            def transcribe(self, *args, **kwargs):
                raise AssertionError("speech.transcribe should not be called without audio")

        with patch("gordon_ramsay.extract.sampled_video", return_value=_FakeVideo()):
            with patch("gordon_ramsay.extract._has_audio_stream", return_value=False):
                ev = extract_evidence("silent.mp4", 0.5, speech=_NoAudioSpeech())

        self.assertEqual(ev["duration_seconds"], 2.0)
        self.assertEqual(ev["events"], [])
