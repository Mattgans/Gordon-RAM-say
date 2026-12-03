import unittest

from gordon_ramsay.captions import caption_events
from gordon_ramsay.evaluate import evaluate


class CaptionTests(unittest.TestCase):
    def test_spoken_range_matches_the_caption_with_reversed_endpoints(self):
        reference_events = list(caption_events(["About 30S-1M"], 43.23, []))
        predicted_events = list(
            caption_events(["After about a minute to 30 seconds."], 41.64, [], "asr", 43.96)
        )
        self.assertEqual(predicted_events[0]["label"], "about a minute to 30 seconds")
        predicted = {"duration_seconds": 49.9, "events": predicted_events}
        reference = {"duration_seconds": 49.9, "events": reference_events}
        self.assertEqual(evaluate(predicted, reference)["measurements"]["matched"], 1)

    def test_time_abbreviation_requires_a_space_after_a_word_amount(self):
        self.assertEqual(list(caption_events(["I am ready."], 0, [])), [])
