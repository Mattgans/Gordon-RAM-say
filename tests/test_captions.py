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

    def test_parses_pinch_quantity_heat_level_and_synonym_actions(self):
        lines = ["Heat pan over medium heat, add a pinch of salt, then transfer egg to toast."]
        events = list(caption_events(lines, 10.0, ["salt", "egg"], source="ocr"))
        by_kind = {}
        for event in events:
            by_kind.setdefault(event["kind"], []).append(event)
        self.assertEqual(by_kind["temperature"][0]["label"], "medium heat")
        self.assertEqual(by_kind["quantity"][0]["label"], "a pinch")
        self.assertEqual(by_kind["quantity"][0]["ingredient"], "salt")
        action_ids = [event["action_id"] for event in by_kind["action"]]
        self.assertEqual(action_ids, ["heat", "add", "plate"])
