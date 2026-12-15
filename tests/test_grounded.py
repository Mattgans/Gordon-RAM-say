import io
import json
import unittest
from unittest.mock import patch

from gordon_ramsay.grounded import curate


class GroundedTests(unittest.TestCase):
    evidence = {"duration_seconds": 10, "events": [
        dict(kind="action", label="Plate", start_seconds=8, end_seconds=9),
        dict(kind="action", label="Fry", start_seconds=2, end_seconds=7),
        dict(kind="cook_time", label="2 minutes", source="ocr", start_seconds=3, end_seconds=3),
    ]}

    @patch("gordon_ramsay.grounded.urlopen")
    def test_restores_order_and_keeps_measurements(self, request):
        request.return_value = io.StringIO(json.dumps({"response": '{"keep":[1,0,1]}'}))
        events = curate(self.evidence)["events"]
        self.assertEqual([e["label"] for e in events], ["2 minutes", "Fry", "Plate"])

    @patch("gordon_ramsay.grounded.urlopen")
    def test_rejects_negative_index(self, request):
        request.return_value = io.StringIO(json.dumps({"response": '{"keep":[-1]}'}))
        with self.assertRaises(ValueError):
            curate(self.evidence)
