import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gordon_ramsay.evaluate import evaluate_recipe_quality
from gordon_ramsay.generate import synthesize_recipe
from gordon_ramsay.pipeline import run_clip_pipeline


class PipelineAndQualityTests(unittest.TestCase):
    def test_evaluate_recipe_quality_scores_completeness_and_clarity(self):
        reference = {
            "duration_seconds": 30.0,
            "events": [
                {"kind": "ingredient", "label": "egg", "start_seconds": 1.0, "end_seconds": 1.0},
                {"kind": "quantity", "ingredient": "egg", "label": "2", "source": "ocr", "start_seconds": 1.0, "end_seconds": 1.0},
                {"kind": "temperature", "label": "medium heat", "source": "ocr", "start_seconds": 3.0, "end_seconds": 3.0},
                {"kind": "action", "action_id": "fry", "label": "Fry eggs", "source": "visual", "start_seconds": 4.0, "end_seconds": 16.0},
                {"kind": "cook_time", "label": "2 mins", "source": "ocr", "start_seconds": 14.0, "end_seconds": 14.0},
                {"kind": "action", "action_id": "plate", "label": "Plate eggs", "source": "visual", "start_seconds": 17.0, "end_seconds": 19.0},
            ],
        }
        synthesized = synthesize_recipe(reference, title="Test")
        quality = evaluate_recipe_quality(synthesized, reference)
        self.assertEqual(quality["completeness_score"], 1.0)
        self.assertEqual(quality["quantity_preservation"], 1.0)
        self.assertEqual(quality["measurement_preservation"], 1.0)
        self.assertEqual(quality["ordered_step_recall"], 1.0)
        self.assertTrue(quality["clarity"]["chronological"])
        self.assertEqual(quality["clarity"]["duplicate_steps"], 0)
        self.assertEqual(quality["clarity"]["sentence_clarity"], 1.0)

    def test_run_clip_pipeline_writes_artifacts_and_evaluates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "examples").mkdir()
            (root / "Short Videos").mkdir()
            video = root / "Short Videos" / "sample_clip.mp4"
            video.write_bytes(b"")
            ref_path = root / "examples" / "sample_clip.json"
            reference = {
                "duration_seconds": 20.0,
                "events": [
                    {"kind": "action", "action_id": "fry", "label": "Fry the egg", "start_seconds": 4.0, "end_seconds": 14.0}
                ],
            }
            ref_path.write_text(json.dumps(reference), encoding="utf-8")
            (root / "examples" / "fried_egg_video_split.json").write_text(
                json.dumps([
                    {"video": "Short Videos/sample_clip.mp4", "reference": "examples/sample_clip.json", "split": "development"}
                ]),
                encoding="utf-8",
            )
            fake_evidence = {
                "duration_seconds": 20.0,
                "events": [
                    {"kind": "action", "action_id": "fry", "label": "Fry the egg", "source": "visual", "start_seconds": 4.0, "end_seconds": 14.0}
                ],
            }
            out_dir = root / "out"
            with patch("gordon_ramsay.pipeline.extract_evidence", return_value=fake_evidence):
                result = run_clip_pipeline(video, root=root, output_dir=out_dir)

            self.assertTrue((out_dir / "sample_clip.json").is_file())
            self.assertTrue((out_dir / "sample_clip.recipe.json").is_file())
            self.assertTrue((out_dir / "sample_clip.md").is_file())
            self.assertTrue((out_dir / "sample_clip.eval.json").is_file())
            self.assertEqual(result["evaluation"]["frying"]["mean_iou"], 1.0)
            self.assertEqual(result["evaluation"]["recipe_quality"]["completeness_score"], 1.0)
