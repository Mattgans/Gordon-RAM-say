import json
import tempfile
import unittest
from pathlib import Path

from gordon_ramsay.gallery import build_gallery_data


class GalleryTests(unittest.TestCase):
    def test_build_gallery_data_collects_references_and_runs_and_skips_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "examples").mkdir()
            (root / "Short Videos").mkdir()
            (root / "runs" / "benchmark" / "window").mkdir(parents=True)

            (root / "Short Videos" / "clip.mp4").write_bytes(b"")
            (root / "examples" / "fried_egg_video_split.json").write_text(
                json.dumps([
                    {
                        "video": "Short Videos/clip.mp4",
                        "reference": "examples/sample_clip.json",
                        "split": "development",
                    }
                ]),
                encoding="utf-8",
            )
            reference = {
                "duration_seconds": 15.0,
                "events": [
                    {"kind": "ingredient", "label": "egg", "start_seconds": 2.0, "end_seconds": 2.0},
                    {"kind": "action", "action_id": "fry", "label": "Fry egg", "start_seconds": 3.0, "end_seconds": 12.0},
                ],
            }
            (root / "examples" / "sample_clip.json").write_text(json.dumps(reference), encoding="utf-8")

            # Valid run matching stem
            run_pred = {
                "duration_seconds": 15.0,
                "events": [
                    {"kind": "action", "action_id": "fry", "label": "Fry the egg", "source": "visual", "start_seconds": 3.0, "end_seconds": 12.0}
                ],
            }
            (root / "runs" / "benchmark" / "window" / "sample_clip.json").write_text(
                json.dumps(run_pred), encoding="utf-8",
            )
            # Custom-named run matching unique duration
            (root / "runs" / "custom-run.json").write_text(json.dumps(run_pred), encoding="utf-8")
            # Multimodal-VLM run with unconfirmed ingredient guesses
            (root / "runs" / "multimodal-vlm").mkdir(parents=True)
            vlm_run = {
                "duration_seconds": 15.0,
                "events": run_pred["events"],
                "ingredient_guesses": [
                    {"label": "egg", "source": "vlm", "frame_hits": 1, "confirmed_hits": 1, "max_confidence": 0.22, "start_seconds": 1.0, "end_seconds": 1.0, "status": "below_min_hits"}
                ],
            }
            (root / "runs" / "multimodal-vlm" / "sample_clip.json").write_text(
                json.dumps(vlm_run), encoding="utf-8",
            )
            # Non-evidence summary JSON should be ignored as a run, but loaded as benchmark_summary
            (root / "runs" / "benchmark-summary.json").write_text(
                json.dumps({
                    "window": {
                        "overall": {"clips": 1, "mean_ref_fry_iou": 1.0, "localized_steps": {"matched": 1, "predicted": 1, "reference": 1}, "false_positive_spans": 0, "false_positive_seconds": 0.0},
                        "by_split": {},
                    }
                }),
                encoding="utf-8",
            )

            data = build_gallery_data(root)
            self.assertEqual(len(data["references"]), 1)
            self.assertEqual(data["references"][0]["group"], "development")
            self.assertIn("# Sample Clip", data["references"][0]["markdown"])
            self.assertEqual(len(data["runs"]), 3)
            # Preferred ingredient-capable run group is ordered before frying-only runs
            self.assertEqual(data["runs"][0]["group"], "multimodal-vlm")
            by_group = {item["group"]: item for item in data["runs"]}
            self.assertEqual(by_group["benchmark/window"]["evaluation"]["frying"]["mean_iou"], 1.0)
            self.assertFalse(by_group["benchmark/window"]["has_ingredient_detector"])
            self.assertTrue(by_group["multimodal-vlm"]["has_ingredient_detector"])
            self.assertEqual(by_group["multimodal-vlm"]["ingredient_guesses"][0]["label"], "egg")
            self.assertEqual(by_group["root"]["clip_id"], "custom-run")
            self.assertEqual(by_group["root"]["video"], "../Short%20Videos/clip.mp4")
            self.assertEqual(len(by_group["root"]["reference_steps"]), 1)
            self.assertIn("window", data["benchmark_summary"])
