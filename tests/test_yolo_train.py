import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from gordon_ramsay.yolo_train import build_filtered_dataset, unpack_yolo_zip


class YoloDatasetPrepTests(unittest.TestCase):
    def test_unpack_and_filter_remaps_classes_and_balances_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "dataset.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr(
                    "data.yaml",
                    "train: ../train/images\nval: ../valid/images\ntest: ../test/images\n"
                    "nc: 3\nnames: ['Apple', 'Butter', 'Egg']\n",
                )
                for split, img_name, lbl in [
                    ("train", "egg1.jpg", "2 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n"),
                    ("train", "apple1.jpg", "0 0.5 0.5 0.3 0.3\n"),
                    ("train", "apple2.jpg", "0 0.4 0.4 0.2 0.2\n"),
                    ("valid", "butter1.jpg", "1 0.5 0.5 0.3 0.3\n"),
                ]:
                    zf.writestr(f"{split}/images/{img_name}", b"fake-jpg")
                    zf.writestr(f"{split}/labels/{Path(img_name).stem}.txt", lbl)

            raw_dir = root / "raw"
            out_dir = root / "filtered"
            unpack_yolo_zip(zip_path, raw_dir)
            stats = build_filtered_dataset(
                raw_dir,
                out_dir,
                class_map={"Egg": "egg", "Butter": "butter"},
                negative_ratio=1.0,
                seed=1,
            )

            self.assertEqual(stats["classes"], ["egg", "butter"])
            self.assertEqual(stats["splits"]["train"]["positive_images"], 1)
            self.assertEqual(stats["splits"]["train"]["negative_images"], 1)
            self.assertEqual(stats["splits"]["train"]["boxes_per_class"], {"egg": 1, "butter": 0})
            self.assertEqual(stats["splits"]["val"]["boxes_per_class"], {"egg": 0, "butter": 1})

            remapped = (out_dir / "train" / "labels" / "egg1.txt").read_text(encoding="utf-8").strip()
            self.assertTrue(remapped.startswith("0 0.5 0.5 0.2 0.2"))
            self.assertNotIn("\n", remapped)  # Apple box dropped

    def test_unpack_shortens_very_long_filenames_consistently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zip_path = root / "long.zip"
            long_stem = "very-long-roboflow-ingredient-image-name-" * 4 + "sample"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("data.yaml", "nc: 1\nnames: ['Egg']\n")
                zf.writestr(f"train/images/{long_stem}.jpg", b"jpg")
                zf.writestr(f"train/labels/{long_stem}.txt", "0 0.5 0.5 0.2 0.2\n")

            raw_dir = root / "raw"
            out_dir = root / "filtered"
            unpack_yolo_zip(zip_path, raw_dir)
            stats = build_filtered_dataset(raw_dir, out_dir, class_map={"Egg": "egg"})
            self.assertEqual(stats["splits"]["train"]["boxes_per_class"]["egg"], 1)
