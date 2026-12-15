"""Prepare YOLOv8 ingredient datasets, train weights/ingredients.pt, and evaluate on clips."""

import argparse
import hashlib
import json
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from .benchmark import load_dataset_entries
from .evaluate import evaluate
from .extract import extract_evidence, load_open_vocab_detector


DEFAULT_CLASS_MAP = {
    "Egg": "egg",
    "Butter": "butter",
    "Olive Oil": "olive oil",
    "Salt": "salt",
    "Garlic": "garlic",
}


def _load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _dump_yaml(path, payload):
    import yaml

    Path(path).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _safe_member_path(dest_dir, member_name):
    rel = Path(member_name)
    if len(rel.parts) == 3 and rel.parts[1] in ("images", "labels"):
        split, kind, filename = rel.parts
        stem = Path(filename).stem
        suffix = Path(filename).suffix
        if len(stem) > 64:
            digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:10]
            stem = f"{stem[:48]}_{digest}"
        return dest_dir / split / kind / f"{stem}{suffix}"
    return dest_dir / rel


def unpack_yolo_zip(zip_path, dest_dir, *, force=False):
    """Extract a Roboflow YOLOv8 zip archive and normalize its data.yaml paths."""
    zip_path = Path(zip_path)
    dest_dir = Path(dest_dir)
    marker = dest_dir / "data.yaml"
    if marker.is_file() and not force:
        return dest_dir

    if force and dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            target = _safe_member_path(resolved_dest, info.filename)
            if not str(target.resolve()).startswith(str(resolved_dest)):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    if marker.is_file():
        meta = _load_yaml(marker)
        meta["path"] = str(dest_dir.resolve())
        for key, subdir in (("train", "train/images"), ("val", "valid/images"), ("test", "test/images")):
            if (dest_dir / subdir).is_dir():
                meta[key] = subdir
        _dump_yaml(marker, meta)
    return dest_dir


def build_filtered_dataset(
    raw_dir,
    out_dir,
    *,
    class_map=None,
    negative_ratio=1.0,
    seed=42,
    force=False,
):
    """Build a focused canonical-name YOLO dataset with balanced negative samples."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    if out_dir.exists() and force:
        shutil.rmtree(out_dir)
    if (out_dir / "data.yaml").is_file() and not force:
        stats_path = out_dir / "dataset_stats.json"
        if stats_path.is_file():
            return json.loads(stats_path.read_text(encoding="utf-8"))

    raw_meta = _load_yaml(raw_dir / "data.yaml")
    raw_names = raw_meta["names"]
    mapping = class_map or DEFAULT_CLASS_MAP
    lowered_map = {k.casefold(): v for k, v in mapping.items()}

    target_names = []
    for target in mapping.values():
        if target not in target_names:
            target_names.append(target)
    target_to_idx = {name: i for i, name in enumerate(target_names)}

    raw_id_to_target_id = {}
    for idx, name in enumerate(raw_names):
        mapped = lowered_map.get(name.casefold())
        if mapped is not None:
            raw_id_to_target_id[idx] = target_to_idx[mapped]

    rng = random.Random(seed)
    stats = {"classes": target_names, "splits": {}}

    for split_key, split_dir in (("train", "train"), ("val", "valid"), ("test", "test")):
        src_images = raw_dir / split_dir / "images"
        src_labels = raw_dir / split_dir / "labels"
        if not src_images.is_dir():
            continue
        dst_images = out_dir / split_dir / "images"
        dst_labels = out_dir / split_dir / "labels"
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        positives = []
        negatives = []
        box_counts = Counter()

        for img_path in sorted(src_images.iterdir()):
            if not img_path.is_file():
                continue
            lbl_path = src_labels / f"{img_path.stem}.txt"
            kept_lines = []
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    raw_cid = int(parts[0])
                    if raw_cid in raw_id_to_target_id:
                        new_cid = raw_id_to_target_id[raw_cid]
                        kept_lines.append(" ".join([str(new_cid), *parts[1:]]))
                        box_counts[target_names[new_cid]] += 1
            if kept_lines:
                positives.append((img_path, "\n".join(kept_lines) + "\n"))
            else:
                negatives.append((img_path, ""))

        max_neg = int(round(len(positives) * negative_ratio)) if negative_ratio is not None else len(negatives)
        if len(negatives) > max_neg:
            negatives = rng.sample(negatives, max_neg)

        selected = positives + negatives
        for img_path, label_text in selected:
            shutil.copy2(img_path, dst_images / img_path.name)
            (dst_labels / f"{img_path.stem}.txt").write_text(label_text, encoding="utf-8")

        stats["splits"][split_key] = {
            "positive_images": len(positives),
            "negative_images": len(negatives),
            "total_images": len(selected),
            "boxes_per_class": {name: box_counts[name] for name in target_names},
        }

    out_yaml = {
        "path": str(out_dir.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(target_names),
        "names": target_names,
    }
    _dump_yaml(out_dir / "data.yaml", out_yaml)
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def train_ingredient_yolo(
    data_yaml,
    *,
    base_model="yolov8n.pt",
    epochs=20,
    imgsz=416,
    batch=16,
    device=None,
    project_dir=Path("runs/yolo"),
    run_name="ingredients",
    output_weights=Path("weights/ingredients.pt"),
):
    """Train a YOLOv8 ingredient detector and export the best checkpoint."""
    import torch
    from ultralytics import YOLO

    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"
    if base_model == "yolov8n.pt" and Path("weights/yolov8n.pt").is_file():
        base_model = "weights/yolov8n.pt"

    model = YOLO(base_model)
    model.train(
        data=str(Path(data_yaml).resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(Path(project_dir).resolve()),
        name=run_name,
        exist_ok=True,
        workers=0,
    )

    best_pt = Path(project_dir) / run_name / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(project_dir) / run_name / "weights" / "last.pt"
    output_weights = Path(output_weights)
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, output_weights)

    trained = YOLO(str(output_weights))
    metrics = {}
    for split in ("val", "test"):
        try:
            res = trained.val(data=str(Path(data_yaml).resolve()), split=split, imgsz=imgsz, device=device, plots=False)
            metrics[split] = {
                "precision": round(float(res.box.mp), 4),
                "recall": round(float(res.box.mr), 4),
                "mAP50": round(float(res.box.map50), 4),
                "mAP50_95": round(float(res.box.map), 4),
            }
        except Exception as exc:
            metrics[split] = {"error": str(exc)}
    return {"weights": str(output_weights), "device": device, "metrics": metrics}


def evaluate_yolo_on_clips(
    weights_path,
    root,
    *,
    ingredients=None,
    interval_seconds=0.5,
    conf=0.35,
    open_vocab_weights=None,
    open_vocab_conf=0.20,
    min_visual_hits=2,
):
    """Measure frame-derived video ingredient precision/recall on all annotated clips."""
    from ultralytics import YOLO

    detector = YOLO(str(weights_path)) if weights_path else None
    if ingredients:
        allowed = tuple(ingredients)
    elif detector is not None:
        allowed = tuple(detector.names.values())
    else:
        allowed = ("egg", "butter", "oil", "olive oil", "salt", "black pepper", "garlic", "water")

    open_vocab_detector = prompt_map = None
    if open_vocab_weights is not None:
        open_vocab_detector, prompt_map = load_open_vocab_detector(open_vocab_weights, allowed)

    entries = load_dataset_entries(root)
    per_clip = []
    matched_total = pred_total = ref_total = 0
    for entry in entries:
        reference = json.loads((root / entry["reference"]).read_text(encoding="utf-8-sig"))
        predicted = extract_evidence(
            root / entry["video"],
            interval_seconds,
            detector=detector,
            open_vocab_detector=open_vocab_detector,
            prompt_map=prompt_map,
            ingredients=allowed,
            yolo_conf=conf,
            open_vocab_conf=open_vocab_conf,
            min_visual_hits=min_visual_hits,
        )
        ev = evaluate(predicted, reference)
        ing = ev["ingredients"]
        matched_total += ing["matched"]
        pred_total += ing["predicted"]
        ref_total += ing["reference"]
        per_clip.append({
            "id": entry["id"],
            "split": entry["split"],
            "predicted_ingredients": sorted({
                e["label"] for e in predicted["events"] if e["kind"] == "ingredient"
            }),
            **ing,
        })
    return {
        "overall": {
            "matched": matched_total,
            "predicted": pred_total,
            "reference": ref_total,
            "precision": round(matched_total / pred_total, 4) if pred_total else None,
            "recall": round(matched_total / ref_total, 4) if ref_total else None,
        },
        "clips": per_clip,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Extract Roboflow zip and build focused YOLO subset")
    p_prep.add_argument("--zip", dest="zip_path", type=Path, default=Path("FOOD-INGREDIENTS dataset.v1i.yolov8.zip"))
    p_prep.add_argument("--raw-dir", type=Path, default=Path("data/ingredients_raw"))
    p_prep.add_argument("--out-dir", type=Path, default=Path("data/ingredients"))
    p_prep.add_argument("--negative-ratio", type=float, default=1.0)
    p_prep.add_argument("--force", action="store_true")

    p_train = sub.add_parser("train", help="Train YOLOv8 ingredient detector")
    p_train.add_argument("--data", type=Path, default=Path("data/ingredients/data.yaml"))
    p_train.add_argument("--model", default="yolov8n.pt")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--imgsz", type=int, default=416)
    p_train.add_argument("--batch", type=int, default=16)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--output", type=Path, default=Path("weights/ingredients.pt"))

    p_eval = sub.add_parser("eval-clips", help="Evaluate YOLO / YOLOWorld ingredient detection on annotated clips")
    p_eval.add_argument("--weights", type=Path, help="Local YOLO ingredient checkpoint")
    p_eval.add_argument("--open-vocab-weights", type=Path, help="Local YOLOWorld open-vocabulary checkpoint")
    p_eval.add_argument("--conf", type=float, default=0.35)
    p_eval.add_argument("--open-vocab-conf", type=float, default=0.20)
    p_eval.add_argument("--min-visual-hits", type=int, default=2)
    p_eval.add_argument("--ingredient", action="append", default=[])
    p_eval.add_argument("--interval-seconds", type=float, default=0.5)

    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    if args.command == "prepare":
        unpack_yolo_zip(args.zip_path, args.raw_dir, force=args.force)
        stats = build_filtered_dataset(
            args.raw_dir,
            args.out_dir,
            negative_ratio=args.negative_ratio,
            force=args.force,
        )
        print(json.dumps(stats, indent=2))
    elif args.command == "train":
        res = train_ingredient_yolo(
            args.data,
            base_model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            output_weights=args.output,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "eval-clips":
        if not args.weights and not args.open_vocab_weights:
            parser.error("eval-clips requires --weights or --open-vocab-weights")
        res = evaluate_yolo_on_clips(
            args.weights,
            root,
            ingredients=args.ingredient or None,
            interval_seconds=args.interval_seconds,
            conf=args.conf,
            open_vocab_weights=args.open_vocab_weights,
            open_vocab_conf=args.open_vocab_conf,
            min_visual_hits=args.min_visual_hits,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
