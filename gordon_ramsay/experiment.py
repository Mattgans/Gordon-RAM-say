"""Cache model outputs and score recipe extraction variants on the same clips."""

import argparse
import csv
import json
from pathlib import Path

from .extract import extract_evidence
from .evaluate import action_iou, evaluate
from .gallery import video_index
from .server import INGREDIENTS


ROOT = Path("runs/experiment")
WEIGHTS = "weights/yolov8n-oiv7.pt"


def collect(mode):
    options = {}
    if mode == "vision":
        from ultralytics import YOLO

        options.update(detector=YOLO(WEIGHTS), temporal_fry=True)
    elif mode == "speech":
        import av
        from faster_whisper import WhisperModel

        model = WhisperModel("base.en", device="cpu", compute_type="int8",
                             download_root="weights/whisper")
    elif mode == "ocr":
        import easyocr
        import torch

        torch.set_num_threads(2)
        options["reader"] = easyocr.Reader(
            ["en"], gpu=False, model_storage_directory="weights/easyocr",
            user_network_directory="weights/easyocr/user_network", verbose=False,
        )
    folder = ROOT / ("ocr480" if mode == "ocr" else mode)
    folder.mkdir(parents=True, exist_ok=True)
    for video in Path("Short Videos").glob("*/*.mp4"):
        path = folder / (video.stem + ".json")
        if mode == "speech":
            with av.open(str(video)) as container:
                options["speech"] = model if container.streams.audio else None
        data = extract_evidence(video, 2 if mode == "ocr" else 0.5,
                                ingredients=INGREDIENTS, ocr_size=480, **options)
        path.write_text(json.dumps(data), encoding="utf-8")
        print(video.stem.encode("ascii", "replace").decode(), flush=True)


def variants(vision, speech, ocr):
    raw = [event for event in vision if event["kind"] == "ingredient"]
    # The extractor merges adjacent observations of the same class.
    repeated = [event for event in raw if event["end_seconds"] > event["start_seconds"]]
    actions = [event for event in vision if event["kind"] == "action"]
    supported = [
        action for action in actions
        if any(event["label"] == "egg"
               and event["start_seconds"] <= action["end_seconds"]
               and event["end_seconds"] >= action["start_seconds"] for event in raw)
    ]
    return {
        "speech": speech, "ocr": ocr, "text": speech + ocr,
        "yolo": raw, "repeated": repeated, "temporal": repeated + actions,
        "gated": repeated + supported, "fusion": repeated + supported + speech + ocr,
        "raw_fusion": raw + actions + speech + ocr,
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def score():
    index = video_index(Path("examples"))
    for entry in read(Path("examples/pasta/manifest.json")):
        index[entry["reference"]] = entry
    pasta = read(Path("examples/pasta/ingredients.json"))
    results = {}
    frying_overlap = {"temporal": [], "gated": []}
    for filename, entry in index.items():
        reference = read(Path(filename))
        name = Path(filename).stem
        group = entry.get("split", "legacy")
        if name in pasta:
            group = "pasta"
            for ingredient in pasta[name]:
                reference["events"].append(dict(kind="ingredient", label=ingredient,
                                                start_seconds=0, end_seconds=0))
        cache = Path(entry["video"]).stem + ".json"
        inputs = [read(ROOT / mode / cache) for mode in ("vision", "speech", "ocr480")]
        predictions = variants(*(data["events"] for data in inputs))
        for event in reference["events"]:
            if event.get("action_id") == "fry":
                for method, overlaps in frying_overlap.items():
                    spans = (p for p in predictions[method] if p["kind"] == "action")
                    overlaps.append(max((action_iou(p, event) for p in spans), default=0))
        if group == "pasta":
            for method in ("frame", "smooth"):
                clip = read(ROOT / "clip" / f"{name}-{method}.json")
                predictions[method] = clip["events"]
                predictions[f"{method}_fusion"] = (
                    predictions["repeated"] + predictions["text"] + clip["events"]
                )
        results[name] = {"group": group, "scores": {}}
        for method, events in predictions.items():
            prediction = dict(duration_seconds=inputs[0]["duration_seconds"], events=events)
            results[name]["scores"][method] = evaluate(prediction, reference)
            if method.endswith("fusion"):
                (ROOT / f"{name}-{method}.json").write_text(json.dumps(prediction, indent=2))
    (ROOT / "scores.json").write_text(json.dumps(results, indent=2))
    with (ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "method", "metric", "matched", "predicted",
                         "reference", "precision", "recall", "f1"])
        for group in ("all", "legacy", "development", "test", "challenge", "pasta"):
            subset = [row["scores"] for row in results.values()
                      if group == "all" or row["group"] == group]
            for method in subset[0]:
                if not all(method in scores for scores in subset):
                    continue
                for metric in subset[0][method]:
                    rows = [scores[method][metric] for scores in subset]
                    hits = sum(row["matched"] for row in rows)
                    predicted = sum(row["predicted"] for row in rows)
                    total = sum(row["reference"] for row in rows)
                    writer.writerow([group, method, metric, hits, predicted, total,
                                     hits / predicted if predicted else None,
                                     hits / total if total else None,
                                     2 * hits / (predicted + total) if total else None])
    print(ROOT / "summary.csv")
    for method, overlaps in frying_overlap.items():
        if overlaps:
            print(method, len(overlaps), "frying spans, mean best IoU", sum(overlaps) / len(overlaps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["vision", "speech", "ocr", "score"])
    mode = parser.parse_args().mode
    if mode == "score":
        score()
    else:
        collect(mode)
