"""Video-disjoint ablations for detecting active frying in cooking shorts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .experiment import ROOT, read
from .evaluate import action_iou, evaluate
from .gallery import video_index
from .video import sampled_video
from .visual import _frying_event, frying_spans, temporal_frame_evidence, temporal_frying_spans


OUTPUT = ROOT / "localization"
PROMPTS = [
    "a sunny side up egg frying in a pan on a stove",
    "a close up of eggs cooking on a hot griddle",
    "a finished fried egg served on a plate",
    "someone cracking a raw egg into a bowl",
    "an empty frying pan with oil or butter",
    "pasta and vegetables cooking in a saucepan",
    "a person showing food to the camera",
]


def dataset():
    index = video_index(Path("examples"))
    for item in read(Path("examples/pasta/manifest.json")):
        index[item["reference"]] = dict(item, split="pasta")
    return index


def load_encoder(prompts=PROMPTS):
    import clip
    import torch

    torch.set_num_threads(3)
    model, preprocess = clip.load("ViT-B/32", device="cpu", download_root="weights/clip")
    with torch.inference_mode():
        text = model.encode_text(clip.tokenize(prompts))
        text /= text.norm(dim=1, keepdim=True)
    return model, preprocess, text


def encode_video(video, encoder):
    import cv2
    import torch
    from PIL import Image

    model, preprocess, text = encoder
    with torch.inference_mode():
        previous = None
        times, images, cues = [], [], []
        batches = []
        with sampled_video(video, 0.5) as (duration, frames):
            for time, frame in frames:
                times.append(time)
                images.append(preprocess(Image.fromarray(frame[:, :, ::-1])))
                if len(images) == 8:
                    batches.append(model.encode_image(torch.stack(images)))
                    images.clear()
                gray = cv2.cvtColor(cv2.resize(frame, (96, 128)), cv2.COLOR_BGR2GRAY)
                clear, weak = temporal_frame_evidence(frame)
                change = residual = 0.0
                if previous is not None:
                    change = cv2.absdiff(gray, previous).mean() / 255
                    flow = cv2.calcOpticalFlowFarneback(
                        previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    flow -= np.median(flow, axis=(0, 1))
                    residual = np.median(np.linalg.norm(flow, axis=2))
                cues.append([clear, weak, change, residual])
                previous = gray
        if images:
            batches.append(model.encode_image(torch.stack(images)))
        features = torch.cat(batches)
        features /= features.norm(dim=1, keepdim=True)
        return dict(times=np.array(times), cues=np.array(cues), duration=duration,
                    similarities=(features @ text.T).numpy(), embeddings=features.numpy())


def extract():
    encoder = load_encoder()
    for ref, item in dataset().items():
        data = encode_video(item["video"], encoder)
        name = Path(ref).stem
        np.savez_compressed(OUTPUT / f"{name}.npz", **data)
        print(name, len(data["times"]), flush=True)


def fit(features, labels):
    """Class-balanced ridge regression with training-only standardization."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-6] = 1
    x = (features - mean) / scale
    weights = np.where(labels, 0.5 / labels.sum(), 0.5 / (~labels).sum())
    center = weights @ x
    x -= center
    gram = (x.T * weights) @ x
    beta = np.linalg.solve(gram + 0.1 * np.eye(len(mean)), x.T @ (weights * (2 * labels - 1)))
    return beta / scale, -(mean / scale + center) @ beta


def decode(scores, changes, penalty=0.6):
    """Maximize signed frame support minus a change-dependent switch cost."""
    values = np.zeros(2)
    parents = []
    for score, change in zip(scores, changes, strict=True):
        cost = penalty * max(0, 1 - change / (55 / 255))
        paths = values[:, None] - np.array([[0, cost], [cost, 0]])
        parents.append(paths.argmax(axis=0))
        values = paths.max(axis=0) + [-score, score]
    state = values.argmax()
    labels = np.zeros(len(scores), dtype=bool)
    for i in reversed(range(len(scores))):
        labels[i] = state
        state = parents[i][state]
    return labels


def spans(times, duration, labels):
    edges = np.flatnonzero(np.diff(np.r_[False, labels, False]))
    boundaries = np.r_[times, duration]
    return [_frying_event(float(boundaries[a]), float(boundaries[b]))
            for a, b in edges.reshape(-1, 2)]


def mask(times, events):
    result = np.zeros(len(times), dtype=bool)
    for event in events:
        result |= (times >= event["start_seconds"]) & (times < event["end_seconds"])
    return result


def predictions(data, training):
    times, cues = data["times"], data["cues"]
    clear = times[cues[:, 0] > 0].tolist()
    weak = times[cues[:, 1] > 0].tolist()
    yield "color", list(frying_spans(clear))
    yield "temporal", list(temporal_frying_spans(weak, clear))
    similarities = data["similarities"]
    yield "zero_shot", spans(times, data["duration"], similarities.argmax(axis=1) < 2)
    y = np.concatenate([row["truth"] for row in training])
    x = np.vstack([row["features"] for row in training])
    for method, width in (("semantic", 7), ("color_semantic", 9), ("motion", 11)):
        slope, bias = fit(x[:, :width], y)
        scores = data["features"][:, :width] @ slope + bias
        yield method, spans(times, data["duration"], scores > 0)
    yield "fixed_cost", spans(times, data["duration"], decode(scores, np.zeros(len(times))))
    yield "adaptive", spans(times, data["duration"], decode(scores, cues[:, 2]))


def load_clips():
    clips = {}
    for ref, item in dataset().items():
        name = Path(ref).stem
        with np.load(OUTPUT / f"{name}.npz") as cache:
            times = cache["times"]
            annotation = read(Path(ref))
            events = [e for e in annotation["events"] if e.get("action_id") == "fry"]
            clips[name] = dict(times=times, cues=cache["cues"], similarities=cache["similarities"],
                               reference_duration=annotation["duration_seconds"],
                               duration=float(cache["duration"]), reference=events,
                               split=item.get("split", "legacy"), truth=mask(times, events),
                               features=np.column_stack((cache["similarities"], cache["cues"])))
    return clips


def deployment_fit():
    training = [row for row in load_clips().values() if row["split"] != "test"]
    return fit(np.vstack([row["features"] for row in training]),
               np.concatenate([row["truth"] for row in training]))


def infer(data, coefficients):
    slope, bias = coefficients
    scores = np.column_stack((data["similarities"], data["cues"])) @ slope + bias
    return spans(data["times"], data["duration"], decode(scores, np.zeros(len(scores))))


def transfer():
    encoder = load_encoder()
    coefficients = deployment_fit()
    results = {}
    for item in read(Path("runs/transfer/manifest.json")):
        data = encode_video(item["video"], encoder)
        ref = read(Path(item["reference"]))
        ref["events"] = [e for e in ref["events"] if e.get("action_id") == "fry"]
        events = infer(data, coefficients)
        scores = evaluate(dict(duration_seconds=data["duration"], events=events), ref)
        name = Path(item["reference"]).stem
        results[name] = dict(frames=len(data["times"]), events=events,
                             reference=ref["events"], scores=scores["localized_ordered_steps"])
        print(name, results[name]["scores"], flush=True)
    (OUTPUT / "transfer.json").write_text(json.dumps(results, indent=2))


def benchmark():
    clips = load_clips()
    rows = []
    timelines = {}
    for name, data in clips.items():
        training = [row for key, row in clips.items() if key != name and row["split"] != "test"]
        times, truth = data["times"], data["truth"]
        ref = dict(duration_seconds=data["reference_duration"], events=data["reference"])
        timelines[name] = {"reference": data["reference"]}
        for method, events in predictions(data, training):
            timelines[name][method] = events
            pred = mask(times, events)
            scores = evaluate(dict(duration_seconds=data["duration"], events=events), ref)
            overlaps = [max((action_iou(p, r) for p in events), default=0) for r in data["reference"]]
            rows.append(dict(video=name, split=data["split"], method=method,
                             train_frames=sum(len(row["times"]) for row in training),
                             frames=len(times), tp=int((truth & pred).sum()),
                             fp=int((~truth & pred).sum()), fn=int((truth & ~pred).sum()),
                             matches=scores["localized_ordered_steps"]["matched"],
                             predicted=len(events), actual=len(overlaps), iou_sum=sum(overlaps)))
    (OUTPUT / "timelines.json").write_text(json.dumps(timelines, indent=2))
    with (OUTPUT / "clips.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for group in ("all", "test"):
        for method in dict.fromkeys(row["method"] for row in rows):
            subset = [r for r in rows if r["method"] == method and group in ("all", r["split"])]
            totals = {key: sum(r[key] for r in subset) for key in
                      ("tp", "fp", "fn", "matches", "predicted", "actual", "iou_sum", "frames")}
            f1 = 2 * totals["tp"] / (2 * totals["tp"] + totals["fp"] + totals["fn"])
            print(group, method, totals["frames"], round(f1, 3),
                  round(totals["iou_sum"] / totals["actual"], 3),
                  totals["matches"], totals["predicted"], totals["actual"],
                  sum(r["fp"] > 0 for r in subset if not r["actual"]))
    paired_bootstrap(rows)


def paired_bootstrap(rows):
    """Resample entire videos together across methods, keeping fitted predictions fixed."""
    rng = np.random.default_rng(543)
    names = list(dict.fromkeys(row["video"] for row in rows))
    draws = rng.integers(len(names), size=(10000, len(names)))
    estimates = {}
    for method in ("temporal", "motion", "fixed_cost", "adaptive"):
        counts = {r["video"]: [r["tp"], r["fp"], r["fn"]] for r in rows if r["method"] == method}
        tp, fp, fn = np.array([counts[name] for name in names])[draws].sum(axis=1).T
        estimates[method] = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    for method in ("fixed_cost", "adaptive"):
        for baseline in ("temporal", "motion"):
            delta = estimates[method] - estimates[baseline]
            print(method, "minus", baseline, "frame F1 percentile interval", np.percentile(delta, [2.5, 97.5]))


def recipe_comparison():
    """Swap only the frying spans in the previously computed multimodal baseline."""
    timelines = read(OUTPUT / "timelines.json")
    for method in ("temporal", "fixed_cost", "adaptive"):
        matched = predicted = total = 0
        for filename in dataset():
            name = Path(filename).stem
            evidence = read(ROOT / f"{name}-raw_fusion.json")
            evidence["events"] = [event for event in evidence["events"]
                                  if event.get("source") != "visual"] + timelines[name][method]
            scores = evaluate(evidence, read(Path(filename)))["ordered_steps"]
            matched += scores["matched"]
            predicted += scores["predicted"]
            total += scores["reference"]
            if method == "fixed_cost":
                (OUTPUT / f"{name}-recipe-evidence.json").write_text(json.dumps(evidence, indent=2))
        print(method, "ordered recipe steps", matched, predicted, total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract", "score", "recipes", "transfer"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mode = parser.parse_args().mode
    if mode == "extract":
        extract()
    elif mode == "transfer":
        transfer()
    elif mode == "recipes":
        recipe_comparison()
    else:
        benchmark()
