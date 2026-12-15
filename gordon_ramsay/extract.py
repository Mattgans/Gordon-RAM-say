"""Convert a short video to timestamped visual, caption, or speech evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .actions import ClipActionObserver, clip_action_spans, fuse_action_events
from .captions import caption_events
from .video import sampled_video
from .visual import (
    ShotDetector, WindowFrameObserver, frying_spans, looks_like_egg_in_pan,
    temporal_frame_evidence, temporal_frying_spans, window_frying_spans,
)


_INGREDIENT_PROMPTS = {
    "egg": ("fried egg", "egg yolk", "egg"),
    "butter": ("butter", "stick of butter", "melted butter"),
    "oil": ("cooking oil", "oil bottle", "olive oil"),
    "olive oil": ("olive oil", "olive oil bottle"),
    "garlic": ("garlic clove", "garlic"),
    "salt": ("salt shaker", "salt"),
    "black pepper": ("black pepper", "pepper mill"),
    "water": ("water", "pouring water"),
    "green onion": ("green onion", "scallion"),
}


def build_open_vocab_prompts(ingredients):
    """Expand canonical ingredient names into open-vocabulary prompts and a reverse map."""
    prompts = []
    prompt_to_canonical = {}
    for name in ingredients:
        key = name.casefold()
        candidates = _INGREDIENT_PROMPTS.get(key, (name,))
        for prompt in candidates:
            p_key = prompt.casefold()
            if p_key not in prompt_to_canonical:
                prompts.append(prompt)
                prompt_to_canonical[p_key] = name
    return prompts, prompt_to_canonical


def load_open_vocab_detector(weights_path, ingredients):
    """Load an Ultralytics YOLOWorld checkpoint configured for the given ingredients."""
    from ultralytics import YOLOWorld

    prompts, prompt_map = build_open_vocab_prompts(ingredients)
    detector = YOLOWorld(str(weights_path))
    detector.set_classes(prompts)
    return detector, prompt_map


def _has_audio_stream(path):
    try:
        import av
    except ImportError:
        return True
    try:
        with av.open(str(path)) as container:
            return bool(container.streams.audio)
    except (OSError, av.AVError):
        return True


def _event_key(event):
    return (
        event["kind"],
        event["label"].casefold(),
        event.get("ingredient"),
        event.get("source"),
    )


def _record_visual_guess(guess_stats, seen_guessed, source, label, score, timestamp):
    key = (source, label.casefold())
    entry = guess_stats.get(key)
    rounded = round(float(score), 4) if score is not None else None
    if entry is None:
        entry = {
            "label": label,
            "source": source,
            "frame_hits": 0,
            "confirmed_hits": 0,
            "max_confidence": rounded,
            "start_seconds": timestamp,
            "end_seconds": timestamp,
        }
        guess_stats[key] = entry
    else:
        entry["end_seconds"] = max(entry["end_seconds"], timestamp)
        if rounded is not None and (entry["max_confidence"] is None or rounded > entry["max_confidence"]):
            entry["max_confidence"] = rounded
    if key not in seen_guessed:
        seen_guessed.add(key)
        entry["frame_hits"] += 1
    return entry


def _finalize_ingredient_guesses(guess_stats, events):
    confirmed = {
        (event.get("source"), event["label"].casefold())
        for event in events
        if event["kind"] == "ingredient" and event.get("source") in ("yolo", "vlm")
    }
    guesses = []
    for key, item in guess_stats.items():
        if key in confirmed:
            status = "confirmed"
        elif item["confirmed_hits"] > 0:
            status = "below_min_hits"
        else:
            status = "low_confidence"
        guesses.append({**item, "status": status})
    rank = {"confirmed": 0, "below_min_hits": 1, "low_confidence": 2}
    guesses.sort(
        key=lambda item: (
            rank[item["status"]],
            -(item["max_confidence"] if item["max_confidence"] is not None else -1.0),
            -item["frame_hits"],
            item["label"].casefold(),
        )
    )
    return guesses


def _predict_frame_ingredients(
    detector, image, allowed_map, source, timestamp, conf, frame_hits,
    *, guess_conf=0.05, guess_stats=None,
):
    pred_conf = min(conf, guess_conf) if (conf is not None and guess_conf is not None) else conf
    if pred_conf is None:
        result = detector.predict(image, verbose=False)[0]
    else:
        try:
            result = detector.predict(image, conf=pred_conf, verbose=False)[0]
        except TypeError:
            result = detector.predict(image, verbose=False)[0]

    cls_ids = result.boxes.cls.tolist()
    conf_attr = getattr(result.boxes, "conf", None)
    confs = conf_attr.tolist() if conf_attr is not None else [None] * len(cls_ids)
    seen = set()
    seen_guessed = set()
    for class_id, score in zip(cls_ids, confs):
        raw_label = result.names[int(class_id)].casefold()
        canonical = allowed_map.get(raw_label)
        guess_label = canonical if canonical is not None else (raw_label if source == "yolo" else None)
        if guess_label is None:
            continue
        guess_entry = None
        if guess_stats is not None and (guess_conf is None or score is None or score >= guess_conf):
            guess_entry = _record_visual_guess(
                guess_stats, seen_guessed, source, guess_label, score, timestamp,
            )
        if canonical is None:
            continue
        if conf is not None and score is not None and score < conf:
            continue
        canon_key = canonical.casefold()
        if canon_key not in seen:
            seen.add(canon_key)
            frame_hits[(source, canon_key)] += 1
            if guess_entry is not None:
                guess_entry["confirmed_hits"] += 1
            yield {
                "kind": "ingredient",
                "label": canonical,
                "source": source,
                "start_seconds": timestamp,
                "end_seconds": timestamp,
            }


def extract_evidence(
    path, interval_seconds, *, reader=None, detector=None, open_vocab_detector=None,
    prompt_map=None, speech=None, visual_fry=False, respect_shot_cuts=False,
    temporal_fry=False, window_fry=False, ingredients=(),
    yolo_conf=None, open_vocab_conf=0.20, min_visual_hits=1, guess_conf=0.05,
    action_model=None, action_vocab=None,
    ocr_size=960,
):
    """Run configured adapters in a single pass over the sampled frames."""
    import cv2

    events = []
    frying_observations = []
    frying_candidates = []
    window_observations = []
    cuts = []
    shot_detector = ShotDetector() if visual_fry and respect_shot_cuts else None
    window_observer = WindowFrameObserver() if window_fry else None
    action_observer = ClipActionObserver(action_model) if action_model is not None else None
    latest_by_key = {}
    names = {name.casefold(): name for name in ingredients}
    if "egg" in names:
        names.setdefault("egg (food)", names["egg"])
    vlm_map = prompt_map if prompt_map is not None else names
    visual_hits = Counter()
    guess_stats = {}

    with sampled_video(path, interval_seconds) as (duration, frames):
        has_frame_work = (
            reader is not None
            or detector is not None
            or open_vocab_detector is not None
            or visual_fry
            or temporal_fry
            or window_fry
            or action_observer is not None
        )
        if not has_frame_work:
            frames = ()
        for timestamp, image in frames:
            observed = []
            if shot_detector is not None and shot_detector.observe(image):
                cuts.append(timestamp)
            if action_observer is not None:
                action_observer.observe(timestamp, image)
            if window_observer is not None:
                window_observations.append(window_observer.observe(timestamp, image))
            elif temporal_fry:
                clear, candidate = temporal_frame_evidence(image)
                if clear:
                    frying_observations.append(timestamp)
                if candidate:
                    frying_candidates.append(timestamp)
            elif visual_fry and looks_like_egg_in_pan(image):
                frying_observations.append(timestamp)
            if detector is not None:
                observed.extend(
                    _predict_frame_ingredients(
                        detector, image, names, "yolo", timestamp, yolo_conf, visual_hits,
                        guess_conf=guess_conf, guess_stats=guess_stats,
                    )
                )
            if open_vocab_detector is not None:
                observed.extend(
                    _predict_frame_ingredients(
                        open_vocab_detector, image, vlm_map, "vlm", timestamp, open_vocab_conf, visual_hits,
                        guess_conf=guess_conf, guess_stats=guess_stats,
                    )
                )
            if reader is not None:
                height, width = image.shape[:2]
                scale = min(1.0, ocr_size / max(height, width))
                resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                lines = reader.readtext(resized, detail=0)
                observed.extend(caption_events(lines, timestamp, ingredients))

            for event in observed:
                key = _event_key(event)
                previous = latest_by_key.get(key)
                if previous and timestamp - previous["end_seconds"] <= interval_seconds * 1.5:
                    previous["end_seconds"] = timestamp
                else:
                    events.append(event)
                    latest_by_key[key] = event

    if min_visual_hits > 1:
        events = [
            event for event in events
            if event["kind"] != "ingredient"
            or event.get("source") not in ("yolo", "vlm")
            or visual_hits[(event.get("source"), event["label"].casefold())] >= min_visual_hits
        ]

    if speech is not None and _has_audio_stream(path):
        segments, _ = speech.transcribe(str(path), language="en", beam_size=1)
        for segment in segments:
            start = min(max(segment.start, 0), duration)
            end = min(max(segment.end, start), duration)
            events.extend(caption_events([segment.text], start, ingredients, "asr", end))

    minimum_seconds = 4 if shot_detector is not None else 2
    if window_fry:
        events.extend(window_frying_spans(window_observations))
    elif temporal_fry:
        events.extend(temporal_frying_spans(frying_candidates, frying_observations))
    else:
        events.extend(frying_spans(frying_observations, cuts, minimum_seconds=minimum_seconds))
    if action_observer is not None:
        timestamps, embeddings = action_observer.finish()
        action_ids, class_embeddings = action_model.encode_prompts(actions=action_vocab)
        events.extend(clip_action_spans(timestamps, embeddings, action_ids, class_embeddings))
        events = fuse_action_events(events)
    events.sort(key=lambda event: (event["start_seconds"], event["end_seconds"]))
    result = {"duration_seconds": duration, "events": events}
    if detector is not None or open_vocab_detector is not None:
        result["ingredient_guesses"] = _finalize_ingredient_guesses(guess_stats, events)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ocr", action="store_true", help="Read English captions with EasyOCR")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR")
    parser.add_argument("--asr-model", help="Faster Whisper model name or local path")
    visual_mode = parser.add_mutually_exclusive_group()
    visual_mode.add_argument("--visual-fry", action="store_true", help="Find yolk-side-up frying spans")
    visual_mode.add_argument("--temporal-fry", action="store_true", help="Find frying spans with weaker color evidence near repeated clear detections")
    visual_mode.add_argument("--window-fry", action="store_true", help="Find frying spans with multi-second window stability and shot-cut gating")
    parser.add_argument(
        "--respect-shot-cuts", action="store_true",
        help="Split visual spans at shot cuts and require four seconds of persistence",
    )
    parser.add_argument("--weights", type=Path, help="Local YOLO ingredient checkpoint")
    parser.add_argument("--open-vocab-weights", type=Path, help="Local YOLOWorld open-vocabulary checkpoint")
    parser.add_argument("--yolo-conf", type=float, default=0.35, help="Confidence threshold for --weights")
    parser.add_argument("--open-vocab-conf", type=float, default=0.20, help="Confidence threshold for --open-vocab-weights")
    parser.add_argument("--guess-conf", type=float, default=0.05, help="Lower confidence floor recorded under ingredient_guesses")
    parser.add_argument("--min-visual-hits", type=int, default=2, help="Minimum frame hits required for visual ingredient detections")
    parser.add_argument("--ingredient", action="append", default=[], help="Canonical ingredient name")
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--clip-actions", type=Path, metavar="WEIGHTS", help="Segment cooking actions zero-shot with a local CLIP checkpoint (e.g. weights/clip/ViT-B-32.pt)")
    parser.add_argument("--action", action="append", help="Restrict --clip-actions to these action IDs (repeatable)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.clip_actions or args.ocr or args.weights or args.open_vocab_weights or args.asr_model or args.visual_fry or args.temporal_fry or args.window_fry):
        parser.error("Choose at least one of --clip-actions, --ocr, --weights, --open-vocab-weights, --asr-model, --visual-fry, --temporal-fry, or --window-fry")
    if args.gpu and not args.ocr:
        parser.error("--gpu requires --ocr")
    if args.respect_shot_cuts and not args.visual_fry:
        parser.error("--respect-shot-cuts requires --visual-fry")
    if args.weights and (not args.weights.is_file() or not args.ingredient):
        parser.error("YOLO requires an existing checkpoint and at least one --ingredient")
    if args.open_vocab_weights and (not args.open_vocab_weights.is_file() or not args.ingredient):
        parser.error("Open-vocabulary YOLO requires an existing checkpoint and at least one --ingredient")

    if args.clip_actions and not args.clip_actions.is_file():
        parser.error("--clip-actions requires an existing CLIP checkpoint")

    reader = detector = open_vocab_detector = prompt_map = speech = action_model = None
    try:
        if args.clip_actions:
            from .actions import ClipActionModel

            action_model = ClipActionModel.load(args.clip_actions)
        if args.ocr:
            import easyocr

            reader = easyocr.Reader(
                ["en"], gpu=args.gpu, model_storage_directory="weights/easyocr",
                user_network_directory="weights/easyocr/user_network", verbose=False,
            )
        if args.weights:
            from ultralytics import YOLO

            detector = YOLO(str(args.weights))
        if args.open_vocab_weights:
            open_vocab_detector, prompt_map = load_open_vocab_detector(args.open_vocab_weights, args.ingredient)
        if args.asr_model:
            from faster_whisper import WhisperModel

            speech = WhisperModel(
                args.asr_model, device="cpu", compute_type="int8",
                download_root="weights/whisper",
            )
        evidence = extract_evidence(
            args.video, args.interval_seconds, reader=reader, detector=detector,
            open_vocab_detector=open_vocab_detector, prompt_map=prompt_map,
            speech=speech, visual_fry=args.visual_fry,
            respect_shot_cuts=args.respect_shot_cuts, temporal_fry=args.temporal_fry,
            window_fry=args.window_fry, ingredients=args.ingredient,
            yolo_conf=args.yolo_conf, open_vocab_conf=args.open_vocab_conf,
            min_visual_hits=args.min_visual_hits, guess_conf=args.guess_conf,
            action_model=action_model, action_vocab=args.action,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Extraction failed: {error}\n")


if __name__ == "__main__":
    main()
