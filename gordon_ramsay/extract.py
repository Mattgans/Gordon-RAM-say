"""Convert a short video to timestamped visual, caption, or speech evidence."""

import argparse
import json
from pathlib import Path

from .captions import caption_events
from .video import sampled_video
from .visual import frying_spans, looks_like_egg_in_pan


def _event_key(event):
    return (
        event["kind"],
        event["label"].casefold(),
        event.get("ingredient"),
        event.get("source"),
    )


def extract_evidence(
    path, interval_seconds, *, reader=None, detector=None, speech=None, visual_fry=False, ingredients=(),
):
    """Run configured adapters in a single pass over the sampled frames."""
    import cv2

    events = []
    frying_observations = []
    latest_by_key = {}
    names = {name.casefold(): name for name in ingredients}
    with sampled_video(path, interval_seconds) as (duration, frames):
        if reader is None and detector is None and not visual_fry:
            frames = ()
        for timestamp, image in frames:
            observed = []
            if visual_fry and looks_like_egg_in_pan(image):
                frying_observations.append(timestamp)
            if detector is not None:
                result = detector.predict(image, verbose=False)[0]
                for class_id in result.boxes.cls.tolist():
                    label = result.names[int(class_id)].casefold()
                    if label in names:
                        observed.append({
                            "kind": "ingredient",
                            "label": names[label],
                            "source": "yolo",
                            "start_seconds": timestamp,
                            "end_seconds": timestamp,
                        })
            if reader is not None:
                height, width = image.shape[:2]
                scale = min(1.0, 960 / max(height, width))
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
    if speech is not None:
        segments, _ = speech.transcribe(str(path), language="en", beam_size=1)
        for segment in segments:
            start = min(max(segment.start, 0), duration)
            end = min(max(segment.end, start), duration)
            events.extend(caption_events([segment.text], start, ingredients, "asr", end))

    events.extend(frying_spans(frying_observations))
    events.sort(key=lambda event: (event["start_seconds"], event["end_seconds"]))
    return {"duration_seconds": duration, "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--ocr", action="store_true", help="Read English captions with EasyOCR")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR")
    parser.add_argument("--asr-model", help="Faster Whisper model name or local path")
    parser.add_argument("--visual-fry", action="store_true", help="Find yolk-side-up frying spans")
    parser.add_argument("--weights", type=Path, help="Local YOLO ingredient checkpoint")
    parser.add_argument("--ingredient", action="append", default=[], help="Canonical ingredient name")
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.ocr or args.weights or args.asr_model or args.visual_fry):
        parser.error("Choose at least one of --ocr, --weights, --asr-model, or --visual-fry")
    if args.gpu and not args.ocr:
        parser.error("--gpu requires --ocr")
    if args.weights and (not args.weights.is_file() or not args.ingredient):
        parser.error("YOLO requires an existing checkpoint and at least one --ingredient")

    reader = detector = speech = None
    try:
        if args.ocr:
            import easyocr

            reader = easyocr.Reader(
                ["en"], gpu=args.gpu, model_storage_directory="weights/easyocr",
                user_network_directory="weights/easyocr/user_network", verbose=False,
            )
        if args.weights:
            from ultralytics import YOLO

            detector = YOLO(str(args.weights))
        if args.asr_model:
            from faster_whisper import WhisperModel

            speech = WhisperModel(
                args.asr_model, device="cpu", compute_type="int8",
                download_root="weights/whisper",
            )
        evidence = extract_evidence(
            args.video, args.interval_seconds, reader=reader, detector=detector,
            speech=speech, visual_fry=args.visual_fry, ingredients=args.ingredient,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Extraction failed: {error}\n")


if __name__ == "__main__":
    main()
