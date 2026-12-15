"""Benchmark visual frying detectors across annotated clips and splits."""

import argparse
import json
from pathlib import Path

from .evaluate import evaluate
from .extract import extract_evidence


_EARLIER_REFERENCES = {
    "fried_egg_nonstick": "Fried Egg Recipe Flipped in a Non-Stick Pan",
    "fried_eggs_timelapse": "Fried Eggs Timelapse",
    "nick_digiovanni_fried_egg": "How To Fry The Perfect Egg NickDiGiovanni",
    "the_perfect_fried_egg": "The Perfect Fried Egg",
}

_MODE_FLAGS = {
    "visual": {"visual_fry": True},
    "shot_cuts": {"visual_fry": True, "respect_shot_cuts": True},
    "temporal": {"temporal_fry": True},
    "window": {"window_fry": True},
}


def load_dataset_entries(root):
    """Load split manifest entries plus the four earlier annotated reference clips."""
    examples = root / "examples"
    manifest_path = examples / "fried_egg_video_split.json"
    entries = []
    for name, video_stem in _EARLIER_REFERENCES.items():
        entries.append({
            "id": name,
            "split": "earlier",
            "video": f"Short Videos/Eggs/{video_stem}.mp4",
            "reference": f"examples/{name}.json",
            "preview_spans_seconds": [],
            "notes": "",
        })
    for item in json.loads(manifest_path.read_text(encoding="utf-8-sig")):
        ref_path = Path(item["reference"])
        entries.append({
            "id": ref_path.stem,
            "split": item["split"],
            "video": item["video"],
            "reference": item["reference"],
            "preview_spans_seconds": item.get("preview_spans_seconds", []),
            "notes": item.get("notes", ""),
        })
    return entries


def _fry_spans(evidence):
    return [
        (event["start_seconds"], event["end_seconds"])
        for event in evidence["events"]
        if event["kind"] == "action" and event.get("action_id") == "fry"
    ]


def _interval_iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def _merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def frying_overlap_metrics(predicted, reference):
    """Compute reference-level frying IoU plus false-positive span and duration counts."""
    pred_spans = _fry_spans(predicted)
    ref_spans = _fry_spans(reference)
    best_ious = [
        max((_interval_iou(ref_span, pred_span) for pred_span in pred_spans), default=0.0)
        for ref_span in ref_spans
    ]
    merged_ref = _merge_intervals(ref_spans)
    fp_spans = sum(
        1 for pred_span in pred_spans
        if all(min(pred_span[1], ref_span[1]) <= max(pred_span[0], ref_span[0]) for ref_span in ref_spans)
    )
    fp_seconds = 0.0
    for pred_start, pred_end in pred_spans:
        overlap = sum(
            max(0.0, min(pred_end, ref_end) - max(pred_start, ref_start))
            for ref_start, ref_end in merged_ref
        )
        fp_seconds += max(0.0, (pred_end - pred_start) - overlap)
    return {
        "reference_spans": ref_spans,
        "predicted_spans": pred_spans,
        "best_ious": [round(score, 4) for score in best_ious],
        "mean_iou": round(sum(best_ious) / len(best_ious), 4) if best_ious else None,
        "false_positive_spans": fp_spans,
        "false_positive_seconds": round(fp_seconds, 3),
    }


def _aggregate_records(records):
    ious = [iou for record in records for iou in record["frying"]["best_ious"]]
    loc_matched = sum(record["evaluation"]["localized_ordered_steps"]["matched"] for record in records)
    loc_pred = sum(record["evaluation"]["localized_ordered_steps"]["predicted"] for record in records)
    loc_ref = sum(record["evaluation"]["localized_ordered_steps"]["reference"] for record in records)
    fp_spans = sum(record["frying"]["false_positive_spans"] for record in records)
    fp_seconds = sum(record["frying"]["false_positive_seconds"] for record in records)
    clips_with_fp = sum(1 for record in records if record["frying"]["false_positive_spans"] > 0)
    return {
        "clips": len(records),
        "mean_ref_fry_iou": round(sum(ious) / len(ious), 4) if ious else None,
        "localized_steps": {
            "matched": loc_matched,
            "predicted": loc_pred,
            "reference": loc_ref,
            "precision": round(loc_matched / loc_pred, 4) if loc_pred else None,
            "recall": round(loc_matched / loc_ref, 4) if loc_ref else None,
        },
        "false_positive_spans": fp_spans,
        "false_positive_seconds": round(fp_seconds, 2),
        "clips_with_fp_spans": clips_with_fp,
    }


def run_benchmark(root, *, modes=("visual", "temporal", "window"), splits=None, interval_seconds=0.5, save_runs_dir=None):
    """Evaluate selected frying detection modes across the annotated dataset splits."""
    entries = load_dataset_entries(root)
    if splits:
        allowed = set(splits)
        entries = [entry for entry in entries if entry["split"] in allowed]

    results = {}
    for mode in modes:
        flags = _MODE_FLAGS[mode]
        clip_records = []
        for entry in entries:
            video_path = root / entry["video"]
            ref_path = root / entry["reference"]
            reference = json.loads(ref_path.read_text(encoding="utf-8-sig"))
            predicted = extract_evidence(video_path, interval_seconds, **flags)
            if save_runs_dir is not None:
                out_path = save_runs_dir / mode / f"{entry['id']}.json"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(predicted, indent=2) + "\n", encoding="utf-8")
            clip_records.append({
                "id": entry["id"],
                "split": entry["split"],
                "frying": frying_overlap_metrics(predicted, reference),
                "evaluation": evaluate(predicted, reference),
            })

        by_split = {}
        for split_name in sorted({record["split"] for record in clip_records}):
            by_split[split_name] = _aggregate_records(
                [record for record in clip_records if record["split"] == split_name],
            )
        results[mode] = {
            "overall": _aggregate_records(clip_records),
            "by_split": by_split,
            "clips": clip_records,
        }
    return results


def _format_summary(results):
    lines = []
    for mode, data in results.items():
        lines.append(f"Mode: {mode}")
        for scope, stats in [("overall", data["overall"]), *data["by_split"].items()]:
            loc = stats["localized_steps"]
            lines.append(
                f"  {scope:11s} | clips={stats['clips']:2d} | mean_fry_iou={stats['mean_ref_fry_iou']} "
                f"| loc_match={loc['matched']}/{loc['reference']} (pred={loc['predicted']}) "
                f"| fp_spans={stats['false_positive_spans']} fp_sec={stats['false_positive_seconds']}"
            )
        for clip in data["clips"]:
            f = clip["frying"]
            lines.append(
                f"    [{clip['split']:11s}] {clip['id']:30s} | ref={f['reference_spans']} "
                f"| pred={f['predicted_spans']} | iou={f['best_ious']} | fp_s={f['false_positive_seconds']}"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", action="append", choices=sorted(_MODE_FLAGS),
        help="Detector mode(s) to evaluate (default: visual, temporal, window)",
    )
    parser.add_argument(
        "--split", action="append", choices=("development", "test", "challenge", "earlier"),
        help="Dataset split(s) to evaluate (default: all)",
    )
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--save-runs", type=Path, help="Optional directory for per-clip predicted JSONs")
    parser.add_argument("--output", type=Path, help="Optional path to write full JSON benchmark report")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of summary table")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    modes = tuple(args.mode) if args.mode else ("visual", "temporal", "window")
    results = run_benchmark(
        root, modes=modes, splits=args.split,
        interval_seconds=args.interval_seconds, save_runs_dir=args.save_runs,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(_format_summary(results))


if __name__ == "__main__":
    main()
