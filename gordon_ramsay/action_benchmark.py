"""Benchmark zero-shot CLIP action segmentation across the annotated clips.

For every clip listed by ``benchmark.load_dataset_entries`` this module:

1. embeds frames sampled every ``--interval-seconds`` with CLIP (cached as
   ``.npz`` under ``--cache-dir`` so prompt/decoder changes rerun in seconds),
2. decodes timestamped action spans (``actions.clip_action_spans``),
3. scores CLIP alone against the reference, and, when ``--base-runs`` holds an
   earlier evidence JSON for the clip (e.g. ``runs/multimodal-vlm``), scores the
   base evidence and the base evidence fused with the CLIP spans,
4. writes the fused evidence, recipe, Markdown, and evaluation per clip into
   ``--output-dir`` (picked up by ``python -m gordon_ramsay.gallery``), and a
   split-level summary to ``--output``.

Example::

    python -m gordon_ramsay.action_benchmark --base-runs runs/multimodal-vlm \\
        --output-dir runs/multimodal-clip --output runs/action-benchmark-summary.json
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .actions import ClipActionModel, ClipActionObserver, clip_action_spans, fuse_action_events
from .benchmark import frying_overlap_metrics, load_dataset_entries
from .evaluate import evaluate, evaluate_recipe_quality
from .generate import render_markdown, synthesize_recipe
from .recipe import build_recipe
from .video import sampled_video


_METRICS = ("ingredients", "actions", "ordered_steps", "localized_ordered_steps", "measurements")


def _embed_clip(model, video, interval_seconds, cache_path=None):
    import numpy as np

    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path)
        if abs(float(cached["interval"]) - interval_seconds) < 1e-9:
            return [float(t) for t in cached["timestamps"]], cached["embeddings"]
    observer = ClipActionObserver(model)
    with sampled_video(video, interval_seconds) as (_, frames):
        for timestamp, image in frames:
            observer.observe(timestamp, image)
    timestamps, embeddings = observer.finish()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, timestamps=np.asarray(timestamps), embeddings=embeddings, interval=interval_seconds)
    return timestamps, embeddings


def _f1(score):
    p, r = score.get("precision"), score.get("recall")
    if p is None or r is None:
        return None
    return round(2 * p * r / (p + r), 4) if p + r else 0.0


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def summarize(records, variant):
    """Average per-clip precision/recall/F1 and recipe completeness for one variant."""
    out = {"clips": len(records)}
    for metric in _METRICS:
        scores = [r[variant]["evaluation"][metric] for r in records if r.get(variant)]
        out[metric] = {
            "precision": _mean([s["precision"] for s in scores]),
            "recall": _mean([s["recall"] for s in scores]),
            "f1": _mean([_f1(s) for s in scores]),
        }
    out["completeness"] = _mean([
        r[variant]["recipe_quality"]["completeness_score"] for r in records if r.get(variant)
    ])
    return out


def per_action_recall(records, variant="clip_only"):
    """Occurrence-level recall per reference action ID (counts, not ordered)."""
    hits, totals = Counter(), Counter()
    for record in records:
        ref_ids = Counter(step.get("action_id", step["action"]).casefold() for step in record["reference_steps"])
        pred_ids = Counter(
            step.get("action_id", step["action"]).casefold()
            for step in build_recipe(record[variant]["evidence"])["steps"]
        )
        for action, count in ref_ids.items():
            totals[action] += count
            hits[action] += min(count, pred_ids[action])
    return {a: {"matched": hits[a], "reference": totals[a], "recall": round(hits[a] / totals[a], 4)} for a in sorted(totals)}


def _score_variant(evidence, reference, title):
    recipe = synthesize_recipe(evidence, title=title)
    return {
        "evidence": evidence,
        "evaluation": evaluate(evidence, reference),
        "frying": frying_overlap_metrics(evidence, reference),
        "recipe": recipe,
        "recipe_quality": evaluate_recipe_quality(recipe, reference),
    }


def run_action_benchmark(
    root, model, *, interval_seconds=0.5, splits=None, base_runs=None, cache_dir=None,
    output_dir=None, actions=None, decoder=None,
):
    entries = load_dataset_entries(root)
    if splits:
        entries = [e for e in entries if e["split"] in set(splits)]
    action_ids, class_embeddings = model.encode_prompts(actions=actions)
    decoder = decoder or {}

    records = []
    for entry in entries:
        reference = json.loads((root / entry["reference"]).read_text(encoding="utf-8-sig"))
        title = entry["id"].replace("_", " ").title()
        cache = cache_dir / f"{entry['id']}.npz" if cache_dir else None
        timestamps, embeddings = _embed_clip(model, root / entry["video"], interval_seconds, cache)
        spans = clip_action_spans(timestamps, embeddings, action_ids, class_embeddings, **decoder)

        record = {
            "id": entry["id"],
            "split": entry["split"],
            "reference_steps": build_recipe(reference)["steps"],
            "clip_only": _score_variant(
                {"duration_seconds": reference["duration_seconds"], "events": spans}, reference, title,
            ),
        }
        base_path = base_runs / f"{entry['id']}.json" if base_runs else None
        if base_path is not None and base_path.is_file():
            base = json.loads(base_path.read_text(encoding="utf-8-sig"))
            record["base"] = _score_variant(base, reference, title)
            fused = {**base, "events": fuse_action_events(base["events"] + spans)}
            record["fused"] = _score_variant(fused, reference, title)
        records.append(record)

        best = record.get("fused") or record["clip_only"]
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = entry["id"]
            (output_dir / f"{stem}.json").write_text(json.dumps(best["evidence"], indent=2) + "\n", encoding="utf-8")
            (output_dir / f"{stem}.recipe.json").write_text(json.dumps(best["recipe"], indent=2) + "\n", encoding="utf-8")
            (output_dir / f"{stem}.md").write_text(render_markdown(best["recipe"]), encoding="utf-8")
            evaluation = {**best["evaluation"], "frying": best["frying"], "recipe_quality": best["recipe_quality"]}
            (output_dir / f"{stem}.eval.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")

    variants = ["clip_only"] + [v for v in ("base", "fused") if any(v in r for r in records)]
    by_split = defaultdict(list)
    for record in records:
        by_split[record["split"]].append(record)
    summary = {
        "interval_seconds": interval_seconds,
        "decoder": decoder,
        "base_runs": str(base_runs) if base_runs else None,
        "overall": {v: summarize([r for r in records if v in r], v) for v in variants},
        "splits": {
            split: {v: summarize([r for r in group if v in r], v) for v in variants}
            for split, group in sorted(by_split.items())
        },
        "per_action_recall": {v: per_action_recall([r for r in records if v in r], v) for v in variants},
        "clips": [
            {
                "id": r["id"],
                "split": r["split"],
                "reference": [s.get("action_id", s["action"]) for s in r["reference_steps"]],
                **{
                    v: {
                        "steps": [
                            [s.get("action_id", s["action"]), s["start_seconds"], s["end_seconds"], s.get("source")]
                            for s in build_recipe(r[v]["evidence"])["steps"]
                        ],
                        "actions": r[v]["evaluation"]["actions"],
                        "localized_ordered_steps": r[v]["evaluation"]["localized_ordered_steps"],
                    }
                    for v in variants if v in r
                },
            }
            for r in records
        ],
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip-weights", type=Path, default=Path("weights/clip/ViT-B-32.pt"))
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--split", action="append", choices=("development", "test", "challenge", "earlier"))
    parser.add_argument("--base-runs", type=Path, help="Folder of earlier evidence JSONs to fuse with (e.g. runs/multimodal-vlm)")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/clip-cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/multimodal-clip"))
    parser.add_argument("--output", type=Path, default=Path("runs/action-benchmark-summary.json"))
    parser.add_argument("--action", action="append", help="Restrict the action vocabulary")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    try:
        model = ClipActionModel.load(args.clip_weights)
        summary = run_action_benchmark(
            root, model, interval_seconds=args.interval_seconds, splits=args.split,
            base_runs=args.base_runs, cache_dir=args.cache_dir, output_dir=args.output_dir,
            actions=args.action,
        )
    except (ImportError, KeyError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Action benchmark failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{'variant':10s} {'split':12s} {'act P':>6s} {'act R':>6s} {'ord R':>6s} {'loc P':>6s} {'loc R':>6s} {'compl':>6s}")
    for split, table in [("overall", summary["overall"]), *summary["splits"].items()]:
        for variant, s in table.items():
            row = [s["actions"]["precision"], s["actions"]["recall"], s["ordered_steps"]["recall"],
                   s["localized_ordered_steps"]["precision"], s["localized_ordered_steps"]["recall"], s["completeness"]]
            print(f"{variant:10s} {split:12s} " + " ".join(f"{x:6.3f}" if x is not None else "   n/a" for x in row))


if __name__ == "__main__":
    main()
