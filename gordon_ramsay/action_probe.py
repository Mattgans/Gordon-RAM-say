"""Linear probe on cached CLIP frame embeddings, scored leave-one-clip-out.

The zero-shot segmenter (``actions.py``) scores each frame against averaged
text-prompt embeddings. This module fine-tunes that text classifier on the
annotated frames instead:

* every sampled frame gets the reference action whose span contains it
  (the shortest span wins where spans overlap, so a 1 s ``crack`` inside a
  long ``fry`` keeps its frames); uncovered frames are ``background``;
* the probe's weights start at the CLIP text embeddings and an L2 penalty
  pulls them back toward those embeddings, so with little data it stays close
  to zero-shot CLIP;
* classes with no training frames are frozen at their zero-shot weights
  (most recipe verbs occur in a single clip, so they would otherwise be
  learned only as negatives when that clip is held out);
* class weights ``frequency ** -balance`` stop ``fry`` and ``background``
  frames from drowning out brief hand actions.

For each clip the probe is trained on the other clips (optionally only those in
``--train-split``), decoded with the same smoothing + Viterbi decoder as the
zero-shot segmenter, and scored alone and fused with ``--base-runs`` evidence.
Embeddings come from the ``action_benchmark`` cache in ``runs/clip-cache/``.

Example::

    python -m gordon_ramsay.action_probe --base-runs runs/multimodal-vlm \\
        --output-dir runs/multimodal-probe --output runs/action-probe-summary.json
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .actions import BACKGROUND, ClipActionModel, frame_probabilities, fuse_action_events, spans_from_probabilities
from .action_benchmark import _embed_clip, _score_variant, per_action_recall, summarize
from .benchmark import load_dataset_entries
from .generate import render_markdown
from .recipe import build_recipe


IGNORE = -1

DEFAULT_PROBE = {"l2": 1.0, "balance": 0.5, "epochs": 100, "learning_rate": 0.0005, "logit_scale": 100.0}
DEFAULT_ZERO_SHOT_WEIGHT = 0.5
DEFAULT_DECODER = {"smooth_seconds": 1.0, "switch_penalty": 4.0, "minimum_seconds": 1.0, "min_confidence": 0.25}


def frame_labels(timestamps, reference, action_ids):
    """Label each timestamp with the index of the shortest reference action covering it.

    Uncovered frames are ``background``. Frames covered only by an action ID
    outside ``action_ids`` are ``IGNORE`` (left out of training).
    """
    index = {action: i for i, action in enumerate(action_ids)}
    spans = sorted(
        (
            (float(e["end_seconds"]) - float(e["start_seconds"]), float(e["start_seconds"]), float(e["end_seconds"]),
             str(e.get("action_id", e["label"])).casefold())
            for e in reference["events"] if e["kind"] == "action"
        ),
        key=lambda span: span[0],
    )
    labels = []
    for t in timestamps:
        covering = next((span for span in spans if span[1] <= t < span[2]), None)
        if covering is None:
            labels.append(index[BACKGROUND])
        else:
            labels.append(index.get(covering[3], IGNORE))
    return labels


def train_probe(
    embeddings, labels, text_weights, *,
    l2=1.0, balance=0.5, epochs=100, learning_rate=0.0005, logit_scale=100.0, freeze_unseen=True,
):
    """Fit ``W, b`` for ``softmax(logit_scale * x @ W.T + b)`` with Adam, anchored to ``text_weights``."""
    import numpy as np

    x = np.asarray(embeddings, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    keep = y != IGNORE
    x, y = x[keep], y[keep]
    anchor = np.asarray(text_weights, dtype=np.float64)
    classes = anchor.shape[0]
    weights, bias = anchor.copy(), np.zeros(classes)
    if len(y) == 0:
        return weights.astype(np.float32), bias.astype(np.float32)

    counts = np.bincount(y, minlength=classes).astype(np.float64)
    seen = counts > 0
    class_weight = np.zeros(classes)
    class_weight[seen] = counts[seen] ** -balance
    sample_weight = class_weight[y]
    sample_weight /= sample_weight.sum()
    onehot = np.eye(classes)[y]
    mask = seen[:, None].astype(np.float64) if freeze_unseen else np.ones((classes, 1))

    moments = [np.zeros_like(weights), np.zeros_like(weights), np.zeros_like(bias), np.zeros_like(bias)]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(1, epochs + 1):
        logits = logit_scale * x @ weights.T + bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        grad_logits = (probs - onehot) * sample_weight[:, None]
        grad_w = (logit_scale * grad_logits.T @ x + 2 * l2 * (weights - anchor)) * mask
        grad_b = grad_logits.sum(axis=0) * mask[:, 0]
        for param, grad, m, v in ((weights, grad_w, 0, 1), (bias, grad_b, 2, 3)):
            moments[m] = beta1 * moments[m] + (1 - beta1) * grad
            moments[v] = beta2 * moments[v] + (1 - beta2) * grad ** 2
            m_hat = moments[m] / (1 - beta1 ** step)
            v_hat = moments[v] / (1 - beta2 ** step)
            param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)
    return weights.astype(np.float32), bias.astype(np.float32)


def probe_probabilities(embeddings, weights, bias, logit_scale=100.0):
    """Per-frame class probabilities from a trained probe."""
    import numpy as np

    logits = logit_scale * np.asarray(embeddings, dtype=np.float64) @ np.asarray(weights, dtype=np.float64).T + bias
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def probe_spans(
    timestamps, embeddings, action_ids, weights, bias, *, logit_scale=100.0,
    text_weights=None, zero_shot_weight=0.0, center_weight=0.5, **decoder,
):
    """Decode probe probabilities into ``action`` events (``source: "clip"``, ``model: "probe"``).

    With ``zero_shot_weight > 0`` the per-frame probabilities are a convex blend
    of the probe and the zero-shot CLIP classifier (``text_weights``), so classes
    the probe never saw in training keep their zero-shot evidence.
    """
    probs = probe_probabilities(embeddings, weights, bias, logit_scale)
    if zero_shot_weight:
        zero_shot = frame_probabilities(embeddings, text_weights, logit_scale, center_weight)
        probs = (1 - zero_shot_weight) * probs + zero_shot_weight * zero_shot
    events = spans_from_probabilities(timestamps, probs, action_ids, **{**DEFAULT_DECODER, **decoder})
    for event in events:
        event["model"] = "probe"
    return events


def load_clips(root, model, *, interval_seconds=0.5, cache_dir=None, splits=None):
    """Load dataset entries with references and (cached) CLIP frame embeddings."""
    entries = load_dataset_entries(root)
    if splits:
        entries = [e for e in entries if e["split"] in set(splits)]
    clips = []
    for entry in entries:
        reference = json.loads((root / entry["reference"]).read_text(encoding="utf-8-sig"))
        cache = cache_dir / f"{entry['id']}.npz" if cache_dir else None
        timestamps, embeddings = _embed_clip(model, root / entry["video"], interval_seconds, cache)
        clips.append({**entry, "reference_json": reference, "timestamps": timestamps, "embeddings": embeddings})
    return clips


def temporal_features(embeddings, lag):
    """Append the signed CLIP change across a frame, clamping at clip edges."""
    import numpy as np

    if lag < 0:
        raise ValueError("Motion lag must be nonnegative")
    if not lag:
        return embeddings
    t = np.arange(len(embeddings))
    before = embeddings[np.maximum(t - lag, 0)]
    after = embeddings[np.minimum(t + lag, len(t) - 1)]
    return np.column_stack((embeddings, after - before))


def fit_clips(train, action_ids, text_weights, motion_lag, probe):
    import numpy as np

    if motion_lag:
        # Only the learned probe uses change. Preserve the original CLIP logits.
        text_weights = np.column_stack((text_weights, np.zeros_like(text_weights)))
    features = [temporal_features(c["embeddings"], motion_lag) for c in train]
    x = np.concatenate(features) if features else np.zeros((0, text_weights.shape[1]))
    y = [label for c in train for label in frame_labels(c["timestamps"], c["reference_json"], action_ids)]
    weights, bias = train_probe(x, y, text_weights, **probe)
    return weights, bias, text_weights


def run_probe_benchmark(
    clips, action_ids, text_weights, *, train_splits=None, base_runs=None, output_dir=None,
    probe=None, decoder=None, zero_shot_weight=None, motion_lag=0,
):
    """Leave-one-clip-out: train on every other clip (within ``train_splits``), score the held-out one."""
    probe = {**DEFAULT_PROBE, **(probe or {})}
    decoder = {**DEFAULT_DECODER, **(decoder or {})}
    zero_shot_weight = DEFAULT_ZERO_SHOT_WEIGHT if zero_shot_weight is None else zero_shot_weight

    records = []
    shared_fit = None
    for clip in clips:
        held_out = train_splits and clip["split"] not in train_splits
        if held_out and shared_fit is not None:
            weights, bias, anchor, trained_on = shared_fit
        else:
            train = [c for c in clips if c["id"] != clip["id"] and (not train_splits or c["split"] in train_splits)]
            weights, bias, anchor = fit_clips(train, action_ids, text_weights, motion_lag, probe)
            trained_on = len(train)
            if held_out:
                shared_fit = weights, bias, anchor, trained_on
        spans = probe_spans(
            clip["timestamps"], temporal_features(clip["embeddings"], motion_lag), action_ids, weights, bias,
            logit_scale=probe["logit_scale"], text_weights=anchor,
            zero_shot_weight=zero_shot_weight, **decoder,
        )
        reference = clip["reference_json"]
        title = clip["id"].replace("_", " ").title()
        record = {
            "id": clip["id"],
            "split": clip["split"],
            "trained_on": trained_on,
            "reference_steps": build_recipe(reference)["steps"],
            "probe_only": _score_variant({"duration_seconds": reference["duration_seconds"], "events": spans}, reference, title),
        }
        base_path = base_runs / f"{clip['id']}.json" if base_runs else None
        if base_path is not None and base_path.is_file():
            base = json.loads(base_path.read_text(encoding="utf-8-sig"))
            record["probe_fused"] = _score_variant({**base, "events": fuse_action_events(base["events"] + spans)}, reference, title)
        records.append(record)

        best = record.get("probe_fused") or record["probe_only"]
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            stem = clip["id"]
            (output_dir / f"{stem}.json").write_text(json.dumps(best["evidence"], indent=2) + "\n", encoding="utf-8")
            (output_dir / f"{stem}.recipe.json").write_text(json.dumps(best["recipe"], indent=2) + "\n", encoding="utf-8")
            (output_dir / f"{stem}.md").write_text(render_markdown(best["recipe"]), encoding="utf-8")
            evaluation = {**best["evaluation"], "frying": best["frying"], "recipe_quality": best["recipe_quality"]}
            (output_dir / f"{stem}.eval.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")

    variants = ["probe_only"] + (["probe_fused"] if any("probe_fused" in r for r in records) else [])
    by_split = defaultdict(list)
    for record in records:
        by_split[record["split"]].append(record)
        if train_splits and record["split"] not in train_splits:
            by_split["held_out"].append(record)
    return {
        "probe": probe,
        "motion_lag": motion_lag,
        "decoder": decoder,
        "zero_shot_weight": zero_shot_weight,
        "train_splits": sorted(train_splits) if train_splits else "all other clips",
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
                "trained_on": r["trained_on"],
                "reference": [s.get("action_id", s["action"]) for s in r["reference_steps"]],
                **{
                    v: {
                        "steps": [
                            [s.get("action_id", s["action"]), s["start_seconds"], s["end_seconds"], s.get("source")]
                            for s in build_recipe(r[v]["evidence"])["steps"]
                        ],
                        "actions": r[v]["evaluation"]["actions"],
                    }
                    for v in variants if v in r
                },
            }
            for r in records
        ],
    }


def load_text_weights(model, cache_path=None, actions=None):
    """Return (action_ids, text class embeddings), cached next to the frame embeddings."""
    import numpy as np

    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path)
        ids = [str(a) for a in cached["action_ids"]]
        if actions is None or set(ids[1:]) == set(actions):
            return ids, cached["weights"]
    if model is None:
        raise ValueError("No cached prompt embeddings; pass --clip-weights")
    ids, weights = model.encode_prompts(actions=actions)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, action_ids=np.asarray(ids), weights=weights)
    return ids, weights


class _LazyModel:
    """Load CLIP only if an embedding is missing from the cache."""

    def __init__(self, weights_path):
        self.weights_path = weights_path
        self._model = None

    def _get(self):
        if self._model is None:
            self._model = ClipActionModel.load(self.weights_path)
        return self._model

    def encode_images(self, images):
        return self._get().encode_images(images)

    def encode_prompts(self, *args, **kwargs):
        return self._get().encode_prompts(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video", type=Path, help="Print actions for a new video instead of benchmarking")
    parser.add_argument("--clip-weights", type=Path, default=Path("weights/clip/ViT-B-32.pt"))
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--motion-lag", type=int, default=0,
                        help="Append CLIP change across this many samples on either side (0 disables)")
    parser.add_argument("--cache-dir", type=Path, default=Path("runs/clip-cache"))
    parser.add_argument("--train-split", action="append", choices=("development", "test", "challenge", "earlier"),
                        help="Train only on these splits (default: every other clip)")
    parser.add_argument("--base-runs", type=Path, help="Folder of earlier evidence JSONs to fuse with (e.g. runs/multimodal-vlm)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/multimodal-probe"))
    parser.add_argument("--output", type=Path, default=Path("runs/action-probe-summary.json"))
    parser.add_argument("--l2", type=float, default=DEFAULT_PROBE["l2"])
    parser.add_argument("--balance", type=float, default=DEFAULT_PROBE["balance"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_PROBE["epochs"])
    parser.add_argument("--zero-shot-weight", type=float, default=DEFAULT_ZERO_SHOT_WEIGHT,
                        help="Blend weight of zero-shot CLIP probabilities (0 = probe only)")
    parser.add_argument("--smooth-seconds", type=float, default=DEFAULT_DECODER["smooth_seconds"])
    parser.add_argument("--switch-penalty", type=float, default=DEFAULT_DECODER["switch_penalty"])
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_DECODER["min_confidence"])
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    try:
        model = _LazyModel(args.clip_weights)
        action_ids, text_weights = load_text_weights(model, args.cache_dir / "_prompts.npz")
        probe = {"l2": args.l2, "balance": args.balance, "epochs": args.epochs}
        decoder = {"smooth_seconds": args.smooth_seconds, "switch_penalty": args.switch_penalty,
                   "min_confidence": args.min_confidence}
        splits = (args.train_split or ["development", "earlier"]) if args.video else None
        clips = load_clips(root, model, interval_seconds=args.interval_seconds, cache_dir=args.cache_dir, splits=splits)
        if args.video:
            weights, bias, anchor = fit_clips(clips, action_ids, text_weights, args.motion_lag, probe)
            times, features = _embed_clip(model, args.video, args.interval_seconds)
            if not times:
                raise ValueError("No video frames decoded")
            events = probe_spans(times, temporal_features(features, args.motion_lag), action_ids, weights, bias,
                                 text_weights=anchor, zero_shot_weight=args.zero_shot_weight, **decoder)
            print(json.dumps(events, indent=2))
            return
        summary = run_probe_benchmark(
            clips, action_ids, text_weights,
            train_splits=set(args.train_split) if args.train_split else None,
            motion_lag=args.motion_lag,
            base_runs=args.base_runs, output_dir=args.output_dir, zero_shot_weight=args.zero_shot_weight,
            probe=probe, decoder=decoder,
        )
    except (ImportError, KeyError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Action probe failed: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{'variant':12s} {'split':12s} {'act P':>6s} {'act R':>6s} {'ord R':>6s} {'loc P':>6s} {'loc R':>6s} {'compl':>6s}")
    for split, table in [("overall", summary["overall"]), *summary["splits"].items()]:
        for variant, s in table.items():
            row = [s["actions"]["precision"], s["actions"]["recall"], s["ordered_steps"]["recall"],
                   s["localized_ordered_steps"]["precision"], s["localized_ordered_steps"]["recall"], s["completeness"]]
            print(f"{variant:12s} {split:12s} " + " ".join(f"{x:6.3f}" if x is not None else "   n/a" for x in row))


if __name__ == "__main__":
    main()
