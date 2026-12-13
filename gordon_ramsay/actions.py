"""Zero-shot cooking action segmentation with CLIP frame embeddings.

Each sampled frame is embedded with CLIP and compared against a small prompt
ensemble per cooking action. Frame probabilities are smoothed over time and
decoded with a Viterbi pass that penalizes label switches, so the output is a
short list of contiguous, timestamped ``action`` events (``source: "clip"``).

The vocabulary covers the action IDs used in ``examples/``: egg steps (crack,
fry, flip, baste, plate, ...) and multi-step recipe verbs (add, stir, mix,
blend, roll, cut, bake, ...). A ``background`` class absorbs title cards,
talking heads, and finished-dish beauty shots so they do not become steps.
"""

import argparse
import json
from math import isfinite
from pathlib import Path


BACKGROUND = "background"

# action_id -> (recipe instruction, CLIP prompts)
ACTION_PROMPTS = {
    BACKGROUND: (None, (
        "a title card with text",
        "a person talking to the camera",
        "a finished dish on a table",
        "a logo on a plain background",
        "a person eating food",
    )),
    "heat_pan": ("Heat the pan.", (
        "an empty frying pan heating on a stove",
        "an empty skillet on a burner",
    )),
    "heat_oil": ("Heat the oil in the pan.", (
        "oil heating in an empty frying pan",
        "pouring oil into a hot pan",
    )),
    "melt_butter": ("Melt the butter in the pan.", (
        "butter melting in a frying pan",
        "a pat of butter in a hot skillet",
    )),
    "crack": ("Crack the egg into the pan.", (
        "hands cracking an egg into a pan",
        "breaking an eggshell over a pan",
    )),
    "fry": ("Fry the egg.", (
        "a raw egg frying in a pan",
        "a sunny side up egg cooking in a skillet",
        "egg whites setting around a yolk in a pan",
    )),
    "flip": ("Flip the egg.", (
        "flipping an egg with a spatula",
        "a spatula turning over a fried egg in a pan",
    )),
    "baste": ("Baste the egg with the hot fat.", (
        "spooning hot butter over an egg in a pan",
        "basting an egg with a spoon",
    )),
    "plate": ("Transfer to a plate.", (
        "sliding a fried egg from a pan onto a plate",
        "a spatula lifting food onto a plate",
    )),
    "season": ("Season to taste.", (
        "sprinkling salt and pepper over food",
        "grinding black pepper onto food",
    )),
    "add": ("Add the ingredients.", (
        "pouring ingredients into a bowl",
        "adding ingredients into a blender jar",
        "measuring ingredients into a pot",
    )),
    "stir": ("Stir to combine.", (
        "stirring a mixture in a pot with a spoon",
        "stirring nuts in a saucepan",
    )),
    "mix": ("Mix until combined.", (
        "mixing a batter in a bowl",
        "a stand mixer mixing dough",
        "mixing ingredients in a bowl with a spatula",
    )),
    "blend": ("Blend until smooth.", (
        "a blender blending a creamy liquid",
        "a running blender full of liquid",
    )),
    "fold": ("Fold in gently.", (
        "folding ingredients together with a spatula",
    )),
    "saute": ("Saute until softened.", (
        "sauteing chopped onions in a skillet",
        "vegetables cooking in a frying pan",
    )),
    "spread": ("Spread into the dish.", (
        "spreading a dip into a baking dish",
        "spreading a mixture evenly with a spatula",
    )),
    "roll": ("Roll out the dough.", (
        "rolling out dough with a rolling pin",
    )),
    "cut": ("Cut into shapes.", (
        "cutting cookie dough with a cookie cutter",
        "cutting shapes out of rolled dough",
    )),
    "slice": ("Slice.", (
        "slicing meat with a knife on a cutting board",
        "a knife slicing food on a board",
    )),
    "place": ("Place on the baking sheet.", (
        "placing cookies on a baking sheet",
        "arranging food on a baking tray",
    )),
    "bake": ("Bake.", (
        "a tray of food inside an oven",
        "a baking dish in the oven",
        "taking a baked dish out of the oven",
    )),
    "roast": ("Roast.", (
        "roasting meat in an oven",
        "a roasted pork belly on a tray",
    )),
    "cook": ("Cook in the pan.", (
        "searing food in a hot pan",
        "cooking meat in a wok",
    )),
    "garnish": ("Garnish and serve.", (
        "garnishing a dish with chopped herbs",
        "sprinkling parsley on top of a dish",
    )),
    "assemble": ("Assemble.", (
        "assembling a sandwich",
        "putting toppings on a sandwich",
    )),
}


def available_actions():
    """Return the action IDs the segmenter can emit (excluding background)."""
    return [name for name in ACTION_PROMPTS if name != BACKGROUND]


class ClipActionModel:
    """Wrap a CLIP image/text encoder loaded from a local OpenAI checkpoint."""

    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, model, tokenize, device="cpu"):
        self.model = model
        self.tokenize = tokenize
        self.device = device

    @classmethod
    def load(cls, weights_path, device="cpu"):
        """Load ``weights/clip/ViT-B-32.pt`` with ``clip`` if installed, else ``open_clip``."""
        import torch

        weights_path = str(weights_path)
        try:
            import clip

            model, _ = clip.load(weights_path, device=device, jit=False)
            return cls(model.float().eval(), clip.tokenize, device)
        except ImportError:
            pass
        import open_clip

        archive = torch.jit.load(weights_path, map_location="cpu")
        state = {
            key: value.float() for key, value in archive.state_dict().items()
            if key not in ("input_resolution", "context_length", "vocab_size")
        }
        width = state["visual.conv1.weight"].shape[0]
        patch = state["visual.conv1.weight"].shape[-1]
        names = {(768, 32): "ViT-B-32-quickgelu", (768, 16): "ViT-B-16-quickgelu", (1024, 14): "ViT-L-14-quickgelu"}
        name = names.get((width, patch))
        if name is None:
            raise ValueError(f"Unsupported CLIP checkpoint layout: width={width}, patch={patch}")
        model = open_clip.create_model(name, pretrained=None)
        model.load_state_dict(state, strict=True)
        return cls(model.to(device).eval(), open_clip.tokenize, device)

    def _preprocess(self, images):
        import cv2
        import numpy as np
        import torch

        batch = []
        for image in images:
            height, width = image.shape[:2]
            scale = 224 / min(height, width)
            resized = cv2.resize(
                image, (max(224, round(width * scale)), max(224, round(height * scale))),
                interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
            )
            h, w = resized.shape[:2]
            top, left = (h - 224) // 2, (w - 224) // 2
            crop = cv2.cvtColor(resized[top:top + 224, left:left + 224], cv2.COLOR_BGR2RGB)
            batch.append(crop)
        array = np.stack(batch).astype(np.float32) / 255.0
        array = (array - np.array(self.MEAN, np.float32)) / np.array(self.STD, np.float32)
        return torch.from_numpy(array).permute(0, 3, 1, 2).to(self.device)

    def encode_images(self, images):
        """Return L2-normalized embeddings for a list of BGR frames."""
        import torch

        with torch.no_grad():
            features = self.model.encode_image(self._preprocess(images)).float()
        return (features / features.norm(dim=-1, keepdim=True)).cpu().numpy()

    def encode_prompts(self, prompts=ACTION_PROMPTS, actions=None):
        """Return (action_ids, class embedding matrix) from averaged prompt ensembles."""
        import torch

        ids = [BACKGROUND] + [a for a in prompts if a != BACKGROUND and (actions is None or a in actions)]
        rows = []
        with torch.no_grad():
            for action in ids:
                tokens = self.tokenize([f"a video frame of {p}" for p in prompts[action][1]]).to(self.device)
                features = self.model.encode_text(tokens).float()
                features = features / features.norm(dim=-1, keepdim=True)
                mean = features.mean(dim=0)
                rows.append(mean / mean.norm())
        return ids, torch.stack(rows).cpu().numpy()


class ClipActionObserver:
    """Collect frame embeddings in small batches during the shared frame pass."""

    def __init__(self, model, batch_size=16):
        self.model = model
        self.batch_size = batch_size
        self.timestamps = []
        self.embeddings = []
        self._pending = []

    def observe(self, timestamp, image):
        self.timestamps.append(timestamp)
        self._pending.append(image)
        if len(self._pending) >= self.batch_size:
            self._flush()

    def _flush(self):
        if self._pending:
            self.embeddings.extend(self.model.encode_images(self._pending))
            self._pending = []

    def finish(self):
        import numpy as np

        self._flush()
        return list(self.timestamps), np.asarray(self.embeddings, dtype=np.float32)


def frame_probabilities(embeddings, class_embeddings, logit_scale=100.0, center_weight=0.0):
    """Softmax over cosine similarities, per frame.

    ``center_weight`` subtracts that fraction of each class's mean logit over the
    clip, so actions that stand out from the clip's typical frame are favored
    over actions that merely match the overall scene (e.g. "fry" in every egg shot).
    """
    import numpy as np

    logits = logit_scale * embeddings @ class_embeddings.T
    if center_weight:
        logits = logits - center_weight * logits.mean(axis=0, keepdims=True)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def smooth_probabilities(probs, window):
    """Centered moving average over ``window`` frames (odd, >= 1)."""
    import numpy as np

    if window <= 1 or len(probs) == 0:
        return probs
    half = window // 2
    padded = np.pad(probs, ((half, half), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(probs.shape[1])], axis=1)


def viterbi_labels(probs, switch_penalty):
    """Decode the best label path under a constant label-switch cost (log space)."""
    import numpy as np

    log_probs = np.log(np.clip(probs, 1e-9, 1.0))
    frames, classes = log_probs.shape
    score = log_probs[0].copy()
    back = np.zeros((frames, classes), dtype=np.int64)
    for t in range(1, frames):
        best_prev = int(score.argmax())
        stay = score
        switch = score[best_prev] - switch_penalty
        use_switch = switch > stay
        back[t] = np.where(use_switch, best_prev, np.arange(classes))
        score = np.where(use_switch, switch, stay) + log_probs[t]
    path = [int(score.argmax())]
    for t in range(frames - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]


def clip_action_spans(
    timestamps, embeddings, action_ids, class_embeddings, *,
    smooth_seconds=2.0, switch_penalty=2.0, minimum_seconds=1.0,
    min_confidence=0.15, logit_scale=100.0, center_weight=0.5,
):
    """Convert per-frame CLIP embeddings to contiguous, confident action events."""
    if len(timestamps) == 0:
        return []
    if len(timestamps) != len(embeddings):
        raise ValueError("Expected one embedding per timestamp")
    probs = frame_probabilities(embeddings, class_embeddings, logit_scale, center_weight)
    return spans_from_probabilities(
        timestamps, probs, action_ids, smooth_seconds=smooth_seconds,
        switch_penalty=switch_penalty, minimum_seconds=minimum_seconds, min_confidence=min_confidence,
    )


def spans_from_probabilities(
    timestamps, probs, action_ids, *,
    smooth_seconds=2.0, switch_penalty=2.0, minimum_seconds=1.0, min_confidence=0.15,
):
    """Smooth per-frame class probabilities, Viterbi-decode, and emit action events."""
    if len(timestamps) == 0:
        return []
    if len(timestamps) != len(probs):
        raise ValueError("Expected one probability row per timestamp")
    interval = (timestamps[-1] - timestamps[0]) / max(1, len(timestamps) - 1) or 0.5
    window = max(1, int(round(smooth_seconds / interval)) | 1)
    probs = smooth_probabilities(probs, window)
    labels = viterbi_labels(probs, switch_penalty)

    events = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index < len(labels) and labels[index] == labels[start]:
            continue
        action = action_ids[labels[start]]
        span_start = timestamps[start]
        span_end = timestamps[index - 1] + interval if index < len(labels) else timestamps[-1]
        confidence = float(probs[start:index, labels[start]].mean())
        if (
            action != BACKGROUND
            and span_end - span_start >= minimum_seconds
            and confidence >= min_confidence
            and isfinite(confidence)
        ):
            events.append({
                "kind": "action",
                "label": ACTION_PROMPTS[action][0],
                "action_id": action,
                "source": "clip",
                "confidence": round(confidence, 4),
                "start_seconds": round(float(span_start), 3),
                "end_seconds": round(float(span_end), 3),
            })
        start = index
    return events


def fuse_action_events(events, *, gap_seconds=1.5, prefer="clip"):
    """Merge CLIP action spans with same-ID actions from other sources.

    * When a CLIP span and a localized span from a dedicated detector (e.g. the
      window egg-frying detector) share an ``action_id`` and overlap, only one
      is kept: the CLIP span by default (``prefer="clip"``, chosen on the
      development and earlier clips), or the dedicated one with
      ``prefer="dedicated"``.
    * A caption/speech action (``ocr``/``asr``) with the same ``action_id`` that
      falls within ``gap_seconds`` of a CLIP span is folded into that span: the
      span keeps CLIP timing and adopts the more specific spoken/written
      instruction, recorded under ``text_sources``.
    Non-action events pass through unchanged.
    """
    actions = [e for e in events if e["kind"] == "action"]
    others = [e for e in events if e["kind"] != "action"]
    clip_spans = [dict(e) for e in actions if e.get("source") == "clip"]
    rest = [e for e in actions if e.get("source") != "clip"]

    def near(a, b):
        return a["start_seconds"] - gap_seconds <= b["end_seconds"] and b["start_seconds"] <= a["end_seconds"] + gap_seconds

    def same(a, b):
        return a.get("action_id", a["label"]).casefold() == b.get("action_id", b["label"]).casefold()

    def localized(e):
        return e.get("source") not in ("ocr", "asr") and e["end_seconds"] > e["start_seconds"]

    if prefer == "clip":
        kept_clip = clip_spans
        rest = [e for e in rest if not (localized(e) and any(same(s, e) and near(s, e) for s in clip_spans))]
    else:
        kept_clip = [s for s in clip_spans if not any(localized(e) and same(s, e) and near(s, e) for e in rest)]

    kept_rest = []
    for event in rest:
        if event.get("source") in ("ocr", "asr"):
            host = next((s for s in kept_clip if same(s, event) and near(s, event)), None)
            if host is not None:
                host["label"] = event["label"]
                host.setdefault("text_sources", []).append(event["source"])
                continue
        kept_rest.append(event)

    fused = others + kept_rest + kept_clip
    fused.sort(key=lambda e: (e["start_seconds"], e["end_seconds"]))
    return fused


def main():
    from .video import sample_frames

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--clip-weights", type=Path, default=Path("weights/clip/ViT-B-32.pt"))
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--action", action="append", help="Restrict the vocabulary (repeatable)")
    parser.add_argument("--smooth-seconds", type=float, default=2.0)
    parser.add_argument("--switch-penalty", type=float, default=4.0)
    parser.add_argument("--min-confidence", type=float, default=0.25)
    args = parser.parse_args()
    try:
        model = ClipActionModel.load(args.clip_weights)
        observer = ClipActionObserver(model)
        for timestamp, image in sample_frames(args.video, args.interval_seconds):
            observer.observe(timestamp, image)
        timestamps, embeddings = observer.finish()
        ids, classes = model.encode_prompts(actions=args.action)
        events = clip_action_spans(
            timestamps, embeddings, ids, classes,
            smooth_seconds=args.smooth_seconds, switch_penalty=args.switch_penalty,
            min_confidence=args.min_confidence,
        )
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Action segmentation failed: {error}\n")
    print(json.dumps(events, indent=2))


if __name__ == "__main__":
    main()
