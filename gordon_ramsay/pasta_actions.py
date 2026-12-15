"""Compare single-frame and temporally smoothed CLIP scores on pasta clips."""

import json
from pathlib import Path

from .evaluate import evaluate
from .video import sampled_video


PROMPTS = {
    "background": "a finished pasta dish or a person presenting food",
    "chop_vegetables": "chopping vegetables on a cutting board",
    "add_pasta": "pouring pasta into a pan or pot",
    "add_tomatoes": "adding tomatoes to a frying pan",
    "add_dairy": "pouring milk or cream into a pan",
    "add_cheese": "sprinkling shredded cheese into a pan",
    "season": "sprinkling seasoning over food",
    "brown_meat": "stirring ground meat in a pot",
    "knead_dough": "kneading dough by hand",
    "cut_pasta": "cutting fresh pasta into strips",
    "drain_pasta": "draining pasta in a strainer",
    "cook_sauce": "cooking tomato sauce in a pan",
    "whisk_sauce": "whisking a white sauce in a pan",
    "combine_pasta_sauce": "mixing pasta with sauce in a pan",
    "boil_pasta": "pasta boiling in water",
}


def decode(scores, duration, smooth):
    labels = list(PROMPTS)
    events = []
    previous = None
    for i, row in enumerate(scores):
        if smooth:
            row = scores[max(0, i - 1):i + 2].mean(axis=0)
        action = labels[row.argmax()]
        end = min(duration, (i + 1) / 2)
        if action != "background":
            if action == previous:
                events[-1]["end_seconds"] = end
            else:
                events.append(dict(kind="action", action_id=action, label=PROMPTS[action],
                                   source="clip", start_seconds=i / 2, end_seconds=end))
        previous = action
    return events


def main():
    import clip
    import torch
    from PIL import Image

    torch.set_num_threads(2)
    output = Path("runs/experiment/clip")
    output.mkdir(parents=True, exist_ok=True)
    model, preprocess = clip.load("ViT-B/32", device="cpu", download_root="weights/clip")
    references = Path("examples/pasta/manifest.json")
    with torch.inference_mode():
        text = model.encode_text(clip.tokenize(list(PROMPTS.values())))
        text /= text.norm(dim=1, keepdim=True)
        for item in json.loads(references.read_text(encoding="utf-8")):
            path = Path(item["reference"])
            reference = json.loads(path.read_text())
            with sampled_video(item["video"], 0.5) as (duration, frames):
                images = [preprocess(Image.fromarray(frame[:, :, ::-1])) for _, frame in frames]
            features = torch.cat([model.encode_image(batch) for batch in torch.stack(images).split(8)])
            features /= features.norm(dim=1, keepdim=True)
            scores = (features @ text.T).numpy()
            for smooth in (False, True):
                method = "smooth" if smooth else "frame"
                prediction = dict(duration_seconds=duration, events=decode(scores, duration, smooth))
                target = output / f"{path.stem}-{method}.json"
                target.write_text(json.dumps(prediction, indent=2))
                metrics = evaluate(prediction, reference)
                print(path.stem, method, len(prediction["events"]),
                      *(metrics[key]["matched"] for key in
                        ("actions", "ordered_steps", "localized_ordered_steps")), flush=True)


if __name__ == "__main__":
    main()
