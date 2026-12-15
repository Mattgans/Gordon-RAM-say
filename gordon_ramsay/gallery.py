"""Build a self-contained recipe browser from reference examples and model runs."""

import json
from pathlib import Path
from urllib.parse import quote

from .benchmark import frying_overlap_metrics, load_dataset_entries
from .evaluate import evaluate
from .generate import render_markdown, synthesize_recipe
from .recipe import build_recipe


def video_index(examples):
    manifest = examples / "fried_egg_video_split.json"
    videos = {
        entry["reference"]: entry
        for entry in json.loads(manifest.read_text(encoding="utf-8-sig"))
        if entry["video"].startswith("Short Videos/Eggs/")
    }
    for name, video in {
        "fried_egg_nonstick": "Fried Egg Recipe Flipped in a Non-Stick Pan",
        "fried_eggs_timelapse": "Fried Eggs Timelapse",
        "nick_digiovanni_fried_egg": "How To Fry The Perfect Egg NickDiGiovanni",
        "the_perfect_fried_egg": "The Perfect Fried Egg",
    }.items():
        videos[f"examples/{name}.json"] = {"video": f"Short Videos/Eggs/{video}.mp4"}

    return videos


_PREFERRED_RUN_GROUPS = (
    "multimodal-vlm",
    "multimodal-yolo",
    "multimodal",
    "pipeline",
    "benchmark/window",
)


def _video_url(root, video):
    if video and (root / video).is_file():
        return "../" + quote(video)
    return None


def _run_group(runs_dir, path):
    rel_parent = path.relative_to(runs_dir).parent.as_posix()
    return "root" if rel_parent == "." else rel_parent


def _run_sort_key(run):
    group = run["group"]
    try:
        rank = _PREFERRED_RUN_GROUPS.index(group)
    except ValueError:
        rank = len(_PREFERRED_RUN_GROUPS)
    return (rank, group, run["clip_id"], run["path"])


def _has_ingredient_detector(evidence):
    if "ingredient_guesses" in evidence:
        return True
    return any(
        event.get("kind") in ("ingredient", "quantity")
        or event.get("source") in ("ocr", "asr", "yolo", "vlm")
        for event in evidence.get("events", [])
    )


def _match_reference(stem, duration, references_by_id):
    if stem in references_by_id:
        return references_by_id[stem]
    duration_matches = [
        item for item in references_by_id.values()
        if item[2].get("video") and abs(item[0]["duration_seconds"] - duration) < 0.005
    ]
    return duration_matches[0] if len(duration_matches) == 1 else None


def _load_benchmark_summary(runs_dir):
    summary_path = runs_dir / "benchmark-summary.json"
    if not summary_path.is_file():
        return None
    try:
        raw = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(raw, dict):
        return None
    summary = {}
    for mode, data in raw.items():
        if isinstance(data, dict) and "overall" in data and "by_split" in data:
            summary[mode] = {"overall": data["overall"], "by_split": data["by_split"]}
    return summary or None


def build_gallery_data(root):
    """Collect reference recipes from examples/ and valid extracted runs from runs/."""
    examples = root / "examples"
    manifest = examples / "fried_egg_video_split.json"
    entries = {entry["id"]: entry for entry in load_dataset_entries(root)}

    references = []
    references_by_id = {}
    for path in sorted(examples.glob("*.json")):
        if path == manifest:
            continue
        evidence = json.loads(path.read_text(encoding="utf-8-sig"))
        title = path.stem.replace("_", " ").title()
        recipe = synthesize_recipe(evidence, title=title)
        entry = entries.get(path.stem, {})
        record = {
            "id": path.stem,
            "kind": "reference",
            "group": entry.get("split", "example"),
            "path": path.relative_to(root).as_posix(),
            "title": title,
            "duration": evidence["duration_seconds"],
            "video": _video_url(root, entry.get("video")),
            "notes": entry.get("notes") or None,
            "markdown": render_markdown(recipe),
            "raw_evidence": evidence,
            "ingredients": recipe["ingredients"],
            "ingredient_guesses": recipe.get("ingredient_guesses", []),
            "steps": recipe["steps"],
            "text_evidence": recipe["text_evidence"],
        }
        references.append(record)
        references_by_id[path.stem] = (evidence, recipe, entry)

    runs = []
    runs_dir = root / "runs"
    benchmark_summary = _load_benchmark_summary(runs_dir) if runs_dir.is_dir() else None
    if runs_dir.is_dir():
        for path in sorted(runs_dir.rglob("*.json")):
            try:
                evidence = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(evidence, dict) or "duration_seconds" not in evidence or "events" not in evidence:
                    continue
                build_recipe(evidence)
                title = path.stem.replace("_", " ").replace("-", " ").title()
                recipe = synthesize_recipe(evidence, title=title)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                continue

            group = _run_group(runs_dir, path)
            match = _match_reference(path.stem, evidence["duration_seconds"], references_by_id)
            video = None
            evaluation = None
            reference_steps = None
            if match is not None:
                ref_evidence, ref_recipe, entry = match
                video = _video_url(root, entry.get("video"))
                evaluation = {
                    **evaluate(evidence, ref_evidence),
                    "frying": frying_overlap_metrics(evidence, ref_evidence),
                }
                reference_steps = ref_recipe["steps"]

            runs.append({
                "id": f"{group}/{path.stem}",
                "clip_id": path.stem,
                "kind": "run",
                "group": group,
                "path": path.relative_to(root).as_posix(),
                "title": title,
                "duration": evidence["duration_seconds"],
                "video": video,
                "notes": None,
                "evaluation": evaluation,
                "reference_steps": reference_steps,
                "markdown": render_markdown(recipe),
                "raw_evidence": evidence,
                "ingredients": recipe["ingredients"],
                "ingredient_guesses": recipe.get("ingredient_guesses", []),
                "has_ingredient_detector": _has_ingredient_detector(evidence),
                "steps": recipe["steps"],
                "text_evidence": recipe["text_evidence"],
            })

    runs.sort(key=_run_sort_key)
    return {"references": references, "runs": runs, "benchmark_summary": benchmark_summary}


def write_gallery(root):
    """Build and write runs/recipe-gallery.html from current references and runs."""
    payload = build_gallery_data(root)
    template = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    data = json.dumps(payload).replace("<", "\\u003c")
    output = root / "runs" / "recipe-gallery.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("/* RECIPE_DATA */ {}", data), encoding="utf-8")
    return output


def main():
    root = Path(__file__).resolve().parents[1]
    print(write_gallery(root))


if __name__ == "__main__":
    main()
