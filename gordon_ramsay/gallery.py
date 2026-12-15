"""Build a self-contained recipe browser from the example evidence files."""

import json
from pathlib import Path
from urllib.parse import quote

from .recipe import build_recipe


def video_index(examples):
    manifest = examples / "fried_egg_video_split.json"
    videos = {
        entry["reference"]: entry
        for entry in json.loads(manifest.read_text(encoding="utf-8-sig"))
    }
    for name, video in {
        "fried_egg_nonstick": "Fried Egg Recipe Flipped in a Non-Stick Pan",
        "fried_eggs_timelapse": "Fried Eggs Timelapse",
        "nick_digiovanni_fried_egg": "How To Fry The Perfect Egg NickDiGiovanni",
        "the_perfect_fried_egg": "The Perfect Fried Egg",
    }.items():
        videos[f"examples/{name}.json"] = {"video": f"Short Videos/Eggs/{video}.mp4"}

    return videos


def main():
    root = Path(__file__).resolve().parents[1]
    examples = root / "examples"
    manifest = examples / "fried_egg_video_split.json"
    videos = video_index(examples)
    recipes = []
    for path in sorted(examples.glob("*.json")):
        if path == manifest:
            continue
        evidence = json.loads(path.read_text(encoding="utf-8-sig"))
        entry = videos.get(path.relative_to(root).as_posix(), {})
        video = entry.get("video")
        recipes.append({
            "id": path.stem,
            "title": path.stem.replace("_", " ").title(),
            "duration": evidence["duration_seconds"],
            "video": "../" + quote(video) if video and (root / video).is_file() else None,
            "notes": entry.get("notes"),
            **build_recipe(evidence),
        })

    template = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    data = json.dumps(recipes).replace("<", "\\u003c")
    output = root / "runs" / "recipe-gallery.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("/* RECIPE_DATA */ []", data), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
