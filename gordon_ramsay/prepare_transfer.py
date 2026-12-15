"""Recover the five transfer clips from the team's pinned Git revision."""

import json
from pathlib import Path
import subprocess


def source(path):
    return subprocess.check_output(["git", "show", f"f4de49f:{path}"])


def main():
    root = Path("runs/transfer")
    root.mkdir(parents=True, exist_ok=True)
    entries = json.loads(source("examples/fried_egg_video_split.json"))
    names = {"candied_pecans", "almond_creme", "pork_belly_sandwich", "baked_crab_dip", "sugar_cookies"}
    selected = [e for e in entries if Path(e["reference"]).stem in names]
    if len(selected) != len(names):
        raise ValueError("Incomplete transfer manifest")
    for entry in selected:
        for key in ("reference", "video"):
            target = root / Path(entry[key]).name
            content = source(entry[key])
            if target.exists() and target.read_bytes() != content:
                raise FileExistsError(f"Local file differs from the pinned version: {target}")
            if not target.exists():
                target.write_bytes(content)
            entry[key] = target.as_posix()
    (root / "manifest.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
