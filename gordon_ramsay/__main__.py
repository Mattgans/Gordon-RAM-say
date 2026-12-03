"""Run the recipe baseline from a timestamped evidence file."""

import argparse
import json
from pathlib import Path

from .recipe import build_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Path to a cooking evidence JSON file")
    args = parser.parse_args()
    try:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8-sig"))
        recipe = build_recipe(evidence)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Invalid evidence: {error}\n")
    print(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    main()
