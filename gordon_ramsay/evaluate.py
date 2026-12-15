"""Score a predicted evidence JSON file against a reference for the same video."""

import argparse
from collections import Counter
import json
from operator import eq
from pathlib import Path

from .captions import duration_seconds
from .recipe import build_recipe


def _score(matches, predicted, reference):
    return {
        "matched": matches,
        "predicted": predicted,
        "reference": reference,
        "precision": matches / predicted if predicted else None,
        "recall": matches / reference if reference else None,
    }


def _ordered_matches(predicted, reference, matches=eq):
    """Count the longest ordered subsequence under the given matching rule."""
    previous = [0] * (len(reference) + 1)
    for predicted_action in predicted:
        current = [0]
        for index, reference_action in enumerate(reference):
            best = max(previous[index + 1], current[-1])
            if matches(predicted_action, reference_action):
                best = max(best, previous[index] + 1)
            current.append(best)
        previous = current
    return previous[-1]


def _ingredient_names(recipe):
    return {ingredient["name"].casefold() for ingredient in recipe["ingredients"]}


def _action_ids(recipe):
    return [_action_id(step) for step in recipe["steps"]]


def _action_id(step):
    return (step.get("action_id") or step["action"]).casefold()


def action_iou(predicted, reference):
    """Return temporal overlap for equal action IDs with nonempty spans."""
    if _action_id(predicted) != _action_id(reference):
        return 0.0
    start = max(predicted["start_seconds"], reference["start_seconds"])
    end = min(predicted["end_seconds"], reference["end_seconds"])
    intersection = max(0, end - start)
    union = (
        predicted["end_seconds"] - predicted["start_seconds"]
        + reference["end_seconds"] - reference["start_seconds"]
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def _localizes_action(predicted, reference):
    return action_iou(predicted, reference) >= 0.5


def _measurements(recipe):
    measurements = set()
    for event in recipe["text_evidence"]:
        kind = event["kind"]
        text = event["text"].casefold()
        value = duration_seconds(text) if kind == "cook_time" else None
        measurements.add((kind, event.get("ingredient", "").casefold(), value or text))
    return measurements


def evaluate(predicted, reference):
    predicted_recipe = build_recipe(predicted)
    reference_recipe = build_recipe(reference)
    predicted_ingredients = _ingredient_names(predicted_recipe)
    reference_ingredients = _ingredient_names(reference_recipe)
    predicted_actions = _action_ids(predicted_recipe)
    reference_actions = _action_ids(reference_recipe)
    predicted_measurements = _measurements(predicted_recipe)
    reference_measurements = _measurements(reference_recipe)
    action_matches = sum((Counter(predicted_actions) & Counter(reference_actions)).values())
    ordered_matches = _ordered_matches(predicted_actions, reference_actions)
    localized_predictions = [
        step for step in predicted_recipe["steps"]
        if step.get("source") not in {"ocr", "asr"} and step["end_seconds"] > step["start_seconds"]
    ]
    localized_references = [
        step for step in reference_recipe["steps"] if step["end_seconds"] > step["start_seconds"]
    ]
    localized_matches = _ordered_matches(localized_predictions, localized_references, _localizes_action)
    return {
        "ingredients": _score(
            len(predicted_ingredients & reference_ingredients),
            len(predicted_ingredients), len(reference_ingredients),
        ),
        "actions": _score(action_matches, len(predicted_actions), len(reference_actions)),
        "ordered_steps": _score(ordered_matches, len(predicted_actions), len(reference_actions)),
        "localized_ordered_steps": _score(
            localized_matches, len(localized_predictions), len(localized_references),
        ),
        "measurements": _score(
            len(predicted_measurements & reference_measurements),
            len(predicted_measurements), len(reference_measurements),
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predicted", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    try:
        predicted = json.loads(args.predicted.read_text(encoding="utf-8-sig"))
        reference = json.loads(args.reference.read_text(encoding="utf-8-sig"))
        scores = evaluate(predicted, reference)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
