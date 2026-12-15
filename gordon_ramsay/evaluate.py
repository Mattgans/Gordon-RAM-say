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


def evaluate_recipe_quality(recipe, reference):
    """Score a generated or synthesized recipe for completeness, measurement preservation, and clarity."""
    reference_recipe = build_recipe(reference) if "events" in reference else reference

    ref_ingredients = {item["name"].casefold(): item for item in reference_recipe["ingredients"]}
    pred_ingredients = {item["name"].casefold(): item for item in recipe.get("ingredients", [])}
    ing_matched = len(set(ref_ingredients) & set(pred_ingredients))
    ing_recall = ing_matched / len(ref_ingredients) if ref_ingredients else None

    explicit_qty_refs = [item for item in ref_ingredients.values() if item.get("quantity") is not None]
    qty_matched = sum(
        1 for item in explicit_qty_refs
        if (pred_ingredients.get(item["name"].casefold(), {}).get("quantity") or "").strip().casefold()
        == item["quantity"].strip().casefold()
    )
    qty_preservation = qty_matched / len(explicit_qty_refs) if explicit_qty_refs else None

    ref_meas = [
        ev for ev in reference_recipe["text_evidence"] if ev["kind"] in ("cook_time", "temperature")
    ]
    pred_meas_set = _measurements({"text_evidence": recipe.get("text_evidence", [])})
    step_blob = " ".join(
        f"{step.get('instruction', '')} {step.get('action', '')}"
        for step in recipe.get("steps", [])
    ).casefold()
    meas_matched = 0
    for ev in ref_meas:
        kind = ev["kind"]
        text = ev["text"].casefold()
        val = duration_seconds(text) if kind == "cook_time" else None
        if (kind, ev.get("ingredient", "").casefold(), val or text) in pred_meas_set or text in step_blob:
            meas_matched += 1
    meas_preservation = meas_matched / len(ref_meas) if ref_meas else None

    pred_steps = recipe.get("steps", [])
    pred_actions = [_action_id(step) for step in pred_steps if "action" in step or "action_id" in step]
    ref_actions = _action_ids(reference_recipe)
    ordered = _ordered_matches(pred_actions, ref_actions)
    step_recall = ordered / len(ref_actions) if ref_actions else None

    starts = [step["start_seconds"] for step in pred_steps if "start_seconds" in step]
    chronological = all(starts[i] <= starts[i + 1] for i in range(len(starts) - 1))
    duplicate_steps = 0
    for i in range(1, len(pred_steps)):
        prev, curr = pred_steps[i - 1], pred_steps[i]
        if (
            _action_id(prev) == _action_id(curr)
            and "start_seconds" in curr
            and "end_seconds" in prev
            and curr["start_seconds"] <= prev["end_seconds"] + 1.5
        ):
            duplicate_steps += 1

    clear_steps = sum(
        1 for step in pred_steps
        if len((step.get("instruction") or step.get("action") or "").split()) >= 2
    )
    sentence_clarity = clear_steps / len(pred_steps) if pred_steps else None

    components = [v for v in (ing_recall, qty_preservation, meas_preservation, step_recall) if v is not None]
    completeness_score = round(sum(components) / len(components), 4) if components else None
    return {
        "completeness_score": completeness_score,
        "ingredient_recall": round(ing_recall, 4) if ing_recall is not None else None,
        "quantity_preservation": round(qty_preservation, 4) if qty_preservation is not None else None,
        "measurement_preservation": round(meas_preservation, 4) if meas_preservation is not None else None,
        "ordered_step_recall": round(step_recall, 4) if step_recall is not None else None,
        "clarity": {
            "step_count": len(pred_steps),
            "chronological": chronological,
            "duplicate_steps": duplicate_steps,
            "sentence_clarity": round(sentence_clarity, 4) if sentence_clarity is not None else None,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predicted", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--quality", action="store_true", help="Also report synthesized recipe completeness and clarity metrics")
    args = parser.parse_args()
    try:
        predicted = json.loads(args.predicted.read_text(encoding="utf-8-sig"))
        reference = json.loads(args.reference.read_text(encoding="utf-8-sig"))
        if "events" in predicted:
            scores = evaluate(predicted, reference)
            if args.quality:
                from .generate import synthesize_recipe

                synthesized = synthesize_recipe(predicted, title=args.predicted.stem.replace("_", " ").title())
                scores["recipe_quality"] = evaluate_recipe_quality(synthesized, reference)
        elif args.quality:
            scores = {"recipe_quality": evaluate_recipe_quality(predicted, reference)}
        else:
            scores = evaluate(predicted, reference)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
