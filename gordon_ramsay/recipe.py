"""Validate perception output and assemble a deterministic recipe baseline."""

from math import isfinite


def _seconds(value, field):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite, nonnegative number")
    return value


def _label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


def build_recipe(evidence):
    """Accept one video's ingredient, action, and explicit text evidence."""
    duration = _seconds(evidence["duration_seconds"], "duration_seconds")
    if not 0 < duration < 60:
        raise ValueError("Expected a cooking clip shorter than 60 seconds")

    events = []
    for event in evidence["events"]:
        start = _seconds(event["start_seconds"], "start_seconds")
        end = _seconds(event["end_seconds"], "end_seconds")
        if not start <= end <= duration:
            raise ValueError("Event must lie within the clip")
        events.append((start, end, event))

    ingredients = {}
    steps = []
    measurements = {}
    text_evidence = []
    for start, end, event in sorted(events, key=lambda item: item[:2]):
        kind = event["kind"]
        label = _label(event["label"], "label")
        span = {"start_seconds": start, "end_seconds": end}
        if kind == "ingredient":
            ingredients.setdefault(label.casefold(), label)
        elif kind == "action":
            step = {"action": label, **span}
            if "action_id" in event:
                step["action_id"] = _label(event["action_id"], "action_id")
            if "source" in event:
                step["source"] = _label(event["source"], "source")
            steps.append(step)
        elif kind in ("quantity", "temperature", "cook_time"):
            source = event["source"]
            if source not in ("ocr", "asr"):
                raise ValueError("Explicit measurements must come from OCR or ASR")
            explicit = {"kind": kind, "text": label, "source": source, **span}
            if kind == "quantity":
                ingredient = _label(event["ingredient"], "ingredient")
                key = ingredient.casefold()
                ingredients.setdefault(key, ingredient)
                measurements.setdefault(key, {}).setdefault(label.casefold(), label)
                explicit["ingredient"] = ingredient
            text_evidence.append(explicit)
        else:
            raise ValueError(f"Unknown event kind {kind!r}")

    recipe_ingredients = []
    for key, ingredient in ingredients.items():
        quantities = list(measurements.get(key, {}).values())
        recipe_ingredients.append({
            "name": ingredient,
            "quantity": quantities[0] if len(quantities) == 1 else None,
        })

    return {
        "ingredients": recipe_ingredients,
        "steps": steps,
        "text_evidence": text_evidence,
    }
