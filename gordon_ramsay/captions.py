"""Extract explicit measurements and instructions from timestamped captions."""

import re
from fractions import Fraction


_NUMBER = r"\d+(?:[./]\d+)?"
_QUANTITY = (
    r"(?:\d+\s+\d+/\d+|\d+/\d+|(?:\d+(?:\.\d+)?|\.\d+)"
    r"|one|two|three|four|five|six|seven|eight|nine|ten|half)"
)
_TIME_UNIT = r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|[smh])"
_TIME_AMOUNT = rf"(?:{_NUMBER}|(?:one|an?)(?=\s))"
_DURATION = re.compile(
    rf"\b(?:about\s+)?({_TIME_AMOUNT})\s*({_TIME_UNIT})"
    rf"(?:\s*(?:-|–|to)\s*({_TIME_AMOUNT})\s*({_TIME_UNIT}))?\b",
    re.IGNORECASE,
)
_TEMPERATURE = re.compile(r"\b\d{2,3}\s*(?:°\s*|degrees?\s+)[CF]\b", re.IGNORECASE)
_AMOUNT_UNIT = r"(?:cups?|tablespoons?|teaspoons?|tbsp|tsp|grams?|g|kg|ml|ounces?|oz)"
_COMMAND = re.compile(
    r"(?:(?:^|(?<=[.!?]))\s*(?:and\s+)?(?:then\s+)?"
    r"|\b(?:cue|time|ready|going|want)\s+to\s+)"
    r"(?P<instruction>(?P<verb>crack|fry|flip|chop|mix|pour|plate|add|bake|boil|"
    r"cook|cut|drain|heat|knead|roast|season|serve|simmer|stir|whisk)\s+[^.!?]+)",
    re.IGNORECASE,
)


def duration_seconds(text):
    """Normalize a numeric duration or range to seconds for scoring."""
    match = _DURATION.fullmatch(text.strip())
    if not match:
        return None
    try:
        start = _duration_amount(match[1], match[2])
        end = _duration_amount(match[3], match[4]) if match[3] else start
    except (ValueError, ZeroDivisionError):
        return None
    return min(start, end), max(start, end)


def _duration_amount(amount, unit):
    unit_seconds = {"s": 1, "m": 60, "h": 3600}
    number = 1 if amount.casefold() in {"a", "an", "one"} else Fraction(amount)
    return number * unit_seconds[unit[0].lower()]


def caption_events(lines, timestamp, ingredient_names, source="ocr", end_seconds=None):
    """Parse measurements and simple imperative actions from caption lines."""
    for line in lines:
        text = " ".join(line.split())
        end = timestamp if end_seconds is None else end_seconds
        span = {"source": source, "start_seconds": timestamp, "end_seconds": end}
        for pattern, kind in ((_DURATION, "cook_time"), (_TEMPERATURE, "temperature")):
            for match in pattern.finditer(text):
                yield {"kind": kind, "label": match.group().lower(), **span}

        for name in ingredient_names:
            mention = rf"\b{re.escape(name)}s?\b"
            if re.search(mention, text, re.IGNORECASE):
                yield {"kind": "ingredient", "label": name, **span}
            pattern = rf"(?<![\w./-])({_QUANTITY}(?:\s+{_AMOUNT_UNIT})?)(?:\s+of)?\s+{mention}"
            for match in re.finditer(pattern, text, re.IGNORECASE):
                yield {"kind": "quantity", "label": match[1].lower(), "ingredient": name, **span}

        for command in _COMMAND.finditer(text):
            yield {
                "kind": "action",
                "label": command["instruction"].strip(),
                "action_id": command["verb"].lower(),
                **span,
            }
