"""Synthesize readable, measurement-grounded recipes and compare model-backed outputs."""

import argparse
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from .captions import duration_seconds
from .recipe import build_recipe


def _title_from_path(path):
    return path.stem.replace("_", " ").replace("-", " ").title()


def _step_midpoint(step):
    return 0.5 * (step["start_seconds"] + step["end_seconds"])


def _step_label_score(step):
    source = step.get("source")
    label = step["action"]
    # Prefer rich manual/OCR/ASR instructions over generic visual fallback phrases.
    specificity = len(label.split())
    source_bonus = 0 if source in ("visual", "clip") else 2
    return (source_bonus, specificity)


def _consolidate_steps(raw_steps, merge_gap_seconds=1.5):
    merged = []
    for step in raw_steps:
        action_id = step.get("action_id", step["action"]).casefold()
        sources = [step["source"]] if "source" in step else []
        candidate = {**step, "sources": sources}
        if merged:
            prev = merged[-1]
            prev_id = prev.get("action_id", prev["action"]).casefold()
            if prev_id == action_id and step["start_seconds"] <= prev["end_seconds"] + merge_gap_seconds:
                prev["end_seconds"] = max(prev["end_seconds"], step["end_seconds"])
                if _step_label_score(step) > _step_label_score(prev):
                    prev["action"] = step["action"]
                for src in sources:
                    if src not in prev["sources"]:
                        prev["sources"].append(src)
                continue
        merged.append(candidate)
    return merged


def _attach_measurements(steps, text_evidence):
    enriched = [{**step, "cook_times": [], "temperatures": []} for step in steps]
    unassigned = []
    for item in text_evidence:
        kind = item["kind"]
        if kind not in ("cook_time", "temperature"):
            continue
        field = "cook_times" if kind == "cook_time" else "temperatures"
        m_start, m_end = item["start_seconds"], item["end_seconds"]
        m_mid = 0.5 * (m_start + m_end)

        overlapping = [
            step for step in enriched
            if step["start_seconds"] - 1.5 <= m_end and m_start <= step["end_seconds"] + 1.5
        ]
        target = None
        if overlapping:
            target = min(overlapping, key=lambda s: abs(_step_midpoint(s) - m_mid))
        elif enriched:
            nearest = min(enriched, key=lambda s: abs(_step_midpoint(s) - m_mid))
            if abs(_step_midpoint(nearest) - m_mid) <= 5.0:
                target = nearest

        if target is not None:
            if item["text"] not in target[field]:
                target[field].append(item["text"])
        else:
            unassigned.append(item)

    for step in enriched:
        notes = []
        base_text = step["action"].strip().rstrip(".")
        lower = base_text.casefold()
        for temp in step["temperatures"]:
            if temp.casefold() not in lower:
                notes.append(temp)
        for cook_time in step["cook_times"]:
            if cook_time.casefold() not in lower:
                notes.append(f"for {cook_time}" if not cook_time.casefold().startswith("about") else cook_time)
        step["instruction"] = f"{base_text} ({', '.join(notes)})." if notes else f"{base_text}."
    return enriched, unassigned


def synthesize_recipe(evidence, *, title="Cooking Recipe"):
    """Assemble a consolidated, measurement-linked recipe from timestamped evidence."""
    baseline = build_recipe(evidence)
    consolidated = _consolidate_steps(baseline["steps"])
    steps, unassigned = _attach_measurements(consolidated, baseline["text_evidence"])
    recipe = {
        "title": title,
        "mode": "grounded",
        "duration_seconds": evidence["duration_seconds"],
        "ingredients": baseline["ingredients"],
        "steps": steps,
        "text_evidence": baseline["text_evidence"],
        "unassigned_measurements": unassigned,
    }
    if "ingredient_guesses" in evidence:
        recipe["ingredient_guesses"] = list(evidence["ingredient_guesses"])
    return recipe


def render_markdown(recipe):
    """Format a structured recipe dictionary into human-readable Markdown."""
    lines = [f"# {recipe.get('title', 'Cooking Recipe')}"]
    if recipe.get("duration_seconds") is not None:
        lines.append(f"\n*Source clip duration: {recipe['duration_seconds']:.2f} s*")

    lines.append("\n## Ingredients")
    if recipe["ingredients"]:
        for item in recipe["ingredients"]:
            qty = item.get("quantity")
            lines.append(f"- {qty} {item['name']}" if qty else f"- {item['name']} (quantity unspecified)")
    else:
        lines.append("- No ingredients detected.")

    lines.append("\n## Instructions")
    if recipe["steps"]:
        for idx, step in enumerate(recipe["steps"], start=1):
            text = step.get("instruction") or step["action"]
            if "start_seconds" in step and "end_seconds" in step:
                s, e = step["start_seconds"], step["end_seconds"]
                stamp = f"{s:.1f} s" if s == e else f"{s:.1f}–{e:.1f} s"
                lines.append(f"{idx}. [{stamp}] {text}")
            else:
                lines.append(f"{idx}. {text}")
    else:
        lines.append("1. No cooking steps detected.")

    text_ev = recipe.get("text_evidence") or []
    if text_ev:
        lines.append("\n## Explicit Text Evidence")
        for ev in text_ev:
            target = ev.get("ingredient") or ev["kind"].replace("_", " ")
            lines.append(f"- **{target}**: {ev['text']} ({ev['source'].upper()} @ {ev['start_seconds']:.2f} s)")

    guesses = [g for g in (recipe.get("ingredient_guesses") or []) if g.get("status") != "confirmed"]
    if guesses:
        lines.append("\n## Candidate Ingredient Guesses (Unconfirmed)")
        for guess in guesses:
            conf = guess.get("max_confidence")
            conf_text = f"{conf:.0%} max conf" if conf is not None else "score n/a"
            status = guess.get("status", "candidate").replace("_", " ")
            src = str(guess.get("source", "visual")).upper()
            hits = guess.get("frame_hits", 0)
            if guess.get("status") == "below_min_hits" and guess.get("confirmed_hits") is not None:
                status = f"{guess['confirmed_hits']} above threshold, {status}"
            lines.append(f"- {guess['label']} ({src}, {conf_text}, {hits} hits, {status})")

    return "\n".join(lines) + "\n"


def _normalize_measurement_value(kind, text):
    if kind == "cook_time":
        parsed = duration_seconds(text)
        if parsed is not None:
            return ("cook_time", parsed)
    return (kind, text.strip().casefold())


def audit_recipe_grounding(candidate_recipe, evidence):
    """Verify that a synthesized or LLM-generated recipe preserves all grounded facts."""
    baseline = build_recipe(evidence)
    expected_ings = {item["name"].casefold(): item for item in baseline["ingredients"]}
    cand_ings = {item["name"].casefold(): item for item in candidate_recipe.get("ingredients", [])}

    missing_ingredients = sorted(set(expected_ings) - set(cand_ings))
    extra_ingredients = sorted(set(cand_ings) - set(expected_ings))

    missing_quantities = []
    for key, exp in expected_ings.items():
        if exp["quantity"] is not None:
            cand_qty = cand_ings.get(key, {}).get("quantity")
            if not cand_qty or cand_qty.strip().casefold() != exp["quantity"].strip().casefold():
                missing_quantities.append({"ingredient": exp["name"], "expected": exp["quantity"], "actual": cand_qty})

    step_blob = " ".join(
        f"{step.get('instruction', '')} {step.get('action', '')}"
        for step in candidate_recipe.get("steps", [])
    ).casefold()
    ev_texts = {
        _normalize_measurement_value(ev["kind"], ev["text"])
        for ev in candidate_recipe.get("text_evidence", [])
    }

    missing_measurements = []
    for ev in baseline["text_evidence"]:
        if ev["kind"] not in ("cook_time", "temperature"):
            continue
        norm = _normalize_measurement_value(ev["kind"], ev["text"])
        in_steps = ev["text"].strip().casefold() in step_blob
        if norm not in ev_texts and not in_steps:
            missing_measurements.append({"kind": ev["kind"], "text": ev["text"]})

    return {
        "grounded": not (missing_ingredients or extra_ingredients or missing_quantities or missing_measurements),
        "missing_ingredients": missing_ingredients,
        "extra_ingredients": extra_ingredients,
        "missing_quantities": missing_quantities,
        "missing_measurements": missing_measurements,
        "step_count": len(candidate_recipe.get("steps", [])),
        "baseline_step_count": len(baseline["steps"]),
    }


def _build_llm_prompt(evidence, grounded):
    return (
        "Convert the following timestamped cooking evidence into a clean, concise JSON recipe.\n"
        "Strict rules:\n"
        "1. Do NOT invent ingredients, quantities, temperatures, or cooking times.\n"
        "2. Preserve every explicit quantity, temperature, and cook_time verbatim.\n"
        "3. Keep steps strictly in chronological order.\n"
        "4. Return valid JSON only with keys: title, ingredients ([{name, quantity}]), "
        "steps ([{action, instruction, start_seconds, end_seconds}]).\n\n"
        f"Grounded summary:\n{json.dumps(grounded, indent=2)}\n\n"
        f"Raw evidence:\n{json.dumps(evidence, indent=2)}"
    )


def _openai_chat_completion(prompt, *, base_url, model, api_key=None, timeout=60):
    endpoint = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": "You output strict, grounded JSON recipes only."},
            {"role": "user", "content": prompt},
        ],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"LLM HTTP request failed: {error}") from error
    return payload["choices"][0]["message"]["content"]


def _hf_local_completion(prompt, *, model_name):
    from transformers import pipeline

    generator = pipeline("text-generation", model=model_name)
    outputs = generator(prompt, max_new_tokens=512, do_sample=False, return_full_text=False)
    return outputs[0]["generated_text"]


def _extract_json_object(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("Model response did not contain a JSON object")
    return json.loads(cleaned[start : end + 1])


def generate_with_llm(
    evidence,
    *,
    title="Cooking Recipe",
    base_url=None,
    model=None,
    api_key=None,
    hf_model=None,
    complete_fn=None,
):
    """Generate a recipe via an OpenAI-compatible HTTP endpoint, HuggingFace model, or injected callable."""
    grounded = synthesize_recipe(evidence, title=title)
    prompt = _build_llm_prompt(evidence, grounded)

    if complete_fn is not None:
        raw_reply = complete_fn(prompt)
    elif hf_model:
        raw_reply = _hf_local_completion(prompt, model_name=hf_model)
    elif base_url and model:
        raw_reply = _openai_chat_completion(prompt, base_url=base_url, model=model, api_key=api_key)
    else:
        raise ValueError("Provide --llm-url and --llm-model, or --hf-model")

    parsed = _extract_json_object(raw_reply)
    parsed.setdefault("title", title)
    parsed["mode"] = "llm"
    parsed["duration_seconds"] = evidence["duration_seconds"]
    parsed.setdefault("text_evidence", grounded["text_evidence"])
    return parsed, audit_recipe_grounding(parsed, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Path to a cooking evidence JSON file")
    parser.add_argument("--title", help="Recipe title (defaults to filename)")
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--compare", action="store_true", help="Compare grounded synthesis against deterministic baseline")
    parser.add_argument("--llm-url", help="OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1)")
    parser.add_argument("--llm-model", help="Model name for --llm-url")
    parser.add_argument("--llm-api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional API key")
    parser.add_argument("--hf-model", help="Optional local Hugging Face transformers model name/path")
    args = parser.parse_args()

    try:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8-sig"))
        title = args.title or _title_from_path(args.evidence)
        grounded = synthesize_recipe(evidence, title=title)
        if args.llm_url or args.hf_model:
            recipe, audit = generate_with_llm(
                evidence,
                title=title,
                base_url=args.llm_url,
                model=args.llm_model,
                api_key=args.llm_api_key,
                hf_model=args.hf_model,
            )
        else:
            recipe = grounded
            audit = audit_recipe_grounding(recipe, evidence)
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Recipe generation failed: {error}\n")

    if args.format == "markdown":
        print(render_markdown(recipe), end="")
        if args.compare:
            print(f"\n---\nGrounding audit: `{json.dumps(audit)}`")
    else:
        output = {"recipe": recipe, "grounding_audit": audit} if args.compare else recipe
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
