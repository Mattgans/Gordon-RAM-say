import json
import unittest

from gordon_ramsay.generate import (
    audit_recipe_grounding,
    generate_with_llm,
    render_markdown,
    synthesize_recipe,
)


class GenerateRecipeTests(unittest.TestCase):
    def _sample_evidence(self):
        return {
            "duration_seconds": 30.0,
            "events": [
                {"kind": "ingredient", "label": "egg", "start_seconds": 2.0, "end_seconds": 2.0},
                {"kind": "quantity", "ingredient": "egg", "label": "2", "source": "ocr", "start_seconds": 2.0, "end_seconds": 2.0},
                {"kind": "temperature", "label": "medium heat", "source": "ocr", "start_seconds": 4.0, "end_seconds": 4.0},
                {"kind": "action", "action_id": "fry", "label": "Fry the egg", "source": "visual", "start_seconds": 5.0, "end_seconds": 18.0},
                {"kind": "action", "action_id": "fry", "label": "Fry until edges crisp", "source": "asr", "start_seconds": 10.0, "end_seconds": 14.0},
                {"kind": "cook_time", "label": "2 mins", "source": "ocr", "start_seconds": 16.0, "end_seconds": 16.0},
                {"kind": "action", "action_id": "plate", "label": "Plate the egg", "source": "visual", "start_seconds": 20.0, "end_seconds": 22.0},
            ],
        }

    def test_synthesize_consolidates_overlapping_actions_and_links_measurements(self):
        evidence = self._sample_evidence()
        recipe = synthesize_recipe(evidence, title="Fried Eggs")
        self.assertEqual(len(recipe["steps"]), 2)
        fry_step = recipe["steps"][0]
        self.assertEqual(fry_step["action"], "Fry until edges crisp")
        self.assertEqual((fry_step["start_seconds"], fry_step["end_seconds"]), (5.0, 18.0))
        self.assertEqual(fry_step["sources"], ["visual", "asr"])
        self.assertEqual(fry_step["temperatures"], ["medium heat"])
        self.assertEqual(fry_step["cook_times"], ["2 mins"])
        self.assertIn("medium heat", fry_step["instruction"])
        self.assertIn("2 mins", fry_step["instruction"])

        md = render_markdown(recipe)
        self.assertIn("# Fried Eggs", md)
        self.assertIn("- 2 egg", md)
        self.assertIn("5.0–18.0 s", md)

    def test_audit_detects_missing_quantities_and_hallucinated_ingredients(self):
        evidence = self._sample_evidence()
        grounded = synthesize_recipe(evidence)
        self.assertTrue(audit_recipe_grounding(grounded, evidence)["grounded"])

        hallucinated = {
            "ingredients": [{"name": "egg", "quantity": None}, {"name": "garlic", "quantity": "1 clove"}],
            "steps": [{"action": "Fry egg", "instruction": "Fry egg."}],
            "text_evidence": [],
        }
        audit = audit_recipe_grounding(hallucinated, evidence)
        self.assertFalse(audit["grounded"])
        self.assertEqual(audit["extra_ingredients"], ["garlic"])
        self.assertEqual(len(audit["missing_quantities"]), 1)
        self.assertEqual(len(audit["missing_measurements"]), 2)

    def test_generate_with_llm_parses_fenced_json_and_audits(self):
        evidence = self._sample_evidence()

        def fake_complete(_prompt):
            payload = {
                "title": "Fried Eggs",
                "ingredients": [{"name": "egg", "quantity": "2"}],
                "steps": [
                    {
                        "action": "Fry the eggs",
                        "instruction": "Fry the eggs over medium heat for 2 minutes.",
                        "start_seconds": 5.0,
                        "end_seconds": 18.0,
                    },
                    {
                        "action": "Plate the eggs",
                        "instruction": "Transfer to a plate.",
                        "start_seconds": 20.0,
                        "end_seconds": 22.0,
                    },
                ],
            }
            return f"```json\n{json.dumps(payload)}\n```"

        recipe, audit = generate_with_llm(evidence, title="Fried Eggs", complete_fn=fake_complete)
        self.assertEqual(recipe["mode"], "llm")
        self.assertTrue(audit["grounded"])

    def test_unconfirmed_ingredient_guesses_stay_separate_from_grounded_ingredients(self):
        evidence = self._sample_evidence()
        evidence["ingredient_guesses"] = [
            {
                "label": "rice",
                "source": "vlm",
                "frame_hits": 5,
                "confirmed_hits": 0,
                "max_confidence": 0.16,
                "start_seconds": 1.0,
                "end_seconds": 5.0,
                "status": "low_confidence",
            }
        ]
        recipe = synthesize_recipe(evidence, title="Fried Eggs")
        self.assertTrue(audit_recipe_grounding(recipe, evidence)["grounded"])
        self.assertEqual([i["name"] for i in recipe["ingredients"]], ["egg"])
        md = render_markdown(recipe)
        self.assertIn("## Candidate Ingredient Guesses (Unconfirmed)", md)
        self.assertIn("rice (VLM, 16% max conf, 5 hits, low confidence)", md)
