"""Gemini/Gemma plan and error classification. No API calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from arabic_llm.analysis import collection_pairs, paired_tests, supplementary_rates, summary_metrics
from arabic_llm.google_extension import (
    GOOGLE_RUN_NAME,
    classify_google_error,
    google_run_dir,
    prepare_google,
)
from arabic_llm.protocol import RUN_NAME
from arabic_llm.scoring import suggest


class GooglePlanTests(unittest.TestCase):
    def test_prepare_is_a_separate_1590_row_plan(self):
        folder = Path(tempfile.mkdtemp())
        report = prepare_google(folder)
        self.assertEqual(len(report["planned"]), 1590)
        self.assertEqual(report["folder"], folder)
        self.assertNotEqual(GOOGLE_RUN_NAME, RUN_NAME)
        self.assertNotEqual(google_run_dir().name, RUN_NAME)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["models"]), {"Gemini", "Gemma"})
        self.assertIn("not Gemini 1.5 Pro", manifest["literature"]["distinction"])
        self.assertIn("not Gemma 2 27B", manifest["literature"]["distinction"])
        self.assertEqual(manifest["temperature"], 0)
        self.assertEqual(manifest["max_output_tokens"], 256)
        self.assertEqual(manifest["thinking_level"], "MINIMAL")
        self.assertFalse(manifest["tools_enabled"])
        self.assertEqual(len(manifest["pilot_ids"]), 15)
        saved = pd.read_csv(folder / "planned_requests.csv", dtype=str)
        self.assertEqual(len(saved), 1590)
        self.assertTrue(set(saved["provider"]) == {"Gemini", "Gemma"})

    def test_prepare_refuses_the_original_run_directory(self):
        folder = Path(tempfile.mkdtemp()) / RUN_NAME
        original = os.environ.get("ARABIC_LLM_REPO")
        # The guard compares the resolved path with runs/run_265_two_models_v1 under the repo.
        # Pointing the repository root at a scratch tree makes that the forbidden directory.
        scratch = folder.parent
        (scratch / "ArabicCulturalQA_265_Experimental_Dataset.xlsx").write_bytes(
            Path("ArabicCulturalQA_265_Experimental_Dataset.xlsx").read_bytes()
        )
        (scratch / "ArabicCulturalQA_795_Prompts_Only.csv").write_bytes(
            Path("ArabicCulturalQA_795_Prompts_Only.csv").read_bytes()
        )
        os.environ["ARABIC_LLM_REPO"] = str(scratch)
        try:
            with self.assertRaises(RuntimeError):
                prepare_google(scratch / "runs" / RUN_NAME)
        finally:
            if original is None:
                os.environ.pop("ARABIC_LLM_REPO", None)
            else:
                os.environ["ARABIC_LLM_REPO"] = original


class ErrorClassTests(unittest.TestCase):
    def test_quota_and_billing_are_distinct(self):
        self.assertEqual(
            classify_google_error(429, "You exceeded your current quota, please check your plan and billing details."),
            "quota_unspecified",
        )
        self.assertEqual(classify_google_error(429, "Quota exceeded for requests per day"), "daily_quota")
        self.assertEqual(classify_google_error(429, "Rate limit exceeded, please retry in 20s"), "rate_limit")
        self.assertEqual(classify_google_error(403, "This project requires billing to be enabled."), "billing")
        self.assertEqual(classify_google_error(503, "This model is currently experiencing high demand."), "temporary")
        self.assertEqual(classify_google_error(400, "thinkingLevel is not supported"), "protocol")


class SuggestionTests(unittest.TestCase):
    def test_an_unmatched_answer_is_not_labeled_incorrect(self):
        label = suggest(
            {
                "status": "ok",
                "response": "1967",
                "Verified correct answer": "1968",
                "Acceptable alternative answers": "",
            }
        )
        self.assertEqual(label, "needs_review")
        self.assertNotEqual(label, "incorrect")


class PartialCollectionTests(unittest.TestCase):
    def test_a_missing_variant_is_excluded_from_the_paired_sample(self):
        responses = pd.DataFrame(
            [
                {"provider": "Gemini", "question_id": "1", "variant": "MSA", "request_id": "1|MSA|Gemini"},
                {"provider": "Gemini", "question_id": "1", "variant": "Lebanese", "request_id": "1|Lebanese|Gemini"},
                {"provider": "Gemini", "question_id": "1", "variant": "Arabizi", "request_id": "1|Arabizi|Gemini"},
                {"provider": "Gemini", "question_id": "2", "variant": "MSA", "request_id": "2|MSA|Gemini"},
                {"provider": "Gemini", "question_id": "2", "variant": "Lebanese", "request_id": "2|Lebanese|Gemini"},
            ]
        )
        pairs = collection_pairs(responses).set_index(["provider", "comparison"])
        self.assertEqual(int(pairs.loc[("Gemini", "Lebanese minus MSA"), "n_with_both_variants"]), 2)
        self.assertEqual(int(pairs.loc[("Gemini", "Arabizi minus Lebanese"), "n_with_both_variants"]), 1)
        self.assertEqual(int(pairs.loc[("Gemini", "Arabizi minus Lebanese"), "n_second_only"]), 0)
        labeled = pd.DataFrame(
            [
                ("1", "Gemini", "MSA", "correct"),
                ("1", "Gemini", "Lebanese", "incorrect"),
                ("1", "Gemini", "Arabizi", "incorrect"),
                ("2", "Gemini", "MSA", "correct"),
                ("2", "Gemini", "Lebanese", "correct"),
            ],
            columns=["question_id", "provider", "variant", "final_label"],
        )
        tests = paired_tests(labeled)
        arabizi = tests[tests["comparison"].eq("Arabizi minus Lebanese")].iloc[0]
        self.assertEqual(int(arabizi["n_with_both_variants"]), 1)
        self.assertEqual(int(arabizi["n_pairs"]), 1)


class ExploratoryHolmTests(unittest.TestCase):
    def _labeled(self, providers: tuple[str, ...]) -> pd.DataFrame:
        rows = []
        for provider in providers:
            for index in range(4):
                for variant, label in (("MSA", "correct"), ("Lebanese", "incorrect"), ("Arabizi", "incorrect")):
                    rows.append((f"{provider}-{index}", provider, variant, label))
        return pd.DataFrame(rows, columns=["question_id", "provider", "variant", "final_label"])

    def test_primary_intervals_do_not_change_when_gemini_and_gemma_are_added(self):
        primary = paired_tests(self._labeled(("Qwen", "ALLaM")))
        combined = paired_tests(self._labeled(("Qwen", "ALLaM", "Gemini", "Gemma")))
        primary_keys = ["provider", "comparison", "delta_pp", "ci_low_pp", "ci_high_pp", "p", "p_holm"]
        left = primary[primary_keys].reset_index(drop=True)
        right = combined[combined["provider"].isin(["Qwen", "ALLaM"])][primary_keys].reset_index(drop=True)
        self.assertTrue(left["provider"].equals(right["provider"]))
        self.assertTrue(np.allclose(left["ci_low_pp"], right["ci_low_pp"]))
        self.assertTrue(np.allclose(left["p_holm"], right["p_holm"]))
        exploratory = combined[combined["provider"].isin(["Gemini", "Gemma"])]
        self.assertEqual(set(exploratory["holm_family"]), {"four_exploratory_gemini_gemma_factual_error_comparisons"})
        self.assertEqual(set(primary["holm_family"]), {"four_primary_factual_error_comparisons"})
        self.assertTrue(exploratory["p_holm"].notna().all())

    def test_supplementary_rates_keep_abstention_in_the_primary_denominator(self):
        labeled = pd.DataFrame(
            [
                ("Qwen", "MSA", "correct"),
                ("Qwen", "MSA", "incorrect"),
                ("Qwen", "MSA", "abstention"),
                ("Qwen", "MSA", "abstention"),
            ],
            columns=["provider", "variant", "final_label"],
        )
        counts = summary_metrics(labeled)
        extra = supplementary_rates(counts)
        row = extra.loc[("Qwen", "MSA")]
        self.assertAlmostEqual(counts.loc[("Qwen", "MSA"), "factual_error_rate"], 0.25)
        self.assertAlmostEqual(row["answer_coverage"], 0.5)
        self.assertAlmostEqual(row["conditional_factual_error_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
