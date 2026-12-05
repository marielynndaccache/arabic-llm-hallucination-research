"""Two-model plan, blinded annotation files, and quota classification. No API calls."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from arabic_llm.analysis import cross_variant_consistency, paired_tests, summary_metrics, write_factual_error_chart
from arabic_llm.annotate import export_annotations
from arabic_llm.data import load_answer_key
from arabic_llm.run_study import classify_quota, import_prior_qwen, prepare


class QuotaTests(unittest.TestCase):
    def test_paid_and_free_token_limits(self):
        self.assertEqual(classify_quota({"x-ratelimit-limit-tokens": "8000"}), "free")
        self.assertEqual(classify_quota({"X-RateLimit-Limit-Tokens": "250000"}), "paid")
        self.assertEqual(classify_quota({}), "unknown")


class PrepareTests(unittest.TestCase):
    def test_prepare_writes_the_two_model_plan_without_a_network_call(self):
        folder = Path(tempfile.mkdtemp())
        previous = os.environ.get("ARABIC_LLM_RUN_DIR")
        os.environ["ARABIC_LLM_RUN_DIR"] = str(folder)
        try:
            report = prepare(folder)
        finally:
            if previous is None:
                os.environ.pop("ARABIC_LLM_RUN_DIR", None)
            else:
                os.environ["ARABIC_LLM_RUN_DIR"] = previous
        self.assertEqual(len(report["planned"]), 1590)
        self.assertFalse(report["prior_log_found"])
        self.assertEqual(report["imported_qwen_rows"], 0)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(set(manifest["models"]), {"Qwen", "ALLaM"})
        self.assertEqual(manifest["instruction"].count("I don't know"), 1)
        saved = pd.read_csv(folder / "planned_requests.csv", dtype=str)
        self.assertEqual(len(saved), 1590)


class AnnotationTests(unittest.TestCase):
    def test_reviewer_files_omit_model_and_variant(self):
        answer_key = load_answer_key().head(2).copy()
        rows = []
        for question_id in answer_key["Question ID"]:
            for variant in ("MSA", "Lebanese", "Arabizi"):
                rows.append(
                    {
                        "request_id": f"{question_id}|{variant}|Qwen",
                        "question_id": question_id,
                        "provider": "Qwen",
                        "variant": variant,
                        "question": "synthetic question for the join test",
                        "response": "I don't know",
                        "status": "ok",
                        "finish_reason": "stop",
                    }
                )
        folder = Path(tempfile.mkdtemp())
        exported = export_annotations("Qwen", pd.DataFrame(rows), answer_key, folder)
        review = pd.read_csv(folder / "review_A.csv")
        self.assertNotIn("provider", review.columns)
        self.assertNotIn("variant", review.columns)
        mapping = pd.read_csv(folder / "private_mapping.csv")
        self.assertIn("provider", mapping.columns)
        self.assertGreater(exported["overlap"], 0)
        self.assertTrue((folder / "overlap_A.csv").exists())
        self.assertTrue((folder / "overlap_B.csv").exists())


class PriorLogTests(unittest.TestCase):
    def test_a_qwen_row_is_copied_only_when_the_model_id_and_question_match(self):
        folder = Path(tempfile.mkdtemp())
        prior = folder / "old.jsonl"
        prior.write_text(
            "\n".join(
                [
                    json.dumps(
                        {
                            "request_id": "1155|MSA|Qwen",
                            "question": "same question",
                            "status": "ok",
                            "model_returned": "qwen/qwen3.8-27b",
                        }
                    ),
                    json.dumps(
                        {
                            "request_id": "69|MSA|Qwen",
                            "question": "same question",
                            "status": "ok",
                            "model_returned": "other-model",
                        }
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        planned = pd.DataFrame(
            [
                {"request_id": "1155|MSA|Qwen", "provider": "Qwen", "question": "same question"},
                {"request_id": "69|MSA|Qwen", "provider": "Qwen", "question": "same question"},
            ]
        )
        previous = os.environ.get("ARABIC_LLM_PRIOR_LOG")
        os.environ["ARABIC_LLM_PRIOR_LOG"] = str(prior)
        try:
            copied, invalid = import_prior_qwen(folder / "new", planned)
        finally:
            if previous is None:
                os.environ.pop("ARABIC_LLM_PRIOR_LOG", None)
            else:
                os.environ["ARABIC_LLM_PRIOR_LOG"] = previous
        self.assertEqual(copied, 1)
        self.assertEqual(invalid, ["69|MSA|Qwen"])


class HolmAndChartTests(unittest.TestCase):
    def test_holm_is_applied_only_to_the_four_primary_comparisons(self):
        rows = []
        for provider in ("Qwen", "ALLaM"):
            for index in range(3):
                for variant, label in (("MSA", "correct"), ("Lebanese", "incorrect"), ("Arabizi", "incorrect")):
                    rows.append((f"{provider}-{index}", provider, variant, label))
        labeled = pd.DataFrame(rows, columns=["question_id", "provider", "variant", "final_label"])
        tests = paired_tests(labeled)
        self.assertEqual(len(tests), 4)
        self.assertTrue(tests["p_holm"].notna().all())
        self.assertEqual(set(tests["holm_family"]), {"four_primary_factual_error_comparisons"})
        qwen_only = labeled[labeled["provider"].eq("Qwen")]
        partial = paired_tests(qwen_only)
        self.assertTrue(partial["p_holm"].isna().all())

    def test_chart_is_written_from_labeled_rates(self):
        rows = []
        for variant in ("MSA", "Lebanese", "Arabizi"):
            rows.append(("q", "Qwen", variant, "incorrect"))
            rows.append(("q2", "ALLaM", variant, "correct"))
        labeled = pd.DataFrame(rows, columns=["question_id", "provider", "variant", "final_label"])
        destination = Path(tempfile.mkdtemp()) / "factual_error_rates.png"
        write_factual_error_chart(summary_metrics(labeled), destination)
        self.assertGreater(destination.stat().st_size, 1000)


class ConsistencyTests(unittest.TestCase):
    def test_three_variants_are_consistent_when_the_error_bit_matches(self):
        rows = []
        for question_id, wrong in (("q1", False), ("q2", True)):
            label = "incorrect" if wrong else "correct"
            for variant in ("MSA", "Lebanese", "Arabizi"):
                rows.append((question_id, "Qwen", variant, label))
        rows.append(("q3", "Qwen", "MSA", "incorrect"))
        rows.append(("q3", "Qwen", "Lebanese", "correct"))
        rows.append(("q3", "Qwen", "Arabizi", "correct"))
        labeled = pd.DataFrame(rows, columns=["question_id", "provider", "variant", "final_label"])
        result = cross_variant_consistency(labeled).iloc[0]
        self.assertEqual(int(result["n_complete"]), 3)
        self.assertEqual(int(result["n_consistent"]), 2)


if __name__ == "__main__":
    unittest.main()
