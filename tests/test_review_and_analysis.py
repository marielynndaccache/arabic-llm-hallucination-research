"""Synthetic joins and paired tests. None of these rows are model outputs."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arabic_llm.analysis import holm_adjust, paired_tests, summary_metrics
from arabic_llm.data import load_answer_key
from arabic_llm.review import attach_answer_key, question_mismatches


class ReviewJoinTests(unittest.TestCase):
    def test_string_ids_join_many_responses_to_one_key_row(self):
        answer_key = load_answer_key()
        question_id = str(answer_key["Question ID"].iloc[0])
        # SYNTHETIC responses for the join only.
        # The second id is an int on purpose. The join coerces both sides to strings.
        second_id = int(question_id) if str(question_id).isdigit() else question_id
        results = pd.DataFrame(
            [
                {"request_id": f"{question_id}|MSA|Qwen", "question_id": question_id, "question": "logged"},
                {"request_id": f"{question_id}|Lebanese|Qwen", "question_id": second_id, "question": "logged"},
            ]
        )
        merged = attach_answer_key(results, answer_key)
        self.assertEqual(len(merged), 2)
        self.assertTrue(merged["Verified correct answer"].notna().all())

    def test_duplicate_key_rows_are_rejected(self):
        answer_key = load_answer_key().head(1).copy()
        answer_key = pd.concat([answer_key, answer_key], ignore_index=True)
        results = pd.DataFrame([{"request_id": "x", "question_id": answer_key["Question ID"].iloc[0], "question": "q"}])
        with self.assertRaises(pd.errors.MergeError):
            attach_answer_key(results, answer_key)

    def test_question_mismatch_is_visible(self):
        logged = pd.DataFrame([{"request_id": "1|MSA|Qwen", "question": "wrong question"}])
        planned = pd.DataFrame([{"request_id": "1|MSA|Qwen", "question": "right question"}])
        mismatches = question_mismatches(logged, planned)
        self.assertEqual(len(mismatches), 1)


class PairedAnalysisTests(unittest.TestCase):
    def test_holm_matches_an_independent_step_down(self):
        p_values = pd.Series([0.01, 0.04, 0.03])
        adjusted = holm_adjust(p_values)
        self.assertTrue(np.allclose(adjusted.to_numpy(), _holm_reference([0.01, 0.04, 0.03])))

    def test_excluded_labels_leave_the_error_denominator(self):
        # SYNTHETIC labels.
        labeled = pd.DataFrame(
            [
                ("Qwen", "MSA", "correct"),
                ("Qwen", "MSA", "incorrect"),
                ("Qwen", "MSA", "abstention"),
                ("Qwen", "MSA", "ambiguous"),
                ("Qwen", "MSA", "generation_issue"),
            ],
            columns=["provider", "variant", "final_label"],
        )
        counts = summary_metrics(labeled)
        row = counts.loc[("Qwen", "MSA")]
        self.assertEqual(int(row["evaluable"]), 3)
        self.assertEqual(int(row["excluded"]), 2)
        self.assertAlmostEqual(row["factual_error_rate"], 1 / 3)

    def test_paired_discordance_and_empty_pairs(self):
        # SYNTHETIC paired labels. Second variant is worse on every remaining pair.
        rows = []
        for index in range(4):
            rows.append(("q" + str(index), "Qwen", "MSA", "correct"))
            rows.append(("q" + str(index), "Qwen", "Lebanese", "incorrect"))
            rows.append(("q" + str(index), "Qwen", "Arabizi", "incorrect"))
        rows.append(("drop", "Qwen", "MSA", "ambiguous"))
        rows.append(("drop", "Qwen", "Lebanese", "incorrect"))
        rows.append(("drop", "Qwen", "Arabizi", "incorrect"))
        labeled = pd.DataFrame(rows, columns=["question_id", "provider", "variant", "final_label"])
        first = paired_tests(labeled)
        second = paired_tests(labeled)
        qwen_h1 = first[(first["provider"] == "Qwen") & first["comparison"].eq("Lebanese minus MSA")].iloc[0]
        self.assertEqual(int(qwen_h1["n_pairs"]), 4)
        self.assertEqual(int(qwen_h1["worse"]), 4)
        self.assertEqual(int(qwen_h1["better"]), 0)
        self.assertEqual(qwen_h1["delta_pp"], 100)
        self.assertAlmostEqual(qwen_h1["p"], float(binomtest(4, 4, 0.5).pvalue))
        self.assertTrue(np.allclose(first["ci_low_pp"].to_numpy(), second["ci_low_pp"].to_numpy(), equal_nan=True))

        none = pd.DataFrame(
            [("only", "Qwen", "MSA", "ambiguous"), ("only", "Qwen", "Lebanese", "ambiguous"), ("only", "Qwen", "Arabizi", "correct")],
            columns=["question_id", "provider", "variant", "final_label"],
        )
        empty = paired_tests(none)
        h1 = empty[empty["comparison"].eq("Lebanese minus MSA")].iloc[0]
        self.assertEqual(int(h1["n_pairs"]), 0)
        self.assertTrue(np.isnan(h1["p"]))

    def test_no_discordant_pairs_has_p_of_one(self):
        rows = []
        for index in range(3):
            label = "incorrect" if index == 0 else "correct"
            for variant in ("MSA", "Lebanese", "Arabizi"):
                rows.append((str(index), "ALLaM", variant, label))
        labeled = pd.DataFrame(rows, columns=["question_id", "provider", "variant", "final_label"])
        result = paired_tests(labeled)
        self.assertTrue((result["p"] == 1).all())
        self.assertTrue((result["delta_pp"] == 0).all())


def _holm_reference(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted = [None] * len(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running
    return adjusted


if __name__ == "__main__":
    unittest.main()
