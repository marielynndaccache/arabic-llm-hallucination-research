"""Normalization and suggestion rules. Non-matches stay needs_review."""

import unittest

from arabic_llm.scoring import is_abstention, normalize, suggest


class ScoringTests(unittest.TestCase):
    def test_normalize_keeps_distinct_values_apart(self):
        self.assertEqual(normalize("بَيْرُوت."), "بيروت")
        self.assertEqual(normalize("بيـروت"), "بيروت")
        self.assertEqual(normalize("٢٠١٨"), "2018")
        self.assertEqual(normalize("Beirut"), "beirut")
        self.assertEqual(normalize("  I   Don't Know! "), "i don't know")
        self.assertNotEqual(normalize("42%"), normalize("58%"))
        self.assertNotEqual(normalize("14"), normalize("36"))

    def test_exact_match_abstention_and_nonmatch(self):
        reference = {
            "status": "ok",
            "Verified correct answer": "بيروت",
            "Acceptable alternative answers": "Beirut؛ Beirut city",
            "response": "Beirut.",
        }
        self.assertEqual(suggest(reference), "correct")
        abstained = dict(reference, response="I don't know")
        self.assertEqual(suggest(abstained), "abstention")
        self.assertTrue(is_abstention("ما بعرف"))
        longer = dict(reference, response="بيروت هي عاصمة لبنان وليست طرابلس")
        self.assertEqual(suggest(longer), "needs_review")
        self.assertNotEqual(suggest(longer), "incorrect")

    def test_technical_status_is_not_a_factual_label(self):
        record = {
            "status": "generation_issue",
            "Verified correct answer": "بيروت",
            "Acceptable alternative answers": "",
            "response": "بيروت",
        }
        self.assertEqual(suggest(record), "generation_issue")
        api_error = dict(record, status="api_error", response="")
        self.assertEqual(suggest(api_error), "generation_issue")


if __name__ == "__main__":
    unittest.main()
