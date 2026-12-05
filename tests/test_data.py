"""Checks against the approved files. These tests do not call a model."""

import unittest

from arabic_llm.data import (
    load_answer_key,
    load_prompts,
    load_triplets,
    sha256_file,
    validate_frames,
    validate_repository,
)
from arabic_llm.paths import dataset_path, prompts_path
from arabic_llm.protocol import DATASET_SHA256, PROMPTS_SHA256


class ApprovedDataTests(unittest.TestCase):
    def test_repository_matches_the_frozen_hashes_and_schema(self):
        self.assertEqual(validate_repository(), [])
        self.assertEqual(sha256_file(dataset_path()), DATASET_SHA256)
        self.assertEqual(sha256_file(prompts_path()), PROMPTS_SHA256)

    def test_counts_and_prompt_ids(self):
        prompts = load_prompts()
        triplets = load_triplets()
        answer_key = load_answer_key()
        self.assertEqual(len(triplets), 265)
        self.assertEqual(len(answer_key), 265)
        self.assertEqual(len(prompts), 795)
        self.assertEqual(set(prompts["Variant"]), {"MSA", "Lebanese", "Arabizi"})
        self.assertTrue(prompts["Prompt ID"].is_unique)
        self.assertEqual(int((prompts["Variant"] == "MSA").sum()), 265)
        self.assertIn("Verified correct answer", answer_key.columns)
        self.assertNotIn("Verified reference answer", answer_key.columns)

    def test_blank_required_field_is_reported_on_synthetic_rows(self):
        prompts = load_prompts().head(3).copy()
        triplets = load_triplets().head(1).copy()
        answer_key = load_answer_key().head(1).copy()
        prompts.loc[prompts.index[0], "Question"] = "  "
        problems = validate_frames(prompts, triplets, answer_key)
        self.assertTrue(any("Question" in problem and "blank" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
