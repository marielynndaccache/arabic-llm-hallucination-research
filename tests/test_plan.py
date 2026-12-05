"""Request-plan counts for the frozen five-model manifest and the active subset."""

import json
import unittest

from arabic_llm.data import load_prompts, load_triplets
from arabic_llm.plan import active_request_count, build_manifest, build_requests, manifest_diff, pilot_ids, subset
from arabic_llm.protocol import ACTIVE_MODELS, MODELS

FROZEN_PILOT_IDS = [
    "1155",
    "1265",
    "1278",
    "1325",
    "1428",
    "1616",
    "1649",
    "1713",
    "172",
    "1834",
    "1960",
    "1963",
    "339",
    "655",
    "69",
]


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = load_prompts()
        cls.triplets = load_triplets()
        cls.planned = build_requests(cls.prompts)
        cls.pilot = pilot_ids(cls.triplets)

    def test_full_plan_has_3975_unique_request_ids(self):
        self.assertEqual(len(self.planned), 3975)
        self.assertTrue(self.planned["request_id"].is_unique)
        self.assertEqual(set(self.planned["provider"]), set(MODELS))
        self.assertEqual(active_request_count(), 3180)
        active = subset(self.planned, ACTIVE_MODELS)
        self.assertEqual(len(active), 3180)
        self.assertNotIn("OpenAI", set(active["provider"]))

    def test_pilot_matches_the_documented_smoke_question(self):
        self.assertEqual(self.pilot, FROZEN_PILOT_IDS)
        qwen = subset(self.planned, ["Qwen"], self.pilot)
        self.assertEqual(len(qwen), 45)
        smoke = qwen[qwen["variant"].eq("MSA")].sort_values("question_id").iloc[0]
        self.assertEqual(smoke["request_id"], "1155|MSA|Qwen")
        self.assertEqual(len(subset(self.planned, list(MODELS), self.pilot)), 225)

    def test_manifest_keeps_all_five_models_and_roundtrips(self):
        manifest = build_manifest(self.pilot)
        self.assertEqual(list(manifest["models"]), list(MODELS))
        self.assertTrue(manifest["dataset_approved_by_researcher"])
        self.assertFalse(manifest["tools_enabled"])
        restored = json.loads(json.dumps(manifest))
        self.assertEqual(manifest_diff(restored, manifest), [])

    def test_request_id_uses_internal_variant_names(self):
        lebanese = self.planned[self.planned["variant"].eq("Lebanese")].iloc[0]
        self.assertIn("|Lebanese|", lebanese["request_id"])
        self.assertNotIn("Lebanese Arabic", lebanese["request_id"])


if __name__ == "__main__":
    unittest.main()
