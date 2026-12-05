"""The local commands must not call a provider, and the notebook name collision stays fixed."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from arabic_llm.cli import main
from arabic_llm.inference import with_retry


class CommandTests(unittest.TestCase):
    def test_status_reports_the_missing_checkpoint_without_failing_the_dataset(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["status"])
        text = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("API calls made: 0", text)
        self.assertIn("responses.jsonl: missing", text)
        self.assertIn("1155|MSA|Qwen", text)
        self.assertIn("active full requests: 1590", text)
        self.assertIn("OpenAI", text)

    def test_pilot_review_without_a_log_does_not_invent_rows(self):
        empty = Path(self.id().replace(".", "_"))
        empty.mkdir(exist_ok=True)
        previous = os.environ.get("ARABIC_LLM_RUN_DIR")
        os.environ["ARABIC_LLM_RUN_DIR"] = str(empty)
        try:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main(["pilot-review", "--provider", "Qwen"])
        finally:
            if previous is None:
                os.environ.pop("ARABIC_LLM_RUN_DIR", None)
            else:
                os.environ["ARABIC_LLM_RUN_DIR"] = previous
            empty.rmdir()
        self.assertEqual(code, 2)
        self.assertIn("API calls made: 0", buffer.getvalue())
        self.assertIn("responses.jsonl", buffer.getvalue())

    def test_diagnose_preview_lists_prompts_and_does_not_call(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = main(["diagnose-qwen"])
        text = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("No API call made.", text)
        self.assertIn("ما هي عاصمة لبنان؟", text)
        self.assertIn("شو عاصمة لبنان؟", text)
        self.assertIn("Shu 3asmet Lebnen?", text)
        self.assertIn("What is 2 + 2?", text)

    def test_retry_does_not_store_exception_text(self):
        def explode(_record):
            raise RuntimeError("token sk-secret-should-not-appear leaked in the message")

        result = with_retry({"request_id": "synthetic|MSA|Qwen", "provider": "Qwen"}, caller=explode)
        encoded = json.dumps(result)
        self.assertEqual(result["status"], "api_error")
        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertNotIn("sk-secret-should-not-appear", encoded)
        self.assertNotIn("leaked", encoded)


class NotebookTests(unittest.TestCase):
    def test_answer_key_name_is_not_reused_by_the_secrets_loop(self):
        notebook = json.loads(Path("Arabic_LLM_265_Five_Model_Experiment.ipynb").read_text(encoding="utf-8"))
        code = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code")
        self.assertIn("answer_key", code)
        self.assertNotIn("for key in ", code)
        self.assertNotIn("merge(key[", code)
        self.assertIn("qwen/qwen3.8-27b", code)
        self.assertIn("allam-2-7b", code)
        self.assertIn("ACTIVE_MODELS", code)
        self.assertNotIn("ANALYSIS_MODELS=list(MODELS)", code)
        self.assertIn("ANALYSIS_MODELS = ['Qwen', 'ALLaM']", code)


if __name__ == "__main__":
    unittest.main()
