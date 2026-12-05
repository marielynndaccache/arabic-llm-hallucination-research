"""Synthetic checkpoint recovery. These rows are not experiment results."""

import json
import unittest
from pathlib import Path

from arabic_llm.checkpoints import is_complete, read_log


class CheckpointTests(unittest.TestCase):
    def test_latest_line_wins_and_partial_tail_is_skipped(self):
        path = Path(self.id().replace(".", "_") + ".jsonl")
        try:
            lines = [
                {"request_id": "1|MSA|Qwen", "status": "api_error", "error_type": "RateLimitError", "error_code": "429"},
                {"request_id": "1|MSA|Qwen", "status": "ok", "response": "Beirut", "question": "q"},
                '{"request_id": "2|MSA|Qwen", "status": "ok", "response": "truncated"',
            ]
            path.write_text(
                json.dumps(lines[0]) + "\n" + json.dumps(lines[1]) + "\n" + lines[2],
                encoding="utf-8",
            )
            latest, report = read_log(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertTrue(report["skipped_partial_final_line"])
        self.assertEqual(report["duplicate_overwrites"], 1)
        self.assertEqual(set(latest), {"1|MSA|Qwen"})
        self.assertEqual(latest["1|MSA|Qwen"]["status"], "ok")
        self.assertTrue(is_complete(latest["1|MSA|Qwen"]))
        self.assertFalse(is_complete({"request_id": "1|MSA|Qwen", "status": "api_error"}))

    def test_broken_middle_line_raises(self):
        path = Path(self.id().replace(".", "_") + ".jsonl")
        try:
            path.write_text('{"request_id": "1|MSA|Qwen"}\n{not json}\n{"request_id": "2|MSA|Qwen"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_log(path)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
