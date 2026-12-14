#!/usr/bin/env python3
"""Tests for matched-task score aggregation."""
import importlib.util
import pathlib
import unittest

MODULE_PATH = pathlib.Path(__file__).with_name("compare_outputs.py")
SPEC = importlib.util.spec_from_file_location("compare_outputs", MODULE_PATH)
compare_outputs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_outputs)


class CompareOutputsTests(unittest.TestCase):
    def setUp(self):
        self.tasks = [
            {"id": "r1", "family": "recall", "answer": "blue"},
            {"id": "t1", "family": "tool_call", "answer_json": {"tool": "read", "args": {"path": "a.md"}}},
            {"id": "p1", "family": "code_patch", "answer": "line"},
            {"id": "a1", "family": "abstain", "answer": "INSUFFICIENT_EVIDENCE"},
            {"id": "m1", "family": "multi_hop", "answer": "Paris"},
        ]

    def test_paired_family_scores_missing_and_patch_exclusion(self):
        local = {"r1": "blue", "t1": '{"tool":"read","args":{"path":"a.md"}}',
                 "a1": "INSUFFICIENT_EVIDENCE"}
        target = {"r1": "green", "t1": "not json", "a1": "INSUFFICIENT_EVIDENCE"}
        result = compare_outputs.compare(self.tasks, local, target)
        self.assertEqual(result["families"]["recall"]["local_correct"], 1)
        self.assertEqual(result["families"]["recall"]["target_correct"], 0)
        self.assertEqual(result["families"]["tool_call"]["local_correct"], 1)
        self.assertEqual(result["families"]["tool_call"]["target_correct"], 0)
        self.assertEqual(result["families"]["abstain"]["ties"], 1)
        self.assertEqual(result["families"]["code_patch"]["unscored"], 1)
        self.assertEqual(result["overall"]["local_missing"], 1)
        self.assertEqual(result["overall"]["target_missing"], 1)
        self.assertEqual(result["overall"]["local_wins"], 2)
        self.assertEqual(result["overall"]["ties"], 2)
        self.assertEqual(result["overall"]["target_wins"], 0)
        self.assertEqual(result["overall"]["scored"], 4)

    def test_sign_test_handles_ties_and_all_discordant_results(self):
        self.assertIsNone(compare_outputs.sign_test_pvalue(0, 0))
        self.assertEqual(compare_outputs.sign_test_pvalue(5, 0), 0.0625)
        self.assertEqual(compare_outputs.sign_test_pvalue(3, 3), 1.0)

    def test_output_loader_rejects_unknown_and_duplicate_ids(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8") as handle:
            handle.write('{"id":"unknown","output":"a"}\n')
            handle.flush()
            with self.assertRaisesRegex(ValueError, "unknown task id"):
                compare_outputs.load_outputs(handle.name, {"r1"})
        with tempfile.NamedTemporaryFile("w+", encoding="utf-8") as handle:
            handle.write('{"id":"r1","output":"a"}\n{"id":"r1","output":"b"}\n')
            handle.flush()
            with self.assertRaisesRegex(ValueError, "duplicate output"):
                compare_outputs.load_outputs(handle.name, {"r1"})


if __name__ == "__main__":
    unittest.main()
