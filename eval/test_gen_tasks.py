#!/usr/bin/env python3
"""Unit tests for deterministic synthetic eval-task generation."""
import collections
import importlib.util
import pathlib
import unittest


MODULE_PATH = pathlib.Path(__file__).with_name("gen_tasks.py")
SPEC = importlib.util.spec_from_file_location("gen_tasks", MODULE_PATH)
gen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen)


class GeneratorTests(unittest.TestCase):
    def test_all_families_are_balanced_and_deterministic(self):
        for split in ("train", "heldout"):
            first = gen.generate(split, 80)
            second = gen.generate(split, 80)
            self.assertEqual(first, second)
            counts = collections.Counter(row["family"] for row in first)
            self.assertEqual(counts, {family: 10 for family in gen.FAMILIES})
            self.assertTrue(all(row["procedural"] for row in first))

    def test_multi_hop_answer_is_supported_by_three_explicit_edges(self):
        row = gen.generate("heldout", 1, families=["multi_hop"])[0]
        facts = row["prompt"].split("Question:", 1)[0]
        self.assertEqual(row["hops"], 3)
        self.assertIn(row["answer"], facts)
        self.assertIn("reports to", facts)

    def test_contradiction_family_includes_both_conflict_and_consistency(self):
        rows = gen.generate("heldout", 4, families=["contradiction"])
        self.assertEqual([row["answer"] for row in rows],
                         ["conflict", "consistent", "conflict", "consistent"])
        self.assertTrue(all(row["valid_at"] in row["prompt"] for row in rows))

    def test_temporal_answers_follow_the_latest_event_before_query_date(self):
        rows = gen.generate("heldout", 3, families=["temporal"])
        for row in rows:
            question_date = row["query_date"]
            event_dates = row["event_dates"]
            latest = max(index for index, event_date in enumerate(event_dates)
                         if event_date <= question_date)
            event_line = row["prompt"].splitlines()[latest]
            self.assertIn(row["answer"], event_line)
            self.assertNotEqual(row["query_date"], row["event_dates"][-1])

    def test_abstention_task_has_no_answering_entity_fact(self):
        row = gen.generate("heldout", 1, families=["abstain"])[0]
        self.assertEqual(row["answer"], "INSUFFICIENT_EVIDENCE")
        self.assertTrue(row["expected_abstention"])
        self.assertIn("If the evidence does not provide", row["prompt"])

    def test_calendar_values_are_separated_by_split(self):
        train_dates = gen.generate("train", 16, families=["temporal", "contradiction"])
        heldout_dates = gen.generate("heldout", 16, families=["temporal", "contradiction"])
        train_text = "\n".join(row["prompt"] for row in train_dates)
        heldout_text = "\n".join(row["prompt"] for row in heldout_dates)
        self.assertNotIn("2024-", heldout_text)
        self.assertNotIn("2026-", train_text)


if __name__ == "__main__":
    unittest.main()
