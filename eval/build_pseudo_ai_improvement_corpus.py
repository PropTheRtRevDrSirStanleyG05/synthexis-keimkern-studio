#!/usr/bin/env python3
"""Build a development-only Pseudo-AI corpus from the approved public benchmark subset.

This deliberately includes only the licensed JevBench original-public cohort and
visible LiveBench 2.0 demo records. It never reads AIBench or LiveBench hidden
folders. Existing eval/results and private-run receipts are not modified.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "eval" / "external-benchmarks" / "development-only"
OUT = ROOT / "eval" / "development-corpora" / "pseudo-ai-benchmark-improvement-2026-12-13"
JEV_PATH = BASE / "benchmark-heaven-jevbench" / "datasets" / "public" / "original.jsonl"
LIVE_ROOT = BASE / "livebench-2.0-demo" / "tasks" / "demo"
LIVE_TASKS = ("catalog_lookup", "fix_interval_merge", "log_triage")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def render_criteria(criteria: Any) -> str:
    if isinstance(criteria, dict):
        return "\n".join(f"- {key}: {value}" for key, value in criteria.items())
    if isinstance(criteria, list):
        return "\n".join(f"- {index}: {value}" for index, value in enumerate(criteria))
    return str(criteria)


def jev_prompt(row: dict[str, Any]) -> str:
    question = row["question"]
    labels = ", ".join(str(label) for label in row["labels"])
    return "\n".join(
        (
            f"Task family: {row['family']}",
            f"Task type: {question['type']}",
            f"Instructions: {question['instructions']}",
            "Criteria:",
            render_criteria(question.get("criteria", "")),
            f"State: {row['state']}",
            f"Allowed labels: {labels}",
            "Respond with exactly one allowed label.",
        )
    )


def build() -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    jev_rows = read_jsonl(JEV_PATH)
    for row in jev_rows:
        records.append(
            {
                "id": row["id"],
                "benchmark": "benchmark-heaven-jevbench",
                "source_revision": "609a664e81f46e03731600bd7bd9f1b7a61257c5",
                "family": row["family"],
                "license": "MIT",
                "split": "public-development-train-only",
                "input": {
                    "state": row["state"],
                    "question": row["question"],
                    "labels": row["labels"],
                },
                "prompt": jev_prompt(row),
                "target": str(row["expected"]),
                "target_source": "visible_reference_label",
            }
        )

    live_input_hashes: dict[str, str] = {}
    live_rows = 0
    for task in LIVE_TASKS:
        path = LIVE_ROOT / task / "records.jsonl"
        live_input_hashes[str(path.relative_to(ROOT))] = sha256(path)
        for row in read_jsonl(path):
            live_rows += 1
            record: dict[str, Any] = {
                "id": f"livebench-2.0-demo-{row['task_id']}",
                "benchmark": "livebench-2.0-demo",
                "source_revision": "8f14b5f504170703b78a468f95c0e27feaa39c1c",
                "family": row["kind"],
                "license": "Apache-2.0",
                "split": "public-demo-development-only",
                "input": {
                    "task_id": row["task_id"],
                    "kind": row["kind"],
                    "request": row["request"],
                    "check_command": row.get("check"),
                    "fixture_path": str((LIVE_ROOT / task / "seed").relative_to(ROOT)),
                },
                "prompt": row["request"],
                "target_source": "visible_demo_record" if "answer" in row else None,
            }
            # Only the catalog's answer is visible in the public demo record.
            # Hidden graders and expected files are intentionally never accessed.
            if "answer" in row:
                record["target"] = str(row["answer"])
            records.append(record)

    OUT.mkdir(parents=True, exist_ok=True)
    corpus_path = OUT / "questions.jsonl"
    with corpus_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    family_counts: dict[str, int] = {}
    for record in records:
        key = f"{record['benchmark']}:{record['family']}"
        family_counts[key] = family_counts.get(key, 0) + 1

    manifest = {
        "purpose": "Local development/training curriculum for Synthexis Pseudo-AI; not a clean held-out evaluation set.",
        "created_date": "2026-12-13",
        "records": len(records),
        "records_with_visible_targets": sum("target" in row for row in records),
        "records_prompt_only": sum("target" not in row for row in records),
        "family_counts": family_counts,
        "sources": {
            "benchmark-heaven-jevbench": {
                "revision": "609a664e81f46e03731600bd7bd9f1b7a61257c5",
                "source_path": str(JEV_PATH.relative_to(ROOT)),
                "source_sha256": sha256(JEV_PATH),
                "license": "MIT for this 72-item original-public cohort only, per upstream THIRD-PARTY.md.",
                "items": len(jev_rows),
            },
            "livebench-2.0-demo": {
                "revision": "8f14b5f504170703b78a468f95c0e27feaa39c1c",
                "source_path": str(LIVE_ROOT.relative_to(ROOT)),
                "source_sha256_by_records_file": live_input_hashes,
                "license": "Apache-2.0 for the upstream demo harness and example tasks; LICENSE and NOTICE retained.",
                "items": live_rows,
                "visible_targets": 1,
                "hidden_graders_read": False,
            },
            "aibench_shravya_s_score": {
                "items": 0,
                "status": "excluded: fixed authored bank is private and upstream terms prohibit extraction/reverse engineering",
            },
        },
        "training_and_evaluation_separation": {
            "jevbench_items_are_train_only_after_use": True,
            "do_not_report_future_rescores_on_these_same_items_as_independent_evaluation": True,
            "recommended_clean_evaluation": "Use newly generated, non-overlapping procedural tasks and disclose any benchmark-derived training.",
        },
        "external_submission_or_publication": "none",
        "existing_eval_results_modified": False,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build()
    print(json.dumps({key: result[key] for key in ("records", "records_with_visible_targets", "records_prompt_only", "family_counts")}, indent=2))
