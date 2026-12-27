#!/usr/bin/env python3
"""Validate public, user-submitted Pseudo-AI knowledge packs (no network IO)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

FORMAT = "synthexis-pseudo-ai-knowledge-v1"
VERIFIER = "synthexis-local-verifier-v1"
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_RECORDS = 512
MAX_QUESTION_BYTES = 4 * 1024
MAX_ANSWER_BYTES = 24 * 1024
MAX_META_BYTES = 8 * 1024
MAX_EVIDENCE = 32
ALLOWED_SOURCES = {"pseudo_ai", "chimera", "gguf", "external_api", "frontier_agent", "human_authored", "other"}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def require_string(value, name, limit):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if len(value.encode("utf-8")) > limit:
        raise ValueError(f"{name} exceeds {limit} UTF-8 bytes")


def validate_record(record, index):
    required = {"question", "answer", "source", "provenance", "evidence", "caveats", "verification"}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError(f"record {index}: fields must be exactly {sorted(required)}")
    require_string(record["question"], f"record {index} question", MAX_QUESTION_BYTES)
    require_string(record["answer"], f"record {index} answer", MAX_ANSWER_BYTES)
    if not isinstance(record["source"], str) or record["source"] not in ALLOWED_SOURCES:
        raise ValueError(f"record {index}: unsupported source category")
    require_string(record["provenance"], f"record {index} provenance", MAX_META_BYTES)
    require_string(record["caveats"], f"record {index} caveats", MAX_META_BYTES)
    evidence = record["evidence"]
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= MAX_EVIDENCE:
        raise ValueError(f"record {index}: evidence must have 1–{MAX_EVIDENCE} entries")
    for item_index, item in enumerate(evidence):
        require_string(item, f"record {index} evidence[{item_index}]", MAX_META_BYTES)

    verification = record["verification"]
    if not isinstance(verification, dict):
        raise ValueError(f"record {index}: verification must be an object")
    status = verification.get("status")
    if status == "local_verifier_passed":
        if set(verification) != {"status", "verifier_id", "score"}:
            raise ValueError(f"record {index}: local verification requires id and score")
        if verification["verifier_id"] != VERIFIER:
            raise ValueError(f"record {index}: unknown verifier id")
        score = verification["score"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0.8 <= score <= 1.0:
            raise ValueError(f"record {index}: local verifier score must be from 0.8 through 1.0")
    elif status == "candidate_unverified":
        if set(verification) != {"status"}:
            raise ValueError(f"record {index}: unverified candidates must not claim a verifier id/score")
    else:
        raise ValueError(f"record {index}: verification status must be local_verifier_passed or candidate_unverified")


def validate_file(path: Path):
    raw = path.read_bytes()
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError(f"{path}: file exceeds {MAX_FILE_BYTES} bytes")
    pack = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(pack, dict) or set(pack) != {"format", "version", "records"}:
        raise ValueError(f"{path}: top-level fields must be exactly format, version, records")
    if (
        pack["format"] != FORMAT
        or isinstance(pack["version"], bool)
        or not isinstance(pack["version"], int)
        or pack["version"] != 1
    ):
        raise ValueError(f"{path}: unsupported format/version")
    records = pack["records"]
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
        raise ValueError(f"{path}: records must contain 1–{MAX_RECORDS} entries")
    for index, record in enumerate(records):
        validate_record(record, index)
    print(f"OK {path}: {len(records)} record(s); factual/privacy review is still required")


def main():
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        paths = sorted(Path("community-contributions/packs").glob("*.json"))
    if not paths:
        print("No knowledge pack JSON files found; nothing to validate.")
        return 0
    failed = False
    for path in paths:
        try:
            validate_file(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            print(f"ERROR {path}: {error}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
