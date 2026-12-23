#!/usr/bin/env python3
"""Build local Pseudo-AI exact-recall memories from a completed evaluation pass.

Only 4/5 of eligible rows are used for memory. A deterministic fifth remains
outside the generated memory. All public benchmark suites in the completed
46-suite pass are eligible for local-only memory per task direction, including
license-metadata uncertainty. This is not a rights-clearance finding; original
license identifiers are recorded and raw questions/labels are not redistributed.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_RECORDS = 512
MAX_BYTES = 2 * 1024 * 1024
MAX_QUERY_BYTES = 4 * 1024
MAX_ANSWER_BYTES = 24 * 1024
KNOWN_DEV = ROOT / "eval/development-corpora/pseudo-ai-public-benchmark-training-2026-12-14/questions.jsonl"
KNOWN_DEV_SHA256 = "7102f0843fa19825418871e13e892b4c43cf68cfe0f83d4d30655218f9645b64"
# Informational provenance only; this former allowlist no longer filters local
# memory eligibility after the user's explicit instruction to include all public suites.
PREVIOUSLY_ALLOWLISTED_LICENSES = {
    "MIT", "MIT (MATH)", "Apache-2.0", "CC-BY-4.0", "CC-BY-SA-4.0",
    "CC-BY-SA-3.0", "CC-BY-NC-3.0", "CC-BY-NC-4.0", "AFL-3.0",
}
KNOWN_LICENSE_UNCERTAINTY_SUITES = {"openbookqa", "piqa", "winogrande", "hellaswag"}
MC = {
    "mmlu", "mmlu_pro", "arc_easy", "arc_challenge", "openbookqa",
    "commonsenseqa", "qasc", "sciq", "piqa", "siqa", "winogrande",
    "hellaswag", "truthfulqa_mc1", "copa", "logiqa_agieval", "race",
    "anli_r3", "mnli", "xnli_en", "cb", "aqua_rat", "bbh_tracking", "sst2",
    "imdb", "ag_news", "medmcqa",
}
YESNO = {"boolq", "rte", "wnli", "wic", "mrpc", "qqp", "qnli", "paws"}
NUMBER = {"gsm8k", "drop", "svamp"}
CONTAINS = {"triviaqa", "squad", "hotpotqa"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm(text: str) -> str:
    """Match GenerationMemory::normalize_query exactly."""
    return " ".join(text.strip().lower().split()).rstrip("?.").strip()


def exposure_norm(text: str) -> str:
    """Looser key only for matching old prompts with changed final instructions."""
    lines = [line.strip() for line in text.strip().lower().splitlines() if line.strip()]
    # Prompt-builder revisions sometimes differ only in their final response
    # instruction. Strip that line for prior-development exposure checks.
    instruction = re.compile(
        r"^(?:answer|reply)\s+(?:with|using|only|yes|no|briefly|the)\b|"
        r"^give\s+(?:the\s+)?(?:final|numeric|short)\b"
    )
    if len(lines) > 1 and instruction.search(lines[-1]):
        lines.pop()
    return norm(" ".join(lines))


def truthy_int(gold):
    if isinstance(gold, bool):
        return int(gold)
    if isinstance(gold, (int, float)):
        return int(gold)
    raise ValueError("expected numeric/bool gold label")


def answer_for(name, gold):
    if name in {"mnli", "xnli_en"}:
        labels = ("entailment", "neutral", "contradiction")
        i = truthy_int(gold)
        if not 0 <= i < len(labels):
            raise ValueError("NLI label outside supported range")
        return labels[i]
    if name in MC:
        i = truthy_int(gold)
        if not 0 <= i < 20:
            raise ValueError("choice label outside supported range")
        return chr(65 + i) + "."
    if name in YESNO:
        return "yes" if truthy_int(gold) == 1 else "no"
    if name == "bbh_boolean":
        return "True" if truthy_int(gold) == 1 else "False"
    if name in NUMBER:
        if isinstance(gold, bool) or not isinstance(gold, (int, float)):
            raise ValueError("numeric suite has non-numeric gold")
        return format(gold, ".15g") if isinstance(gold, float) else str(gold)
    if name in {"math", "aime24"}:
        if not isinstance(gold, str):
            raise ValueError("math gold is not text")
        return gold
    if name == "lambada":
        if not isinstance(gold, str):
            raise ValueError("word gold is not text")
        return gold
    if name in CONTAINS:
        vals = gold if isinstance(gold, list) else [gold]
        for val in vals:
            if isinstance(val, str) and val.strip():
                return val.strip()
        raise ValueError("no usable reference alias")
    if name == "humaneval":
        if isinstance(gold, dict):
            for key in ("canonical_solution", "code", "solution"):
                value = gold.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        raise ValueError("HumanEval reference implementation not found")
    if name == "mbpp":
        if isinstance(gold, dict):
            for key in ("code", "canonical_solution", "solution"):
                value = gold.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        raise ValueError("MBPP reference implementation not found")
    raise ValueError("no approved answer mapping for suite")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path, help="completed first-pass JSON receipts")
    ap.add_argument("--out-dir", required=True, type=Path, help="external local-only output directory")
    ap.add_argument("--train-folds", type=int, default=4,
                    help="number of five deterministic case-id folds used for training (default 4/5)")
    args = ap.parse_args()
    source = args.input.resolve(strict=True)
    out = args.out_dir.expanduser().resolve()
    if out == ROOT or ROOT in out.parents:
        ap.error("--out-dir must be outside the worktree/training tree")
    if any(part in {"training", "development-corpora", "train"} for part in out.parts):
        ap.error("--out-dir appears to be a training/development corpus path")
    if args.train_folds < 1 or args.train_folds > 4:
        ap.error("--train-folds must be 1..4 so at least one fold remains untrained")

    data = json.loads(source.read_text(encoding="utf-8"))
    results = data.get("results", [])
    known_raw = KNOWN_DEV.read_bytes()
    if sha(known_raw) != KNOWN_DEV_SHA256:
        ap.error("known development-question archive checksum does not match its manifest")
    known_by_suite = defaultdict(set)
    known_prompt_norms = set()
    for line in known_raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        known_by_suite[row.get("benchmark", "")].add(row.get("row_index"))
        if isinstance(row.get("prompt"), str):
            known_prompt_norms.add(exposure_norm(row["prompt"]))

    out.mkdir(parents=True, exist_ok=True)
    receipt_bytes = source.read_bytes()
    manifest = {
        "format": "synthexis-pseudo-ai-first-pass-generation-memory-v1",
        "source_receipt_path": str(source),
        "source_receipt_sha256": sha(receipt_bytes),
        "training_mode": "local exact normalized-query generation memory; no weight updates",
        "label_origin": "public benchmark reference labels from first-pass rows; not model-generated outputs",
        "source_policy": "all public benchmark suites included for local-only memory per user direction; this is not a rights-clearance finding and raw question/label data are not redistributed",
        "license_handling": {
            "previously_allowlisted_identifiers": sorted(PREVIOUSLY_ALLOWLISTED_LICENSES),
            "known_uncertainty_suites": sorted(KNOWN_LICENSE_UNCERTAINTY_SUITES),
            "eligibility_rule": "license metadata do not filter local memory eligibility; reported identifiers and uncertainty flags remain recorded per suite",
            "public_availability_note": "public availability is not represented as rights-free; this local run does not redistribute raw questions or labels",
        },
        "partition_policy": {
            "train_folds": args.train_folds, "total_folds": 5,
            "assignment": "case id modulo 5; duplicate normalized prompts share the most conservative role",
            "heldout_role": "not included in the new pass-1-derived memory; prior or external exposure is not ruled out",
            "known_prior_development_archive": str(KNOWN_DEV),
            "known_prior_development_sha256": KNOWN_DEV_SHA256,
            "known_prior_development_records": 120,
        },
        "limits": {"max_records_per_suite": MAX_RECORDS, "max_memory_bytes": MAX_BYTES,
                   "max_query_bytes": MAX_QUERY_BYTES, "max_answer_bytes": MAX_ANSWER_BYTES},
        "verifier_score": 1.0,
        "verifier_score_meaning": "reference label treated as authoritative for this local repeat; no independent model verifier",
        "suites": [],
    }

    for result in results:
        name = result.get("benchmark", "unknown")
        license_name = result.get("license", "")
        cases = result.get("cases", [])
        entry = {
            "benchmark": name, "dataset": result.get("dataset"), "config": result.get("config"),
            "split": result.get("split"), "license": license_name,
            "license_provenance": {
                "reported_identifier": license_name or None,
                "matches_previous_allowlist": license_name in PREVIOUSLY_ALLOWLISTED_LICENSES,
                "known_uncertainty_suite": name in KNOWN_LICENSE_UNCERTAINTY_SUITES,
                "local_memory_policy": "included_by_user_direction; not a rights-clearance finding",
            },
            "first_pass_n": result.get("n"), "first_pass_correct": result.get("correct"),
            "case_rows_seen": len(cases), "memory_file": None, "memory_sha256": None,
            "accepted": 0, "skipped": {}, "trained_row_indices": [],
            "trained_case_ids": [], "row_roles": [], "partition_counts": {},
        }
        if not cases:
            entry["skipped"] = {"no_case_receipts": 1}
            manifest["suites"].append(entry)
            continue

        # Group identical prompts so duplicates cannot straddle training and holdout.
        roles_by_norm = {}
        case_norms = {}
        for pos, case in enumerate(cases):
            prompt = case.get("prompt", "")
            normalized = exposure_norm(prompt) if isinstance(prompt, str) else ""
            case_norms[pos] = normalized
            row_index = case.get("global_row_index")
            case_id = int(case.get("id", pos))
            known = normalized in known_prompt_norms or row_index in known_by_suite.get(name, set())
            role = ("known_prior_development_overlap" if known else
                    "new_training" if case_id % 5 < args.train_folds else "within_run_holdout")
            old = roles_by_norm.get(normalized)
            priority = {"new_training": 0, "within_run_holdout": 1, "known_prior_development_overlap": 2}
            if old is None or priority[role] > priority.get(old, 0):
                roles_by_norm[normalized] = role

        row_roles = []
        for pos, case in enumerate(cases):
            row_roles.append({"case_id": case.get("id", pos),
                              "global_row_index": case.get("global_row_index"),
                              "prompt_sha256": case.get("prompt_sha256"),
                              "role": roles_by_norm.get(case_norms[pos], "unknown")})
        entry["row_roles"] = row_roles
        entry["partition_counts"] = dict(Counter(x["role"] for x in row_roles))

        accepted, skips = [], Counter()
        candidates = defaultdict(list)
        for pos, case in enumerate(cases):
            question = case.get("prompt")
            if not isinstance(question, str) or not question.strip():
                skips["missing_question"] += 1
                continue
            qbytes = len(question.encode("utf-8"))
            if qbytes > MAX_QUERY_BYTES:
                skips["query_over_4096_bytes"] += 1
                continue
            exposure_key = case_norms[pos]
            role = roles_by_norm.get(exposure_key, "unknown")
            if role != "new_training":
                skips[role] += 1
                continue
            try:
                answer = answer_for(name, case.get("gold"))
            except Exception:
                skips["reference_unavailable_or_unmapped"] += 1
                continue
            abytes = len(answer.encode("utf-8"))
            if not answer.strip() or abytes > MAX_ANSWER_BYTES:
                skips["answer_empty_or_over_24576_bytes"] += 1
                continue
            normalized = norm(question)
            if not normalized:
                skips["empty_normalized_query"] += 1
                continue
            candidates[normalized].append({
                "question": question, "answer": answer, "pos": pos,
                "row_index": case.get("global_row_index"),
                "case_id": case.get("id", pos),
                "cost": qbytes + len(normalized.encode("utf-8")) + abytes + 256,
            })

        estimated = 0
        for normalized, rows in candidates.items():
            if len({row["answer"] for row in rows}) > 1:
                skips["conflicting_duplicate_label"] += len(rows)
                continue
            if len(rows) > 1:
                skips["duplicate_same_label"] += len(rows) - 1
            row = rows[0]
            answer, question, cost = row["answer"], row["question"], row["cost"]
            if len(accepted) >= MAX_RECORDS:
                skips["memory_record_cap"] += 1
                continue
            if estimated + cost > MAX_BYTES:
                skips["memory_byte_cap"] += 1
                continue
            accepted.append({"question": question, "normalized_query": normalized,
                             "answer": answer, "source": "other",
                             "verifier_score": 1.0, "reinforcements": 1})
            estimated += cost
            entry["trained_row_indices"].append(row["row_index"])
            entry["trained_case_ids"].append(row["case_id"])

        entry["accepted"] = len(accepted)
        entry["skipped"] = dict(skips)
        if accepted:
            memory = {"version": 1, "entries": accepted}
            mempath = out / f"{name}.json"
            raw = json.dumps(memory, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            mempath.write_bytes(raw)
            entry["memory_file"] = str(mempath)
            entry["memory_sha256"] = sha(raw)
        manifest["suites"].append(entry)

    raw_manifest = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
    (out / "manifest.json").write_bytes(raw_manifest)
    print(json.dumps({
        "manifest": str(out / "manifest.json"),
        "source_receipt_sha256": manifest["source_receipt_sha256"],
        "suites": len(manifest["suites"]),
        "memory_files": sum(bool(x["memory_file"]) for x in manifest["suites"]),
        "accepted_records": sum(x["accepted"] for x in manifest["suites"]),
        "without_memory_file": [x["benchmark"] for x in manifest["suites"] if not x["memory_file"]],
        "license_uncertainty_suites_included": [
            x["benchmark"] for x in manifest["suites"]
            if x["license_provenance"]["known_uncertainty_suite"]
        ],
    }, indent=2))

if __name__ == "__main__":
    main()
