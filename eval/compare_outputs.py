#!/usr/bin/env python3
"""Compare two model-output JSONL files on the same procedural task manifest.

Each output row is {"id": "...", "output": "..."}; `text` is accepted as
an alias. For code_patch tasks, `patch` is also accepted, but patches are
reported unscored here and must be run through run_patch_harness.py.
"""
import argparse
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def load_outputs(path, task_ids):
    outputs = {}
    for row in read_jsonl(path):
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(f"{path}: each output row must have a string id")
        task_id = row["id"]
        if task_id not in task_ids:
            raise ValueError(f"{path}: unknown task id {task_id!r}")
        if task_id in outputs:
            raise ValueError(f"{path}: duplicate output for task id {task_id!r}")
        value = row.get("output", row.get("text", row.get("patch")))
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{path}: output for {task_id!r} must be a string")
        outputs[task_id] = value
    return outputs


def score(task, output):
    if task.get("family") == "code_patch":
        return None
    if output is None:
        return False
    if task.get("family") == "tool_call":
        try:
            return json.loads(output.strip()) == task.get("answer_json")
        except json.JSONDecodeError:
            return False
    return output.strip() == str(task.get("answer", "")).strip()


def wilson(correct, total, z=1.959963984540054):
    if total == 0:
        return None
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]


def sign_test_pvalue(local_wins, target_wins):
    """Exact two-sided binomial sign-test p-value over discordant pairs."""
    trials = local_wins + target_wins
    if trials == 0:
        return None
    tail = min(local_wins, target_wins)
    numerator = sum(math.comb(trials, k) for k in range(tail + 1))
    probability = Decimal(numerator) / (Decimal(2) ** trials)
    return min(1.0, float(2 * probability))


def compare(tasks, local_outputs, target_outputs):
    families = {}
    for task in tasks:
        family = task.get("family", "unknown")
        if family not in families:
            families[family] = {
                "scored": 0, "unscored": 0,
                "local_correct": 0, "target_correct": 0,
                "local_missing": 0, "target_missing": 0,
                "local_wins": 0, "ties": 0, "target_wins": 0,
            }
        row = families[family]
        if family == "code_patch":
            row["unscored"] += 1
            continue
        row["scored"] += 1
        task_id = task["id"]
        local_output = local_outputs.get(task_id)
        target_output = target_outputs.get(task_id)
        local_ok = score(task, local_output)
        target_ok = score(task, target_output)
        row["local_correct"] += int(local_ok)
        row["target_correct"] += int(target_ok)
        row["local_missing"] += int(task_id not in local_outputs or local_output is None)
        row["target_missing"] += int(task_id not in target_outputs or target_output is None)
        if local_ok and not target_ok:
            row["local_wins"] += 1
        elif target_ok and not local_ok:
            row["target_wins"] += 1
        else:
            row["ties"] += 1

    summary = {"families": families}
    aggregate = Counter()
    for row in families.values():
        for key in ("scored", "local_correct", "target_correct", "local_missing",
                    "target_missing", "local_wins", "ties", "target_wins"):
            aggregate[key] += row[key]
    summary["overall"] = dict(aggregate)
    summary["overall"]["local_accuracy"] = (
        aggregate["local_correct"] / aggregate["scored"] if aggregate["scored"] else None
    )
    summary["overall"]["target_accuracy"] = (
        aggregate["target_correct"] / aggregate["scored"] if aggregate["scored"] else None
    )
    summary["overall"]["local_wilson_95"] = wilson(aggregate["local_correct"], aggregate["scored"])
    summary["overall"]["target_wilson_95"] = wilson(aggregate["target_correct"], aggregate["scored"])
    summary["overall"]["sign_test_p_two_sided"] = sign_test_pvalue(
        aggregate["local_wins"], aggregate["target_wins"]
    )
    return summary


def render_markdown(result, local_label, target_label):
    out = [f"# Matched-task comparison: {local_label} vs {target_label}", "",
           "Same task IDs and reference answers are used for both output files. Missing outputs count as incorrect and are reported. Code patches are unscored here; run both patch sets through `run_patch_harness.py`.", "",
           "| Family | Scored | Local correct | Target correct | Local wins | Ties | Target wins | Local missing | Target missing |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for family, row in sorted(result["families"].items()):
        out.append(f"| {family} | {row['scored']} | {row['local_correct']} | {row['target_correct']} | {row['local_wins']} | {row['ties']} | {row['target_wins']} | {row['local_missing']} | {row['target_missing']} |")
    overall = result["overall"]
    def pct(value):
        return "—" if value is None else f"{value:.1%}"
    def ci(value):
        return "—" if value is None else f"[{value[0]:.1%}, {value[1]:.1%}]"
    pvalue = overall["sign_test_p_two_sided"]
    pvalue_text = "—" if pvalue is None else f"{pvalue:.3g}"
    out.extend(["", f"**Overall exact match:** local {pct(overall['local_accuracy'])}; {target_label} {pct(overall['target_accuracy'])}.",
                f"**Wilson 95% intervals:** local {ci(overall['local_wilson_95'])}; {target_label} {ci(overall['target_wilson_95'])}.",
                f"**Paired outcomes:** local wins {overall['local_wins']}, ties {overall['ties']}, target wins {overall['target_wins']}; exact two-sided sign-test p = {pvalue_text}.",
                "", "Intervals and paired test summarize this fixed task set; they do not establish broad real-world superiority. Pin model/checkpoint, prompt, decoding, and tool access for any published comparison."])
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", required=True, help="one shared task manifest JSONL")
    parser.add_argument("--local", required=True, help="local model outputs JSONL")
    parser.add_argument("--target", required=True, help="comparator outputs JSONL")
    parser.add_argument("--local-label", default="Synthexis KeimKern")
    parser.add_argument("--target-label", default="Gemma 4 31B")
    parser.add_argument("--out", help="write Markdown report to this path; otherwise print it")
    args = parser.parse_args(argv)
    try:
        tasks = read_jsonl(args.tasks)
        ids = [task.get("id") for task in tasks]
        if any(not isinstance(task_id, str) for task_id in ids) or len(set(ids)) != len(ids):
            raise ValueError("task manifest must have unique string ids")
        task_ids = set(ids)
        local_outputs = load_outputs(args.local, task_ids)
        target_outputs = load_outputs(args.target, task_ids)
        report = render_markdown(compare(tasks, local_outputs, target_outputs),
                                 args.local_label, args.target_label)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
