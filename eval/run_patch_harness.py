#!/usr/bin/env python3
"""Patch harness for Synthexis KeimKern Studio procedural eval tasks.

Applies a model's proposed one-line replacement to each code_patch task,
compiles the patched function together with the task's assertions, runs it,
and reports exact pass/fail counts per task.

Why rustc single-file instead of a disposable cargo project: every patch
task is a single self-contained function with no dependencies, so cargo
would add project scaffolding + registry/lockfile work per task for zero
extra checking power. `rustc --edition=2021` on one file (function +
`fn main` wrapping the assertions; a failed assert panics -> non-zero exit)
is the same compiler checking the same code, several times faster, and
trivially disposable (one temp dir per run, deleted afterwards).

Inputs:
  --tasks    JSONL from gen_tasks.py (only family=code_patch rows are run;
             other families are reported as skipped)
  --outputs  JSONL of model outputs, one per line:
             {"id": "<task id>", "patch": "<exactly one replacement line>"}
             ("replacement_line" or "output" are accepted instead of "patch")

A patch that is empty or contains a newline violates the constrained
format and fails without compiling. A missing output fails as "missing".
Unknown output ids are reported, not silently dropped.

Exit code: 0 if every patch task passed, 1 otherwise, 2 on usage/IO error.

Self-test receipts (gold patches pass, no-op/buggy patches fail):
  python3 eval/gen_tasks.py --split heldout --count 160 --out eval/heldout_tasks.jsonl
  python3 -c 'import json; [print(json.dumps({"id":r["id"],"patch":r["gold_patch"]}))
              for r in map(json.loads, open("eval/heldout_tasks.jsonl"))
              if r["family"]=="code_patch"]' > /tmp/gold.jsonl
  python3 eval/run_patch_harness.py --tasks eval/heldout_tasks.jsonl --outputs /tmp/gold.jsonl
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}")
    return rows


def extract_patch(row):
    for key in ("patch", "replacement_line", "output"):
        if key in row and row[key] is not None:
            return str(row[key])
    return None


def run_one(task, patch, workdir, timeout):
    """Return (status, detail). status in pass/fail/timeout/format_error/missing."""
    if patch is None:
        return "missing", "no model output for this task id"
    patch = patch.rstrip("\n")
    if not patch.strip():
        return "format_error", "empty patch"
    if "\n" in patch.strip():
        return "format_error", "patch is not exactly one line"
    lines = task["buggy_code"].split("\n")
    line_no = int(task["line_number"])
    if not 1 <= line_no <= len(lines):
        return "format_error", f"task line_number {line_no} out of range"
    lines[line_no - 1] = patch
    source = "\n".join(lines) + "\n\nfn main() {\n" + task["test_code"] + "\n}\n"

    task_dir = os.path.join(workdir, task["id"].replace("/", "_"))
    os.makedirs(task_dir, exist_ok=True)
    src = os.path.join(task_dir, "task.rs")
    exe = os.path.join(task_dir, "task_bin")
    with open(src, "w", encoding="utf-8") as fh:
        fh.write(source)
    rustc = shutil.which("rustc") or os.path.expanduser("~/.cargo/bin/rustc")
    try:
        comp = subprocess.run(
            [rustc, "--edition=2021", "-C", "opt-level=0",
             "-A", "warnings", "-o", exe, src],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", f"rustc exceeded {timeout}s"
    except FileNotFoundError:
        return "fail", "rustc not found (set PATH to include ~/.cargo/bin)"
    if comp.returncode != 0:
        first = (comp.stderr.strip().splitlines() or ["compile error"])[0]
        return "fail", f"compile error: {first[:200]}"
    try:
        run = subprocess.run([exe], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", f"test run exceeded {timeout}s"
    if run.returncode != 0:
        err_lines = run.stderr.strip().splitlines()
        tail = next((l for l in err_lines if "assertion" in l or "panicked" in l),
                    err_lines[-1] if err_lines else "assertion failed")
        return "fail", f"test failed: {tail[:200]}"
    return "pass", "all assertions passed"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", required=True, help="tasks JSONL (gen_tasks.py output)")
    ap.add_argument("--outputs", required=True, help="model outputs JSONL (id + patch)")
    ap.add_argument("--timeout", type=float, default=10.0,
                    help="per-task timeout in seconds, applied to compile and to run")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel rustc workers (subprocesses release the GIL)")
    ap.add_argument("--json", action="store_true",
                    help="also print a machine-readable JSON summary as the last line")
    args = ap.parse_args(argv)

    tasks = load_jsonl(args.tasks)
    outputs = load_jsonl(args.outputs)
    patch_tasks = [t for t in tasks if t.get("family") == "code_patch"]
    skipped = len(tasks) - len(patch_tasks)
    by_id = {}
    for row in outputs:
        if "id" in row:
            by_id[row["id"]] = extract_patch(row)
    task_ids = {t["id"] for t in patch_tasks}
    unknown = sorted(set(by_id) - task_ids)

    results = {}
    with tempfile.TemporaryDirectory(prefix="keimkern-patch-eval-") as workdir:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(run_one, t, by_id.get(t["id"]), workdir, args.timeout): t
                       for t in patch_tasks}
            for fut in concurrent.futures.as_completed(futures):
                task = futures[fut]
                results[task["id"]] = fut.result()

    counts = {}
    for task in patch_tasks:  # stable task order in the report
        status, detail = results[task["id"]]
        counts[status] = counts.get(status, 0) + 1
        print(f"{status.upper():13s} {task['id']}  ({task.get('template', '?')})  {detail}")
    passed = counts.get("pass", 0)
    total = len(patch_tasks)
    print(f"\nPatch tasks: {passed}/{total} passed "
          f"({', '.join(f'{k}={v}' for k, v in sorted(counts.items())) or 'none'})")
    print(f"Skipped non-patch tasks: {skipped}")
    if unknown:
        print(f"Unknown output ids (ignored): {', '.join(unknown)}")
    if args.json:
        print(json.dumps({"passed": passed, "total": total, "counts": counts,
                          "skipped_non_patch": skipped, "unknown_ids": unknown,
                          "results": {tid: s for tid, (s, _) in results.items()}}))
    return 0 if total and passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
