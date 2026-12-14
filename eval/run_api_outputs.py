#!/usr/bin/env python3
"""Run a JSONL task manifest through a local OpenAI-compatible chat API."""
import argparse
import json
import time
import urllib.error
import urllib.request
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="task manifest JSONL")
    parser.add_argument("--out", required=True, help="outputs JSONL")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765/v1")
    parser.add_argument("--model", default="orion-synthexis-pseudo")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--resume", action="store_true",
                        help="append to an existing output and skip completed task ids")
    args = parser.parse_args(argv)

    tasks = read_jsonl(args.tasks)
    ids = [task.get("id") if isinstance(task, dict) else None for task in tasks]
    if any(not isinstance(task_id, str) for task_id in ids) or len(set(ids)) != len(ids):
        parser.error("task manifest must have unique string ids")
    if any(not isinstance(task.get("prompt"), str) for task in tasks):
        parser.error("every task must have a string prompt")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if args.resume and out_path.exists():
        for row in read_jsonl(out_path):
            task_id = row.get("id") if isinstance(row, dict) else None
            if not isinstance(task_id, str) or task_id in existing:
                parser.error("existing output rows need unique string ids")
            existing[task_id] = row
        extras = sorted(set(existing) - set(ids))
        if extras:
            parser.error("existing output has ids outside this task manifest: " + ", ".join(extras[:5]))

    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    pending = [task for task in tasks if task["id"] not in existing]
    mode = "a" if args.resume and out_path.exists() else "w"
    start = time.monotonic()
    with out_path.open(mode, encoding="utf-8") as output_file:
        for number, task in enumerate(pending, 1):
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": task["prompt"]}],
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "stream": False,
                "cascade": True,
                "session_state": False,
            }
            request = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            before = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=args.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"{task['id']}: API request failed: {exc}") from exc
            try:
                choice = result["choices"][0]
                message = choice.get("message", {})
                text = message.get("content")
                if not isinstance(text, str):
                    raise ValueError("assistant content is not a string")
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise RuntimeError(f"{task['id']}: invalid chat completion response: {exc}") from exc
            attribution = result.get("orion_synthexis", {})
            row = {
                "id": task["id"],
                "output": text,
                "model": args.model,
                "tier": attribution.get("tier"),
                "mechanism": attribution.get("mechanism"),
                "latency_seconds": round(time.monotonic() - before, 3),
            }
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            output_file.flush()
            if number == 1 or number % 10 == 0 or number == len(pending):
                elapsed = time.monotonic() - start
                print(f"{number}/{len(pending)} {task['id']} "
                      f"({elapsed:.1f}s total; {row['latency_seconds']:.3f}s this task; "
                      f"tier={row['tier']}, mechanism={row['mechanism']})", flush=True)

    print(f"Wrote {len(existing) + len(pending)} outputs to {out_path}")
    print(f"Endpoint: {endpoint}; model={args.model}; one prompt per stateless request")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
