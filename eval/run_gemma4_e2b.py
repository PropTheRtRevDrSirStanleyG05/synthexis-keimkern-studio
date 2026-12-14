#!/usr/bin/env python3
"""Generate deterministic held-out outputs with the pinned Gemma 4 E2B checkpoint.

This runner measures google/gemma-4-E2B-it only. It is not a proxy for the
larger Gemma 4 31B model. Requires PyTorch and Transformers 5.x.
"""
import argparse
import json
import time
from pathlib import Path

MODEL_ID = "google/gemma-4-E2B-it"
MODEL_REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"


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


def load_completed(path):
    rows = read_jsonl(path)
    completed = {}
    for row in rows:
        task_id = row.get("id") if isinstance(row, dict) else None
        if not isinstance(task_id, str) or task_id in completed:
            raise ValueError(f"{path}: existing output rows need unique string ids")
        completed[task_id] = row
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", required=True, help="held-out task manifest JSONL")
    parser.add_argument("--out", required=True, help="Gemma output JSONL")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model id")
    parser.add_argument("--revision", default=MODEL_REVISION,
                        help="Hugging Face commit SHA (default pins the checked checkpoint)")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--resume", action="store_true",
                        help="append to an existing output and skip completed task ids")
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or args.threads < 1:
        parser.error("--max-new-tokens and --threads must be positive")

    tasks = read_jsonl(args.tasks)
    ids = [task.get("id") if isinstance(task, dict) else None for task in tasks]
    if any(not isinstance(task_id, str) for task_id in ids) or len(set(ids)) != len(ids):
        parser.error("task manifest must have unique string ids")
    if any(not isinstance(task.get("prompt"), str) for task in tasks):
        parser.error("every task must have a string prompt")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(out_path) if args.resume and out_path.exists() else {}
    task_ids = set(ids)
    extras = sorted(set(completed) - task_ids)
    if extras:
        parser.error("existing output has ids outside this task manifest: " + ", ".join(extras[:5]))

    import torch
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype="auto",
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.eval()

    mode = "a" if args.resume and out_path.exists() else "w"
    pending = [task for task in tasks if task["id"] not in completed]
    start = time.monotonic()
    with out_path.open(mode, encoding="utf-8") as output_file:
        for number, task in enumerate(pending, 1):
            messages = [{"role": "user", "content": task["prompt"]}]
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=False,
            )
            inputs = {key: value.to("cpu") for key, value in inputs.items()
                      if isinstance(value, torch.Tensor)}
            prompt_tokens = int(inputs["input_ids"].shape[-1])
            before = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            new_tokens = generated[0, prompt_tokens:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            row = {
                "id": task["id"],
                "output": text,
                "model": args.model,
                "revision": args.revision,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": int(new_tokens.numel()),
                "latency_seconds": round(time.monotonic() - before, 3),
            }
            output_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            output_file.flush()
            if number == 1 or number % 10 == 0 or number == len(pending):
                elapsed = time.monotonic() - start
                print(f"{number}/{len(pending)} {task['id']} "
                      f"({elapsed:.1f}s total; {row['latency_seconds']:.2f}s this task)",
                      flush=True)

    print(f"Wrote {len(completed) + len(pending)} outputs to {out_path}")
    print(f"Model: {args.model}@{args.revision}; greedy decoding; "
          f"max_new_tokens={args.max_new_tokens}; CPU; {args.threads} threads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
