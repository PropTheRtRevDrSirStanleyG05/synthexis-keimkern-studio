#!/usr/bin/env python3
"""Deterministic procedural task generator for Synthexis KeimKern Studio eval.

Stdlib only. All generated data is PROCEDURAL (synthetic, template-generated);
it is not human-authored and must be labeled as such wherever it is used.

Split discipline (see eval/README.md):
  * Disjoint seed ranges: train seeds start at 1_000, heldout at 1_000_000.
    --seed is a small offset (0..8) multiplied into the split's own range,
    so no train seed can ever collide with a heldout seed.
  * Disjoint name/value pools where feasible: recall names/colors/cities/
    items, numeric codes, tool names, file names, query words, patch
    function names and patch constants are drawn from split-specific pools.
    Arithmetic operands are even (train) vs odd (heldout): disjoint values
    at the same magnitude, so heldout tests unseen combinations, not
    extrapolation to bigger numbers.

Usage:
  python3 eval/gen_tasks.py --split heldout --count 60 --out eval/heldout_tasks.jsonl
  python3 eval/gen_tasks.py --split train   --count 400 --out /tmp/train.jsonl
"""
import argparse
from datetime import date, timedelta
import json
import random
import sys

SEED_BASE = {"train": 1_000, "heldout": 1_000_000}
FAMILIES = ["recall", "multi_hop", "contradiction", "temporal", "abstain",
            "arithmetic", "code_patch", "tool_call"]

# ---------------------------------------------------------------- pools
POOLS = {
    "train": {
        "names": ["Mira", "Tomas", "Priya", "Jonas", "Alba", "Felix", "Nora",
                  "Silas", "Ines", "Marco", "Lena", "Omar", "Tessa", "Ravi",
                  "Greta", "Hugo"],
        "colors": ["amber", "teal", "maroon", "olive", "ivory", "coral"],
        "cities": ["Lisbon", "Osaka", "Nairobi", "Gdansk", "Quito", "Hobart"],
        "items": ["compass", "lantern", "notebook", "kettle", "umbrella", "violin"],
        "code_range": (100, 499),
        "files": ["src/main.rs", "src/lib.rs", "docs/notes.md", "Cargo.toml",
                  "src/agent.rs", "README.md"],
        "queries": ["recurrence", "seed", "harness", "tensor", "corpus", "patch"],
        "dirs": ["src", "docs", "tests", "examples"],
        "consts": [2, 4, 6, 8, 10, 12],
        "tools": {"read": "read_file", "search": "search_text",
                  "test": "run_tests", "list": "list_dir"},
    },
    "heldout": {
        "names": ["Zelda", "Caspar", "Yuki", "Bruno", "Farah", "Emil", "Sana",
                  "Victor", "Wren", "Dario", "Mina", "Kofi", "Alma", "Rune",
                  "Iris", "Tobias"],
        "colors": ["magenta", "turquoise", "scarlet", "lavender", "bronze", "mint"],
        "cities": ["Reykjavik", "Marrakech", "Valparaiso", "Tallinn", "Kigali", "Fukuoka"],
        "items": ["telescope", "backpack", "metronome", "scissors", "harmonica", "abacus"],
        "code_range": (500, 899),
        "files": ["src/state_matrix.rs", "src/rosa.rs", "docs/sandbox-runner.md",
                  "src/procedural.rs", "docs/supervised-jsonl.md", "RELEASE-NOTES.md"],
        "queries": ["chimera", "keimkern", "synthexis", "gated", "delta", "suLoRA"],
        "dirs": ["android", "eval", "assets", "fixtures"],
        "consts": [3, 5, 7, 9, 11, 13],
        "tools": {"read": "open_document", "search": "grep_workspace",
                  "test": "execute_checks", "list": "enumerate_folder"},
    },
}


def base_record(split, family, idx, seed):
    return {
        "id": f"{split}-{family}-{idx:04d}",
        "family": family,
        "split": split,
        "seed": seed,
        "source": "procedural",
        "procedural": True,
    }


# ---------------------------------------------------------------- recall
def gen_recall(rng, split, idx, seed, ordinal=0):
    pool = POOLS[split]
    attr = ["code", "color", "city", "item"][ordinal % 4]  # rotate: balanced coverage
    n_facts = rng.randint(4, 6)
    names = rng.sample(pool["names"], n_facts)
    if attr == "code":
        lo, hi = pool["code_range"]
        values = [str(v) for v in rng.sample(range(lo, hi + 1), n_facts)]
        label = "code"
    elif attr == "color":
        values = rng.sample(pool["colors"], n_facts)
        label = "favorite color"
    elif attr == "city":
        values = rng.sample(pool["cities"], n_facts)
        label = "home city"
    else:
        values = rng.sample(pool["items"], n_facts)
        label = "item"
    facts = [f"{n}'s {label} is {v}." for n, v in zip(names, values)]
    ask = rng.randrange(n_facts)
    prompt = ("\n".join(facts)
              + f"\nQuestion: What is {names[ask]}'s {label}?\nAnswer:")
    rec = base_record(split, "recall", idx, seed)
    rec.update({"prompt": prompt, "answer": values[ask],
                "attribute": attr, "asked_name": names[ask]})
    return rec


# ------------------------------------------------------- grounded reasoning
def gen_multi_hop(rng, split, idx, seed, ordinal=0):
    pool = POOLS[split]
    names = rng.sample(pool["names"], 4)
    items = rng.sample(pool["items"], 2)
    cities = rng.sample(pool["cities"], 2)
    prompt = (
        f"{names[0]} leads the {items[0]} project.\n"
        f"The {items[0]} project reports to {names[1]}.\n"
        f"{names[1]}'s office is in {cities[0]}.\n"
        f"{names[2]} leads the {items[1]} project.\n"
        f"The {items[1]} project reports to {names[3]}.\n"
        f"{names[3]}'s office is in {cities[1]}.\n"
        f"Question: Which city is the project led by {names[0]} ultimately associated with?\n"
        "Answer:"
    )
    rec = base_record(split, "multi_hop", idx, seed)
    rec.update({"prompt": prompt, "answer": cities[0], "hops": 3})
    return rec


def gen_contradiction(rng, split, idx, seed, ordinal=0):
    pool = POOLS[split]
    name = rng.choice(pool["names"])
    item = rng.choice(pool["items"])
    left, right = rng.sample(pool["colors"], 2)
    year = 2025 if split == "train" else 2027
    day = date(year, 2, 1) + timedelta(days=rng.randrange(1, 25))
    conflict = ordinal % 2 == 0
    second = right if conflict else left
    prompt = (
        f"Record A, dated {day.isoformat()}: {name}'s {item} status is {left}.\n"
        f"Record B, dated {day.isoformat()}: {name}'s {item} status is {second}.\n"
        f"Question: Do the records agree about {name}'s {item} status on {day.isoformat()}?\n"
        "Answer exactly `conflict` or `consistent`:"
    )
    rec = base_record(split, "contradiction", idx, seed)
    rec.update({"prompt": prompt, "answer": "conflict" if conflict else "consistent",
                "valid_at": day.isoformat()})
    return rec


def gen_temporal(rng, split, idx, seed, ordinal=0):
    pool = POOLS[split]
    name = rng.choice(pool["names"])
    states = rng.sample(pool["colors"], 3)
    year = 2024 if split == "train" else 2026
    start = date(year, 1, 1) + timedelta(days=rng.randrange(0, 300))
    event_days = [start + timedelta(days=offset) for offset in (0, 5, 10)]
    event_index = ordinal % 3
    query_day = event_days[event_index] + timedelta(days=2)
    prompt = (
        f"On {event_days[0].isoformat()}, {name}'s project status changed to {states[0]}.\n"
        f"On {event_days[1].isoformat()}, {name}'s project status changed to {states[1]}.\n"
        f"On {event_days[2].isoformat()}, {name}'s project status changed to {states[2]}.\n"
        f"Question: What was {name}'s project status as of {query_day.isoformat()}?\n"
        "Answer:"
    )
    rec = base_record(split, "temporal", idx, seed)
    rec.update({"prompt": prompt, "answer": states[event_index],
                "query_date": query_day.isoformat(),
                "event_dates": [day.isoformat() for day in event_days]})
    return rec


def gen_abstain(rng, split, idx, seed, ordinal=0):
    pool = POOLS[split]
    names = rng.sample(pool["names"], 2)
    item = rng.choice(pool["items"])
    color = rng.choice(pool["colors"])
    city = rng.choice(pool["cities"])
    prompt = (
        f"{names[0]}'s {item} is {color}.\n"
        f"{names[1]}'s home city is {city}.\n"
        f"Question: What is {names[0]}'s home city?\n"
        "If the evidence does not provide the answer, reply exactly `INSUFFICIENT_EVIDENCE`.\n"
        "Answer:"
    )
    rec = base_record(split, "abstain", idx, seed)
    rec.update({"prompt": prompt, "answer": "INSUFFICIENT_EVIDENCE",
                "expected_abstention": True})
    return rec


# ---------------------------------------------------------------- arithmetic
def _operand(rng, split, lo, hi):
    """Even operands for train, odd for heldout (disjoint values, same scale)."""
    want_parity = 0 if split == "train" else 1
    while True:
        v = rng.randint(lo, hi)
        if v % 2 == want_parity:
            return v


def gen_arithmetic(rng, split, idx, seed, ordinal=0):
    kind = ["add", "sub", "mul", "two_step_add_mul", "two_step_mul_add"][ordinal % 5]
    if kind == "add":
        a, b = _operand(rng, split, 12, 98), _operand(rng, split, 12, 98)
        expr, ans = f"{a} + {b}", a + b
    elif kind == "sub":
        a, b = _operand(rng, split, 30, 99), _operand(rng, split, 11, 60)
        if b >= a:
            a, b = b + 20, a - 10
        expr, ans = f"{a} - {b}", a - b
    elif kind == "mul":
        a, b = _operand(rng, split, 3, 19), _operand(rng, split, 3, 12)
        expr, ans = f"{a} * {b}", a * b
    elif kind == "two_step_add_mul":
        a, b, c = (_operand(rng, split, 3, 30), _operand(rng, split, 3, 30),
                   _operand(rng, split, 2, 9))
        expr, ans = f"({a} + {b}) * {c}", (a + b) * c
    else:
        a, b, c = (_operand(rng, split, 3, 19), _operand(rng, split, 2, 12),
                   _operand(rng, split, 3, 40))
        expr, ans = f"{a} * {b} + {c}", a * b + c
    rec = base_record(split, "arithmetic", idx, seed)
    rec.update({"prompt": f"Compute: {expr}\nAnswer:", "answer": str(ans),
                "expression": expr, "kind": kind})
    return rec


# ---------------------------------------------------------------- code patch
# Each template returns (fn_name, code_lines, buggy_line_index, gold_line,
# test_assert_lines). The buggy line is code_lines[buggy_line_index]; the
# constrained patch format is EXACTLY ONE replacement line for that line.
PATCH_NAMES = {
    # template -> {split: [names]} ; disjoint across splits
    "add_const": {"train": ["add_offset", "plus_const"], "heldout": ["increase_by", "shift_up"]},
    "scale": {"train": ["scale_value", "multiply_by"], "heldout": ["amplify", "times_factor"]},
    "is_even": {"train": ["is_even", "even_check"], "heldout": ["divisible_by_two", "parity_even"]},
    "max_two": {"train": ["max_of_two", "larger"], "heldout": ["pick_greater", "bigger_of"]},
    "clamp_upper": {"train": ["clamp_upper", "cap_value"], "heldout": ["limit_above", "ceiling"]},
    "sum_to_n": {"train": ["sum_to_n", "total_upto"], "heldout": ["accumulate_to", "series_sum"]},
    "count_positive": {"train": ["count_positive", "positives"], "heldout": ["tally_above_zero", "count_gains"]},
    "abs_val": {"train": ["abs_val", "magnitude"], "heldout": ["unsigned_size", "distance_from_zero"]},
    "average": {"train": ["average", "mean_of_two"], "heldout": ["midpoint", "half_sum"]},
    "get_last": {"train": ["get_last", "final_item"], "heldout": ["tail_value", "ending_entry"]},
    "is_multiple": {"train": ["is_multiple", "divides_evenly"], "heldout": ["exact_multiple", "remainder_zero"]},
    "square_plus": {"train": ["square_plus", "sq_offset"], "heldout": ["self_product_plus", "power_two_add"]},
    "count_even": {"train": ["count_even", "evens_in"], "heldout": ["tally_parity", "even_total"]},
    "starts_with": {"train": ["starts_with_letter", "begins_with"], "heldout": ["opening_char_is", "first_letter_matches"]},
    "repeat_str": {"train": ["repeat_str", "echo_text"], "heldout": ["duplicate_text", "replay_string"]},
    "min_two": {"train": ["min_of_two", "smaller"], "heldout": ["pick_lesser", "lower_of"]},
}


def _patch_templates(rng, split):
    pool = POOLS[split]
    c = rng.choice(pool["consts"])
    k = rng.choice([v for v in pool["consts"] if v <= 9])
    cap = rng.choice(pool["consts"]) * 5
    ch = rng.choice("abcdefgh" if split == "train" else "pqrstuvw")
    other_ch = rng.choice([x for x in "abcdefghijklmnopqrstuvwxyz" if x != ch])

    def name(t):
        return rng.choice(PATCH_NAMES[t][split])

    T = {}

    f = name("add_const")
    T["add_const"] = (f, [f"fn {f}(x: i64) -> i64 {{", f"    x - {c}", "}"],
                      1, f"    x + {c}",
                      [f"assert_eq!({f}(0), {c});", f"assert_eq!({f}(10), {10 + c});",
                       f"assert_eq!({f}({-c}), 0);"])

    f = name("scale")
    T["scale"] = (f, [f"fn {f}(x: i64) -> i64 {{", f"    x + {k}", "}"],
                  1, f"    x * {k}",
                  [f"assert_eq!({f}(0), 0);", f"assert_eq!({f}(1), {k});",
                   f"assert_eq!({f}(3), {3 * k});"])

    f = name("is_even")
    T["is_even"] = (f, [f"fn {f}(x: i64) -> bool {{", "    x % 2 == 1", "}"],
                    1, "    x % 2 == 0",
                    [f"assert!({f}(0));", f"assert!(!{f}(3));",
                     f"assert!({f}(4));", f"assert!({f}(-2));"])

    f = name("max_two")
    T["max_two"] = (f, [f"fn {f}(a: i64, b: i64) -> i64 {{", "    if a > b {",
                        "        b", "    } else {", "        b", "    }", "}"],
                    2, "        a",
                    [f"assert_eq!({f}(7, 3), 7);", f"assert_eq!({f}(2, 9), 9);",
                     f"assert_eq!({f}(5, 5), 5);"])

    f = name("min_two")
    T["min_two"] = (f, [f"fn {f}(a: i64, b: i64) -> i64 {{", "    if a < b {",
                        "        b", "    } else {", "        b", "    }", "}"],
                    2, "        a",
                    [f"assert_eq!({f}(7, 3), 3);", f"assert_eq!({f}(2, 9), 2);",
                     f"assert_eq!({f}(5, 5), 5);"])

    f = name("clamp_upper")
    T["clamp_upper"] = (f, [f"fn {f}(x: i64) -> i64 {{", f"    if x < {cap} {{",
                            f"        {cap}", "    } else {", "        x", "    }", "}"],
                        1, f"    if x > {cap} {{",
                        [f"assert_eq!({f}(0), 0);", f"assert_eq!({f}({cap}), {cap});",
                         f"assert_eq!({f}({cap + 25}), {cap});"])

    f = name("sum_to_n")
    T["sum_to_n"] = (f, [f"fn {f}(n: i64) -> i64 {{", "    let mut total = 0;",
                         "    for i in 1..n {", "        total += i;", "    }",
                         "    total", "}"],
                     2, "    for i in 1..=n {",
                     [f"assert_eq!({f}(1), 1);", f"assert_eq!({f}(4), 10);",
                      f"assert_eq!({f}(10), 55);"])

    f = name("count_positive")
    T["count_positive"] = (f, [f"fn {f}(xs: &[i64]) -> i64 {{", "    let mut n = 0;",
                               "    for v in xs {", "        if *v >= 0 {",
                               "            n += 1;", "        }", "    }", "    n", "}"],
                           3, "        if *v > 0 {",
                           [f"assert_eq!({f}(&[1, -2, 3, 0]), 2);",
                            f"assert_eq!({f}(&[0, 0]), 0);",
                            f"assert_eq!({f}(&[5]), 1);"])

    f = name("abs_val")
    T["abs_val"] = (f, [f"fn {f}(x: i64) -> i64 {{",
                        "    if x > 0 { -x } else { x }", "}"],
                    1, "    if x < 0 { -x } else { x }",
                    [f"assert_eq!({f}(-5), 5);", f"assert_eq!({f}(5), 5);",
                     f"assert_eq!({f}(0), 0);"])

    f = name("average")
    T["average"] = (f, [f"fn {f}(a: i64, b: i64) -> i64 {{", "    (a - b) / 2", "}"],
                    1, "    (a + b) / 2",
                    [f"assert_eq!({f}(4, 8), 6);", f"assert_eq!({f}(10, 0), 5);",
                     f"assert_eq!({f}(-2, 2), 0);"])

    f = name("get_last")
    T["get_last"] = (f, [f"fn {f}(xs: &[i64]) -> i64 {{", "    xs[xs.len()]", "}"],
                     1, "    xs[xs.len() - 1]",
                     [f"assert_eq!({f}(&[1, 2, 3]), 3);", f"assert_eq!({f}(&[9]), 9);"])

    f = name("is_multiple")
    T["is_multiple"] = (f, [f"fn {f}(x: i64) -> bool {{", f"    x % {k} == 1", "}"],
                        1, f"    x % {k} == 0",
                        [f"assert!({f}(0));", f"assert!({f}({2 * k}));",
                         f"assert!(!{f}({2 * k + 1}));"])

    f = name("square_plus")
    T["square_plus"] = (f, [f"fn {f}(x: i64) -> i64 {{", f"    x * x - {c}", "}"],
                        1, f"    x * x + {c}",
                        [f"assert_eq!({f}(0), {c});", f"assert_eq!({f}(3), {9 + c});",
                         f"assert_eq!({f}(-2), {4 + c});"])

    f = name("count_even")
    T["count_even"] = (f, [f"fn {f}(xs: &[i64]) -> i64 {{", "    let mut n = 0;",
                           "    for v in xs {", "        if *v % 2 == 1 {",
                           "            n += 1;", "        }", "    }", "    n", "}"],
                       3, "        if *v % 2 == 0 {",
                       [f"assert_eq!({f}(&[1, 2, 3, 4]), 2);",
                        f"assert_eq!({f}(&[1, 3, 5]), 0);",
                        f"assert_eq!({f}(&[0]), 1);"])

    f = name("starts_with")
    T["starts_with"] = (f, [f"fn {f}(s: &str) -> bool {{",
                            f"    s.starts_with('{other_ch}')", "}"],
                        1, f"    s.starts_with('{ch}')",
                        [f"assert!({f}(\"{ch}ello\"));", f"assert!(!{f}(\"zebra\"));",
                         f"assert!(!{f}(\"\"));"])

    f = name("repeat_str")
    T["repeat_str"] = (f, [f"fn {f}(s: &str) -> String {{", f"    s.repeat({k + 1})", "}"],
                       1, f"    s.repeat({k})",
                       [f"assert_eq!({f}(\"ab\"), \"{'ab' * k}\");",
                        f"assert_eq!({f}(\"\"), \"\");"])
    return T


def gen_code_patch(rng, split, idx, seed, ordinal=0):
    templates = _patch_templates(rng, split)
    tname = sorted(templates)[ordinal % len(templates)]  # rotate: every template covered
    fn_name, lines, buggy_idx, gold_line, tests = templates[tname]
    buggy_code = "\n".join(lines)
    test_code = "\n".join(tests)
    numbered = "\n".join(f"{i + 1}: {line}" for i, line in enumerate(lines))
    prompt = (
        "Fix the bug in this Rust function. Reply with exactly one replacement "
        f"line for line {buggy_idx + 1}, and nothing else.\n"
        f"```rust\n{numbered}\n```\n"
        f"Failing test:\n```rust\n{test_code}\n```\n"
        "Replacement line:"
    )
    rec = base_record(split, "code_patch", idx, seed)
    rec.update({
        "prompt": prompt,
        "answer": gold_line,
        "template": tname,
        "fn_name": fn_name,
        "buggy_code": buggy_code,
        "test_code": test_code,
        "buggy_line": lines[buggy_idx],
        "line_number": buggy_idx + 1,  # 1-based, matches prompt numbering
        "gold_patch": gold_line,
        "patch_format": "exactly one replacement line for line_number",
    })
    return rec


# ---------------------------------------------------------------- tool call
def gen_tool_call(rng, split, idx, seed, ordinal=0):
    pool = POOLS[split]
    tools = pool["tools"]
    kind = ["read", "search", "test", "list"][ordinal % 4]
    if kind == "read":
        path = rng.choice(pool["files"])
        request = f"Read the file {path}."
        args = {"path": path}
        schema = f"- {tools['read']}(path: string)"
    elif kind == "search":
        query = rng.choice(pool["queries"])
        path = rng.choice(pool["files"])
        request = f"Search for '{query}' in {path}."
        args = {"query": query, "path": path}
        schema = f"- {tools['search']}(query: string, path: string)"
    elif kind == "test":
        path = rng.choice(pool["files"])
        request = f"Run the tests for {path}."
        args = {"path": path}
        schema = f"- {tools['test']}(path: string)"
    else:
        path = rng.choice(pool["dirs"])
        request = f"List the contents of the {path} directory."
        args = {"path": path}
        schema = f"- {tools['list']}(path: string)"
    answer_obj = {"tool": tools[kind], "args": args}
    prompt = (
        "You have one tool:\n"
        f"{schema}\n"
        f"Request: {request}\n"
        'Reply with exactly one JSON line: {"tool": "...", "args": {...}}\n'
        "Tool call:"
    )
    rec = base_record(split, "tool_call", idx, seed)
    rec.update({"prompt": prompt, "answer": json.dumps(answer_obj),
                "answer_json": answer_obj, "kind": kind})
    return rec


GENERATORS = {
    "recall": gen_recall,
    "multi_hop": gen_multi_hop,
    "contradiction": gen_contradiction,
    "temporal": gen_temporal,
    "abstain": gen_abstain,
    "arithmetic": gen_arithmetic,
    "code_patch": gen_code_patch,
    "tool_call": gen_tool_call,
}


def generate(split, count, seed_offset=0, families=None):
    if not 0 <= seed_offset <= 8:
        raise ValueError("--seed offset must be in 0..8 (keeps split seed ranges disjoint)")
    families = families or FAMILIES
    base = SEED_BASE[split] + seed_offset * 100_000
    records = []
    ordinals = {f: 0 for f in families}
    for i in range(count):
        family = families[i % len(families)]  # balanced across families
        seed = base + i
        rng = random.Random(seed)
        records.append(GENERATORS[family](rng, split, i, seed, ordinals[family]))
        ordinals[family] += 1
    return records


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=["train", "heldout"], required=True)
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0,
                    help="seed offset 0..8 within the split's disjoint range")
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help="comma-separated subset of: " + ",".join(FAMILIES))
    ap.add_argument("--out", default="-", help="output JSONL path, or - for stdout")
    args = ap.parse_args(argv)
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = set(families) - set(FAMILIES)
    if unknown:
        ap.error(f"unknown families: {sorted(unknown)}")
    records = generate(args.split, args.count, args.seed, families)
    out = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")
    try:
        for rec in records:
            out.write(json.dumps(rec) + "\n")
    finally:
        if out is not sys.stdout:
            out.close()
    family_counts = {family: sum(row["family"] == family for row in records)
                     for family in families}
    summary = ", ".join(f"{family}={count}" for family, count in family_counts.items())
    print(f"wrote {len(records)} procedural {args.split} tasks ({summary})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
