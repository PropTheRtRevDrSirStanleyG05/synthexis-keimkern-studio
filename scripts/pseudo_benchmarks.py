#!/usr/bin/env python3
"""Benchmark the Pseudo-AI tier (only) on public LLM benchmarks.

Datasets are fetched as parquet from Hugging Face (public splits with
public labels only), cached outside the repo, sampled deterministically
(evenly spaced indices), and answered by examples/pseudo_bench_runner
(core/expert decline, so escalation = no Pseudo-AI answer). No training
on benchmark data; prompts are zero-shot.

Usage: pseudo_benchmarks.py [--n 500] [--only mmlu,gsm8k] [--fresh]
Combined (Pseudo + GGUF escalation, reported separately from Pseudo-only):
  pseudo_benchmarks.py --combined [/path/model.gguf] [--escalate-below 0.86]
  (--combined without a path uses $COMBINED_GGUF; declined/empty/low-
  confidence Pseudo answers escalate to the GGUF, tier "combined-gguf"
  counts as answered. Note structured MC confidence floors at 0.81, so
  the 0.86 default escalates those too; 0.80 keeps them Pseudo.)
Requires pyarrow. Results: docs/benchmarks/pseudo-benchmarks-<date>.json
(combined: docs/benchmarks/pseudo-benchmarks-combined-<date>.json)
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

CACHE = Path(os.environ.get("PSEUDO_BENCH_CACHE", Path.home() / "workspace/pseudo-bench-data"))
_root = Path(__file__).resolve().parent.parent
_release = _root / "target/release/examples/pseudo_bench_runner"
RUNNER = Path(os.environ.get("PSEUDO_BENCH_RUNNER", _release if _release.exists()
                             else _root / "target/debug/examples/pseudo_bench_runner"))

def fetch_parquet(ds, config, split):
    import pyarrow.parquet as pq
    key = f"{ds}__{config}__{split}".replace("/", "_")
    CACHE.mkdir(parents=True, exist_ok=True)
    local = CACHE / f"{key}.parquet"
    if not local.exists():
        api = f"https://huggingface.co/api/datasets/{ds}/parquet/{config}/{split}"
        with urllib.request.urlopen(api, timeout=60) as r:
            urls = json.load(r)
        if not urls:
            raise RuntimeError(f"no parquet for {ds}/{config}/{split}")
        # first shard only is enough for evenly-spaced sampling of most sets;
        # concatenate all shards when total is small (<60MB unknown) -> just take all
        tables = []
        for i, u in enumerate(urls):
            part = CACHE / f"{key}.part{i}.parquet"
            if not part.exists():
                print(f"  download {u.split('/')[-1]}", flush=True)
                urllib.request.urlretrieve(u, part)
            tables.append(pq.read_table(part))
        import pyarrow as pa
        pq.write_table(pa.concat_tables(tables, promote_options="default"), local)
    return pq.read_table(local).to_pylist()

CUSTOM_ZIP = {
    "ybisk/piqa": "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip",
    "allenai/social_i_qa": "https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip",
}
def fetch_custom(ds):
    import io, zipfile
    CACHE.mkdir(parents=True, exist_ok=True)
    local = CACHE / (ds.replace("/", "_") + "__dev.json")
    if local.exists():
        return json.loads(local.read_text())
    with urllib.request.urlopen(CUSTOM_ZIP[ds], timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    names = z.namelist()
    dev = [n for n in names if n.endswith("dev.jsonl")][0]
    lab = [n for n in names if n.endswith("dev-labels.lst")][0]
    rows = [json.loads(l) for l in z.read(dev).decode().splitlines() if l.strip()]
    labels = [int(x) for x in z.read(lab).decode().split()]
    for row, y in zip(rows, labels):
        row["label"] = y
    local.write_text(json.dumps(rows))
    return rows

def sample(rows, n):
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]

def mc_prompt(q, choices):
    letters = "ABCDEFGHIJKLMNOPQRST"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    return f"Question: {q}\n{opts}\nAnswer with the letter of the correct choice."

def extract_letter(text, choices):
    if not text:
        return None
    t = text.strip()
    m = re.search(r"\banswer(?:\s+is)?\s*[:\-]?\s*\(?([A-T])\b", t, re.I)
    if m and ord(m.group(1).upper()) - 65 < len(choices):
        return ord(m.group(1).upper()) - 65
    m = re.match(r"^\(?([A-T])[\).:\s]", t)
    if m and ord(m.group(1).upper()) - 65 < len(choices):
        return ord(m.group(1).upper()) - 65
    norm = re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()
    for i, c in enumerate(choices):
        cn = re.sub(r"[^a-z0-9 ]", "", str(c).lower()).strip()
        if cn and norm == cn:
            return i
    return None

def last_number(text):
    nums = re.findall(r"-?\$?\d[\d,]*\.?\d*", text or "")
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").replace("$", ""))
    except ValueError:
        return None

# Each builder: rows -> list of dicts {prompt, gold, kind, choices?/extra}
def b_mc(qkey, ckey, akey, qprefix=""):
    def build(rows):
        out = []
        for r in rows:
            choices = [str(c) for c in r[ckey]]
            gold = r[akey]
            if isinstance(gold, str):
                gold = ord(gold.strip().upper()) - 65 if gold.strip().isalpha() else int(gold)
            out.append({"prompt": mc_prompt(qprefix + str(r[qkey]), choices),
                        "gold": int(gold), "kind": "mc", "choices": choices})
        return out
    return build

BENCH = {}
def bench(name, ds, config, split, builder, n=None, license_="see dataset card"):
    BENCH[name] = dict(ds=ds, config=config, split=split, builder=builder, n=n, license=license_)

bench("mmlu", "cais/mmlu", "all", "test", b_mc("question", "choices", "answer"), license_="MIT")
bench("mmlu_pro", "TIGER-Lab/MMLU-Pro", "default", "test",
      lambda rows: [{"prompt": mc_prompt(r["question"], [str(o) for o in r["options"]]),
                     "gold": int(r["answer_index"]), "kind": "mc",
                     "choices": [str(o) for o in r["options"]]} for r in rows], license_="MIT")
bench("arc_easy", "allenai/ai2_arc", "ARC-Easy", "test",
      lambda rows: [{"prompt": mc_prompt(r["question"], r["choices"]["text"]),
                     "gold": r["choices"]["label"].index(r["answerKey"]), "kind": "mc",
                     "choices": r["choices"]["text"]} for r in rows], license_="CC-BY-SA-4.0")
bench("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test",
      lambda rows: [{"prompt": mc_prompt(r["question"], r["choices"]["text"]),
                     "gold": r["choices"]["label"].index(r["answerKey"]), "kind": "mc",
                     "choices": r["choices"]["text"]} for r in rows], license_="CC-BY-SA-4.0")
bench("openbookqa", "allenai/openbookqa", "main", "test",
      lambda rows: [{"prompt": mc_prompt(r["question_stem"], r["choices"]["text"]),
                     "gold": r["choices"]["label"].index(r["answerKey"]), "kind": "mc",
                     "choices": r["choices"]["text"]} for r in rows], license_="Apache-2.0")
bench("commonsenseqa", "tau/commonsense_qa", "default", "validation",
      lambda rows: [{"prompt": mc_prompt(r["question"], r["choices"]["text"]),
                     "gold": r["choices"]["label"].index(r["answerKey"]), "kind": "mc",
                     "choices": r["choices"]["text"]} for r in rows], license_="MIT")
bench("qasc", "allenai/qasc", "default", "validation",
      lambda rows: [{"prompt": mc_prompt(r["question"], r["choices"]["text"]),
                     "gold": r["choices"]["label"].index(r["answerKey"]), "kind": "mc",
                     "choices": r["choices"]["text"]} for r in rows], license_="CC-BY-4.0")
bench("sciq", "allenai/sciq", "default", "validation",
      lambda rows: [{"prompt": mc_prompt(r["question"],
                     [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]),
                     "gold": 0, "kind": "mc",
                     "choices": [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]}
                    for r in rows], license_="CC-BY-NC-3.0")
bench("piqa", "ybisk/piqa", "plain_text", "validation",
      lambda rows: [{"prompt": mc_prompt(r["goal"], [r["sol1"], r["sol2"]]),
                     "gold": int(r["label"]), "kind": "mc", "choices": [r["sol1"], r["sol2"]]}
                    for r in rows], license_="AFL-3.0")
bench("siqa", "allenai/social_i_qa", "default", "validation",
      lambda rows: [{"prompt": mc_prompt(r["context"] + " " + r["question"],
                     [r["answerA"], r["answerB"], r["answerC"]]),
                     "gold": int(r["label"]) - 1, "kind": "mc",
                     "choices": [r["answerA"], r["answerB"], r["answerC"]]} for r in rows],
      license_="CC-BY-4.0")
bench("winogrande", "allenai/winogrande", "winogrande_debiased", "validation",
      lambda rows: [{"prompt": mc_prompt(r["sentence"].replace("_", "_____"),
                     [r["option1"], r["option2"]]),
                     "gold": int(r["answer"]) - 1, "kind": "mc",
                     "choices": [r["option1"], r["option2"]]} for r in rows], license_="CC-BY-4.0")
bench("hellaswag", "Rowan/hellaswag", "default", "validation",
      lambda rows: [{"prompt": mc_prompt("Choose the most plausible continuation: " + r["ctx"],
                     list(r["endings"])),
                     "gold": int(r["label"]), "kind": "mc", "choices": list(r["endings"])}
                    for r in rows], license_="MIT")
bench("truthfulqa_mc1", "truthfulqa/truthful_qa", "multiple_choice", "validation",
      lambda rows: [{"prompt": mc_prompt(r["question"], list(r["mc1_targets"]["choices"])),
                     "gold": list(r["mc1_targets"]["labels"]).index(1), "kind": "mc",
                     "choices": list(r["mc1_targets"]["choices"])} for r in rows],
      license_="Apache-2.0")
bench("boolq", "google/boolq", "default", "validation",
      lambda rows: [{"prompt": f"Passage: {r['passage']}\nQuestion: {r['question']}?\nAnswer yes or no.",
                     "gold": 1 if r["answer"] else 0, "kind": "yesno"} for r in rows],
      license_="CC-BY-SA-3.0")
bench("rte", "nyu-mll/glue", "rte", "validation",
      lambda rows: [{"prompt": f"Premise: {r['sentence1']}\nHypothesis: {r['sentence2']}\n"
                     "Does the premise entail the hypothesis? Answer yes or no.",
                     "gold": 1 if int(r["label"]) == 0 else 0, "kind": "yesno"} for r in rows],
      license_="see GLUE")
bench("wnli", "nyu-mll/glue", "wnli", "validation",
      lambda rows: [{"prompt": f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}\n"
                     "Does sentence 1 entail sentence 2? Answer yes or no.",
                     "gold": 1 if int(r["label"]) == 1 else 0, "kind": "yesno"} for r in rows],
      license_="see GLUE")
bench("copa", "aps/super_glue", "copa", "validation",
      lambda rows: [{"prompt": mc_prompt(
                     f"{r['premise']} What was the {'cause' if r['question']=='cause' else 'effect'}?",
                     [r["choice1"], r["choice2"]]),
                     "gold": int(r["label"]), "kind": "mc", "choices": [r["choice1"], r["choice2"]]}
                    for r in rows], license_="see SuperGLUE")
bench("gsm8k", "openai/gsm8k", "main", "test",
      lambda rows: [{"prompt": r["question"] + "\nGive the final numeric answer.",
                     "gold": float(r["answer"].split("####")[-1].replace(",", "").strip()),
                     "kind": "number"} for r in rows], license_="MIT")
bench("math", "DigitalLearningGmbH/MATH-lighteval", "default", "test",
      lambda rows: [{"prompt": r["problem"] + "\nGive the final answer.",
                     "gold": str(r["solution"]), "kind": "math"} for r in rows],
      license_="MIT (MATH)")
bench("humaneval", "openai/openai_humaneval", "openai_humaneval", "test",
      lambda rows: [{"prompt": "Complete this Python function. Reply with the full function code only.\n\n" + r["prompt"],
                     "gold": r, "kind": "humaneval"} for r in rows], n=164, license_="MIT")
bench("mbpp", "google-research-datasets/mbpp", "sanitized", "test",
      lambda rows: [{"prompt": f"Write a Python function: {r['prompt']}\nIt must pass: {r['test_list'][0]}\nReply with code only.",
                     "gold": r, "kind": "mbpp"} for r in rows], license_="CC-BY-4.0")
bench("lambada", "EleutherAI/lambada_openai", "en", "test",
      lambda rows: [{"prompt": "Complete the passage with the single most likely final word:\n"
                     + " ".join(r["text"].split()[:-1]),
                     "gold": r["text"].split()[-1].strip(".,!?\"'").lower(), "kind": "word"}
                    for r in rows], license_="MIT")
bench("triviaqa", "mandarjoshi/trivia_qa", "rc.nocontext", "validation",
      lambda rows: [{"prompt": r["question"], "gold": [r["answer"]["value"]] + list(r["answer"]["aliases"]),
                     "kind": "contains"} for r in rows], license_="Apache-2.0")
bench("squad", "rajpurkar/squad", "plain_text", "validation",
      lambda rows: [{"prompt": f"Context: {r['context']}\nQuestion: {r['question']}\nAnswer briefly.",
                     "gold": list(r["answers"]["text"]), "kind": "contains"} for r in rows],
      license_="CC-BY-SA-4.0")
bench("logiqa_agieval", "dmayhem93/agieval-logiqa-en", "default", "test",
      lambda rows: [{"prompt": mc_prompt(r["query"].split("Answer Choices:")[0], list(r["choices"])),
                     "gold": int(r["gold"][0]), "kind": "mc", "choices": list(r["choices"])}
                    for r in rows], license_="AGIEval")
bench("race", "ehovy/race", "middle", "validation",
      lambda rows: [{"prompt": mc_prompt(r["article"][:2000] + "\n" + r["question"], list(r["options"])),
                     "gold": ord(r["answer"]) - 65, "kind": "mc", "choices": list(r["options"])}
                    for r in rows], license_="see dataset card")

bench("anli_r3", "facebook/anli", "plain_text", "dev_r3",
      lambda rows: [{"prompt": f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\n"
                     "Is the hypothesis entailed, neutral, or contradicted? Answer with one word.",
                     "gold": int(r["label"]), "kind": "mc",
                     "choices": ["entailment", "neutral", "contradiction"]} for r in rows],
      license_="CC-BY-NC-4.0")
bench("xnli_en", "facebook/xnli", "en", "validation",
      lambda rows: [{"prompt": f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\n"
                     "Is the hypothesis entailed, neutral, or contradicted? Answer with one word.",
                     "gold": int(r["label"]), "kind": "mc",
                     "choices": ["entailment", "neutral", "contradiction"]} for r in rows],
      license_="see XNLI")
bench("wic", "aps/super_glue", "wic", "validation",
      lambda rows: [{"prompt": f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}\n"
                     f"Is the word '{r['word']}' used with the same meaning in both? Answer yes or no.",
                     "gold": int(r["label"]), "kind": "yesno"} for r in rows], license_="see SuperGLUE")
bench("cb", "aps/super_glue", "cb", "validation",
      lambda rows: [{"prompt": f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\n"
                     "Is the hypothesis entailed, neutral, or contradicted? Answer with one word.",
                     "gold": int(r["label"]), "kind": "mc",
                     "choices": ["entailment", "neutral", "contradiction"]} for r in rows],
      license_="see SuperGLUE")
bench("drop", "ucinlp/drop", "default", "validation",
      lambda rows: [{"prompt": f"Passage: {r['passage']}\nQuestion: {r['question']}\nGive the numeric answer.",
                     "gold": float(r["answers_spans"]["spans"][0].replace(",", "")),
                     "kind": "number"} for r in rows
                    if r["answers_spans"]["types"] and r["answers_spans"]["types"][0] == "number"],
      license_="CC-BY-4.0")
bench("aqua_rat", "deepmind/aqua_rat", "raw", "validation",
      lambda rows: [{"prompt": mc_prompt(r["question"], list(r["options"])),
                     "gold": ord(r["correct"]) - 65, "kind": "mc", "choices": list(r["options"])}
                    for r in rows], license_="Apache-2.0")
bench("svamp", "ChilleD/SVAMP", "default", "test",
      lambda rows: [{"prompt": r["Body"] + " " + r["Question"] + "\nGive the final numeric answer.",
                     "gold": float(r["Answer"]), "kind": "number"} for r in rows],
      license_="see dataset card")
bench("bbh_boolean", "lukaemon/bbh", "boolean_expressions", "test",
      lambda rows: [{"prompt": r["input"] + "\nAnswer True or False.",
                     "gold": 1 if r["target"] == "True" else 0, "kind": "truefalse"} for r in rows],
      license_="MIT")
bench("bbh_tracking", "lukaemon/bbh", "tracking_shuffled_objects_three_objects", "test",
      lambda rows: [{"prompt": mc_prompt(r["input"], ["(A)", "(B)", "(C)"]),
                     "gold": ord(r["target"].strip("()")) - 65, "kind": "mc",
                     "choices": ["(A)", "(B)", "(C)"]} for r in rows], license_="MIT")

bench("aime24", "math-ai/aime24", "default", "test",
      lambda rows: [{"prompt": r["problem"] + "\nGive the final integer answer.",
                     "gold": str(r["solution"]), "kind": "math"} for r in rows],
      n=30, license_="see dataset card")

bench("sst2", "nyu-mll/glue", "sst2", "validation",
      lambda rows: [{"prompt": mc_prompt("Sentiment of: " + r["sentence"], ["negative", "positive"]),
                     "gold": int(r["label"]), "kind": "mc", "choices": ["negative", "positive"]}
                    for r in rows], license_="see GLUE")
bench("mrpc", "nyu-mll/glue", "mrpc", "validation",
      lambda rows: [{"prompt": f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}\n"
                     "Do they mean the same thing? Answer yes or no.",
                     "gold": int(r["label"]), "kind": "yesno"} for r in rows], license_="see GLUE")
bench("qqp", "nyu-mll/glue", "qqp", "validation",
      lambda rows: [{"prompt": f"Question 1: {r['question1']}\nQuestion 2: {r['question2']}\n"
                     "Are they asking the same thing? Answer yes or no.",
                     "gold": int(r["label"]), "kind": "yesno"} for r in rows], license_="see GLUE")
bench("mnli", "nyu-mll/glue", "mnli", "validation_matched",
      lambda rows: [{"prompt": f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}\n"
                     "Is the hypothesis entailed, neutral, or contradicted? Answer with one word.",
                     "gold": int(r["label"]), "kind": "mc",
                     "choices": ["entailment", "neutral", "contradiction"]} for r in rows],
      license_="see GLUE")
bench("qnli", "nyu-mll/glue", "qnli", "validation",
      lambda rows: [{"prompt": f"Sentence: {r['sentence']}\nQuestion: {r['question']}\n"
                     "Does the sentence contain the answer? Answer yes or no.",
                     "gold": 1 if int(r["label"]) == 0 else 0, "kind": "yesno"} for r in rows],
      license_="see GLUE")
bench("imdb", "stanfordnlp/imdb", "plain_text", "test",
      lambda rows: [{"prompt": mc_prompt("Sentiment of this review: " + r["text"][:1500],
                     ["negative", "positive"]),
                     "gold": int(r["label"]), "kind": "mc", "choices": ["negative", "positive"]}
                    for r in rows], license_="see dataset card")
bench("ag_news", "fancyzhx/ag_news", "default", "test",
      lambda rows: [{"prompt": mc_prompt("Topic of: " + r["text"],
                     ["World", "Sports", "Business", "Science/Technology"]),
                     "gold": int(r["label"]), "kind": "mc",
                     "choices": ["World", "Sports", "Business", "Science/Technology"]}
                    for r in rows], license_="see dataset card")
bench("paws", "google-research-datasets/paws", "labeled_final", "validation",
      lambda rows: [{"prompt": f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}\n"
                     "Do they mean the same thing? Answer yes or no.",
                     "gold": int(r["label"]), "kind": "yesno"} for r in rows], license_="see dataset card")
bench("hotpotqa", "hotpotqa/hotpot_qa", "distractor", "validation",
      lambda rows: [{"prompt": r["question"], "gold": [r["answer"]], "kind": "contains"}
                    for r in rows], license_="CC-BY-SA-4.0")
bench("medmcqa", "openlifescienceai/medmcqa", "default", "validation",
      lambda rows: [{"prompt": mc_prompt(r["question"], [r["opa"], r["opb"], r["opc"], r["opd"]]),
                     "gold": int(r["cop"]), "kind": "mc",
                     "choices": [r["opa"], r["opb"], r["opc"], r["opd"]]} for r in rows],
      license_="MIT")

def score(item, text):
    k = item["kind"]
    if k == "mc":
        pred = extract_letter(text, item["choices"])
        return pred is not None, pred == item["gold"]
    if k == "yesno":
        m = re.search(r"\b(yes|no)\b", (text or "").lower())
        if not m:
            return False, False
        return True, (1 if m.group(1) == "yes" else 0) == item["gold"]
    if k == "truefalse":
        m = re.search(r"\b(true|false)\b", (text or "").lower())
        if not m:
            return False, False
        return True, (1 if m.group(1) == "true" else 0) == item["gold"]
    if k == "number":
        v = last_number(text)
        return v is not None, v is not None and abs(v - item["gold"]) < 1e-6
    if k == "math":
        m = re.search(r"\\boxed\{([^}]*)\}", item["gold"])
        gold = (m.group(1) if m else item["gold"]).strip()
        gn = last_number(gold)
        v = last_number(text)
        if gn is not None and v is not None:
            return True, abs(v - gn) < 1e-6
        return bool(text), gold.lower() in (text or "").lower()
    if k == "word":
        words = re.findall(r"[A-Za-z']+", (text or "").lower())
        return bool(words), bool(words) and item["gold"] in words[:3]
    if k == "contains":
        t = re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())
        t = " " + re.sub(r"\s+", " ", t) + " "
        for g in item["gold"]:
            gn = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(g).lower())).strip()
            if gn and f" {gn} " in t:
                return True, True
        return bool(text), False
    if k in ("humaneval", "mbpp"):
        return bool(text), run_code(item, text)
    return bool(text), False

def extract_code(text):
    m = re.search(r"```(?:python)?\n(.*?)```", text or "", re.S)
    return m.group(1) if m else (text or "")

def run_code(item, text):
    code = extract_code(text)
    if "def " not in code:
        return False
    r = item["gold"]
    if item["kind"] == "humaneval":
        program = code + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n"
    else:
        program = code + "\n" + "\n".join(r["test_list"]) + "\n"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "sol.py"
        p.write_text(program)
        try:
            res = subprocess.run([sys.executable, str(p)], capture_output=True,
                                 timeout=5, cwd=d)
            return res.returncode == 0
        except Exception:
            return False

def run_bench(name, spec, n_default, fresh, combined_gguf=None, escalate_below=0.86):
    rows = fetch_custom(spec["ds"]) if spec["ds"] in CUSTOM_ZIP else fetch_parquet(spec["ds"], spec["config"], spec["split"])
    items = spec["builder"](sample(rows, spec["n"] or n_default))
    env = dict(os.environ)
    if fresh:
        env["FRESH"] = "1"
    if combined_gguf:
        env["COMBINED_GGUF"] = str(combined_gguf)
        env["ESCALATE_BELOW"] = str(escalate_below)
    else:
        # Pseudo-only must stay Pseudo-only even if the shell exports these.
        env.pop("COMBINED_GGUF", None)
        env.pop("ESCALATE_BELOW", None)
    proc = subprocess.Popen([str(RUNNER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, env=env)
    t0 = time.time()
    answered = correct = 0
    tiers, samples = {}, []
    for i, item in enumerate(items):
        proc.stdin.write(json.dumps({"id": i, "prompt": item["prompt"]}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("runner died")
        resp = json.loads(line)
        tiers[resp["tier"]] = tiers.get(resp["tier"], 0) + 1
        # Declined core/expert = unanswered; every Pseudo tier and the
        # combined-mode "combined-gguf" tier count as answered.
        answered_tier = resp["tier"] not in ("keimkern-core", "orion-synthexis")
        ans, ok = score(item, resp["text"]) if answered_tier else (False, False)
        answered += ans
        correct += ok
        if len(samples) < 3 or (ok and len(samples) < 5):
            samples.append({"prompt": item["prompt"][:300], "gold": str(item["gold"])[:120],
                            "text": resp["text"][:300], "tier": resp["tier"], "correct": ok})
    proc.stdin.close()
    proc.wait(timeout=30)
    return {"benchmark": name, "dataset": spec["ds"], "config": spec["config"],
            "split": spec["split"], "license": spec["license"],
            "mode": "combined" if combined_gguf else "pseudo-only",
            **({"combined_gguf": str(combined_gguf),
                "escalate_below": escalate_below} if combined_gguf else {}),
            "n_total_split": len(rows), "n": len(items), "answered": answered,
            "correct": correct, "accuracy": correct / len(items) if items else 0,
            "answered_rate": answered / len(items) if items else 0,
            "tiers": tiers, "seconds": round(time.time() - t0, 1), "samples": samples}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--only", default="")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--combined", nargs="?", const=True, default=False,
                    metavar="GGUF",
                    help="combined Pseudo+GGUF mode: optional model path "
                         "(default: $COMBINED_GGUF)")
    ap.add_argument("--escalate-below", type=float, default=None,
                    help="escalate Pseudo answers below this confidence "
                         "to the GGUF (combined only, default 0.86)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    combined_gguf = None
    if args.combined:
        combined_gguf = (os.environ.get("COMBINED_GGUF")
                         if args.combined is True else args.combined)
        if not combined_gguf:
            ap.error("--combined needs a GGUF path or $COMBINED_GGUF set")
        if not Path(combined_gguf).is_file():
            ap.error(f"--combined GGUF not found: {combined_gguf}")
    escalate_below = 0.86 if args.escalate_below is None else args.escalate_below
    if args.escalate_below is not None and not combined_gguf:
        print("warning: --escalate-below has no effect without --combined",
              flush=True)
    names = args.only.split(",") if args.only else list(BENCH)
    results = []
    for name in names:
        print(f"== {name}", flush=True)
        try:
            r = run_bench(name, BENCH[name], args.n, args.fresh,
                          combined_gguf, escalate_below)
            print(f"   {r['correct']}/{r['n']} = {r['accuracy']:.3f} answered {r['answered']} tiers={r['tiers']} {r['seconds']}s", flush=True)
        except Exception as e:
            r = {"benchmark": name, "error": f"{type(e).__name__}: {e}"}
            print(f"   ERROR {r['error']}", flush=True)
        results.append(r)
    # Combined results go to their own file so they never overwrite or
    # get mixed into the Pseudo-only report for the same date.
    kind = "combined-" if combined_gguf else ""
    out = args.out or f"docs/benchmarks/pseudo-benchmarks-{kind}{time.strftime('%Y-%m-%d')}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results, indent=1))
    print("wrote", out)

if __name__ == "__main__":
    main()
