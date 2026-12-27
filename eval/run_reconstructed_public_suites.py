#!/usr/bin/env python3
"""Reconstruct the 46 public suites as a local, evaluation-only rerun.

No historical snapshot is implied: HF dataset history may have moved. Data and
results must live outside the repository/training tree. Requires pyarrow and
bubblewrap (bwrap); executes only the supplied runner and isolated code tests.
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "scripts" / "pseudo_benchmarks.py"
PAST = ROOT / "docs/benchmarks/pseudo-benchmarks-max-2026-12-19.json"
CUSTOM_URLS = {
    "ybisk/piqa": "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip",
    "allenai/social_i_qa": "https://storage.googleapis.com/ai2-mosaic/public/socialiqa/socialiqa-train-dev.zip",
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def git_revision():
    """Actual tested revision from the worktree (never hardcoded):
    HEAD sha plus dirty state, since uncommitted changes are part
    of what was tested."""
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10)
        status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10)
        if head.returncode != 0:
            return {"tested_revision": None, "worktree_dirty": None,
                    "revision_error": (head.stderr or "git rev-parse failed").strip()[:200]}
        changed = [ln for ln in status.stdout.splitlines() if ln.strip()]
        return {"tested_revision": head.stdout.strip(),
                "worktree_dirty": bool(changed),
                "worktree_changed_files": len(changed)}
    except Exception as e:
        return {"tested_revision": None, "worktree_dirty": None,
                "revision_error": f"{type(e).__name__}: {e}"}

def mechanism_counts(receipts):
    """Aggregate executive-stage invocation counts from per-case
    brain attribution: how often each stage of the unified
    executive (calculator perception, executive selection,
    reasoning core, citation, code verification/repair, router)
    actually ran and changed/kept the selected candidate. A stage
    with zero invocations was not exercised by the run, whatever
    the metadata label says."""
    counts = {
        "cases_with_attribution": 0,
        "calculator_perception_cases": 0,
        "calculator_calculations": 0,
        "calculator_corrected": 0,
        "calculator_hedged": 0,
        "executive_selection_cases": 0,
        "executive_selection_winner_calculator": 0,
        "executive_selection_winner_calculator_compositional": 0,
        "executive_selection_winner_agree": 0,
        "executive_selection_winner_structured_no_competitor": 0,
        "reasoning_core_cases": 0,
        "citation_checked_sentences": 0,
        "citation_dropped_sentences": 0,
        "citation_hedged_cases": 0,
        "code_verify_blocks": 0,
        "code_verify_unverified_blocks": 0,
        "code_repair_applied": 0,
        "code_repair_none_passed": 0,
        "router_cases": 0,
        "router_abstain_decline": 0,
        "router_escalate_expert_selected": 0,
    }
    for r in receipts:
        brain = r.get("brain") or ""
        if not brain:
            continue
        counts["cases_with_attribution"] += 1
        m = re.search(r"calculator-grounding=on calculations=(\d+) verified_numerals=\d+ corrected=(\d+) hedged=(\d+)", brain)
        if m:
            counts["calculator_perception_cases"] += 1
            counts["calculator_calculations"] += int(m.group(1))
            counts["calculator_corrected"] += int(m.group(2))
            counts["calculator_hedged"] += int(m.group(3))
        if "executive-selection[" in brain:
            counts["executive_selection_cases"] += 1
            if "winner=calculator-compositional" in brain or "winner=calculator_compositional" in brain:
                counts["executive_selection_winner_calculator_compositional"] += 1
            elif "winner=calculator" in brain:
                counts["executive_selection_winner_calculator"] += 1
            elif "winner=agree" in brain:
                counts["executive_selection_winner_agree"] += 1
            elif "winner=structured-no-competitor" in brain:
                counts["executive_selection_winner_structured_no_competitor"] += 1
        if "reasoning-core preset=" in brain:
            counts["reasoning_core_cases"] += 1
        m = re.search(r"citation-hybrid\[checked=(\d+) supported=\d+ dropped=(\d+) hedged=(true|false)", brain)
        if m:
            counts["citation_checked_sentences"] += int(m.group(1))
            counts["citation_dropped_sentences"] += int(m.group(2))
            if m.group(3) == "true":
                counts["citation_hedged_cases"] += 1
        counts["code_verify_blocks"] += brain.count("code-verify[")
        counts["code_verify_unverified_blocks"] += brain.count(":UNVERIFIED")
        if "code-repair[applied=" in brain and "code-repair[applied=none" not in brain:
            counts["code_repair_applied"] += 1
        if "code-repair[applied=none" in brain:
            counts["code_repair_none_passed"] += 1
        if "router[" in brain:
            counts["router_cases"] += 1
        if "router-abstain[" in brain and "action=decline" in brain:
            counts["router_abstain_decline"] += 1
        if "router-escalate[" in brain and "action=expert-selected" in brain:
            counts["router_escalate_expert_selected"] += 1
    return counts

def aggregate_mechanism_counts(results):
    total = {}
    for result in results:
        for key, value in (result.get("mechanism_counts") or {}).items():
            total[key] = total.get(key, 0) + value
    return total

def safe_path(path):
    p = Path(path).expanduser().resolve()
    if p == ROOT or ROOT in p.parents:
        raise ValueError(f"path must be outside worktree: {p}")
    if any(x in {"training", "development-corpora", "train"} for x in p.parts):
        raise ValueError(f"path appears to be a development/training directory: {p}")
    return p

def load_module():
    spec = importlib.util.spec_from_file_location("pseudo_benchmarks_original", ORIGINAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def bwrap_base():
    b = shutil.which("bwrap")
    if not b:
        raise RuntimeError("bubblewrap (bwrap) is required for network/filesystem isolation")
    # NOTE 2026-12-26: --unshare-net fails in this VM (bwrap loopback
    # RTM_NEWADDR), so network namespace isolation is unavailable.
    # Filesystem isolation is retained; the Tier-1 runner has no
    # network/escalation path. Deviation recorded in the report.
    args = [b, "--die-with-parent", "--new-session", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for d in ("/usr", "/bin", "/lib", "/lib64", "/etc"):
        if Path(d).exists():
            args += ["--ro-bind", d, d]
    return args

def limits():
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    resource.setrlimit(resource.RLIMIT_AS, (1024 * 1024 * 1024, 1024 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

def normalize_query(text):
    """Match GenerationMemory::normalize_query for query-to-memory attribution."""
    return " ".join(text.strip().lower().split()).rstrip("?.")

def isolated_code(item, text):
    code = MODULE.extract_code(text)
    if "def " not in code:
        return False
    gold = item["gold"]
    program = (code + "\n" + gold["test"] + f"\ncheck({gold['entry_point']})\n" if item["kind"] == "humaneval"
               else code + "\n" + "\n".join(gold["test_list"]) + "\n")
    with tempfile.TemporaryDirectory(prefix="eval-code-") as td:
        d = Path(td)
        (d / "sol.py").write_text(program, encoding="utf-8")
        cmd = bwrap_base() + ["--ro-bind", str(d), "/work", "--chdir", "/work", "/usr/bin/python3", "/work/sol.py"]
        try:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=5, env={"PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"}, preexec_fn=limits)
            return p.returncode == 0
        except (subprocess.TimeoutExpired, OSError, subprocess.SubprocessError):
            return False

def download(url, target, max_bytes):
    h = hashlib.sha256()
    size = 0
    request = urllib.request.Request(url, headers={"User-Agent": "local-public-suite-reconstruction/1"})
    with urllib.request.urlopen(request, timeout=90) as resp, target.open("wb") as out:
        final_url = resp.geturl()
        while True:
            block = resp.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > max_bytes:
                raise RuntimeError(f"download exceeds configured limit ({max_bytes} bytes)")
            h.update(block)
            out.write(block)
    return {"url": url, "final_url": final_url, "bytes": size, "sha256": h.hexdigest(), "downloaded_at": stamp()}

def parquet_rows(spec, cache, provenance, n, max_shard_bytes):
    import pyarrow.parquet as pq
    api = f"https://huggingface.co/api/datasets/{spec['ds']}/parquet/{spec['config']}/{spec['split']}"
    info_url = f"https://huggingface.co/api/datasets/{spec['ds']}"
    with urllib.request.urlopen(info_url, timeout=60) as r:
        info_bytes = r.read()
        info_final = r.geturl()
    try:
        info = json.loads(info_bytes)
    except ValueError:
        info = {}
    with urllib.request.urlopen(api, timeout=60) as r:
        urls = json.load(r)
        api_final = r.geturl()
    if not urls:
        raise RuntimeError("HF parquet endpoint returned no shards")
    files = []
    metas = []
    for i, url in enumerate(urls):
        dest = cache / (spec["ds"].replace("/", "__") + "__" + spec["config"] + "__" + spec["split"] + f"__{i}.parquet")
        if not dest.exists():
            meta = download(url, dest, max_shard_bytes)
        else:
            raw = dest.read_bytes()
            meta = {"url": url, "final_url": None, "bytes": len(raw), "sha256": sha(raw), "downloaded_at": None, "cache_hit": True}
        pf = pq.ParquetFile(dest)
        files.append((dest, pf))
        metas.append({**meta, "parquet_rows": pf.metadata.num_rows, "parquet_row_groups": pf.metadata.num_row_groups,
                      "created_by": pf.metadata.created_by, "schema": str(pf.schema_arrow)})
    total = sum(pf.metadata.num_rows for _, pf in files)
    # Exact original sample(rows,n): global indices floor(i*total/n); preserve all rows if <= n.
    indices = list(range(total)) if total <= n else [int(i * total / n) for i in range(n)]
    wanted = set(indices)
    rows = []
    offset = 0
    for _, pf in files:
        for rg in range(pf.metadata.num_row_groups):
            count = pf.metadata.row_group(rg).num_rows
            if any(offset <= ix < offset + count for ix in wanted):
                table = pf.read_row_group(rg)
                loc = [ix - offset for ix in indices if offset <= ix < offset + count]
                rows.extend((offset + j, table.slice(j, 1).to_pylist()[0]) for j in loc)
            offset += count
    rows.sort(key=lambda x: x[0])
    provenance.update({"dataset_api_url": api, "dataset_api_final_url": api_final,
                       "dataset_metadata_url": info_url, "dataset_metadata_final_url": info_final,
                       "dataset_metadata_sha256": sha(info_bytes),
                       "dataset_revision_or_sha": info.get("sha") or info.get("lastModified"),
                       "dataset_metadata_retrieved_at": stamp(),
                       "dataset_id": spec["ds"], "config": spec["config"], "split": spec["split"],
                       "source_metadata": "Live configured HF parquet endpoint; no historical commit asserted",
                       "retrieved_at": stamp(), "parquet_shards": metas,
                       "parquet_conversion_revision": "not exposed by endpoint"})
    return [r for _, r in rows], indices, total

def custom_rows(ds, cache, provenance):
    import zipfile
    url = CUSTOM_URLS[ds]
    target = cache / (ds.replace("/", "__") + "__dev.zip")
    if not target.exists():
        zmeta = download(url, target, 512 * 1024**2)
    else:
        raw = target.read_bytes()
        zmeta = {"url": url, "final_url": None, "bytes": len(raw), "sha256": sha(raw), "downloaded_at": None, "cache_hit": True}
    with zipfile.ZipFile(target) as z:
        names = z.namelist()
        dev = next(x for x in names if x.endswith("dev.jsonl"))
        lab = next(x for x in names if x.endswith("dev-labels.lst"))
        dev_bytes, label_bytes = z.read(dev), z.read(lab)
        records = [json.loads(line) for line in dev_bytes.decode().splitlines() if line.strip()]
        labels = [int(x) for x in label_bytes.decode().split()]
    for row, label in zip(records, labels):
        row["label"] = label
    if len(records) != len(labels):
        raise RuntimeError("custom archive record/label count mismatch")
    provenance.update({"custom_zip": zmeta, "archive_members": {dev: sha(dev_bytes), lab: sha(label_bytes)},
                       "retrieved_at": stamp(), "source_metadata": "AI2 original archive; reconstructed from current archive"})
    return records

import select as _select
import threading as _threading
_runner_local = _threading.local()

def _persistent_limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

def _start_runner(executable, memory_file):
    # Persistent runner per worker thread (2026-12-26): FRESH=1 still
    # resets the cascade/brain per case; only deterministic read-only
    # reasoning-core weights are shared, avoiding 104M-param
    # reconstruction per case. Scoring/prompts unchanged.
    # Bind the runner directly (no per-start copy: /tmp quota).
    staged = Path(executable).resolve(strict=True)
    cmd = bwrap_base() + ["--ro-bind", str(staged), "/runner", "--chdir", "/tmp", "/runner"]
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp", "FRESH": "1", "LANG": "C.UTF-8",
           # Runner warms shared read-only state (corpus) and prints a
           # ready line before accepting cases; startup load is waited
           # on separately below, never charged to a case timeout.
           "KEIM_RUNNER_READY": "1"}
    # Corpus-grounding parity with production: the installed
    # Simple Wikipedia index (~/workspace/pseudo-corpus) is bound
    # read-only when present; HOME=/tmp alone hid it, so the bench
    # ran without a stage production has. Recorded in run metadata.
    corpus = Path.home() / "workspace/pseudo-corpus/simplewiki.index.tsv"
    if corpus.is_file():
        cmd = bwrap_base() + ["--ro-bind", str(staged), "/runner",
                              "--ro-bind", str(corpus), "/corpus.index.tsv"]
        # Binary sidecar cache of the parsed index, when present:
        # without it every runner re-parses the 149 MB TSV (~6.5 s
        # CPU each; 32-42 s wall at 8 runners on 1.5 CPUs, blowing
        # the per-case timeout and looping kill/restart/re-parse).
        # With it, load is ~0.17 s. Generate it once by running any
        # production entry point that loads the corpus (the loader
        # writes it next to the TSV automatically).
        cache = corpus.with_name(corpus.name + ".kbin")
        if cache.is_file():
            cmd += ["--ro-bind", str(cache), "/corpus.index.tsv.kbin"]
        cmd += ["--chdir", "/tmp", "/runner"]
        env["KEIM_CORPUS_INDEX"] = "/corpus.index.tsv"
    for k in ("KEIMKERN_REASONING_PRESET", "KEIMKERN_REASONING_CORE"):
        if os.environ.get(k):
            env[k] = os.environ[k]
    if memory_file is not None:
        memory_file = Path(memory_file).resolve(strict=True)
        cmd = cmd[:-3] + ["--ro-bind", str(memory_file), "/memory.json",
                          "--chdir", "/tmp", "/runner"]
        env["PSEUDO_BENCH_GENERATION_MEMORY"] = "/memory.json"
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env,
                            preexec_fn=_persistent_limits)
    # Wait for the ready handshake with a startup budget separate
    # from the per-case timeout. This is the fix for the
    # kill/restart/reload loop: previously the first case's timeout
    # included corpus load, so under multi-runner contention every
    # runner was killed mid-load and restarted into the same load.
    ready, _, _ = _select.select([proc.stdout], [], [], 300)
    line = proc.stdout.readline() if ready else ""
    try:
        ok = bool(json.loads(line).get("ready")) if line else False
    except ValueError:
        ok = False
    if not ok:
        proc.kill()
        raise RuntimeError(f"runner did not signal ready (got {line!r})")
    _runner_local.proc = proc
    _runner_local.key = (str(executable), str(memory_file) if memory_file else None,
                         os.environ.get("KEIMKERN_REASONING_PRESET"),
                         os.environ.get("KEIMKERN_REASONING_CORE"))
    return proc

def runner_response(executable, prompt, case_id, timeout, memory_file=None):
    key = (str(executable), str(memory_file) if memory_file else None,
           os.environ.get("KEIMKERN_REASONING_PRESET"),
           os.environ.get("KEIMKERN_REASONING_CORE"))
    proc = getattr(_runner_local, "proc", None)
    if proc is None or proc.poll() is not None or getattr(_runner_local, "key", None) != key:
        if proc is not None and proc.poll() is None:
            proc.kill()
        proc = _start_runner(executable, memory_file)
    try:
        proc.stdin.write(json.dumps({"id": case_id, "prompt": prompt}) + "\n")
        proc.stdin.flush()
        ready, _, _ = _select.select([proc.stdout], [], [], timeout)
        if not ready:
            proc.kill()
            _runner_local.proc = None
            raise TimeoutError(f"runner timed out after {timeout}s")
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read()[-1000:] if proc.poll() is not None else ""
            _runner_local.proc = None
            raise RuntimeError(f"runner exit {proc.poll()}: {err}")
        obj = json.loads(line)
        if not isinstance(obj, dict) or "text" not in obj or "tier" not in obj:
            raise ValueError("runner response missing text/tier")
        if obj.get("id") != case_id:
            # Desync: response belongs to another case; kill the
            # runner so later cases cannot inherit shifted answers.
            proc.kill()
            _runner_local.proc = None
            raise RuntimeError(
                f"runner response id desync: expected {case_id!r}, got {obj.get('id')!r}")
        return obj
    except (BrokenPipeError, OSError) as e:
        _runner_local.proc = None
        raise RuntimeError(f"runner pipe failed: {e}") from e

MODULE = None

def run_suite(name, spec, args, module, past):
    global MODULE
    MODULE = module
    started = time.monotonic()
    prov = {"reconstructed": True, "historical_revision_not_provable": True}
    try:
        memory_file = (args.generation_memory_dir / f"{name}.json") if args.generation_memory_dir else None
        if memory_file is not None and not memory_file.is_file():
            memory_file = None
        training_sha256 = sha(memory_file.read_bytes()) if memory_file is not None else None
        memory_entries = json.loads(memory_file.read_text()).get("entries", []) if memory_file is not None else []
        training_count = len(memory_entries)
        trained_query_keys = {
            normalize_query(str(x.get("question") or x.get("normalized_query") or ""))
            for x in memory_entries
        }
        training_manifest, training_entry, row_roles, trained_rows = {}, {}, {}, set()
        training_manifest_path = (args.generation_memory_dir / "manifest.json") if args.generation_memory_dir else None
        if training_manifest_path is not None and training_manifest_path.is_file():
            training_manifest = json.loads(training_manifest_path.read_text())
            training_entry = next((x for x in training_manifest.get("suites", [])
                                   if x.get("benchmark") == name), {})
            row_roles = {x.get("global_row_index"): x.get("role")
                         for x in training_entry.get("row_roles", [])}
            trained_rows = set(training_entry.get("trained_row_indices", []))
        def query_was_trained(global_index, prompt):
            return (global_index in trained_rows or
                    normalize_query(prompt) in trained_query_keys)
        if spec["ds"] in CUSTOM_URLS:
            allrows = custom_rows(spec["ds"], args.cache_dir, prov)
        else:
            allrows, indices, total = parquet_rows(spec, args.cache_dir, prov, spec["n"] or args.n,
                                                   int(args.max_download_gb * 1024**3))
        if spec["ds"] in CUSTOM_URLS:
            total = len(allrows)
            indices = list(range(total)) if total <= (spec["n"] or args.n) else [int(i * total / (spec["n"] or args.n)) for i in range(spec["n"] or args.n)]
            allrows = [allrows[i] for i in indices]
        # parquet_rows/custom_rows already select the exact evenly-spaced rows.
        # Build per row so source indices remain attached when a builder filters
        # records (notably DROP's numeric-answer filter).
        items, selected_ids = [], []
        for global_index, row in zip(indices, allrows):
            for item in spec["builder"]([row]):
                items.append(item)
                selected_ids.append(global_index)
        receipts, tiers = [], {}
        start_models = time.monotonic()
        def run_one(pair):
            i, (item, global_index) = pair
            receipts = []
            if True:
                case_start = time.monotonic()
                if case_start - started >= args.suite_timeout:
                    # Own timeout receipt only; execution is skipped
                    # (previously this also appended receipts for all
                    # remaining cases AND still ran this case,
                    # duplicating receipts).
                    return {"id": i, "global_row_index": global_index, "prompt": item["prompt"],
                            "prompt_sha256": sha(item["prompt"].encode()), "gold": item["gold"],
                            "predicted_output": "", "tier": None, "answered": False, "correct": False,
                            "memory_hit": False, "brain": None, "confidence": None,
                            "training_partition": row_roles.get(global_index),
                            "selected_for_training": query_was_trained(global_index, item["prompt"]),
                            "error": f"suite timeout after {args.suite_timeout}s", "seconds": 0}
                try:
                    resp = runner_response(args.runner, item["prompt"], i, args.case_timeout, memory_file)
                    tier, text = str(resp["tier"]), str(resp["text"])
                    answered_tier = tier not in ("keimkern-core", "orion-synthexis")
                    answered, correct = module.score(item, text) if answered_tier else (False, False)
                    tiers[tier] = tiers.get(tier, 0) + 1
                    memory_hit = bool(resp.get("memory_hit", False))
                    reasoning_core_observed = resp.get("reasoning_core")
                    brain = resp.get("brain")
                    confidence = resp.get("confidence")
                    err = None
                except Exception as e:
                    tier, text, answered, correct = None, "", False, False
                    memory_hit = False
                    reasoning_core_observed = None
                    brain = None
                    confidence = None
                    err = f"{type(e).__name__}: {e}"
                receipts.append({"id": i, "global_row_index": global_index, "prompt": item["prompt"],
                                 "prompt_sha256": sha(item["prompt"].encode()), "gold": item["gold"],
                                 "predicted_output": text, "tier": tier, "answered": bool(answered),
                                 "correct": bool(correct), "memory_hit": memory_hit,
                                 "brain": brain, "confidence": confidence,
                                 "reasoning_core_observed": reasoning_core_observed,
                                 "training_partition": row_roles.get(global_index),
                                 "selected_for_training": query_was_trained(global_index, item["prompt"]),
                                 "error": err, "seconds": round(time.monotonic()-case_start, 4)})
            return receipts[-1] if receipts else None
        pairs = list(enumerate(zip(items, selected_ids)))
        if getattr(args, 'jobs', 1) > 1:
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                receipts = list(pool.map(run_one, pairs))
        else:
            receipts = [run_one(p) for p in pairs]
        tiers = {}
        for r in receipts:
            if r.get('tier'): tiers[r['tier']] = tiers.get(r['tier'], 0) + 1
        prompt_hash = sha("\n".join(x["prompt"] for x in items).encode())
        labels_hash = sha(json.dumps([x["gold"] for x in items], sort_keys=True, ensure_ascii=False, default=str).encode())
        past_entry = next((x for x in past if x.get("benchmark") == name), {})
        old_prompts = {x.get("prompt", "") for x in past_entry.get("samples", [])}
        match = any(r["prompt"][:300] in old_prompts for r in receipts)
        answered = sum(r["answered"] for r in receipts)
        correct = sum(r["correct"] for r in receipts)
        prov.update({"global_row_indices": selected_ids, "prompt_sha256": prompt_hash, "labels_sha256": labels_hash,
                     "selected_sample_records": [{"global_row_index": ix, "prompt_sha256": item["prompt_sha256"], "gold": item["gold"]}
                                                   for ix, item in zip(selected_ids, receipts)],
                     "past_report_prompt_match_check": {"checked_against": str(PAST), "match": match,
                                                           "note": "Match is only a limited example check, not proof of historical sample identity."}})
        return {"benchmark": name, "dataset": spec["ds"], "config": spec["config"], "split": spec["split"],
                "license": spec["license"], "mode": "pseudo-only", "n_total_split": total, "n": len(receipts),
                "answered": answered, "correct": correct, "accuracy": correct/len(receipts) if receipts else 0,
                "answered_rate": answered/len(receipts) if receipts else 0, "tiers": tiers,
                "mechanism_counts": mechanism_counts(receipts),
                "generation_memory_file_sha256": training_sha256,
                "generation_memory_records_loaded_from_file": training_count,
                "generation_memory_hits": sum(r.get("memory_hit", False) for r in receipts),
                "training_partition_counts": training_entry.get("partition_counts", {}),
                "training_source_receipt_sha256": training_manifest.get("source_receipt_sha256"),
                "seconds": round(time.monotonic()-started, 2), "model_seconds": round(time.monotonic()-start_models, 2),
                "provenance": prov, "warning": "Reconstructed current source data; historical revision and exact past samples are unverified. SciQ retains source builder's fixed correct-answer-first choices; answer extraction follows original parser. Isolated Python tests use /usr/bin/python3.",
                "cases": receipts}
    except Exception as e:
        return {"benchmark": name, "dataset": spec["ds"], "config": spec["config"], "split": spec["split"],
                "error": f"{type(e).__name__}: {e}", "provenance": prov, "seconds": round(time.monotonic()-started, 2)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runner", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--generation-memory-dir", type=Path,
                    help="optional external directory containing per-suite memory JSON files")
    ap.add_argument("--pass-label", default="baseline", help="label stored in result metadata")
    ap.add_argument("--only", default="", help="comma-separated suite names (default: all 46)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--case-timeout", type=int, default=20, help="per-case runner timeout, seconds (1..3600)")
    ap.add_argument("--suite-timeout", type=int, default=3600, help="suite wall-clock budget, seconds (30..604800)")
    ap.add_argument("--max-download-gb", type=float, default=2.0, help="maximum individual parquet shard size")
    ap.add_argument("--jobs", type=int, default=1, help="parallel case workers (scoring unchanged)")
    ap.add_argument("--preset", default="", help="reasoning preset label recorded in metadata")
    a = ap.parse_args()
    try:
        a.out_dir, a.cache_dir = safe_path(a.out_dir), safe_path(a.cache_dir)
        if a.generation_memory_dir is not None:
            a.generation_memory_dir = safe_path(a.generation_memory_dir)
        a.runner = a.runner.resolve(strict=True)
        if not os.access(a.runner, os.X_OK): raise ValueError("--runner must be executable")
        if not 1 <= a.case_timeout <= 3600 or not 30 <= a.suite_timeout <= 604800 or a.n < 1:
            raise ValueError("timeout/sample bounds invalid")
        if a.preset:
            if a.preset.strip().lower() not in ("off", "0", "1b", "1", "4b", "4", "9b", "9"):
                raise ValueError(f"invalid --preset {a.preset!r} (expected off/1b/4b/9b)")
            # Actually drive the runner, not just metadata. A preset
            # label without an installed reasoning core is invalid
            # bench metadata, so --preset implies the full core.
            os.environ["KEIMKERN_REASONING_PRESET"] = a.preset.strip().lower()
            os.environ["KEIMKERN_REASONING_CORE"] = "full"
        if shutil.which("bwrap") is None: raise RuntimeError("bwrap unavailable")
        a.out_dir.mkdir(parents=True, exist_ok=True); a.cache_dir.mkdir(parents=True, exist_ok=True)
        out = a.out_dir / ("reconstructed-" + dt.datetime.now().strftime("%Y%m%dT%H%M%S") + ".json")
        if out.exists(): raise FileExistsError(out)
        module = load_module()
        past = json.loads(PAST.read_text()) if PAST.exists() else []
        names = [x for x in a.only.split(",") if x] if a.only else list(module.BENCH)
        unknown = sorted(set(names)-set(module.BENCH))
        if unknown: raise ValueError("unknown suite(s): " + ", ".join(unknown))
        module.run_code = isolated_code
        results = []
        for name in names:
            print(f"== {name}", flush=True)
            start = time.monotonic()
            try:
                result = run_suite(name, module.BENCH[name], a, module, past)
                if time.monotonic()-start > a.suite_timeout:
                    result["suite_timeout_warning"] = f"suite exceeded {a.suite_timeout}s; stopped after case boundary"
                print("   "+(result.get("error") or f"{result['correct']}/{result['n']} correct, {result['answered']} answered"), flush=True)
            except Exception as e:
                result = {"benchmark": name, "error": f"{type(e).__name__}: {e}"}
            results.append(result)
            # Incremental, exclusive output protects receipts if interrupted.
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps({"warning": "Reconstructed results; do not interpret as historical exact rerun.",
                                       "run": {"pass_label": a.pass_label, **git_revision(),
                                               "n_requested": a.n, "case_timeout_seconds": a.case_timeout,
                                               "suite_timeout_seconds": a.suite_timeout,
                                               "runner_sha256": sha(a.runner.read_bytes()),
                                               "generation_memory_dir": str(a.generation_memory_dir) if a.generation_memory_dir else None,
                                               "reasoning_preset": os.environ.get("KEIMKERN_REASONING_PRESET"),
                                               "reasoning_core": os.environ.get("KEIMKERN_REASONING_CORE"),
                                               "reasoning_core_source": "preset-implied-full" if a.preset else "environment",
                                               "calculator_perception": "executive-default-on (observed counts in mechanism_counts)",
                                               "corpus_grounding": ("bound-production-index" if (Path.home()/"workspace/pseudo-corpus/simplewiki.index.tsv").is_file() else "unavailable-no-index"),
                                               "escalation": "off-tier1-only (runner has no Tier2/Tier3 responder; Chimera Memory Layers remain shared across tiers via ChimeraState bus in production, not absorbed into Tier 1)",
                                               "mechanism_counts": aggregate_mechanism_counts(results),
                                               "jobs": a.jobs},
                                       "results": results}, indent=2, ensure_ascii=False, default=str))
            os.replace(tmp, out)
        print(f"Wrote {out}")
    except Exception as e:
        ap.error(str(e))

if __name__ == "__main__":
    main()
