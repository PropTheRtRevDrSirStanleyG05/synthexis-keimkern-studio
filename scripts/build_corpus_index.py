#!/usr/bin/env python3
"""Build the local Pseudo-AI corpus index from Simple English Wikipedia.

Downloads the `20231101.simple` config of the Hugging Face
`wikimedia/wikipedia` dataset (a single parquet shard), cleans each
article, and writes a TSV index consumed by `src/pseudo_corpus.rs`:

    title <TAB> text          (one article per line)

`text` is the article's opening, whitespace-collapsed and truncated to
--max-chars characters (default 1500) at a sentence/word boundary.
Disambiguation pages, list pages, namespace pages and near-empty stubs
are skipped. Backslash, tab, CR and LF inside fields are escaped as
\\\\, \\t, \\r, \\n so every record is exactly one physical line.

The corpus itself is NOT committed to the repo: by default it is written
to ~/workspace/pseudo-corpus/simplewiki.index.tsv (outside the tree),
and the downloaded parquet is cached next to it for rebuilds.

Licence / attribution: Wikipedia article text is licensed under
CC BY-SA 3.0 / 4.0 (see https://en.wikipedia.org/wiki/Wikipedia:Copyrights).
The index is a local derivative for retrieval grounding; if it is ever
redistributed, keep attribution to Wikipedia contributors and share
alike under the same licence. This script and the Rust loader are
project code; no benchmark questions or answers are involved anywhere
in this pipeline -- it is a general encyclopaedia corpus only.

Requires: pyarrow (pip install pyarrow). Everything else is stdlib.

Usage:
    python3 scripts/build_corpus_index.py [--out PATH] [--max-chars N]
        [--limit N] [--force-download] [--parquet PATH]
"""

import argparse
import os
import re
import sys
import time
import urllib.request

PARQUET_URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
    "20231101.simple/train-00000-of-00001.parquet"
)
DEFAULT_OUT = os.path.expanduser("~/workspace/pseudo-corpus/simplewiki.index.tsv")

NAMESPACE_PREFIXES = (
    "Category:", "File:", "Template:", "Wikipedia:", "Help:", "Portal:",
    "MediaWiki:", "Module:", "Draft:", "Talk:",
)
CITATION_RE = re.compile(r"\[\d+\]")
WHITESPACE_RE = re.compile(r"\s+")


def escape(field: str) -> str:
    return (
        field.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def clean_text(raw: str, max_chars: int) -> str:
    text = CITATION_RE.sub("", raw or "")
    text = WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        cut = text[:max_chars]
        # Prefer ending at a sentence boundary, then a word boundary.
        period = cut.rfind(". ")
        if period >= int(max_chars * 0.6):
            cut = cut[: period + 1]
        else:
            space = cut.rfind(" ")
            if space > 0:
                cut = cut[:space]
        text = cut.strip()
    return text


def skip_reason(title: str, text: str):
    if not title:
        return "empty_title"
    if title.startswith(NAMESPACE_PREFIXES):
        return "namespace"
    if "(disambiguation)" in title:
        return "disambiguation"
    if title.startswith(("List of ", "Lists of ", "Index of ")):
        return "list"
    if "may refer to:" in text[:240] or "can refer to:" in text[:240]:
        return "disambiguation"
    if text.startswith(("This is a list", "This list ", "The following is a list")):
        return "list"
    if len(text) < 40:
        return "too_short"
    return None


def download(url: str, dest: str) -> None:
    tmp = dest + ".part"
    print(f"downloading {url}\n  -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "keimkern-corpus-builder/1.0"})
    started = time.time()
    done = 0
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(
                    f"\r  {done / 1e6:,.1f} / {total / 1e6:,.1f} MB "
                    f"({done * 100 // total}%)",
                    end="",
                    flush=True,
                )
    os.replace(tmp, dest)
    print(f"\ndownloaded {done / 1e6:,.1f} MB in {time.time() - started:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help="output TSV path")
    ap.add_argument("--max-chars", type=int, default=1500,
                    help="max characters of article text kept (default 1500)")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N kept articles (smoke tests)")
    ap.add_argument("--parquet", default="",
                    help="parquet cache path (default: next to --out)")
    ap.add_argument("--force-download", action="store_true",
                    help="re-download the parquet even if cached")
    args = ap.parse_args()

    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("error: pyarrow is required (pip install pyarrow)", file=sys.stderr)
        return 2

    out_path = os.path.expanduser(args.out)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    parquet_path = os.path.expanduser(args.parquet) if args.parquet else os.path.join(
        out_dir, "20231101.simple.parquet"
    )

    started = time.time()
    if args.force_download or not os.path.exists(parquet_path):
        download(PARQUET_URL, parquet_path)
    else:
        print(f"using cached parquet {parquet_path} "
              f"({os.path.getsize(parquet_path) / 1e6:,.1f} MB)")

    pf = pq.ParquetFile(parquet_path)
    print(f"parquet rows: {pf.metadata.num_rows:,}, "
          f"columns: {pf.schema_arrow.names}")

    tmp_out = out_path + ".tmp"
    read = kept = total_chars = 0
    skipped = {}
    build_started = time.time()
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as fh:
        for batch in pf.iter_batches(batch_size=5000, columns=["title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for title, raw in zip(titles, texts):
                read += 1
                title = WHITESPACE_RE.sub(" ", (title or "")).strip()
                text = clean_text(raw or "", args.max_chars)
                reason = skip_reason(title, text)
                if reason:
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
                fh.write(escape(title))
                fh.write("\t")
                fh.write(escape(text))
                fh.write("\n")
                kept += 1
                total_chars += len(text)
                if args.limit and kept >= args.limit:
                    break
            if args.limit and kept >= args.limit:
                break
            if read % 50000 < 5000:
                print(f"  read {read:,}, kept {kept:,}", flush=True)
    os.replace(tmp_out, out_path)

    size = os.path.getsize(out_path)
    print(f"articles read:    {read:,}")
    print(f"articles kept:    {kept:,}")
    for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]):
        print(f"  skipped {reason}: {count:,}")
    print(f"index:            {out_path}")
    print(f"index size:       {size:,} bytes ({size / 1e6:,.1f} MB)")
    if kept:
        print(f"avg text chars:   {total_chars / kept:,.0f}")
    print(f"build time:       {time.time() - build_started:.1f}s "
          f"(total {time.time() - started:.1f}s incl. download)")
    print("source: Simple English Wikipedia via wikimedia/wikipedia "
          "20231101.simple, CC BY-SA 3.0/4.0, (c) Wikipedia contributors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
