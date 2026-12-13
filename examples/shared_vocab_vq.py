#!/usr/bin/env python3
"""Shared-embedding / vocab-prune / product-VQ / context-entropy measurements.

Reproduces the library-side numbers in docs/seedify-shared-vocab-vq.md
(2026-12-12): exact embedding dedup over seedified files, same-shape
embedding groups, XOR-delta factors, and context conditional entropies
on real .keimseed v2 payloads. Quality numbers (embedding swap PPL,
vocab-prune coverage/PPL, PQ rate-distortion on SmolLM2-135M tensors)
were measured with a numpy Llama forward on the 6bpw teacher
reconstruction; see the doc for method and values.

Usage: shared_vocab_vq.py [library_dir]   (default ~/workspace/seedify-library)
"""
import collections
import glob
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np


def parse(path):
    d = open(path, "rb")
    assert d.read(8) == b"KEIMSEED", path
    ver, block, k, cand, cb = struct.unpack("<5I", d.read(20))
    master, = struct.unpack("<Q", d.read(8))
    n, = struct.unpack("<Q", d.read(8))
    tensors = []
    for _ in range(n):
        nl, = struct.unpack("<I", d.read(4))
        name = d.read(nl).decode()
        nd, = struct.unpack("<I", d.read(4))
        shape = [struct.unpack("<Q", d.read(8))[0] for _ in range(nd)]
        raw = d.read(1)[0]
        off, bl = struct.unpack("<QQ", d.read(16))
        tensors.append(dict(name=name, shape=shape, raw=raw, off=off, bl=bl))
    return dict(file=path, block=block, k=k, cand=cand, cb=cb,
                master=master, tensors=tensors)


def payload(cfg, t):
    with open(cfg["file"], "rb") as f:
        f.seek(t["off"])
        return f.read(t["bl"])


def is_embedding(t):
    n = t["name"].lower()
    return len(t["shape"]) == 2 and "attn" not in n and (
        "embed" in n or "lm_head" in n or n in ("token_embd.weight", "output.weight"))


def dedup_report(lib):
    seen, total, saved, emb_total, emb_saved = {}, 0, 0, 0, 0
    shapes = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(lib, "*.keimseed"))):
        cfg = parse(f)
        for t in cfg["tensors"]:
            p = payload(cfg, t)
            h = hashlib.sha256(p).hexdigest()
            total += t["bl"]
            if is_embedding(t):
                emb_total += t["bl"]
                shapes[tuple(t["shape"])].append(os.path.basename(f))
            if h in seen:
                saved += t["bl"]
                if is_embedding(t):
                    emb_saved += t["bl"]
            else:
                seen[h] = (os.path.basename(f), t["name"])
    print(f"payload {total/1e6:.0f}MB exact-dedup saved {saved/1e6:.2f}MB; "
          f"embedding {emb_total/1e6:.0f}MB ({emb_total/total:.1%}), "
          f"embedding dedup saved {emb_saved}B")
    for shape, files in sorted(shapes.items()):
        if len(files) > 1:
            print(f"  same-shape embedding {shape}: {files}")


def cond_bits(sym, ctx, nsym, nctx):
    """Train/test split cross-entropy (bits/symbol), add-0.1 smoothing."""
    cut = len(sym) // 2
    cnt = np.bincount(ctx[:cut] * nsym + sym[:cut],
                      minlength=nctx * nsym).reshape(nctx, nsym).astype(float)
    prob = (cnt + 0.1) / (cnt.sum(1, keepdims=True) + 0.1 * nsym)
    return float(-np.log2(prob[ctx[cut:], sym[cut:]]).mean())


def entropy_report(lib, fname, tname, max_blocks=2_000_000):
    cfg = parse(os.path.join(lib, fname))
    t = [x for x in cfg["tensors"] if x["name"] == tname][0]
    p = np.frombuffer(payload(cfg, t)[:max_blocks * 6], dtype=np.uint8).reshape(-1, 6)
    cand, scale = p[:, 0].astype(np.int64), p[:, 1].astype(np.int64)
    q = []
    for j in range(4):
        q += [p[:, 2 + j] & 15, p[:, 2 + j] >> 4]
    q = [x.astype(np.int64) for x in q]
    z = np.zeros(len(cand), dtype=np.int64)
    order0 = (cond_bits(cand, z, 256, 1) + cond_bits(scale, z, 256, 1)
              + sum(cond_bits(x, z, 16, 1) for x in q))
    ctx = (cond_bits(cand, z, 256, 1) + cond_bits(scale, cand, 256, 256)
           + sum(cond_bits(q[j], (scale // 32) * 16 + (q[j - 1] if j else 0), 16, 128)
                 for j in range(8)))
    print(f"{fname} {tname} {t['shape']}: order0 {order0:.2f} bits/block "
          f"(factor {order0/48:.4f}), context {ctx:.2f} (factor {ctx/48:.4f})")


def enumeration_report(lib):
    enum = [m for m in json.load(open(os.path.join(lib, "enumeration.json")))
            if m["verdict"] == "PASS"]
    groups = collections.defaultdict(list)
    for m in enum:
        groups[(m["family"], round(m["params_b"], 2))].append(m["name"])
    dup = [v for v in groups.values() if len(v) > 1]
    tot = sum(m["params_b"] for m in enum)
    by_name = {m["name"]: m["params_b"] for m in enum}
    dup_params = sum((len(v) - 1) * by_name[v[0]] for v in dup)
    print(f"enumeration PASS {len(enum)} models {tot:.0f}B params; "
          f"same family+size groups {len(dup)} covering "
          f"{sum(len(v) for v in dup)} models; duplicate-copy params "
          f"{dup_params:.0f}B = {dup_params/tot:.1%}")


if __name__ == "__main__":
    lib = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/workspace/seedify-library")
    dedup_report(lib)
    enumeration_report(lib)
    for fname, tname in [("SmolLM2-135M.keimseed", "token_embd.weight"),
                         ("Gemma-3-270M.keimseed", "token_embd.weight"),
                         ("LFM2-350M.keimseed", "token_embd.weight")]:
        if os.path.exists(os.path.join(lib, fname)):
            entropy_report(lib, fname, tname)
