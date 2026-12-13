#!/usr/bin/env python3
"""Double-quant cost: seedify from lower GGUF quants (2026-12-12).

For each SmolLM2-135M GGUF source (f16/Q8_0/Q6_K/Q5_K_M/Q4_K_M; Q4 minimum source, no Q3
from mradermacher/SmolLM2-135M-GGUF), using the built keimseed binary:
  1. export-source  -> exact dequantized weights seedify sees
  2. seedify --preset flagship (entropy-4bit+G128) -> export
  3. seedify archive v2 3bpw -> export
Then numpy Llama forward (same texts/prompts as pq_ppl.py) measures
prose/code PPL + greedy generation for source / flagship / archive,
plus cosine of each stage vs the f16 source. This isolates the
double-quant penalty: (quant -> seed) vs (f16 -> seed).

Usage: gguf_lower_quant_ppl.py <keimseed-bin> <models-dir> [quant ...]
Scratch safetensors are written under <models-dir>/work and removed.
"""
import json, math, os, re, struct, subprocess, sys
import numpy as np

BIN = sys.argv[1]
MODELS = sys.argv[2]
QUANTS = sys.argv[3:] or ["f16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
TOK = os.path.expanduser(
    "~/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json")
D, L, NH, NKV, HD = 576, 30, 9, 3, 64
WORK = os.path.join(MODELS, "work")
os.makedirs(WORK, exist_ok=True)

def run(*args):
    r = subprocess.run([BIN, *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{args}: {r.stderr.strip()[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])

def load_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        arr = np.frombuffer(mm, dtype=np.float32, count=(b - a) // 4,
                            offset=8 + n + a)
        out[k] = np.array(arr).reshape(v["shape"])
    return out

def gguf_to_hf(W):
    """GGUF llama names -> HF SmolLM2 names (tied embed = lm_head)."""
    out = {"model.embed_tokens.weight": W["token_embd.weight"],
           "model.norm.weight": W["output_norm.weight"]}
    m = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
         "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
         "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
         "ffn_down": "mlp.down_proj"}
    for k, v in W.items():
        mm = re.match(r"blk\.(\d+)\.(.+)\.weight$", k)
        if mm and mm.group(2) in m:
            out[f"model.layers.{mm.group(1)}.{m[mm.group(2)]}.weight"] = v
    # GGUF q/k rows are RoPE-permuted vs HF (llama.cpp convert permute);
    # undo it with the inverse reshape.
    for l in range(L):
        for proj, nh in [("q_proj", NH), ("k_proj", NKV)]:
            key = f"model.layers.{l}.self_attn.{proj}.weight"
            w = out[key]
            # inverse of convert permute reshape(nh,2,hd/2,dim).swapaxes(1,2)
            out[key] = w.reshape(nh, w.shape[0] // nh // 2, 2, w.shape[1]) \
                        .swapaxes(1, 2).reshape(w.shape).copy()
    return out

# ---- tokenizer + forward: same as pq_ppl.py ----
def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
B2U = bytes_to_unicode()
_tok = json.load(open(TOK))
VOCAB_MAP = _tok["model"]["vocab"]
ID2SYM = {i: s for s, i in VOCAB_MAP.items()}
RANKS = {}
for i, m in enumerate(_tok["model"]["merges"]):
    a, b = m.split(" ") if isinstance(m, str) else m
    RANKS[(a, b)] = i
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+""")
def encode(text):
    ids = []
    for chunk in re.findall(r"\d|[^\d]+", text):
        for piece in PAT.findall(chunk):
            mapped = "".join(B2U[b] for b in piece.encode())
            chars = list(mapped)
            while len(chars) > 1:
                pairs = [(RANKS.get((chars[i], chars[i + 1]), 10**9), i)
                         for i in range(len(chars) - 1)]
                r, i = min(pairs)
                if r == 10**9:
                    break
                chars = chars[:i] + [chars[i] + chars[i + 1]] + chars[i + 2:]
            ids += [VOCAB_MAP[s] for s in chars]
    return ids
U2B = {c: b for b, c in B2U.items()}
def decode(ids):
    return bytes(U2B[c] for i in ids for c in ID2SYM[i]).decode("utf-8", "replace")

def make_forward(W):
    def w(n):
        return np.asarray(W[n], dtype=np.float32)
    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
    def forward(ids):
        T = len(ids); pos = np.arange(T)
        inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD))
        ang = pos[:, None] * inv[None, :]
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x = w("model.embed_tokens.weight")[ids].copy()
        for l in range(L):
            xn = rms(x, w(f"model.layers.{l}.input_layernorm.weight"))
            q = (xn @ w(f"model.layers.{l}.self_attn.q_proj.weight").T).reshape(T, NH, HD)
            k = (xn @ w(f"model.layers.{l}.self_attn.k_proj.weight").T).reshape(T, NKV, HD)
            v = (xn @ w(f"model.layers.{l}.self_attn.v_proj.weight").T).reshape(T, NKV, HD)
            for a in (q, k):
                a1, a2 = a[..., :HD//2].copy(), a[..., HD//2:].copy()
                a[..., :HD//2] = a1 * cos[:, None] - a2 * sin[:, None]
                a[..., HD//2:] = a2 * cos[:, None] + a1 * sin[:, None]
            k = np.repeat(k, NH // NKV, 1); v = np.repeat(v, NH // NKV, 1)
            s = np.einsum("thd,shd->hts", q, k) / math.sqrt(HD)
            s += np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
            s -= s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
            x = x + np.einsum("hts,shd->thd", p, v).reshape(T, D) @ \
                w(f"model.layers.{l}.self_attn.o_proj.weight").T
            xn = rms(x, w(f"model.layers.{l}.post_attention_layernorm.weight"))
            g = xn @ w(f"model.layers.{l}.mlp.gate_proj.weight").T
            u = xn @ w(f"model.layers.{l}.mlp.up_proj.weight").T
            x = x + (g / (1 + np.exp(-g)) * u) @ w(f"model.layers.{l}.mlp.down_proj.weight").T
        h = rms(x, w("model.norm.weight"))
        return h @ w("model.embed_tokens.weight").T
    return forward

TEXT = ("The history of the steam engine stretches back into the ancient world, "
        "but it was only in the eighteenth century that practical engines began to "
        "power factories, mines, and locomotives across Britain. Engineers such as "
        "James Watt improved efficiency by adding a separate condenser, which reduced "
        "fuel consumption and made steam power economical for a wide range of "
        "industrial uses. By the middle of the nineteenth century, railways had "
        "transformed travel and trade, shrinking journeys that once took days into "
        "a matter of hours. The same principles of thermodynamics that governed those "
        "engines still describe modern power stations, where steam turbines generate "
        "much of the electricity used in homes and cities around the world today.")
CODE = ("def quicksort(values):\n    if len(values) <= 1:\n        return values\n"
        "    pivot = values[len(values) // 2]\n    left = [v for v in values if v < pivot]\n"
        "    middle = [v for v in values if v == pivot]\n"
        "    right = [v for v in values if v > pivot]\n"
        "    return quicksort(left) + middle + quicksort(right)\n")
PROMPTS = ["The capital of France is", "17 + 25 =", "Water is made of hydrogen and"]

def evaluate(W):
    fwd = make_forward(W); out = {}
    for name, text in [("prose", TEXT), ("code", CODE)]:
        ids = encode(text); logits = fwd(ids)
        lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        out[name] = float(np.exp(-lp[np.arange(len(ids) - 1), ids[1:]].mean()))
    gens = []
    for p in PROMPTS:
        ids = encode(p)
        # KV-cached greedy decode (same math as fwd, last-position only)
        cache = [None] * L
        def step(tok, pos):
            inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD))
            ang = pos * inv
            cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
            def rms(x, g):
                return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
            x = np.asarray(W["model.embed_tokens.weight"], np.float32)[tok].copy()
            for l in range(L):
                xn = rms(x, np.asarray(W[f"model.layers.{l}.input_layernorm.weight"], np.float32))
                q = (np.asarray(W[f"model.layers.{l}.self_attn.q_proj.weight"], np.float32) @ xn).reshape(NH, HD)
                k = (np.asarray(W[f"model.layers.{l}.self_attn.k_proj.weight"], np.float32) @ xn).reshape(NKV, HD)
                v = (np.asarray(W[f"model.layers.{l}.self_attn.v_proj.weight"], np.float32) @ xn).reshape(NKV, HD)
                for a in (q, k):
                    a1, a2 = a[:, :HD//2].copy(), a[:, HD//2:].copy()
                    a[:, :HD//2] = a1 * cos - a2 * sin
                    a[:, HD//2:] = a2 * cos + a1 * sin
                if cache[l] is None:
                    cache[l] = (k[None], v[None])
                else:
                    cache[l] = (np.concatenate([cache[l][0], k[None]]),
                                np.concatenate([cache[l][1], v[None]]))
                kk = np.repeat(cache[l][0], NH // NKV, 1)  # T,NKV,HD -> T,NH,HD
                vv = np.repeat(cache[l][1], NH // NKV, 1)
                sc = np.einsum("hd,thd->ht", q, kk) / math.sqrt(HD)
                sc -= sc.max(-1, keepdims=True); e = np.exp(sc)
                att = np.einsum("ht,thd->hd", e / e.sum(-1, keepdims=True), vv).reshape(D)
                x = x + np.asarray(W[f"model.layers.{l}.self_attn.o_proj.weight"], np.float32) @ att
                xn = rms(x, np.asarray(W[f"model.layers.{l}.post_attention_layernorm.weight"], np.float32))
                g = np.asarray(W[f"model.layers.{l}.mlp.gate_proj.weight"], np.float32) @ xn
                u = np.asarray(W[f"model.layers.{l}.mlp.up_proj.weight"], np.float32) @ xn
                x = x + np.asarray(W[f"model.layers.{l}.mlp.down_proj.weight"], np.float32) @ (g / (1 + np.exp(-g)) * u)
            h = rms(x, np.asarray(W["model.norm.weight"], np.float32))
            return np.asarray(W["model.embed_tokens.weight"], np.float32) @ h
        logits = None
        for pos, tok in enumerate(ids):
            logits = step(tok, pos)
        for _ in range(8):
            nxt = int(np.argmax(logits)); ids.append(nxt)
            if nxt in (0, 1, 2):
                break
            logits = step(nxt, len(ids) - 1)
        gens.append(decode(ids))
    out["gen"] = gens
    return out

def cosine_vs(W, ref):
    dot = na = nb = 0.0
    for k, v in ref.items():
        a = np.asarray(W[k], np.float64).ravel()
        b = np.asarray(v, np.float64).ravel()
        dot += float(a @ b); na += float(a @ a); nb += float(b @ b)
    return dot / math.sqrt(na * nb)

results = {}
ref = None
for q in QUANTS:
    src = os.path.join(MODELS, f"SmolLM2-135M.{q}.gguf")
    if not os.path.exists(src):
        print(q, "MISSING", flush=True); continue
    info = run("info", "--input", src)
    types = {}
    for t in info["tensors"]:
        types[t["dtype"]] = types.get(t["dtype"], 0) + 1
    entry = {"source_bytes": os.path.getsize(src), "tensor_types": types}
    stages = {}
    # 1. source alone (exact dequant)
    st = os.path.join(WORK, f"{q}-source.safetensors")
    run("export-source", "--input", src, "--out", st)
    stages["source"] = gguf_to_hf(load_st(st)); os.remove(st)
    if q == "f16":
        ref = stages["source"]
    # 2. flagship entropy-4bit+G128
    seed = os.path.join(WORK, f"{q}.keimf4g")
    if os.path.exists(seed):
        entry["flagship_report"] = {"checkpoint_bytes": os.path.getsize(seed),
            "effective_bpw": os.path.getsize(seed) * 8 / info["weights"],
            "cosine": None, "weights": info["weights"]}
    else:
        rep = run("seedify", "--input", src, "--out", seed, "--preset", "flagship")
        entry["flagship_report"] = {k: rep[k] for k in
            ("checkpoint_bytes", "effective_bpw", "cosine", "weights")}
    st = os.path.join(WORK, f"{q}-flagship.safetensors")
    run("export", "--seed", seed, "--out", st)
    stages["flagship"] = gguf_to_hf(load_st(st))
    os.remove(st)
    # 3. archive seed 3bpw v2
    seed = os.path.join(WORK, f"{q}.keimseed")
    if os.path.exists(seed):
        entry["archive_report"] = {"checkpoint_bytes": os.path.getsize(seed),
            "bits_per_weight": os.path.getsize(seed) * 8 / info["weights"],
            "cosine": None, "weights": info["weights"]}
    else:
        rep = run("seedify", "--input", src, "--out", seed,
                  "--bpw", "3", "--preset", "v2", "--candidates", "128")
        entry["archive_report"] = {k: rep[k] for k in
            ("checkpoint_bytes", "bits_per_weight", "cosine", "weights")}
    st = os.path.join(WORK, f"{q}-archive.safetensors")
    run("export", "--seed", seed, "--out", st)
    stages["archive"] = gguf_to_hf(load_st(st))
    os.remove(st)
    for stage, W in stages.items():
        # Archive 3bpw at 135M is measured garbage for every source
        # (docs/seedify-fidelity.md); cosine vs f16 is the informative
        # double-quant metric there, PPL/gen measured source+flagship.
        ev = evaluate(W) if stage != "archive" else {}
        if ref is not None:
            ev["cosine_vs_f16"] = cosine_vs(W, ref)
        ev["cosine_vs_source"] = cosine_vs(W, stages["source"])
        entry[stage] = ev
        print(q, stage, json.dumps(ev), flush=True)
    results[q] = entry
    with open(os.path.join(WORK, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(q, "types", types, "srcMB", entry["source_bytes"] // 10**6, flush=True)

with open(os.path.join(WORK, "results.json"), "w") as f:
    json.dump(results, f, indent=1)
print("DONE", os.path.join(WORK, "results.json"))
