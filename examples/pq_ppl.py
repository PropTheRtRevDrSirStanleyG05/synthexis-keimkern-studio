#!/usr/bin/env python3
"""Product-VQ whole-model PPL: decisive measurement (2026-12-12).

PQ d=4 K=4096 @3bpw had embedding cosine 0.984 (scalar4 band) in
docs/seedify-shared-vocab-vq.md but no whole-model PPL. This script
quantizes EVERY 2D tensor of SmolLM2-135M (6bpw keimseed export as
source, generation-exact vs original) with PQ variants and scalar
baselines, then measures PPL + greedy generation with a numpy Llama
forward. Norms (1D) kept raw f16 in all methods.

Usage: pq_ppl.py [method ...]   default: orig scalar3 scalar4 pq_shared pq_layer
"""
import json, math, os, re, struct, sys, time
import numpy as np

ST = os.environ.get('PQ_SOURCE', os.path.expanduser(
    '~/workspace/.scratch-pq/source6.safetensors'))
TOK = os.path.expanduser('~/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json')
D, L, NH, NKV, HD, VOCAB = 576, 30, 9, 3, 64, 49152
rng = np.random.default_rng(1234)

def load_st(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode='r')
    out = {}
    for k, v in hdr.items():
        if k == '__metadata__':
            continue
        a, b = v['data_offsets']
        dt = np.float32 if v['dtype'] == 'F32' else np.uint16
        arr = np.frombuffer(mm, dtype=dt, count=(b - a) // dt().itemsize,
                            offset=8 + n + a)
        if v['dtype'] == 'BF16':
            arr = (arr.astype(np.uint32) << 16).view(np.float32)
        out[k] = arr.reshape(v['shape'])
    return out

W0 = load_st(ST)
NAMES2D = [k for k, v in W0.items() if v.ndim == 2]
TOTAL = sum(int(np.prod(W0[k].shape)) for k in W0)

# ---------- tokenizer (byte BPE, digits split) ----------
def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
B2U = bytes_to_unicode()
_tok = json.load(open(TOK))
VOCAB_MAP = _tok['model']['vocab']
ID2SYM = {i: s for s, i in VOCAB_MAP.items()}
RANKS = {}
for i, m in enumerate(_tok['model']['merges']):
    a, b = m.split(' ') if isinstance(m, str) else m
    RANKS[(a, b)] = i
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+""")
def encode(text):
    ids = []
    for chunk in re.findall(r'\d|[^\d]+', text):
        for piece in PAT.findall(chunk):
            mapped = ''.join(B2U[b] for b in piece.encode())
            chars = list(mapped)
            while len(chars) > 1:
                pairs = [(RANKS.get((chars[i], chars[i+1]), 10**9), i)
                         for i in range(len(chars) - 1)]
                r, i = min(pairs)
                if r == 10**9:
                    break
                chars = chars[:i] + [chars[i] + chars[i+1]] + chars[i+2:]
            ids += [VOCAB_MAP[s] for s in chars]
    return ids
U2B = {c: b for b, c in B2U.items()}
def decode(ids):
    return bytes(U2B[c] for i in ids for c in ID2SYM[i]).decode('utf-8', 'replace')

# ---------- forward ----------
def make_forward(W):
    def w(n):
        return np.asarray(W[n], dtype=np.float32)
    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
    def forward(ids):
        T = len(ids)
        pos = np.arange(T)
        inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD))
        ang = pos[:, None] * inv[None, :]
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x = w('model.embed_tokens.weight')[ids].copy()
        for l in range(L):
            xn = rms(x, w(f'model.layers.{l}.input_layernorm.weight'))
            q = (xn @ w(f'model.layers.{l}.self_attn.q_proj.weight').T).reshape(T, NH, HD)
            k = (xn @ w(f'model.layers.{l}.self_attn.k_proj.weight').T).reshape(T, NKV, HD)
            v = (xn @ w(f'model.layers.{l}.self_attn.v_proj.weight').T).reshape(T, NKV, HD)
            for a in (q, k):
                a1, a2 = a[..., :HD//2].copy(), a[..., HD//2:].copy()
                a[..., :HD//2] = a1 * cos[:, None] - a2 * sin[:, None]
                a[..., HD//2:] = a2 * cos[:, None] + a1 * sin[:, None]
            k = np.repeat(k, NH // NKV, 1); v = np.repeat(v, NH // NKV, 1)
            s = np.einsum('thd,shd->hts', q, k) / math.sqrt(HD)
            s += np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
            s -= s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
            x = x + np.einsum('hts,shd->thd', p, v).reshape(T, D) @ \
                w(f'model.layers.{l}.self_attn.o_proj.weight').T
            xn = rms(x, w(f'model.layers.{l}.post_attention_layernorm.weight'))
            g = xn @ w(f'model.layers.{l}.mlp.gate_proj.weight').T
            u = xn @ w(f'model.layers.{l}.mlp.up_proj.weight').T
            x = x + (g / (1 + np.exp(-g)) * u) @ w(f'model.layers.{l}.mlp.down_proj.weight').T
        h = rms(x, w('model.norm.weight'))
        return h @ w('model.embed_tokens.weight').T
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

def evaluate(W, label):
    fwd = make_forward(W)
    out = {}
    for name, text in [('prose', TEXT), ('code', CODE)]:
        ids = encode(text)
        logits = fwd(ids)
        lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        nll = -lp[np.arange(len(ids) - 1), ids[1:]].mean()
        out[name] = float(np.exp(nll))
        out[name + '_tokens'] = len(ids)
    gens = []
    for p in PROMPTS:
        ids = encode(p)
        for _ in range(8):
            nxt = int(np.argmax(fwd(ids)[-1]))
            ids.append(nxt)
            if nxt in (0, 1, 2):
                break
        gens.append(decode(ids))
    out['gen'] = gens
    print(label, json.dumps(out), flush=True)
    return out

# ---------- quantizers ----------
def entropy_bits(codes, k):
    cnt = np.bincount(codes.ravel(), minlength=k).astype(np.float64)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log2(p)).sum())

def scalar_quant(W, bits, group=64):
    out, ent_num, n_sym = {}, 0.0, 0
    qmax = 2 ** (bits - 1) - 1
    for name, a in W.items():
        if a.ndim != 2:
            out[name] = np.asarray(a, np.float32); continue
        x = np.asarray(a, np.float32)
        r, c = x.shape
        pad = (-c) % group
        rec = np.empty_like(x)
        counts = np.zeros(2 ** bits, np.int64)
        for s in range(0, r, 512):
            xp = np.pad(x[s:s+512], ((0, 0), (0, pad))).reshape(-1, group)
            scale = np.abs(xp).max(-1, keepdims=True) / qmax
            scale[scale == 0] = 1
            q = np.clip(np.round(xp / scale), -qmax - 1, qmax)
            counts += np.bincount((q + qmax + 1).astype(np.int64).ravel(),
                                   minlength=2 ** bits)
            rec[s:s+512] = (q * scale).reshape(-1, c + pad)[:, :c]
        p = counts[counts > 0] / counts.sum()
        ent_num += float(-(p * np.log2(p)).sum()) * counts.sum()
        n_sym += counts.sum()
        out[name] = rec
    return out, ent_num / n_sym + 16 / group  # symbol entropy + f16 scale/group

def pq_train(sample, d=4, k=4096, iters=12):
    """sample: (n, d) float32. k-means++-lite init from sample rows."""
    idx = rng.choice(len(sample), size=k, replace=False)
    C = sample[idx].copy()
    from scipy.spatial import cKDTree
    for it in range(iters):
        lab = cKDTree(C).query(sample, workers=4)[1].astype(np.int32)
        for j in range(d):
            C[:, j] = np.bincount(lab, weights=sample[:, j], minlength=k) / \
                np.maximum(np.bincount(lab, minlength=k), 1)
        empty = np.bincount(lab, minlength=k) == 0
        if empty.any():
            C[empty] = sample[rng.choice(len(sample), size=int(empty.sum()))]
    return C

def pq_apply(x, C, scale):
    """x (r,c) float32, encode x/scale subvectors d=4, decode*scale.
    Returns (rec, codes)."""
    r, c = x.shape
    pad = (-c) % 4
    xp = np.pad(x, ((0, 0), (0, pad))).reshape(-1, 4) / scale
    from scipy.spatial import cKDTree
    codes = cKDTree(C).query(xp, workers=4)[1].astype(np.int32)
    rec = (C[codes] * scale).reshape(r, -1)[:, :c]
    return rec.astype(np.float32), codes

def sample_subvecs(names, total=300000):
    parts = []
    per = max(1000, total // len(names))
    for name in names:
        x = np.asarray(W0[name], np.float32)
        scale = float(np.sqrt((x * x).mean())) or 1.0
        flat = (x / scale).ravel()
        idx = rng.choice(len(flat) // 4, size=min(per, len(flat) // 4), replace=False)
        parts.append(flat.reshape(-1, 4)[idx])
    return np.concatenate(parts).astype(np.float32)

def pq_quant(mode):
    """mode: shared (one codebook) | layer (codebook per layer+emb)."""
    t0 = time.time()
    if mode == 'shared':
        C = pq_train(sample_subvecs(NAMES2D))
        books = {None: C}
        key = lambda n: None
    else:
        books = {}
        groups = {}
        for n in NAMES2D:
            g = n.split('.')[2] if n.startswith('model.layers.') else 'emb'
            groups.setdefault(g, []).append(n)
        for g, names in groups.items():
            books[g] = pq_train(sample_subvecs(names, 150000))
        key = lambda n: n.split('.')[2] if n.startswith('model.layers.') else 'emb'
    t_train = time.time() - t0
    out, ent_num, n_code, cos_num, cos_den = {}, 0.0, 0, 0.0, 0.0
    t0 = time.time()
    for name, a in W0.items():
        if a.ndim != 2:
            out[name] = np.asarray(a, np.float32); continue
        x = np.asarray(a, np.float32)
        scale = float(np.sqrt((x * x).mean())) or 1.0
        rec, codes = pq_apply(x, books[key(name)], scale)
        ent_num += entropy_bits(codes, 4096) * len(codes); n_code += len(codes)
        cos_num += float((x * rec).sum()); cos_den += float(np.sqrt((x*x).sum() * (rec*rec).sum()))
        out[name] = rec
    t_enc = time.time() - t0
    # decode-only speed: gather centroids for all codes of largest tensor, scaled to total
    big = max(NAMES2D, key=lambda n: W0[n].size)
    x = np.asarray(W0[big], np.float32)
    _, codes = pq_apply(x, books[key(big)], float(np.sqrt((x*x).mean())))
    t0 = time.time(); _ = books[key(big)][codes]; t_dec_big = time.time() - t0
    book_bytes = sum(c.size * 2 for c in books.values())
    meta = dict(train_s=round(t_train, 1), encode_s=round(t_enc, 1),
                encode_Mw_s=round(TOTAL / t_enc / 1e6, 2),
                decode_Mw_s=round(x.size / max(t_dec_big, 1e-9) / 1e6, 1),
                cos=round(cos_num / cos_den, 4),
                entropy_bpw=round(ent_num / n_code / 4 + book_bytes * 8 / TOTAL, 3),
                codebook_KB=book_bytes // 1024)
    return out, meta

if __name__ == '__main__':
    methods = sys.argv[1:] or ['orig', 'scalar3', 'scalar4', 'pq_shared', 'pq_layer']
    for m in methods:
        t0 = time.time()
        if m == 'orig':
            evaluate(W0, 'orig')
        elif m in ('scalar3', 'scalar4'):
            W, ebpw = scalar_quant(W0, int(m[-1]))
            print(m, 'entropy_bpw', round(ebpw, 3), 'quant_s', round(time.time()-t0, 1), flush=True)
            evaluate(W, m); del W
        elif m in ('pq_shared', 'pq_layer'):
            W, meta = pq_quant(m[3:])
            print(m, json.dumps(meta), flush=True)
            evaluate(W, m); del W
        elif m.startswith('file:'):
            evaluate(load_st(m[5:]), m)
