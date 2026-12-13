#!/usr/bin/env python3
"""Flagship-pair adapter PPL: JEPA alignment + JEPA embeddings test.

Stanley (2026-12-12 15:19 PST): universal tokenizer adapters + TTT
bridge with/without JEPA alignment loss + JEPA embeddings from real
corpus, held-out PPL, adaptation tokens, bytes, adopt/reject verdict.

Flagship experts cannot run today (Mellum/Spark MLP-only seeds, no
host; Bonsai/Maple native, no runner; SenseNova seedifying) -- see
docs/conductor-mixing-risk1.md. Scaled proof on the usable pair:
host SmolLM2-135M 6bpw (generation-usable), expert SmolLM-135M 3bpw
seed export (archive tier, known confound). Same dims 576/30 layers,
shared tokenizer, so the universal-tokenizer adapter is identity here;
its bytes are accounted from docs/universal-tokenizer.md, not
re-measured. What IS measured: whether JEPA alignment loss and
JEPA-structured basis init improve the TTT bridge's held-out PPL at
equal adaptation tokens / equal state bytes.

JEPA form (surface 3, docs/jepa-tokenizer-ttt.md): adapted expert
delta db' must predict the future universal latent z = Proj(mean of
host residual states t+1..t+4 at that layer), Proj a fixed random
orthonormal 576->64 map (the shared latent space). Predictor
P: 576 -> rank32 -> 64, shared across layers, pretrained on HOST
deltas da -> z on the adaptation corpus, then FROZEN (anchored on
host/universal dynamics; training it on expert states would let it
chase the adapter). Alignment loss lambda*||P(db')-z||^2/||z||^2
added to delta imitation ||db'-da||^2/||da||^2.

JEPA-embedding arm: bridge basis V initialised from the top-32
input directions of the JEPA predictor (structured subspace learned
from real corpus activations) instead of random -- the scaled analog
of JEPA-pretrained universal embeddings initialising the adapter.

Arms (all rank-32, alpha fusion (1-a)*da + a*db', lr 0.05, online
1 step/chunk, snapshots at 3/6/12/16 chunks = 192/384/768/1024 tok):
  A alone, identity bridge, TTT delta-only, TTT delta+align l=0.5,
  TTT delta+align l=2.0, TTT align-only l=2.0, JEPA-init delta,
  JEPA-init delta+align l=2.0. Held-out prose/code PPL disjoint from
  adaptation corpus (repo docs/code adapt; fixed eval texts).
"""
import json, struct, re, math, os, time
import numpy as np

HOME = os.path.expanduser('~')
A_ST = f'{HOME}/workspace/.scratch-conductor-train/smollm2-135m-6bpw.safetensors'
B_ST = f'{HOME}/workspace/.scratch-conductor-train/smollm.safetensors'
TOK = f'{HOME}/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json'
D, L, NH, NKV, HD, SEQ, RANK, ZD = 576, 30, 9, 3, 64, 64, 32, 64

import ctypes
_MM = None
try:
    _MM = ctypes.CDLL(os.environ.get(
        'JEPA_MM_SO', os.path.expanduser('~/workspace/.scratch-jepa-ppl/mm.so')))
except OSError:
    pass
def mm(a, b):
    a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32)
    if _MM is None:
        return a @ b
    c = np.empty((a.shape[0], b.shape[1]), np.float32)
    f = ctypes.POINTER(ctypes.c_float)
    _MM.mm_f32(a.ctypes.data_as(f), b.ctypes.data_as(f), c.ctypes.data_as(f),
               a.shape[0], a.shape[1], b.shape[1])
    return c

class LazyW:
    def __init__(self, path):
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]; self.hdr = json.loads(f.read(n))
        self.raw = np.memmap(path, dtype=np.uint8, mode='r'); self.base = 8 + n
        self.cache = {}
    def __getitem__(self, k):
        if k in self.cache: return self.cache[k]
        v = self.hdr[k]; a, b = v['data_offsets']
        arr = np.frombuffer(self.raw, dtype=np.float32, count=(b - a) // 4,
                            offset=self.base + a).reshape(v['shape'])
        out = np.ascontiguousarray(arr.T) if arr.ndim == 2 else np.array(arr)
        if arr.size < 100000 or 'embed' in k: self.cache[k] = out
        return out
WA, WB = LazyW(A_ST), LazyW(B_ST)

def _b2u():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
B2U = _b2u(); _tok = json.load(open(TOK)); VMAP = _tok['model']['vocab']; RANKS = {}
for i, m in enumerate(_tok['model']['merges']):
    a, b = m.split(' ') if isinstance(m, str) else m; RANKS[(a, b)] = i
PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")
def _bpe(word):
    chars = list(word)
    while len(chars) > 1:
        r, i = min((RANKS.get((chars[i], chars[i+1]), 10**9), i) for i in range(len(chars) - 1))
        if r == 10**9: break
        chars = chars[:i] + [chars[i] + chars[i+1]] + chars[i+2:]
    return chars
def encode(text):
    ids = []
    for chunk in re.findall(r'\d|[^\d]+', text):
        for piece in PAT.findall(chunk):
            for sym in _bpe(''.join(B2U[b] for b in piece.encode('utf-8'))):
                ids.append(VMAP[sym])
    return ids

def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
def rope(x, cos, sin):
    x1, x2 = x[..., :HD//2], x[..., HD//2:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
def attn(xn, l, cos, sin):
    T = xn.shape[0]
    q = mm(xn, WA[f'model.layers.{l}.self_attn.q_proj.weight']).reshape(T, NH, HD)
    k = mm(xn, WA[f'model.layers.{l}.self_attn.k_proj.weight']).reshape(T, NKV, HD)
    v = mm(xn, WA[f'model.layers.{l}.self_attn.v_proj.weight']).reshape(T, NKV, HD)
    q = rope(q, cos[:, None, :], sin[:, None, :]); k = rope(k, cos[:, None, :], sin[:, None, :])
    k = np.repeat(k, NH // NKV, 1); v = np.repeat(v, NH // NKV, 1)
    s = np.einsum('thd,shd->hts', q, k) / math.sqrt(HD)
    s += np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
    s -= s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
    return mm(np.einsum('hts,shd->thd', p, v).reshape(T, D),
              WA[f'model.layers.{l}.self_attn.o_proj.weight'])
def mlp(W, xn, l):
    g = mm(xn, W[f'model.layers.{l}.mlp.gate_proj.weight'])
    u = mm(xn, W[f'model.layers.{l}.mlp.up_proj.weight'])
    return mm(g / (1 + np.exp(-g)) * u, W[f'model.layers.{l}.mlp.down_proj.weight'])
def norm_match(db, da):
    s = np.sqrt((da*da).mean(-1, keepdims=True) + 1e-6) / np.sqrt((db*db).mean(-1, keepdims=True) + 1e-6)
    return db * s

# fixed universal latent projection (shared space), orthonormal rows
_rng = np.random.default_rng(7)
PROJ, _ = np.linalg.qr(_rng.standard_normal((D, ZD)).astype(np.float32))  # D x ZD
PROJ = np.ascontiguousarray(PROJ, np.float32)

def forward(ids, alpha=0.0, bridge=None, collect=None):
    T = len(ids); pos = np.arange(T)
    inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD)); ang = pos[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x = WA['model.embed_tokens.weight'].T[ids].copy()
    for l in range(L):
        xn = rms(x, WA[f'model.layers.{l}.input_layernorm.weight'])
        x = x + attn(xn, l, cos, sin)
        xn2 = rms(x, WA[f'model.layers.{l}.post_attention_layernorm.weight'])
        da = mlp(WA, xn2, l)
        if collect is not None or alpha > 0:
            db = norm_match(mlp(WB, xn2, l), da)
            if collect is not None:
                # future latent: mean host residual t+1..t+4 (post-MLP state
                # approx x+da), projected to universal space
                fut = x + da
                z = np.zeros((T, ZD), np.float32)
                for k in range(1, 5):
                    z[:-k] += mm(fut[k:], PROJ) / 4.0
                    z[-k:] += mm(fut[-1:], PROJ) / 4.0
                collect.setdefault(l, []).append((da.copy(), db.copy(), z))
            if alpha > 0:
                if bridge not in (None, 'identity'):
                    V, U = bridge[l]
                    db = db + mm(mm(db, V), U.T)
                delta = (1 - alpha) * da + alpha * db
            else:
                delta = da
        else:
            delta = da
        x = x + delta
    return mm(rms(x, WA['model.norm.weight']), WA['model.embed_tokens.weight'])

def ppl(chunks, **kw):
    tot, cnt = 0.0, 0
    for ids in chunks:
        lg = forward(ids, **kw)[:-1].astype(np.float64)
        lg -= lg.max(-1, keepdims=True)
        lse = np.log(np.exp(lg).sum(-1)); tgt = np.array(ids[1:])
        tot += float((lse - lg[np.arange(len(tgt)), tgt]).sum()); cnt += len(tgt)
    return math.exp(tot / cnt)

ADAPT_PROSE = open(os.path.expanduser(
    '~/workspace/research/synthexis-keimkern-studio/docs/keimkern-core.md')).read()
ADAPT_CODE = open(os.path.expanduser(
    '~/workspace/research/synthexis-keimkern-studio/src/combined.rs')).read()
EVAL_PROSE = """
Learning a new language takes time and patience, but it can also be a lot of fun. The best way to begin is to listen to the language every day, even if you only understand a few words at first. Songs, films, and simple stories can help you get used to the sounds and rhythm of speech. It is also important to speak from the very beginning, even if you make many mistakes. Most people are happy to help, and they will not mind if your grammar is not perfect. Writing a few sentences each day in a notebook is another good habit.
The garden behind the house was small, but it produced a surprising amount of food. In spring, David planted rows of beans, peas, and carrots, and set out young tomato plants when the weather grew warm. He watered the garden early in the morning before the sun became too strong, and he pulled weeds whenever he had a spare moment. By midsummer, the tomato plants were taller than he was, and the branches were heavy with red fruit. His neighbors often found bags of vegetables on their doorsteps.
"""
EVAL_CODE = """
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)
def quicksort(items):
    if len(items) <= 1:
        return items
    pivot = items[0]
    smaller = [x for x in items[1:] if x < pivot]
    larger = [x for x in items[1:] if x >= pivot]
    return quicksort(smaller) + [pivot] + quicksort(larger)
class Stack:
    def __init__(self):
        self.items = []
    def push(self, item):
        self.items.append(item)
    def pop(self):
        return self.items.pop()
"""
def chunks(text, n, skip=0):
    ids = encode(text)[skip*SEQ:]
    return [ids[i:i+SEQ] for i in range(0, min(len(ids), n*SEQ), SEQ)
            if len(ids[i:i+SEQ]) == SEQ]

def collect_pairs(chunk_list):
    coll = {}
    for ids in chunk_list:
        forward(ids, collect=coll)
    return {l: tuple(np.concatenate([p[i] for p in coll[l]]) for i in range(3))
            for l in range(L)}

# --- JEPA predictor: shared, pretrained on host da -> z, then frozen ---
def train_predictor(stream, epochs=15, lr=0.005, seed=1):
    rng = np.random.default_rng(seed)
    W1 = (rng.standard_normal((D, RANK)) / math.sqrt(D)).astype(np.float32)
    W2 = np.zeros((RANK, ZD), np.float32)
    # pooled subsample across layers/chunks for speed
    das, zs = [], []
    for pairs in stream:
        for l in range(0, L, 3):
            da, _, z = pairs[l]
            das.append(da[::2]); zs.append(z[::2])
    X = np.concatenate(das); Z = np.concatenate(zs)
    X = X / np.sqrt((X*X).mean(-1, keepdims=True) + 1e-9)
    Z = Z / np.sqrt((Z*Z).mean(-1, keepdims=True) + 1e-9)
    zscale = 1.0
    m1 = np.zeros_like(W1); v1 = np.zeros_like(W1)
    m2 = np.zeros_like(W2); v2 = np.zeros_like(W2)
    n = len(X); bs = 512; step = 0
    for ep in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]; xb, zb = X[idx], Z[idx]
            H = mm(xb, W1); pred = mm(H, W2); err = pred - zb
            gW2 = mm(H.T, err) * (2.0 / (len(idx) * zscale))
            gH = mm(err, W2.T) * (2.0 / zscale)
            gW1 = mm(xb.T, gH) / len(idx)
            step += 1
            for W, g, m, v in ((W1, gW1, m1, v1), (W2, gW2, m2, v2)):
                m[:] = 0.9*m + 0.1*g; v[:] = 0.999*v + 0.001*g*g
                W -= lr * (m/(1-0.9**step)) / (np.sqrt(v/(1-0.999**step)) + 1e-8)
    # held-out energy on eval pairs supplied by caller via closure-free eval
    return W1, W2, zscale

def predictor_energy(W1, W2, pairs, which=0):
    tot, cnt = 0.0, 0
    for l in range(L):
        da, db, z = pairs[l]
        src = da if which == 0 else db
        src = src / np.sqrt((src*src).mean(-1, keepdims=True) + 1e-9)
        zn = z / np.sqrt((z*z).mean(-1, keepdims=True) + 1e-9)
        pred = mm(mm(src, W1), W2)
        tot += float(((pred - zn)**2).mean()); cnt += 1
    return tot / cnt

def ttt_bridge(stream, lr=0.05, lam=0.0, predictor=None, v_init=None,
               snapshots=(3, 6, 12, 16), seed=0):
    """Online bridge; returns {snapshot_chunk: bridge}, losses.
    lam>0 adds JEPA alignment through frozen predictor."""
    rng = np.random.default_rng(seed)
    bridge = {}
    for l in range(L):
        if v_init is not None:
            V = v_init.copy()
        else:
            V = (rng.standard_normal((D, RANK)) / math.sqrt(D)).astype(np.float32)
        bridge[l] = [V, np.zeros((D, RANK), np.float32)]
    snaps, losses = {}, []
    for ci, pairs in enumerate(stream, 1):
        tot = 0.0
        for l in range(L):
            da, db, z = pairs[l]; V, U = bridge[l]
            H = mm(db, V); pred = db + mm(H, U.T); err = pred - da
            scale = float((da*da).mean()) + 1e-9
            tot += float((err*err).mean()) / scale
            G = err * (2.0 / scale)  # dL/dpred, delta term
            if lam != 0.0 and predictor is not None:
                W1, W2, zscale = predictor
                da_rms = math.sqrt(scale)
                pred_n = pred / da_rms
                zn = z / np.sqrt((z*z).mean(-1, keepdims=True) + 1e-9)
                q = mm(mm(pred_n, W1), W2); qerr = q - zn
                lam_eff = 2.0 if lam == float('inf') else lam
                gq = qerr * (2.0 * lam_eff / zscale)
                G_align = mm(mm(gq, W2.T), W1.T) / da_rms
                G = G_align if lam == float('inf') else G + G_align
            gU = mm(G.T, H) / len(db)
            gV = mm(db.T, mm(G, U)) / len(db)
            for g in (gU, gV):
                gn = np.linalg.norm(g)
                if gn > 10.0: g *= 10.0 / gn
            U -= lr * gU; V -= lr * gV
            bridge[l] = [V, U]
        losses.append(tot / L)
        if ci in snapshots:
            snaps[ci] = {l: (bridge[l][0].copy(), bridge[l][1].copy()) for l in range(L)}
    return snaps, losses

def bridge_cos(bridge, pairs):
    cs = []
    for l in range(L):
        da, db, _ = pairs[l]
        if bridge == 'identity':
            pred = db
        else:
            V, U = bridge[l]; pred = db + mm(mm(db, V), U.T)
        cs.append(float((pred*da).sum() / (np.linalg.norm(pred)*np.linalg.norm(da))))
    return float(np.mean(cs))

def main():
    t0 = time.time()
    # adaptation stream: alternate prose/code chunks, 16 total = 1024 tok
    adapt_p = chunks(ADAPT_PROSE, 8); adapt_c = chunks(ADAPT_CODE, 8)
    stream_ids = [c for pair in zip(adapt_p, adapt_c) for c in pair]
    ev_p, ev_c = chunks(EVAL_PROSE, 1), chunks(EVAL_CODE, 1)
    print(f'adapt {len(stream_ids)} chunks eval {len(ev_p)}/{len(ev_c)}', flush=True)
    stream = [collect_pairs([c]) for c in stream_ids]
    eval_pairs = collect_pairs(ev_p + ev_c)
    print(f'collect {time.time()-t0:.0f}s identity held-out delta cos '
          f'{bridge_cos("identity", eval_pairs):.3f}', flush=True)

    W1, W2, zscale = train_predictor(stream)
    predictor = (W1, W2, zscale)
    e_host = predictor_energy(W1, W2, eval_pairs, 0)
    e_exp = predictor_energy(W1, W2, eval_pairs, 1)
    print(f'JEPA predictor held-out rel energy: host da {e_host:.3f} '
          f'expert db {e_exp:.3f} (1.0 = predict zero)', flush=True)
    # JEPA-structured basis init: top input directions of predictor
    Uu, s, _ = np.linalg.svd(W1, full_matrices=False)
    v_jepa = np.ascontiguousarray(Uu[:, :RANK] / math.sqrt(D), np.float32)

    results = {}
    def report(name, **kw):
        pp, pc = ppl(ev_p, **kw), ppl(ev_c, **kw)
        results[name] = dict(ppl_prose=pp, ppl_code=pc)
        print(f'{name:38s} prose PPL {pp:12.2f} code PPL {pc:12.2f} ({time.time()-t0:.0f}s)', flush=True)
        return pp, pc

    report('A alone')
    for a in (0.1, 0.25):
        report(f'identity bridge a={a}', alpha=a, bridge='identity')

    arms = [
        ('TTT delta-only', dict(lam=0.0)),
        ('TTT delta+align l=0.5', dict(lam=0.5, predictor=predictor)),
        ('TTT delta+align l=2.0', dict(lam=2.0, predictor=predictor)),
        ('TTT align-only', dict(lam=float('inf'), predictor=predictor)),
        ('JEPA-init delta', dict(lam=0.0, v_init=v_jepa)),
        ('JEPA-init delta+align l=2.0', dict(lam=2.0, predictor=predictor, v_init=v_jepa)),
    ]
    for name, kw in arms:
        snaps, losses = ttt_bridge(stream, **kw)
        for ci in (3, 16):
            b = snaps[ci]
            print(f'{name} @{ci*SEQ}tok held-out delta cos {bridge_cos(b, eval_pairs):.3f}',
                  flush=True)
            report(f'{name} @{ci*SEQ}tok a=0.1', alpha=0.1, bridge=b)
        report(f'{name} @1024tok a=0.25', alpha=0.25, bridge=snaps[16])

    bridge_bytes = L * 2 * D * RANK * 2          # fp16 U+V
    predictor_bytes = (D * RANK + RANK * ZD) * 2  # fp16 shared
    print(f'bridge state fp16: {bridge_bytes} B ({bridge_bytes/1e6:.2f} MB); '
          f'JEPA predictor shared fp16: {predictor_bytes} B; '
          f'universal adapter (prior doc): 172-348 KiB/expert', flush=True)
    json.dump(dict(results=results, bridge_bytes=bridge_bytes,
                   predictor_bytes=predictor_bytes,
                   predictor_energy_host=e_host, predictor_energy_expert=e_exp),
              open('/tmp/jepa-adapter-ppl-results.json', 'w'), indent=1)
    print('done', time.time() - t0)

if __name__ == '__main__':
    main()
