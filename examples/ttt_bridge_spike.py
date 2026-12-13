#!/usr/bin/env python3
"""TTT bridge spike: can test-time-trained fast-weight adapters combine
seeded MLP experts better than static ridge adapters?

Host A = SmolLM2-135M 6bpw export; expert B = SmolLM-135M 3bpw seed
export (archive tier, known confound). Same dims 576/30 layers.
Host attention retained to isolate mixing (as mixing_spike.py).

Bridge per layer: db = MLP_B(xn) norm-matched to host delta da, then
fast-weight low-rank correction db' = db + (db@V)@U^T, rank 32.
TTT arm updates (U,V) online, chunk by chunk, on self-supervised
delta-prediction loss ||db' - da||^2 (host delta as teacher signal;
upper-bound signal -- see doc for LM-loss variant). Static arm fits
the same rank-32 correction offline (ridge + truncated SVD) on the
same adaptation tokens: equal state bytes, equal data.
Also: identity bridge, ridge in/out adapters (prior spike), A alone.
Continual test: adapt prose -> eval -> adapt code -> eval prose
(forgetting), with/without decay-to-anchor safeguard.
"""
import json, struct, re, math, os, time
import numpy as np

HOME = os.path.expanduser('~')
A_ST = f'{HOME}/workspace/.scratch-conductor/smollm2-135m-6bpw.safetensors'
B_ST = f'{HOME}/workspace/.scratch-conductor-train/smollm.safetensors'
TOK = f'{HOME}/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json'
D, L, NH, NKV, HD, VOCAB, SEQ, RANK = 576, 30, 9, 3, 64, 49152, 64, 32

import ctypes
_MM = None
try:
    _MM = ctypes.CDLL(os.environ.get('TTT_MM_SO', os.path.expanduser('~/workspace/.scratch-ttt/mm.so')))
except OSError:
    pass
def mm(a, b):
    a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32)
    if _MM is None:
        return np.einsum('ij,jk->ik', a, b)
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
        if arr.size < 100000: self.cache[k] = out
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

def forward(ids, alpha=0.0, bridge=None, collect=None):
    """bridge: dict l->(V,U) fast-weight correction, or 'identity'."""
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
                collect.setdefault(l, []).append((da.copy(), db.copy()))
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

# --- texts: adaptation (prose/code) disjoint from eval ---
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
    return {l: (np.concatenate([p[0] for p in coll[l]]),
                np.concatenate([p[1] for p in coll[l]])) for l in range(L)}

def static_bridge(pairs, lam_rel=1e-3):
    """Offline rank-RANK fit db->da residual: ridge full + trunc SVD."""
    bridge = {}
    for l in range(L):
        da, db = pairs[l]; R = da - db
        G = np.einsum('ni,nj->ij', db, db)
        G[np.diag_indices_from(G)] += lam_rel * np.trace(G) / D
        W = np.linalg.solve(G, np.einsum('ni,nj->ij', db, R))  # db@W ~= R
        Uu, s, Vt = np.linalg.svd(W, full_matrices=False)
        V = (Uu[:, :RANK] * np.sqrt(s[:RANK])).astype(np.float32)
        U = (Vt[:RANK].T * np.sqrt(s[:RANK])).astype(np.float32)
        bridge[l] = (V, U)
    return bridge

def ttt_bridge(chunk_pairs_list, lr=0.05, decay=0.0, seed=0):
    """Online fast-weight update per chunk: gradient step on
    ||db + (db@V)@U^T - da||^2 / ||da||^2, decay toward anchor (0)."""
    rng = np.random.default_rng(seed)
    bridge = {}
    for l in range(L):
        V = (rng.standard_normal((D, RANK)) / math.sqrt(D)).astype(np.float32)
        bridge[l] = [V, np.zeros((D, RANK), np.float32)]
    losses = []
    for pairs in chunk_pairs_list:
        tot = 0.0
        for l in range(L):
            da, db = pairs[l]; V, U = bridge[l]
            H = mm(db, V); pred = db + mm(H, U.T); err = pred - da
            scale = float((da*da).mean()) + 1e-9
            tot += float((err*err).mean()) / scale
            gU = np.einsum('ni,nj->ij', err, H) / (len(db) * scale)
            gV = np.einsum('ni,nj->ij', db, mm(err, U)) / (len(db) * scale)
            # norm clip (safeguard)
            for g in (gU, gV):
                n = np.linalg.norm(g)
                if n > 10.0: g *= 10.0 / n
            U -= lr * gU; V -= lr * gV
            if decay > 0:
                U *= (1 - decay); V *= (1 - decay) + decay * 0  # anchor U->0
            bridge[l] = [V, U]
        losses.append(tot / L)
    return {l: (bridge[l][0], bridge[l][1]) for l in range(L)}, losses

def bridge_cos(bridge, pairs):
    cs = []
    for l in range(L):
        da, db = pairs[l]
        if bridge == 'identity':
            pred = db
        else:
            V, U = bridge[l]; pred = db + mm(mm(db, V), U.T)
        cs.append(float((pred*da).sum() / (np.linalg.norm(pred)*np.linalg.norm(da))))
    return float(np.mean(cs))

def main():
    t0 = time.time()
    adapt_p = chunks(ADAPT_PROSE, 3)          # 512 tokens
    adapt_c = chunks(ADAPT_CODE, 3)
    ev_p, ev_c = chunks(EVAL_PROSE, 2), chunks(EVAL_CODE, 2)
    print(f'adapt prose {len(adapt_p)} code {len(adapt_c)} eval {len(ev_p)}/{len(ev_c)}', flush=True)
    # collect per-chunk pairs for TTT stream + pooled for static
    stream_p = [collect_pairs([c]) for c in adapt_p]
    stream_c = [collect_pairs([c]) for c in adapt_c]
    pooled_p = {l: (np.concatenate([s[l][0] for s in stream_p]),
                    np.concatenate([s[l][1] for s in stream_p])) for l in range(L)}
    eval_pairs = collect_pairs(ev_p)
    print(f'collect {time.time()-t0:.0f}s identity held-out delta cos '
          f'{bridge_cos("identity", eval_pairs):.3f}', flush=True)

    results = {}
    def report(name, **kw):
        pp, pc = ppl(ev_p, **kw), ppl(ev_c, **kw)
        results[name] = dict(ppl_prose=pp, ppl_code=pc)
        print(f'{name:34s} prose PPL {pp:12.2f} code PPL {pc:12.2f} ({time.time()-t0:.0f}s)', flush=True)
        return pp, pc

    report('A alone')
    for a in (0.1, 0.25):
        report(f'identity bridge a={a}', alpha=a, bridge='identity')
    static = static_bridge(pooled_p)
    print(f'static held-out delta cos {bridge_cos(static, eval_pairs):.3f}', flush=True)
    for a in (0.1, 0.25):
        report(f'static rank32 a={a}', alpha=a, bridge=static)
    for lr in (0.05, 0.2):
        ttt, losses = ttt_bridge(stream_p, lr=lr)
        print(f'TTT lr={lr} adapt loss {losses[0]:.3f}->{losses[-1]:.3f} '
              f'held-out delta cos {bridge_cos(ttt, eval_pairs):.3f}', flush=True)
        report(f'TTT lr={lr} a=0.25', alpha=0.25, bridge=ttt)
        if lr == 0.05:
            report('TTT lr=0.05 a=0.1', alpha=0.1, bridge=ttt)
            # continual: prose-adapted -> code adapt -> prose forgetting
            ttt_pc, _ = ttt_bridge(stream_c, lr=lr)  # fresh code-only for ref
            # continue from prose state: rerun stream p then c in one pass
            ttt_both, _ = ttt_bridge(stream_p + stream_c, lr=lr, decay=0.0)
            report('TTT prose->code a=0.25', alpha=0.25, bridge=ttt_both)
            ttt_both_d, _ = ttt_bridge(stream_p + stream_c, lr=lr, decay=0.02)
            report('TTT prose->code decay a=0.25', alpha=0.25, bridge=ttt_both_d)
    state_bytes = L * 2 * D * RANK * 2  # fp16 U+V per layer
    print(f'bridge state bytes fp16 rank{RANK}: {state_bytes} '
          f'({state_bytes/1e6:.2f} MB); ridge full fp16: {L*2*D*D*2/1e6:.1f} MB', flush=True)
    json.dump(dict(results=results, state_bytes=state_bytes),
              open('/tmp/ttt-bridge-results.json', 'w'), indent=1)
    print('done', time.time() - t0)

if __name__ == '__main__':
    main()
