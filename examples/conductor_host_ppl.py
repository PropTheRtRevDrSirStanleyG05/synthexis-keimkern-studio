#!/usr/bin/env python3
"""Decisive mixed-vs-single test for the Chimera conductor host.

Mechanism pair (Risk1 protocol, docs/conductor-mixing-risk1.md):
host A = SmolLM2-135M 6bpw seed, expert B = SmolLM-135M 3bpw library
seed (archive-tier confound retained and labelled). Same dims
576/30 layers/vocab 49152, seq 32, alpha=0.1, db norm-matched to da,
per-layer rank-32 TTT bridge correction db' = db + gate*(db@V)@U^T.

Arms, identical parameterisation, adaptation to >=10k tokens with
snapshots 0/192/384/768/2k/5k/10k:
  single-best   A alone
  identity      fused, U=0 (0 adaptation tokens)
  delta-TTT     safeguarded delta-loss (replay+anchor+surprise+gate),
                pairs collected from the pure host stream (Risk1)
  LM-loss       same (V,U,gate) trained end-to-end on next-token loss,
                analytic backprop through the frozen host, Adam
  LM+JEPA       LM-loss with per-layer alpha scaled by JEPA-energy
                gate factor exp(-(1-cos(db,da))/0.5) from 768 tokens
Plus routed-alternate (equal active MLP bytes) evals at the end.

Weights are decoded directly from the .keimseed files (numpy
vectorised unpack, verified against the scratch safetensors export
when present). Corpus: repo docs/eval/README token ids (cached
corpus-ids.npy if present, else built); eval prose/code are the
Risk1 held-out texts, disjoint from adaptation.
"""
import argparse, json, math, os, re, struct, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--tokens', type=int, default=10240)
ap.add_argument('--lm-lr', type=float, default=6e-3)
ap.add_argument('--alpha', type=float, default=0.1)
ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--out', default=os.path.expanduser('~/workspace/.scratch-conductor-host/results.json'))
ap.add_argument('--bench', action='store_true')
ap.add_argument('--skip-gradcheck', action='store_true')
ap.add_argument('--arms', default='delta,lm,jepa')
ap.add_argument('--lm-name', default='LM-loss')
args = ap.parse_args()

HOME = os.path.expanduser('~')
LIB = f'{HOME}/workspace/seedify-library'
A_SEED = f'{LIB}/teachers/SmolLM2-135M/SmolLM2-135M-6bpw.keimseed'
B_SEED = f'{LIB}/SmolLM-135M.keimseed'
TOK = f'{LIB}/teachers/SmolLM2-135M/tokenizer.json'
REPO = f'{HOME}/workspace/research/synthexis-keimkern-studio'
D, L, NH, NKV, HD, VOCAB, SEQ, RANK = 576, 30, 9, 3, 64, 49152, 32, args.rank
ALPHA = args.alpha
t0 = time.time()
def log(*a): print(f'[{time.time()-t0:.0f}s]', *a, flush=True)

# ------------------------------------------------------------ seed decode
def mix64(v):
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9 & 0xFFFFFFFFFFFFFFFF
    v = (v ^ (v >> 27)) * 0x94d049bb133111eb & 0xFFFFFFFFFFFFFFFF
    return (v ^ (v >> 31)) & 0xFFFFFFFFFFFFFFFF
def basis_table(block, k, cand, master):
    # basis_c[c,kk,i] trit, mirrors seedify BasisSet::new
    out = np.zeros((cand, k, block), np.float32)
    for c in range(cand):
        seed = mix64(master ^ ((c * 0xbf58476d1ce4e5b9) & 0xFFFFFFFFFFFFFFFF))
        for kk in range(k):
            x = seed ^ (kk * 0xd6e8feb86659fd93 & 0xFFFFFFFFFFFFFFFF) \
                     ^ (0 * 0xa0761d6478bd642f) ^ (0 * 0xe7037ed1a0b428db)
            x = x * 0x9e3779b97f4a7c15 & 0xFFFFFFFFFFFFFFFF
            x ^= x >> 29
            x = x * 0xbf58476d1ce4e5b9 & 0xFFFFFFFFFFFFFFFF
            x ^= x >> 32
            for i in range(block):
                bits = (x >> ((i % 32) * 2)) & 3
                out[c, kk, i] = -1.0 if bits == 0 else (1.0 if bits == 2 else 0.0)
    return out
class SeedFile:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            assert f.read(8) == b'KEIMSEED'
            ver, self.block, self.k, self.cand, self.cb = struct.unpack('<5I', f.read(20))
            assert ver == 2
            self.master, n = struct.unpack('<QQ', f.read(16))
            self.tensors = {}
            for _ in range(n):
                nl = struct.unpack('<I', f.read(4))[0]
                name = f.read(nl).decode()
                nd = struct.unpack('<I', f.read(4))[0]
                shape = struct.unpack('<%dQ' % nd, f.read(8 * nd))
                raw = f.read(1)[0]
                off, bl = struct.unpack('<QQ', f.read(16))
                self.tensors[name] = (shape, raw, off, bl)
        self.basis = basis_table(self.block, self.k, self.cand, self.master)
        cand_bits = (self.cand - 1).bit_length()
        self.bpb = (cand_bits + self.k * self.cb + 8 + 7) // 8
        self.cand_bits = cand_bits
    def decode(self, name):
        shape, raw, off, bl = self.tensors[name]
        numel = int(np.prod(shape))
        with open(self.path, 'rb') as f:
            f.seek(off); data = f.read(bl)
        if raw:
            return np.frombuffer(data, dtype=np.float16).astype(np.float32).reshape(shape)
        nblocks = (numel + self.block - 1) // self.block
        packed = np.frombuffer(data, dtype=np.uint8).reshape(nblocks, self.bpb)
        out = np.empty(nblocks * self.block, np.float32)
        CH = 131072  # blocks per chunk: bounds transient decode memory
        for b0 in range(0, nblocks, CH):
            pk = packed[b0:b0 + CH]
            bits = np.unpackbits(pk, axis=1, bitorder='little')
            def take(start, width):
                w = bits[:, start:start+width].astype(np.int64)
                return w @ (1 << np.arange(width))
            cand_idx = np.minimum(take(0, self.cand_bits), self.cand - 1)
            code = take(self.cand_bits, 8)
            scale = np.where(code == 0, 0.0, np.exp2((code - 128) / 8.0)).astype(np.float32)
            offset = 1 << (self.cb - 1)
            q = np.stack([take(self.cand_bits + 8 + kk * self.cb, self.cb) - offset
                          for kk in range(self.k)], axis=1).astype(np.float32)
            bas = self.basis[cand_idx]
            rec = np.einsum('bk,bki->bi', q * scale[:, None], bas)
            out[b0 * self.block:(b0 + len(pk)) * self.block] = rec.reshape(-1)
        return out[:numel].reshape(shape)

def load_model(path, mlp_only=False):
    sf = SeedFile(path)
    W = {}
    for name in sf.tensors:
        if mlp_only and '.mlp.' not in name:
            continue
        arr = sf.decode(name)
        # store [in,out] contiguous for x@W; norms as-is
        W[name] = np.ascontiguousarray(arr.T) if arr.ndim == 2 else arr
    return W, sf

log('decoding host A seed...')
WA, sfA = load_model(A_SEED)
log('decoding expert B seed (MLP only)...')
WB, sfB = load_model(B_SEED, mlp_only=True)
WB = {k: v.astype(np.float16) for k, v in WB.items()}  # cast per use
log('weights resident: A %.0f MB, B-MLP %.0f MB' % (
    sum(w.nbytes for w in WA.values()) / 1e6, sum(w.nbytes for w in WB.values()) / 1e6))
# verify decode vs scratch export if present
chk = f'{HOME}/workspace/.scratch-conductor-train/smollm2-135m-6bpw.safetensors'
if os.path.exists(chk):
    with open(chk, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n))
        v = hdr['model.layers.3.mlp.gate_proj.weight']; a, b = v['data_offsets']
        f.seek(8 + n + a)
        ref = np.frombuffer(f.read(b - a), dtype=np.float32).reshape(v['shape'])
    mine = WA['model.layers.3.mlp.gate_proj.weight'].T
    log('decode check vs safetensors export: max|diff| %.3e cos %.6f' % (
        float(np.abs(mine - ref).max()),
        float((mine * ref).sum() / (np.linalg.norm(mine) * np.linalg.norm(ref)))))

# ------------------------------------------------------------ tokenizer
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

def corpus_ids():
    cache = f'{HOME}/workspace/.scratch-conductor-train/corpus-ids.npy'
    if os.path.exists(cache):
        return np.load(cache).tolist(), 'cached corpus-ids.npy (repo docs/eval/README)'
    texts = []
    for sub in ('docs', 'eval'):
        for root, _, files in os.walk(os.path.join(REPO, sub)):
            for fn in sorted(files):
                if fn.endswith(('.md', '.jsonl')):
                    try: texts.append(open(os.path.join(root, fn), encoding='utf-8', errors='ignore').read())
                    except OSError: pass
    texts.append(open(os.path.join(REPO, 'README.md'), encoding='utf-8', errors='ignore').read())
    return encode('\n'.join(texts)), 'built from repo docs/eval/README'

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
def chunks_of(text, n):
    ids = encode(text)
    return [ids[i:i+SEQ] for i in range(0, min(len(ids), n * SEQ), SEQ)
            if len(ids[i:i+SEQ]) == SEQ]
ev_p, ev_c = chunks_of(EVAL_PROSE, 2), chunks_of(EVAL_CODE, 2)
ids, corpus_src = corpus_ids()
n_chunks = args.tokens // SEQ
adapt = [ids[i:i+SEQ] for i in range(0, n_chunks * SEQ, SEQ)]
log(f'corpus {len(ids)} tok ({corpus_src}); adapt {len(adapt)} chunks = {len(adapt)*SEQ} tok; eval {len(ev_p)}/{len(ev_c)} chunks')

# ------------------------------------------- batched forward / backward
# Batch = up to 8 seq-32 chunks (weight reads amortised; CPU quota
# binds, single-chunk forward measured 34 s under parallel load).
# LM loss on 8/32 positions per chunk (head is 59% of FLOPs); delta
# arm uses all rows. Both handicaps stated in docs/conductor-host.md.
EMB = WA['model.embed_tokens.weight']          # [D,VOCAB]
LOSS_POS = [3, 7, 11, 15, 19, 23, 27, 30]
def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
def rms_bwd(x, g, dy):
    r = np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    return (g * dy) / r - x * ((g * dy * x).mean(-1, keepdims=True)) / r**3
def rope(x, cos, sin):  # x [B,T,H,HD]
    x1, x2 = x[..., :HD//2], x[..., HD//2:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
def rope_bwd(y, cos, sin):
    y1, y2 = y[..., :HD//2], y[..., HD//2:]
    return np.concatenate([y1 * cos + y2 * sin, -y1 * sin + y2 * cos], -1)
def silu(g): return g / (1 + np.exp(-g))
def _w(W, name):
    w = W[name]
    return w.astype(np.float32) if w.dtype == np.float16 else w
def mlp(W, xn, l):
    g = xn @ _w(W, f'model.layers.{l}.mlp.gate_proj.weight')
    u = xn @ _w(W, f'model.layers.{l}.mlp.up_proj.weight')
    return (silu(g) * u) @ _w(W, f'model.layers.{l}.mlp.down_proj.weight')
def mlp_bwd(W, xn, l, dout):
    Wg = _w(W, f'model.layers.{l}.mlp.gate_proj.weight')
    Wu = _w(W, f'model.layers.{l}.mlp.up_proj.weight')
    Wd = _w(W, f'model.layers.{l}.mlp.down_proj.weight')
    g = xn @ Wg; u = xn @ Wu
    sg = 1 / (1 + np.exp(-g))
    dact = dout @ Wd.T
    dg = dact * u * (sg * (1 + g * (1 - sg)))
    du = dact * silu(g)
    return dg @ Wg.T + du @ Wu.T
def norm_match(db, da):
    s = np.sqrt((da*da).mean(-1, keepdims=True) + 1e-6) / np.sqrt((db*db).mean(-1, keepdims=True) + 1e-6)
    return db * s, s

def forward(batch, params=None, alpha_vec=None, collect=False, cache=False,
            head='full'):
    """batch: list of B id-lists len SEQ. head: 'full'|'none'|'sel'
    ('sel' = LOSS_POS rows only). Returns (logits, pairs, cache)."""
    B, T = len(batch), SEQ
    pos = np.arange(T)
    inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD)); ang = pos[:, None] * inv[None, :]
    cos = np.cos(ang).astype(np.float32)[None, :, None, :]
    sin = np.sin(ang).astype(np.float32)[None, :, None, :]
    ids_arr = np.array(batch)
    x = EMB[:, ids_arr.reshape(-1)].T.copy()          # [B*T,D]
    pairs = {} if collect else None
    caches = [] if cache else None
    for l in range(L):
        a = ALPHA if alpha_vec is None else float(alpha_vec[l])
        xn = rms(x, WA[f'model.layers.{l}.input_layernorm.weight'])
        q = (xn @ WA[f'model.layers.{l}.self_attn.q_proj.weight']).reshape(B, T, NH, HD)
        k = (xn @ WA[f'model.layers.{l}.self_attn.k_proj.weight']).reshape(B, T, NKV, HD)
        v = (xn @ WA[f'model.layers.{l}.self_attn.v_proj.weight']).reshape(B, T, NKV, HD)
        q = rope(q, cos, sin); k = rope(k, cos, sin)
        kexp = np.repeat(k, NH // NKV, 2); vexp = np.repeat(v, NH // NKV, 2)
        q4 = q.transpose(0, 2, 1, 3); k4 = kexp.transpose(0, 2, 1, 3)
        v4 = vexp.transpose(0, 2, 1, 3)
        s = (q4 @ k4.transpose(0, 1, 3, 2)) / math.sqrt(HD)
        s += np.triu(np.full((T, T), -1e30, np.float32), 1)[None, None]
        s -= s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
        attn = (p @ v4).transpose(0, 2, 1, 3).reshape(B * T, D)
        x_mid = x + attn @ WA[f'model.layers.{l}.self_attn.o_proj.weight']
        xn2 = rms(x_mid, WA[f'model.layers.{l}.post_attention_layernorm.weight'])
        da = mlp(WA, xn2, l)
        db = scale = None
        if a > 0 or collect:
            db, scale = norm_match(mlp(WB, xn2, l), da)
            if collect: pairs[l] = (da.copy(), db.copy())
            if params is not None:
                V, U, gl = params[l]
                gate = 1 / (1 + math.exp(-gl))
                db_corr = db + gate * (db @ V) @ U.T
            else:
                db_corr = db
            delta = (1 - a) * da + a * db_corr
        else:
            delta = da
        if cache:
            caches.append(dict(x=x, q=q, k=k, v=v, p=p, x_mid=x_mid,
                               xn2=xn2, db=db, scale=scale, a=a))
        x = x_mid + delta
    if head == 'none':
        return None, pairs, (caches, x, None, cos, sin) if cache else None
    h = rms(x, WA['model.norm.weight'])
    if head == 'sel':
        rows = np.array([b * T + p for b in range(B) for p in LOSS_POS])
        logits = h[rows] @ EMB
    else:
        logits = h @ EMB
    return logits, pairs, (caches, x, h, cos, sin) if cache else None

def loss_and_grads(batch, params, alpha_vec=None):
    B, T = len(batch), SEQ
    logits, _, (caches, x_final, h, cos, sin) = forward(
        batch, params=params, alpha_vec=alpha_vec, cache=True, head='sel')
    tgt = np.array([batch[b][p + 1] for b in range(B) for p in LOSS_POS])
    lg = logits.astype(np.float64)
    lg -= lg.max(-1, keepdims=True)
    ex = np.exp(lg); probs = ex / ex.sum(-1, keepdims=True)
    loss = float(-np.log(probs[np.arange(len(tgt)), tgt] + 1e-12).mean())
    d = probs; d[np.arange(len(tgt)), tgt] -= 1.0
    dsel = (d / len(tgt)).astype(np.float32)
    dh = np.zeros_like(h)
    rows = np.array([b * T + p for b in range(B) for p in LOSS_POS])
    dh[rows] = dsel @ EMB.T
    dx = rms_bwd(x_final, WA['model.norm.weight'], dh)
    grads = [None] * L
    for l in reversed(range(L)):
        c = caches[l]; a = c['a']
        ddelta = dx; dx_mid = dx.copy()
        if a > 0:
            V, U, gl = params[l]
            gate = 1 / (1 + math.exp(-gl))
            db = c['db']
            ddb_corr = a * ddelta
            h_ = db @ V; corr = h_ @ U.T
            ggate = float((ddb_corr * corr).sum()) * gate * (1 - gate)
            gU = gate * (ddb_corr.T @ h_)
            dh_ = gate * (ddb_corr @ U)
            gV = db.T @ dh_
            grads[l] = [gV.astype(np.float32), gU.astype(np.float32), ggate]
            ddb = ddb_corr + dh_ @ V.T
            dxn2 = mlp_bwd(WA, c['xn2'], l, (1 - a) * ddelta) \
                 + mlp_bwd(WB, c['xn2'], l, ddb * c['scale'])
        else:
            grads[l] = [np.zeros((D, RANK), np.float32),
                        np.zeros((D, RANK), np.float32), 0.0]
            dxn2 = mlp_bwd(WA, c['xn2'], l, ddelta)
        dx_mid = dx_mid + rms_bwd(c['x_mid'],
            WA[f'model.layers.{l}.post_attention_layernorm.weight'], dxn2)
        dattn = (dx_mid @ WA[f'model.layers.{l}.self_attn.o_proj.weight'].T
                 ).reshape(B, T, NH, HD)
        p, q, k, v = c['p'], c['q'], c['k'], c['v']
        kexp = np.repeat(k, NH // NKV, 2); vexp = np.repeat(v, NH // NKV, 2)
        da4 = dattn.transpose(0, 2, 1, 3)
        k4 = kexp.transpose(0, 2, 1, 3); v4 = vexp.transpose(0, 2, 1, 3)
        q4 = q.transpose(0, 2, 1, 3)
        dp = da4 @ v4.transpose(0, 1, 3, 2)
        dve = (p.transpose(0, 1, 3, 2) @ da4).transpose(0, 2, 1, 3)
        ds = p * (dp - (p * dp).sum(-1, keepdims=True)) / math.sqrt(HD)
        dq = (ds @ k4).transpose(0, 2, 1, 3)
        dke = (ds.transpose(0, 1, 3, 2) @ q4).transpose(0, 2, 1, 3)
        group = NH // NKV
        dk = dke.reshape(B, T, NKV, group, HD).sum(3)
        dv = dve.reshape(B, T, NKV, group, HD).sum(3)
        dq = rope_bwd(dq, cos, sin).reshape(B * T, NH * HD)
        dk = rope_bwd(dk, cos, sin).reshape(B * T, NKV * HD)
        dv = dv.reshape(B * T, NKV * HD)
        dxn = dq @ WA[f'model.layers.{l}.self_attn.q_proj.weight'].T \
            + dk @ WA[f'model.layers.{l}.self_attn.k_proj.weight'].T \
            + dv @ WA[f'model.layers.{l}.self_attn.v_proj.weight'].T
        dx = dx_mid + rms_bwd(c['x'],
            WA[f'model.layers.{l}.input_layernorm.weight'], dxn)
    return loss, grads

def ppl(chunk_list, **kw):
    tot, cnt = 0.0, 0
    logits, _, _ = forward(chunk_list, head='full', **kw)
    B, T = len(chunk_list), SEQ
    lg = logits.reshape(B, T, VOCAB)[:, :-1].astype(np.float64)
    lg -= lg.max(-1, keepdims=True)
    lse = np.log(np.exp(lg).sum(-1))
    tgt = np.array(chunk_list)[:, 1:]
    tot = float((lse - np.take_along_axis(lg, tgt[:, :, None], 2)[:, :, 0]).sum())
    cnt = tgt.size
    return math.exp(tot / cnt)

def init_params(seed=0):
    rng = np.random.default_rng(seed)
    return [[(rng.standard_normal((D, RANK)) / math.sqrt(D)).astype(np.float32),
             np.zeros((D, RANK), np.float32), 3.0] for _ in range(L)]
def copy_params(params):
    return [[V.copy(), U.copy(), float(gl)] for V, U, gl in params]
def save_ckpt(name, tok, params):
    arr = {}
    for l, (V, U, gl) in enumerate(params):
        arr[f'V{l}'] = V; arr[f'U{l}'] = U; arr[f'g{l}'] = np.array([gl])
    np.savez(os.path.expanduser(f'~/workspace/.scratch-conductor-host/ckpt_{name}_{tok}.npz'), **arr)
def load_ckpt(name):
    import glob
    cands = sorted(glob.glob(os.path.expanduser(f'~/workspace/.scratch-conductor-host/ckpt_{name}_*.npz')),
                   key=lambda p: int(p.rsplit('_', 1)[1].split('.')[0]))
    if not cands: return None, 0
    path = cands[-1]
    tok = int(path.rsplit('_', 1)[1].split('.')[0])
    z = np.load(path)
    params = [[z[f'V{l}'].copy(), z[f'U{l}'].copy(), float(z[f'g{l}'][0])]
              for l in range(L)]
    log(f'resumed {name} params from {path} ({tok} tok; replay/Adam reset)')
    return params, tok

SNAPSHOTS = [192, 384, 768, 2048, 5120, 10240]
def batch_groups():
    """Groups of <=8 chunks hitting snapshot token counts exactly."""
    targets = [s // SEQ for s in SNAPSHOTS if s <= len(adapt) * SEQ]
    groups, done = [], 0
    for tgt in targets:
        while done < tgt:
            n = min(16, tgt - done)
            groups.append(adapt[done:done + n]); done += n
    if done < len(adapt):
        while done < len(adapt):
            n = min(16, len(adapt) - done)
            groups.append(adapt[done:done + n]); done += n
    return groups
results = {'alpha': ALPHA, 'rank': RANK, 'seq': SEQ, 'lm_lr': args.lm_lr,
           'corpus': corpus_src, 'batch_chunks': 16,
           'lm_loss_positions_per_chunk': len(LOSS_POS), 'arms': {}}
if os.path.exists(args.out):
    try:
        prev = json.load(open(args.out))
        results['arms'] = prev.get('arms', {})
        for kk in ('gradcheck_ok', 'jepa_energy', 'jepa_alpha_vec', 'bytes'):
            if kk in prev: results[kk] = prev[kk]
        log('merged prior results arms:', list(results['arms'].keys()))
    except Exception as e:
        log('prior results unreadable:', e)
def save():
    with open(args.out, 'w') as f: json.dump(results, f, indent=1)
def eval_arm(name, tok, **kw):
    if str(tok) in results['arms'].get(name, {}) and tok == 0:
        log(f'{name:16s} {tok:6d} tok  (already measured, skipped)')
        return None
    pp, pc = ppl(ev_p, **kw), ppl(ev_c, **kw)
    results['arms'].setdefault(name, {})[str(tok)] = dict(prose=pp, code=pc)
    log(f'{name:16s} {tok:6d} tok  prose {pp:9.2f}  code {pc:9.2f}')
    save()
    return pp, pc

# ------------------------------------------------------------ arms
def gradcheck():
    params = init_params(1)
    for l in range(L):
        params[l][1][:] = np.random.default_rng(l).standard_normal((D, RANK)).astype(np.float32) * 0.02
    batch = adapt[:1]
    loss, grads = loss_and_grads(batch, params)
    log(f'gradcheck loss {loss:.4f}')
    eps = 1e-3; ok = True
    for (l, which, idx) in [(29, 1, (0, 0)), (0, 0, (10, 3))]:
        orig = params[l][which][idx]
        params[l][which][idx] = orig + eps; lp, _ = loss_and_grads(batch, params)
        params[l][which][idx] = orig - eps; lm, _ = loss_and_grads(batch, params)
        params[l][which][idx] = orig
        fd = (lp - lm) / (2 * eps); an = float(grads[l][which][idx])
        log(f'  layer {l} {"U" if which else "V"}{idx}: analytic {an:.6f} fd {fd:.6f}')
        ok &= abs(fd - an) < 0.2 * max(1e-4, abs(fd)) + 2e-4
    l = 29; orig = params[l][2]
    params[l][2] = orig + eps; lp, _ = loss_and_grads(batch, params)
    params[l][2] = orig - eps; lm, _ = loss_and_grads(batch, params)
    params[l][2] = orig
    fd = (lp - lm) / (2 * eps)
    log(f'  layer {l} gate: analytic {grads[l][2]:.6f} fd {fd:.6f}')
    ok &= abs(fd - grads[l][2]) < 0.2 * max(1e-4, abs(fd)) + 2e-4
    results['gradcheck_ok'] = bool(ok); save()
    return ok

def run_delta():
    params, resume_tok = load_ckpt('delta-TTT')
    if params is None: params = init_params(0)
    anchor = copy_params(params)
    replay = []; loss_ema = None
    energies = np.zeros(L); energy_rows = 0
    seen = 0
    for gi, group in enumerate(batch_groups()):
        if seen + len(group) * SEQ <= resume_tok:
            seen += len(group) * SEQ; continue
        _, pairs, _ = forward(group, alpha_vec=np.zeros(L), collect=True, head='none')
        if seen < 768:
            for l in range(L):
                da, db = pairs[l]
                cos = float((da * db).sum() / (np.linalg.norm(da) * np.linalg.norm(db) + 1e-9))
                energies[l] += (1.0 - cos) * len(group)
            energy_rows += len(group)
        if replay:
            rp = replay[gi % len(replay)]
            joint = {l: (np.concatenate([pairs[l][0], rp[l][0][:64].astype(np.float32)]),
                         np.concatenate([pairs[l][1], rp[l][1][:64].astype(np.float32)])) for l in range(L)}
        else:
            joint = pairs
        def rel_loss(prm):
            tot = 0.0
            for l in range(L):
                da, db = joint[l]; V, U, gl = prm[l]
                gate = 1 / (1 + math.exp(-gl))
                pred = db + gate * (db @ V) @ U.T
                tot += float(((pred - da) ** 2).mean()) / (float((da ** 2).mean()) + 1e-9)
            return tot / L
        cur = rel_loss(params)
        if loss_ema is None: loss_ema = cur
        surprise = float(np.clip(math.sqrt(max(loss_ema, 1e-9) / max(cur, 1e-9)), 0.2, 1.25)) \
            * cur / (cur + 0.02)
        lr = 0.4 * surprise * math.sqrt(min(1.0, (gi + 1) / 4))
        for l in range(L):
            da, db = joint[l]; V, U, gl = params[l]
            gate = 1 / (1 + math.exp(-gl))
            H = db @ V; pred = db + gate * H @ U.T; err = pred - da
            scale = float((da ** 2).mean()) + 1e-9
            gU = gate * (err.T @ H) / (len(db) * scale)
            gV = gate * (db.T @ (err @ U)) / (len(db) * scale)
            for g in (gU, gV):
                n = np.linalg.norm(g)
                if n > 5.0: g *= 5.0 / n
            U -= lr * gU; V -= lr * gV
            U += (anchor[l][1] - U) * 0.006; V += (anchor[l][0] - V) * 0.003
            anchor[l][1] += (U - anchor[l][1]) * 0.01
            anchor[l][0] += (V - anchor[l][0]) * 0.01
            dL = float((err * (H @ U.T)).mean()) / scale
            params[l][2] = float(np.clip(gl - 0.5 * dL, -4, 4))
        loss_ema = 0.9 * loss_ema + 0.1 * cur
        replay.append({l: (pairs[l][0].astype(np.float16), pairs[l][1].astype(np.float16)) for l in pairs})
        if len(replay) > 8: replay.pop(0)
        seen += len(group) * SEQ
        log(f'delta group {gi} seen {seen} tok rel loss {cur:.3f}')
        if seen in SNAPSHOTS:
            eval_arm('delta-TTT', seen, params=copy_params(params))
            save_ckpt('delta-TTT', seen, params)
    energies /= max(energy_rows, 1)
    if energy_rows > 0:
        results['jepa_energy'] = energies.tolist()
    elif 'jepa_energy' in results:
        energies = np.array(results['jepa_energy'])
    log(f'JEPA energy (1-cos) min/med/max {energies.min():.3f}/'
        f'{np.median(energies):.3f}/{energies.max():.3f}')
    save()
    return params, energies

def run_lm(name, alpha_vec=None):
    params, resume_tok = load_ckpt(name)
    if params is None: params = init_params(0)
    m = [[np.zeros_like(p[0]), np.zeros_like(p[1]), 0.0] for p in params]
    v = [[np.zeros_like(p[0]), np.zeros_like(p[1]), 0.0] for p in params]
    seen = 0
    for gi, group in enumerate(batch_groups()):
        if seen + len(group) * SEQ <= resume_tok:
            seen += len(group) * SEQ; continue
        loss, grads = loss_and_grads(group, params, alpha_vec=alpha_vec)
        step = gi + 1
        for l in range(L):
            for which in (0, 1):
                g = np.clip(grads[l][which], -10, 10)
                m[l][which] = 0.9 * m[l][which] + 0.1 * g
                v[l][which] = 0.999 * v[l][which] + 0.001 * g * g
                params[l][which] -= args.lm_lr * \
                    (m[l][which] / (1 - 0.9 ** step)) / \
                    (np.sqrt(v[l][which] / (1 - 0.999 ** step)) + 1e-8)
            g = float(np.clip(grads[l][2], -10, 10))
            m[l][2] = 0.9 * m[l][2] + 0.1 * g
            v[l][2] = 0.999 * v[l][2] + 0.001 * g * g
            params[l][2] = float(np.clip(params[l][2] - args.lm_lr *
                (m[l][2] / (1 - 0.9 ** step)) /
                (math.sqrt(v[l][2] / (1 - 0.999 ** step)) + 1e-8), -4, 4))
        seen += len(group) * SEQ
        if gi % 8 == 0 or seen in SNAPSHOTS:
            log(f'{name} {seen} tok train loss {loss:.3f} gate mean '
                f'{np.mean([1/(1+math.exp(-p[2])) for p in params]):.3f}')
        if seen in SNAPSHOTS:
            eval_arm(name, seen, params=copy_params(params), alpha_vec=alpha_vec)
            save_ckpt(name, seen, params)
    return params

def main():
    if args.bench:
        params = init_params(0)
        for label, fn in [
                ('forward batch8', lambda: forward(adapt[:8], params=params)),
                ('collect batch8 headless',
                 lambda: forward(adapt[:8], alpha_vec=np.zeros(L), collect=True, head='none')),
                ('lm step batch8', lambda: loss_and_grads(adapt[:8], params))]:
            fn(); t = time.time(); fn()
            log(f'bench {label}: {time.time()-t:.2f}s')
        return
    if not args.skip_gradcheck: gradcheck()
    eval_arm('single-best', 0, alpha_vec=np.zeros(L))
    eval_arm('identity', 0, params=None)
    arms = args.arms.split(',')
    final = {}; energies = None
    if 'delta' in arms:
        final['delta-TTT'], energies = run_delta()
    if 'lm' in arms:
        final[args.lm_name] = run_lm(args.lm_name)
    if 'jepa' in arms:
        if energies is None and 'jepa_energy' not in results:
            # compute JEPA energies from first 768 adaptation tokens
            en = np.zeros(L); rows = 0
            for group in (adapt[:16], adapt[16:24]):
                _, pairs, _ = forward(group, alpha_vec=np.zeros(L),
                                      collect=True, head='none')
                for l in range(L):
                    da, db = pairs[l]
                    cos = float((da * db).sum() /
                                (np.linalg.norm(da) * np.linalg.norm(db) + 1e-9))
                    en[l] += (1.0 - cos) * len(group)
                rows += len(group)
            energies = en / rows
            results['jepa_energy'] = energies.tolist(); save()
            log(f'JEPA energy computed min/med/max {energies.min():.3f}/'
                f'{np.median(energies):.3f}/{energies.max():.3f}')
        if energies is None:
            energies = np.array(results.get('jepa_energy', [0.5] * L))
        factor = np.exp(-energies / 0.5)
        alpha_vec = np.clip(ALPHA * factor / factor.mean(), 0, 0.25)
        results['jepa_alpha_vec'] = alpha_vec.tolist()
        log(f'JEPA alpha/layer min/med/max {alpha_vec.min():.3f}/'
            f'{np.median(alpha_vec):.3f}/{alpha_vec.max():.3f}')
        final[args.lm_name + '+JEPA'] = run_lm(args.lm_name + '+JEPA', alpha_vec=alpha_vec)
    routed = np.array([1.0 if l % 2 == 1 else 0.0 for l in range(L)])
    eval_arm('identity-routed', 0, params=None, alpha_vec=routed)
    for name, prm in final.items():
        eval_arm(name + '-routed', len(adapt) * SEQ, params=prm, alpha_vec=routed)
    def mlp_seed_bytes(sf):
        return sum(bl for nm, (shape, raw, off, bl) in sf.tensors.items() if '.mlp.' in nm)
    results['bytes'] = dict(
        host_mlp_seed=mlp_seed_bytes(sfA), expert_mlp_seed=mlp_seed_bytes(sfB),
        bridge_fp16=L * 2 * D * RANK * 2,
        note='fused arms activate host+expert MLP (2x MLP seed bytes vs single); '
             'routed arms activate one MLP per layer (equal active)')
    results['wall_seconds'] = time.time() - t0
    save()
    log('done; results in ' + args.out)
    print(json.dumps(results['arms'], indent=1))

if __name__ == '__main__':
    main()
