#!/usr/bin/env python3
"""Conductor adapter training run: end-to-end LM-loss training of
low-rank in/out adapters + FiLM norm matching + learned per-layer
gates bridging a seeded MLP expert (B) into a host residual stream
(A; host attention retained as conductor proxy to isolate mixing,
as in examples/mixing_spike.py).

Host A = SmolLM2-135M 6bpw export (generation-usable).
Expert B = SmolLM-135M 3bpw library seed export (archive tier;
known confound from the ridge spike).
Same family/dims (576 hidden, 30 layers, vocab 49152).

Unlike the ridge spike (closed-form per-layer fits on 384 tokens),
adapters are trained end-to-end through the full frozen stack with
next-token LM loss on repo text (docs/src/eval), manual numpy
backprop (gradient-checked, --gradcheck), Adam. Only adapters,
FiLM gamma/beta and gate logits train.

Adapter per layer (rank r): xin_b = xn + (xn@Din)@Uin (Uin zero-init
=> identity); db = MLP_B(xin_b); db' = db + (db@Dout)@Uout;
FiLM db'' = db'*(1+gamma)+beta; per-token RMS norm-match to host
delta (scale treated constant); delta=(1-g)*da+g*db''_nm,
g=sigmoid(learned logit).

Weights: A ~/.scratch-conductor-train/smollm2-135m-6bpw.safetensors,
B ~/.scratch-conductor-train/smollm.safetensors (keimseed export of
seedify-library/SmolLM-135M.keimseed).
"""
import argparse, json, math, os, re, struct, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=60)
ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--seq', type=int, default=64)
ap.add_argument('--batch', type=int, default=1)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--gradcheck', action='store_true')
ap.add_argument('--out', default='conductor-train-results.json')
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
HOME = os.path.expanduser('~')
A_ST = f'{HOME}/workspace/.scratch-conductor-train/smollm2-135m-6bpw.safetensors'
B_ST = f'{HOME}/workspace/.scratch-conductor-train/smollm.safetensors'
TOK = f'{HOME}/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json'
REPO = f'{HOME}/workspace/research/synthexis-keimkern-studio'
D, L, NH, NKV, HD, VOCAB = 576, 30, 9, 3, 64, 49152
SEQ = args.seq
if args.gradcheck: L = 2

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
        # contiguous transposed copy, cached: transposed memmap views
        # made BLAS pathologically slow; only accessed tensors cache
        # (A full + B MLP-only in fused mode; B-alone eval dropped)
        out = np.ascontiguousarray(arr.T) if arr.ndim == 2 else np.array(arr)
        self.cache[k] = out
        return out
WA, WB = LazyW(A_ST), LazyW(B_ST)

def _b2u():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
B2U = _b2u(); U2B = {v: k for k, v in B2U.items()}
_tok = json.load(open(TOK)); VMAP = _tok['model']['vocab']
IVMAP = {i: s for s, i in VMAP.items()}; RANKS = {}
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
def decode(ids):
    return bytes(U2B[c] for i in ids for c in IVMAP[i]).decode('utf-8', 'replace')

def corpus_ids():
    # docs + eval + README only: pure-python BPE over all of src/ is
    # prohibitively slow under shared load; cached to scratch
    cache = f'{HOME}/workspace/.scratch-conductor-train/corpus-ids.npy'
    if os.path.exists(cache): return np.load(cache).tolist()
    texts = []
    for sub in ('docs', 'eval'):
        for root, _, files in os.walk(os.path.join(REPO, sub)):
            for fn in sorted(files):
                if fn.endswith(('.md', '.jsonl')):
                    try: texts.append(open(os.path.join(root, fn), encoding='utf-8', errors='ignore').read())
                    except OSError: pass
    texts.append(open(os.path.join(REPO, 'README.md'), encoding='utf-8', errors='ignore').read())
    ids = encode('\n'.join(texts))
    np.save(cache, np.array(ids, np.int32))
    return ids

EVAL_PROSE = """Learning a new language takes time and patience, but it can also be a lot of fun. The best way to begin is to listen to the language every day, even if you only understand a few words at first. Songs, films, and simple stories can help you get used to the sounds and rhythm of speech. It is also important to speak from the very beginning, even if you make many mistakes. Most people are happy to help, and they will not mind if your grammar is not perfect. Writing a few sentences each day in a notebook is another good habit.
The garden behind the house was small, but it produced a surprising amount of food. In spring, David planted rows of beans, peas, and carrots, and set out young tomato plants when the weather grew warm. He watered the garden early in the morning before the sun became too strong, and he pulled weeds whenever he had a spare moment. By midsummer, the tomato plants were taller than he was, and the branches were heavy with red fruit. His neighbors often found bags of vegetables on their doorsteps."""
EVAL_CODE = """def fibonacci(n):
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

{"tool": "get_weather", "arguments": {"city": "Berlin", "units": "celsius"}}
{"tool": "calculator", "arguments": {"expression": "42 * 3"}}
class Stack:
    def __init__(self):
        self.items = []
    def push(self, item):
        self.items.append(item)
    def pop(self):
        return self.items.pop()"""

R = args.rank
adapters = [dict(din=rng.normal(0, 0.02, (D, R)).astype(np.float32), uin=np.zeros((R, D), np.float32),
                 dout=rng.normal(0, 0.02, (D, R)).astype(np.float32), uout=np.zeros((R, D), np.float32),
                 gamma=np.zeros(D, np.float32), beta=np.zeros(D, np.float32),
                 gate=np.array([-2.0], np.float32)) for _ in range(L)]
n_adapter_params = sum(int(np.prod(p.shape)) for a in adapters for p in a.values())

def rms_fwd(x, g):
    inv = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    return x * inv * g, (x, inv, g)
def rms_bwd(dy, cache):
    x, inv, g = cache
    xhat = x * inv; dxhat = dy * g
    return inv * (dxhat - xhat * (dxhat * xhat).mean(-1, keepdims=True))

_pos = np.arange(512)
_invf = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD)); _ang = _pos[:, None] * _invf[None, :]
COS, SIN = np.cos(_ang).astype(np.float32), np.sin(_ang).astype(np.float32)
def rope_fwd(x, T):  # (T,H,HD)
    c, s = COS[:T, None, :], SIN[:T, None, :]
    x1, x2 = x[..., :HD//2], x[..., HD//2:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)
def rope_bwd(dr, T):
    c, s = COS[:T, None, :], SIN[:T, None, :]
    r1, r2 = dr[..., :HD//2], dr[..., HD//2:]
    return np.concatenate([r1 * c + r2 * s, -r1 * s + r2 * c], -1)

def attn_fwd(Wd, xn, l):
    T = xn.shape[0]
    q = rope_fwd((xn @ Wd[f'model.layers.{l}.self_attn.q_proj.weight']).reshape(T, NH, HD), T)
    k = rope_fwd((xn @ Wd[f'model.layers.{l}.self_attn.k_proj.weight']).reshape(T, NKV, HD), T)
    v = (xn @ Wd[f'model.layers.{l}.self_attn.v_proj.weight']).reshape(T, NKV, HD)
    kr = np.repeat(k, NH // NKV, 1); vr = np.repeat(v, NH // NKV, 1)
    s = np.einsum('thd,shd->hts', q, kr) / math.sqrt(HD)
    s = s + np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
    s = s - s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
    o = np.einsum('hts,shd->thd', p, vr).reshape(T, D)
    return o @ Wd[f'model.layers.{l}.self_attn.o_proj.weight'], (q, kr, vr, p, o)
def attn_bwd(Wd, dout, l, cache):
    q, kr, vr, p, o = cache; T = dout.shape[0]
    do = (dout @ Wd[f'model.layers.{l}.self_attn.o_proj.weight'].T).reshape(T, NH, HD)
    dp = np.einsum('thd,shd->hts', do, vr)
    dvr = np.einsum('hts,thd->shd', p, do)
    ds = p * (dp - (dp * p).sum(-1, keepdims=True)) / math.sqrt(HD)
    dq = np.einsum('hts,shd->thd', ds, kr)
    dkr = np.einsum('hts,thd->shd', ds, q)
    dk = dkr.reshape(T, NKV, NH // NKV, HD).sum(2)
    dv = dvr.reshape(T, NKV, NH // NKV, HD).sum(2)
    dq = rope_bwd(dq, T).reshape(T, D); dk = rope_bwd(dk, T).reshape(T, NKV * HD); dv = dv.reshape(T, NKV * HD)
    return (dq @ Wd[f'model.layers.{l}.self_attn.q_proj.weight'].T +
            dk @ Wd[f'model.layers.{l}.self_attn.k_proj.weight'].T +
            dv @ Wd[f'model.layers.{l}.self_attn.v_proj.weight'].T)

def mlp_fwd(Wd, xn, l):
    g = xn @ Wd[f'model.layers.{l}.mlp.gate_proj.weight']
    u = xn @ Wd[f'model.layers.{l}.mlp.up_proj.weight']
    sg = 1.0 / (1.0 + np.exp(-g)); h = g * sg * u
    return h @ Wd[f'model.layers.{l}.mlp.down_proj.weight'], (g, u, sg, h)
def mlp_bwd(Wd, dd, l, cache):
    g, u, sg, h = cache
    dh = dd @ Wd[f'model.layers.{l}.mlp.down_proj.weight'].T
    du = dh * g * sg
    dg = dh * u * sg * (1.0 + g * (1.0 - sg))
    return dg @ Wd[f'model.layers.{l}.mlp.gate_proj.weight'].T + du @ Wd[f'model.layers.{l}.mlp.up_proj.weight'].T

def forward(ids, mode='fused', cache_out=None):
    Wd = WB if mode == 'B' else WA
    x = Wd['model.embed_tokens.weight'].T[ids].copy()
    caches = []
    for l in range(L):
        xn, c1 = rms_fwd(x, Wd[f'model.layers.{l}.input_layernorm.weight'])
        a, ca = attn_fwd(Wd, xn, l)
        xmid = x + a
        xn2, c2 = rms_fwd(xmid, Wd[f'model.layers.{l}.post_attention_layernorm.weight'])
        entry = dict(c1=c1, ca=ca, c2=c2)
        if mode in ('A', 'B'):
            delta, cm = mlp_fwd(Wd, xn2, l); entry['cm'] = cm
        elif mode == 'core':
            delta = np.zeros_like(xn2)
        else:
            da, cma = mlp_fwd(WA, xn2, l)
            ad = adapters[l]
            xin_b = xn2 + (xn2 @ ad['din']) @ ad['uin']
            db_raw, cmb = mlp_fwd(WB, xin_b, l)
            db_ad = db_raw + (db_raw @ ad['dout']) @ ad['uout']
            db_film = db_ad * (1.0 + ad['gamma']) + ad['beta']
            sa = np.sqrt((da * da).mean(-1, keepdims=True) + 1e-6)
            sb = np.sqrt((db_film * db_film).mean(-1, keepdims=True) + 1e-6)
            scale = sa / sb
            db_nm = db_film * scale
            g = 1.0 / (1.0 + math.exp(-float(ad['gate'][0])))
            if mode == 'fused': delta = (1 - g) * da + g * db_nm
            elif mode == 'routed': delta = db_nm if l % 2 == 1 else da
            elif mode == 'expert_only': delta = db_nm
            entry.update(cma=cma, cmb=cmb, xn2=xn2, xin_b=xin_b, da=da, db_raw=db_raw,
                         db_ad=db_ad, db_film=db_film, db_nm=db_nm, scale=scale, sa=sa, sb=sb, g=g)
        x = xmid + delta
        caches.append(entry)
    xf, cf = rms_fwd(x, Wd['model.norm.weight'])
    logits = xf @ Wd['model.embed_tokens.weight']
    if cache_out is not None: cache_out.update(caches=caches, cf=cf)
    return logits

def loss_and_grads(ids):
    """Fused mode LM loss + adapter grads (manual backprop)."""
    cache = {}
    logits = forward(ids, 'fused', cache)
    lg = logits[:-1].astype(np.float64); tgt = np.array(ids[1:])
    lg = lg - lg.max(-1, keepdims=True); e = np.exp(lg); p = e / e.sum(-1, keepdims=True)
    loss = float((np.log(e.sum(-1)) - lg[np.arange(len(tgt)), tgt]).mean())
    dlogits = np.zeros_like(logits)
    dp = p.copy(); dp[np.arange(len(tgt)), tgt] -= 1.0; dp /= len(tgt)
    dlogits[:-1] = dp.astype(np.float32)
    dxf = dlogits @ WA['model.embed_tokens.weight'].T
    dx = rms_bwd(dxf, cache['cf'])
    grads = [dict(din=np.zeros_like(a['din']), uin=np.zeros_like(a['uin']),
                  dout=np.zeros_like(a['dout']), uout=np.zeros_like(a['uout']),
                  gamma=np.zeros_like(a['gamma']), beta=np.zeros_like(a['beta']),
                  gate=np.zeros_like(a['gate'])) for a in adapters]
    for l in reversed(range(L)):
        en = cache['caches'][l]; ad = adapters[l]; gr = grads[l]; g = en['g']
        ddelta = dx
        dda = (1 - g) * ddelta
        ddb_nm = g * ddelta
        gr['gate'][0] = float((ddelta * (en['db_nm'] - en['da'])).sum()) * g * (1 - g)
        # exact backward through RMS norm-match scale=sa/sb
        dot = (ddb_nm * en['db_film']).sum(-1, keepdims=True)
        ddb_film = en['scale'] * ddb_nm - dot * en['scale'] * en['db_film'] / (D * en['sb'] ** 2)
        dda = dda + dot * en['da'] / (D * en['sa'] * en['sb'])
        gr['gamma'] = (ddb_film * en['db_ad']).sum(0)
        gr['beta'] = ddb_film.sum(0)
        ddb_ad = ddb_film * (1.0 + ad['gamma'])
        mid_out = en['db_raw'] @ ad['dout']
        gr['uout'] = mid_out.T @ ddb_ad
        gr['dout'] = en['db_raw'].T @ (ddb_ad @ ad['uout'].T)
        ddb_raw = ddb_ad + (ddb_ad @ ad['uout'].T) @ ad['dout'].T
        dxin_b = mlp_bwd(WB, ddb_raw, l, en['cmb'])
        mid_in = en['xn2'] @ ad['din']
        gr['uin'] = mid_in.T @ dxin_b
        gr['din'] = en['xn2'].T @ (dxin_b @ ad['uin'].T)
        dxn2 = mlp_bwd(WA, dda, l, en['cma']) + dxin_b + (dxin_b @ ad['uin'].T) @ ad['din'].T
        dxmid = dx + rms_bwd(dxn2, en['c2'])
        dxn1 = attn_bwd(WA, dxmid, l, en['ca'])
        dx = dxmid + rms_bwd(dxn1, en['c1'])
    return loss, grads

def eval_loss(text, mode):
    ids = encode(text); tot, cnt = 0.0, 0
    for i in range(0, min(len(ids) - SEQ, 3 * SEQ), SEQ):
        chunk = ids[i:i+SEQ]
        lg = forward(chunk, mode)[:-1].astype(np.float64)
        lg -= lg.max(-1, keepdims=True)
        lse = np.log(np.exp(lg).sum(-1)); tgt = np.array(chunk[1:])
        tot += float((lse - lg[np.arange(len(tgt)), tgt]).sum()); cnt += len(tgt)
    return tot / cnt

def generate(prompt, mode, n=8):
    ids = encode(prompt)
    for _ in range(n):
        ids.append(int(np.argmax(forward(ids[-SEQ:], mode)[-1])))
    return decode(ids[len(encode(prompt)):])

def gradcheck():
    ids = encode('The capital of France is Paris and the river flows')[:16]
    # nonzero uin/uout so all paths carry gradient
    for a in adapters:
        a['uin'][:] = rng.normal(0, 0.02, a['uin'].shape); a['uout'][:] = rng.normal(0, 0.02, a['uout'].shape)
    loss, grads = loss_and_grads(ids)
    print(f'gradcheck loss {loss:.4f}')
    checks = [(0, 'gate', (0,)), (1, 'gamma', (3,)), (0, 'uin', (0, 5)), (1, 'dout', (7, 2)), (0, 'beta', (11,))]
    for l, name, idx in checks:
        orig = adapters[l][name][idx]; eps = 1e-2
        adapters[l][name][idx] = orig + eps; lp, _ = loss_and_grads(ids)
        adapters[l][name][idx] = orig - eps; lm, _ = loss_and_grads(ids)
        adapters[l][name][idx] = orig
        num = (lp - lm) / (2 * eps); ana = float(grads[l][name][idx])
        print(f'L{l} {name}{idx} numeric {num:.6f} analytic {ana:.6f} rel {abs(num-ana)/max(1e-6,abs(num)):.4f}')

def main():
    if args.gradcheck: gradcheck(); return
    t0 = time.time()
    print(f'rank {R} adapter params {n_adapter_params} ({n_adapter_params*3/8/1e6:.2f} MB @3bpw)', flush=True)
    base = {}
    for m in ('A', 'fused'):
        lp, lc = eval_loss(EVAL_PROSE, m), eval_loss(EVAL_CODE, m)
        base[m] = dict(loss_prose=lp, loss_code=lc)
        print(f'init {m}: prose PPL {math.exp(lp):.2f} code PPL {math.exp(lc):.2f} ({time.time()-t0:.0f}s)', flush=True)
    ids = corpus_ids()
    print(f'corpus tokens {len(ids)} ({time.time()-t0:.0f}s)', flush=True)
    m_adam = [dict((k, np.zeros_like(v)) for k, v in a.items()) for a in adapters]
    v_adam = [dict((k, np.zeros_like(v)) for k, v in a.items()) for a in adapters]
    hist = []
    for step in range(1, args.steps + 1):
        tot_loss = 0.0
        acc = None
        for _ in range(args.batch):
            s = int(rng.integers(0, len(ids) - SEQ - 1))
            loss, grads = loss_and_grads(ids[s:s+SEQ])
            tot_loss += loss / args.batch
            if acc is None: acc = grads
            else:
                for ga, gg in zip(acc, grads):
                    for k in ga: ga[k] += gg[k]
        for ga in acc:
            for k in ga: ga[k] /= args.batch
        # global-norm clip
        gn = math.sqrt(sum(float((g * g).sum()) for ga in acc for g in ga.values()))
        clip = min(1.0, 1.0 / max(gn, 1e-9))
        for l in range(L):
            for k in adapters[l]:
                g = acc[l][k] * clip
                m_adam[l][k] = 0.9 * m_adam[l][k] + 0.1 * g
                v_adam[l][k] = 0.999 * v_adam[l][k] + 0.001 * g * g
                mh = m_adam[l][k] / (1 - 0.9 ** step); vh = v_adam[l][k] / (1 - 0.999 ** step)
                adapters[l][k] -= args.lr * mh / (np.sqrt(vh) + 1e-8)
        hist.append(tot_loss)
        if step % 5 == 0 or step == 1:
            gates = [1 / (1 + math.exp(-float(a['gate'][0]))) for a in adapters]
            print(f'step {step} loss {tot_loss:.3f} gradnorm {gn:.2f} gate mean {np.mean(gates):.3f} '
                  f'min {np.min(gates):.3f} max {np.max(gates):.3f} ({time.time()-t0:.0f}s)', flush=True)
    tokens = args.steps * args.batch * SEQ
    results = {}
    for m in ('A', 'fused', 'routed', 'expert_only', 'core'):
        lp, lc = eval_loss(EVAL_PROSE, m), eval_loss(EVAL_CODE, m)
        results[m] = dict(loss_prose=lp, ppl_prose=math.exp(lp), loss_code=lc, ppl_code=math.exp(lc))
        print(f'{m:12s} prose PPL {math.exp(lp):12.2f} code PPL {math.exp(lc):12.2f}', flush=True)
    prompts = [('conv', 'The capital of France is', 'Paris'),
               ('code', 'def add(a, b):\n    return', 'a + b'),
               ('arith', '17 + 25 =', '42'),
               ('tool', '{"tool": "get_weather", "arguments": {"city":', 'Paris')]
    gen = {}
    for m in ('A', 'fused'):
        gen[m] = {}; hits = 0
        for fam, prompt, want in prompts:
            out = generate(prompt, m); gen[m][fam] = out; hits += want in out
        gen[m]['exact_hits'] = f'{hits}/{len(prompts)}'
        print(f'gen {m}: {gen[m]}', flush=True)
    gates = [1 / (1 + math.exp(-float(a['gate'][0]))) for a in adapters]
    mlp_seed = L * 3 * D * 1536 * 3 / 8 / 1e6
    emb_seed = VOCAB * D * 3 / 8 / 1e6
    attn_seed = L * (D*D + 2*D*192 + D*D) * 3 / 8 / 1e6
    adapt_mb = n_adapter_params * 3 / 8 / 1e6
    out = dict(rank=R, steps=args.steps, batch=args.batch, seq=SEQ, lr=args.lr,
               tokens_trained=tokens, corpus_tokens=len(ids), adapter_params=n_adapter_params,
               train_hist=hist, init=base, results=results, gen=gen, gates=gates,
               working_mb=dict(single=emb_seed + attn_seed + mlp_seed,
                               mixed=emb_seed + attn_seed + 2 * mlp_seed + adapt_mb, adapters=adapt_mb),
               seconds=time.time() - t0)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    json.dump(out, open(path, 'w'), indent=1)
    print('wrote', path, f'{time.time()-t0:.0f}s')

if __name__ == '__main__':
    main()
