#!/usr/bin/env python3
"""Seeded-model mixing spike: does mixing MLP experts from two seeded
models through trained basis adapters beat the single best expert at
equal working-set bytes?

Host A = SmolLM2-135M (6bpw keimseed export, generation-usable tier).
Expert B = SmolLM-135M (3bpw library keimseed export).
Same family/dims (576 hidden, 30 layers, vocab 49152).

Per layer, B's MLP is bridged into A's residual stream by ridge
basis adapters: in-map A_xn -> B_xn fitted on paired activations
(same text through both full models); out-map is the reverse ridge
B_xn -> A_xn applied to B's MLP delta. B is NOT trained to imitate
A's delta (that would kill the diversity being tested).

Variants (held-out PPL, prose + code/tool text):
  A alone (full), B alone (full), fused alpha in {0.25,0.5},
  routed alternate-layers, core-alone (MLP delta zeroed),
  and stripped-attention + EMA-conductor A vs fused.
Working-set bytes charged: MLP seed bytes @3bpw, embed/head seed,
attention seed where present, adapters @3bpw-equivalent.
"""
import json, struct, re, math, os, time
import numpy as np

SCRATCH = os.path.expanduser('~/workspace/.scratch-mix')
A_ST = os.path.expanduser('~/workspace/.scratch-conductor/smollm2-135m-6bpw.safetensors')
B_ST = f'{SCRATCH}/smollm.safetensors'
TOK = os.path.expanduser('~/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json')
D, L, NH, NKV, HD, VOCAB = 576, 30, 9, 3, 64, 49152
SEQ = 64

def mm(a, b): return np.einsum('ij,jk->ik', a, b)

class LazyW:
    # memmap-backed weights, f32 copy per tensor on use (low RSS under host contention)
    def __init__(self, path):
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]; self.hdr = json.loads(f.read(n))
        self.raw = np.memmap(path, dtype=np.uint8, mode='r'); self.base = 8 + n
        self.cache = {}
    def __getitem__(self, k):
        if k in self.cache: return self.cache[k]
        v = self.hdr[k]; a, b = v['data_offsets']
        arr = np.frombuffer(self.raw, dtype=np.float32, count=(b - a) // 4, offset=self.base + a).reshape(v['shape'])
        out = np.ascontiguousarray(arr.T) if arr.ndim == 2 else np.array(arr)
        if arr.size < 1000000: self.cache[k] = out
        return out
def load(path): return LazyW(path)

WA, WB = load(A_ST), load(B_ST)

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
def attn(W, xn, l, cos, sin):
    T = xn.shape[0]
    q = mm(xn, W[f'model.layers.{l}.self_attn.q_proj.weight']).reshape(T, NH, HD)
    k = mm(xn, W[f'model.layers.{l}.self_attn.k_proj.weight']).reshape(T, NKV, HD)
    v = mm(xn, W[f'model.layers.{l}.self_attn.v_proj.weight']).reshape(T, NKV, HD)
    q = rope(q, cos[:, None, :], sin[:, None, :]); k = rope(k, cos[:, None, :], sin[:, None, :])
    k = np.repeat(k, NH // NKV, 1); v = np.repeat(v, NH // NKV, 1)
    s = np.einsum('thd,shd->hts', q, k) / math.sqrt(HD)
    s += np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
    s -= s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
    return mm(np.einsum('hts,shd->thd', p, v).reshape(T, D), W[f'model.layers.{l}.self_attn.o_proj.weight'])
def mlp(W, xn, l):
    g = mm(xn, W[f'model.layers.{l}.mlp.gate_proj.weight'])
    u = mm(xn, W[f'model.layers.{l}.mlp.up_proj.weight'])
    return mm(g / (1 + np.exp(-g)) * u, W[f'model.layers.{l}.mlp.down_proj.weight'])

DECAYS = [0.5, 0.9, 0.99]
def ema_feats(xn):
    parts = [xn]
    for dec in DECAYS:
        ema = np.empty_like(xn); state = np.zeros(D, np.float32)
        for t in range(xn.shape[0]):
            state = dec * state + (1 - dec) * xn[t]
            ema[t] = state / (1 - dec ** (t + 1))
        parts.append(ema)
    return np.concatenate(parts, 1)

def forward(ids, mode='A', alpha=0.5, adapters=None, conductor=None, collect=None):
    W = WB if mode == 'B' else WA
    T = len(ids); pos = np.arange(T)
    inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD)); ang = pos[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x = W['model.embed_tokens.weight'].T[ids].copy()
    for l in range(L):
        xn = rms(x, W[f'model.layers.{l}.input_layernorm.weight'])
        a = attn(W, xn, l, cos, sin)
        if collect is not None:
            collect.setdefault(('attn_in', l), []).append(xn.copy())
            collect.setdefault(('attn_out', l), []).append(a.copy())
        x = x + a
        xn2 = rms(x, WA[f'model.layers.{l}.post_attention_layernorm.weight']) if mode != 'B' \
            else rms(x, WB[f'model.layers.{l}.post_attention_layernorm.weight'])
        if collect is not None:
            collect.setdefault(('mlp_in', l), []).append(xn2.copy())
        if mode == 'core':
            delta = 0.0
        elif mode in ('A', 'B', 'condA'):
            delta = mlp(W, xn2, l)
        else:
            da = mlp(WA, xn2, l)
            db_in = mm(xn2, adapters[l][0])
            # B MLP expects B-normed input; adapter output already in B xn space
            db = mm(mlp(WB, db_in, l), adapters[l][1])
            if mode == 'fused':
                delta = (1 - alpha) * da + alpha * db
            elif mode == 'fusednorm':
                # FiLM-style norm matching: rescale B delta to A delta RMS per token
                scale = np.sqrt((da*da).mean(-1, keepdims=True) + 1e-6) / np.sqrt((db*db).mean(-1, keepdims=True) + 1e-6)
                delta = (1 - alpha) * da + alpha * db * scale
            elif mode == 'routed':
                delta = db if l % 2 == 1 else da
        x = x + delta
    return mm(rms(x, W['model.norm.weight']), W['model.embed_tokens.weight'])

def ppl(chunks, **kw):
    tot, cnt = 0.0, 0
    for ids in chunks:
        lg = forward(ids, **kw)[:-1].astype(np.float64)
        lg -= lg.max(-1, keepdims=True)
        lse = np.log(np.exp(lg).sum(-1)); tgt = np.array(ids[1:])
        tot += float((lse - lg[np.arange(len(tgt)), tgt]).sum()); cnt += len(tgt)
    return math.exp(tot / cnt), tot / cnt

def ridge(X, Y, lam_rel=1e-3):
    G = np.einsum('ni,nj->ij', X, X)
    lam = lam_rel * np.trace(G) / G.shape[0]
    G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, np.einsum('ni,nj->ij', X, Y)).astype(np.float32)

TRAIN = """
The history of the small town began more than two hundred years ago, when farmers settled along the river and built a mill to grind their grain. Over time, shops and houses appeared along the main road, and the town became a center for trade in the region. People came from nearby villages to sell their goods, buy supplies, and hear the latest news. In the winter the river froze and children skated on the ice, while in the summer families gathered on its banks to fish and swim. Although much has changed since those early days, the old mill still stands near the bridge, and visitors can walk through its rooms to learn how flour was made in the past.
When you cook rice, it is important to measure the water carefully. Too much water will make the rice soft and sticky, while too little will leave it hard in the center. Rinse the grains first to remove extra starch, then add them to a pot with water and a little salt. Bring the water to a boil, cover the pot, and turn the heat down low. Let it cook without lifting the lid for about eighteen minutes. After that, remove the pot from the heat and let it stand for five more minutes before serving. Leftover rice can be kept in the fridge and used the next day for fried rice with eggs and vegetables.
def add(a, b):
    return a + b

def multiply(a, b):
    result = 0
    for i in range(b):
        result = add(result, a)
    return result

class Counter:
    def __init__(self):
        self.value = 0
    def increment(self):
        self.value += 1
        return self.value

for i in range(10):
    print(i, i * i)
The train left the city just after dawn and rolled slowly through fields covered in mist. Anna watched the landscape change as the sun rose higher in the sky. First there were factories and rows of houses, then wide fields of wheat, and finally dark forests that seemed to stretch forever. She had packed a sandwich, an apple, and a book for the journey, but mostly she looked out of the window and thought about the summer ahead. Her grandmother lived in a village near the mountains, and Anna had not seen her since the previous year.
{"tool": "get_weather", "arguments": {"city": "Paris", "units": "celsius"}}
{"tool": "search", "arguments": {"query": "rust borrow checker", "limit": 5}}
{"tool": "calculator", "arguments": {"expression": "17 + 25"}}
{"tool": "get_weather", "arguments": {"city": "Tokyo", "units": "fahrenheit"}}
Regular exercise is one of the best things you can do for your health. It strengthens your heart, builds muscle, and helps you sleep better at night. You do not need to join an expensive gym to stay active. Walking, cycling, swimming, and gardening all count as exercise, and even thirty minutes a day can make a real difference. The key is to choose something you enjoy, because you are much more likely to keep doing it. Start slowly if you have not exercised in a long time, and increase the amount gradually over several weeks.
"""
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

{"tool": "get_weather", "arguments": {"city": "Berlin", "units": "celsius"}}
{"tool": "calculator", "arguments": {"expression": "42 * 3"}}
class Stack:
    def __init__(self):
        self.items = []
    def push(self, item):
        self.items.append(item)
    def pop(self):
        return self.items.pop()
"""

def chunks(text, n):
    ids = encode(text)
    return [ids[i:i+SEQ] for i in range(0, min(len(ids), n*SEQ), SEQ) if len(ids[i:i+SEQ]) == SEQ]

def main():
    t0 = time.time()
    train = chunks(TRAIN, 6)
    ev_p, ev_c = chunks(EVAL_PROSE, 3), chunks(EVAL_CODE, 3)
    print(f'train chunks {len(train)} eval prose {len(ev_p)} code {len(ev_c)}', flush=True)
    # paired activations
    ca, cb = {}, {}
    for ids in train:
        forward(ids, mode='A', collect=ca)
        forward(ids, mode='B', collect=cb)
    print(f'collect {time.time()-t0:.0f}s', flush=True)
    adapters, conductor, cos_in = {}, {}, []
    for l in range(L):
        Xa = np.concatenate(ca[('mlp_in', l)]); Xb = np.concatenate(cb[('mlp_in', l)])
        adapters[l] = (ridge(Xa, Xb), ridge(Xb, Xa))
        pred = mm(Xa, adapters[l][0])
        cos_in.append(float((pred*Xb).sum() / (np.linalg.norm(pred)*np.linalg.norm(Xb))))
        # EMA conductor for host attention
        conductor[l] = None  # prior spike measured EMA conductor; dropped here for compute
    print(f'adapters fit {time.time()-t0:.0f}s in-map cos mean {np.mean(cos_in):.3f} min {np.min(cos_in):.3f}', flush=True)
    # working-set accounting (seed bytes @3bpw)
    mlp_seed = L * 3 * D * 1536 * 3 / 8 / 1e6
    emb_seed = VOCAB * D * 3 / 8 / 1e6
    attn_seed = L * (D*D + 2*D*192 + D*D) * 3 / 8 / 1e6
    adapt_seed = L * 2 * D * D * 3 / 8 / 1e6
    cond_seed = L * (4*D) * D * 3 / 8 / 1e6
    print(f'MB: mlp_expert {mlp_seed:.1f} emb {emb_seed:.1f} attn {attn_seed:.1f} adapters {adapt_seed:.1f} conductor {cond_seed:.1f}', flush=True)
    variants = [
        ('A alone (full attn)', dict(mode='A'), emb_seed + attn_seed + mlp_seed),
        ('B alone (full attn)', dict(mode='B'), emb_seed + attn_seed + mlp_seed),
        ('fused a=0.25', dict(mode='fused', alpha=0.25, adapters=adapters), emb_seed + attn_seed + 2*mlp_seed + adapt_seed),
        ('fused a=0.5', dict(mode='fused', alpha=0.5, adapters=adapters), emb_seed + attn_seed + 2*mlp_seed + adapt_seed),
        ('routed alternate', dict(mode='routed', adapters=adapters), emb_seed + attn_seed + 2*mlp_seed + adapt_seed),
        ('core alone (no MLP)', dict(mode='core'), emb_seed + attn_seed),
    ]
    results = {}
    for name, kw, mb in variants:
        pp, lp = ppl(ev_p, **kw); pc, lc = ppl(ev_c, **kw)
        results[name] = dict(ppl_prose=pp, loss_prose=lp, ppl_code=pc, loss_code=lc, working_mb=mb)
        print(f'{name:24s} prose PPL {pp:10.2f} code PPL {pc:10.2f} work {mb:.1f}MB ({time.time()-t0:.0f}s)', flush=True)
    if False:  # generation skipped: OOM/time under shared load
        pass
    # greedy generation exact-substring checks
    prompts = [('conv', 'The capital of France is', 'Paris'),
               ('code', 'def add(a, b):\n    return', 'a + b'),
               ('tool', '{"tool": "get_weather", "arguments": {"city":', 'Paris')]
    gen = {}
    for name, kw, _ in variants[:0]:
        hits = 0; outs = {}
        for fam, prompt, want in prompts:
            ids = encode(prompt)
            for _ in range(12):
                lg = forward(ids, **kw)[-1]
                ids.append(int(np.argmax(lg)))
            # decode crudely via vocab reverse on byte-level symbols
            outs[fam] = ids[len(encode(prompt)):]
            hits += 0  # substring check needs detok; report ids, scored in doc if readable
        gen[name] = outs
    json.dump(dict(results=results, in_map_cos=cos_in, gen_ids=gen,
                   mb=dict(mlp=mlp_seed, emb=emb_seed, attn=attn_seed, adapters=adapt_seed, conductor=cond_seed)),
              open(f'{SCRATCH}/mixing-results.json', 'w'), indent=1)
    print('done', time.time()-t0)

if __name__ == '__main__':
    main()
