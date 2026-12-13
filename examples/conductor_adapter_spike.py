#!/usr/bin/env python3
"""Conductor-adapter + layer-drop spike, SmolLM2-135M 6bpw keimseed export.
Measured run (docs/conductor-layerdrop-moe.md) used this script's
model/corpus/protocol with two host-load deviations: EMA adapters were
fitted on stride-2 tokens (N=384) at lam_rel=1e-2 in staged processes
(shared-host OOM kills), and rank-128/192 were derived from the saved
full maps. Set KEIM_ST to a safetensors export of the 6bpw teacher
(keimseed export).
numpy only (einsum matmuls: reference BLAS here is ~0.4 GFLOPS, einsum ~2.3).
Question: can a small ridge adapter fed by causal EMA (Chimera-style
recurrence) features replace stripped attention, and what does layer
dropping cost? Paired activations from teacher forward; adapters fitted
per layer (dual ridge), evaluated free-running through the stack."""
import json, struct, re, time, math, os, sys
import numpy as np

SCRATCH = os.path.expanduser('~/workspace/.scratch-conductor')
ST = os.environ.get('KEIM_ST', f'{SCRATCH}/smollm2-135m-6bpw.safetensors')
TOK = os.path.expanduser('~/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json')
REPO = os.path.expanduser('~/workspace/research/synthexis-keimkern-studio')
D, L, NH, NKV, HD, VOCAB = 576, 30, 9, 3, 64, 49152
SEQ, N_TRAIN, N_EVAL = 128, 6, 3

def mm(a, b): return np.einsum('ij,jk->ik', a, b)

# weights: transposed contiguous copies (in,out) for einsum
def load_weights():
    with open(ST, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; hdr = json.loads(f.read(n))
    mm_ = np.memmap(ST, dtype=np.uint8, mode='r'); base = 8 + n; out = {}
    for k, v in hdr.items():
        if k == '__metadata__': continue
        a, b = v['data_offsets']
        arr = np.frombuffer(mm_, dtype=np.float32, count=(b - a) // 4, offset=base + a).reshape(v['shape'])
        out[k] = np.ascontiguousarray(arr.T) if arr.ndim == 2 else np.array(arr)
    return out
W = load_weights()
def w(name): return W[name]
EMB_T = W['model.embed_tokens.weight']  # (D, VOCAB)

# --- GPT2 byte-level BPE (tokenizer.json) ---
def _b2u():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))
B2U = _b2u(); _tok = json.load(open(TOK)); VOCAB_MAP = _tok['model']['vocab']
RANKS = {}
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
                ids.append(VOCAB_MAP[sym])
    return ids

# --- model ---
def rms(x, g): return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * g
def rope(x, cos, sin):
    x1, x2 = x[..., :HD//2], x[..., HD//2:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
def attn_out(xn, l, cos, sin):
    T = xn.shape[0]
    q = mm(xn, w(f'model.layers.{l}.self_attn.q_proj.weight')).reshape(T, NH, HD)
    k = mm(xn, w(f'model.layers.{l}.self_attn.k_proj.weight')).reshape(T, NKV, HD)
    v = mm(xn, w(f'model.layers.{l}.self_attn.v_proj.weight')).reshape(T, NKV, HD)
    q = rope(q, cos[:, None, :], sin[:, None, :]); k = rope(k, cos[:, None, :], sin[:, None, :])
    k = np.repeat(k, NH // NKV, 1); v = np.repeat(v, NH // NKV, 1)
    s = np.einsum('thd,shd->hts', q, k) / math.sqrt(HD)
    s += np.triu(np.full((T, T), -1e30, np.float32), 1)[None]
    s -= s.max(-1, keepdims=True); e = np.exp(s); p = e / e.sum(-1, keepdims=True)
    return mm(np.einsum('hts,shd->thd', p, v).reshape(T, D), w(f'model.layers.{l}.self_attn.o_proj.weight'))
def mlp(xn, l):
    g = mm(xn, w(f'model.layers.{l}.mlp.gate_proj.weight'))
    u = mm(xn, w(f'model.layers.{l}.mlp.up_proj.weight'))
    return mm(g / (1 + np.exp(-g)) * u, w(f'model.layers.{l}.mlp.down_proj.weight'))

DECAYS = [0.5, 0.9, 0.99]
def features(xn, kind):
    if kind == 'cur': return xn
    parts = [xn]
    for dec in DECAYS:
        ema = np.empty_like(xn); state = np.zeros(D, np.float32)
        for t in range(xn.shape[0]):
            state = dec * state + (1 - dec) * xn[t]
            ema[t] = state / (1 - dec ** (t + 1))
        parts.append(ema)
    return np.concatenate(parts, 1)  # kind == 'ema'

def forward(ids, mode='full', adapters=None, drop_layers=(), collect=None):
    T = len(ids); pos = np.arange(T)
    inv = 1.0 / (100000.0 ** (np.arange(0, HD, 2) / HD)); ang = pos[:, None] * inv[None, :]
    cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x = EMB_T.T[ids].copy()
    for l in range(L):
        if l in drop_layers: continue
        xn = rms(x, w(f'model.layers.{l}.input_layernorm.weight'))
        if mode == 'full':
            a = attn_out(xn, l, cos, sin)
            if collect is not None: collect.setdefault(l, []).append((xn.copy(), a.copy()))
        elif mode == 'stripped':
            a = 0.0
        elif mode == 'adapter':
            ad = adapters[l]; f = features(xn, ad['kind'])
            a = mm(f, ad['A']) if 'A' in ad else mm(mm(f, ad['V']), ad['U'])
        x = x + a
        x = x + mlp(rms(x, w(f'model.layers.{l}.post_attention_layernorm.weight')), l)
    return mm(rms(x, w('model.norm.weight')), EMB_T)

def ppl(chunks, **kw):
    tot, cnt = 0.0, 0
    for ids in chunks:
        lg = forward(ids, **kw)[:-1].astype(np.float64)
        lg -= lg.max(-1, keepdims=True)
        lse = np.log(np.exp(lg).sum(-1)); tgt = np.array(ids[1:])
        tot += float((lse - lg[np.arange(len(tgt)), tgt]).sum()); cnt += len(tgt)
    return math.exp(tot / cnt)


TRAIN_TEXT = """
The history of the small town began more than two hundred years ago, when farmers settled along the river and built a mill to grind their grain. Over time, shops and houses appeared along the main road, and the town became a center for trade in the region. People came from nearby villages to sell their goods, buy supplies, and hear the latest news. In the winter the river froze and children skated on the ice, while in the summer families gathered on its banks to fish and swim. Although much has changed since those early days, the old mill still stands near the bridge, and visitors can walk through its rooms to learn how flour was made in the past. Every spring the town holds a fair, and the streets fill with music, food stalls, and games for children of all ages.
When you cook rice, it is important to measure the water carefully. Too much water will make the rice soft and sticky, while too little will leave it hard in the center. Rinse the grains first to remove extra starch, then add them to a pot with water and a little salt. Bring the water to a boil, cover the pot, and turn the heat down low. Let it cook without lifting the lid for about eighteen minutes. After that, remove the pot from the heat and let it stand for five more minutes before serving. If you like, you can stir in some butter, chopped herbs, or a squeeze of lemon juice to give the rice more flavor. Leftover rice can be kept in the fridge and used the next day for fried rice with eggs and vegetables.
Maria had worked at the library for almost ten years, and she knew most of the regular visitors by name. Every morning she opened the doors at nine, watered the plants by the window, and checked the list of books that were due back that day. Some people came to study in the quiet room upstairs, while others brought their children for story time in the afternoon. Maria loved helping readers find a book they would enjoy, and she kept a notebook full of suggestions for every taste. When the town council talked about closing the library to save money, hundreds of people signed a letter asking them to keep it open. In the end the council agreed, and the library received new computers and a fresh coat of paint.
The train left the city just after dawn and rolled slowly through fields covered in mist. Anna watched the landscape change as the sun rose higher in the sky. First there were factories and rows of houses, then wide fields of wheat, and finally dark forests that seemed to stretch forever. She had packed a sandwich, an apple, and a book for the journey, but mostly she looked out of the window and thought about the summer ahead. Her grandmother lived in a village near the mountains, and Anna had not seen her since the previous year. The train would arrive in the early afternoon, and her grandmother had promised to meet her at the station with the old blue car.
Regular exercise is one of the best things you can do for your health. It strengthens your heart, builds muscle, and helps you sleep better at night. You do not need to join an expensive gym to stay active. Walking, cycling, swimming, and gardening all count as exercise, and even thirty minutes a day can make a real difference. The key is to choose something you enjoy, because you are much more likely to keep doing it. Start slowly if you have not exercised in a long time, and increase the amount gradually over several weeks. Drink plenty of water, wear comfortable shoes, and stop if you feel pain. Over time, you will notice that you have more energy and feel less stressed.
The old lighthouse had guided ships safely to shore for more than a century. Its lamp turned slowly through the night, sending a beam of light across the dark water. Thomas, the keeper, climbed the narrow stairs every evening to light the lamp and check that everything was in order. He kept a careful record of the weather, the ships that passed, and any unusual events. During storms, waves crashed against the rocks below, and the whole tower seemed to shake. Thomas did not mind the lonely life. He liked the quiet, the sound of the sea, and the feeling that his work kept strangers safe. When he finally retired, the town gave him a medal and named the path to the lighthouse after him.
"""
EVAL_TEXT = """
Learning a new language takes time and patience, but it can also be a lot of fun. The best way to begin is to listen to the language every day, even if you only understand a few words at first. Songs, films, and simple stories can help you get used to the sounds and rhythm of speech. It is also important to speak from the very beginning, even if you make many mistakes. Most people are happy to help, and they will not mind if your grammar is not perfect. Writing a few sentences each day in a notebook is another good habit. After a few months, you will be surprised at how much you can understand and say. The secret is not talent, but regular practice over a long period of time.
The garden behind the house was small, but it produced a surprising amount of food. In spring, David planted rows of beans, peas, and carrots, and set out young tomato plants when the weather grew warm. He watered the garden early in the morning before the sun became too strong, and he pulled weeds whenever he had a spare moment. By midsummer, the tomato plants were taller than he was, and the branches were heavy with red fruit. His neighbors often found bags of vegetables on their doorsteps, because David always grew more than his family could eat. In autumn, he saved seeds from the best plants so that he could grow them again the following year.
When the museum opened its new exhibition, crowds of people came to see the paintings. The most famous work showed a harbor at sunset, with fishing boats returning home under a golden sky. Visitors stood quietly in front of it, pointing out details to one another. In the next room there were photographs of the city taken a hundred years ago, showing streets full of horses and carts. Children were given worksheets with questions to answer as they walked around, and many of them ran from room to room looking for clues. The museum director said the exhibition had taken two years to prepare, and she hoped it would encourage more people to take an interest in art and local history.
"""

def corpus():
    def chunks(text, n):
        ids = encode(text)
        return [ids[i*SEQ:(i+1)*SEQ] for i in range(min(n, len(ids)//SEQ))], len(ids)
    tr, ntr = chunks(TRAIN_TEXT, N_TRAIN)
    ev, nev = chunks(EVAL_TEXT, N_EVAL)
    print(f'train {ntr} tok/{len(tr)} chunks, eval {nev} tok/{len(ev)} chunks, seq {SEQ}', flush=True)
    return tr, ev

def fit_adapters(collect, kind, lam_rel=1e-3, ranks=(64, 32)):
    """Dual ridge per layer. Returns {rank_or_None: adapters}, stats."""
    full, by_rank, stats = [], {r: [] for r in ranks}, []
    rng = np.random.default_rng(0)
    for l in range(L):
        X = np.concatenate([features(xn, kind) for xn, a in collect[l]])
        Y = np.concatenate([a for xn, a in collect[l]])
        K = mm(X, X.T).astype(np.float64)
        lam = lam_rel * np.trace(K) / K.shape[0]
        alpha = np.linalg.solve(K + lam * np.eye(K.shape[0]), Y.astype(np.float64))
        A = mm(X.T, alpha.astype(np.float32))  # (F,D)
        pred = mm(X, A)
        r2 = 1 - float(((Y - pred) ** 2).sum() / (Y ** 2).sum())
        st = {'layer': l, 'r2_full': r2}
        full.append({'kind': kind, 'A': A})
        if ranks:
            # randomized SVD of A
            Om = rng.standard_normal((D, max(ranks) + 8)).astype(np.float32)
            Q, _ = np.linalg.qr(mm(A, Om))
            B = mm(Q.T, A)                       # (r+8, D)
            Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
            U = mm(Q, Ub)                        # (F, r+8)
            for r in ranks:
                V = (U[:, :r] * S[:r]).astype(np.float32); Uu = Vt[:r].astype(np.float32)
                pr = mm(mm(X, V), Uu)
                st[f'r2_r{r}'] = 1 - float(((Y - pr) ** 2).sum() / (Y ** 2).sum())
                by_rank[r].append({'kind': kind, 'V': V, 'U': Uu})
        stats.append(st)
        print(f"  {kind} layer {l} R2={r2:.3f} " +
              ' '.join(f"r{r}={st.get(f'r2_r{r}',0):.3f}" for r in ranks), flush=True)
    return {None: full, **by_rank}, stats

def main():
    t0 = time.time(); tr, ev = corpus(); res = {}; all_stats = {}
    for mode in ['full', 'stripped']:
        res[mode] = ppl(ev, mode=mode)
        print(mode, 'PPL', round(res[mode], 2), f'{time.time()-t0:.0f}s', flush=True)
    collect = {}
    for ids in tr: forward(ids, mode='full', collect=collect)
    print('collected teacher activations', f'{time.time()-t0:.0f}s', flush=True)
    for kind, ranks in [('cur', ()), ('ema', (64, 32))]:
        ads, st = fit_adapters(collect, kind, ranks=ranks)
        all_stats[kind] = st
        for r, ad in ads.items():
            key = f'adapter-{kind}' + (f'-r{r}' if r else '-full')
            res[key] = ppl(ev, mode='adapter', adapters=ad)
            print(key, 'PPL', round(res[key], 2), f'{time.time()-t0:.0f}s', flush=True)
    drops = {}
    for name, dl in [('middle-2', [14, 15]), ('middle-4', [13, 14, 15, 16]),
                     ('middle-6', list(range(12, 18))), ('middle-10', list(range(10, 20))),
                     ('even-6', [5, 10, 15, 20, 25, 28]), ('even-10', list(range(3, 30, 3))),
                     ('last-4', [26, 27, 28, 29]), ('first-2', [0, 1])]:
        drops[name] = {'layers': dl, 'ppl': ppl(ev, mode='full', drop_layers=set(dl))}
        print('drop', name, round(drops[name]['ppl'], 2), f'{time.time()-t0:.0f}s', flush=True)
    out = {'ppl': res, 'drops': drops, 'adapter_stats': all_stats, 'seq': SEQ,
           'train_chunks': len(tr), 'eval_chunks': len(ev), 'decays': DECAYS,
           'seconds': time.time() - t0}
    json.dump(out, open(f'{SCRATCH}/results.json', 'w'), indent=1)
    print(json.dumps(res, indent=1)); print(json.dumps({k: v['ppl'] for k, v in drops.items()}, indent=1))

if __name__ == '__main__':
    main()
