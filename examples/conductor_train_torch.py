#!/usr/bin/env python3
"""Conductor adapter training (PyTorch CPU): end-to-end LM-loss
training of low-rank in/out adapters + FiLM + learned gates bridging
seeded MLP expert B (SmolLM-135M 3bpw export) into host A
(SmolLM2-135M 6bpw export) residual stream. See conductor_train.py
(numpy manual-backprop twin, gradient-checked) for design; this
version exists because system reference BLAS made numpy ~0.5 GFLOPS.
Requires torch (pip install torch --index-url .../whl/cpu).
"""
import argparse, json, math, os, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=100)
ap.add_argument('--rank', type=int, default=32)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--seq', type=int, default=128)
ap.add_argument('--batch', type=int, default=2)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--skip-init', action='store_true')
ap.add_argument('--resume', action='store_true')
ap.add_argument('--eval-seq', type=int, default=0)
ap.add_argument('--final-modes', default='fused,routed')
ap.add_argument('--prior-steps', type=int, default=0)
ap.add_argument('--out', default='conductor-train-results.json')
ap.add_argument('--no-gen', action='store_true')
ap.add_argument('--gen-tokens', type=int, default=8)
ap.add_argument('--gen-modes', default='A,fused')
args = ap.parse_args()

sys.argv = ['conductor_train.py', '--seq', str(args.seq), '--rank', str(args.rank)]
import importlib.util
spec = importlib.util.spec_from_file_location(
    'ct', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'conductor_train.py'))
ct = importlib.util.module_from_spec(spec); spec.loader.exec_module(ct)

import torch
torch.manual_seed(args.seed)
torch.set_num_threads(2)
D, L, NH, NKV, HD = ct.D, ct.L, ct.NH, ct.NKV, ct.HD
SEQ, R = args.seq, args.rank
EVAL_SEQ = args.eval_seq or SEQ
rng = np.random.default_rng(args.seed)

def load_torch(Wd, mlp_only=False):
    out = {}
    for k in Wd.hdr:
        if mlp_only and '.mlp.' not in k: continue
        out[k] = torch.from_numpy(np.ascontiguousarray(Wd[k])).to(torch.bfloat16)
    return out
t0 = time.time()
WA = load_torch(ct.WA); WB = load_torch(ct.WB, mlp_only=True)
ct.WA.cache.clear(); ct.WB.cache.clear()
for _w in (ct.WA, ct.WB):
    try: _w.raw._mmap.close()
    except Exception: pass
import gc; gc.collect()
print(f'weights loaded {time.time()-t0:.0f}s', flush=True)

adapters = []
for l in range(L):
    adapters.append(torch.nn.ParameterDict(dict(
        din=torch.nn.Parameter(torch.randn(D, R) * 0.02),
        uin=torch.nn.Parameter(torch.zeros(R, D)),
        dout=torch.nn.Parameter(torch.randn(D, R) * 0.02),
        uout=torch.nn.Parameter(torch.zeros(R, D)),
        gamma=torch.nn.Parameter(torch.zeros(D)),
        beta=torch.nn.Parameter(torch.zeros(D)),
        gate=torch.nn.Parameter(torch.tensor([-2.0])))))
CKPT = os.path.expanduser('~/workspace/.scratch-conductor-train/adapters.npz')
if args.resume and os.path.exists(CKPT):
    z = np.load(CKPT)
    for l, a in enumerate(adapters):
        for k in a: a[k].data = torch.from_numpy(z[f'{l}.{k}'])
    print('resumed adapters from', CKPT, flush=True)
params = [p for a in adapters for p in a.values()]
n_params = sum(p.numel() for p in params)

COS = torch.from_numpy(ct.COS).to(torch.bfloat16); SIN = torch.from_numpy(ct.SIN).to(torch.bfloat16)
def rms(x, g):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5) * g.float()
def rope(x, T):
    c, s = COS[:T, None, :], SIN[:T, None, :]
    x1, x2 = x[..., :HD//2], x[..., HD//2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)
def attn(Wd, xn, l):
    xn = xn.to(torch.bfloat16)
    T = xn.shape[0]
    q = rope((xn @ Wd[f'model.layers.{l}.self_attn.q_proj.weight']).reshape(T, NH, HD), T)
    k = rope((xn @ Wd[f'model.layers.{l}.self_attn.k_proj.weight']).reshape(T, NKV, HD), T)
    v = (xn @ Wd[f'model.layers.{l}.self_attn.v_proj.weight']).reshape(T, NKV, HD)
    k = k.repeat_interleave(NH // NKV, 1); v = v.repeat_interleave(NH // NKV, 1)
    s = torch.einsum('thd,shd->hts', q, k) / math.sqrt(HD)
    s = s + torch.triu(torch.full((T, T), -1e30), 1)[None]
    p = s.float().softmax(-1).to(torch.bfloat16)
    o = torch.einsum('hts,shd->thd', p, v).reshape(T, D)
    return (o @ Wd[f'model.layers.{l}.self_attn.o_proj.weight']).float()
def mlp(Wd, xn, l):
    xn = xn.to(torch.bfloat16)
    g = xn @ Wd[f'model.layers.{l}.mlp.gate_proj.weight']
    u = xn @ Wd[f'model.layers.{l}.mlp.up_proj.weight']
    return ((torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16) @ Wd[f'model.layers.{l}.mlp.down_proj.weight']).float()

def forward(ids, mode='fused'):
    x = WA['model.embed_tokens.weight'].T[torch.tensor(ids)].float().clone()
    for l in range(L):
        xn = rms(x, WA[f'model.layers.{l}.input_layernorm.weight'])
        x = x + attn(WA, xn, l)
        xn2 = rms(x, WA[f'model.layers.{l}.post_attention_layernorm.weight'])
        if mode == 'A':
            delta = mlp(WA, xn2, l)
        elif mode == 'core':
            delta = torch.zeros_like(xn2)
        else:
            da = mlp(WA, xn2, l)
            a = adapters[l]
            xin_b = xn2 + (xn2 @ a['din']) @ a['uin']
            db = mlp(WB, xin_b, l)
            db = db + (db @ a['dout']) @ a['uout']
            db = db * (1.0 + a['gamma']) + a['beta']
            scale = (torch.sqrt((da * da).mean(-1, keepdim=True) + 1e-6) /
                     torch.sqrt((db * db).mean(-1, keepdim=True) + 1e-6))
            db_nm = db * scale
            if mode == 'fused':
                g = torch.sigmoid(a['gate'])
                delta = (1 - g) * da + g * db_nm
            elif mode == 'routed':
                delta = db_nm if l % 2 == 1 else da
            elif mode == 'expert_only':
                delta = db_nm
        x = x + delta
    return (rms(x, WA['model.norm.weight'].float()).to(torch.bfloat16) @ WA['model.embed_tokens.weight']).float()

def eval_loss(text, mode):
    ids = ct.encode(text); tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, min(len(ids) - EVAL_SEQ, 3 * EVAL_SEQ), EVAL_SEQ):
            chunk = ids[i:i+EVAL_SEQ]
            lg = forward(chunk, mode)[:-1]
            tot += float(torch.nn.functional.cross_entropy(
                lg, torch.tensor(chunk[1:]), reduction='sum')); cnt += EVAL_SEQ - 1
    return tot / cnt

def generate(prompt, mode, n=8):
    ids = ct.encode(prompt)
    with torch.no_grad():
        for _ in range(n):
            ids.append(int(torch.argmax(forward(ids[-SEQ:], mode)[-1])))
    return ct.decode(ids[len(ct.encode(prompt)):])

def main():
    print(f'rank {R} adapter params {n_params} ({n_params*3/8/1e6:.2f} MB @3bpw)', flush=True)
    base = {}
    for m in (() if args.skip_init else ('A', 'fused')):
        lp, lc = eval_loss(ct.EVAL_PROSE, m), eval_loss(ct.EVAL_CODE, m)
        base[m] = dict(loss_prose=lp, loss_code=lc)
        print(f'init {m}: prose PPL {math.exp(lp):.2f} code PPL {math.exp(lc):.2f} ({time.time()-t0:.0f}s)', flush=True)
    ids = ct.corpus_ids()
    print(f'corpus tokens {len(ids)} ({time.time()-t0:.0f}s)', flush=True)
    for _ in range(args.prior_steps * args.batch):
        rng.integers(0, len(ids) - SEQ - 1)
    opt = torch.optim.Adam(params, lr=args.lr)
    hist = []
    for step in range(1, args.steps + 1):
        losses = []
        for _ in range(args.batch):
            s = int(rng.integers(0, len(ids) - SEQ - 1))
            chunk = ids[s:s+SEQ]
            lg = forward(chunk, 'fused')[:-1]
            losses.append(torch.nn.functional.cross_entropy(lg, torch.tensor(chunk[1:])))
        loss = sum(losses) / args.batch
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        hist.append(float(loss.detach()))
        np.savez(CKPT, **{f'{l}.{k}': a[k].detach().numpy() for l, a in enumerate(adapters) for k in a})
        if True:
            gates = [float(torch.sigmoid(a['gate'].detach())) for a in adapters]
            print(f'step {step} loss {hist[-1]:.3f} gradnorm {float(gn):.2f} gate mean {np.mean(gates):.3f} '
                  f'min {np.min(gates):.3f} max {np.max(gates):.3f} ({time.time()-t0:.0f}s)', flush=True)
    results = {}
    for m in ([] if args.final_modes == 'none' else args.final_modes.split(',')):
        lp, lc = eval_loss(ct.EVAL_PROSE, m), eval_loss(ct.EVAL_CODE, m)
        results[m] = dict(loss_prose=lp, ppl_prose=math.exp(lp), loss_code=lc, ppl_code=math.exp(lc))
        print(f'{m:12s} prose PPL {math.exp(lp):12.2f} code PPL {math.exp(lc):12.2f}', flush=True)
    prompts = [('conv', 'The capital of France is', 'Paris'),
               ('code', 'def add(a, b):\n    return', 'a + b'),
               ('arith', '17 + 25 =', '42'),
               ('tool', '{"tool": "get_weather", "arguments": {"city":', 'Paris')]
    gen = {}
    for m in (() if args.no_gen else args.gen_modes.split(',')):
        gen[m] = {}; hits = 0
        for fam, prompt, want in prompts:
            out = generate(prompt, m, n=args.gen_tokens); gen[m][fam] = out; hits += want in out
        gen[m]['exact_hits'] = f'{hits}/{len(prompts)}'
        print(f'gen {m}: {gen[m]}', flush=True)
    gates = [float(torch.sigmoid(a['gate'].detach())) for a in adapters]
    mlp_seed = L * 3 * D * 1536 * 3 / 8 / 1e6
    emb_seed = ct.VOCAB * D * 3 / 8 / 1e6
    attn_seed = L * (D*D + 2*D*192 + D*D) * 3 / 8 / 1e6
    adapt_mb = n_params * 3 / 8 / 1e6
    out = dict(rank=R, steps=args.steps, batch=args.batch, seq=SEQ, lr=args.lr,
               tokens_trained=(args.prior_steps + args.steps) * args.batch * SEQ, prior_steps=args.prior_steps, eval_seq=EVAL_SEQ, corpus_tokens=len(ids),
               adapter_params=n_params, train_hist=hist, init=base, results=results,
               gen=gen, gates=gates,
               working_mb=dict(single=emb_seed + attn_seed + mlp_seed,
                               mixed=emb_seed + attn_seed + 2 * mlp_seed + adapt_mb, adapters=adapt_mb),
               seconds=time.time() - t0)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    json.dump(out, open(path, 'w'), indent=1)
    print('wrote', path, f'{time.time()-t0:.0f}s')

if __name__ == '__main__':
    main()
