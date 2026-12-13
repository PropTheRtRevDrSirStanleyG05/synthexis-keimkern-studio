#!/usr/bin/env python3
"""Cross-model coefficient prediction prototype on real .keimseed payloads.

Question: can a trained predictor (ridge regression on source-model block
features: 8 coefficients + scale + candidate-match) predict a sibling
model's coefficients well enough to store residuals cheaper than v3
entropy coding (marginal H ~3.81 bits/coefficient)?

Measured 2026-12-12 (sampled blocks, held-out half):
  SmolLM->SmolLM2 135M/360M (retrained): coeff corr ~0.000, ridge residual
    entropy = marginal entropy exactly (3.813). DEAD END.
  LFM2->LFM2.5-350M (retrained): corr 0.004, same dead end.
  LFM2->LFM2-VL (true fork): corr 0.335, ridge MSE -11% vs mean, BUT
    residual entropy 3.861 > marginal 3.814 -- storing ridge residuals is
    WORSE than entropy coding alone. Only candidate-match conditioning
    helps (copy-residual H 2.42 on the 36% candidate-same blocks), and
    that is exactly what v3 XOR delta already captures (factor 0.84).
Verdict: no trained-predictor gain beyond v3 delta+entropy. Do not build.
"""
import os, re, struct, sys
import numpy as np

MAP = {'embed_tokens':'token_embd','input_layernorm':'attn_norm',
       'post_attention_layernorm':'ffn_norm','mlp.down_proj':'ffn_down',
       'mlp.gate_proj':'ffn_gate','mlp.up_proj':'ffn_up',
       'self_attn.k_proj':'attn_k','self_attn.o_proj':'attn_output',
       'self_attn.q_proj':'attn_q','self_attn.v_proj':'attn_v'}

def parse(p):
    d = open(p,'rb').read(); assert d[:8] == b'KEIMSEED', p
    ver, block, k, cand, cb = struct.unpack_from('<IIIII', d, 8)
    master, n = struct.unpack_from('<QQ', d, 28); pos = 44; ts = {}
    for _ in range(n):
        nl, = struct.unpack_from('<I', d, pos); pos += 4
        name = d[pos:pos+nl].decode(); pos += nl
        nd, = struct.unpack_from('<I', d, pos); pos += 4
        shape = struct.unpack_from('<%dQ' % nd, d, pos); pos += 8*nd
        raw = d[pos]; pos += 1
        off, bl = struct.unpack_from('<QQ', d, pos); pos += 16
        ts[name] = (shape, raw, off, bl)
    return d, ts

def norm(n):
    n = re.sub(r'^model\.layers\.(\d+)\.', r'blk.\1.', n).replace('model.','')
    for a, b in MAP.items(): n = n.replace(a, b)
    return n

def blocks(d, t):
    shape, raw, off, bl = t
    a = np.frombuffer(d, dtype=np.uint8, count=bl, offset=off).reshape(-1, 6)
    coeff = np.empty((len(a), 8), dtype=np.int8)
    for j in range(4):
        coeff[:, 2*j] = (a[:, 2+j] & 15) - 8
        coeff[:, 2*j+1] = (a[:, 2+j] >> 4) - 8
    return a[:, 0], a[:, 1], coeff

def entropy(x):
    x = np.asarray(x).ravel().astype(int); x = x - x.min()
    c = np.bincount(x); p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())

def pair(pa, pb, label, per_tensor=1500):
    da, ta0 = parse(pa); db, tb = parse(pb)
    ta = {norm(n): v for n, v in ta0.items()}
    common = [n for n in ta if n in tb and ta[n][0] == tb[n][0]
              and not ta[n][1] and not tb[n][1]]
    rng = np.random.default_rng(0)
    XA, XB, CA, CB, SA, SB = [], [], [], [], [], []
    for n in common:
        ca, sa, xa = blocks(da, ta[n]); cb, sb, xb = blocks(db, tb[n])
        m = min(len(xa), len(xb))
        idx = rng.choice(m, size=min(m, per_tensor), replace=False)
        XA.append(xa[idx]); XB.append(xb[idx]); CA.append(ca[idx])
        CB.append(cb[idx]); SA.append(sa[idx]); SB.append(sb[idx])
    Xa = np.vstack(XA).astype(float); Xb = np.vstack(XB).astype(float)
    ca = np.concatenate(CA); cb = np.concatenate(CB)
    sa = np.concatenate(SA).astype(float); sb = np.concatenate(SB).astype(float)
    tr = np.arange(len(Xa)) % 2 == 0; te = ~tr
    F = np.column_stack([np.ones(len(Xa)), Xa, sa/32., (ca == cb).astype(float)])
    W = np.linalg.solve(F[tr].T @ F[tr] + 10*np.eye(F.shape[1]), F[tr].T @ Xb[tr])
    print(f"{label}: tensors={len(common)} blocks={len(Xa)} "
          f"cand-same={np.mean(ca==cb):.4f} "
          f"coeff-corr={np.corrcoef(Xa.ravel(), Xb.ravel())[0,1]:.4f} "
          f"marginalH={entropy(Xb):.3f}")
    for nm, P in [('mean', np.broadcast_to(Xb[tr].mean(0), Xb[te].shape)),
                  ('copy', Xa[te]), ('ridge', F[te] @ W)]:
        print(f"  {nm:6s} MSE={np.mean((Xb[te]-P)**2):.3f} "
              f"residH={entropy(np.clip(np.round(Xb[te]-P),-16,16)):.3f}")

if __name__ == '__main__':
    base = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1
                               else '~/workspace/seedify-library/')
    for a, b, lab in [('SmolLM-135M','SmolLM2-135M','SmolLM->SmolLM2-135 retrained'),
                      ('SmolLM-360M','SmolLM2-360M','SmolLM->SmolLM2-360 retrained'),
                      ('LFM2-350M','LFM2.5-350M','LFM2->LFM2.5-350 retrained'),
                      ('LFM2-350M','LFM2-VL-450M','LFM2->LFM2-VL true fork'),
                      ('LFM2.5-350M','LFM2.5-VL-450M','LFM2.5->VL true fork')]:
        pair(base + a + '.keimseed', base + b + '.keimseed', lab)
