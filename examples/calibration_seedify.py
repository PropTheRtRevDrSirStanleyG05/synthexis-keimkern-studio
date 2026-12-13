#!/usr/bin/env python3
"""Calibration seedify path: GPTQ / AWQ / recovery-LoRA / structured pruning.

Measured on SmolLM2-135M (6bpw keimseed reconstruction as source weights,
cosine 0.9953 vs original; see docs/calibration-recovery-pruning.md).
No torch: numpy Llama forward + byte-level BPE from tokenizer.json.

Usage:
  calibration_seedify.py run <weights.safetensors> <teacher_dir> <out.json>
      [--seed3 <seed3_reconstructed.safetensors>] [--only name,name]
  calibration_seedify.py selftest

Method notes
------------
* GPTQ: sequential layer-wise. Calibration residual stream is propagated
  through already-quantized layers; per linear, Hessian H = X^T X from the
  actual (quantized-model) inputs, Cholesky error feedback, static
  asymmetric groups along the input dim.
* AWQ: per-linear alpha grid search on activation scales
  s_j = mean|x_j|^alpha, objective ||(W - Q(W diag(s)) diag(1/s)) X||_F.
* Recovery LoRA: closed-form activation-aware low-rank residual.
  E = W_orig - W_quant; with H = L L^T, rank-r minimizer of
  ||(E - B A) X||_F is B A = U_r S_r V_r^T L^{-1} from SVD(E L).
  Factors optionally RTN-quantized to 4-bit for storage honesty.
  This is the exact optimum of the layer-output distillation objective;
  LM-loss fine-tuning of the same factors can only improve on it in
  principle, at training cost (see doc for the numpy-backprop blocker).
* Structured pruning: MLP intermediate neurons scored by
  mean|silu(gate)*up| * ||down[:,j]|| on calibration data; attention
  heads by mean output-contribution norm. Pruned units are zeroed here
  (identical math to removing them; byte accounting counts removal).
* Embedding is tied lm_head and has no input Hessian: RTN group quant.
* Effective bpw = measured order-0 symbol entropy + scale overhead
  (fp16 scale+zero per group, entropy-coded scale estimate 0.07 bpw at
  g64 from docs/seedify-quality-frontier.md; both reported).
"""
import json, math, os, re, struct, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np

# ---------------------------------------------------------------- tokenizer
def _byte_encoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))

class BPE:
    def __init__(self, path):
        t = json.load(open(path))
        self.vocab = t["model"]["vocab"]
        self.inv = {v: k for k, v in self.vocab.items()}
        self.ranks = {}
        for i, m in enumerate(t["model"]["merges"]):
            a, b = m.split(" ") if isinstance(m, str) else m
            self.ranks[(a, b)] = i
        self.enc = _byte_encoder()
        self.dec = {v: k for k, v in self.enc.items()}
        self.pat = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+")
        self.cache = {}

    def _bpe(self, word):
        if word in self.cache:
            return self.cache[word]
        symbols = list(word)
        while len(symbols) > 1:
            pairs = [(self.ranks.get((symbols[i], symbols[i + 1]), 1 << 30), i)
                     for i in range(len(symbols) - 1)]
            rank, i = min(pairs)
            if rank == 1 << 30:
                break
            symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
        self.cache[word] = symbols
        return symbols

    def encode(self, text):
        ids = []
        for chunk in self.pat.findall(text):
            # Digits pre-tokenizer: individual digits (regex above splits \d)
            mapped = "".join(self.enc[b] for b in chunk.encode("utf-8"))
            for sym in self._bpe(mapped):
                ids.append(self.vocab[sym])
        return ids

    def decode(self, ids):
        s = "".join(self.inv[i] for i in ids if i in self.inv)
        return bytes(self.dec[c] for c in s).decode("utf-8", "replace")

# ---------------------------------------------------------------- weights io
def load_safetensors(path, dtype=np.float16):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            f.seek(base + a)
            raw = np.frombuffer(f.read(b - a), dtype=np.float32)
            out[name] = raw.reshape(meta["shape"]).astype(dtype)
        return out

# ---------------------------------------------------------------- quantizers
def group_params(W, bits, group, symmetric=False):
    """Per-row groups along input dim. Returns scale, min, qmax.
    Asymmetric: min/max range. Symmetric: zero-centered, levels
    -(2^(b-1)-1)..+(2^(b-1)-1); codes are bell-shaped so entropy
    coding is far cheaper (frontier 4-bit entropy 3.18 symmetric-style
    vs 3.73 measured asymmetric) at a small quality cost per code."""
    out, inn = W.shape
    ng = inn // group
    Wg = W.reshape(out, ng, group)
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        scale = np.maximum(np.abs(Wg).max(2) / qmax, 1e-12)
        return scale, -qmax * scale, 2 * qmax
    mn, mx = Wg.min(2), Wg.max(2)
    qmax = (1 << bits) - 1
    scale = np.maximum((mx - mn) / qmax, 1e-12)
    return scale, mn, qmax

def rtn_quant(W, bits, group, symmetric=False):
    """Returns (dequantized W, codes uint8)."""
    out, inn = W.shape
    ng = inn // group
    scale, mn, qmax = group_params(W, bits, group, symmetric)
    Wg = W.reshape(out, ng, group)
    codes = np.clip(np.round((Wg - mn[:, :, None]) / scale[:, :, None]), 0, qmax)
    dq = (codes * scale[:, :, None] + mn[:, :, None]).reshape(out, inn)
    return dq.astype(np.float32), codes.astype(np.uint8).reshape(out, inn)

def symbol_entropy(codes_list, bits):
    counts = np.zeros(1 << bits, dtype=np.float64)
    total = 0
    for c in codes_list:
        counts += np.bincount(c.ravel(), minlength=1 << bits)
        total += c.size
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum()), total

_ACCEL = "unset"
def _gptq_accel():
    """Optional C GPTQ loop (examples/gptq_accel.c), compiled on first
    use into the temp dir. Returns None (numpy path) if no compiler.
    Identical algorithm; ~10x less CPU than small-K numpy matmuls."""
    global _ACCEL
    if _ACCEL != "unset":
        return _ACCEL
    _ACCEL = None
    try:
        import ctypes, subprocess, tempfile
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "gptq_accel.c")
        lib = os.path.join(tempfile.gettempdir(), "libgptq_accel.so")
        if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
            subprocess.run(["cc", "-O3", "-march=native", "-fopenmp",
                            "-shared", "-fPIC", src, "-o", lib],
                           check=True, capture_output=True, timeout=120)
        fn = ctypes.CDLL(lib).gptq_quantize_c
        fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int, ctypes.c_float,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = None
        _ACCEL = fn
    except Exception:
        _ACCEL = None
    return _ACCEL

def hessian_factor(X, damp_frac=None):
    """Upper Cholesky factor of damped inverse Hessian (GPTQ), float32.
    Shared by tensors with the same calibration input (q/k/v, gate/up).
    Damping MUST scale with Hessian rank deficiency: with 128 calibration
    tokens and inn=576/1536, the textbook 1% damp makes GPTQ explode in
    the Hessian null space (measured held-out layer error 16x RTN;
    PPL 4e10 end-to-end). damp ~ inn/tokens*0.25 (clamped [0.01, 2])
    measured 0.56-0.69x RTN error on synthetic rank-deficient data.
    With >=2048 calibration tokens this returns to ~0.01-0.1."""
    if damp_frac is None:
        damp_frac = min(2.0, max(0.01, X.shape[1] / X.shape[0] * 0.25))
    H = (X.T @ X).astype(np.float32)
    inn = H.shape[0]
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    damp = damp_frac * np.mean(np.diag(H))
    H[np.diag_indices(inn)] += damp
    from scipy.linalg import solve_triangular
    for extra in (0.0, damp * 10, damp * 100):
        try:
            L = np.linalg.cholesky(H + extra * np.eye(inn, dtype=np.float32))
            break
        except np.linalg.LinAlgError:
            continue
    # H^{-1} = L^{-T} L^{-1}; upper GPTQ factor U = L^{-T}
    U = solve_triangular(L, np.eye(inn, dtype=np.float32), lower=True,
                         check_finite=False).T
    return U.astype(np.float32), dead

def gptq_quant(W, X, bits, group, damp_frac=None, symmetric=False, factor=None):
    """GPTQ with static groups. W (out,in) f32, X (tokens,in). -> (Wq, codes)"""
    out, inn = W.shape
    ng = inn // group
    scale, mn, qmax = group_params(W, bits, group, symmetric)
    Hinv, dead = factor if factor is not None else hessian_factor(X, damp_frac)
    accel = _gptq_accel()
    if accel is not None:
        import ctypes
        Wc = np.array(W, dtype=np.float32)
        Wc[:, dead] = 0.0
        Q = np.zeros_like(Wc)
        codes = np.zeros((out, inn), dtype=np.uint8)
        accel(ctypes.c_void_p(Wc.ctypes.data), out, inn,
              ctypes.c_void_p(np.ascontiguousarray(Hinv).ctypes.data),
              ctypes.c_void_p(np.ascontiguousarray(scale).ctypes.data),
              ctypes.c_void_p(np.ascontiguousarray(mn).ctypes.data),
              ng, group, ctypes.c_float(qmax),
              ctypes.c_void_p(codes.ctypes.data),
              ctypes.c_void_p(Q.ctypes.data))
        return Q, codes
    W = W.copy()
    W[:, dead] = 0.0
    Q = np.zeros_like(W)
    codes = np.zeros((out, inn), dtype=np.uint8)
    block = 32  # lazy-update block; exact for any size, BLAS does the rest
    for b0 in range(0, inn, block):
        b1 = min(b0 + block, inn)
        Wb = W[:, b0:b1].copy()
        Err = np.zeros_like(Wb)
        for i in range(b1 - b0):
            col = b0 + i
            g = col // group
            w = Wb[:, i]
            code = np.clip(np.round((w - mn[:, g]) / scale[:, g]), 0, qmax)
            q = code * scale[:, g] + mn[:, g]
            codes[:, col] = code.astype(np.uint8)
            Q[:, col] = q
            err = (w - q) / Hinv[col, col]
            if i + 1 < b1 - b0:
                Wb[:, i + 1:] -= np.outer(err, Hinv[col, i + 1:b1 - b0])
            Err[:, i] = err
        if b1 < inn:
            W[:, b1:] -= Err @ Hinv[b0:b1, b1:]
    return Q.astype(np.float32), codes

def awq_quant(W, X, bits, group, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), symmetric=False):
    """AWQ alpha search. -> (Wq, codes, alpha). Codes are of scaled weights;
    per-column scales s are folded into the preceding norm in deployment
    (here applied explicitly; storage = in fp16 scales per tensor)."""
    act = np.mean(np.abs(X), axis=0) + 1e-8
    # Diagonal-Hessian objective sum_j H_jj ||E[:,j]||^2 (cross terms
    # dropped): O(out*inn) per alpha instead of a full calibration
    # matmul. Alpha ranking is preserved in practice; documented approx.
    hdiag = np.mean(X ** 2, axis=0)
    best = None
    for alpha in alphas:
        s = act ** alpha
        s = s / np.sqrt(s.max() * s.min())  # keep geometric mean ~1
        Ws = W * s[None, :].astype(np.float32)
        dq, codes = rtn_quant(Ws, bits, group, symmetric)
        Wq = dq / s[None, :].astype(np.float32)
        E = W - Wq
        err = float(np.sum(hdiag[None, :] * E * E, dtype=np.float64))
        if best is None or err < best[0]:
            best = (err, Wq, codes, float(alpha))
    return best[1], best[2], best[3]

def whitening_factor(X):
    """L with H = X^T X + damp*I = L L^T, rank-deficiency damped.
    Shared by tensors with the same calibration input."""
    H = (X.T @ X).astype(np.float32)
    inn = H.shape[0]
    H[np.diag_indices(inn)] += (min(2.0, max(0.01, inn / X.shape[0] * 0.25))
                                * np.mean(np.diag(H)) + 1e-12)
    return np.linalg.cholesky(H)

def lora_residual(E, X, rank, factor_bits=0, L=None):
    """Rank-r B A minimizing ||(E - BA) X||_F (closed form, whitened SVD).
    Returns (BA f32, lora_param_count). factor_bits>0 RTN-quantizes factors."""
    if L is None:
        L = whitening_factor(X)
    M = E.astype(np.float64) @ L
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    r = min(rank, len(S))
    B = U[:, :r] * np.sqrt(S[:r])[None, :]
    A_white = np.sqrt(S[:r])[:, None] * Vt[:r]
    from scipy.linalg import solve_triangular
    A = solve_triangular(L.T, A_white.T, lower=False, check_finite=False).T
    if factor_bits:
        B, _ = rtn_quant(B.astype(np.float32), factor_bits, max(1, r))
        A, _ = rtn_quant(A.astype(np.float32), factor_bits, 32)
        B, A = B.astype(np.float32), A.astype(np.float32)
    return (B @ A).astype(np.float32), int(B.size + A.size)

# ---------------------------------------------------------------- model
class Model:
    def __init__(self, cfg):
        self.h = cfg["hidden_size"]; self.inter = cfg["intermediate_size"]
        self.layers = cfg["num_hidden_layers"]; self.heads = cfg["num_attention_heads"]
        self.kv = cfg["num_key_value_heads"]; self.vocab = cfg["vocab_size"]
        self.eps = cfg["rms_norm_eps"]; self.theta = cfg["rope_theta"]
        self.hd = self.h // self.heads

    def rms(self, x, w):
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return x / np.sqrt(ms + self.eps) * w

    def rope(self, x, T):
        # x (T, heads, hd), HF rotate_half convention
        pos = np.arange(T)[:, None]
        freq = 1.0 / self.theta ** (np.arange(0, self.hd, 2) / self.hd)
        ang = pos * freq[None, :]
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x1, x2 = x[:, :, : self.hd // 2], x[:, :, self.hd // 2:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=2)

    def rope_b(self, x):
        # x (B, T, heads, hd), HF rotate_half convention
        T = x.shape[1]
        pos = np.arange(T)[:, None]
        freq = 1.0 / self.theta ** (np.arange(0, self.hd, 2) / self.hd)
        ang = pos * freq[None, :]
        cos = np.cos(ang)[None, :, None, :].astype(np.float32)
        sin = np.sin(ang)[None, :, None, :].astype(np.float32)
        x1, x2 = x[:, :, :, : self.hd // 2], x[:, :, :, self.hd // 2:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=3)

    def attn_out(self, h, W, l, stats=None):
        """h (B,T,H) -> attn (B,T,H). Projections on concatenated rows."""
        p = f"model.layers.{l}."
        B, T, _ = h.shape
        h2 = h.reshape(B * T, self.h)
        q = (h2 @ W[p + "self_attn.q_proj.weight"].T).reshape(B, T, self.heads, self.hd)
        k = (h2 @ W[p + "self_attn.k_proj.weight"].T).reshape(B, T, self.kv, self.hd)
        v = (h2 @ W[p + "self_attn.v_proj.weight"].T).reshape(B, T, self.kv, self.hd)
        q, k = self.rope_b(q), self.rope_b(k)
        rep = self.heads // self.kv
        k = np.repeat(k, rep, axis=2); v = np.repeat(v, rep, axis=2)
        qt = q.transpose(0, 2, 1, 3); kt = k.transpose(0, 2, 3, 1)
        vt = v.transpose(0, 2, 1, 3)
        scores = qt @ kt / math.sqrt(self.hd)
        mask = np.triu(np.full((T, T), -1e30, dtype=np.float32), 1)
        scores = scores + mask
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        scores /= scores.sum(-1, keepdims=True)
        attn = (scores @ vt).transpose(0, 2, 1, 3).reshape(B, T, self.h)
        if stats is not None:
            o = W[p + "self_attn.o_proj.weight"]
            a2 = attn.reshape(B * T, self.h)
            for hd_i in range(self.heads):
                sl = slice(hd_i * self.hd, (hd_i + 1) * self.hd)
                contrib = a2[:, sl] @ o[:, sl].T
                stats.setdefault(f"head{l}", np.zeros(self.heads))[hd_i] += \
                    float(np.mean(np.linalg.norm(contrib, axis=1)))
        return attn

    def mlp_act(self, h2, W, l, stats=None):
        """h2 (B,T,H) -> act (B,T,inter)."""
        p = f"model.layers.{l}."
        B, T, _ = h2.shape
        h2r = h2.reshape(B * T, self.h)
        gate = h2r @ W[p + "mlp.gate_proj.weight"].T
        up = h2r @ W[p + "mlp.up_proj.weight"].T
        act = gate / (1.0 + np.exp(-gate)) * up
        if stats is not None:
            down = W[p + "mlp.down_proj.weight"]
            stats.setdefault(f"mlp{l}", np.zeros(self.inter))[:] += \
                np.mean(np.abs(act), axis=0) * np.linalg.norm(down, axis=0)
        return act.reshape(B, T, self.inter)

    def layer(self, x, W, l, stage_fn=None, stats=None):
        """x (B,T,H). stage_fn(stage, l, Xcat_2d) fires before stage weights
        are used and may mutate W (sequential GPTQ/AWQ/LoRA hook)."""
        p = f"model.layers.{l}."
        B, T, _ = x.shape
        h = self.rms(x, W[p + "input_layernorm.weight"])
        if stage_fn: stage_fn("qkv", l, h.reshape(B * T, self.h))
        attn = self.attn_out(h, W, l, stats)
        if stage_fn: stage_fn("o", l, attn.reshape(B * T, self.h))
        x = x + (attn.reshape(B * T, self.h)
                 @ W[p + "self_attn.o_proj.weight"].T).reshape(B, T, self.h)
        h2 = self.rms(x, W[p + "post_attention_layernorm.weight"])
        if stage_fn: stage_fn("gateup", l, h2.reshape(B * T, self.h))
        act = self.mlp_act(h2, W, l, stats)
        if stage_fn: stage_fn("down", l, act.reshape(B * T, self.inter))
        return x + (act.reshape(B * T, self.inter)
                    @ W[p + "mlp.down_proj.weight"].T).reshape(B, T, self.h)

    def forward(self, ids, W):
        x = W["model.embed_tokens.weight"][np.array(ids)].astype(np.float32)
        x = x[None, :, :]
        for l in range(self.layers):
            x = self.layer(x, W, l)
        h = self.rms(x[0], W["model.norm.weight"])
        return h @ W["model.embed_tokens.weight"].T

    def ppl(self, ids, W):
        logits = self.forward(ids, W).astype(np.float64)
        logits -= logits.max(1, keepdims=True)
        lse = np.log(np.exp(logits).sum(1))
        nll = lse[:-1] - logits[np.arange(len(ids) - 1), ids[1:]]
        return float(np.exp(np.mean(nll))), float(np.mean(nll))

    def generate(self, ids, W, n=20):
        """Greedy decode with KV cache (prompt fed token by token)."""
        ids = list(ids)
        caches = [([], []) for _ in range(self.layers)]
        logits = None
        for pos, tok in enumerate(ids):
            logits = self._step(tok, pos, caches, W)
        for _ in range(n):
            nxt = int(np.argmax(logits))
            ids.append(nxt)
            logits = self._step(nxt, len(ids) - 1, caches, W)
        return ids

    def _step(self, tok, pos, caches, W):
        x = W["model.embed_tokens.weight"][tok].astype(np.float32)
        for l in range(self.layers):
            p = f"model.layers.{l}."
            h = self.rms(x, W[p + "input_layernorm.weight"])
            q = (W[p + "self_attn.q_proj.weight"] @ h).reshape(self.heads, self.hd)
            k = (W[p + "self_attn.k_proj.weight"] @ h).reshape(self.kv, self.hd)
            v = (W[p + "self_attn.v_proj.weight"] @ h).reshape(self.kv, self.hd)
            q = self.rope_b(q[None, None])[0, 0] if pos == 0 else self._rope_pos(q, pos)
            k = self._rope_pos(k, pos)
            kc, vc = caches[l]
            kc.append(k); vc.append(v)
            K = np.repeat(np.stack(kc), self.heads // self.kv, axis=1)  # (T,heads,hd)
            V = np.repeat(np.stack(vc), self.heads // self.kv, axis=1)
            scores = np.einsum("hd,thd->ht", q, K) / math.sqrt(self.hd)
            scores = np.exp(scores - scores.max(1, keepdims=True))
            scores /= scores.sum(1, keepdims=True)
            attn = np.einsum("ht,thd->hd", scores, V).reshape(self.h)
            x = x + W[p + "self_attn.o_proj.weight"] @ attn
            h2 = self.rms(x, W[p + "post_attention_layernorm.weight"])
            gate = W[p + "mlp.gate_proj.weight"] @ h2
            up = W[p + "mlp.up_proj.weight"] @ h2
            act = gate / (1.0 + np.exp(-gate)) * up
            x = x + W[p + "mlp.down_proj.weight"] @ act
        h = self.rms(x, W["model.norm.weight"])
        return W["model.embed_tokens.weight"] @ h

    def _rope_pos(self, x, pos):
        # x (heads, hd) at position pos
        freq = 1.0 / self.theta ** (np.arange(0, self.hd, 2) / self.hd)
        ang = pos * freq
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x1, x2 = x[:, : self.hd // 2], x[:, self.hd // 2:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=1)


def layerwise(model, W, chunks, stage_fn):
    """Propagate calibration chunks layer by layer; stage_fn(stage, l, Xcat)
    sees concatenated stage inputs before those weights are used and may
    mutate W. This is exact sequential (layer-wise) GPTQ/AWQ/LoRA."""
    x = np.stack([W["model.embed_tokens.weight"][np.array(c)].astype(np.float32)
                  for c in chunks])
    for l in range(model.layers):
        x = model.layer(x, W, l, stage_fn=stage_fn)
    return x

STAGE_TENSORS = {
    "qkv": ["self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight"],
    "o": ["self_attn.o_proj.weight"],
    "gateup": ["mlp.gate_proj.weight", "mlp.up_proj.weight"],
    "down": ["mlp.down_proj.weight"],
}

# ---------------------------------------------------------------- configs
CALIB_FALLBACK = """The city council met on Tuesday to discuss the new library.
Farmers in the valley planted wheat and barley as the spring rains arrived.
She opened the letter slowly, reading each line twice before setting it down.
Photosynthesis allows plants to convert sunlight, water, and carbon dioxide
into oxygen and glucose. The train crossed the river on an iron bridge built
in the nineteenth century. To make the sauce, melt butter in a pan, add
garlic, and stir until fragrant. The committee reported that revenue grew
by twelve percent while costs remained flat. Children learn language by
listening to the people around them and imitating what they hear. The old
lighthouse had guided ships safely into the harbor for more than a hundred
years. In economics, supply and demand describe the relationship between
the availability of a product and the desire for it. He practiced the piano
every morning before school, working through scales and simple pieces.
The mountain trail winds through pine forest before reaching the summit.
"""

HELDOUT = ("The history of the steam engine stretches back into the ancient "
    "world, but it was only in the eighteenth century that practical engines "
    "began to power factories, mines, and locomotives across Britain. Engineers "
    "improved boiler design and machining precision, allowing higher pressures "
    "and greater efficiency. By the middle of the nineteenth century, steamships "
    "crossed the Atlantic on regular schedules, and railway networks linked "
    "industrial cities to ports and coalfields. The technology reshaped labor, "
    "trade, and the daily experience of time itself, as standardized schedules "
    "replaced local solar time in town after town.")
HELDOUT2 = ("When the tide goes out along a rocky shore, pools of seawater are "
    "left behind in hollows of the stone. Small crabs shelter under seaweed, "
    "while anemones close their tentacles against the drying air. A careful "
    "observer who returns at dawn can watch the pools refill as waves push "
    "back over the rocks, bringing food and oxygen to the creatures that "
    "waited through the hours of low water. Over many seasons, the constant "
    "motion of the sea wears the cliff face smooth and carves arches and "
    "caves into the headland.")

def calib_chunks(tok, repo_root, n_chunks=2, chunk=64):
    import tempfile
    cache = os.path.join(tempfile.gettempdir(),
                         f"keimkern_calib_{n_chunks}x{chunk}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    texts = []
    for fn in sorted(os.listdir(os.path.join(repo_root, "docs"))):
        if fn.endswith(".md"):
            texts.append(open(os.path.join(repo_root, "docs", fn),
                              errors="ignore").read())
    text = "\n".join(texts)
    # strip markdown/code noise roughly; keep prose lines
    lines = [ln for ln in text.splitlines()
             if len(ln) > 40 and not ln.strip().startswith(("|", "#", "```", "- `"))]
    ids = tok.encode(" ".join(lines))
    # spread chunks across the corpus
    chunks = []
    step = max(chunk, (len(ids) - chunk) // n_chunks)
    for i in range(n_chunks):
        chunks.append(ids[i * step: i * step + chunk])
    json.dump(chunks, open(cache, "w"))
    return chunks

class Accountant:
    """Tracks stored bits per tensor class for effective-bpw reporting."""
    def __init__(self, total_params):
        self.total = total_params
        self.parts = []  # (label, params, bits_per_param)
    def add(self, label, params, bpp):
        self.parts.append((label, int(params), float(bpp)))
    def eff_bpw(self):
        return sum(p * b for _, p, b in self.parts) / self.total
    def library_gb(self, raw_gb_at_3bpw=262.0):
        return raw_gb_at_3bpw * self.eff_bpw() / 3.0

def load_safetensors_memmap(path):
    """Float32 memmap views into a safetensors file (page-cache backed,
    near-zero RSS; quantizers copy what they mutate)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        assert meta["dtype"] == "F32", meta
        a, b = meta["data_offsets"]
        mm = np.memmap(path, dtype=np.float32, mode="r",
                       offset=base + a, shape=tuple(meta["shape"]))
        out[name] = mm
    return out

def fresh(W16):
    # Shallow copy of memmap views; quantizers/pruning replace tensors
    # with owned float32 arrays. Peak RSS stays ~500MB.
    W = dict(W16)
    for k, v in W.items():
        if v.ndim == 1:
            W[k] = np.array(v)
    return W

class CodeCounter:
    """Incremental symbol-entropy accounting (no retained code arrays)."""
    def __init__(self, bits):
        self.bits = bits
        self.counts = np.zeros(1 << bits, dtype=np.float64)
        self.total = 0
    def add(self, codes):
        self.counts += np.bincount(codes.ravel(), minlength=1 << self.bits)
        self.total += codes.size
    def entropy(self):
        p = self.counts[self.counts > 0] / self.total
        return float(-(p * np.log2(p)).sum())

def quantize_embedding(W, bits, group=64, symmetric=False):
    dq, codes = rtn_quant(W["model.embed_tokens.weight"], bits, group, symmetric)
    W["model.embed_tokens.weight"] = dq
    ent, n = symbol_entropy([codes], bits)
    return ent, n

def run_config(name, model, W16, chunks, held_ids, held2_ids, tok, fn):
    t0 = time.time()
    W = fresh(W16)
    acct = Accountant(sum(v.size for v in W16.values()))
    extra = fn(W, acct) or {}
    ppl, _ = model.ppl(held_ids, W)
    ppl2, _ = model.ppl(held2_ids, W)
    gen_ids = model.generate(tok.encode("The capital of France is"), W, 12)
    gen = tok.decode(gen_ids)
    res = {"config": name, "ppl_heldout": round(ppl, 2),
           "ppl_heldout2": round(ppl2, 2),
           "eff_bpw": round(acct.eff_bpw(), 3),
           "library_gb_at_262raw": round(acct.library_gb(), 1),
           "seconds": round(time.time() - t0, 1),
           "generation": gen, **extra}
    print(json.dumps(res), flush=True)
    del W
    return res

def main():
    if sys.argv[1] == "selftest":
        rng = np.random.default_rng(0)
        W = rng.standard_normal((64, 128)).astype(np.float32) * 0.05
        # correlated activations: a few salient channels
        X = rng.standard_normal((512, 128)).astype(np.float32)
        X[:, :8] *= 8.0
        dq, _ = rtn_quant(W, 3, 64)
        rtn_err = np.sum(((W - dq) @ X.T) ** 2)
        gq, _ = gptq_quant(W, X, 3, 64)
        gptq_err = np.sum(((W - gq) @ X.T) ** 2)
        aq, _, alpha = awq_quant(W, X, 3, 64)
        awq_err = np.sum(((W - aq) @ X.T) ** 2)
        ba, npar = lora_residual(W - gq, X, 8, factor_bits=4)
        lora_err = np.sum(((W - gq - ba) @ X.T) ** 2)
        print(json.dumps({"rtn_err": float(rtn_err), "gptq_err": float(gptq_err),
                          "awq_err": float(awq_err), "awq_alpha": alpha,
                          "gptq_lora8_err": float(lora_err), "lora_params": npar}))
        assert gptq_err < rtn_err and awq_err < rtn_err and lora_err < gptq_err
        print("selftest OK")
        return

    weights_path, teacher_dir, out_path = sys.argv[2], sys.argv[3], sys.argv[4]
    seed3_path = None
    only = None
    args = sys.argv[5:]
    for i, a in enumerate(args):
        if a == "--seed3": seed3_path = args[i + 1]
        if a == "--only": only = set(args[i + 1].split(","))
    cfg = json.load(open(os.path.join(teacher_dir, "config.json")))
    model = Model(cfg)
    tok = BPE(os.path.join(teacher_dir, "tokenizer.json"))
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chunks = calib_chunks(tok, repo_root)
    held_ids, held2_ids = tok.encode(HELDOUT)[:80], tok.encode(HELDOUT2)[:64]
    print(f"calib {len(chunks)}x{len(chunks[0])} heldout {len(held_ids)}/{len(held2_ids)}",
          flush=True)
    W16 = load_safetensors_memmap(weights_path)
    total = sum(v.size for v in W16.values())
    emb_n = W16["model.embed_tokens.weight"].size
    lin_n = total - emb_n - sum(v.size for v in W16.values() if v.ndim == 1)
    norm_n = total - emb_n - lin_n
    print(f"params {total} emb {emb_n} linear {lin_n} norm {norm_n}", flush=True)
    results = []

    def want(name):
        return only is None or name in only

    # --- baselines
    if want("orig"):
        results.append(run_config("orig_6bpw_recon", model, W16, chunks,
            held_ids, held2_ids, tok,
            lambda W, a: a.add("all", total, 6.0)))
    for bits in (3, 4):
        if want(f"rtn{bits}"):
            def fn(W, a, bits=bits):
                counter = CodeCounter(bits)
                for k in list(W):
                    if W[k].ndim == 2:
                        W[k], c = rtn_quant(W[k].astype(np.float32), bits, 64)
                        counter.add(c)
                ent, n = counter.entropy(), counter.total
                a.add("coded", n, ent + 0.07); a.add("norm", norm_n, 16.0)
                return {"symbol_entropy": round(ent, 3)}
            results.append(run_config(f"rtn{bits}_g64_all", model, W16, chunks,
                held_ids, held2_ids, tok, fn))

    # --- GPTQ / AWQ layer-wise
    def make_calib(bits, method, emb_bits, group=64, lora_rank=0,
                   lora_bits=4, prune_mlp=0.0, prune_heads=0, symmetric=False):
        def fn(W, a):
            counter = CodeCounter(bits)
            alphas = []
            lora_params = 0
            # optional pruning stats pass on original weights first
            masks = {}
            if prune_mlp or prune_heads:
                stats = {}
                xs = np.stack([W["model.embed_tokens.weight"][np.array(c)]
                               .astype(np.float32) for c in chunks])
                for l in range(model.layers):
                    xs = model.layer(xs, W, l, stats=stats)
                for l in range(model.layers):
                    if prune_mlp:
                        score = stats[f"mlp{l}"]
                        keep = int(round(model.inter * (1 - prune_mlp)))
                        idx = np.argsort(score)[::-1][:keep]
                        mask = np.zeros(model.inter, dtype=bool); mask[idx] = True
                        masks[f"mlp{l}"] = mask
                    if prune_heads:
                        score = stats[f"head{l}"]
                        keep = model.heads - prune_heads
                        idx = np.argsort(score)[::-1][:keep]
                        mask = np.zeros(model.heads, dtype=bool); mask[idx] = True
                        masks[f"head{l}"] = mask
            pruned_params = 0
            def apply_prune(l):
                nonlocal pruned_params
                p = f"model.layers.{l}."
                for t in ("mlp.gate_proj.weight", "mlp.up_proj.weight",
                          "mlp.down_proj.weight", "self_attn.q_proj.weight",
                          "self_attn.o_proj.weight", "self_attn.k_proj.weight",
                          "self_attn.v_proj.weight"):
                    W[p + t] = W[p + t].astype(np.float32)
                if f"mlp{l}" in masks:
                    m = masks[f"mlp{l}"]
                    for t in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
                        W[p + t][~m] = 0.0
                    W[p + "mlp.down_proj.weight"][:, ~m] = 0.0
                    pruned_params += int((~m).sum()) * (2 * model.h + model.h)
                if f"head{l}" in masks:
                    m = masks[f"head{l}"]
                    rows = np.repeat(m, model.hd)
                    W[p + "self_attn.q_proj.weight"][~rows] = 0.0
                    W[p + "self_attn.o_proj.weight"][:, ~rows] = 0.0
                    kv_rows = np.repeat(
                        np.array([m[i * model.heads // model.kv]
                                  for i in range(model.kv)]), model.hd)
                    # only zero kv head if all its query heads pruned
                    for kv_i in range(model.kv):
                        grp = m[kv_i * (model.heads // model.kv):
                                (kv_i + 1) * (model.heads // model.kv)]
                        if not grp.any():
                            sl = slice(kv_i * model.hd, (kv_i + 1) * model.hd)
                            W[p + "self_attn.k_proj.weight"][sl] = 0.0
                            W[p + "self_attn.v_proj.weight"][sl] = 0.0
                            pruned_params += 2 * model.hd * model.h
                    pruned_params += int((~m).sum()) * model.hd * model.h * 2
            for l in range(model.layers):
                apply_prune(l)
            def keep_mask(l, suffix, shape):
                if not masks:
                    return None
                m = np.ones(shape, dtype=bool)
                if f"mlp{l}" in masks:
                    mm = masks[f"mlp{l}"]
                    if suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
                        m[~mm] = False
                    elif suffix == "mlp.down_proj.weight":
                        m[:, ~mm] = False
                if f"head{l}" in masks:
                    rows = np.repeat(masks[f"head{l}"], model.hd)
                    if suffix == "self_attn.q_proj.weight":
                        m[~rows] = False
                    elif suffix == "self_attn.o_proj.weight":
                        m[:, ~rows] = False
                return m
            def stage_fn(stage, l, Xcat):
                nonlocal lora_params
                p = f"model.layers.{l}."
                factor = hessian_factor(Xcat) if method == "gptq" else None
                lora_L = whitening_factor(Xcat) if lora_rank else None
                for suffix in STAGE_TENSORS[stage]:
                    name = p + suffix
                    src = W[name].astype(np.float32)
                    if method == "gptq":
                        W[name], codes = gptq_quant(src, Xcat, bits, group,
                                                    symmetric=symmetric, factor=factor)
                    elif method == "awq":
                        W[name], codes, alpha = awq_quant(src, Xcat, bits, group, symmetric=symmetric)
                        alphas.append(alpha)
                    else:  # rtn within layerwise (prune-only path)
                        W[name], codes = rtn_quant(src, bits, group, symmetric)
                    keep = keep_mask(l, suffix, codes.shape)
                    counter.add(codes[keep] if keep is not None else codes)
                    if lora_rank:
                        E = W16[name].astype(np.float32) - W[name]
                        ba, npar = lora_residual(E, Xcat, lora_rank, lora_bits, L=lora_L)
                        W[name] = W[name] + ba
                        lora_params += npar
            layerwise(model, W, chunks, stage_fn)
            ent, n = counter.entropy(), counter.total
            # pruned params are not stored: subtract their share of coded bits
            a.add("linear_coded", n - pruned_params, ent + 0.07)
            if lora_params:
                a.add("lora", lora_params, float(lora_bits) + 0.25)
            if method == "awq":
                a.add("awq_scales", 30 * (6 * 576 + 1536), 16.0)
            e_ent, e_n = quantize_embedding(W, emb_bits, symmetric=symmetric)
            a.add("emb", e_n, e_ent + 0.07)
            a.add("norm", norm_n, 16.0)
            return {"symbol_entropy": round(ent, 3), "emb_entropy": round(e_ent, 3),
                    "lora_params": lora_params, "pruned_params": pruned_params,
                    "awq_alpha_mean": round(float(np.mean(alphas)), 3) if alphas else None}
        return fn

    specs = [
        ("gptq3_emb3", make_calib(3, "gptq", 3)),
        ("gptq3_emb4", make_calib(3, "gptq", 4)),
        ("awq3_emb4", make_calib(3, "awq", 4)),
        ("gptq4_emb4", make_calib(4, "gptq", 4)),
        ("awq4_emb4", make_calib(4, "awq", 4)),
        ("gptq3_emb4_lora8", make_calib(3, "gptq", 4, lora_rank=8)),
        ("gptq3_emb4_lora16", make_calib(3, "gptq", 4, lora_rank=16)),
        ("prune_mlp20_gptq3_emb4", make_calib(3, "gptq", 4, prune_mlp=0.20)),
        ("prune_mlp30_gptq4_emb4", make_calib(4, "gptq", 4, prune_mlp=0.30)),
        ("prune_mlp20_head2_gptq3_emb4",
         make_calib(3, "gptq", 4, prune_mlp=0.20, prune_heads=2)),
        ("prune_mlp20_rtn4_emb4", make_calib(4, "rtn", 4, prune_mlp=0.20)),
        ("gptq3s_emb4s", make_calib(3, "gptq", 4, symmetric=True)),
        ("awq3s_emb4s", make_calib(3, "awq", 4, symmetric=True)),
        ("gptq3s_emb4s_lora16", make_calib(3, "gptq", 4, lora_rank=16, symmetric=True)),
        ("prune_mlp20_gptq3s_emb4s", make_calib(3, "gptq", 4, prune_mlp=0.20, symmetric=True)),
        ("gptq4s_emb4s", make_calib(4, "gptq", 4, symmetric=True)),
        ("awq3s_emb4s_lora16", make_calib(3, "awq", 4, lora_rank=16, symmetric=True)),
        ("awq4s_emb4s", make_calib(4, "awq", 4, symmetric=True)),
        ("prune_mlp20_awq4s_emb4s", make_calib(4, "awq", 4, prune_mlp=0.20, symmetric=True)),
        ("prune_mlp30_awq4s_emb4s", make_calib(4, "awq", 4, prune_mlp=0.30, symmetric=True)),
    ]
    for name, fn in specs:
        if want(name):
            results.append(run_config(name, model, W16, chunks,
                                      held_ids, held2_ids, tok, fn))

    # --- seed3 reconstruction + recovery LoRA (no re-quantization)
    if seed3_path and (want("seed3") or want("seed3_recon")
                       or any(want(f"seed3_lora{r}") for r in (8, 16, 32))):
        S16 = load_safetensors_memmap(seed3_path)
        for rank in (0, 8, 16, 32):
            name = f"seed3_lora{rank}" if rank else "seed3_recon"
            if not want(name) and not want("seed3"):
                continue
            def fn(W, a, rank=rank):
                # W currently fresh orig; replace with seed3 recon
                for k in W:
                    W[k] = S16[k]

                lora_params = 0
                if rank:
                    def stage_fn(stage, l, Xcat):
                        nonlocal lora_params
                        lora_L = whitening_factor(Xcat)
                        p = f"model.layers.{l}."
                        for suffix in STAGE_TENSORS[stage]:
                            nm = p + suffix
                            E = W16[nm].astype(np.float32) - W[nm]
                            ba, npar = lora_residual(E, Xcat, rank, 4, L=lora_L)
                            W[nm] = W[nm].astype(np.float32) + ba
                            lora_params += npar
                    layerwise(model, W, chunks, stage_fn)
                a.add("seed3", total - norm_n, 3.0 * 0.91)  # v3 entropy factor
                a.add("norm", norm_n, 16.0)
                if lora_params:
                    a.add("lora", lora_params, 4.25)
                return {"lora_params": lora_params}
            results.append(run_config(name, model, W16, chunks,
                                      held_ids, held2_ids, tok, fn))

    json.dump({"model": "SmolLM2-135M (6bpw recon source)",
               "calib": f"{len(chunks)}x{len(chunks[0])} repo-docs tokens",
               "results": results}, open(out_path, "w"), indent=1)
    print("wrote", out_path)

if __name__ == "__main__":
    main()
