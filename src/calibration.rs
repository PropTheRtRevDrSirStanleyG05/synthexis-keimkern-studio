//! Calibration seedify path: GPTQ / AWQ / recovery-LoRA / structured pruning.
//!
//! Measured motivation (SmolLM2-135M, docs/calibration-recovery-pruning.md):
//! scalar RTN 3-bit is generation-garbage (PPL 622 vs 22 orig) and the
//! seed-basis 3 bpw tier is archive-only, so the library cannot shrink
//! below ~3 effective bpw at usable quality without using activation
//! information. This module implements the three calibration levers:
//!
//! 1. **GPTQ** ([`gptq_quantize`]): Hessian `H = X^T X` from calibration
//!    activations, Cholesky error feedback, static asymmetric groups.
//! 2. **AWQ** ([`awq_quantize`]): per-input-channel scales
//!    `s_j = mean|x_j|^alpha`, alpha grid-searched against the layer-output
//!    error `||(W - Q(W diag(s)) diag(1/s)) X||_F`.
//! 3. **Recovery LoRA** ([`lora_residual`]): closed-form activation-aware
//!    low-rank residual `B A` minimizing `||(E - B A) X||_F` for
//!    `E = W_orig - W_quant` (whitened SVD). This is the exact optimum of
//!    the layer-output distillation objective; LM-loss fine-tuning of the
//!    same factors (quantization-aware recovery) starts from here.
//! 4. **Structured pruning** ([`mlp_neuron_scores`], [`top_k_mask`]):
//!    whole MLP neurons / attention heads removed by calibration
//!    importance, then the remainder seedified at >= 3 bpw nominal —
//!    fewer params is the only shrink that respects the 3 bpw floor
//!    without relying on entropy coding below it.
//!
//! ## Format hooks (no seed geometry change)
//!
//! Nothing here changes the `.keimseed` block/basis geometry (that is the
//! G128 stream). Calibration output is stored as a sidecar next to the
//! seed file, one record per tensor:
//!
//! ```text
//! { "tensor": name, "method": "gptq"|"awq"|"rtn"|"seed",
//!   "bits": 3, "group": 64,
//!   "awq_alpha": f32?,            // scales folded into preceding norm
//!   "lora": { "rank": r, "factor_bits": 4 }?,   // B (out x r), A (r x in)
//!   "prune_mask": [kept indices]? // structured units kept, in order
//! }
//! ```
//!
//! Reconstruction order: dequantize/seed-reconstruct -> add `B A` ->
//! expand pruned units with zeros (or run the pruned architecture).
//! AWQ scales fold into the preceding RMSNorm gain (and the matching
//! rows of the previous linear for `down_proj`/`o_proj`), so they cost
//! no per-tensor storage in a fused runtime; [`awq_scale_params`] counts
//! them anyway for honest accounting.
//!
//! Standalone (no crate deps): `rustc --test src/calibration.rs`.
//! Wiring into lib.rs/CLI is deferred while parallel rounds edit those
//! files, same as `seedify_frontier.rs`. The measured harness is
//! `examples/calibration_seedify.py` (numpy; mirrors these algorithms).

// ------------------------------------------------------------ group quant
/// Per-row group parameters along the input dim.
/// Returns (scale, min) each of length `out * (inn / group)`.
/// Asymmetric: min/max range, codes near-uniform (entropy-expensive).
/// Symmetric: zero-centered levels `-(2^(b-1)-1)..=+(2^(b-1)-1)`,
/// bell-shaped codes; measured 4-bit symbol entropy 3.18 symmetric-style
/// vs 3.73 asymmetric (docs/calibration-recovery-pruning.md), so
/// symmetric wins on effective bpw after entropy coding.
pub fn group_params(
    w: &[f32],
    out: usize,
    inn: usize,
    bits: u32,
    group: usize,
    symmetric: bool,
) -> (Vec<f32>, Vec<f32>) {
    let ng = inn / group;
    let mut scale = vec![0.0f32; out * ng];
    let mut mn = vec![0.0f32; out * ng];
    for r in 0..out {
        for g in 0..ng {
            let seg = &w[r * inn + g * group..r * inn + (g + 1) * group];
            if symmetric {
                let q = ((1u32 << (bits - 1)) - 1) as f32;
                let mx = seg.iter().cloned().fold(0.0f32, |a, v| a.max(v.abs()));
                scale[r * ng + g] = (mx / q).max(1e-12);
                mn[r * ng + g] = -q * scale[r * ng + g];
            } else {
                let qmax = ((1u32 << bits) - 1) as f32;
                let lo = seg.iter().cloned().fold(f32::INFINITY, f32::min);
                let hi = seg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                mn[r * ng + g] = lo;
                scale[r * ng + g] = ((hi - lo) / qmax).max(1e-12);
            }
        }
    }
    (scale, mn)
}

/// Highest code value for the scheme (codes are 0..=code_max).
pub fn code_max(bits: u32, symmetric: bool) -> f32 {
    if symmetric {
        ((1u32 << bits) - 2) as f32
    } else {
        ((1u32 << bits) - 1) as f32
    }
}

fn quant_code(v: f32, scale: f32, mn: f32, qmax: f32) -> (u8, f32) {
    let c = ((v - mn) / scale).round().clamp(0.0, qmax);
    (c as u8, c * scale + mn)
}

/// Round-to-nearest group quantization. Returns (dequantized, codes).
pub fn rtn_quantize(
    w: &[f32],
    out: usize,
    inn: usize,
    bits: u32,
    group: usize,
    symmetric: bool,
) -> (Vec<f32>, Vec<u8>) {
    let ng = inn / group;
    let qmax = code_max(bits, symmetric);
    let (scale, mn) = group_params(w, out, inn, bits, group, symmetric);
    let mut dq = vec![0.0f32; out * inn];
    let mut codes = vec![0u8; out * inn];
    for r in 0..out {
        for c in 0..inn {
            let g = c / group;
            let (code, v) = quant_code(w[r * inn + c], scale[r * ng + g], mn[r * ng + g], qmax);
            codes[r * inn + c] = code;
            dq[r * inn + c] = v;
        }
    }
    (dq, codes)
}

/// Order-0 symbol entropy in bits (the entropy-coding floor for codes).
pub fn symbol_entropy(codes: &[u8], bits: u32) -> f64 {
    let mut counts = vec![0u64; 1usize << bits];
    for &c in codes {
        counts[c as usize] += 1;
    }
    let n = codes.len() as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / n;
            -p * p.log2()
        })
        .sum()
}

// ------------------------------------------------------------ linear algebra
/// H = X^T X for X (tokens x inn), row-major. f64 accumulation.
pub fn hessian(x: &[f32], tokens: usize, inn: usize) -> Vec<f64> {
    let mut h = vec![0.0f64; inn * inn];
    for t in 0..tokens {
        let row = &x[t * inn..(t + 1) * inn];
        for i in 0..inn {
            let xi = row[i] as f64;
            if xi == 0.0 {
                continue;
            }
            for j in i..inn {
                h[i * inn + j] += xi * row[j] as f64;
            }
        }
    }
    for i in 0..inn {
        for j in 0..i {
            h[i * inn + j] = h[j * inn + i];
        }
    }
    h
}

/// Lower Cholesky factor L with A = L L^T. None if not positive definite.
pub fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Matrix inverse via Gauss-Jordan with partial pivoting (small n only:
/// Hessian dims are hidden sizes, <= a few thousand; O(n^3) f64).
fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv: Vec<f64> = (0..n * n)
        .map(|i| if i % (n + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    for col in 0..n {
        let piv = (col..n).max_by(|&r1, &r2| {
            m[r1 * n + col]
                .abs()
                .partial_cmp(&m[r2 * n + col].abs())
                .unwrap()
        })?;
        if m[piv * n + col].abs() < 1e-300 {
            return None;
        }
        if piv != col {
            for c in 0..n {
                m.swap(col * n + c, piv * n + c);
                inv.swap(col * n + c, piv * n + c);
            }
        }
        let d = m[col * n + col];
        for c in 0..n {
            m[col * n + c] /= d;
            inv[col * n + c] /= d;
        }
        for r in 0..n {
            if r != col {
                let f = m[r * n + col];
                if f != 0.0 {
                    for c in 0..n {
                        m[r * n + c] -= f * m[col * n + c];
                        inv[r * n + c] -= f * inv[col * n + c];
                    }
                }
            }
        }
    }
    Some(inv)
}

// ------------------------------------------------------------ GPTQ
/// GPTQ quantization of W (out x inn) given calibration inputs X
/// (tokens x inn). Static groups, rank-deficiency-aware damping
/// (see below), lazy block updates. Returns (dequantized, codes).
pub fn gptq_quantize(
    w: &[f32],
    out: usize,
    inn: usize,
    x: &[f32],
    tokens: usize,
    bits: u32,
    group: usize,
    symmetric: bool,
) -> (Vec<f32>, Vec<u8>) {
    let ng = inn / group;
    let qmax = code_max(bits, symmetric);
    let (scale, mn) = group_params(w, out, inn, bits, group, symmetric);
    let mut h = hessian(x, tokens, inn);
    for i in 0..inn {
        if h[i * inn + i] == 0.0 {
            h[i * inn + i] = 1.0;
        }
    }
    // Damping must scale with Hessian rank deficiency: textbook 1% damp
    // explodes in the null space when tokens < inn (measured 16x RTN
    // held-out layer error at 128 tokens / inn 576; see doc).
    let damp_frac = (inn as f64 / tokens as f64 * 0.25).clamp(0.01, 2.0);
    let damp = damp_frac * (0..inn).map(|i| h[i * inn + i]).sum::<f64>() / inn as f64;
    for i in 0..inn {
        h[i * inn + i] += damp;
    }
    // Upper Cholesky factor of H^{-1}: Hinv = U^T U with U upper.
    let hinv = invert(&h, inn).expect("damped Hessian invertible");
    let l = cholesky(&hinv, inn).expect("Hinv positive definite");
    // U = L^T
    let u = |i: usize, j: usize| l[j * inn + i];

    let mut w64: Vec<f64> = w.iter().map(|&v| v as f64).collect();
    let mut q = vec![0.0f32; out * inn];
    let mut codes = vec![0u8; out * inn];
    let block = 128usize;
    let mut b0 = 0;
    while b0 < inn {
        let b1 = (b0 + block).min(inn);
        let mut err = vec![0.0f64; out * (b1 - b0)];
        for i in b0..b1 {
            let g = i / group;
            for r in 0..out {
                let (code, qv) = quant_code(
                    w64[r * inn + i] as f32,
                    scale[r * ng + g],
                    mn[r * ng + g],
                    qmax,
                );
                codes[r * inn + i] = code;
                q[r * inn + i] = qv;
                err[r * (b1 - b0) + (i - b0)] = (w64[r * inn + i] - qv as f64) / u(i, i);
            }
            for j in i + 1..b1 {
                let f = u(i, j);
                if f != 0.0 {
                    for r in 0..out {
                        w64[r * inn + j] -= err[r * (b1 - b0) + (i - b0)] * f;
                    }
                }
            }
        }
        if b1 < inn {
            for j in b1..inn {
                for r in 0..out {
                    let mut s = 0.0f64;
                    for i in b0..b1 {
                        s += err[r * (b1 - b0) + (i - b0)] * u(i, j);
                    }
                    w64[r * inn + j] -= s;
                }
            }
        }
        b0 = b1;
    }
    (q, codes)
}

// ------------------------------------------------------------ AWQ
/// AWQ: grid-search alpha in [0, 1] step 0.1 minimizing layer-output
/// error. Returns (dequantized W, codes of scaled weights, alpha,
/// per-input-channel scales s). Deployment folds s into the preceding
/// norm; here Wq already includes the 1/s division.
pub fn awq_quantize(
    w: &[f32],
    out: usize,
    inn: usize,
    x: &[f32],
    tokens: usize,
    bits: u32,
    group: usize,
    symmetric: bool,
) -> (Vec<f32>, Vec<u8>, f32, Vec<f32>) {
    let mut act = vec![0.0f64; inn];
    for t in 0..tokens {
        for j in 0..inn {
            act[j] += (x[t * inn + j] as f64).abs();
        }
    }
    for a in &mut act {
        *a = *a / tokens as f64 + 1e-8;
    }
    // Subsample calibration rows for the objective.
    let step = (tokens / 512).max(1);
    let rows: Vec<usize> = (0..tokens).step_by(step).take(512).collect();
    let wx: Vec<f64> = (0..out)
        .flat_map(|r| {
            rows.iter().map(move |&t| {
                (0..inn)
                    .map(|j| w[r * inn + j] as f64 * x[t * inn + j] as f64)
                    .sum::<f64>()
            })
        })
        .collect();
    let mut best: Option<(f64, Vec<f32>, Vec<u8>, f32, Vec<f32>)> = None;
    for ai in 0..=10 {
        let alpha = ai as f64 / 10.0;
        let mut s: Vec<f64> = act.iter().map(|a| a.powf(alpha)).collect();
        let norm = (s.iter().cloned().fold(f64::MIN, f64::max)
            * s.iter().cloned().fold(f64::MAX, f64::min))
        .sqrt();
        for v in &mut s {
            *v /= norm;
        }
        let ws: Vec<f32> = (0..out * inn)
            .map(|i| (w[i] as f64 * s[i % inn]) as f32)
            .collect();
        let (dq, codes) = rtn_quantize(&ws, out, inn, bits, group, symmetric);
        let wq: Vec<f32> = (0..out * inn)
            .map(|i| (dq[i] as f64 / s[i % inn]) as f32)
            .collect();
        let mut err = 0.0f64;
        for r in 0..out {
            for (ci, &t) in rows.iter().enumerate() {
                let pred: f64 = (0..inn)
                    .map(|j| wq[r * inn + j] as f64 * x[t * inn + j] as f64)
                    .sum();
                let d = pred - wx[r * rows.len() + ci];
                err += d * d;
            }
        }
        if best.as_ref().map_or(true, |(be, ..)| err < *be) {
            best = Some((
                err,
                wq,
                codes,
                alpha as f32,
                s.iter().map(|&v| v as f32).collect(),
            ));
        }
    }
    let (_, wq, codes, alpha, s) = best.unwrap();
    (wq, codes, alpha, s)
}

/// Stored AWQ scale params if not folded (one fp16 per input channel).
pub fn awq_scale_params(inn: usize) -> usize {
    inn
}

// ------------------------------------------------------------ recovery LoRA
/// Top-r SVD by power iteration with deflation on M (rows x cols) f64.
/// Returns (U rows x r, singular values, V cols x r), column-major factors
/// stored row-major as [row][comp].
fn top_r_svd(m: &[f64], rows: usize, cols: usize, r: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut resid = m.to_vec();
    let mut u = vec![0.0f64; rows * r];
    let mut v = vec![0.0f64; cols * r];
    let mut sv = vec![0.0f64; r];
    for comp in 0..r {
        // Deterministic init: largest-norm column of resid.
        let mut best_col = 0;
        let mut best_norm = -1.0f64;
        for c in 0..cols {
            let n: f64 = (0..rows).map(|i| resid[i * cols + c].powi(2)).sum();
            if n > best_norm {
                best_norm = n;
                best_col = c;
            }
        }
        let mut vc: Vec<f64> = (0..cols)
            .map(|c| if c == best_col { 1.0 } else { 0.0 })
            .collect();
        let mut uc = vec![0.0f64; rows];
        for _ in 0..200 {
            for i in 0..rows {
                uc[i] = (0..cols).map(|c| resid[i * cols + c] * vc[c]).sum();
            }
            let un = uc.iter().map(|a| a * a).sum::<f64>().sqrt();
            if un == 0.0 {
                break;
            }
            for a in &mut uc {
                *a /= un;
            }
            let mut nv = vec![0.0f64; cols];
            for c in 0..cols {
                nv[c] = (0..rows).map(|i| resid[i * cols + c] * uc[i]).sum();
            }
            let vn = nv.iter().map(|a| a * a).sum::<f64>().sqrt();
            if vn == 0.0 {
                break;
            }
            for a in &mut nv {
                *a /= vn;
            }
            let delta: f64 = nv.iter().zip(&vc).map(|(a, b)| (a - b).abs()).sum();
            vc = nv;
            if delta < 1e-12 {
                break;
            }
        }
        let sigma: f64 = (0..rows)
            .map(|i| uc[i] * (0..cols).map(|c| resid[i * cols + c] * vc[c]).sum::<f64>())
            .sum();
        sv[comp] = sigma;
        for i in 0..rows {
            u[i * r + comp] = uc[i];
        }
        for c in 0..cols {
            v[c * r + comp] = vc[c];
        }
        for i in 0..rows {
            for c in 0..cols {
                resid[i * cols + c] -= sigma * uc[i] * vc[c];
            }
        }
    }
    (u, sv, v)
}

/// Closed-form activation-aware low-rank residual: rank-r `B A` minimizing
/// `||(E - B A) X||_F`, E = W_orig - W_quant (out x inn), X (tokens x inn).
/// With H = X^T X = L L^T, SVD(E L) = U S V^T gives B = U_r sqrt(S_r),
/// A = sqrt(S_r) V_r^T L^{-1}. If `factor_bits > 0`, B and A are
/// RTN-quantized to that width before forming the product (storage
/// honesty). Returns (B A flattened out x inn, stored param count).
pub fn lora_residual(
    e: &[f32],
    out: usize,
    inn: usize,
    x: &[f32],
    tokens: usize,
    rank: usize,
    factor_bits: u32,
) -> (Vec<f32>, usize) {
    let mut h = hessian(x, tokens, inn);
    let damp_frac = (inn as f64 / tokens as f64 * 0.25).clamp(0.01, 2.0);
    let damp = damp_frac * (0..inn).map(|i| h[i * inn + i]).sum::<f64>() / inn as f64;
    for i in 0..inn {
        h[i * inn + i] += damp + 1e-12;
    }
    let l = cholesky(&h, inn).expect("damped Hessian PD");
    // M = E L  (out x inn)
    let mut m = vec![0.0f64; out * inn];
    for i in 0..out {
        for c in 0..inn {
            m[i * inn + c] = (0..inn)
                .map(|j| e[i * inn + j] as f64 * l[j * inn + c])
                .sum();
        }
    }
    let r = rank.min(out).min(inn);
    let (u, sv, v) = top_r_svd(&m, out, inn, r);
    // B (out x r), A_white (r x inn) = sqrt(S) V^T
    let mut b = vec![0.0f64; out * r];
    for i in 0..out {
        for c in 0..r {
            b[i * r + c] = u[i * r + c] * sv[c].max(0.0).sqrt();
        }
    }
    let mut a_white_t = vec![0.0f64; inn * r]; // (inn x r), columns = V_c sqrt(s_c)
    for c in 0..inn {
        for comp in 0..r {
            a_white_t[c * r + comp] = v[c * r + comp] * sv[comp].max(0.0).sqrt();
        }
    }
    // A^T = L^{-T} A_white^T  <=>  L^T A^T = A_white^T (back-substitution).
    let mut at = a_white_t.clone();
    for i in (0..inn).rev() {
        for j in i + 1..inn {
            let f = l[j * inn + i]; // L^T[i][j]
            if f != 0.0 {
                for c in 0..r {
                    at[i * r + c] -= f * at[j * r + c];
                }
            }
        }
        let d = l[i * inn + i];
        for c in 0..r {
            at[i * r + c] /= d;
        }
    }
    // A (r x inn) = at^T
    let mut a = vec![0.0f64; r * inn];
    for i in 0..inn {
        for c in 0..r {
            a[c * inn + i] = at[i * r + c];
        }
    }
    if factor_bits > 0 {
        let bf: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let (bq, _) = rtn_quantize(&bf, out, r, factor_bits, r.max(1), false);
        b = bq.iter().map(|&v| v as f64).collect();
        let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let (aq, _) = rtn_quantize(&af, r, inn, factor_bits, 32.min(inn), false);
        a = aq.iter().map(|&v| v as f64).collect();
    }
    let mut ba = vec![0.0f32; out * inn];
    for i in 0..out {
        for j in 0..inn {
            ba[i * inn + j] = (0..r).map(|c| b[i * r + c] * a[c * inn + j]).sum::<f64>() as f32;
        }
    }
    (ba, out * r + r * inn)
}

/// Stored params for a rank-r residual on an (out x inn) linear.
pub fn lora_params(out: usize, inn: usize, rank: usize) -> usize {
    rank * (out + inn)
}

// ------------------------------------------------------------ pruning
/// MLP neuron importance: mean|act_j| * ||down[:, j]|| over calibration
/// tokens. act (tokens x inter), down (hidden x inter).
pub fn mlp_neuron_scores(
    act: &[f32],
    tokens: usize,
    inter: usize,
    down: &[f32],
    hidden: usize,
) -> Vec<f64> {
    (0..inter)
        .map(|j| {
            let mean_act: f64 = (0..tokens)
                .map(|t| (act[t * inter + j] as f64).abs())
                .sum::<f64>()
                / tokens as f64;
            let col_norm: f64 = (0..hidden)
                .map(|i| (down[i * inter + j] as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            mean_act * col_norm
        })
        .collect()
}

/// Boolean keep-mask for the top-`keep` scores (ties: lower index wins).
pub fn top_k_mask(scores: &[f64], keep: usize) -> Vec<bool> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
    let mut mask = vec![false; scores.len()];
    for &i in idx.iter().take(keep.min(scores.len())) {
        mask[i] = true;
    }
    mask
}

/// Params removed by pruning `pruned` MLP neurons (gate row + up row +
/// down column, each of length `hidden`).
pub fn mlp_pruned_params(pruned: usize, hidden: usize) -> usize {
    pruned * 3 * hidden
}

/// Params removed by pruning one attention head (q rows + o columns;
/// k/v only when the whole KV group goes).
pub fn head_pruned_params(head_dim: usize, hidden: usize) -> usize {
    2 * head_dim * hidden
}

// ------------------------------------------------------------ accounting
/// Effective bits per ORIGINAL weight for a stored-parts list
/// (params, bits per stored param). Pruned params simply do not appear.
pub fn effective_bpw(parts: &[(usize, f64)], total_params: usize) -> f64 {
    parts.iter().map(|(p, b)| *p as f64 * b).sum::<f64>() / total_params as f64
}

/// Library GB projection: linear in effective bpw from the raw plan
/// (`raw_gb_at_3bpw` = 262 GB for the current strict-8GB library plan).
pub fn library_gb(eff_bpw: f64, raw_gb_at_3bpw: f64) -> f64 {
    raw_gb_at_3bpw * eff_bpw / 3.0
}

#[cfg(test)]
mod tests {
    use super::*;

    // Deterministic pseudo-random in [-1, 1).
    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }

    fn fixture() -> (Vec<f32>, Vec<f32>, usize, usize, usize) {
        // W 64x128, X 512x128 with 8 salient (8x) input channels.
        let (out, inn, tokens) = (64, 128, 512);
        let mut s = 0x1234_5678u64;
        let w: Vec<f32> = (0..out * inn).map(|_| rng(&mut s) * 0.05).collect();
        let mut x: Vec<f32> = (0..tokens * inn).map(|_| rng(&mut s)).collect();
        for t in 0..tokens {
            for j in 0..8 {
                x[t * inn + j] *= 8.0;
            }
        }
        (w, x, out, inn, tokens)
    }

    fn layer_err(w: &[f32], wq: &[f32], x: &[f32], out: usize, inn: usize, tokens: usize) -> f64 {
        let mut err = 0.0f64;
        for r in 0..out {
            for t in 0..tokens {
                let d: f64 = (0..inn)
                    .map(|j| (w[r * inn + j] - wq[r * inn + j]) as f64 * x[t * inn + j] as f64)
                    .sum();
                err += d * d;
            }
        }
        err
    }

    #[test]
    fn gptq_beats_rtn_on_salient_channels() {
        let (w, x, out, inn, tokens) = fixture();
        let (rtn, _) = rtn_quantize(&w, out, inn, 3, 64, true);
        let (gptq, codes) = gptq_quantize(&w, out, inn, &x, tokens, 3, 64, true);
        assert!(
            layer_err(&w, &gptq, &x, out, inn, tokens) < layer_err(&w, &rtn, &x, out, inn, tokens)
        );
        assert!(symbol_entropy(&codes, 3) <= 3.0);
    }

    #[test]
    fn awq_beats_rtn_on_salient_channels() {
        let (w, x, out, inn, tokens) = fixture();
        let (rtn, _) = rtn_quantize(&w, out, inn, 3, 64, true);
        let (awq, _, alpha, s) = awq_quantize(&w, out, inn, &x, tokens, 3, 64, true);
        assert!(
            layer_err(&w, &awq, &x, out, inn, tokens) < layer_err(&w, &rtn, &x, out, inn, tokens)
        );
        assert!(
            alpha > 0.0,
            "salient channels should pick alpha>0, got {alpha}"
        );
        assert_eq!(s.len(), inn);
    }

    #[test]
    fn lora_residual_recovers_layer_error() {
        let (w, x, out, inn, tokens) = fixture();
        let (gptq, _) = gptq_quantize(&w, out, inn, &x, tokens, 3, 64, true);
        let e: Vec<f32> = w.iter().zip(&gptq).map(|(a, b)| a - b).collect();
        let before = layer_err(&w, &gptq, &x, out, inn, tokens);
        let (ba, npar) = lora_residual(&e, out, inn, &x, tokens, 8, 4);
        let recovered: Vec<f32> = gptq.iter().zip(&ba).map(|(a, b)| a + b).collect();
        let after = layer_err(&w, &recovered, &x, out, inn, tokens);
        assert!(
            after < before * 0.6,
            "lora8 should cut layer err: {before} -> {after}"
        );
        assert_eq!(npar, lora_params(out, inn, 8));
    }

    #[test]
    fn pruning_scores_and_mask() {
        // Neuron 1 has huge activations, neuron 2 huge down column.
        let (tokens, inter, hidden) = (4, 4, 2);
        let mut act = vec![0.1f32; tokens * inter];
        for t in 0..tokens {
            act[t * inter + 1] = 10.0;
        }
        let mut down = vec![0.1f32; hidden * inter];
        down[2] = 5.0;
        down[inter + 2] = 5.0;
        let scores = mlp_neuron_scores(&act, tokens, inter, &down, hidden);
        let mask = top_k_mask(&scores, 2);
        assert!(mask[1] && mask[2] && !mask[0] && !mask[3]);
        assert_eq!(mlp_pruned_params(10, 576), 10 * 3 * 576);
        assert_eq!(head_pruned_params(64, 576), 2 * 64 * 576);
    }

    #[test]
    fn symmetric_codes_entropy_cheaper() {
        let (w, _, out, inn, _) = fixture();
        let (_, codes_sym) = rtn_quantize(&w, out, inn, 4, 64, true);
        let (_, codes_asym) = rtn_quantize(&w, out, inn, 4, 64, false);
        assert!(symbol_entropy(&codes_sym, 4) < symbol_entropy(&codes_asym, 4));
    }

    #[test]
    fn accounting_math() {
        // 80% of params at 2.3 bpw + 20% at 3.3 bpw = 2.5 eff bpw.
        let eff = effective_bpw(&[(800, 2.3), (200, 3.3)], 1000);
        assert!((eff - 2.5).abs() < 1e-9);
        assert!((library_gb(3.0, 262.0) - 262.0).abs() < 1e-9);
        assert!((library_gb(1.5, 262.0) - 131.0).abs() < 1e-9);
    }

    #[test]
    fn cholesky_and_hessian() {
        let x = vec![1.0f32, 0.0, 0.0, 2.0, 1.0, 1.0]; // 3 tokens x 2
        let h = hessian(&x, 3, 2);
        assert_eq!(h, vec![2.0, 1.0, 1.0, 5.0]);
        let l = cholesky(&h, 2).unwrap();
        // L L^T == H
        assert!((l[0] * l[0] - 2.0).abs() < 1e-12);
        assert!((l[2] * l[0] - 1.0).abs() < 1e-12);
        assert!((l[2] * l[2] + l[3] * l[3] - 5.0).abs() < 1e-12);
        assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
    }
}
