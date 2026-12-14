//! Literature-derived techniques for KeimKern, implemented as a standalone
//! module so they can be ablated before being wired into the core hot path.
//! See docs/literature-map.md for citations and applicability verdicts.
//!
//! Implemented here:
//! - SeedLM-style LFSR basis generation (GPU-kernel-friendly: counter/shift
//!   based, no hash avalanche) + block least-squares reconstruction.
//! - ACT (Adaptive Computation Time) halting: cumulative halting
//!   probability, remainder, ponder cost.
//! - Logit standardization for distillation (Sun et al.) + temperature KD
//!   loss, and DKD-style target/non-target decomposition.
//! - Intrinsic-dimension estimator (participation ratio) for subspace
//!   sizing of basis_k / rank.
//! - FiLM-style hypernetwork conditioning (scale/shift from a latent).
//!
//! Honest labels: these are faithful small implementations of the published
//! equations, bounded to KeimKern scale; no canonical-parity claims for the
//! surrounding architecture.

// ---------------------------------------------------------------- LFSR basis
/// Galois LFSR over GF(2), 64-bit state, primitive polynomial taps
/// x^64 + x^4 + x^3 + x + 1 (a known primitive trinomial/pentanomial set).
/// SeedLM (Shafipour et al., ICLR 2025) generates basis matrices with an
/// LFSR because it is cheap in hardware; the same property makes it cheap
/// in a GPU kernel (shift + conditional xor, no hashing).
#[derive(Clone, Debug)]
pub struct Lfsr64 {
    state: u64,
}
impl Lfsr64 {
    pub fn new(seed: u64) -> Self {
        // LFSR state must be non-zero.
        Lfsr64 {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut s = self.state;
        // 64 Galois steps unrolled by the compiler; each step is shift+xor.
        for _ in 0..64 {
            let lsb = s & 1;
            s >>= 1;
            if lsb != 0 {
                s ^= 0xD800_0000_0000_0000; // taps 64,4,3,1 reflected
            }
        }
        self.state = s;
        s
    }
    /// Ternary value in {-1, 0, 1} from 2 bits, matching the core's
    /// trit basis distribution roughly (0 with prob 1/4 here vs core).
    pub fn next_trit(&mut self) -> f32 {
        match self.next_u64() & 0b11 {
            0 => -1.0,
            1 => 0.0,
            _ => 1.0,
        }
    }
}

/// Generate a basis tile [rows x cols] for basis index k from a seed,
/// row-major, generated and discardable (never stored).
pub fn lfsr_basis_tile(seed: u64, k: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut rng = Lfsr64::new(seed ^ (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (0..rows * cols).map(|_| rng.next_trit()).collect()
}

/// Least-squares fit of `target` (rows x cols) by sum_k alpha[row,k] *
/// B_k[row,:] with per-row coefficients (PRANC/SeedLM style), returning
/// (alphas, mse). Basis tiles supplied by caller so trit-hash and LFSR
/// bases can be compared at matched coefficient count.
pub fn fit_basis_rows(
    target: &[f32],
    rows: usize,
    cols: usize,
    bases: &[Vec<f32>],
) -> (Vec<f32>, f64) {
    let k = bases.len();
    let mut alphas = vec![0f32; rows * k];
    let mut sse = 0f64;
    for r in 0..rows {
        // Normal equations A^T A alpha = A^T t for this row.
        let mut ata = vec![vec![0f64; k]; k];
        let mut atw = vec![0f64; k];
        for i in 0..k {
            for j in 0..k {
                ata[i][j] = (0..cols)
                    .map(|c| bases[i][r * cols + c] as f64 * bases[j][r * cols + c] as f64)
                    .sum();
            }
            ata[i][i] += 1e-6;
            atw[i] = (0..cols)
                .map(|c| bases[i][r * cols + c] as f64 * target[r * cols + c] as f64)
                .sum();
        }
        let sol = solve(ata, atw);
        for i in 0..k {
            alphas[r * k + i] = sol[i] as f32;
        }
        for c in 0..cols {
            let pred: f64 = (0..k).map(|i| sol[i] * bases[i][r * cols + c] as f64).sum();
            let d = pred - target[r * cols + c] as f64;
            sse += d * d;
        }
    }
    (alphas, sse / (rows * cols) as f64)
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&x, &y| a[x][col].abs().partial_cmp(&a[y][col].abs()).unwrap())
            .unwrap_or(col);
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        if d.abs() < 1e-12 {
            continue;
        }
        for row in 0..n {
            if row != col {
                let f = a[row][col] / d;
                for c in col..n {
                    a[row][c] -= f * a[col][c];
                }
                b[row] -= f * b[col];
            }
        }
    }
    (0..n)
        .map(|i| {
            if a[i][i].abs() < 1e-12 {
                0.0
            } else {
                b[i] / a[i][i]
            }
        })
        .collect()
}

// ---------------------------------------------------------------- ACT halting
/// Adaptive Computation Time (Graves, 2016): given per-loop halting
/// probabilities p_t in (0,1), halt when cumulative probability reaches
/// 1 - epsilon; final loop weight is the remainder. Ponder cost
/// rho = N + R penalizes compute. Returns (weights, ponder_cost, loops_used).
pub fn act_weights(halting_probs: &[f32], epsilon: f32) -> (Vec<f32>, f32, usize) {
    let mut weights = Vec::new();
    let mut cum = 0f32;
    for (t, &p) in halting_probs.iter().enumerate() {
        let p = p.clamp(0.0, 1.0);
        if cum + p >= 1.0 - epsilon || t + 1 == halting_probs.len() {
            let remainder = (1.0 - cum).max(0.0);
            weights.push(remainder);
            let n = (t + 1) as f32;
            return (weights, n + remainder, t + 1);
        }
        weights.push(p);
        cum += p;
    }
    let n = weights.len() as f32;
    (weights, n, halting_probs.len())
}

// ------------------------------------------------------- distillation losses
/// Logit standardization (Sun et al., "Logit Standardization in Knowledge
/// Distillation", CVPR 2024): zero-mean/unit-std logits before temperature
/// softmax, decoupling confidence from relative logit structure.
pub fn standardize_logits(logits: &[f32]) -> Vec<f32> {
    let n = logits.len() as f32;
    let mean = logits.iter().sum::<f32>() / n;
    let var = logits.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n;
    let std = var.sqrt().max(1e-6);
    logits.iter().map(|v| (v - mean) / std).collect()
}

fn softmax_t(logits: &[f32], t: f32) -> Vec<f64> {
    let max = logits.iter().cloned().fold(f32::MIN, f32::max) / t;
    let exps: Vec<f64> = logits
        .iter()
        .map(|v| ((v / t) - max).exp() as f64)
        .collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

/// Temperature KD loss (Hinton et al.) with optional logit standardization.
pub fn kd_loss(student: &[f32], teacher: &[f32], temperature: f32, standardize: bool) -> f64 {
    let (s, t) = if standardize {
        (standardize_logits(student), standardize_logits(teacher))
    } else {
        (student.to_vec(), teacher.to_vec())
    };
    let ps = softmax_t(&s, temperature);
    let pt = softmax_t(&t, temperature);
    let kl: f64 = pt
        .iter()
        .zip(&ps)
        .map(|(q, p)| {
            if *q > 0.0 {
                q * (q / p.max(1e-12)).ln()
            } else {
                0.0
            }
        })
        .sum();
    kl * (temperature as f64).powi(2)
}

/// DKD-style decomposition (Zhao et al., CVPR 2023): target-class binary KD
/// + non-target KD, weighted alpha/beta. Returns (tckd, nckd, total).
pub fn dkd_loss(
    student: &[f32],
    teacher: &[f32],
    target: usize,
    temperature: f32,
    alpha: f64,
    beta: f64,
) -> (f64, f64, f64) {
    let ps = softmax_t(student, temperature);
    let pt = softmax_t(teacher, temperature);
    let bin = |p: f64, q: f64| -> f64 {
        let p = p.clamp(1e-12, 1.0 - 1e-12);
        let q = q.clamp(1e-12, 1.0 - 1e-12);
        q * (q / p).ln() + (1.0 - q) * ((1.0 - q) / (1.0 - p)).ln()
    };
    let tckd = bin(ps[target], pt[target]);
    let (mut nckd, mut mass_t) = (0f64, 0f64);
    for i in 0..ps.len() {
        if i != target {
            let qs = ps[i] / (1.0 - ps[target]).max(1e-12);
            let qt = pt[i] / (1.0 - pt[target]).max(1e-12);
            if qt > 0.0 {
                nckd += qt * (qt / qs.max(1e-12)).ln();
            }
            mass_t += pt[i];
        }
    }
    let _ = mass_t;
    let t2 = (temperature as f64).powi(2);
    (tckd * t2, nckd * t2, (alpha * tckd + beta * nckd) * t2)
}

// ------------------------------------------------- intrinsic dimension / FiLM
/// Participation ratio of a spectrum: (sum lambda)^2 / sum lambda^2.
/// Estimates effective subspace dimension (intrinsic-dimensionality
/// literature) for sizing basis_k / rank from alpha or gradient spectra.
pub fn participation_ratio(spectrum: &[f64]) -> f64 {
    let s: f64 = spectrum.iter().map(|v| v.abs()).sum();
    let sq: f64 = spectrum.iter().map(|v| v * v).sum();
    if sq <= 0.0 {
        0.0
    } else {
        s * s / sq
    }
}

/// FiLM conditioning (Perez et al., 2018) as hypernetwork output:
/// y = gamma(latent) * x + beta(latent), gamma/beta from a small linear
/// map. Bounded: conditioning only, never full matrices (KeimKern rule).
pub fn film_condition(x: &[f32], latent: &[f32], w_gamma: &[f32], w_beta: &[f32]) -> Vec<f32> {
    let d = x.len();
    let l = latent.len();
    (0..d)
        .map(|i| {
            let g: f32 = (0..l).map(|j| w_gamma[i * l + j] * latent[j]).sum::<f32>() + 1.0;
            let b: f32 = (0..l).map(|j| w_beta[i * l + j] * latent[j]).sum();
            g * x[i] + b
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfsr_deterministic_and_nonzero() {
        let a = lfsr_basis_tile(42, 0, 8, 16);
        let b = lfsr_basis_tile(42, 0, 8, 16);
        assert_eq!(a, b);
        assert!(a.iter().any(|v| *v != 0.0));
        let c = lfsr_basis_tile(43, 0, 8, 16);
        assert_ne!(a, c);
    }

    #[test]
    fn basis_fit_reduces_mse_with_more_basis() {
        // Target = smooth low-rank-ish matrix; more basis => lower MSE.
        let (rows, cols) = (16, 32);
        let target: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % cols) as f32 * 0.1).sin() * ((i / cols) as f32 * 0.2).cos())
            .collect();
        let mse = |k: usize| {
            let bases: Vec<Vec<f32>> = (0..k).map(|j| lfsr_basis_tile(7, j, rows, cols)).collect();
            fit_basis_rows(&target, rows, cols, &bases).1
        };
        assert!(mse(4) < mse(1), "k=4 {} vs k=1 {}", mse(4), mse(1));
        assert!(mse(8) <= mse(4) + 1e-9);
    }

    #[test]
    fn act_halts_and_ponder_cost() {
        let (w, ponder, used) = act_weights(&[0.1, 0.2, 0.9, 0.9], 0.01);
        assert_eq!(used, 3);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(ponder > 3.0 && ponder < 4.0);
        let (_, _, used1) = act_weights(&[0.999], 0.01);
        assert_eq!(used1, 1);
    }

    #[test]
    fn kd_loss_zero_when_identical_and_standardization_invariant_to_scale() {
        let logits = vec![1.0, 2.0, 0.5, -1.0];
        assert!(kd_loss(&logits, &logits, 2.0, false) < 1e-9);
        let scaled: Vec<f32> = logits.iter().map(|v| v * 5.0 + 3.0).collect();
        // Standardized KD ignores affine logit transforms of the teacher.
        assert!(kd_loss(&logits, &scaled, 1.0, true) < 1e-6);
        assert!(kd_loss(&logits, &scaled, 1.0, false) > 0.01);
    }

    #[test]
    fn dkd_components_nonnegative() {
        let s = vec![2.0, 1.0, 0.0];
        let t = vec![3.0, 0.5, 0.0];
        let (tckd, nckd, total) = dkd_loss(&s, &t, 0, 2.0, 1.0, 8.0);
        assert!(tckd >= 0.0 && nckd >= 0.0 && total > 0.0);
    }

    #[test]
    fn participation_ratio_bounds() {
        assert!((participation_ratio(&[1.0, 0.0, 0.0]) - 1.0).abs() < 1e-9);
        assert!((participation_ratio(&[1.0, 1.0, 1.0, 1.0]) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn film_identity_at_zero_weights() {
        let x = vec![1.0, -2.0, 3.0];
        let latent = vec![0.5, -0.5];
        let w = vec![0f32; 3 * 2];
        assert_eq!(film_condition(&x, &latent, &w, &w), x);
    }
}
