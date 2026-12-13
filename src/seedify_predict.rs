//! JEPA-style learned candidate predictor for seedification: spike +
//! honest verdict (docs/jepa-seedify-speedup.md).
//!
//! Screening energy is an exact quadratic form in the block:
//! `E_c(w) = w^T P_c w`, so any learned scorer (JEPA embedding,
//! energy ranking, distilled argmax) is approximating a known
//! operator whose spectrum is flat (measured singular values
//! 80, 9.6, 9.1, 8.5, 7.4, ... for k10/cand1024). This module
//! implements the strongest form of the idea — a low-rank
//! factorization of the exact quadratic operator, shortlisting
//! candidates for exact screening — so the tradeoff is measurable
//! in-tree. Measured result: it does NOT beat screening fewer
//! candidates directly at equal MACs, and is not wired into the
//! production seedify path.
//!
//! Standalone (no crate deps): test with
//! `rustc --test src/seedify_predict.rs`.

/// Quadratic features vech(w w^T), upper-triangular row-major.
pub fn quad_features(w: &[f32]) -> Vec<f32> {
    let n = w.len();
    let mut q = Vec::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in i..n {
            q.push(w[i] * w[j]);
        }
    }
    q
}

/// Low-rank predictor: scores = (Q(w) . V) . U^T where V is
/// [rank][qdim], U is [cand][rank] (singular values folded into U).
/// Constructed offline from the SVD of the exact energy operator;
/// a JEPA-trained embedding scorer has the same inference shape
/// (encoder + candidate-embedding dot products) and cost class.
pub struct LowRankPredictor {
    pub rank: usize,
    pub qdim: usize,
    pub cand: usize,
    pub v: Vec<f32>, // rank * qdim
    pub u: Vec<f32>, // cand * rank
}

impl LowRankPredictor {
    /// MACs to score all candidates for one block (excl. shortlist
    /// exact screening, which the caller adds).
    pub fn score_macs(&self) -> usize {
        self.qdim + self.rank * self.qdim + self.rank * self.cand
    }

    pub fn scores(&self, w: &[f32]) -> Vec<f32> {
        let q = quad_features(w);
        debug_assert_eq!(q.len(), self.qdim);
        let mut z = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.v[r * self.qdim..(r + 1) * self.qdim];
            z[r] = row.iter().zip(&q).map(|(a, b)| a * b).sum();
        }
        (0..self.cand)
            .map(|c| {
                let row = &self.u[c * self.rank..(c + 1) * self.rank];
                row.iter().zip(&z).map(|(a, b)| a * b).sum()
            })
            .collect()
    }

    /// Top-`s` candidate indices by predicted energy, best first.
    /// Deterministic: ties broken by lower candidate index.
    pub fn shortlist(&self, w: &[f32], s: usize) -> Vec<usize> {
        let scores = self.scores(w);
        let mut idx: Vec<usize> = (0..self.cand).collect();
        idx.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        idx.truncate(s.min(self.cand));
        idx
    }
}

/// MAC accounting comparison for one block: full screening vs
/// predictor shortlist + exact screening of the shortlist vs
/// screening a plain candidate subset of the same MAC budget.
/// Returns (full, predictor, subset_candidates_at_predictor_budget).
pub fn mac_comparison(
    block: usize,
    k: usize,
    cand: usize,
    rank: usize,
    shortlist: usize,
) -> (usize, usize, usize) {
    let full = cand * k * block;
    let qdim = block * (block + 1) / 2;
    let predictor = qdim + rank * qdim + rank * cand + shortlist * k * block;
    let subset = predictor / (k * block);
    (full, predictor, subset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_features_exact() {
        let q = quad_features(&[1.0, 2.0, 3.0]);
        assert_eq!(q, vec![1.0, 2.0, 3.0, 4.0, 6.0, 9.0]);
    }

    #[test]
    fn full_rank_predictor_recovers_exact_energies() {
        // Two candidates, block 2: P0 = diag(1,0), P1 = diag(0,1).
        // M rows in quad space [w0^2, w0w1, w1^2]: [1,0,0], [0,0,1].
        // Rank-2 factorization V = [[1,0,0],[0,0,1]], U = I.
        let p = LowRankPredictor {
            rank: 2,
            qdim: 3,
            cand: 2,
            v: vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            u: vec![1.0, 0.0, 0.0, 1.0],
        };
        let s = p.scores(&[3.0, 1.0]);
        assert!((s[0] - 9.0).abs() < 1e-6 && (s[1] - 1.0).abs() < 1e-6);
        assert_eq!(p.shortlist(&[3.0, 1.0], 1), vec![0]);
        assert_eq!(p.shortlist(&[1.0, 3.0], 1), vec![1]);
    }

    #[test]
    fn shortlist_deterministic_ties() {
        let p = LowRankPredictor {
            rank: 1,
            qdim: 3,
            cand: 4,
            v: vec![0.0, 0.0, 0.0],
            u: vec![0.0; 4],
        };
        assert_eq!(p.shortlist(&[1.0, 2.0], 3), vec![0, 1, 2]);
    }

    #[test]
    fn mac_accounting_matches_measured_spike() {
        // k10/cand1024/block16, rank16, shortlist32 (docs table).
        let (full, pred, subset) = mac_comparison(16, 10, 1024, 16, 32);
        assert_eq!(full, 163_840);
        assert_eq!(pred, 23_816);
        // Same MAC budget screens 148 candidates exactly — the
        // comparison the predictor loses (measured cos -0.0150 for
        // predictor vs -0.0238 for subset64 at 10,240 MAC; subset148
        // would be better still).
        assert_eq!(subset, 148);
    }
}
