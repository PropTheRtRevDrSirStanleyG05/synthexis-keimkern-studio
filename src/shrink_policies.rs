//! Shrink policies beyond bpw: conductor adapters for stripped
//! attention, layer dropping, and MoE expert-subset selection.
//!
//! Measured motivation (docs/conductor-layerdrop-moe.md, SmolLM2-135M
//! 6bpw teacher): attention stripping alone destroys generation
//! (prior round PPL 47,052); a per-layer ridge adapter fed by causal
//! EMA (Chimera-style recurrence) features is the candidate bridge.
//! This module is the accounting + selector layer for all three
//! levers so library-GB claims compose honestly (sequential, on the
//! remaining bytes, never double-counted) and adapter cost is always
//! charged against the attention bytes it replaces.
//!
//! Standalone (no crate deps): test with
//! `rustc --test src/shrink_policies.rs`. lib.rs/CLI wiring deferred
//! while parallel rounds edit those files.

// ------------------------------------------------ conductor adapters
/// Feature width for an EMA conductor: current normed residual plus
/// one EMA state per decay, each `hidden` wide.
pub fn ema_feature_width(hidden: usize, decays: usize) -> usize {
    hidden * (1 + decays)
}

/// Adapter parameters per layer. `rank = None` is a full linear map
/// (feature_width x hidden); `Some(r)` is low-rank V (F x r) + U (r x D).
pub fn adapter_params_per_layer(feature_width: usize, hidden: usize, rank: Option<usize>) -> usize {
    match rank {
        None => feature_width * hidden,
        Some(r) => r * (feature_width + hidden),
    }
}

/// Net parameter saving from stripping attention and paying for a
/// conductor adapter, per layer. Negative means the adapter costs
/// more than the attention it replaces (full-rank EMA adapters do:
/// F=4D, so F*D = 4D^2 vs ~2.67D^2 of GQA attention at NKV=NH/3).
pub fn strip_net_saving_per_layer(
    attn_params: usize,
    feature_width: usize,
    hidden: usize,
    rank: Option<usize>,
) -> i64 {
    attn_params as i64 - adapter_params_per_layer(feature_width, hidden, rank) as i64
}

/// Largest adapter rank that still saves parameters vs stripped
/// attention. Returns 0 when even rank 1 does not pay.
pub fn breakeven_rank(attn_params: usize, feature_width: usize, hidden: usize) -> usize {
    let per_rank = feature_width + hidden;
    if per_rank == 0 {
        return 0;
    }
    attn_params / per_rank
}

/// Bytes for `params` stored at `bpw` bits per weight.
pub fn bytes_at_bpw(params: usize, bpw: f64) -> f64 {
    params as f64 * bpw / 8.0
}

// ------------------------------------------------------ layer dropping
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropPolicy {
    /// Contiguous block centered in the stack (protects first/last).
    Middle,
    /// Evenly spaced through the stack, never layer 0.
    EvenStride,
    /// Trailing layers (usually the most damaging per byte after first).
    Last,
    /// Leading layers (usually catastrophic; included as a control).
    First,
}

/// Select `count` layer indices to drop from `layers` total.
/// Fails closed (empty) on impossible requests: count >= layers
/// (a model with no layers is not a shrink policy) or layers == 0.
pub fn select_drop_layers(layers: usize, count: usize, policy: DropPolicy) -> Vec<usize> {
    if layers == 0 || count == 0 || count >= layers {
        return Vec::new();
    }
    let mut out: Vec<usize> = match policy {
        DropPolicy::Middle => {
            let start = (layers - count) / 2;
            (start..start + count).collect()
        }
        DropPolicy::EvenStride => {
            // positions floor((i+1)*layers/(count+1)), dedup, skip 0
            let mut v = Vec::new();
            for i in 0..count {
                let idx = (i + 1) * layers / (count + 1);
                if idx > 0 && idx < layers && !v.contains(&idx) {
                    v.push(idx);
                }
            }
            v
        }
        DropPolicy::Last => (layers - count..layers).collect(),
        DropPolicy::First => (0..count).collect(),
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// Greedy sensitivity selector: drop the `count` layers with the
/// smallest measured damage score (e.g. delta-PPL when that layer is
/// removed alone), but never drop layer 0 or the last layer unless
/// `allow_edges` — edge layers carry embedding alignment / readout
/// alignment and single-layer scores understate joint damage there.
/// Scores must be finite; non-finite scores are treated as infinite
/// damage (never dropped). Returns sorted indices.
pub fn select_drop_by_sensitivity(scores: &[f64], count: usize, allow_edges: bool) -> Vec<usize> {
    let layers = scores.len();
    if layers == 0 || count == 0 || count >= layers {
        return Vec::new();
    }
    let mut cand: Vec<usize> = (0..layers)
        .filter(|&i| allow_edges || (i > 0 && i + 1 < layers))
        .collect();
    cand.sort_by(|&a, &b| {
        let sa = if scores[a].is_finite() {
            scores[a]
        } else {
            f64::INFINITY
        };
        let sb = if scores[b].is_finite() {
            scores[b]
        } else {
            f64::INFINITY
        };
        sa.partial_cmp(&sb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut out: Vec<usize> = cand.into_iter().take(count).collect();
    out.sort_unstable();
    out
}

/// GB saved by dropping layers, given per-layer seed bytes.
/// `layer_bytes[i]` is the stored size of layer i (attn+MLP+norms).
pub fn drop_saving_gb(layer_bytes: &[f64], dropped: &[usize]) -> f64 {
    dropped
        .iter()
        .filter_map(|&i| layer_bytes.get(i))
        .sum::<f64>()
        / 1e9
}

/// Uniform-layer approximation: fraction of model params removed when
/// dropping `count` of `layers`, given the embed/head fraction that
/// dropping cannot touch.
pub fn drop_param_fraction(layers: usize, count: usize, embed_fraction: f64) -> f64 {
    if layers == 0 || count >= layers {
        return 0.0;
    }
    (1.0 - embed_fraction.clamp(0.0, 1.0)) * count as f64 / layers as f64
}

// ------------------------------------------------- MoE expert subsets
/// One MoE layer's expert pool, for accounting.
#[derive(Clone, Debug)]
pub struct ExpertPool {
    /// Stored bytes per expert (assumed uniform within a layer).
    pub bytes_per_expert: f64,
    /// Usage score per expert: router mass share, token count, or a
    /// proxy (router-row norm, expert weight norm). Higher = keep.
    pub usage: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExpertSelection {
    /// Kept expert indices, sorted.
    pub keep: Vec<usize>,
    /// Fraction of total usage mass retained by the kept set.
    pub usage_coverage: f64,
    /// Stored GB saved by dropping the rest.
    pub saved_gb: f64,
}

/// Keep the top-`keep_k` experts by usage in one layer.
/// Fails closed (keep all, save 0) when keep_k == 0 or >= pool size:
/// an MoE layer with no experts is a different architecture, and
/// "keep everything" needs no selector. Non-finite usage counts as 0.
pub fn select_experts(pool: &ExpertPool, keep_k: usize) -> ExpertSelection {
    let n = pool.usage.len();
    let total_usage: f64 = pool
        .usage
        .iter()
        .map(|u| if u.is_finite() { *u } else { 0.0 })
        .sum();
    if n == 0 || keep_k == 0 || keep_k >= n {
        return ExpertSelection {
            keep: (0..n).collect(),
            usage_coverage: if total_usage > 0.0 { 1.0 } else { 0.0 },
            saved_gb: 0.0,
        };
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| {
        let ua = if pool.usage[a].is_finite() {
            pool.usage[a]
        } else {
            0.0
        };
        let ub = if pool.usage[b].is_finite() {
            pool.usage[b]
        } else {
            0.0
        };
        ub.partial_cmp(&ua)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let kept: Vec<usize> = idx[..keep_k].to_vec();
    let kept_usage: f64 = kept
        .iter()
        .map(|&i| {
            if pool.usage[i].is_finite() {
                pool.usage[i]
            } else {
                0.0
            }
        })
        .sum();
    let mut keep = kept;
    keep.sort_unstable();
    ExpertSelection {
        keep,
        usage_coverage: if total_usage > 0.0 {
            kept_usage / total_usage
        } else {
            0.0
        },
        saved_gb: (n - keep_k) as f64 * pool.bytes_per_expert / 1e9,
    }
}

/// Smallest keep-k whose usage coverage reaches `target` (e.g. 0.95).
/// Returns pool size when even keeping all cannot reach it (only
/// possible with zero/negative usage mass).
pub fn experts_for_coverage(pool: &ExpertPool, target: f64) -> usize {
    let n = pool.usage.len();
    if n == 0 {
        return 0;
    }
    for k in 1..n {
        if select_experts(pool, k).usage_coverage >= target {
            return k;
        }
    }
    n
}

/// Expert-pool GB bounds for a catalog MoE model when only total and
/// active params are known (enumeration.json situation). The pool is
/// at least the inactive params (total - active: unrouted experts)
/// and at most total - shared, with shared unknown; `shared_fraction_
/// of_active` parameterizes the optimistic end (shared = embed+attn+
/// router, typically a large share of active params). Returns
/// (pessimistic_pool_gb, optimistic_pool_gb) at `bpw`.
pub fn expert_pool_gb_bounds(
    total_params_b: f64,
    active_params_b: f64,
    bpw: f64,
    shared_fraction_of_active: f64,
) -> (f64, f64) {
    let gb = |params_b: f64| params_b * 1e9 * bpw / 8.0 / 1e9;
    let lo = (total_params_b - active_params_b).max(0.0);
    let hi = (total_params_b - shared_fraction_of_active.clamp(0.0, 1.0) * active_params_b).max(lo);
    (gb(lo), gb(hi))
}

/// GB saved by keeping `keep_fraction` of the expert pool.
pub fn expert_subset_saving_gb(pool_gb: f64, keep_fraction: f64) -> f64 {
    pool_gb * (1.0 - keep_fraction.clamp(0.0, 1.0))
}

// ------------------------------------------------- composed accounting
/// Sequential shrink estimate: each lever applies to the bytes that
/// remain after the previous ones, so savings never double-count
/// (e.g. dropping a layer also drops its attention, so strip savings
/// must be computed on the post-drop stack).
#[derive(Clone, Copy, Debug, Default)]
pub struct ShrinkEstimate {
    pub start_gb: f64,
    pub after_layer_drop_gb: f64,
    pub after_strip_gb: f64,
    pub after_expert_subset_gb: f64,
}

pub fn compose_shrink(
    start_gb: f64,
    layer_drop_fraction: f64,
    strip_net_fraction: f64,
    expert_subset_fraction_of_total: f64,
) -> ShrinkEstimate {
    let f = |x: f64| x.clamp(0.0, 1.0);
    let after_drop = start_gb * (1.0 - f(layer_drop_fraction));
    let after_strip = after_drop * (1.0 - f(strip_net_fraction));
    // Expert subset is catalogued as a fraction of the ORIGINAL total
    // (only MoE models contribute); charge it last, floored at 0.
    let after_expert = (after_strip - start_gb * f(expert_subset_fraction_of_total)).max(0.0);
    ShrinkEstimate {
        start_gb,
        after_layer_drop_gb: after_drop,
        after_strip_gb: after_strip,
        after_expert_subset_gb: after_expert,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_accounting_smollm2() {
        // SmolLM2-135M: D=576, attn/layer = q+o (2*576^2) + k+v (2*192*576)
        let attn = 2 * 576 * 576 + 2 * 192 * 576;
        assert_eq!(attn, 884_736);
        let f = ema_feature_width(576, 3);
        assert_eq!(f, 2304);
        // Full-rank EMA adapter costs MORE than attention: net negative.
        assert!(strip_net_saving_per_layer(attn, f, 576, None) < 0);
        // Rank 64 / 32 adapters pay for themselves many times over.
        assert_eq!(adapter_params_per_layer(f, 576, Some(64)), 184_320);
        assert!(strip_net_saving_per_layer(attn, f, 576, Some(64)) > 700_000);
        assert_eq!(adapter_params_per_layer(f, 576, Some(32)), 92_160);
        assert_eq!(breakeven_rank(attn, f, 576), 307);
        // Current-token-only full adapter (F=D) also saves, but has no
        // token mixing; accounting must not confuse the two.
        assert!(strip_net_saving_per_layer(attn, 576, 576, None) > 0);
    }

    #[test]
    fn drop_policies() {
        assert_eq!(
            select_drop_layers(30, 4, DropPolicy::Middle),
            vec![13, 14, 15, 16]
        );
        assert_eq!(select_drop_layers(30, 2, DropPolicy::Middle), vec![14, 15]);
        assert_eq!(
            select_drop_layers(30, 4, DropPolicy::Last),
            vec![26, 27, 28, 29]
        );
        let even = select_drop_layers(30, 6, DropPolicy::EvenStride);
        assert_eq!(even.len(), 6);
        assert!(!even.contains(&0));
        // Fail closed.
        assert!(select_drop_layers(30, 30, DropPolicy::Middle).is_empty());
        assert!(select_drop_layers(0, 1, DropPolicy::Middle).is_empty());
        assert!(select_drop_layers(30, 0, DropPolicy::Middle).is_empty());
    }

    #[test]
    fn drop_by_sensitivity_protects_edges() {
        let scores = vec![0.01, 5.0, 1.0, 0.5, 2.0, 0.02]; // edges cheapest
        assert_eq!(select_drop_by_sensitivity(&scores, 2, false), vec![2, 3]);
        assert_eq!(select_drop_by_sensitivity(&scores, 2, true), vec![0, 5]);
        let nan = vec![f64::NAN, 1.0, 0.5, 2.0];
        assert_eq!(select_drop_by_sensitivity(&nan, 1, true), vec![2]);
    }

    #[test]
    fn drop_accounting() {
        // SmolLM2 layer = attn 884,736 + MLP 3*576*1536 = 3,538,944 params
        let layer_params = 884_736 + 3 * 576 * 1536;
        let layer_gb = bytes_at_bpw(layer_params, 3.0) / 1e9;
        let bytes = vec![layer_gb * 1e9; 30];
        let saved = drop_saving_gb(&bytes, &select_drop_layers(30, 6, DropPolicy::Middle));
        assert!((saved - 6.0 * layer_gb).abs() < 1e-9);
        // Embed fraction 28.3M/134.5M = 0.21; dropping 6/30 layers
        // removes 0.79*0.2 = 15.8% of params.
        assert!((drop_param_fraction(30, 6, 0.21) - 0.158).abs() < 1e-9);
        assert_eq!(drop_param_fraction(30, 30, 0.21), 0.0);
    }

    #[test]
    fn expert_selection_and_coverage() {
        // Zipf-ish usage: top half carries most routing mass.
        let pool = ExpertPool {
            bytes_per_expert: 100e6,
            usage: vec![0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.02, 0.02],
        };
        let sel = select_experts(&pool, 4);
        assert_eq!(sel.keep, vec![0, 1, 2, 3]);
        assert!((sel.usage_coverage - 0.88).abs() < 1e-9);
        assert!((sel.saved_gb - 0.4).abs() < 1e-9);
        assert_eq!(experts_for_coverage(&pool, 0.95), 6);
        // Fail closed: keep all.
        assert_eq!(select_experts(&pool, 0).saved_gb, 0.0);
        assert_eq!(select_experts(&pool, 8).keep.len(), 8);
        // Uniform usage: coverage == keep fraction (no free lunch).
        let uni = ExpertPool {
            bytes_per_expert: 1e9,
            usage: vec![1.0; 8],
        };
        assert!((select_experts(&uni, 4).usage_coverage - 0.5).abs() < 1e-9);
    }

    #[test]
    fn expert_pool_bounds_catalog() {
        // LFM2-8B-A1B: 8.34B total, ~1B active, 3bpw.
        let (lo, hi) = expert_pool_gb_bounds(8.34, 1.0, 3.0, 0.3);
        assert!((lo - 7.34 * 0.375).abs() < 1e-9);
        assert!((hi - 8.04 * 0.375).abs() < 1e-9);
        // Keeping half the pool saves half the pool, bounded.
        assert!((expert_subset_saving_gb(lo, 0.5) - lo / 2.0).abs() < 1e-9);
        assert_eq!(expert_subset_saving_gb(lo, 1.0), 0.0);
    }

    #[test]
    fn compose_never_double_counts() {
        // 423 GB library: drop 15.8% of layers, strip net 17% of the
        // remainder, expert subset 1.3% of original.
        let e = compose_shrink(423.0, 0.158, 0.17, 0.013);
        assert!(e.after_layer_drop_gb < 423.0);
        assert!(e.after_strip_gb < e.after_layer_drop_gb);
        assert!(e.after_expert_subset_gb < e.after_strip_gb);
        // Naive additive would claim 423*(1-.158-.17-.013)=278.8;
        // sequential composition must land ABOVE that (less saving).
        assert!(e.after_expert_subset_gb > 278.8);
        assert!((e.after_expert_subset_gb - 290.2).abs() < 1.0);
    }
}
