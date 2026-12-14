//! Mixing policy: single-model priority, blend only when needed.
//!
//! Stanley's rule (2026-12-12): "mixing is just meant to blend
//! intelligence between seeded models when it is needed; when a single
//! model can handle it then it can take priority."
//!
//! Evidence behind the rule: trained conductor mixing at small scale /
//! archive tier lost badly to single-best (fused PPL 63.9 vs single
//! 21.4, docs/conductor-adapter-training.md) and the learned gate's
//! clearest signal was slight expert *suppression* (0.119 -> 0.115).
//! That suppression is treated here as a feature, not a failure: the
//! policy learns, per domain bucket, how often the single model
//! suffices, and blends only when need is demonstrated.
//!
//! Decision flow per request:
//!   1. Pre-generation need score from signals: single-model confidence
//!      estimate, JEPA latent-prediction energy (unfamiliarity),
//!      cross-domain score (task spans domains no single expert owns),
//!      minus the learned suppression prior for the domain bucket.
//!   2. Need below threshold  -> single-best runs alone. Its output is
//!      verifier-checked; pass = done (suppression prior strengthens),
//!      fail = blend retry (rescue path).
//!   3. Need at/above threshold -> blend directly (skip a single run
//!      predicted to fail; cross-domain tasks land here).
//!   4. A blend result is never served if it verifies worse than the
//!      single result: blending can rescue, never degrade.
//!   5. Blend strength (conductor alpha / mixed-layer fraction) scales
//!      with need, capped: marginal need gets a whisper, not a shout.
//!   6. Active-byte budget is a hard gate: if blending would exceed
//!      the 1-2B active cap, single-best serves and the shortfall is
//!      reported, not silently overspent.
//!
//! Standalone, no crate deps. Cascade wires it via `MixingExpert`
//! (src/cascade.rs); the conductor consumes `ConductorMixPlan`
//! (alpha + mixed-layer fraction) at integration. Tests:
//! `rustc --edition 2021 --test src/mixing_policy.rs -o /tmp/mp && /tmp/mp`

/// Signals available before (or cheaply during) generation.
#[derive(Clone, Copy, Debug)]
pub struct MixSignals {
    /// Estimated probability the single-best model handles this task
    /// (router confidence / domain-match / historical success), 0..1.
    pub single_confidence: f32,
    /// JEPA latent-prediction energy: relative MSE, ~0 familiar,
    /// ~1 predictor explains nothing (cascade gate units).
    pub jepa_energy: f32,
    /// How much the task spans domains no single expert owns, 0..1
    /// (e.g. code + medicine, math proof + prose summary).
    pub cross_domain: f32,
    /// Domain bucket key for the learned suppression prior
    /// (caller-defined; 0 = generic).
    pub domain_bucket: u32,
}
impl Default for MixSignals {
    fn default() -> Self {
        MixSignals {
            single_confidence: 0.8,
            jepa_energy: 0.2,
            cross_domain: 0.0,
            domain_bucket: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MixMode {
    Single,
    Blend,
}
impl MixMode {
    pub fn name(self) -> &'static str {
        match self {
            MixMode::Single => "single",
            MixMode::Blend => "blend",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MixReason {
    /// Single predicted capable; it has priority.
    SingleCapable,
    /// Low single-model confidence.
    LowConfidence,
    /// JEPA energy high: unfamiliar territory for the single model.
    HighEnergy,
    /// Task spans domains; blending is the point.
    CrossDomain,
    /// Single ran, verifier rejected it; blend as rescue.
    VerifierRescue,
    /// Blend wanted but active-byte budget forbids it; single serves.
    BudgetBlocked,
}
impl MixReason {
    pub fn name(self) -> &'static str {
        match self {
            MixReason::SingleCapable => "single-capable",
            MixReason::LowConfidence => "low-confidence",
            MixReason::HighEnergy => "high-jepa-energy",
            MixReason::CrossDomain => "cross-domain",
            MixReason::VerifierRescue => "verifier-rescue",
            MixReason::BudgetBlocked => "budget-blocked",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MixDecision {
    pub mode: MixMode,
    pub reason: MixReason,
    /// Need score 0..1 that produced the decision.
    pub need: f32,
    /// Suggested conductor blend strength (0 for single).
    pub alpha: f32,
}

#[derive(Clone, Debug)]
pub struct MixingPolicy {
    /// Need at/above this blends directly.
    pub blend_threshold: f32,
    /// Verifier score at/above this accepts a single-model answer.
    pub verifier_bar: f32,
    /// Maximum conductor alpha at need = 1.
    pub alpha_max: f32,
    /// Weights for need score components.
    pub w_confidence: f32,
    pub w_energy: f32,
    pub w_cross_domain: f32,
    /// Learned suppression prior per domain bucket, 0..1: how strongly
    /// history says "single suffices here". Subtracted from need.
    /// This is the conductor gate-suppression signal, promoted to a
    /// first-class policy input.
    suppression: Vec<(u32, f32)>,
    /// EMA rate for suppression updates.
    pub learn_rate: f32,
    /// Hard active-byte cap (1-2B active params at seed bpw; caller
    /// supplies bytes). 0 = uncapped.
    pub active_byte_cap: u64,
    pub stats: MixStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MixStats {
    pub single_served: usize,
    pub blend_served: usize,
    pub blend_direct: usize,
    pub blend_rescue: usize,
    /// Blend ran but verified worse than single; single served.
    pub blend_rejected_worse: usize,
    pub budget_blocked: usize,
    pub verifier_checked: usize,
}
impl MixStats {
    pub fn total(&self) -> usize {
        self.single_served + self.blend_served
    }
    pub fn blend_share(&self) -> f32 {
        if self.total() == 0 {
            0.0
        } else {
            self.blend_served as f32 / self.total() as f32
        }
    }
    pub fn panel_line(&self) -> String {
        format!(
            "mixing: {} served, single {} / blend {} ({:.1}% blend; \
                 direct {}, rescue {}, rejected-worse {}, budget-blocked {})",
            self.total(),
            self.single_served,
            self.blend_served,
            100.0 * self.blend_share(),
            self.blend_direct,
            self.blend_rescue,
            self.blend_rejected_worse,
            self.budget_blocked
        )
    }
}

impl Default for MixingPolicy {
    fn default() -> Self {
        MixingPolicy {
            blend_threshold: 0.45,
            verifier_bar: 0.8,
            alpha_max: 0.25,
            w_confidence: 0.45,
            w_energy: 0.30,
            w_cross_domain: 0.55,
            suppression: Vec::new(),
            learn_rate: 0.05,
            active_byte_cap: 0,
            stats: MixStats::default(),
        }
    }
}

fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

impl MixingPolicy {
    pub fn suppression(&self, bucket: u32) -> f32 {
        self.suppression
            .iter()
            .find(|(b, _)| *b == bucket)
            .map(|(_, v)| *v)
            .unwrap_or(0.0)
    }
    fn set_suppression(&mut self, bucket: u32, v: f32) {
        let v = clamp01(v);
        if let Some(e) = self.suppression.iter_mut().find(|(b, _)| *b == bucket) {
            e.1 = v;
        } else {
            self.suppression.push((bucket, v));
        }
    }
    /// Resident bytes of policy state (suppression table + stats).
    pub fn resident_bytes(&self) -> usize {
        128 + self.suppression.len() * 16
    }

    /// Need score 0..1: demonstrated need for blending.
    pub fn need(&self, s: &MixSignals) -> f32 {
        let raw = self.w_confidence * (1.0 - clamp01(s.single_confidence))
            + self.w_energy * clamp01(s.jepa_energy)
            + self.w_cross_domain * clamp01(s.cross_domain);
        // Suppression prior: history of single-model success in this
        // domain discounts need, but never fully cancels a strongly
        // cross-domain task (cross-domain term is added back at half
        // strength after discount).
        let discounted = raw * (1.0 - 0.6 * self.suppression(s.domain_bucket));
        clamp01(
            discounted
                + 0.5
                    * self.w_cross_domain
                    * clamp01(s.cross_domain)
                    * self.suppression(s.domain_bucket),
        )
    }

    fn alpha_for(&self, need: f32) -> f32 {
        // Scale from threshold..1 onto 0..alpha_max: marginal need
        // whispers, extreme need gets the cap. Never alpha_max by
        // default at the threshold edge.
        if need < self.blend_threshold {
            return 0.0;
        }
        let t = (need - self.blend_threshold) / (1.0 - self.blend_threshold).max(1e-6);
        self.alpha_max * (0.25 + 0.75 * clamp01(t))
    }

    /// Pre-generation decision. `blend_active_bytes` is the active
    /// working set blending would touch (single + expert share);
    /// pass 0 when unknown/uncapped.
    pub fn decide(&self, s: &MixSignals, blend_active_bytes: u64) -> MixDecision {
        let need = self.need(s);
        if need < self.blend_threshold {
            return MixDecision {
                mode: MixMode::Single,
                reason: MixReason::SingleCapable,
                need,
                alpha: 0.0,
            };
        }
        if self.active_byte_cap > 0 && blend_active_bytes > self.active_byte_cap {
            return MixDecision {
                mode: MixMode::Single,
                reason: MixReason::BudgetBlocked,
                need,
                alpha: 0.0,
            };
        }
        // Dominant contributor names the reason (for logs/panel).
        let c_conf = self.w_confidence * (1.0 - clamp01(s.single_confidence));
        let c_energy = self.w_energy * clamp01(s.jepa_energy);
        let c_cross = self.w_cross_domain * clamp01(s.cross_domain);
        let reason = if c_cross >= c_conf && c_cross >= c_energy {
            MixReason::CrossDomain
        } else if c_energy >= c_conf {
            MixReason::HighEnergy
        } else {
            MixReason::LowConfidence
        };
        MixDecision {
            mode: MixMode::Blend,
            reason,
            need,
            alpha: self.alpha_for(need),
        }
    }

    /// Record an outcome and update the suppression prior.
    /// `single_verified`: verifier accepted the single answer.
    /// `blend_won`: blend served and verified better than single
    /// (or single never ran and blend verified).
    pub fn observe(&mut self, bucket: u32, single_verified: bool, blend_won: bool) {
        let cur = self.suppression(bucket);
        let target = if single_verified && !blend_won {
            1.0
        } else if blend_won {
            0.0
        } else {
            cur
        }; // both failed: no signal either way
        self.set_suppression(bucket, cur + self.learn_rate * (target - cur));
    }
}

/// What the conductor should do for one request.
#[derive(Clone, Copy, Debug)]
pub struct ConductorMixPlan {
    pub mode: MixMode,
    pub reason: MixReason,
    pub need: f32,
    /// ConductorConfig.alpha for this request (0 = pure single/host).
    pub alpha: f32,
    /// Fraction of layers to mix (maps to max_mix_layers); 0 single.
    pub mix_layer_fraction: f32,
}
impl MixingPolicy {
    pub fn conductor_plan(&self, s: &MixSignals, blend_active_bytes: u64) -> ConductorMixPlan {
        let d = self.decide(s, blend_active_bytes);
        let frac = match d.mode {
            MixMode::Single => 0.0,
            // Marginal need mixes a minority of layers (JEPA layer
            // gate picks which); extreme need may mix all.
            MixMode::Blend => {
                0.25 + 0.75
                    * clamp01(
                        (d.need - self.blend_threshold) / (1.0 - self.blend_threshold).max(1e-6),
                    )
            }
        };
        ConductorMixPlan {
            mode: d.mode,
            reason: d.reason,
            need: d.need,
            alpha: d.alpha,
            mix_layer_fraction: frac,
        }
    }
}

/// Outcome of running a request through the policy.
#[derive(Clone, Debug)]
pub struct MixOutcome<T> {
    pub value: T,
    pub mode: MixMode,
    pub reason: MixReason,
    pub need: f32,
    pub alpha: f32,
    /// Verifier score of the served value, if a verifier ran.
    pub verifier_score: Option<f32>,
    /// How many model runs happened (1 = single or direct blend).
    pub runs: usize,
}

impl MixingPolicy {
    /// Execute: single-first unless need is demonstrated; verifier
    /// gate on single; blend rescue on verifier failure; blend never
    /// served if it verifies worse than single.
    ///
    /// `single` / `blend` produce candidate values; `verify` scores a
    /// value 0..1 (return None from the closure wrapper by passing a
    /// verifier that yields 1.0 when no verifier exists — then single
    /// always passes and blending happens only on pre-need).
    pub fn run<T, S, B, V>(
        &mut self,
        signals: &MixSignals,
        blend_active_bytes: u64,
        mut single: S,
        mut blend: B,
        mut verify: V,
    ) -> MixOutcome<T>
    where
        S: FnMut() -> T,
        B: FnMut(f32) -> T,
        V: FnMut(&T) -> f32,
    {
        let d = self.decide(signals, blend_active_bytes);
        if d.reason == MixReason::BudgetBlocked {
            self.stats.budget_blocked += 1;
        }
        match d.mode {
            MixMode::Blend => {
                let v = blend(d.alpha);
                let score = verify(&v);
                self.stats.verifier_checked += 1;
                self.stats.blend_direct += 1;
                if score >= self.verifier_bar {
                    self.stats.blend_served += 1;
                    self.observe(signals.domain_bucket, false, true);
                    return MixOutcome {
                        value: v,
                        mode: MixMode::Blend,
                        reason: d.reason,
                        need: d.need,
                        alpha: d.alpha,
                        verifier_score: Some(score),
                        runs: 1,
                    };
                }
                // A low-scoring direct blend gets a single-model fallback;
                // compare both scores so the attempted blend cannot degrade
                // the answer that the single route could have supplied.
                let single_value = single();
                let single_score = verify(&single_value);
                self.stats.verifier_checked += 1;
                if score > single_score {
                    self.stats.blend_served += 1;
                    self.observe(signals.domain_bucket, false, true);
                    MixOutcome {
                        value: v,
                        mode: MixMode::Blend,
                        reason: d.reason,
                        need: d.need,
                        alpha: d.alpha,
                        verifier_score: Some(score),
                        runs: 2,
                    }
                } else {
                    if score < single_score {
                        self.stats.blend_rejected_worse += 1;
                    }
                    self.stats.single_served += 1;
                    self.observe(
                        signals.domain_bucket,
                        single_score >= self.verifier_bar,
                        false,
                    );
                    MixOutcome {
                        value: single_value,
                        mode: MixMode::Single,
                        reason: d.reason,
                        need: d.need,
                        alpha: 0.0,
                        verifier_score: Some(single_score),
                        runs: 2,
                    }
                }
            }
            MixMode::Single => {
                let v = single();
                let score = verify(&v);
                self.stats.verifier_checked += 1;
                if score >= self.verifier_bar {
                    // Single handled it: priority honored, suppression
                    // prior strengthens. This is the common case by
                    // design.
                    self.stats.single_served += 1;
                    self.observe(signals.domain_bucket, true, false);
                    return MixOutcome {
                        value: v,
                        mode: MixMode::Single,
                        reason: d.reason,
                        need: d.need,
                        alpha: 0.0,
                        verifier_score: Some(score),
                        runs: 1,
                    };
                }
                // Verifier rescue: need is now demonstrated, not
                // predicted. Blend at rescue alpha (at least the
                // threshold-edge strength).
                if self.active_byte_cap > 0 && blend_active_bytes > self.active_byte_cap {
                    self.stats.budget_blocked += 1;
                    self.stats.single_served += 1;
                    return MixOutcome {
                        value: v,
                        mode: MixMode::Single,
                        reason: MixReason::BudgetBlocked,
                        need: d.need,
                        alpha: 0.0,
                        verifier_score: Some(score),
                        runs: 1,
                    };
                }
                let alpha = self.alpha_max * 0.5;
                let bv = blend(alpha);
                let bscore = verify(&bv);
                self.stats.verifier_checked += 1;
                if bscore > score {
                    self.stats.blend_rescue += 1;
                    self.stats.blend_served += 1;
                    self.observe(signals.domain_bucket, false, true);
                    MixOutcome {
                        value: bv,
                        mode: MixMode::Blend,
                        reason: MixReason::VerifierRescue,
                        need: d.need,
                        alpha,
                        verifier_score: Some(bscore),
                        runs: 2,
                    }
                } else {
                    // Blend did not help: serve single, never degrade.
                    self.stats.blend_rejected_worse += 1;
                    self.stats.single_served += 1;
                    MixOutcome {
                        value: v,
                        mode: MixMode::Single,
                        reason: MixReason::VerifierRescue,
                        need: d.need,
                        alpha: 0.0,
                        verifier_score: Some(score),
                        runs: 2,
                    }
                }
            }
        }
    }
}

/// Cross-domain score heuristic for text tasks: fraction of domain
/// keyword groups present beyond the first, scaled. Cheap pre-signal
/// for cascade wiring; a learned router replaces it at integration.
pub fn cross_domain_score(text: &str) -> f32 {
    const DOMAINS: &[&[&str]] = &[
        &[
            "code", "rust", "python", "function", "compile", "bug", "api",
        ],
        &[
            "patient",
            "diagnosis",
            "dose",
            "clinical",
            "symptom",
            "drug",
        ],
        &[
            "proof",
            "theorem",
            "integral",
            "equation",
            "probability",
            "matrix",
        ],
        &[
            "contract",
            "liability",
            "statute",
            "court",
            "clause",
            "legal",
        ],
        &["revenue", "market", "portfolio", "tax", "invoice", "budget"],
        &["poem", "story", "character", "narrative", "verse", "novel"],
    ];
    let lower = text.to_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect();
    let hits = DOMAINS
        .iter()
        .filter(|group| group.iter().any(|k| tokens.contains(k)))
        .count();
    match hits {
        0 | 1 => 0.0,
        2 => 0.6,
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(conf: f32, energy: f32, cross: f32) -> MixSignals {
        MixSignals {
            single_confidence: conf,
            jepa_energy: energy,
            cross_domain: cross,
            domain_bucket: 0,
        }
    }

    #[test]
    fn single_priority_when_capable() {
        let p = MixingPolicy::default();
        let d = p.decide(&sig(0.9, 0.1, 0.0), 0);
        assert_eq!(d.mode, MixMode::Single);
        assert_eq!(d.reason, MixReason::SingleCapable);
        assert_eq!(d.alpha, 0.0);
    }

    #[test]
    fn blend_only_on_demonstrated_need() {
        let p = MixingPolicy::default();
        // Cross-domain alone triggers blend.
        let d = p.decide(&sig(0.9, 0.1, 1.0), 0);
        assert_eq!(d.mode, MixMode::Blend);
        assert_eq!(d.reason, MixReason::CrossDomain);
        // Low confidence + high energy triggers blend.
        let d = p.decide(&sig(0.1, 0.9, 0.0), 0);
        assert_eq!(d.mode, MixMode::Blend);
        // Moderate signals stay single.
        let d = p.decide(&sig(0.6, 0.4, 0.0), 0);
        assert_eq!(d.mode, MixMode::Single);
    }

    #[test]
    fn alpha_scales_with_need_and_caps() {
        let p = MixingPolicy::default();
        let mild = p.decide(&sig(0.3, 0.6, 0.6), 0);
        let extreme = p.decide(&sig(0.0, 1.0, 1.0), 0);
        assert_eq!(mild.mode, MixMode::Blend);
        assert!(mild.alpha > 0.0 && mild.alpha < extreme.alpha);
        assert!(extreme.alpha <= p.alpha_max + 1e-6);
    }

    #[test]
    fn budget_blocks_blend() {
        let mut p = MixingPolicy::default();
        p.active_byte_cap = 100;
        let d = p.decide(&sig(0.0, 1.0, 1.0), 101);
        assert_eq!(d.mode, MixMode::Single);
        assert_eq!(d.reason, MixReason::BudgetBlocked);
        let d = p.decide(&sig(0.0, 1.0, 1.0), 100);
        assert_eq!(d.mode, MixMode::Blend);
    }

    #[test]
    fn run_single_passes_verifier_no_blend() {
        let mut p = MixingPolicy::default();
        let mut blend_runs = 0;
        let out = p.run(
            &sig(0.9, 0.1, 0.0),
            0,
            || "single-answer",
            |_| {
                blend_runs += 1;
                "blend-answer"
            },
            |_| 0.95,
        );
        assert_eq!(out.value, "single-answer");
        assert_eq!(out.mode, MixMode::Single);
        assert_eq!(out.runs, 1);
        assert_eq!(blend_runs, 0);
        assert_eq!(p.stats.single_served, 1);
        assert!(p.suppression(0) > 0.0, "suppression prior strengthens");
    }

    #[test]
    fn run_verifier_failure_rescues_with_blend() {
        let mut p = MixingPolicy::default();
        let out = p.run(
            &sig(0.9, 0.1, 0.0),
            0,
            || "weak",
            |_| "strong",
            |v| if *v == "strong" { 0.9 } else { 0.3 },
        );
        assert_eq!(out.value, "strong");
        assert_eq!(out.mode, MixMode::Blend);
        assert_eq!(out.reason, MixReason::VerifierRescue);
        assert_eq!(out.runs, 2);
        assert_eq!(p.stats.blend_rescue, 1);
    }

    #[test]
    fn run_blend_never_degrades() {
        let mut p = MixingPolicy::default();
        let out = p.run(
            &sig(0.9, 0.1, 0.0),
            0,
            || "mediocre",
            |_| "worse",
            |v| if *v == "worse" { 0.1 } else { 0.5 },
        );
        assert_eq!(out.value, "mediocre");
        assert_eq!(out.mode, MixMode::Single);
        assert_eq!(p.stats.blend_rejected_worse, 1);
    }

    #[test]
    fn run_direct_blend_skips_single() {
        let mut p = MixingPolicy::default();
        let mut single_runs = 0;
        let out = p.run(
            &sig(0.2, 0.8, 1.0),
            0,
            || {
                single_runs += 1;
                "single"
            },
            |alpha| {
                assert!(alpha > 0.0);
                "blend"
            },
            |_| 0.9,
        );
        assert_eq!(out.value, "blend");
        assert_eq!(single_runs, 0);
        assert_eq!(p.stats.blend_direct, 1);
    }

    #[test]
    fn run_low_verifier_direct_blend_falls_back_to_single() {
        let mut p = MixingPolicy::default();
        let out = p.run(
            &sig(0.2, 0.8, 1.0),
            0,
            || "single",
            |_| "blend",
            |value| if *value == "blend" { 0.3 } else { 0.9 },
        );
        assert_eq!(out.value, "single");
        assert_eq!(out.mode, MixMode::Single);
        assert_eq!(out.verifier_score, Some(0.9));
        assert_eq!(out.runs, 2);
        assert_eq!(p.stats.blend_direct, 1);
        assert_eq!(p.stats.blend_served, 0);
        assert_eq!(p.stats.blend_rejected_worse, 1);
        assert_eq!(p.stats.single_served, 1);
    }

    #[test]
    fn suppression_prior_learns_single_suffices() {
        let mut p = MixingPolicy::default();
        // Borderline signals: blends before learning.
        let s = sig(0.35, 0.55, 0.0);
        let before = p.decide(&s, 0);
        // Repeated single successes in this bucket suppress blending.
        for _ in 0..60 {
            p.observe(0, true, false);
        }
        assert!(p.suppression(0) > 0.9);
        let after = p.decide(&s, 0);
        assert!(after.need < before.need);
        assert_eq!(after.mode, MixMode::Single);
        // But strongly cross-domain still blends despite suppression.
        let cross = p.decide(&sig(0.35, 0.55, 1.0), 0);
        assert_eq!(cross.mode, MixMode::Blend);
        // Blend wins erode suppression.
        for _ in 0..60 {
            p.observe(0, false, true);
        }
        assert!(p.suppression(0) < 0.1);
    }

    #[test]
    fn conductor_plan_single_is_pure() {
        let p = MixingPolicy::default();
        let plan = p.conductor_plan(&sig(0.95, 0.05, 0.0), 0);
        assert_eq!(plan.mode, MixMode::Single);
        assert_eq!(plan.alpha, 0.0);
        assert_eq!(plan.mix_layer_fraction, 0.0);
        let plan = p.conductor_plan(&sig(0.0, 1.0, 1.0), 0);
        assert_eq!(plan.mode, MixMode::Blend);
        assert!(plan.mix_layer_fraction > 0.9);
        assert!(plan.alpha <= p.alpha_max + 1e-6);
    }

    #[test]
    fn cross_domain_heuristic() {
        assert_eq!(cross_domain_score("write rust code for a function"), 0.0);
        assert!(
            cross_domain_score("write rust code to compute patient dose from the equation") >= 0.6
        );
        assert_eq!(cross_domain_score("hello there"), 0.0);
    }

    #[test]
    fn cross_domain_keywords_match_whole_tokens() {
        assert_eq!(cross_domain_score("rapid poem"), 0.0);
        assert_eq!(cross_domain_score("syntax dose"), 0.0);
        assert!(cross_domain_score("code patient dose") >= 0.6);
    }

    #[test]
    fn stats_blend_share() {
        let mut p = MixingPolicy::default();
        for _ in 0..9 {
            p.run(&sig(0.9, 0.1, 0.0), 0, || "s", |_| "b", |_| 0.95);
        }
        p.run(&sig(0.0, 1.0, 1.0), 0, || "s", |_| "b", |_| 0.9);
        assert_eq!(p.stats.total(), 10);
        assert!((p.stats.blend_share() - 0.1).abs() < 1e-6);
        assert!(p.stats.panel_line().contains("10.0% blend"));
    }
}
