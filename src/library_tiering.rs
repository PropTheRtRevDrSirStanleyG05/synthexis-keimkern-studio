//! Library tiering: delta-vs-flagship accounting + hot/cold manifest.
//!
//! Standalone (no crate deps), test with
//! `rustc --test src/library_tiering.rs`. Python planner that feeds it real
//! enumeration data: tools/seedify_library_plan.py. Design + measured
//! numbers: docs/seedify-library-tiering.md.
//!
//! Rules encoded here (measured in docs/seedify-compression-v3.md):
//! - XOR delta pays only for same-geometry shared-base forks (0.84).
//!   Retrained generations measure 0.92-0.99: reported, never recommended.
//! - Different-size siblings cannot XOR at all (tensor shapes differ).
//! - Nothing is deleted: cold archive keeps every original; functional
//!   merging (distillation into frontier/native experts) only decides
//!   what is HOT. Heretic/unknown-source/native originals are must-keep;
//!   known official sources are re-downloadable (seed form still archived).

pub const ENTROPY_FACTOR: f64 = 0.910;
pub const FORK_DELTA_FACTOR: f64 = 0.84;
pub const RETRAINED_DELTA_FACTOR: f64 = 0.95; // mid of measured 0.92..0.99

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation {
    TrueFork,
    Retrained,
    DifferentGeometry,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColdClass {
    MustKeep,
    RedownloadableSource,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub family: String,
    pub raw_gb: f64, // seed GB @3bpw, or native GB for native models
    pub native: bool,
    pub frontier: bool,
    pub niche: bool,
    pub heretic: bool,
    pub source_known: bool,
    pub delta_base: Option<String>,
    pub relation: Relation,
}

impl Entry {
    pub fn entropy_gb(&self) -> f64 {
        self.raw_gb * ENTROPY_FACTOR
    }
    /// Stored GB after delta (only recommended deltas applied).
    pub fn stored_gb(&self) -> f64 {
        match self.relation {
            Relation::TrueFork if self.delta_base.is_some() => {
                self.entropy_gb() * FORK_DELTA_FACTOR
            }
            _ => self.entropy_gb(),
        }
    }
    pub fn delta_saved_gb(&self) -> f64 {
        self.entropy_gb() - self.stored_gb()
    }
    pub fn cold_class(&self) -> ColdClass {
        if self.native || self.heretic || !self.source_known {
            ColdClass::MustKeep
        } else {
            ColdClass::RedownloadableSource
        }
    }
    fn hot_value(&self) -> f64 {
        let base = if self.native {
            100.0
        } else if self.frontier {
            90.0
        } else if self.niche {
            70.0
        } else if self.raw_gb < 0.7 {
            60.0
        } else {
            40.0
        };
        base + (2.0 / self.raw_gb.max(0.05)).min(20.0)
    }
}

#[derive(Clone, Debug, Default)]
pub struct TierManifest {
    pub hot: Vec<String>,
    pub cold: Vec<String>,
    pub hot_gb: f64,
    pub cold_gb: f64,
    pub cold_must_keep_gb: f64,
    pub cold_redownloadable_gb: f64,
    pub delta_saved_gb: f64,
}

/// Phased hot fill: native first, frontier (input order = ceiling-first)
/// until 70% of budget, then niche/edge by value density (family cap 3),
/// then leftover fill. Everything not hot is cold; nothing is dropped.
pub fn tier(entries: &[Entry], budget_gb: f64) -> TierManifest {
    let mut used = 0.0f64;
    let mut hot_idx: Vec<usize> = Vec::new();
    let try_take = |i: usize,
                    cap: f64,
                    hot_idx: &mut Vec<usize>,
                    used: &mut f64,
                    fam: &mut std::collections::HashMap<String, usize>| {
        let e = &entries[i];
        if !hot_idx.contains(&i) && *used + e.stored_gb() <= cap {
            hot_idx.push(i);
            *used += e.stored_gb();
            *fam.entry(e.family.clone()).or_default() += 1;
            true
        } else {
            false
        }
    };
    let mut fam2: std::collections::HashMap<String, usize> = Default::default();
    for i in 0..entries.len() {
        if entries[i].native {
            try_take(i, budget_gb, &mut hot_idx, &mut used, &mut fam2);
        }
    }
    for i in 0..entries.len() {
        if entries[i].frontier {
            try_take(i, 0.70 * budget_gb, &mut hot_idx, &mut used, &mut fam2);
        }
    }
    let mut rest: Vec<usize> = (0..entries.len())
        .filter(|i| !hot_idx.contains(i))
        .collect();
    rest.sort_by(|&a, &b| {
        let da = entries[a].hot_value() / (0.3 + entries[a].stored_gb());
        let db = entries[b].hot_value() / (0.3 + entries[b].stored_gb());
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });
    for &i in &rest {
        if fam2.get(&entries[i].family).copied().unwrap_or(0) < 3 {
            try_take(i, budget_gb, &mut hot_idx, &mut used, &mut fam2);
        }
    }
    for &i in &rest {
        try_take(i, budget_gb, &mut hot_idx, &mut used, &mut fam2);
    }

    let mut m = TierManifest {
        hot_gb: used,
        ..Default::default()
    };
    for (i, e) in entries.iter().enumerate() {
        m.delta_saved_gb += e.delta_saved_gb();
        if hot_idx.contains(&i) {
            m.hot.push(e.name.clone());
        } else {
            m.cold.push(e.name.clone());
            m.cold_gb += e.stored_gb();
            match e.cold_class() {
                ColdClass::MustKeep => m.cold_must_keep_gb += e.stored_gb(),
                ColdClass::RedownloadableSource => m.cold_redownloadable_gb += e.stored_gb(),
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e(name: &str, fam: &str, gb: f64) -> Entry {
        Entry {
            name: name.into(),
            family: fam.into(),
            raw_gb: gb,
            native: false,
            frontier: false,
            niche: false,
            heretic: false,
            source_known: true,
            delta_base: None,
            relation: Relation::DifferentGeometry,
        }
    }
    #[test]
    fn fork_delta_only_when_recommended() {
        let mut fork = e("sib", "F", 10.0);
        fork.relation = Relation::TrueFork;
        fork.delta_base = Some("base".into());
        assert!((fork.stored_gb() - 10.0 * 0.910 * 0.84).abs() < 1e-9);
        let mut retrained = e("gen2", "F", 10.0);
        retrained.relation = Relation::Retrained;
        retrained.delta_base = Some("gen1".into());
        assert!((retrained.stored_gb() - 9.10).abs() < 1e-9); // not applied
    }
    #[test]
    fn cold_class_rules() {
        let mut h = e("heretic", "F", 1.0);
        h.heretic = true;
        assert_eq!(h.cold_class(), ColdClass::MustKeep);
        let mut u = e("unknown", "F", 1.0);
        u.source_known = false;
        assert_eq!(u.cold_class(), ColdClass::MustKeep);
        assert_eq!(
            e("official", "F", 1.0).cold_class(),
            ColdClass::RedownloadableSource
        );
    }
    #[test]
    fn tier_keeps_everything_and_respects_budget() {
        let mut nat = e("native", "N", 5.0);
        nat.native = true;
        let mut fr = e("frontier", "Q", 13.0);
        fr.frontier = true;
        let entries = vec![nat, fr, e("niche-a", "A", 3.0), e("big-generic", "B", 40.0)];
        let m = tier(&entries, 20.0);
        assert!(m.hot_gb <= 20.0);
        assert_eq!(m.hot.len() + m.cold.len(), entries.len());
        assert!(m.hot.contains(&"native".to_string()));
        assert!((m.cold_must_keep_gb + m.cold_redownloadable_gb - m.cold_gb).abs() < 1e-9);
    }
}
