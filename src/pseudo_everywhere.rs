//! Pseudo-AI everywhere: unified tier attribution/stats across every
//! surface, plus the deterministic mechanisms the audit found missing
//! (code transforms, memory QA, cost-aware routing, seedify/training
//! advisors, agent checklists). Existing tiers live in pseudo_ai.rs
//! (symbolic/BM25/oracles), conversational.rs, pseudo_tools.rs,
//! cascade.rs, lowram_coding.rs, agent_memory.rs, mixing_policy.rs;
//! this module is the common accounting + gap fill, not a duplicate.
//! Stanley 2026-12-12: most advanced hybrid Pseudo-AI/Real-AI engine;
//! pseudo tiers are part of Orion-Synthexis combined intelligence.

use std::collections::HashMap;

// ---------- unified attribution / stats ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Surface {
    Chat,
    Code,
    Tools,
    Search,
    Memory,
    Routing,
    Seedify,
    Training,
    Gui,
    Api,
    Agents,
}
impl Surface {
    pub fn name(self) -> &'static str {
        match self {
            Surface::Chat => "chat",
            Surface::Code => "code",
            Surface::Tools => "tools",
            Surface::Search => "search",
            Surface::Memory => "memory",
            Surface::Routing => "routing",
            Surface::Seedify => "seedify",
            Surface::Training => "training",
            Surface::Gui => "gui",
            Surface::Api => "api",
            Surface::Agents => "agents",
        }
    }
    pub const ALL: [Surface; 11] = [
        Surface::Chat,
        Surface::Code,
        Surface::Tools,
        Surface::Search,
        Surface::Memory,
        Surface::Routing,
        Surface::Seedify,
        Surface::Training,
        Surface::Gui,
        Surface::Api,
        Surface::Agents,
    ];
}

/// One attribution record, same shape the API returns per response.
#[derive(Clone, Debug)]
pub struct Attribution {
    pub surface: Surface,
    pub tier: &'static str, // cache|rules|pseudo-ai|conversational|ngram|hdc|retrieval|keimkern-core|orion-synthexis
    pub mechanism: String,
    pub confidence: Option<f32>,
    pub expert_wakes: u64, // 0 for every pseudo tier
    pub resident_bytes: usize,
    pub latency_us: u64,
}
impl Attribution {
    pub fn pseudo(
        surface: Surface,
        mechanism: &str,
        confidence: f32,
        resident_bytes: usize,
    ) -> Self {
        Attribution {
            surface,
            tier: "pseudo-ai",
            mechanism: mechanism.into(),
            confidence: Some(confidence),
            expert_wakes: 0,
            resident_bytes,
            latency_us: 0,
        }
    }
    pub fn json(&self) -> String {
        let conf = self
            .confidence
            .map(|c| format!("{c:.3}"))
            .unwrap_or_else(|| "null".into());
        format!("{{\"service\":\"orion-synthexis\",\"surface\":\"{}\",\"tier\":\"{}\",\"mechanism\":\"{}\",\"confidence\":{},\"expert_wakes\":{},\"resident_bytes\":{},\"latency_us\":{}}}",
            self.surface.name(), self.tier, self.mechanism.replace('"', "'"), conf,
            self.expert_wakes, self.resident_bytes, self.latency_us)
    }
}

#[derive(Clone, Debug, Default)]
pub struct SurfaceStats {
    pub requests: u64,
    pub pseudo_resolved: u64,
    pub expert_wakes: u64,
    pub wakes_saved: u64,
    pub latency_us_total: u64,
}

#[derive(Default)]
pub struct TierRegistry {
    pub by_surface: HashMap<Surface, SurfaceStats>,
    pub by_mechanism: HashMap<String, u64>,
    pub by_tier: HashMap<&'static str, u64>,
}
impl TierRegistry {
    pub fn record(&mut self, a: &Attribution) {
        let s = self.by_surface.entry(a.surface).or_default();
        s.requests += 1;
        s.expert_wakes += a.expert_wakes;
        s.latency_us_total += a.latency_us;
        if a.expert_wakes == 0 {
            s.pseudo_resolved += 1;
            s.wakes_saved += 1;
        }
        *self.by_mechanism.entry(a.mechanism.clone()).or_insert(0) += 1;
        *self.by_tier.entry(a.tier).or_insert(0) += 1;
    }
    pub fn coverage(&self, surface: Surface) -> f32 {
        self.by_surface
            .get(&surface)
            .map(|s| {
                if s.requests == 0 {
                    0.0
                } else {
                    s.pseudo_resolved as f32 / s.requests as f32
                }
            })
            .unwrap_or(0.0)
    }
    pub fn total_wakes_saved(&self) -> u64 {
        self.by_surface.values().map(|s| s.wakes_saved).sum()
    }
    pub fn markdown(&self) -> String {
        let mut out = String::from("| Surface | Requests | Pseudo-resolved | Coverage | Expert wakes | Wakes saved |\n|---|---:|---:|---:|---:|---:|\n");
        for s in Surface::ALL {
            let st = self.by_surface.get(&s).cloned().unwrap_or_default();
            out += &format!(
                "| {} | {} | {} | {:.1}% | {} | {} |\n",
                s.name(),
                st.requests,
                st.pseudo_resolved,
                self.coverage(s) * 100.0,
                st.expert_wakes,
                st.wakes_saved
            );
        }
        out
    }
    /// GUI panel text (integration renders this; no generation involved).
    pub fn panel_text(&self) -> String {
        format!(
            "Orion-Synthexis hybrid tiers: {} expert wakes saved, {} mechanisms used",
            self.total_wakes_saved(),
            self.by_mechanism.len()
        )
    }
}

// ---------- code surface (gap fill) ----------

/// Sort/dedupe contiguous `use`/`import` lines alphabetically.
pub fn sort_imports(code: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut block: Vec<&str> = Vec::new();
    let flush = |block: &mut Vec<&str>, out: &mut Vec<String>| {
        block.sort();
        block.dedup();
        out.extend(block.iter().map(|s| s.to_string()));
        block.clear();
    };
    for line in code.lines() {
        let t = line.trim_start();
        if t.starts_with("use ") || t.starts_with("import ") || t.starts_with("from ") {
            block.push(line);
        } else {
            flush(&mut block, &mut out);
            out.push(line.to_string());
        }
    }
    flush(&mut block, &mut out);
    out.join("\n")
}

/// Word-boundary identifier rename (deterministic refactor primitive).
pub fn rename_identifier(code: &str, old: &str, new: &str) -> (String, usize) {
    let mut out = String::with_capacity(code.len());
    let mut count = 0;
    let bytes = code.as_bytes();
    let mut i = 0;
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    while i < bytes.len() {
        if code[i..].starts_with(old)
            && (i == 0 || !ident(bytes[i - 1]))
            && (i + old.len() >= bytes.len() || !ident(bytes[i + old.len()]))
        {
            out.push_str(new);
            i += old.len();
            count += 1;
        } else {
            let ch = code[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    (out, count)
}

/// Boilerplate skeletons: exact templates, zero generation.
pub fn boilerplate(kind: &str, name: &str) -> Option<String> {
    Some(match kind {
        "rust-fn" => format!("pub fn {name}() {{\n    todo!()\n}}"),
        "rust-test" => format!("#[test]\nfn {name}() {{\n    assert!(true);\n}}"),
        "rust-struct" => format!("#[derive(Clone, Debug, Default)]\npub struct {name} {{\n}}"),
        "py-fn" => format!("def {name}():\n    raise NotImplementedError"),
        "py-test" => format!("def test_{name}():\n    assert True"),
        _ => return None,
    })
}

/// Common compiler/runtime error explanations (lookup, not generation).
pub fn explain_error(text: &str) -> Option<&'static str> {
    let t = text.to_lowercase();
    let table: &[(&str, &str)] = &[
        ("borrow of moved value", "Value was moved earlier; clone it, borrow it, or reorder uses."),
        ("cannot borrow as mutable", "Two mutable borrows overlap; scope one borrow or split the struct fields."),
        ("mismatched types", "Expected and found types differ; convert explicitly or fix the annotation."),
        ("no module named", "Import target not installed or not on path; check spelling and environment."),
        ("segmentation fault", "Invalid memory access; check null/dangling pointers and buffer bounds."),
        ("disk quota exceeded", "Quota binds before df free space; reclaim scratch/caches, guard downloads."),
        ("connection refused", "Service not listening or transient network burst; retry with backoff, verify endpoint."),
        ("out of memory", "Resident set exceeded RAM; stream/chunk work, drop retained buffers, reduce batch."),
    ];
    table.iter().find(|(k, _)| t.contains(k)).map(|(_, v)| *v)
}

/// Regex sanity: balanced groups/classes + common-catastrophe warning.
pub fn regex_check(pattern: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let mut depth = 0i32;
    let mut in_class = false;
    let mut esc = false;
    for c in pattern.chars() {
        if esc {
            esc = false;
            continue;
        }
        match c {
            '\\' => esc = true,
            '[' => in_class = true,
            ']' => in_class = false,
            '(' if !in_class => depth += 1,
            ')' if !in_class => depth -= 1,
            _ => {}
        }
    }
    if depth != 0 {
        issues.push(format!("unbalanced parentheses: depth {depth}"));
    }
    if in_class {
        issues.push("unclosed character class".into());
    }
    if pattern.contains("(.+)+") || pattern.contains("(.*)*") {
        issues.push("nested quantifier: catastrophic backtracking risk".into());
    }
    issues
}

// ---------- memory surface (gap fill) ----------

#[derive(Clone, Debug)]
pub struct Fact {
    pub key: String,
    pub value: String,
    pub expires_day: Option<i64>,
}

#[derive(Default)]
pub struct FactStore {
    pub facts: Vec<Fact>,
}
impl FactStore {
    /// Insert with dedupe; returns Some(contradiction) when same key, new value.
    pub fn put(&mut self, key: &str, value: &str, expires_day: Option<i64>) -> Option<String> {
        let k = key.trim().to_lowercase();
        if let Some(f) = self.facts.iter_mut().find(|f| f.key == k) {
            if f.value == value {
                return None;
            }
            let old = std::mem::replace(&mut f.value, value.to_string());
            f.expires_day = expires_day;
            return Some(format!("contradiction: {k} was '{old}', now '{value}'"));
        }
        self.facts.push(Fact {
            key: k,
            value: value.into(),
            expires_day,
        });
        None
    }
    pub fn get(&self, key: &str, today_day: i64) -> Option<&str> {
        let k = key.trim().to_lowercase();
        self.facts
            .iter()
            .find(|f| f.key == k && f.expires_day.map(|e| today_day <= e).unwrap_or(true))
            .map(|f| f.value.as_str())
    }
    pub fn prune_expired(&mut self, today_day: i64) -> usize {
        let before = self.facts.len();
        self.facts
            .retain(|f| f.expires_day.map(|e| today_day <= e).unwrap_or(true));
        before - self.facts.len()
    }
    pub fn resident_bytes(&self) -> usize {
        self.facts
            .iter()
            .map(|f| f.key.len() + f.value.len() + 16)
            .sum()
    }
}

// ---------- routing surface (gap fill) ----------

/// Cost-aware tier choice: cheapest tier whose confidence clears the bar.
/// Costs are relative (resident bytes / latency proxy); expert is last.
pub fn route_cheapest(candidates: &[(&'static str, f32, usize)], bar: f32) -> Option<&'static str> {
    candidates
        .iter()
        .filter(|(_, conf, _)| *conf >= bar)
        .min_by_key(|(_, _, cost)| *cost)
        .map(|(tier, _, _)| *tier)
}

// ---------- seedify surface (gap fill) ----------

/// Deterministic tier recommendation per Stanley's policy:
/// native binary/ternary seeded at native bpw; flagship/teacher
/// entropy-4bit+G128; bulk archive seed quality_3bpw_v2. Source quant
/// Q4 acceptable only for archive (double-quant), flagship needs Q6+.
pub fn seedify_recommend(
    native_lowbit: bool,
    flagship: bool,
    source_quant: &str,
) -> (&'static str, Option<&'static str>) {
    if native_lowbit {
        return ("native-bpw", None);
    }
    if flagship {
        let warn = if matches!(source_quant, "Q4_K_M" | "Q4_0" | "Q5_K_M") {
            Some("source quant below Q6: double-quant risk for flagship tier, prefer Q6/Q8 source")
        } else {
            None
        };
        ("flagship entropy4-g128", warn)
    } else {
        ("archive quality_3bpw_v2", None)
    }
}

/// Sensitivity allocation heuristic: MLP > embedding > attention
/// (measured ordering); returns bpw per class at a target average.
pub fn sensitivity_bpw(target_avg: f32) -> (f32, f32, f32) {
    // (mlp, embedding, attention), mean-preserving spread
    (
        (target_avg + 0.4).min(6.0),
        target_avg,
        (target_avg - 0.4).max(1.0),
    )
}

// ---------- training surface (gap fill) ----------

fn shingles(text: &str) -> std::collections::HashSet<String> {
    let w: Vec<&str> = text.split_whitespace().collect();
    if w.len() < 3 {
        return w.iter().map(|s| s.to_string()).collect();
    }
    w.windows(3).map(|t| t.join(" ")).collect()
}

/// Exact + near-duplicate dataset dedupe (shingle Jaccard >= threshold).
pub fn dedupe_dataset(docs: &[String], threshold: f32) -> (Vec<usize>, usize) {
    let mut keep: Vec<usize> = Vec::new();
    let mut sets: Vec<std::collections::HashSet<String>> = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        let s = shingles(&d.to_lowercase());
        let dup = sets.iter().any(|k| {
            let inter = s.intersection(k).count() as f32;
            let union = s.union(k).count() as f32;
            union > 0.0 && inter / union >= threshold
        });
        if !dup {
            keep.push(i);
            sets.push(s);
        }
    }
    let removed = docs.len() - keep.len();
    (keep, removed)
}

/// Refusal-pattern audit (uncensored-only blends): flag, never silently drop.
pub fn refusal_audit(docs: &[String]) -> Vec<usize> {
    let pats = [
        "i can't help",
        "i cannot help",
        "i'm sorry, but",
        "as an ai",
        "i must decline",
        "against my guidelines",
        "i am unable to",
    ];
    docs.iter()
        .enumerate()
        .filter(|(_, d)| {
            let l = d.to_lowercase();
            pats.iter().any(|p| l.contains(p))
        })
        .map(|(i, _)| i)
        .collect()
}

/// Curriculum order: short/simple first (length + rare-char difficulty proxy).
pub fn curriculum_order(docs: &[String]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..docs.len()).collect();
    idx.sort_by_key(|&i| {
        let d = &docs[i];
        d.len()
            + d.chars()
                .filter(|c| !c.is_ascii_alphanumeric() && !c.is_whitespace())
                .count()
                * 4
    });
    idx
}

// ---------- agents surface (gap fill) ----------

#[derive(Clone, Debug)]
pub struct Checklist {
    pub items: Vec<(String, bool)>,
}
impl Checklist {
    pub fn from_template(kind: &str) -> Option<Self> {
        let items: &[&str] = match kind {
            "bugfix" => &[
                "reproduce",
                "locate cause",
                "patch",
                "run tests",
                "verify no regression",
            ],
            "feature" => &["spec", "implement", "tests", "docs", "verify live path"],
            "release" => &[
                "tests green",
                "changelog",
                "version bump",
                "package",
                "publish approval",
            ],
            _ => return None,
        };
        Some(Checklist {
            items: items.iter().map(|s| (s.to_string(), false)).collect(),
        })
    }
    pub fn complete(&mut self, name: &str) -> bool {
        if let Some(it) = self.items.iter_mut().find(|(n, _)| n == name) {
            it.1 = true;
            true
        } else {
            false
        }
    }
    pub fn progress(&self) -> (usize, usize) {
        (
            self.items.iter().filter(|(_, d)| *d).count(),
            self.items.len(),
        )
    }
    pub fn next(&self) -> Option<&str> {
        self.items.iter().find(|(_, d)| !d).map(|(n, _)| n.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registry_attribution() {
        let mut r = TierRegistry::default();
        r.record(&Attribution::pseudo(
            Surface::Chat,
            "symbolic-math",
            1.0,
            1024,
        ));
        r.record(&Attribution {
            surface: Surface::Chat,
            tier: "orion-synthexis",
            mechanism: "generated".into(),
            confidence: None,
            expert_wakes: 1,
            resident_bytes: 1 << 30,
            latency_us: 5000,
        });
        assert_eq!(r.coverage(Surface::Chat), 0.5);
        assert_eq!(r.total_wakes_saved(), 1);
        assert!(Attribution::pseudo(Surface::Api, "bm25", 0.9, 10)
            .json()
            .contains("\"expert_wakes\":0"));
        assert!(r.markdown().contains("| chat | 2 | 1 |"));
    }
    #[test]
    fn code_transforms() {
        assert_eq!(
            sort_imports("use b;\nuse a;\nuse a;\nfn x() {}"),
            "use a;\nuse b;\nfn x() {}"
        );
        let (out, n) = rename_identifier("foo + foobar + foo", "foo", "bar");
        assert_eq!((out.as_str(), n), ("bar + foobar + bar", 2));
        assert!(boilerplate("rust-test", "works")
            .unwrap()
            .contains("#[test]"));
        assert!(explain_error("error: borrow of moved value").is_some());
        assert_eq!(regex_check("(.+)+").len(), 1);
        assert!(regex_check("^[a-z]+$").is_empty());
    }
    #[test]
    fn memory_facts() {
        let mut s = FactStore::default();
        assert!(s.put("Capital", "Paris", None).is_none());
        assert!(s.put("capital", "Paris", None).is_none()); // dedupe
        assert!(s
            .put("capital", "Lyon", None)
            .unwrap()
            .contains("contradiction"));
        s.put("temp", "x", Some(10));
        assert_eq!(s.get("temp", 11), None);
        assert_eq!(s.prune_expired(11), 1);
    }
    #[test]
    fn routing_seedify() {
        assert_eq!(
            route_cheapest(&[("expert", 0.99, 1_000_000), ("pseudo-ai", 0.9, 100)], 0.8),
            Some("pseudo-ai")
        );
        assert_eq!(route_cheapest(&[("pseudo-ai", 0.5, 100)], 0.8), None);
        assert_eq!(seedify_recommend(true, true, "Q1_0").0, "native-bpw");
        assert!(seedify_recommend(false, true, "Q4_K_M").1.is_some());
        assert_eq!(
            seedify_recommend(false, false, "Q4_K_M").0,
            "archive quality_3bpw_v2"
        );
        let (m, e, a) = sensitivity_bpw(3.24);
        assert!(m > e && e > a);
    }
    #[test]
    fn training_agents() {
        let docs = vec![
            "the quick brown fox jumps".into(),
            "the quick brown fox jumps".into(),
            "completely different text here now".into(),
            "I can't help with that".into(),
        ];
        let (keep, removed) = dedupe_dataset(&docs, 0.8);
        assert_eq!((keep.len(), removed), (3, 1));
        assert_eq!(refusal_audit(&docs), vec![3]);
        assert_eq!(curriculum_order(&docs).len(), 4);
        let mut c = Checklist::from_template("bugfix").unwrap();
        assert_eq!(c.next(), Some("reproduce"));
        assert!(c.complete("reproduce"));
        assert_eq!(c.progress(), (1, 5));
    }
}
