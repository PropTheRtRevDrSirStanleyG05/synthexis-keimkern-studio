//! In-app evaluation harness: one-click benchmark of the exact
//! library/budget the selector would use, plus held-out task scoring.
//!
//! What a run measures (and what it does not):
//! - Budget accounting per (budget, active-cap) point: backbone,
//!   layers selected, working-set seed bytes vs budget, active params
//!   vs cap. Invariant violations are reported, never hidden.
//! - Estimated tok/s per speed tier × stream method via
//!   combined::estimate_speed — ESTIMATES from tier bandwidth/compute
//!   assumptions, labeled as such in every report. They are not
//!   measured decode speed.
//! - Selector wall time (measured, µs/call over N iterations).
//! - Held-out exact-match per task family on eval/ tasks, scored from
//!   a predictor callback. RealPredictor scores its surface-conditioned
//!   pseudo/rule text as served; long-prose lead-ins can affect exact match.
//!   tool_call answers compare as parsed JSON;
//!   code_patch tasks are counted UNSCORED here (they need execution —
//!   eval/run_patch_harness.py — and string-matching a patch would be
//!   a fake metric). Mean NLL / perplexity are reported only when the
//!   predictor supplies per-task mean NLL.
//! - Predictor throughput (tasks/s, measured wall time).
//!
//! Output: JSON + markdown report files (write_report).
//!
//! Registered in lib.rs. `RealPredictor` (below) is the production
//! predictor: the same cascade order the Orion-Synthexis API serves
//! (rules -> pseudo-AI -> pseudo round-2 -> conversational -> greedy
//! KeimKern core generation), one isolated session per task so no
//! state leaks between held-out items. The exact-match cache tier is
//! deliberately omitted in eval: a repeat hit would measure
//! memoization, not the task. Seeded flagship experts are NOT in
//! this predictor (conductor adapters untrained; flagships paused
//! 2026-12-12) — tier attribution in the report says exactly which
//! tier answered each task, so nothing is dressed up as expert work.

use crate::cascade::rule_answer;
use crate::combined::{
    estimate_speed, select_capped, LayerRegistry, SpeedTier, StreamMethod, TIER_CPU_NVME,
    TIER_GPU_3070, TIER_PHONE,
};
use crate::conversational::ConversationalEngine;
use crate::keimkern::{
    eval_loss, eval_loss_fast, generate, load_checkpoint, KeimModel, Task as CoreTask, ROLE_CHAT,
    ROLE_CODE, ROLE_TOOL,
};
use crate::pseudo_ai::PseudoEngine;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalTask {
    pub id: String,
    pub family: String,
    pub prompt: String,
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub answer_json: Option<serde_json::Value>,
}

pub fn load_tasks(path: &Path) -> Result<Vec<EvalTask>, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut tasks = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        tasks.push(serde_json::from_str(line).map_err(|e| format!("task line: {e}"))?);
    }
    Ok(tasks)
}

/// One predictor output. `tier`/`mechanism` carry cascade
/// attribution when the predictor knows it (RealPredictor always
/// does); baselines leave them None.
#[derive(Clone, Debug, Default)]
pub struct Prediction {
    pub text: String,
    /// Mean NLL of the gold answer under the core, when computed.
    /// Scoring-only: never an input to generation.
    pub mean_nll: Option<f64>,
    pub tier: Option<String>,
    pub mechanism: Option<String>,
}
impl Prediction {
    pub fn text(text: String) -> Self {
        Prediction {
            text,
            ..Default::default()
        }
    }
    pub fn tiered(text: String, tier: &str, mechanism: &str) -> Self {
        Prediction {
            text,
            mean_nll: None,
            tier: Some(tier.to_string()),
            mechanism: Some(mechanism.to_string()),
        }
    }
}

/// Exact-match for one task. None = unscored by design (code_patch
/// needs execution; see module docs).
pub fn score_one(task: &EvalTask, output: &str) -> Option<bool> {
    match task.family.as_str() {
        "code_patch" => None,
        "tool_call" => {
            let got: Result<serde_json::Value, _> = serde_json::from_str(output.trim());
            match (got, &task.answer_json) {
                (Ok(g), Some(want)) => Some(&g == want),
                _ => Some(false),
            }
        }
        _ => Some(output.trim() == task.answer.trim()),
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FamilyScore {
    pub scored: usize,
    pub correct: usize,
    pub unscored: usize,
}
impl FamilyScore {
    pub fn exact_match(&self) -> Option<f64> {
        if self.scored == 0 {
            None
        } else {
            Some(self.correct as f64 / self.scored as f64)
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BudgetRow {
    pub budget_bytes: u64,
    pub active_cap_params: u64,
    pub role: String,
    pub backbone: Option<String>,
    pub layers_selected: usize,
    pub layers_total: usize,
    pub working_set_seed_bytes: u64,
    pub active_params: u64,
    pub peak_tile_bytes: u64,
    /// Estimated tok/s: tier name -> method -> tok/s (estimates).
    pub est_tok_per_s: BTreeMap<String, BTreeMap<String, f64>>,
    pub violations: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalReport {
    pub generated_unix: u64,
    pub predictor_label: String,
    pub library_models: usize,
    pub library_layers: usize,
    pub library_seed_bytes: u64,
    pub budget_rows: Vec<BudgetRow>,
    pub tasks: usize,
    pub per_family: BTreeMap<String, FamilyScore>,
    pub overall_exact_match: Option<f64>,
    pub mean_nll: Option<f64>,
    pub perplexity: Option<f64>,
    pub predictor_tasks_per_s: f64,
    /// Tasks answered per cascade tier (empty for baselines).
    #[serde(default)]
    pub predictor_tiers: BTreeMap<String, usize>,
    pub selector_us_per_call: f64,
    pub notes: Vec<String>,
}

pub struct EvalConfig {
    pub role: String,
    /// (budget_bytes, active_cap_params) points to benchmark.
    pub budget_points: Vec<(u64, u64)>,
    pub selector_iterations: usize,
}
impl Default for EvalConfig {
    fn default() -> Self {
        EvalConfig {
            role: "general".into(),
            // Stanley active cap 1-2B; budgets span phone->desktop.
            budget_points: vec![
                (512_000_000, 1_000_000_000),
                (1_000_000_000, 1_000_000_000),
                (2_000_000_000, 2_000_000_000),
                (4_000_000_000, 2_000_000_000),
                (8_000_000_000, 2_000_000_000),
            ],
            selector_iterations: 200,
        }
    }
}

const TIERS: [SpeedTier; 3] = [TIER_CPU_NVME, TIER_GPU_3070, TIER_PHONE];
const METHODS: [(&str, StreamMethod); 4] = [
    ("seeded-resident", StreamMethod::SeededResident),
    ("seeded-streamed", StreamMethod::SeededStreamed),
    ("directio-q4", StreamMethod::DirectIoQ4),
    ("directio-q8", StreamMethod::DirectIoQ8),
];

/// Run the full harness. `predictor` returns a Prediction per task;
/// label it honestly (e.g. "empty baseline", "oracle (gold answers)
/// — scoring sanity only", RealPredictor::label()).
pub fn run_eval(
    config: &EvalConfig,
    registry: &LayerRegistry,
    tasks: &[EvalTask],
    predictor_label: &str,
    predictor: &mut dyn FnMut(&EvalTask) -> Prediction,
) -> EvalReport {
    // Budget / selector accounting.
    let mut budget_rows = Vec::new();
    for &(budget, cap) in &config.budget_points {
        let sel = select_capped(registry, budget, &config.role, cap);
        let mut row = BudgetRow {
            budget_bytes: budget,
            active_cap_params: cap,
            role: config.role.clone(),
            backbone: None,
            layers_selected: 0,
            layers_total: 0,
            working_set_seed_bytes: 0,
            active_params: 0,
            peak_tile_bytes: 0,
            est_tok_per_s: BTreeMap::new(),
            violations: Vec::new(),
        };
        if let Some(sel) = sel {
            row.backbone = Some(sel.backbone.clone());
            row.layers_selected = sel.selected_layers.len();
            row.layers_total = registry
                .models
                .iter()
                .find(|m| m.name == sel.backbone)
                .map(|m| m.layers.len())
                .unwrap_or(0);
            row.working_set_seed_bytes = sel.working_set_seed_bytes;
            row.active_params = sel.active_params;
            row.peak_tile_bytes = sel.peak_tile_bytes;
            if sel.working_set_seed_bytes > budget {
                row.violations.push(format!(
                    "working set {} > budget {budget}",
                    sel.working_set_seed_bytes
                ));
            }
            if sel.active_params > cap {
                row.violations
                    .push(format!("active params {} > cap {cap}", sel.active_params));
            }
            for tier in &TIERS {
                let mut per_method = BTreeMap::new();
                for (name, method) in METHODS {
                    let hit = if method == StreamMethod::SeededResident {
                        1.0
                    } else {
                        0.0
                    };
                    let est = estimate_speed(tier, method, sel.active_params, hit);
                    per_method.insert(name.to_string(), est.tok_per_s);
                }
                row.est_tok_per_s.insert(tier.name.to_string(), per_method);
            }
        } else {
            row.violations
                .push("no backbone fits this budget/cap".into());
        }
        budget_rows.push(row);
    }

    // Selector wall time (measured).
    let selector_us_per_call = if config.selector_iterations > 0 {
        let (budget, cap) = config
            .budget_points
            .last()
            .copied()
            .unwrap_or((8_000_000_000, 2_000_000_000));
        let t0 = Instant::now();
        let mut sink = 0usize;
        for _ in 0..config.selector_iterations {
            if let Some(sel) = select_capped(registry, budget, &config.role, cap) {
                sink += sel.selected_layers.len();
            }
        }
        std::hint::black_box(sink);
        t0.elapsed().as_secs_f64() * 1e6 / config.selector_iterations as f64
    } else {
        0.0
    };

    // Held-out scoring.
    let mut per_family: BTreeMap<String, FamilyScore> = BTreeMap::new();
    let mut predictor_tiers: BTreeMap<String, usize> = BTreeMap::new();
    let (mut nll_sum, mut nll_n) = (0f64, 0usize);
    let t0 = Instant::now();
    for task in tasks {
        let pred = predictor(task);
        let (output, nll) = (pred.text, pred.mean_nll);
        if let Some(tier) = &pred.tier {
            *predictor_tiers.entry(tier.clone()).or_insert(0) += 1;
        }
        let fam = per_family.entry(task.family.clone()).or_default();
        match score_one(task, &output) {
            Some(true) => {
                fam.scored += 1;
                fam.correct += 1;
            }
            Some(false) => fam.scored += 1,
            None => fam.unscored += 1,
        }
        if let Some(n) = nll {
            if n.is_finite() && n >= 0.0 {
                nll_sum += n;
                nll_n += 1;
            }
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let (scored, correct) = per_family
        .values()
        .fold((0usize, 0usize), |(s, c), f| (s + f.scored, c + f.correct));
    let mean_nll = if nll_n > 0 {
        Some(nll_sum / nll_n as f64)
    } else {
        None
    };

    EvalReport {
        generated_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        predictor_label: predictor_label.to_string(),
        library_models: registry.models.len(),
        library_layers: registry.total_layers(),
        library_seed_bytes: registry.total_seed_bytes(),
        budget_rows,
        tasks: tasks.len(),
        per_family,
        overall_exact_match: if scored > 0 {
            Some(correct as f64 / scored as f64)
        } else {
            None
        },
        mean_nll,
        perplexity: mean_nll.map(|n| n.exp()),
        predictor_tasks_per_s: if elapsed > 0.0 {
            tasks.len() as f64 / elapsed
        } else {
            0.0
        },
        selector_us_per_call,
        predictor_tiers,
        notes: vec![
            "tok/s figures are tier-model ESTIMATES (combined::estimate_speed), not measured decode".into(),
            "code_patch tasks are unscored here; execution scoring is eval/run_patch_harness.py".into(),
            "procedural held-out tasks measure the procedural families, not general ability".into(),
        ],
    }
}

impl EvalReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# KeimKern evaluation report\n\n");
        out.push_str(&format!(
            "- Predictor: {}\n- Library: {} models, {} layers, {:.2} GB seeds\n\
             - Selector: {:.1} µs/call (measured)\n- Predictor throughput: {:.1} tasks/s (measured)\n",
            self.predictor_label,
            self.library_models,
            self.library_layers,
            self.library_seed_bytes as f64 / 1e9,
            self.selector_us_per_call,
            self.predictor_tasks_per_s
        ));
        out.push_str("\n## Budget accounting (exact selector) + estimated tok/s\n\n");
        out.push_str("| Budget GB | Active cap B | Backbone | Layers | Working set MB | Active B | Violations |\n|---|---|---|---|---|---|---|\n");
        for r in &self.budget_rows {
            out.push_str(&format!(
                "| {:.2} | {:.2} | {} | {}/{} | {:.1} | {:.3} | {} |\n",
                r.budget_bytes as f64 / 1e9,
                r.active_cap_params as f64 / 1e9,
                r.backbone.as_deref().unwrap_or("—"),
                r.layers_selected,
                r.layers_total,
                r.working_set_seed_bytes as f64 / 1e6,
                r.active_params as f64 / 1e9,
                if r.violations.is_empty() {
                    "none".into()
                } else {
                    r.violations.join("; ")
                },
            ));
        }
        if let Some(r) = self
            .budget_rows
            .iter()
            .rev()
            .find(|r| !r.est_tok_per_s.is_empty())
        {
            out.push_str(&format!(
                "\nEstimated tok/s at {:.2} GB budget / {:.3}B active (tier model, NOT measured):\n\n",
                r.budget_bytes as f64 / 1e9,
                r.active_params as f64 / 1e9
            ));
            out.push_str("| Tier | seeded-resident | seeded-streamed | directio-q4 | directio-q8 |\n|---|---|---|---|---|\n");
            for (tier, methods) in &r.est_tok_per_s {
                out.push_str(&format!(
                    "| {tier} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
                    methods.get("seeded-resident").unwrap_or(&0.0),
                    methods.get("seeded-streamed").unwrap_or(&0.0),
                    methods.get("directio-q4").unwrap_or(&0.0),
                    methods.get("directio-q8").unwrap_or(&0.0),
                ));
            }
        }
        out.push_str("\n## Held-out exact-match per family\n\n");
        out.push_str(
            "| Family | Scored | Correct | Exact-match | Unscored |\n|---|---|---|---|---|\n",
        );
        for (fam, s) in &self.per_family {
            out.push_str(&format!(
                "| {fam} | {} | {} | {} | {} |\n",
                s.scored,
                s.correct,
                s.exact_match()
                    .map(|x| format!("{:.3}", x))
                    .unwrap_or_else(|| "—".into()),
                s.unscored
            ));
        }
        if let Some(x) = self.overall_exact_match {
            out.push_str(&format!(
                "\nOverall exact-match (scored families): {x:.3}\n"
            ));
        }
        if !self.predictor_tiers.is_empty() {
            let tiers: Vec<String> = self
                .predictor_tiers
                .iter()
                .map(|(t, n)| format!("{t} {n}"))
                .collect();
            out.push_str(&format!(
                "\nAnswered by tier: {} (of {} tasks)\n",
                tiers.join(" · "),
                self.tasks
            ));
        }
        if let (Some(n), Some(p)) = (self.mean_nll, self.perplexity) {
            out.push_str(&format!("Mean NLL {n:.4} · perplexity {p:.2}\n"));
        }
        out.push_str("\n## Notes\n\n");
        for n in &self.notes {
            out.push_str(&format!("- {n}\n"));
        }
        out
    }
}

/// Write JSON + markdown into `dir`; returns both paths.
pub fn write_report(report: &EvalReport, dir: &Path) -> Result<(PathBuf, PathBuf), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    // Slug from predictor label: same-second runs (empty/oracle/real)
    // must not overwrite each other.
    let slug: String = report
        .predictor_label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .split('-')
        .filter(|w| !w.is_empty())
        .take(4)
        .collect::<Vec<_>>()
        .join("-");
    let json = dir.join(format!(
        "eval-report-{}-{}.json",
        report.generated_unix, slug
    ));
    let md = dir.join(format!("eval-report-{}-{}.md", report.generated_unix, slug));
    std::fs::write(&json, report.to_json()).map_err(|e| e.to_string())?;
    std::fs::write(&md, report.to_markdown()).map_err(|e| e.to_string())?;
    Ok((json, md))
}

// ------------------------------------------------------- real predictor
/// Production predictor: API cascade order (src/api.rs cascade_try)
/// with greedy core generation on escalation. Each task gets a
/// fresh conversational engine and fresh core state (isolation:
/// held-out items must not teach each other); pseudo engines are
/// the built-in deterministic sets, shared read-mostly like the API.
/// Cascade tiers see the prompt minus its trailing answer cue
/// ("Answer:" / "Tool call:" / "Replacement line:") — the cue is
/// eval scaffolding, not part of a user query — while the core
/// sees the prompt verbatim, exactly as keimkern::eval_tasks_exact
/// feeds it. Confidence bar 0.8 matches the API.
pub struct RealPredictor {
    model: KeimModel,
    checkpoint: String,
    pseudo: PseudoEngine,
    symbolic: crate::pseudo_more_symbolic::SymbolicEngine,
    conditioner: crate::pseudo_symbolic2::Symbolic2Engine,
    brain: crate::pseudo_brain::CentralExecutive,
    pub max_tokens: usize,
    /// Compute core gold-answer NLL per task (scoring-only).
    /// Default off: per-task eval_loss re-steps the prompt in the
    /// inference path; prefer batch_answer_nll (materializes once,
    /// token-weighted) and inject into the report.
    pub compute_nll: bool,
}

fn role_for_family(family: &str) -> usize {
    match family {
        "code_patch" => ROLE_CODE,
        "tool_call" => ROLE_TOOL,
        _ => ROLE_CHAT,
    }
}

fn condition_tier_prediction(
    conditioner: &crate::pseudo_symbolic2::Symbolic2Engine,
    brain: &mut crate::pseudo_brain::CentralExecutive,
    query: &str,
    prediction: &mut Prediction,
) {
    if matches!(prediction.tier.as_deref(),
        Some("pseudo-ai" | "rules" | "cache" | "conversational")) {
        let mechanism = prediction.mechanism.as_deref().unwrap_or("unknown").to_string();
        let conditioned = conditioner.condition_response(query, &prediction.text, &mechanism);
        prediction.text = brain.finalize_answer(query, &conditioned, &mechanism, 0.9).text;
    }
}

/// Strip one trailing answer-cue line, if present.
fn strip_answer_cue(prompt: &str) -> &str {
    let trimmed = prompt.trim_end();
    for cue in ["Answer:", "Tool call:", "Replacement line:"] {
        if let Some(head) = trimmed.strip_suffix(cue) {
            return head.trim_end();
        }
    }
    trimmed
}

impl RealPredictor {
    pub fn load(checkpoint: &str) -> Result<Self, String> {
        let model = load_checkpoint(checkpoint)
            .map_err(|e| format!("load checkpoint {checkpoint}: {e}"))?;
        if model.tokenizer.is_none() {
            return Err(format!("checkpoint {checkpoint} has no BPE tokenizer"));
        }
        let mut conditioner = crate::pseudo_symbolic2::Symbolic2Engine::new();
        if let Err(error) = conditioner.configure_deq_from_env() {
            eprintln!("ignoring invalid Pseudo-AI DEQ setting: {error}");
        }
        Ok(RealPredictor {
            model,
            checkpoint: checkpoint.to_string(),
            pseudo: PseudoEngine::with_builtins(),
            symbolic: crate::pseudo_more_symbolic::SymbolicEngine::new(),
            conditioner,
            brain: crate::pseudo_brain::CentralExecutive::new(),
            max_tokens: 64,
            compute_nll: false,
        })
    }
    pub fn label(&self) -> String {
        format!(
            "real cascade+core ({}; rules/pseudo/pseudo-more/conversational -> greedy core;              no cache, no seeded experts)",
            self.checkpoint
        )
    }
    fn core_nll(&self, task: &EvalTask) -> Option<f64> {
        if !self.compute_nll || task.answer.is_empty() {
            return None;
        }
        let tok = self.model.tokenizer.as_ref()?;
        let ex = CoreTask {
            family: "eval",
            prompt: task.prompt.clone(),
            answer: task.answer.clone(),
            role: role_for_family(&task.family),
        }
        .example(tok);
        let (loss, tokens) = eval_loss(&self.model, &[ex]);
        if tokens > 0 && loss.is_finite() {
            Some(loss)
        } else {
            None
        }
    }
    /// Token-weighted mean gold-answer NLL (nats/token) over tasks,
    /// batched via eval_loss_fast. Scoring-only.
    pub fn batch_answer_nll(&self, tasks: &[EvalTask]) -> Option<f64> {
        let tok = self.model.tokenizer.as_ref()?;
        let examples: Vec<_> = tasks
            .iter()
            .filter(|t| !t.answer.is_empty())
            .map(|t| {
                CoreTask {
                    family: "eval",
                    prompt: t.prompt.clone(),
                    answer: t.answer.clone(),
                    role: role_for_family(&t.family),
                }
                .example(tok)
            })
            .collect();
        if examples.is_empty() {
            return None;
        }
        let (loss, tokens) = eval_loss_fast(&self.model, &examples);
        if tokens > 0 && loss.is_finite() {
            Some(loss)
        } else {
            None
        }
    }
    pub fn predict(&mut self, task: &EvalTask) -> Prediction {
        let query = strip_answer_cue(&task.prompt);
        let mut pred = if let Some((text, conf)) = rule_answer(query) {
            let _ = conf;
            Prediction::tiered(text, "rules", "rule-engine")
        } else if let Some(a) = self.pseudo.answer(query).filter(|a| a.confidence >= 0.8) {
            Prediction::tiered(a.text, "pseudo-ai", a.mechanism)
        } else if let Some((text, mechanism)) = self
            .symbolic
            .answer(query)
            .filter(|a| a.confidence >= 0.8)
            .map(|a| (a.text, a.mechanism))
            .or_else(|| {
                crate::pseudo_csp::answer(query)
                    .filter(|a| a.confidence >= 0.8)
                    .map(|a| (a.text, a.mechanism))
            })
            .or_else(|| {
                crate::pseudo_more_ml::answer(query)
                    .filter(|a| a.confidence >= 0.8)
                    .map(|a| (a.text, a.mechanism))
            })
            .or_else(|| {
                crate::pseudo_more_media::answer(query)
                    .filter(|a| a.confidence >= 0.8)
                    .map(|a| (a.text, a.mechanism))
            })
        {
            Prediction::tiered(text, "pseudo-ai", mechanism)
        } else if let Some(a) = ConversationalEngine::new("Orion-Synthexis").respond(query) {
            Prediction::tiered(a.text, "conversational", a.mechanism)
        } else {
            let text = generate(
                &self.model,
                role_for_family(&task.family),
                &task.prompt,
                self.max_tokens,
            );
            Prediction::tiered(text.trim().to_string(), "keimkern-core", "greedy-generate")
        };
        condition_tier_prediction(&self.conditioner, &mut self.brain, query, &mut pred);
        pred.mean_nll = self.core_nll(task);
        pred
    }
}

// ------------------------------------------------------------ GUI panel
#[derive(Default)]
pub struct EvalPanelState {
    pub report: Option<EvalReport>,
    pub status: String,
    pub out_dir: String,
}

/// Standalone egui panel: one-click run against the exact registry +
/// tasks the app holds, with the caller's predictor. Writes JSON+md.
pub fn eval_panel(
    ui: &mut eframe::egui::Ui,
    registry: &LayerRegistry,
    tasks: &[EvalTask],
    predictor_label: &str,
    predictor: &mut dyn FnMut(&EvalTask) -> Prediction,
    state: &mut EvalPanelState,
) {
    ui.heading("Evaluation harness");
    ui.small(format!(
        "{} models · {} layers · {} held-out tasks · predictor: {predictor_label}",
        registry.models.len(),
        registry.total_layers(),
        tasks.len()
    ));
    ui.horizontal(|ui| {
        ui.label("Report dir:");
        if state.out_dir.is_empty() {
            state.out_dir = "eval-reports".into();
        }
        ui.text_edit_singleline(&mut state.out_dir);
        if ui.button("Run evaluation").clicked() {
            let report = run_eval(
                &EvalConfig::default(),
                registry,
                tasks,
                predictor_label,
                predictor,
            );
            state.status = match write_report(&report, Path::new(&state.out_dir)) {
                Ok((j, m)) => format!("wrote {} + {}", j.display(), m.display()),
                Err(e) => format!("report write failed: {e}"),
            };
            state.report = Some(report);
        }
    });
    if !state.status.is_empty() {
        ui.small(&state.status);
    }
    if let Some(r) = &state.report {
        ui.monospace(format!(
            "exact-match {} · selector {:.1} µs/call · {:.1} tasks/s",
            r.overall_exact_match
                .map(|x| format!("{x:.3}"))
                .unwrap_or_else(|| "—".into()),
            r.selector_us_per_call,
            r.predictor_tasks_per_s
        ));
        for (fam, s) in &r.per_family {
            ui.small(format!(
                "{fam}: {}/{} correct, {} unscored",
                s.correct, s.scored, s.unscored
            ));
        }
        for row in &r.budget_rows {
            ui.small(format!(
                "{:.2} GB / {:.1}B cap: {} {}/{} layers, {:.0} MB working set{}",
                row.budget_bytes as f64 / 1e9,
                row.active_cap_params as f64 / 1e9,
                row.backbone.as_deref().unwrap_or("no fit"),
                row.layers_selected,
                row.layers_total,
                row.working_set_seed_bytes as f64 / 1e6,
                if row.violations.is_empty() {
                    String::new()
                } else {
                    format!(" — {}", row.violations.join("; "))
                }
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::combined::model_entry_from_tensors;

    fn fixture_registry() -> LayerRegistry {
        let mut tensors = vec![
            (
                "token_embd.weight".to_string(),
                vec![49152, 576],
                10_600_000u64,
            ),
            ("output.weight".to_string(), vec![49152, 576], 10_600_000),
        ];
        for l in 0..30 {
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![576, 576], 124_000));
            tensors.push((format!("blk.{l}.ffn_down.weight"), vec![576, 1536], 331_000));
        }
        LayerRegistry {
            models: vec![model_entry_from_tensors(
                "Fixture-135M",
                "SmolLM",
                vec!["edge".into(), "general".into()],
                "fixture.keimseed",
                0.915,
                &tensors,
            )],
        }
    }
    fn fixture_tasks() -> Vec<EvalTask> {
        vec![
            EvalTask {
                id: "r1".into(),
                family: "recall".into(),
                prompt: "p".into(),
                answer: "847".into(),
                answer_json: None,
            },
            EvalTask {
                id: "a1".into(),
                family: "arithmetic".into(),
                prompt: "p".into(),
                answer: "42".into(),
                answer_json: None,
            },
            EvalTask {
                id: "t1".into(),
                family: "tool_call".into(),
                prompt: "p".into(),
                answer: "{\"tool\":\"read\",\"args\":{\"path\":\"x\"}}".into(),
                answer_json: Some(serde_json::json!({"tool":"read","args":{"path":"x"}})),
            },
            EvalTask {
                id: "c1".into(),
                family: "code_patch".into(),
                prompt: "p".into(),
                answer: String::new(),
                answer_json: None,
            },
        ]
    }

    #[test]
    fn scoring_per_family_tool_json_and_patch_unscored() {
        let tasks = fixture_tasks();
        assert_eq!(score_one(&tasks[0], " 847\n"), Some(true));
        assert_eq!(score_one(&tasks[1], "41"), Some(false));
        // Key order in JSON does not matter; wrong args do.
        assert_eq!(
            score_one(&tasks[2], "{\"args\":{\"path\":\"x\"},\"tool\":\"read\"}"),
            Some(true)
        );
        assert_eq!(
            score_one(&tasks[2], "{\"tool\":\"read\",\"args\":{\"path\":\"y\"}}"),
            Some(false)
        );
        assert_eq!(score_one(&tasks[2], "not json"), Some(false));
        assert_eq!(score_one(&tasks[3], "anything"), None);
    }

    #[test]
    fn run_eval_budget_accounting_and_loss() {
        let reg = fixture_registry();
        let tasks = fixture_tasks();
        let mut oracle = |t: &EvalTask| Prediction {
            text: t.answer.clone(),
            mean_nll: Some(0.5),
            ..Default::default()
        };
        let report = run_eval(
            &EvalConfig::default(),
            &reg,
            &tasks,
            "oracle (test)",
            &mut oracle,
        );
        assert_eq!(report.overall_exact_match, Some(1.0));
        assert_eq!(report.per_family["code_patch"].unscored, 1);
        assert!((report.mean_nll.unwrap() - 0.5).abs() < 1e-12);
        assert!((report.perplexity.unwrap() - 0.5f64.exp()).abs() < 1e-9);
        for row in &report.budget_rows {
            assert!(row.working_set_seed_bytes <= row.budget_bytes, "{row:?}");
            assert!(row.active_params <= row.active_cap_params, "{row:?}");
            assert!(row.violations.is_empty(), "{:?}", row.violations);
            assert_eq!(row.est_tok_per_s.len(), 3, "3 tiers");
        }
        let md = report.to_markdown();
        assert!(md.contains("ESTIMATES") || md.contains("NOT measured"));
        let v: serde_json::Value = serde_json::from_str(&report.to_json()).unwrap();
        assert_eq!(v["tasks"], 4);
    }

    #[test]
    fn empty_baseline_scores_zero_and_tiny_budget_reports_no_fit() {
        let reg = fixture_registry();
        let tasks = fixture_tasks();
        let mut cfg = EvalConfig::default();
        cfg.budget_points = vec![(1_000_000, 250_000_000)]; // embed/head alone exceeds
        let report = run_eval(&cfg, &reg, &tasks, "empty baseline", &mut |_| {
            Prediction::default()
        });
        assert_eq!(report.overall_exact_match, Some(0.0));
        assert!(report.mean_nll.is_none());
        assert!(report.budget_rows[0].backbone.is_none());
        assert!(!report.budget_rows[0].violations.is_empty());
    }

    #[test]
    fn write_report_creates_json_and_markdown() {
        let reg = fixture_registry();
        let report = run_eval(
            &EvalConfig::default(),
            &reg,
            &fixture_tasks(),
            "oracle",
            &mut |t| Prediction::text(t.answer.clone()),
        );
        let dir = crate::test_support::unique_temp_path("keim-eval");
        let (json, md) = write_report(&report, &dir).unwrap();
        assert!(json.exists() && md.exists());
        assert!(std::fs::read_to_string(&md)
            .unwrap()
            .contains("Held-out exact-match"));
    }
    #[test]
    fn pseudo_tier_predictions_share_conditioner_without_changing_short_answers() {
        let conditioner = crate::pseudo_symbolic2::Symbolic2Engine::new();
        let prose = "This response explains the main idea in plain language and gives the reader enough context to understand why the result matters in practice.";
        let mut pseudo = Prediction::tiered(prose.into(), "pseudo-ai", "bm25");
        condition_tier_prediction(&conditioner, &mut crate::pseudo_brain::CentralExecutive::new(), "explain the result", &mut pseudo);
        assert_ne!(pseudo.text, prose);
        // Brain bottleneck may vary prose; meaning must survive.
        assert!(crate::pseudo_brain::cosine(
            &crate::pseudo_brain::bundle(prose),
            &crate::pseudo_brain::bundle(&pseudo.text)) > 0.55, "{}", pseudo.text);

        let mut exact = Prediction::tiered("42".into(), "rules", "rule-engine");
        condition_tier_prediction(&conditioner, &mut crate::pseudo_brain::CentralExecutive::new(), "compute 6 times 7", &mut exact);
        assert_eq!(exact.text, "42");

        let mut core = Prediction::tiered(prose.into(), "keimkern-core", "greedy-generate");
        condition_tier_prediction(&conditioner, &mut crate::pseudo_brain::CentralExecutive::new(), "explain the result", &mut core);
        assert_eq!(core.text, prose);
    }

    #[test]
    fn strip_answer_cue_only_trailing() {
        assert_eq!(
            strip_answer_cue("Compute: 1 + 2\nAnswer:"),
            "Compute: 1 + 2"
        );
        assert_eq!(strip_answer_cue("Reply.\nTool call:"), "Reply.");
        assert_eq!(strip_answer_cue("Answer: 42"), "Answer: 42");
        assert_eq!(role_for_family("code_patch"), ROLE_CODE);
        assert_eq!(role_for_family("tool_call"), ROLE_TOOL);
        assert_eq!(role_for_family("recall"), ROLE_CHAT);
    }

    #[test]
    fn tier_attribution_counts_in_report() {
        let reg = fixture_registry();
        let tasks = fixture_tasks();
        let mut pred = |t: &EvalTask| {
            if t.family == "arithmetic" {
                Prediction::tiered("42".into(), "rules", "rule-engine")
            } else {
                Prediction::tiered(String::new(), "keimkern-core", "greedy-generate")
            }
        };
        let report = run_eval(&EvalConfig::default(), &reg, &tasks, "tiered", &mut pred);
        assert_eq!(report.predictor_tiers["rules"], 1);
        assert_eq!(report.predictor_tiers["keimkern-core"], 3);
        assert!(report.to_markdown().contains("Answered by tier"));
        let v: serde_json::Value = serde_json::from_str(&report.to_json()).unwrap();
        assert_eq!(v["predictor_tiers"]["rules"], 1);
    }

    /// Real predictor smoke: arithmetic must resolve deterministically
    /// or via core without panic; checkpoint-gated (repo root file).
    #[test]
    fn real_predictor_loads_scaled_checkpoint() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/keimkern-scaled.ckpt");
        if !Path::new(path).exists() {
            return; // checkpoint not in this checkout; nothing to prove
        }
        let mut p = RealPredictor::load(path).expect("scaled checkpoint loads");
        p.compute_nll = false;
        let task = EvalTask {
            id: "smoke".into(),
            family: "arithmetic".into(),
            prompt: "Compute: 35 + 95\nAnswer:".into(),
            answer: "130".into(),
            answer_json: None,
        };
        let pred = p.predict(&task);
        assert!(pred.tier.is_some(), "tier attribution present: {pred:?}");
        assert!(!pred.text.is_empty(), "non-empty prediction: {pred:?}");
        assert!(p.label().contains("no seeded experts"));
    }
}
