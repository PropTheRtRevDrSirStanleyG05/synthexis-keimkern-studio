//! Evaluation-only local runner for a trained/repeat pass using the existing
//! bounded Pseudo-AI exact generation-memory feature. It asks normally first,
//! then applies an exact-query reference-memory overlay on a hit. This is not
//! ordinary production fallback behavior, and no model weights change.
//! JSONL in: {"id": ..., "prompt": "..."}; JSONL out includes memory_hit.
use seedcore_lab::cascade::*;
use seedcore_lab::pseudo_ai_generation_learning::GenerationMemory;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::Path;

struct Decline;
impl Responder for Decline {
    fn answer(&mut self, _q: &str) -> (String, f32) { (String::new(), 0.0) }
    fn resident_bytes(&self) -> usize { 0 }
}

fn make() -> Cascade<Decline, Decline> {
    let mut thresholds = Thresholds::default();
    {
        let mut brain = thresholds.brain.lock().unwrap();
        match std::env::var("KEIMKERN_REASONING_PRESET") {
            Ok(v) => match seedcore_lab::reasoning_core::ReasoningPreset::from_label(&v) {
                Some(preset) => brain.reasoning_preset = preset,
                None => eprintln!(
                    "warning: invalid KEIMKERN_REASONING_PRESET={v:?} (expected off/1b/4b/9b); keeping default"
                ),
            },
            Err(_) => {}
        }
        // Benchmark protocol: full 104M core installed, preset from env
        // (pre-memory Off, post-memory 9B). Calculator grounding stays
        // default ON; escalation tiers are not present in this runner.
        if let Ok(other) = std::env::var("KEIMKERN_REASONING_CORE") {
            if other != "full" && other != "tiny" {
                eprintln!(
                    "warning: invalid KEIMKERN_REASONING_CORE={other:?} (expected full); no core installed"
                );
            }
        }
        if std::env::var("KEIMKERN_REASONING_CORE").as_deref() == Ok("full") {
            // Weights are deterministic and reason() takes &self with
            // ephemeral scratch, so one shared core across fresh
            // per-case cascades preserves fresh-inference semantics
            // without reconstructing 104M params per case.
            static CORE: std::sync::OnceLock<
                std::sync::Arc<seedcore_lab::reasoning_core::ReasoningCore>,
            > = std::sync::OnceLock::new();
            brain.reasoning_core = Some(
                CORE.get_or_init(|| {
                    std::sync::Arc::new(seedcore_lab::reasoning_core::ReasoningCore::new(
                        seedcore_lab::reasoning_core::ReasoningConfig::full(),
                    ))
                })
                .clone(),
            );
        }
    }
    let mut cascade = Cascade {
        cache: ExactCache::new(1 << 20),
        suffix: SuffixModel::train(&[]),
        hdc: HdcMemory::new(),
        retrieval: Retrieval::index(&[]),
        familiar: HashSet::new(),
        core: Decline,
        expert: Decline,
        thresholds,
        stats: HashMap::new(),
        total: 0,
        last_tier: None,
    };
    cascade
}

fn generation_memory() -> GenerationMemory {
    match std::env::var("PSEUDO_BENCH_GENERATION_MEMORY") {
        Ok(path) if !path.trim().is_empty() => match GenerationMemory::load(Path::new(path.trim())) {
            Ok(memory) => memory,
            Err(error) => {
                eprintln!("generation-memory load failed: {error}");
                std::process::exit(2);
            }
        },
        _ => GenerationMemory::default(),
    }
}

fn main() {
    let fresh = std::env::var("FRESH").is_ok();
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    let mut cascade = make();
    let memory = generation_memory();
    for line in stdin.lock().lines() {
        let line = match line { Ok(line) if !line.trim().is_empty() => line, _ => continue };
        let value: serde_json::Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => { eprintln!("bad json: {error}"); continue; }
        };
        let prompt = value["prompt"].as_str().unwrap_or_default();
        if fresh { cascade = make(); }
        let base = cascade.ask(prompt);
        let mut text = base.text.clone();
        let mut tier = base.tier.name().to_string();
        let mut confidence = base.confidence;
        let mut brain = base.brain.clone();
        let mut memory_hit = false;
        // Apply reference memory after obtaining the normal answer so the
        // repeat measures exact-query exposure even when Pseudo-AI did not
        // decline. Memory hits are memorized answers, not generalization.
        if let Some(learned) = memory.answer(prompt) {
            let mechanism = format!("generation-memory-{}", learned.source.as_str());
            let conditioned = cascade.thresholds.sym2_engine
                .condition_response(prompt, &learned.text, "cascade-pseudo");
            let finalized = cascade.thresholds.brain.lock().unwrap()
                .finalize_answer(prompt, &conditioned, &mechanism, learned.verifier_score);
            text = finalized.text;
            tier = mechanism;
            confidence = learned.verifier_score;
            brain = finalized.attribution;
            memory_hit = true;
        }
        let response = serde_json::json!({
            "id": value["id"], "text": text, "tier": tier,
            "confidence": confidence, "brain": brain, "memory_hit": memory_hit,
        });
        writeln!(out, "{response}").unwrap();
        out.flush().unwrap();
    }
}
