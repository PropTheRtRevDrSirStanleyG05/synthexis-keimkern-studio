//! Evaluation-only local runner for a trained/repeat pass using the existing
//! bounded Pseudo-AI exact generation-memory feature. It asks normally first,
//! then applies an exact-query reference-memory overlay on a hit. This is not
//! ordinary production fallback behavior, and no model weights change.
//! JSONL in: {"id": ..., "prompt": "..."}; JSONL out includes memory_hit.
//! The runner exercises the ONE unified executive: Pseudo-AI +
//! calculator perception + reasoning core are stages of it, not
//! separate modules. Chimera Memory Layers stay shared across
//! tiers via the ChimeraState bus in production and are not
//! absorbed into this Tier-1 runner.
use keimkern_studio::cascade::*;
use keimkern_studio::pseudo_ai_generation_learning::GenerationMemory;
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
            Ok(v) => match keimkern_studio::reasoning_core::ReasoningPreset::from_label(&v) {
                Some(preset) => brain.reasoning_preset = preset,
                // Bench validity: an invalid preset must error, never
                // silently run under a different label.
                None => {
                    eprintln!(
                        "error: invalid KEIMKERN_REASONING_PRESET={v:?} (expected off/1b/4b/9b)"
                    );
                    std::process::exit(2);
                }
            },
            Err(_) => {}
        }
        // Benchmark protocol: full 104M core installed, preset from env
        // (pre-memory Off, post-memory 9B). Calculator perception is a
        // stage of the same executive and stays default ON; escalation
        // tiers are not present in this runner. "tiny" installs the
        // tiny core (smoke runs); any other value errors instead of
        // silently running coreless under a core label.
        // Weights are deterministic and reason() takes &self with
        // ephemeral scratch, so one shared core across fresh per-case
        // cascades preserves fresh-inference semantics without
        // reconstructing params per case.
        match std::env::var("KEIMKERN_REASONING_CORE").as_deref() {
            Ok("full") => {
                static CORE: std::sync::OnceLock<
                    std::sync::Arc<keimkern_studio::reasoning_core::ReasoningCore>,
                > = std::sync::OnceLock::new();
                brain.reasoning_core = Some(
                    CORE.get_or_init(|| {
                        std::sync::Arc::new(keimkern_studio::reasoning_core::ReasoningCore::new(
                            keimkern_studio::reasoning_core::ReasoningConfig::full(),
                        ))
                    })
                    .clone(),
                );
            }
            Ok("tiny") => {
                static CORE: std::sync::OnceLock<
                    std::sync::Arc<keimkern_studio::reasoning_core::ReasoningCore>,
                > = std::sync::OnceLock::new();
                brain.reasoning_core = Some(
                    CORE.get_or_init(|| {
                        std::sync::Arc::new(keimkern_studio::reasoning_core::ReasoningCore::new(
                            keimkern_studio::reasoning_core::ReasoningConfig::tiny(),
                        ))
                    })
                    .clone(),
                );
            }
            Ok(other) => {
                eprintln!(
                    "error: invalid KEIMKERN_REASONING_CORE={other:?} (expected full or tiny)"
                );
                std::process::exit(2);
            }
            Err(_) => {}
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
    // Startup handshake (opt-in): warm read-only shared state
    // (corpus index) BEFORE signalling readiness, so load time is
    // charged to runner startup, never to the first case's timeout.
    // A case-timeout kill/restart then reloads from the binary
    // corpus cache in well under a second instead of re-parsing.
    if std::env::var_os("KEIM_RUNNER_READY").is_some() {
        let corpus = keimkern_studio::pseudo_corpus::warm();
        println!("{{\"ready\":true,\"corpus\":{corpus}}}");
        std::io::stdout().flush().unwrap();
    }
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
            "reasoning_core": match std::env::var("KEIMKERN_REASONING_CORE").as_deref() {
                Ok("full") => "full",
                Ok("tiny") => "tiny",
                _ => "none",
            },
            "reasoning_preset": cascade.thresholds.brain.lock().unwrap()
                .reasoning_preset.label(),
        });
        writeln!(out, "{response}").unwrap();
        out.flush().unwrap();
    }
}
