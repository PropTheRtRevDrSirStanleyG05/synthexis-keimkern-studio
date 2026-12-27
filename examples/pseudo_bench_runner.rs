//! Pseudo-AI benchmark runner: JSONL in, JSONL out.
//! Input:  {"id": <any>, "prompt": "..."}
//! Output: {"id": <any>, "text": "...", "tier": "...", "confidence": f32,
//!          "brain": "...", "latency_us": f64}
//! Core/expert responders decline (empty, 0.0) so only Pseudo-AI tiers
//! (cache/rules/pseudo/ngram/hdc/retrieval, all brain-finalized) can
//! answer; escalation to core/expert is reported as tier keimkern-core /
//! orion-synthexis with empty text = no Pseudo-AI answer.
//! Env FRESH=1 rebuilds the cascade per prompt (no cross-question state).
//!
//! Combined mode (reported separately from Pseudo-only): set
//! COMBINED_GGUF=/path/model.gguf and the cascade runs first exactly as
//! above; a declined (keimkern-core/orion-synthexis), empty, or
//! low-confidence Pseudo answer escalates to that GGUF model via
//! keimkern_studio::gguf_runtime (its chat template is applied inside
//! generate()). The GGUF answer is reported as tier "combined-gguf" with
//! extra fields escalated/pseudo_tier/pseudo_confidence; "confidence"
//! keeps the cascade confidence that triggered escalation (the GGUF
//! runtime reports no calibrated confidence) and latency_us covers both
//! stages. ESCALATE_BELOW sets the confidence bar (default 0.86; note
//! structured MC answers floor at 0.81 in pseudo_structured, so the
//! default escalates those too — lower it to e.g. 0.80 to keep them).
//! A GGUF load failure is fatal (exit 2) so combined numbers can never
//! silently degrade to Pseudo-only; a per-prompt generate failure keeps
//! the original Pseudo answer/tier and warns on stderr.
use keimkern_studio::cascade::*;
use keimkern_studio::gguf_runtime::{ChatMessage, GgufRuntime};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::time::Instant;

struct Decline;
impl Responder for Decline {
    fn answer(&mut self, _q: &str) -> (String, f32) {
        (String::new(), 0.0)
    }
    fn resident_bytes(&self) -> usize {
        0
    }
}

fn make() -> Cascade<Decline, Decline> {
    Cascade {
        cache: ExactCache::new(1 << 20),
        suffix: SuffixModel::train(&[]),
        hdc: HdcMemory::new(),
        retrieval: Retrieval::index(&[]),
        familiar: HashSet::new(),
        core: Decline,
        expert: Decline,
        thresholds: Thresholds::default(),
        stats: HashMap::new(),
        total: 0,
        last_tier: None,
    }
}

/// Strip a closed <think>...</think> block (thinking models); an
/// unclosed block is left as-is so answer extraction can still see it.
fn strip_think(text: &str) -> &str {
    match text.rfind("</think>") {
        Some(i) => text[i + "</think>".len()..].trim_start(),
        None => text.trim(),
    }
}

fn gguf_answer(runtime: &GgufRuntime, prompt: &str) -> Result<String, String> {
    // Qwen3-family hybrid-thinking models honour the /no_think soft
    // switch; other architectures just get the plain prompt.
    let arch = runtime.architecture().to_ascii_lowercase();
    let user = if arch.starts_with("qwen3") || arch.starts_with("qwen35") {
        format!("{prompt}\n/no_think")
    } else {
        prompt.to_string()
    };
    let messages = [
        ChatMessage {
            role: "system".to_string(),
            content: "Answer the question directly and concisely, in exactly the \
                      format requested (e.g. the letter of the correct choice, \
                      yes or no, the final numeric answer, or code only). \
                      Brief reasoning is allowed only when a calculation needs \
                      it; always end with the final answer in the requested \
                      format."
                .to_string(),
        },
        ChatMessage {
            role: "user".to_string(),
            content: user,
        },
    ];
    // Greedy (temperature 0), capped so one prompt cannot stall the bench.
    // Token budget by shape: code needs room, numeric needs brief
    // reasoning, everything else should answer in a few tokens.
    let pl = prompt.to_lowercase();
    let max_tokens = if pl.contains("python function") || pl.contains("code only") {
        256
    } else if pl.contains("numeric answer") || pl.contains("final answer")
        || pl.contains("integer answer") {
        160
    } else {
        64
    };
    let out = runtime.generate(&messages, max_tokens, 0.0, 1.0)?;
    Ok(strip_think(&out.text).to_string())
}

fn main() {
    let fresh = std::env::var("FRESH").is_ok();
    let escalate_below: f32 = match std::env::var("ESCALATE_BELOW") {
        Ok(v) => match v.trim().parse::<f32>() {
            Ok(x) if x.is_finite() => x,
            _ => {
                eprintln!("bad ESCALATE_BELOW {v:?}: expected a finite number");
                std::process::exit(2);
            }
        },
        Err(_) => 0.86,
    };
    let gguf = match std::env::var("COMBINED_GGUF") {
        Ok(path) if !path.trim().is_empty() => match GgufRuntime::load(path.trim(), 4096) {
            Ok(runtime) => {
                eprintln!(
                    "combined-gguf: {} (arch {}, {}, ctx {}, escalate_below {escalate_below})",
                    runtime.model_name(),
                    runtime.architecture(),
                    runtime.device_status(),
                    runtime.max_context_tokens(),
                );
                Some(runtime)
            }
            Err(e) => {
                eprintln!("COMBINED_GGUF load failed for {path:?}: {e}");
                std::process::exit(2);
            }
        },
        _ => None,
    };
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
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) if !l.trim().is_empty() => l,
            _ => continue,
        };
        let v: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("bad json: {e}");
                continue;
            }
        };
        let prompt = v["prompt"].as_str().unwrap_or_default();
        if fresh {
            cascade = make();
        }
        let a = cascade.ask(prompt);
        let declined = matches!(a.tier, Tier::Core | Tier::Expert);
        let mut text = a.text.clone();
        let mut tier = a.tier.name().to_string();
        let mut brain = a.brain.clone();
        let mut latency_us = a.latency_ns as f64 / 1000.0;
        let mut escalated = false;
        if let Some(runtime) = &gguf {
            // Shape-aware escalation: a small GGUF is not automatically
            // better than corpus-grounded Pseudo MC (structured MC
            // confidence floors at 0.81 regardless of margin), so MC /
            // yes-no / label answers only escalate on decline or very
            // low confidence, while numeric/code/open prompts escalate
            // below the full bar where generation helps most.
            let pl = prompt.to_lowercase();
            let structured_choice = pl.contains("answer with the letter")
                || pl.contains("answer yes or no")
                || pl.contains("entailed, neutral, or contradicted")
                || pl.contains("answer true or false");
            let bar = if structured_choice {
                escalate_below.min(0.80)
            } else {
                escalate_below
            };
            if declined || text.trim().is_empty() || a.confidence < bar {
                let t0 = Instant::now();
                match gguf_answer(runtime, prompt) {
                    Ok(answer) if !answer.trim().is_empty() => {
                        text = answer;
                        tier = "combined-gguf".to_string();
                        brain = String::new();
                        escalated = true;
                    }
                    Ok(_) => eprintln!("combined-gguf: empty answer, keeping {}", a.tier.name()),
                    Err(e) => {
                        eprintln!(
                            "combined-gguf: generate failed ({e}), keeping {}",
                            a.tier.name()
                        )
                    }
                }
                latency_us += t0.elapsed().as_nanos() as f64 / 1000.0;
            }
        }
        let mut resp = serde_json::json!({
            "id": v["id"],
            "text": text,
            "tier": tier,
            "confidence": a.confidence,
            "brain": brain,
            "latency_us": latency_us,
        });
        if gguf.is_some() {
            resp["escalated"] = serde_json::json!(escalated);
            resp["pseudo_tier"] = serde_json::json!(a.tier.name());
            resp["pseudo_confidence"] = serde_json::json!(a.confidence);
        }
        writeln!(out, "{resp}").unwrap();
        out.flush().unwrap();
    }
}
