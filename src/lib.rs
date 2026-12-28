#![recursion_limit = "512"]

// The former standalone training, architecture, and chat routes are no longer
// part of the launched product. Native desktop and Android entry points start
// the Craft Anything host; KeimKern features are mounted through its extension
// hook.
pub mod additions_e;
pub mod additions_f;
pub mod agent_memory;
#[cfg(target_os = "android")]
mod android_picker;
pub mod api;
mod architecture;
pub mod architecture_additions;
mod atomic_file;
pub mod calc;
pub mod calc_grounding;
pub mod calc_ledger;
pub mod calc_nl;
pub mod calc_symbolic;
pub mod calc_tools;
pub mod cascade;
pub mod chimera_state;
#[cfg(not(target_os = "android"))]
pub mod cloudflare_tunnel;
pub mod cluster;
pub mod code3d;
pub mod code_verify;
pub mod community_contributions;
pub mod community_knowledge;
pub mod conversational;
pub mod core_multimodal;
mod corpus_index;
mod corpus_semantics;
mod craft_anything;
mod craft_app;
pub mod craft_engines;
pub mod entity_graph;
pub mod error_taxonomy;
pub mod escalation;
pub mod fim;
pub mod fim_http;
mod fresh_dispatch;
pub mod gated_delta;
pub mod gguf_dequant;
#[cfg(not(target_os = "android"))]
pub mod gguf_runtime;
pub mod gpu;
pub mod gpu_active_jepa;
pub mod gpu_dense_backward;
#[cfg(all(feature = "gpu", not(target_os = "android")))]
#[path = "gpu_jepa.rs"]
pub mod gpu_jepa;
pub mod gpu_liv_backward;
pub mod gpu_matrix_recurrence_backward;
pub mod gpu_pseudo;
pub mod gpu_rosa_sulora_backward;
pub mod gpu_ttt_hidden_backward;
mod image_input;
pub mod jepa;
pub mod jepa_bridge;
pub mod keimkern;
mod keimkern_craft_extension;
pub mod knowledge_coverage;
pub mod latency;
pub mod lit_tech;
pub mod longdoc_memory;
mod low_rank;
pub mod lowram_coding;
mod mcp;
mod media_input;
mod micro_moe;
pub mod mixing_policy;
pub mod model_file;
mod moslora;
pub mod multimodal;
pub mod multimodal_tiny;
pub mod native_lowbit;
pub mod natural_intent;
mod orchestrator_board;
pub mod paradigms_dynamics;
pub mod paradigms_memory;
pub mod paradigms_planning;
pub mod paradigms_training;
mod procedural;
mod procedural_qa;
pub mod project_memory;
pub mod pseudo_abstract;
pub mod pseudo_ai;
pub mod pseudo_ai_generation_learning;
pub mod pseudo_bayes;
pub mod pseudo_brain;
pub mod pseudo_code2;
pub mod pseudo_corpus;
pub mod pseudo_csp;
pub mod pseudo_equality;
pub mod pseudo_everywhere;
pub mod pseudo_fluency;
pub mod pseudo_formal;
pub mod pseudo_foundations;
pub mod pseudo_generation;
pub mod pseudo_hypernet;
pub mod pseudo_ir;
pub mod pseudo_kb;
pub mod pseudo_longform;
pub mod pseudo_math2;
pub mod pseudo_more_media;
pub mod pseudo_more_ml;
pub mod pseudo_more_reasoning;
pub mod pseudo_more_symbolic;
pub mod pseudo_multimodal;
pub mod pseudo_recall;
pub mod pseudo_self_consistency;
pub mod pseudo_structured;
pub mod pseudo_sweep_ml;
pub mod pseudo_sweep_nlp;
pub mod pseudo_sweep_reason;
pub mod pseudo_symbolic2;
pub mod pseudo_tools;
pub mod public_ota;
pub mod reasoning_core;
pub mod reasoning_training;
pub mod repo_agent;
mod reservoir;
pub mod rma;
mod rosa;
pub mod scaffolding;
pub mod session_state;
pub mod shrink_policies;
mod skill_library;
pub mod state_matrix;
mod streaming;
pub mod sulora;
pub mod teacher;
#[cfg(test)]
pub(crate) mod test_support;
pub mod titans;
pub mod tokenizer;
pub mod tool_sandbox;
mod toolchain_broker;
mod training;
mod ttt_e2e;
mod ttt_hidden_state;
pub mod universal_tokenizer;
pub mod update_channel;
pub mod update_security;
pub mod weight_editor;
pub mod workflow_contracts;
pub mod workflow_docs;
mod workspace;

#[cfg(not(target_os = "android"))]
pub fn desktop_main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--mcp") => {
            if args.next().is_some() {
                return Err("Usage: keimkern [--mcp]".into());
            }
            mcp::serve().map_err(std::io::Error::other)?;
            Ok(())
        }
        Some("--serve") => {
            let mut config = api::ApiConfig::default();
            config.backend = api::BackendMode::PseudoOnly;
            let rest: Vec<String> = args.collect();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--token" => {
                        i += 1;
                        config.token = Some(rest.get(i).cloned().ok_or("--token needs a value")?);
                    }
                    addr if !addr.starts_with("--") => config.addr = addr.to_string(),
                    other => return Err(format!("Unknown --serve argument {other:?}").into()),
                }
                i += 1;
            }
            api::serve(&config).map_err(|error| -> Box<dyn std::error::Error> { error.into() })?;
            Ok(())
        }
        Some("--help") | Some("-h") => {
            println!("Usage: keimkern [--mcp | --serve [addr] [--token TOKEN]]");
            println!("Without arguments, open the Craft Anything app with KeimKern tools.");
            println!(
                "--mcp starts bounded project-context tools over stdio (no network listener)."
            );
            println!("--serve starts the OpenAI-compatible Pseudo-AI API (default loopback 127.0.0.1:8765; non-loopback binds require --token with at least 16 characters).");
            Ok(())
        }
        Some(argument) => {
            Err(format!("Unknown argument {argument:?}. Use --help for usage.").into())
        }
        None => craft_app::desktop_main(),
    }
}

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: android_activity::AndroidApp) {
    craft_app::android_main(app);
}
