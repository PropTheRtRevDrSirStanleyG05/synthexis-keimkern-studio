//! JEPA auxiliary ablation (docs/jepa-keimkern.md).
//! Arms at matched learned bytes (predictor training-only, discarded):
//! baseline CE vs JEPA-pretrain+CE vs JEPA(no SIGReg)+CE, sample
//! efficiency at 30/60/120 CE steps. Headless verification path.
#[path = "../src/jepa.rs"]
mod jepa;

use keimkern_studio::keimkern::*;
use keimkern_studio::tokenizer::BpeTokenizer;
use std::time::Instant;

fn run_arm(name: &str, jepa_updates: usize, sigreg_w: f32, tok: &BpeTokenizer, pool: &[Example], held: &[Task]) {
    let held_ex: Vec<Example> = held.iter().map(|t| t.example(tok)).collect();
    let mut cfg = KeimConfig::default();
    cfg.vocab = tok.vocabulary().len();
    cfg.hidden = 64;
    cfg.basis_k = 8;
    cfg.rank = 0;
    cfg.loops = 2;
    let mut model = KeimModel::new(cfg.clone());
    model.tokenizer = Some(tok.clone());
    let bytes = model.learned_bytes();
    let t0 = Instant::now();
    let mut jepa_note = String::new();
    if jepa_updates > 0 {
        let off = jepa::embedding_offset(
            model.params.len(), cfg.vocab, cfg.hidden, cfg.layers, cfg.basis_k,
            cfg.rank, cfg.emb_dim, cfg.conv_width, cfg.roles, cfg.role_dim, 0,
        ).expect("embedding layout guard");
        let seqs: Vec<Vec<u32>> = pool.iter().map(|e| e.tokens.clone()).collect();
        let mut codes = model.params[off..off + cfg.vocab * cfg.emb_dim].to_vec();
        let rep = jepa::jepa_pretrain_codes(
            &mut codes, cfg.vocab, cfg.emb_dim, &seqs,
            jepa_updates, 32, 0.05, 0.99, sigreg_w, 42,
        );
        model.params[off..off + cfg.vocab * cfg.emb_dim].copy_from_slice(&codes);
        jepa_note = format!(
            " jepa_energy {:.4}->{:.4} sigreg {:.4} code_std {:.3}",
            rep.initial_energy, rep.final_energy, rep.sigreg, rep.code_std
        );
    }
    let (before, _) = eval_loss_fast(&model, &held_ex);
    let mut done = 0;
    let mut curve = Vec::new();
    for target in [30usize, 60, 120] {
        train(&mut model, pool, target - done, 32, 0.005, 42 + done as u64, 0);
        done = target;
        let (loss, _) = eval_loss_fast(&model, &held_ex);
        curve.push(format!("{target}:{loss:.4}"));
    }
    let (exact, _) = eval_tasks_exact(&model, &held[..120], 0);
    let exact_str: Vec<String> = exact.iter().map(|(f, ok, n)| format!("{f} {ok}/{n}")).collect();
    println!(
        "{name}: learned_bytes={bytes} held_before={before:.4} held[{}] exact[{}] secs={:.1}{jepa_note}",
        curve.join(" "), exact_str.join(", "), t0.elapsed().as_secs_f64()
    );
}

fn main() {
    let train_tasks = gen_tasks(4000, false, 111);
    let tok_text: String = train_tasks.iter().take(2000)
        .map(|t| format!("{}{}\n", t.prompt, t.answer)).collect();
    let tok = train_tokenizer(&tok_text, 512).expect("tokenizer");
    let pool: Vec<Example> = train_tasks.iter().map(|t| t.example(&tok)).collect();
    let held = gen_tasks(240, true, 999_999);
    println!("vocab={} pool={} held={}", tok.vocabulary().len(), pool.len(), held.len());
    run_arm("baseline        ", 0, 0.0, &tok, &pool, &held);
    run_arm("jepa+sigreg     ", 300, 0.1, &tok, &pool, &held);
    run_arm("jepa-no-sigreg  ", 300, 0.0, &tok, &pool, &held);
    run_arm("baseline-repeat ", 0, 0.0, &tok, &pool, &held);
}
