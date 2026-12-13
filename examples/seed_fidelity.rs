//! Generation-fidelity harness for seedify configs.
//!   seed_fidelity gen <sidecar_dir>
//!   seed_fidelity seedify <input> <output> <preset>
//! Presets: base3, v3 (3bpw_v2), bpw35, bpw4, bpw45, bpw5, bpw6,
//!          cand4096 (3.25bpw deeper search), k10 (3bpw no coord)
use seedcore_lab::seedify::{seedify_file, SeedifyConfig2};
use seedcore_lab::teacher::LlamaTeacher;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("seedify") => {
            let (input, output, preset) = (&args[2], &args[3], args[4].as_str());
            let mut cfg = match preset {
                "base3" => SeedifyConfig2::quality_3bpw(),
                "v3" => SeedifyConfig2::quality_3bpw_v2(),
                "bpw35" => SeedifyConfig2::quality_35bpw(),
                "bpw4" => SeedifyConfig2::quality_4bpw(),
                "bpw45" => SeedifyConfig2::quality_45bpw(),
                "bpw5" => SeedifyConfig2::quality_5bpw(),
                "bpw55" => SeedifyConfig2::quality_55bpw(),
                "bpw6" => SeedifyConfig2::quality_6bpw(),
                "cand4096" => { let mut c = SeedifyConfig2::quality_3bpw(); c.candidates = 4096; c }
                "cand65536" => { let mut c = SeedifyConfig2::quality_3bpw(); c.candidates = 65536; c }
                "k10" => { let mut c = SeedifyConfig2::quality_3bpw_v2(); c.coord_descent = false; c }
                other => panic!("unknown preset {other}"),
            };
            if let Some(t) = args.get(5).and_then(|s| s.parse().ok()) { cfg.threads = t; }
            let r = seedify_file(input, output, &cfg).expect("seedify");
            println!("{}", serde_json::json!({
                "preset": preset, "nominal_bpw": cfg.nominal_bpw(),
                "bits_per_weight": r.bits_per_weight, "cosine": r.cosine,
                "mse": r.mse, "seconds": r.seconds, "weights": r.weights,
                "checkpoint_bytes": r.checkpoint_bytes,
            }));
        }
        Some("gen") => {
            let dir = &args[2];
            let (teacher, sc) = LlamaTeacher::load(dir).expect("load teacher");
            let prompts = [
                "What is the capital of France?",
                "What is 17 + 25?",
                "Write a haiku about autumn leaves.",
                "Explain photosynthesis in one sentence.",
                "Write a Rust function that adds two numbers.",
                "Who wrote Romeo and Juliet?",
                "List three primary colors.",
                "Translate 'good morning' to Spanish.",
            ];
            for p in prompts {
                let ids = teacher.chat_prompt(&sc, p);
                let (text, topks, n, secs) = teacher.generate(&ids, 32, sc.eos_id, 1);
                let top1: Vec<f32> = topks.iter().filter_map(|t| t.first().map(|x| x.1)).collect();
                let mean_top1 = if top1.is_empty() { 0.0 }
                    else { top1.iter().sum::<f32>() / top1.len() as f32 };
                println!("{}", serde_json::json!({
                    "prompt": p, "output": text, "tokens": n,
                    "mean_top1_prob": mean_top1, "seconds": secs,
                }));
            }
        }
        _ => panic!("usage: seed_fidelity gen <sidecar_dir> | seedify <in> <out> <preset> [threads]"),
    }
}
