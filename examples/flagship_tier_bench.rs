//! Flagship tier bench: entropy-4bit + G128 vs archive/teacher tiers.
//!   flagship_tier_bench <teacher_sidecar_dir> [reconstructed.safetensors]
//! Reconstructs the sidecar seed (6bpw teacher copy = proxy original),
//! encodes flagship tier, reports effective bpw/cosine, optionally
//! writes reconstructed safetensors for teacher generation A/B
//! (point a copy of teacher.json seed_file at it).
use seedcore_lab::seedify::{open_seed_file, reconstruct_seed_file, write_safetensors, Tensor};
use seedcore_lab::seedify_frontier::{flagship_encode, flagship_decode, FlagshipTensor};

fn main() {
    let dir = std::env::args().nth(1).expect("sidecar dir");
    let seed_path = format!("{dir}/SmolLM2-135M-6bpw.keimseed");
    let tensors = reconstruct_seed_file(&open_seed_file(&seed_path).expect("open seed"))
        .expect("reconstruct");
    let ft: Vec<FlagshipTensor> = tensors.iter().map(|t| FlagshipTensor {
        name: t.name.clone(), shape: t.shape.clone(), data: t.data.clone(),
    }).collect();
    let (blob, rep) = flagship_encode(&ft);
    println!("{}", serde_json::json!({
        "tier": "flagship (entropy-4bit + G128)",
        "weights": rep.weights, "file_bytes": rep.file_bytes,
        "effective_bpw": rep.effective_bpw, "cosine": rep.cosine,
        "mse": rep.mse, "raw_tensors": rep.raw_tensors,
        "compare": {"archive_seed_3bpw_v2_cosine": 0.9405,
                    "teacher_seed_6bpw_cosine": 0.9953,
                    "scalar_4bit_g64_effective_bpw": 3.24,
                    "scalar_4bit_g64_ppl": 28.7, "original_ppl": 22.0},
    }));
    if let Some(out) = std::env::args().nth(2) {
        let back = flagship_decode(&blob).expect("decode");
        let tensors: Vec<Tensor> = back.into_iter().map(|t| Tensor {
            name: t.name, shape: t.shape, data: t.data }).collect();
        std::fs::write(&out, write_safetensors(&tensors)).expect("write safetensors");
        println!("wrote {out}");
    }
}
