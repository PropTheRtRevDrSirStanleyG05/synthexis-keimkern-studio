//! Universal tokenizer bench: core BPE vs universal byte-BPE sequence
//! overhead, expert mapping cost (real SmolLM2 vocab), adapter bytes.
//! Run: rustc --edition 2021 -O examples/universal_tokenizer_bench.rs -o /tmp/utb && /tmp/utb
#[path = "../src/universal_tokenizer.rs"]
mod universal_tokenizer;
#[path = "../src/tokenizer.rs"]
mod tokenizer;

use tokenizer::BpeTokenizer;
use universal_tokenizer::*;

fn corpus() -> Vec<u8> {
    let mut out = Vec::new();
    for dir in ["docs", "src"] {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                if let Ok(bytes) = std::fs::read(e.path()) {
                    out.extend_from_slice(&bytes);
                    out.push(b'\n');
                }
            }
        }
    }
    out
}

fn smollm2_expert() -> Option<ExpertVocab> {
    let path = format!(
        "{}/workspace/seedify-library/teachers/SmolLM2-135M/tokenizer.json",
        std::env::var("HOME").ok()?
    );
    let text = std::fs::read_to_string(path).ok()?;
    // Crude vocab extraction: keys of "vocab" object. Byte-BPE markers
    // Ġ=space, Ċ=newline decoded approximately; labeled in output.
    let vocab_start = text.find("\"vocab\"")?;
    let slice = &text[vocab_start..];
    let mut tokens = Vec::new();
    for part in slice.split('"').skip(1).step_by(2) {
        if part.len() > 64 || part.contains(':') && part.len() < 3 {
            continue;
        }
        let decoded = part.replace('Ġ', " ").replace('Ċ', "\n");
        tokens.push(decoded.into_bytes());
        if tokens.len() >= 49152 {
            break;
        }
    }
    if tokens.len() < 1000 {
        return None;
    }
    Some(ExpertVocab::new("SmolLM2-135M (approx decode)", tokens))
}

fn main() {
    let corpus = corpus();
    let text = String::from_utf8_lossy(&corpus).into_owned();
    println!("corpus bytes: {}", corpus.len());

    // Current core BPE (vocab 2048) — note: char-level, unk for unseen.
    let train_slice: String = text.chars().take(400_000).collect();
    let bpe = BpeTokenizer::train(&train_slice, 2048, 2).expect("bpe train");
    let eval: String = text.chars().skip(400_000).take(100_000).collect();
    let bpe_ids = bpe.encode(&eval);
    let bpe_unk = bpe_ids.iter().filter(|&&i| i == 0).count();
    println!(
        "core BPE-2048: eval tokens={} unk={} bytes/token={:.2}",
        bpe_ids.len(),
        bpe_unk,
        eval.len() as f64 / bpe_ids.len() as f64
    );

    for vocab in [2048usize, 4096, 8192] {
        let uni = UniversalTokenizer::train(&corpus[..corpus.len().min(250_000)], vocab, 2);
        let ids = uni.encode(eval.as_bytes());
        let lossless = uni.decode(&ids) == eval.as_bytes();
        println!(
            "universal-{vocab}: vocab={} eval tokens={} bytes/token={:.2} overhead_vs_bpe={:.1}% lossless={} serialized={}B",
            uni.vocab_size(),
            ids.len(),
            eval.len() as f64 / ids.len() as f64,
            100.0 * (ids.len() as f64 / bpe_ids.len() as f64 - 1.0),
            lossless,
            uni.serialized_bytes()
        );
    }

    // Arbitrary bytes losslessness.
    let uni = UniversalTokenizer::train(&corpus[..400_000], 4096, 2);
    let raw: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
    println!("arbitrary-bytes lossless: {}", uni.decode(&uni.encode(&raw)) == raw);

    if let Some(expert) = smollm2_expert() {
        println!(
            "expert {}: vocab={} anchor_fraction={:.3} mean_universal_len={:.2}",
            expert.name,
            expert.vocab_size(),
            expert.anchor_fraction(&uni),
            expert.mean_universal_len(&uni)
        );
        let (ids, unk) = expert.encode_bytes(eval.as_bytes());
        println!(
            "expert encode eval: tokens={} unk_bytes={} bytes/token={:.2}",
            ids.len(),
            unk,
            eval.len() as f64 / ids.len().max(1) as f64
        );
        let adapter = CrossTokenizerAdapter::new(&uni, &expert, 192, 576, 32);
        let (matrices, mapping) = adapter.adapter_bytes();
        println!("adapter SmolLM2 d576 r32: matrices={matrices}B mapping_cache={mapping}B");
    }

    // Adapter bytes per flagship-class expert dim (rank 32, core 192).
    for (name, expert_dim, expert_vocab) in [
        ("Spark-X2.6-4B class", 2560usize, 151_936usize),
        ("Mellum2.1-12B class", 4096, 131_072),
        ("Gemma-4-31B class", 5376, 262_144),
        ("Qwen3.8-27B class", 5120, 151_936),
        ("Ornith-35B class", 5120, 151_936),
    ] {
        let matrices = (192 * 32 + 32 * expert_dim) * 2;
        let full_head = expert_vocab * expert_dim * 2;
        println!(
            "{name}: adapter matrices={} KiB vs expert embed/head f16={:.0} MiB ({:.3}%)",
            matrices / 1024,
            full_head as f64 / 1_048_576.0,
            100.0 * matrices as f64 / full_head as f64
        );
    }
}
