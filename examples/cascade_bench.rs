//! Predictive-cascade bench: synthetic request mix with ground truth.
//! Run: cargo run --release --example cascade_bench
//! Core/expert are deterministic stubs (correctness by hash vs difficulty) —
//! this measures cascade mechanics, not model quality. Labeled as such.
use keimkern_studio::cascade::*;
use std::collections::{HashMap, HashSet};

fn hash(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
/// Stub responder: answers correctly with probability `skill` (hash-decided),
/// confidence = skill. Expert skill 0.95, core 0.70 on familiar queries.
struct Stub {
    skill: f32,
    bytes: usize,
    truth: HashMap<String, String>,
}
impl Responder for Stub {
    fn answer(&mut self, q: &str) -> (String, f32) {
        let n = normalize(q);
        let ok = (hash(&n) % 1000) as f32 / 1000.0 < self.skill;
        let text = if ok {
            self.truth.get(&n).cloned().unwrap_or_else(|| "ok".into())
        } else {
            "wrong".into()
        };
        (text, self.skill)
    }
    fn resident_bytes(&self) -> usize {
        self.bytes
    }
}

fn main() {
    // Knowledge bases.
    let phrases = [
        "the capital of france is paris",
        "the capital of japan is tokyo",
        "water is made of hydrogen and oxygen",
        "the mitochondria is the powerhouse of the cell",
        "rust ownership prevents data races",
        "the quick brown fox jumps over the lazy dog",
    ];
    let mut corpus: Vec<String> = Vec::new();
    for p in phrases {
        for _ in 0..5 {
            corpus.push(p.to_string());
        }
    }
    let corpus_refs: Vec<&str> = corpus.iter().map(|s| s.as_str()).collect();

    let facts = [
        ("capital of france", "paris"),
        ("capital of japan", "tokyo"),
        ("capital of italy", "rome"),
        ("capital of spain", "madrid"),
        ("capital of canada", "ottawa"),
        ("capital of brazil", "brasilia"),
        ("chemical symbol for gold", "au"),
        ("chemical symbol for iron", "fe"),
    ];
    let mut hdc = HdcMemory::new();
    for (k, v) in facts {
        hdc.store(k, v);
    }

    let docs = [
        "the mitochondria is the powerhouse of the cell generating atp",
        "rust ownership and borrowing prevent data races at compile time",
        "photosynthesis converts sunlight water and carbon dioxide into oxygen",
        "the french revolution began in 1789 and reshaped european politics",
        "gradient descent minimizes loss by following the negative gradient",
    ];
    let retrieval = Retrieval::index(&docs);

    let familiar: HashSet<String> = phrases
        .iter()
        .chain(docs.iter())
        .flat_map(|s| s.split_whitespace().map(|w| w.to_string()))
        .collect();

    // Workload: (query, ground-truth answer or substring)
    let mut work: Vec<(String, String)> = Vec::new();
    let mut truth: HashMap<String, String> = HashMap::new();
    // 25% arithmetic (rules)
    for i in 0..250 {
        let (a, b) = (i % 97 + 3, i % 89 + 2);
        let q = format!("what is {} + {}", a, b);
        truth.insert(normalize(&q), format!("{}", a + b));
        work.push((q, format!("{}", a + b)));
    }
    // 15% phrase continuation (ngram)
    for i in 0..150 {
        let p = phrases[i % phrases.len()];
        let toks: Vec<&str> = p.split_whitespace().collect();
        let prompt = toks[..toks.len() - 1].join(" ");
        let ans = toks[toks.len() - 1].to_string();
        truth.insert(normalize(&prompt), ans.clone());
        work.push((prompt, ans));
    }
    // 15% fact recall (hdc)
    for i in 0..150 {
        let (k, v) = facts[i % facts.len()];
        let q = format!("what is the {}", k);
        truth.insert(normalize(&q), v.to_string());
        work.push((q, v.to_string()));
    }
    // 15% retrieval
    let rq = [
        ("mitochondria powerhouse atp", "mitochondria"),
        ("rust borrowing data races", "rust"),
        ("photosynthesis sunlight oxygen", "photosynthesis"),
        ("french revolution 1789", "french"),
        ("gradient descent loss", "gradient"),
    ];
    for i in 0..150 {
        let (q, sub) = rq[i % rq.len()];
        truth.insert(normalize(q), sub.to_string());
        work.push((q.to_string(), sub.to_string()));
    }
    // 15% familiar novel (core) / 15% unfamiliar novel (expert)
    for i in 0..150 {
        let q = format!("the rust cell water {}", i);
        truth.insert(normalize(&q), "ok".into());
        work.push((q, "ok".into()));
    }
    for i in 0..150 {
        let q = format!("zyxwv quantum flux {} capacitor", i);
        truth.insert(normalize(&q), "ok".into());
        work.push((q, "ok".into()));
    }
    // Shuffle deterministically (interleave repeats -> cache hits on 2nd pass).
    work.sort_by_key(|(q, _)| hash(q) % 10007);

    let mut c = Cascade {
        cache: ExactCache::new(1 << 20),
        suffix: SuffixModel::train(&corpus_refs),
        hdc,
        retrieval,
        familiar,
        core: Stub {
            skill: 0.70,
            bytes: 582_436,
            truth: truth.clone(),
        },
        expert: Stub {
            skill: 0.95,
            bytes: 1_500_000_000,
            truth: truth.clone(),
        },
        thresholds: Thresholds::default(),
        stats: HashMap::new(),
        total: 0,
        last_tier: None,
    };

    // Two passes: pass 2 shows memoization effect.
    for pass in 1..=2 {
        let (mut correct, mut expert_correct) = (0usize, 0usize);
        let mut bytes_touched: u128 = 0;
        for (q, ans) in &work {
            let a = c.ask(q);
            let ok = a.text == *ans || a.text.contains(ans.as_str());
            if ok {
                correct += 1;
            }
            c.grade(a.tier, ok);
            bytes_touched += c.bytes_to_tier(a.tier) as u128;
            // Always-expert counterfactual (same hash skill model).
            if (hash(&normalize(q)) % 1000) as f32 / 1000.0 < 0.95 {
                expert_correct += 1;
            }
        }
        println!("pass {}: cascade correct {}/{} ({:.1}%) | always-expert {:.1}% | avg bytes touched {:.0}",
            pass, correct, work.len(), 100.0 * correct as f32 / work.len() as f32,
            100.0 * expert_correct as f32 / work.len() as f32,
            bytes_touched as f64 / work.len() as f64);
    }
    println!();
    for line in c.panel_lines() {
        println!("{}", line);
    }
    println!("\nper-tier accuracy (graded):");
    for &t in &Tier::ALL {
        if let Some(st) = c.stats.get(t.name()) {
            if st.graded > 0 {
                println!(
                    "  {:<16} {}/{} = {:.1}%",
                    t.name(),
                    st.correct,
                    st.graded,
                    100.0 * st.correct as f32 / st.graded as f32
                );
            }
        }
    }
    println!(
        "\nresident total {} B; cheap tiers (cache..retrieval) {} B; expert working set {} B",
        c.resident_bytes(),
        [
            Tier::Cache,
            Tier::Rules,
            Tier::Ngram,
            Tier::Hdc,
            Tier::Retrieval
        ]
        .iter()
        .map(|&t| c.tier_bytes(t))
        .sum::<usize>(),
        c.tier_bytes(Tier::Expert)
    );
}
