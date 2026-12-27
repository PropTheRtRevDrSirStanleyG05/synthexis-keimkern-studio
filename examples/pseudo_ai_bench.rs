//! Pseudo-AI cascade bench: expert-wake reduction with pseudo tier
//! on vs off, per-mechanism resolution, accuracy vs expected answers.
//! Synthetic workload, deterministic stubs — mechanics, not model quality.
//! Run: cargo run --release --example pseudo_ai_bench
use keimkern_studio::cascade::*;
use std::collections::HashMap;
use std::time::Instant;

struct Stub(f32, usize);
impl Responder for Stub {
    fn answer(&mut self, q: &str) -> (String, f32) {
        (format!("stub:{}", normalize(q)), self.0)
    }
    fn resident_bytes(&self) -> usize {
        self.1
    }
}

fn build(pseudo_on: bool) -> Cascade<Stub, Stub> {
    let mut c = Cascade {
        cache: ExactCache::new(1 << 20),
        suffix: SuffixModel::train(&["the capital of france is paris"]),
        hdc: HdcMemory::new(),
        retrieval: Retrieval::index(&["rust ownership prevents data races"]),
        familiar: ["the", "rust", "water", "cell"]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        core: Stub(0.7, 582_436),
        expert: Stub(0.95, 1 << 30),
        thresholds: Thresholds::default(),
        stats: HashMap::new(),
        total: 0,
        last_tier: None,
    };
    c.thresholds.pseudo_enabled = pseudo_on;
    let e = &mut c.thresholds.pseudo;
    e.bm25
        .add("rust ownership and borrowing prevent data races at compile time");
    e.bm25
        .add("photosynthesis converts sunlight water and carbon dioxide into oxygen");
    e.dictionary.insert(
        "serendipity".into(),
        "finding something good by chance".into(),
    );
    e.kg.insert(("france".into(), "capital".into()), "Paris".into());
    e.events
        .push(("2026-12-12".into(), "ship pseudo-ai".into()));
    e.contacts
        .insert("stanley".into(), "stanley@example.com".into());
    e.rules.facts.insert("raining".into());
    e.rules
        .rules
        .push((vec!["raining".into()], "ground wet".into()));
    e.rules
        .rules
        .push((vec!["ground wet".into()], "slippery".into()));
    let rows: Vec<(Vec<String>, String)> = [
        (vec!["sunny".into(), "high".into()], "no".into()),
        (vec!["sunny".into(), "normal".into()], "yes".into()),
        (vec!["overcast".into(), "high".into()], "yes".into()),
        (vec!["rain".into(), "normal".into()], "yes".into()),
    ]
    .to_vec();
    e.tree = Some((
        vec!["outlook".into(), "humidity".into()],
        pseudo_ai::train_tree(&rows, 4),
    ));
    e.classes = vec![
        (
            "code".into(),
            vec!["fn main() { let x = compute(); println!(\"{}\", x); }".into()],
        ),
        (
            "prose".into(),
            vec!["the quick brown fox jumps over the lazy dog".into()],
        ),
    ];
    c
}

fn main() {
    // (query, expected substring) — one+ per mechanism, plus novel
    // queries only core/expert should take (expected = stub).
    let workload: Vec<(&str, &str)> = vec![
        ("what is sqrt(144) + 2^3", "20"),
        ("15% of 200", "30"),
        ("solve 2x + 6 = 14", "x = 4"),
        ("derivative of 3x^2 + 2x - 5", "6x^1 + 2"),
        ("gcd 48 36", "12"),
        ("is 97 prime", "yes"),
        ("convert 5 km to miles", "3.107"), // rules tier, rounded
        ("how many gb in 2 tb", "2000 gb"),
        ("what day of week is 2026-12-12", "Saturday"),
        ("days between 2026-01-01 and 2026-01-31", "30 days"),
        ("2026-12-12 plus 30 days", "2027-01-11"),
        (
            "extract emails from: write a@b.com or c@d.org",
            "a@b.com, c@d.org",
        ),
        ("extract ips from: host 10.0.0.1 down", "10.0.0.1"),
        ("template greeting name=Stanley place=home", "Hello Stanley"),
        ("macro git-log n=5", "git log --oneline -5"),
        ("search: ownership borrowing data races", "rust ownership"),
        ("define serendipity", "finding something good by chance"),
        ("what is the capital of france", "Paris"),
        ("events on 2026-12-12", "ship pseudo-ai"),
        ("contact stanley", "stanley@example.com"),
        ("spellcheck: teh recieve", "the receive"),
        (
            "fix grammar: the the cat sat . then it slept",
            "The cat sat. Then it slept",
        ),
        ("lint: fn main() {", "unclosed"),
        ("typecheck: let x: i32 = \"hi\";", "type mismatch"),
        (
            "test output: result: 42 passed; 0 failed",
            "42 passed, 0 failed",
        ),
        ("path 3x3 start 0,0 goal 2,2 walls 1,0 1,1", "4 steps"),
        ("plan deploy", "run tests"),
        ("can we conclude slippery", "yes"),
        ("classify outlook=overcast humidity=high", "yes"),
        ("classify fn compute() { let y = run(); }", "code"),
        (
            "validate json {\"age\":3} against schema {\"type\":\"object\",\"required\":[\"age\"]}",
            "valid",
        ),
        ("is valid json: [1,2,", "invalid"),
        (
            "check citations: claim [1] and [2]. References: [1] A",
            "cited but not",
        ),
        // novel: must escalate (pseudo declines)
        ("write a poem about the moon", "stub:"),
        ("explain quantum chromodynamics deeply", "stub:"),
        ("design a novel distributed consensus protocol", "stub:"),
        ("zyxwv quantum flux capacitor", "stub:"),
    ];
    for pseudo_on in [false, true] {
        let mut c = build(pseudo_on);
        let t0 = Instant::now();
        let (mut correct, mut expert, mut core, mut pseudo) = (0, 0, 0, 0);
        let mut mech: HashMap<&str, usize> = HashMap::new();
        for (q, want) in &workload {
            if pseudo_on {
                if let Some(a) = c.thresholds.pseudo.answer(q) {
                    *mech.entry(a.mechanism).or_insert(0) += 1;
                }
            }
            let a = c.ask(q);
            if a.text.contains(want) {
                correct += 1;
            } else if pseudo_on {
                println!("  WRONG {:?} -> {:?} (want {:?})", q, a.text, want);
            }
            match a.tier {
                Tier::Expert => expert += 1,
                Tier::Core => core += 1,
                Tier::Pseudo => pseudo += 1,
                _ => {}
            }
        }
        let us = t0.elapsed().as_micros() as f64 / workload.len() as f64;
        println!(
            "pseudo {}: correct {}/{} expert-wakes {} core {} pseudo {} \
            resident {} B avg {:.1} us/req",
            if pseudo_on { "ON " } else { "OFF" },
            correct,
            workload.len(),
            expert,
            core,
            pseudo,
            c.resident_bytes(),
            us
        );
        if pseudo_on {
            let mut m: Vec<_> = mech.into_iter().collect();
            m.sort();
            for (k, v) in m {
                println!("  mechanism {:<22} {}", k, v);
            }
            for line in c.panel_lines() {
                println!("  {}", line);
            }
        }
    }
}
