//! Pseudo-AI round-2 bench: 25 mechanisms (spam/abuse filters
//! excluded per Stanley 2026-12-12), expert-wake ablation pseudo
//! on vs off through the real cascade. Synthetic queries, stub
//! core/expert — mechanics, not model quality.
//! Run: cargo run --release --example pseudo_more_bench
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
    c
}

fn main() {
    // One query per mechanism, in pitch order.
    let queries: &[&str] = &[
        "fsm support: my order is late",
        "regex from: abc123, def456 not: abc, 123",
        "program: 1->3, 2->5, 3->7, 4->9",
        "sat: (a or b) and (not a)",
        "tictactoe: XX.O.....",
        "expert: computer won't turn on, no lights",
        "workflow: if temp > 30 then fan on; temp=35",
        "sql users(name,age,city): list name,age where age>30 order age desc limit 5",
        "chord Cmaj7",
        "molar mass H2O",
        "anomalies: 1,1,1,50,1,1,1",
        "forecast: 1,2,3,4,5 next 2",
        "recommend: ratings alice:book1=5,book2=3 bob:book1=4,book3=5 carol:book2=4,book3=2 for alice",
        "language: bonjour le monde merci beaucoup pour votre aide",
        "topics 2: cats dogs pets | stocks bonds market | dogs puppies cats | market trading stocks",
        "kmeans 2: 0,0 0,1 10,10 10,11",
        "pca: 1,2 2,4 3,6 4,8",
        "pagerank: a->b b->c c->a c->b",
        "ppm: ababababab",
        "evolve: 1->3, 2->5, 3->7, 4->9",
        "edges: 0 0 0; 0 255 0; 0 0 0",
        "fingerprint: 0.0,0.5,1.0,0.5,0.0,-0.5,-1.0,-0.5",
        "clean csv: name,age\\n Alice ,30\\nBob,\\n Alice ,30\\nCAROL,25",
        "chart bar: apples=3, pears=5, figs=2",
        "projectile: v=20 angle=45",
        // Novel: must escalate past pseudo in both arms.
        "write a sonnet about entropy and loss",
        "explain why the treaty failed in your own words",
        "invent a new board game for three players",
    ];
    for on in [false, true] {
        let mut c = build(on);
        let t0 = Instant::now();
        let (mut pseudo, mut wakes) = (0usize, 0usize);
        for q in queries {
            let a = c.ask(q);
            if a.tier == Tier::Pseudo {
                pseudo += 1;
            }
            if matches!(a.tier, Tier::Core | Tier::Expert) {
                wakes += 1;
            }
            if on {
                println!(
                    "{:?} conf={:.2} {} => {}",
                    a.tier,
                    a.confidence,
                    q,
                    a.text
                        .chars()
                        .take(90)
                        .collect::<String>()
                        .replace('\n', " | ")
                );
            }
        }
        println!(
            "pseudo {}: resolved {}/{} expert-wakes {} \
                  resident-pseudo {} B in {:?}",
            if on { "ON " } else { "OFF" },
            pseudo,
            queries.len(),
            wakes,
            c.tier_bytes(Tier::Pseudo),
            t0.elapsed()
        );
    }
}
