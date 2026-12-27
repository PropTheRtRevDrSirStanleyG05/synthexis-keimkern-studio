//! Natural intent routing bench: natural-phrasing queries through
//! the real cascade, natural routing on vs off (pseudo tier on in
//! both arms, so the delta is routing alone). Synthetic workload,
//! deterministic core/expert stubs — mechanics, not model quality.
//! Tool routes count separately: they plan, they do not execute or
//! answer. Anti-hijack queries must escalate in both arms.
//! Run: cargo run --release --example natural_intent_bench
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

fn build(natural_on: bool) -> Cascade<Stub, Stub> {
    let mut c = Cascade {
        cache: ExactCache::new(1 << 20),
        suffix: SuffixModel::train(&["the capital of france is paris"]),
        hdc: HdcMemory::new(),
        retrieval: Retrieval::index(&["unrelated filler document text"]),
        familiar: ["the", "rust", "water"]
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
    c.thresholds.natural_enabled = natural_on;
    let e = &mut c.thresholds.pseudo;
    e.bm25
        .add("rust ownership and borrowing prevent data races at compile time");
    e.bm25.add("photosynthesis converts sunlight into oxygen");
    e.contacts
        .insert("stanley".into(), "stanley@example.com".into());
    e.events
        .push(("2026-12-12".into(), "ship natural routing".into()));
    let rows: Vec<(Vec<String>, String)> = [
        (vec!["sunny".into(), "high".into()], "no".into()),
        (vec!["overcast".into(), "high".into()], "yes".into()),
        (vec!["rain".into(), "normal".into()], "yes".into()),
    ]
    .to_vec();
    e.tree = Some((
        vec!["outlook".into(), "humidity".into()],
        pseudo_ai::train_tree(&rows, 4),
    ));
    c
}

fn main() {
    // (natural query, expected substring, kind)
    // kind: answer = pseudo mechanism answers; plan = tool plan
    // only (labelled, not executed); escalate = must not resolve
    // at the pseudo tier in either arm.
    let workload: &[(&str, &str, &str)] = &[
        ("could you check the spelling of teh recieve?", "the receive", "answer"),
        ("please fix the grammar of the the cat sat . then it slept", "The cat sat", "answer"),
        ("lint this code: fn main() {", "unclosed", "answer"),
        ("extract all email addresses from write a@b.com or c@d.org", "a@b.com, c@d.org", "answer"),
        ("fill in the greeting template with name=Stanley place=home", "Hello Stanley", "answer"),
        ("search my docs for ownership borrowing data races", "rust ownership", "answer"),
        ("classify this: outlook is overcast and humidity is high", "yes", "answer"),
        ("validate this json: [1,2,", "invalid", "answer"),
        ("what's 12 times 8 plus 3", "99", "answer"),
        ("greatest common divisor of 48 and 36", "12", "answer"),
        ("how many miles are in 5 kilometers", "3.106856 miles", "answer"),
        ("what day does 2026-12-12 fall on?", "Saturday", "answer"),
        ("anything on my calendar on 2026-12-12?", "ship natural routing", "answer"),
        ("how can I reach Stanley?", "stanley@example.com", "answer"),
        ("find outliers in 1,1,1,50,1,1,1", "50", "answer"),
        ("forecast the next 2 values from 1,2,3,4,5", "6", "answer"),
        ("what language is this: bonjour le monde merci beaucoup", "fr", "answer"),
        ("make a regex matching abc123, def456 but not abc, 123", "[a-z]{3}[0-9]{3}", "answer"),
        ("best move in tic-tac-toe board XX.O.....", "best move", "answer"),
        ("balance the equation H2 + O2 -> H2O", "2 H2", "answer"),
        ("what notes are in the Cmaj7 chord", "C E G B", "answer"),
        ("make a bar chart of apples=3, pears=5", "pears", "answer"),
        ("clean up this csv: name,age\\n Alice ,30\\nBob,\\n Alice ,30", "Alice,30", "answer"),
        ("a projectile launched at 20 m/s at 45 degrees, how far does it go?", "range 40.77", "answer"),
        ("write sql for users(name,age): list name where age>30", "SELECT name FROM users", "answer"),
        ("shortest route from a to c using a->b b->c a->c", "a", "answer"),
        ("cluster these points into 2 groups: 0,0 0,1 10,10 10,11", "cluster", "answer"),
        ("summarize this text: Cats sleep all day in warm sunny spots. Dogs bark loudly at night outside. Cats nap again in the warm sun.", "Cats", "answer"),
        ("reword this sentence: I need help fast", "require", "answer"),
        ("I need support, my order is late", "support", "answer"),
        ("weather in Seattle", "tool plan (not executed)", "plan"),
        ("search the web for keimkern seed library", "tool plan (not executed)", "plan"),
        ("fetch https://example.com/page", "tool plan (not executed)", "plan"),
        // Anti-hijack / open-ended: must escalate past pseudo.
        ("what does spellcheck mean?", "stub:", "escalate"),
        ("explain how linting works", "stub:", "escalate"),
        ("write an essay about search engines", "stub:", "escalate"),
        ("don't spellcheck this: teh recieve", "stub:", "escalate"),
        ("fix the spelling and grammar of teh cat", "stub:", "escalate"),
        ("write a poem about the moon", "stub:", "escalate"),
        ("explain quantum chromodynamics deeply", "stub:", "escalate"),
        ("run git status", "stub:", "escalate"),
    ];
    for on in [false, true] {
        let mut c = build(on);
        let t0 = Instant::now();
        let (mut correct, mut pseudo, mut plans, mut core, mut expert) = (0, 0, 0, 0, 0);
        let mut intents: HashMap<&str, usize> = HashMap::new();
        for (q, want, kind) in workload {
            if on {
                if let Some(r) = c.natural_route(q) {
                    *intents.entry(r.intent).or_insert(0) += 1;
                }
            }
            let a = c.ask(q);
            let ok = match *kind {
                "escalate" => a.tier != Tier::Pseudo,
                _ => a.tier == Tier::Pseudo && a.text.contains(want),
            };
            if ok {
                correct += 1;
            } else if on {
                println!(
                    "  MISS {:?} -> {:?} {:?} (want {:?})",
                    q, a.tier, a.text, want
                );
            }
            match a.tier {
                Tier::Pseudo => {
                    pseudo += 1;
                    if a.text.starts_with("tool plan") {
                        plans += 1;
                    }
                }
                Tier::Core => core += 1,
                Tier::Expert => expert += 1,
                _ => {}
            }
        }
        let us = t0.elapsed().as_micros() as f64 / workload.len() as f64;
        println!(
            "natural {}: correct {}/{} pseudo {} (tool-plans {}) \
                  core {} expert-wakes {} generation-wakes {} \
                  resident-pseudo {} B avg {:.1} us/req",
            if on { "ON " } else { "OFF" },
            correct,
            workload.len(),
            pseudo,
            plans,
            core,
            expert,
            core + expert,
            c.tier_bytes(Tier::Pseudo),
            us
        );
        if on {
            let mut v: Vec<_> = intents.into_iter().collect();
            v.sort();
            println!(
                "  routed intents ({}): {}",
                v.iter().map(|(_, n)| n).sum::<usize>(),
                v.iter()
                    .map(|(i, n)| format!("{i}×{n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }
}
