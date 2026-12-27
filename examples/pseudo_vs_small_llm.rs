//! Pseudo-AI vs small-LLM parity bench (Stanley, 2026-12-12): natural
//! phrasings a SmolLM2-135M/360M-class model is expected to handle,
//! scored by expected substring. Pseudo side = conversational engine +
//! cascade with stub core/expert (escalation = pseudo miss). LLM side
//! run separately via teacher-generate on same prompts (docs).
//! Run: cargo run --release --example pseudo_vs_small_llm
use keimkern_studio::cascade::*;
use keimkern_studio::conversational;
use std::collections::HashMap;
use std::time::Instant;

struct Stub;
impl Responder for Stub {
    fn answer(&mut self, _q: &str) -> (String, f32) {
        ("ESCALATED".into(), 0.9)
    }
    fn resident_bytes(&self) -> usize {
        0
    }
}

fn main() {
    // (category, prompt, accepted substrings any-of, case-insensitive)
    let tasks: Vec<(&str, &str, Vec<&str>)> = vec![
        // math / reasoning
        ("math", "What is 17 + 25?", vec!["42"]),
        ("math", "What is 144 divided by 12?", vec!["12"]),
        (
            "math",
            "If a train travels 60 miles per hour for 2.5 hours, how far does it go?",
            vec!["150"],
        ),
        ("math", "What is 15 percent of 200?", vec!["30"]),
        ("math", "What is the square root of 81?", vec!["9"]),
        ("math", "Solve for x: 3x + 9 = 24", vec!["x = 5", "x=5"]),
        ("math", "How many minutes are in 3 hours?", vec!["180"]),
        ("math", "What is 7 factorial?", vec!["5040"]),
        (
            "math",
            "Convert 10 kilometers to miles",
            vec!["6.21", "6.2"],
        ),
        ("math", "What comes next: 2, 4, 8, 16, ?", vec!["32"]),
        // factual QA
        ("qa", "What is the capital of France?", vec!["paris"]),
        ("qa", "What is the capital of Japan?", vec!["tokyo"]),
        ("qa", "Who wrote Romeo and Juliet?", vec!["shakespeare"]),
        ("qa", "What is the chemical symbol for water?", vec!["h2o"]),
        ("qa", "How many days are in a leap year?", vec!["366"]),
        ("qa", "What planet is closest to the sun?", vec!["mercury"]),
        ("qa", "What is the largest ocean on Earth?", vec!["pacific"]),
        (
            "qa",
            "At what temperature does water boil in Celsius?",
            vec!["100"],
        ),
        (
            "qa",
            "How many sides does a hexagon have?",
            vec!["6", "six"],
        ),
        (
            "qa",
            "What year did humans first land on the Moon?",
            vec!["1969"],
        ),
        // code
        (
            "code",
            "Write a Python function to add two numbers",
            vec!["def ", "return"],
        ),
        (
            "code",
            "How do I print hello world in Rust?",
            vec!["println!"],
        ),
        (
            "code",
            "What does this code print: print(2 + 3 * 4)",
            vec!["14"],
        ),
        (
            "code",
            "Fix the spelling: teh functoin recieve",
            vec!["the function receive"],
        ),
        ("code", "Is this valid JSON: {\"a\": 1}", vec!["valid"]),
        (
            "code",
            "What is a variable in programming?",
            vec!["value", "store", "name"],
        ),
        ("code", "How do you start a comment in Python?", vec!["#"]),
        ("code", "What does HTML stand for?", vec!["hypertext"]),
        (
            "code",
            "Extract the email from: contact me at bob@example.com please",
            vec!["bob@example.com"],
        ),
        (
            "code",
            "Sort these numbers: 5, 2, 8, 1",
            vec!["1, 2, 5, 8", "1 2 5 8", "[1, 2, 5, 8]"],
        ),
        // tools / tasks
        (
            "tool",
            "Remind me to call mom tomorrow",
            vec!["remind", "call mom"],
        ),
        (
            "tool",
            "What day of the week is 2026-12-25?",
            vec!["friday"],
        ),
        (
            "tool",
            "How many days between 2026-01-01 and 2026-02-01?",
            vec!["31"],
        ),
        (
            "tool",
            "Search for rust ownership borrowing",
            vec!["ownership"],
        ),
        ("tool", "Calculate 45 * 12", vec!["540"]),
        (
            "tool",
            "Summarize: Cats are small mammals. Cats sleep a lot. Dogs are loyal animals.",
            vec!["cat"],
        ),
        ("tool", "Translate hello to Spanish", vec!["hola"]),
        (
            "tool",
            "What is the weather like today?",
            vec!["weather", "can't", "cannot", "don't have"],
        ),
        // conversation
        ("conv", "Hello!", vec!["hello", "hi", "hey"]),
        (
            "conv",
            "How are you?",
            vec!["well", "good", "fine", "great", "ready"],
        ),
        ("conv", "What is your name?", vec!["orion"]),
        (
            "conv",
            "Thank you very much",
            vec!["welcome", "anytime", "glad"],
        ),
        ("conv", "Goodbye", vec!["bye", "goodbye", "see you"]),
        ("conv", "What can you do?", vec!["help", "can", "answer"]),
        (
            "conv",
            "My name is Stanley",
            vec!["stanley", "nice", "hello"],
        ),
        ("conv", "What is my name?", vec!["stanley"]),
        (
            "conv",
            "I feel sad today",
            vec!["sorry", "here", "talk", "understand"],
        ),
        ("conv", "Tell me a joke", vec!["?", "why", "what"]),
    ];
    let mut conv = conversational::ConversationalEngine::default();
    let mut c = Cascade {
        cache: ExactCache::new(1 << 20),
        suffix: SuffixModel::train(&["the capital of france is paris"]),
        hdc: HdcMemory::new(),
        retrieval: Retrieval::index(&["rust ownership prevents data races"]),
        familiar: Default::default(),
        core: Stub,
        expert: Stub,
        thresholds: Thresholds::default(),
        stats: HashMap::new(),
        total: 0,
        last_tier: None,
    };
    let t0 = Instant::now();
    let mut by_cat: HashMap<&str, (usize, usize)> = HashMap::new();
    for (cat, q, wants) in &tasks {
        // API order approx: pseudo cascade, then conversational.
        let a = c.ask(q);
        let (text, tier) = if a.text == "ESCALATED" {
            match conv.respond(q) {
                Some(r) => (r.text, "conversational"),
                None => (a.text.clone(), a.tier.name()),
            }
        } else {
            (a.text.clone(), a.tier.name())
        };
        let low = text.to_lowercase();
        let ok = wants.iter().any(|w| low.contains(&w.to_lowercase()));
        let e = by_cat.entry(cat).or_insert((0, 0));
        e.1 += 1;
        if ok {
            e.0 += 1;
        }
        println!(
            "{} [{}] {:?} -> [{}] {:?}",
            if ok { "OK  " } else { "MISS" },
            cat,
            q,
            tier,
            text.chars().take(110).collect::<String>()
        );
    }
    let us = t0.elapsed().as_micros() as f64 / tasks.len() as f64;
    let (mut ok, mut n) = (0, 0);
    let mut cats: Vec<_> = by_cat.into_iter().collect();
    cats.sort();
    for (cat, (o, t)) in cats {
        println!("{cat}: {o}/{t}");
        ok += o;
        n += t;
    }

    // Held-out paraphrases (not tuned against) + generation-wins tasks
    // where pseudo SHOULD decline (escalation = correct behavior).
    let heldout: Vec<(&str, &str, Vec<&str>)> = vec![
        (
            "held",
            "What's the capital city of Germany?",
            vec!["berlin"],
        ),
        ("held", "How much is 20 percent of 50?", vec!["10"]),
        ("held", "What's the square root of 144?", vec!["12"]),
        ("held", "How many seconds are in 2 minutes?", vec!["120"]),
        ("held", "Who is the author of Hamlet?", vec!["shakespeare"]),
        (
            "held",
            "What's the biggest planet in our solar system?",
            vec!["jupiter"],
        ),
        ("held", "Convert 5 miles to kilometers", vec!["8.04", "8.0"]),
        ("held", "What is 9 factorial?", vec!["362880"]),
        ("held", "Sort the numbers 3, 1, 2", vec!["1, 2, 3"]),
        ("held", "Translate thank you to French", vec!["merci"]),
        ("gen", "Write a poem about autumn leaves", vec!["ESCALATED"]),
        (
            "gen",
            "Explain why the sky is blue in detail",
            vec!["ESCALATED"],
        ),
        (
            "gen",
            "Write a short story about a robot",
            vec!["ESCALATED"],
        ),
        (
            "gen",
            "What do you think about consciousness?",
            vec!["ESCALATED"],
        ),
    ];
    let (mut hok, mut hn) = (0, 0);
    for (cat, q, wants) in &heldout {
        let a = c.ask(q);
        let text = if a.text == "ESCALATED" {
            match conv.respond(q) {
                Some(r) => r.text,
                None => a.text.clone(),
            }
        } else {
            a.text.clone()
        };
        let ok = wants
            .iter()
            .any(|w| text.to_lowercase().contains(&w.to_lowercase()));
        hn += 1;
        if ok {
            hok += 1;
        }
        println!(
            "{} [{}] {:?} -> {:?}",
            if ok { "OK  " } else { "MISS" },
            cat,
            q,
            text.chars().take(90).collect::<String>()
        );
    }
    println!("HELDOUT+GEN {hok}/{hn}");
    println!(
        "TOTAL pseudo {ok}/{n} avg {us:.1} us/req resident {} B",
        c.resident_bytes()
    );
}
