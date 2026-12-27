//! Pseudo-AI conversational + coding focus bench (Stanley, 2026-12-12):
//! multi-turn conversation scripts (coherence, follow-ups, persona,
//! empathy, topic shifts, clarification, entity memory) and coding
//! tasks (multi-language templates, explain/debug/refactor/test-gen,
//! error diagnosis, concepts, git/sql/regex). Stub expert: escalation
//! = miss, except generation-wins where escalation is correct.
//! Run: cargo run --release --example pseudo_conv_code_bench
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

struct Harness {
    c: Cascade<Stub, Stub>,
    conv: conversational::ConversationalEngine,
}
impl Harness {
    fn new() -> Self {
        Harness {
            c: Cascade {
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
            },
            conv: conversational::ConversationalEngine::default(),
        }
    }
    fn ask(&mut self, q: &str) -> String {
        let a = self.c.ask(q);
        if a.text == "ESCALATED" {
            match self.conv.respond(q) {
                Some(r) => r.text,
                None => a.text.clone(),
            }
        } else {
            // keep conversational state in sync with pseudo-answered turns
            let _ = self.conv.respond(q);
            a.text.clone()
        }
    }
}

fn main() {
    // ---- multi-turn conversational scripts: (turn, any-of substrings) ----
    let scripts: Vec<Vec<(&str, Vec<&str>)>> = vec![
        vec![
            // entity memory + follow-up recall
            ("Hi, my name is Stanley", vec!["stanley"]),
            ("My dog is named Biscuit", vec!["biscuit"]),
            ("I live in Tacoma", vec!["tacoma"]),
            ("My favorite color is teal", vec!["teal"]),
            ("What is my dog's name?", vec!["biscuit"]),
            ("Where do I live?", vec!["tacoma"]),
            ("What is my favorite color?", vec!["teal"]),
            (
                "What do you know about me?",
                vec!["biscuit", "tacoma", "teal"],
            ),
        ],
        vec![
            // empathy arc + follow-ups
            ("I feel really tired today", vec!["tired", "rest", "sorry"]),
            ("Work was really hard", vec!["hard", "sorry", "rough"]),
            (
                "I am frustrated with this bug",
                vec!["frustrat", "sorry", "bug"],
            ),
            ("Tell me more", vec!["bug", "frustrat", "more", "what"]),
            ("Thanks, that helps", vec!["welcome", "anytime", "glad"]),
        ],
        vec![
            // persona consistency
            (
                "Are you human?",
                vec!["not human", "not a human", "ai", "pseudo"],
            ),
            (
                "Do you have feelings?",
                vec!["feelings", "don't", "do not", "simulate"],
            ),
            ("Who made you?", vec!["stanley", "synthexis", "stanbeyond"]),
            ("How old are you?", vec!["age", "built", "new", "don't"]),
            ("Do you sleep?", vec!["sleep", "don't", "do not", "no"]),
            ("Are you real?", vec!["real", "software", "program", "ai"]),
        ],
        vec![
            // topic shift + return + recap
            ("Let's talk about music", vec!["music"]),
            (
                "By the way, I love guitar",
                vec!["guitar", "music", "nice", "love"],
            ),
            (
                "Change the subject",
                vec!["topic", "talk about", "subject", "what"],
            ),
            ("What were we talking about?", vec!["music", "guitar"]),
            (
                "What did I just say?",
                vec!["talking about", "music", "guitar", "subject"],
            ),
        ],
        vec![
            // clarification + correction + decision help
            ("Do it", vec!["what", "which", "sure", "exactly"]),
            (
                "No, I meant the report",
                vec!["report", "sorry", "got it", "understood"],
            ),
            (
                "I can't decide between two jobs",
                vec!["pros", "cons", "decide", "options", "matter"],
            ),
            ("I don't know", vec!["options", "narrow", "help", "what"]),
            ("Maybe", vec!["maybe", "pros", "cons", "leaning", "unsure"]),
        ],
        vec![
            // smalltalk breadth + backchannel
            ("Good morning", vec!["morning", "hello", "hi"]),
            ("What's up?", vec!["much", "ready", "well", "help", "going"]),
            (
                "I passed my exam!",
                vec!["congrat", "great", "well done", "proud"],
            ),
            (
                "Interesting",
                vec!["interesting", "tell", "more", "exam", "what"],
            ),
            (
                "I'm bored",
                vec!["bored", "idea", "try", "game", "learn", "do"],
            ),
            ("Good night", vec!["night", "sleep", "rest", "see you"]),
        ],
        vec![
            // advice + plans + preferences
            (
                "How can I focus better?",
                vec!["focus", "distraction", "timer", "one thing", "break"],
            ),
            (
                "I am learning Rust",
                vec!["rust", "learning", "great", "nice"],
            ),
            ("What am I learning?", vec!["rust"]),
            (
                "I am going hiking this weekend",
                vec!["hiking", "weekend", "fun", "sounds"],
            ),
            (
                "How do I build a habit?",
                vec!["habit", "small", "daily", "routine", "cue"],
            ),
        ],
        vec![
            // apology / compliment / de-escalation
            (
                "Sorry about that",
                vec!["no worries", "fine", "okay", "apolog"],
            ),
            ("You are really helpful", vec!["thank", "glad", "kind"]),
            ("That's wrong", vec!["sorry", "correct", "right", "tell me"]),
            ("Can we just talk?", vec!["talk", "here", "mind", "chat"]),
        ],
    ];
    // ---- coding tasks (single-turn) ----
    let coding: Vec<(&str, Vec<&str>)> = vec![
        (
            "Write a JavaScript function to reverse a string",
            vec!["function", "split", "reverse"],
        ),
        (
            "Write a JavaScript function to check if a number is prime",
            vec!["function", "prime", "%"],
        ),
        (
            "Write a Rust function to compute factorial",
            vec!["fn factorial", "u64"],
        ),
        (
            "Write a Go function to add two numbers",
            vec!["func add", "int"],
        ),
        (
            "Write a Java method to reverse a string",
            vec!["string", "reverse"],
        ),
        ("Write C++ code for FizzBuzz", vec!["cout", "fizz"]),
        (
            "Write a TypeScript function to sum an array",
            vec!["function", "number"],
        ),
        (
            "How do I read a file in JavaScript?",
            vec!["readfile", "fs"],
        ),
        (
            "How do I make an HTTP GET request in Python?",
            vec!["requests.get", "urllib"],
        ),
        (
            "Write a SQL query to select all users older than 30",
            vec!["select", "where", "age"],
        ),
        (
            "Write a SQL query to count orders per customer",
            vec!["count", "group by"],
        ),
        (
            "Write a bash command to find all .rs files",
            vec!["find", "*.rs"],
        ),
        (
            "Explain this code: def add(a, b): return a + b",
            vec!["add", "function", "return"],
        ),
        (
            "What does this code do: for i in range(10): print(i)",
            vec!["loop", "print", "10"],
        ),
        (
            "Why am I getting a NullPointerException in Java?",
            vec!["null", "reference"],
        ),
        (
            "I get IndexError: list index out of range in Python, why?",
            vec!["index", "range", "length"],
        ),
        (
            "What does ModuleNotFoundError mean?",
            vec!["module", "install", "import"],
        ),
        (
            "Explain the borrow checker error in Rust",
            vec!["borrow", "ownership", "reference"],
        ),
        (
            "Write tests for a Python function called add",
            vec!["def test", "assert", "add"],
        ),
        (
            "Write a Jest test for a JavaScript function called sum",
            vec!["test(", "expect", "sum"],
        ),
        (
            "Write a Rust test for a function called is_even",
            vec!["#[test]", "assert", "is_even"],
        ),
        (
            "Rename variable x to count in: x = x + 1; print(x)",
            vec!["count = count + 1"],
        ),
        (
            "Remove debug prints from: print('hi')\nresult = compute()\nprint(result)",
            vec!["result = compute()"],
        ),
        (
            "What is recursion in programming?",
            vec!["itself", "base case"],
        ),
        (
            "What is a closure?",
            vec!["function", "capture", "scope", "variables"],
        ),
        ("What is the time complexity of binary search?", vec!["log"]),
        (
            "What is the difference between a stack and a queue?",
            vec!["lifo", "fifo", "last", "first"],
        ),
        (
            "How do I undo the last git commit?",
            vec!["git reset", "git revert"],
        ),
        (
            "How do I create a new git branch?",
            vec!["git branch", "git checkout -b", "git switch -c"],
        ),
        ("Give me a regex for an email address", vec!["@", "\\."]),
        (
            "What is async await in JavaScript?",
            vec!["promise", "async", "await"],
        ),
        (
            "Explain Big O notation",
            vec!["growth", "complexity", "input"],
        ),
        (
            "Write a Python function for binary search",
            vec!["def binary_search", "mid"],
        ),
        (
            "Write a Python function to check if two strings are anagrams",
            vec!["def", "sorted", "anagram"],
        ),
        (
            "Write a Python function to remove duplicates from a list",
            vec!["def", "set", "dict.fromkeys"],
        ),
        ("How do I sort a list in Rust?", vec!["sort"]),
        (
            "What does the len function do in Go?",
            vec!["length", "len"],
        ),
        (
            "Debug this: my loop never ends in Python while True",
            vec!["condition", "break", "infinite"],
        ),
        ("What is a hash map?", vec!["key", "value", "hash"]),
        (
            "Difference between TCP and UDP?",
            vec!["reliable", "connection", "udp", "tcp"],
        ),
    ];
    // held-out variants (paraphrases / new combos, not tuned individually)
    let held_conv: Vec<Vec<(&str, Vec<&str>)>> = vec![
        vec![
            ("My cat's name is Miso", vec!["miso"]),
            ("I work as a teacher", vec!["teacher"]),
            ("What's my cat called?", vec!["miso"]),
            ("What do I do for work?", vec!["teacher"]),
        ],
        vec![
            (
                "I feel anxious about tomorrow",
                vec!["anxious", "sorry", "breathe", "worry"],
            ),
            (
                "I got the job!",
                vec!["congrat", "great", "job", "well done"],
            ),
            ("You're welcome", vec!["thank", "kind", "appreciate"]),
        ],
    ];
    let held_code: Vec<(&str, Vec<&str>)> = vec![
        (
            "Write a Ruby function to reverse a string",
            vec!["def", "reverse"],
        ),
        (
            "Write a PHP function to add two numbers",
            vec!["function", "$a"],
        ),
        (
            "Write a Swift function to check if a number is even",
            vec!["func", "bool", "%"],
        ),
        (
            "Write a Kotlin function to compute factorial",
            vec!["fun factorial"],
        ),
        (
            "Why do I get a segmentation fault in C?",
            vec!["memory", "pointer", "invalid"],
        ),
        (
            "Write pytest tests for a function called factorial",
            vec!["def test", "factorial", "assert"],
        ),
        (
            "What is polymorphism in OOP?",
            vec!["form", "interface", "override", "type"],
        ),
        ("How do I stash changes in git?", vec!["git stash"]),
        (
            "Give me a regex for a hex color code",
            vec!["#", "[0-9a-f]"],
        ),
        (
            "Write a Go function to reverse a string",
            vec!["func", "rune", "reverse"],
        ),
    ];
    let gen = [
        "Write a full production web framework from scratch with novel architecture",
        "Debug my entire codebase, it doesn't work",
        "Write a poem about my compiler",
        "Design a new programming language and prove it Turing complete",
    ];

    let t0 = Instant::now();
    let (mut ok, mut n) = (0usize, 0usize);
    let run_scripts =
        |scripts: &Vec<Vec<(&str, Vec<&str>)>>, label: &str, ok: &mut usize, n: &mut usize| {
            for (si, script) in scripts.iter().enumerate() {
                let mut h = Harness::new();
                for (q, wants) in script {
                    let text = h.ask(q);
                    let low = text.to_lowercase();
                    let good = wants.iter().any(|w| low.contains(&w.to_lowercase()));
                    *n += 1;
                    if good {
                        *ok += 1;
                    }
                    println!(
                        "{} [{} s{}] {:?} -> {:?}",
                        if good { "OK  " } else { "MISS" },
                        label,
                        si,
                        q,
                        text.chars().take(90).collect::<String>()
                    );
                }
            }
        };
    run_scripts(&scripts, "conv", &mut ok, &mut n);
    let conv_ok = ok;
    let conv_n = n;
    let mut h = Harness::new();
    for (q, wants) in &coding {
        let text = h.ask(q);
        let low = text.to_lowercase();
        let good = wants.iter().any(|w| low.contains(&w.to_lowercase()));
        n += 1;
        if good {
            ok += 1;
        }
        println!(
            "{} [code] {:?} -> {:?}",
            if good { "OK  " } else { "MISS" },
            q,
            text.chars().take(90).collect::<String>()
        );
    }
    println!(
        "CONV {conv_ok}/{conv_n}  CODE {}/{}",
        ok - conv_ok,
        n - conv_n
    );
    let (mut hok, mut hn) = (0usize, 0usize);
    run_scripts(&held_conv, "held-conv", &mut hok, &mut hn);
    let mut h2 = Harness::new();
    for (q, wants) in &held_code {
        let text = h2.ask(q);
        let low = text.to_lowercase();
        let good = wants.iter().any(|w| low.contains(&w.to_lowercase()));
        hn += 1;
        if good {
            hok += 1;
        }
        println!(
            "{} [held-code] {:?} -> {:?}",
            if good { "OK  " } else { "MISS" },
            q,
            text.chars().take(90).collect::<String>()
        );
    }
    let mut gok = 0;
    let mut h3 = Harness::new();
    for q in gen {
        let text = h3.ask(q);
        let good = text == "ESCALATED";
        if good {
            gok += 1;
        }
        println!(
            "{} [gen] {:?} -> {:?}",
            if good { "OK  " } else { "MISS" },
            q,
            text.chars().take(80).collect::<String>()
        );
    }
    let us = t0.elapsed().as_micros() as f64 / (n + hn) as f64;
    println!("HELDOUT {hok}/{hn}");
    println!("GEN-DECLINE {gok}/{}", gen.len());
    println!(
        "TOTAL pseudo {ok}/{n} avg {us:.1} us/req resident {} B",
        h.c.resident_bytes() + h.conv.resident_bytes()
    );
}
