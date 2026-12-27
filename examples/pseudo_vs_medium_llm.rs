//! Pseudo-AI vs medium-LLM (3-8B class) parity bench (Stanley,
//! 2026-12-12): harder tasks a Spark-4B/Mellum-12B-class model is
//! expected to handle. Pseudo = cascade + conversational, stub
//! core/expert (escalation = miss, except generation-wins where
//! escalation is correct). Substring scoring, any-of.
//! Run: cargo run --release --example pseudo_vs_medium_llm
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
    let tasks: Vec<(&str, &str, Vec<&str>)> = vec![
        // multi-step reasoning / math
        ("reason","A shirt costs 40 dollars and is discounted by 25 percent, then 10 percent tax is added. What is the final price?",vec!["33"]),
        ("reason","What is the average of 12, 18, 24, and 30?",vec!["21"]),
        ("reason","What is the median of 3, 7, 9, 15, 21?",vec!["9"]),
        ("reason","A rectangle is 8 cm long and 5 cm wide. What is its area?",vec!["40"]),
        ("reason","A rectangle is 8 cm long and 5 cm wide. What is its perimeter?",vec!["26"]),
        ("reason","What is the area of a circle with radius 7? Use pi = 3.14",vec!["153.86"]),
        ("reason","If 5 workers build a wall in 12 days, how many days would 10 workers take at the same rate?",vec!["6"]),
        ("reason","Sara is twice as old as Tom. Tom is 9. How old is Sara?",vec!["18"]),
        ("reason","What is 20 percent more than 150?",vec!["180"]),
        ("reason","A price rises from 80 to 100. What is the percent increase?",vec!["25"]),
        ("reason","What is the remainder when 100 is divided by 7?",vec!["2"]),
        ("reason","A bag has 3 red and 5 blue marbles. What is the probability of picking red as a fraction?",vec!["3/8"]),
        ("reason","Two angles of a triangle are 50 and 60 degrees. What is the third angle?",vec!["70"]),
        ("reason","What is the greatest common factor of 36 and 48?",vec!["12"]),
        ("reason","If a car uses 8 liters per 100 km, how many liters for 350 km?",vec!["28"]),
        // logic
        ("logic","All cats are mammals. Whiskers is a cat. Is Whiskers a mammal?",vec!["yes"]),
        ("logic","Alice is taller than Bob. Bob is taller than Carol. Who is the tallest?",vec!["alice"]),
        ("logic","Alice is taller than Bob. Bob is taller than Carol. Who is the shortest?",vec!["carol"]),
        ("logic","If today is Wednesday, what day will it be in 10 days?",vec!["saturday"]),
        ("logic","A book has 240 pages. You read 15 pages per day. How many days to finish?",vec!["16"]),
        // code generation
        ("code","Write a Python function to compute the factorial of a number",vec!["def ","factorial"]),
        ("code","Write a Python function to check if a string is a palindrome",vec!["def ","palindrome","[::-1]"]),
        ("code","Write a Python function to reverse a string",vec!["def ","[::-1]"]),
        ("code","Write Python code for FizzBuzz up to 15",vec!["fizz","buzz"]),
        ("code","Write a Python function to find the maximum in a list",vec!["def ","max"]),
        ("code","Write a Python function to count vowels in a string",vec!["def ","vowel","aeiou"]),
        ("code","Write a Python function for the nth Fibonacci number",vec!["def ","fib"]),
        ("code","Write a Rust function to add two i32 numbers",vec!["fn ","i32"]),
        ("code","How do I create a list in Python?",vec!["[","]"]),
        ("code","What does len() do in Python?",vec!["length","number of"]),
        // long QA / knowledge
        ("qa","What is the chemical symbol for gold?",vec!["au"]),
        ("qa","Which planet is known as the Red Planet?",vec!["mars"]),
        ("qa","What is the powerhouse of the cell?",vec!["mitochondria"]),
        ("qa","Who painted the Mona Lisa?",vec!["da vinci","leonardo"]),
        ("qa","What is the largest mammal in the world?",vec!["blue whale"]),
        ("qa","How many bones are in the adult human body?",vec!["206"]),
        ("qa","What gas do plants absorb from the atmosphere?",vec!["carbon dioxide","co2"]),
        ("qa","What is the main function of red blood cells?",vec!["oxygen"]),
        ("qa","Passage: The Amazon rainforest covers much of South America. It is home to jaguars, sloths, and macaws. The Amazon River flows through it. Question: Which river flows through the Amazon rainforest?",vec!["amazon"]),
        ("qa","Passage: Marie Curie was born in Warsaw in 1867. She won two Nobel Prizes, in Physics and Chemistry. Question: In which city was Marie Curie born?",vec!["warsaw"]),
        // instruction following / transforms
        ("instr","List three colors",vec!["red","blue"]),
        ("instr","Name four animals",vec!["dog","cat"]),
        ("instr","Write the word hello in uppercase",vec!["HELLO"]),
        ("instr","Reverse the word stressed",vec!["desserts"]),
        ("instr","How many letters are in the word elephant?",vec!["8"]),
        ("instr","Count the words in: the quick brown fox jumps",vec!["5"]),
        ("instr","Sort these words alphabetically: banana, apple, cherry",vec!["apple, banana, cherry"]),
        ("instr","What is the first letter of the word galaxy?",vec!["g"]),
        ("instr","Give the acronym for National Aeronautics and Space Administration",vec!["nasa"]),
        ("instr","Remove the vowels from the word computer",vec!["cmptr"]),
        // dialogue depth (single-turn proxies)
        ("conv","I am planning a trip to Japan. What is its capital?",vec!["tokyo"]),
        ("conv","Can you help me learn Python?",vec!["python","help","yes","sure"]),
        ("conv","What should I do if I feel stressed?",vec!["breathe","rest","walk","talk","break"]),
        ("conv","Explain photosynthesis in one sentence",vec!["sunlight","light","plants"]),
        ("conv","Give me a tip for better sleep",vec!["sleep","screen","routine","dark","regular"]),
        ("conv","How do I make a cup of tea?",vec!["water","boil","steep","tea"]),
        ("conv","What are the benefits of exercise?",vec!["health","heart","muscle","energy"]),
        ("conv","Summarize: Exercise improves heart health. It also strengthens muscles and boosts mood. Regular exercise helps people sleep better.",vec!["exercise"]),
        // tool / data
        ("tool","Extract all numbers from: order 42 items for 199 dollars",vec!["42","199"]),
        ("tool","Is 2024 a leap year?",vec!["yes"]),
        ("tool","Convert 72 degrees Fahrenheit to Celsius",vec!["22.2","22"]),
        ("tool","How many hours are in a week?",vec!["168"]),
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
    let ask = |c: &mut Cascade<Stub, Stub>,
               conv: &mut conversational::ConversationalEngine,
               q: &str|
     -> String {
        let a = c.ask(q);
        if a.text == "ESCALATED" {
            match conv.respond(q) {
                Some(r) => r.text,
                None => a.text.clone(),
            }
        } else {
            a.text.clone()
        }
    };
    let t0 = Instant::now();
    let mut by_cat: HashMap<&str, (usize, usize)> = HashMap::new();
    for (cat, q, wants) in &tasks {
        let text = ask(&mut c, &mut conv, q);
        let low = text.to_lowercase();
        let ok = wants.iter().any(|w| low.contains(&w.to_lowercase()));
        let e = by_cat.entry(cat).or_insert((0, 0));
        e.1 += 1;
        if ok {
            e.0 += 1;
        }
        println!(
            "{} [{}] {:?} -> {:?}",
            if ok { "OK  " } else { "MISS" },
            cat,
            q,
            text.chars().take(100).collect::<String>()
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
    // generation-wins: pseudo must decline
    let gen = [
        "Write an essay about the future of AI",
        "Compose a sonnet about the ocean at dawn",
        "Design a novel algorithm for sorting in sublinear time and prove it",
        "What is your opinion on the best programming language and why, in depth?",
    ];
    let mut gok = 0;
    for q in gen {
        let text = ask(&mut c, &mut conv, q);
        let ok = text == "ESCALATED";
        if ok {
            gok += 1;
        }
        println!(
            "{} [gen] {:?} -> {:?}",
            if ok { "OK  " } else { "MISS" },
            q,
            text.chars().take(80).collect::<String>()
        );
    }
    // Held-out paraphrases / variants (not tuned against individually)
    let held: Vec<(&str, Vec<&str>)> = vec![
        ("What is the average of 10, 20, and 30?", vec!["20"]),
        (
            "A rectangle is 9 cm long and 4 cm wide. What is its area?",
            vec!["36"],
        ),
        ("What is 10 percent less than 200?", vec!["180"]),
        (
            "What is the greatest common factor of 24 and 36?",
            vec!["12"],
        ),
        (
            "Write a Python function to check if a number is even",
            vec!["def ", "is_even"],
        ),
        ("What is the chemical symbol for iron?", vec!["fe"]),
        ("List five fruits", vec!["apple", "banana"]),
        ("Reverse the word hello", vec!["olleh"]),
        ("How many letters are in the word banana?", vec!["6"]),
        (
            "If today is Monday, what day will it be in 3 days?",
            vec!["thursday"],
        ),
    ];
    let mut hok = 0;
    for (q, wants) in &held {
        let text = ask(&mut c, &mut conv, q);
        let ok = wants
            .iter()
            .any(|w| text.to_lowercase().contains(&w.to_lowercase()));
        if ok {
            hok += 1;
        }
        println!(
            "{} [held] {:?} -> {:?}",
            if ok { "OK  " } else { "MISS" },
            q,
            text.chars().take(80).collect::<String>()
        );
    }
    println!("HELDOUT {hok}/{}", held.len());
    println!("GEN-DECLINE {gok}/{}", gen.len());
    println!(
        "TOTAL pseudo {ok}/{n} avg {us:.1} us/req resident {} B",
        c.resident_bytes()
    );
}
