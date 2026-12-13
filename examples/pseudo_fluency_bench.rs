//! Pseudo-AI fluency bench (Stanley, 2026-12-12): canned-template
//! fix + long-form. Held-out paraphrase intents, variation
//! distinctness/protected-token preservation, compositional
//! facts, extractive long-form structure/citations, constrained
//! Markov keyword inclusion, naturalness vs canned baseline.
//! Run: rustc -O --edition 2021 examples/pseudo_fluency_bench.rs -o /tmp/pfb && /tmp/pfb
#[path = "../src/pseudo_fluency.rs"]
mod pseudo_fluency;
use pseudo_fluency::*;
use std::collections::{HashMap, HashSet};

fn main() {
    let voice = Voice::orion(42);

    // 1. Held-out novel-phrasing intents (not exemplars).
    let held_out: &[(&str, &str)] = &[
        ("heyy how is it going", "greeting"),
        ("morning! how are things", "greeting"),
        ("pls dont let me forget to call mum", "reminder"),
        ("set an alarm so i remember", "reminder"),
        ("can u summarise that article", "summarize"),
        ("tldr of this document pls", "summarize"),
        ("what does this error mean", "explain"),
        ("describe how this works", "explain"),
        ("my code is broken, help", "code_help"),
        ("write a function to sort a list", "code_help"),
        ("is it gonna rain at the weekend", "weather"),
        ("temperature outside today", "weather"),
        ("look this up online for me", "search"),
        ("search the web for seeded inference", "search"),
        ("thx so much", "thanks"),
        ("appreciate it a lot", "thanks"),
        ("cya later", "farewell"),
        ("good night, talk soon", "farewell"),
        ("write a long article about reservoirs", "long_form"),
        ("detailed writeup on the conductor", "long_form"),
    ];
    let mut intent_ok = 0;
    for (q, want) in held_out {
        match fuzzy_intent(q, BUILTIN_INTENTS, 0.35) {
            Some((got, _)) if got == *want => intent_ok += 1,
            other => println!("  intent miss: {:?} want {} got {:?}",
                q, want, other),
        }
    }
    let declines = ["quantum chromodynamics lattice gauge theory",
        "photosynthesis chlorophyll reaction centre",
        "the mitochondria is the powerhouse"];
    let decline_ok = declines.iter()
        .filter(|q| fuzzy_intent(q, BUILTIN_INTENTS, 0.45).is_none())
        .count();
    println!("fuzzy intent held-out: {}/{}  unrelated declined: {}/{}",
        intent_ok, held_out.len(), decline_ok, declines.len());

    // 2. Variation distinctness + protected preservation.
    let template = "Done, Stanley: the big library is ready and it \
        is fast to use because the design is simple. \
        Orion-Synthexis holds 23 seed files and runs in 12 ms.";
    let vars = variations(template, &voice, 20);
    let uniq: HashSet<&String> = vars.iter().collect();
    let protected_ok = vars.iter().all(|v| v.contains("23")
        && v.contains("12") && v.contains("Orion-Synthexis")
        && v.contains("Stanley"));
    println!("variations: {}/20 distinct, protected tokens intact: {}",
        uniq.len(), protected_ok);
    for v in vars.iter().take(3) { println!("  e.g. {}", v); }

    // 3. Template bank rendering across turns.
    let mut slots = HashMap::new();
    slots.insert("name", "Stanley");
    slots.insert("n", "23");
    let bank = ["Done, {name}: {n} files are ready.",
        "{name}, all {n} files are set and good to go.",
        "That is sorted, {name} — {n} files ready to use."];
    let renders: Vec<String> = (0..12u64).filter_map(|t| {
        render_variants(&bank, &slots, &voice.for_turn(t))
    }).collect();
    let uniq_r: HashSet<&String> = renders.iter().collect();
    println!("template bank renders: {}/12 distinct", uniq_r.len());

    // 4. Compositional facts.
    let facts = vec![
        Fact::new("the seeded library", "is", "non-resident"),
        Fact::new("the seeded library", "holds", "23 seed files"),
        Fact::new("the seeded library", "streams", "tiles on demand"),
        Fact::new("the pseudo tier", "is", "deterministic"),
        Fact::new("the pseudo tier", "answers", "exact tasks instantly"),
        Fact::new("the conductor", "wakes", "experts only on need"),
    ];
    let composed = compose_facts(&facts, &voice).unwrap();
    println!("composed facts: {}", composed);

    // 5. Long-form extractive stitching.
    let sources = vec![
        Source { title: "Seeded inference notes".into(), text:
            "Seeded weights are generated from compact coefficients. \
             The coefficients stay small while weights stream tile by tile. \
             Inactive experts cost no resident memory at all. \
             Generation discards each tile after use. \
             The active budget caps how many parameters run at once.".into() },
        Source { title: "Pseudo-AI notes".into(), text:
            "Pseudo-AI tiers answer exact tasks deterministically. \
             Symbolic math never hallucinates arithmetic results. \
             Retrieval answers cite their sources verbatim. \
             However, open-ended writing still needs generation. \
             Tool calling lets deterministic tiers reach the web.".into() },
        Source { title: "Conductor notes".into(), text:
            "The conductor routes each request to a single best expert. \
             Blending happens only when confidence runs low. \
             A verifier checks blended answers before serving them. \
             Mixing therefore rescues rather than degrades answers.".into() },
    ];
    let article = long_form("seeded inference and pseudo-AI",
        &sources, &voice, 4).unwrap();
    let words = article.split_whitespace().count();
    let sections = article.matches("\n## ").count();
    let citations = article.matches("[1]").count()
        + article.matches("[2]").count()
        + article.matches("[3]").count();
    println!("long-form: {} words, {} sections, {} citations",
        words, sections, citations);
    println!("---\n{}\n---", article);
    let no_source = answer("write an essay about seeded inference",
        &voice).is_none();
    println!("long-form without sources declines: {}", no_source);

    // 6. Constrained Markov.
    let corpus = [
        "the seeded library holds experts on disk and streams tiles",
        "the seeded library keeps inactive experts out of memory",
        "experts on disk cost nothing until the router wakes them",
        "the router wakes experts when confidence runs low",
        "memory stays flat while the library grows on disk",
        "tiles stream from disk and vanish after use",
    ];
    let markov = ConstrainedMarkov::train(&corpus);
    let mut kw_ok = 0;
    for t in 0..10u64 {
        if let Some((out, _)) = markov.generate("the seeded",
            &["disk"], 10, &voice.for_turn(t)) {
            if out.contains("disk") { kw_ok += 1; }
        }
    }
    println!("constrained Markov keyword inclusion: {}/10", kw_ok);

    // 7. Naturalness: canned vs varied.
    let canned: Vec<String> = (0..12).map(|_| template.to_string())
        .collect();
    let c = naturalness(&canned);
    let v = naturalness(&vars);
    println!("naturalness canned: distinct2 {:.3} repetition {:.3} \
        sent-var {:.1} connectors {:.3}",
        c.distinct2, c.repetition, c.sentence_len_variance,
        c.connector_density);
    println!("naturalness varied: distinct2 {:.3} repetition {:.3} \
        sent-var {:.1} connectors {:.3}",
        v.distinct2, v.repetition, v.sentence_len_variance,
        v.connector_density);
    println!("fluency resident bytes (tables): {}", resident_bytes());
}
