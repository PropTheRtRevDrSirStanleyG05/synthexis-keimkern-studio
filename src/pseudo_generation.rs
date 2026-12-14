//! Training-free generative methods for Pseudo-AI.
//!
//! This module adds two constrained generators that need no neural weights or
//! corpus training:
//! - weighted probabilistic context-free grammars (PCFGs), with bounded,
//!   repeatable pseudorandom derivation using a fixed RNG seed and backtracking
//!   when a branch exceeds its depth budget;
//! - weighted finite-state transducers (FSTs), which emit text along bounded
//!   paths to user-declared accepting states.
//!
//! Both methods generate only from rules supplied in the request. They do not
//! infer facts, execute generated code, or claim that generated content is true.
//! They do not use Seed AI, Seed AI weights, or Seed AI APIs. Inputs, derivation
//! depth, search work, and output size are bounded.
//!
//! PCFG prompt format:
//! ```text
//! pcfg rng_seed=7 depth=8 start=S:
//! <S> -> 3: "Hello " <name> "!" | 1: "Hi " <name> "."
//! <name> -> "Ada" | "Lin"
//! ```
//! FST prompt format:
//! ```text
//! fst rng_seed=7 steps=6 start=ready accept=done:
//! ready -> greeting 3: "Hello "
//! ready -> greeting 1: "Good morning, "
//! greeting -> done 1: "friend!"
//! ```
use std::collections::{BTreeMap, BTreeSet};

const MAX_QUERY_BYTES: usize = 8 * 1024;
const MAX_OUTPUT_BYTES: usize = 2 * 1024;
const MAX_GRAMMAR_RULES: usize = 128;
const MAX_ALTERNATIVES: usize = 256;
const MAX_SYMBOLS_PER_ALTERNATIVE: usize = 64;
const MAX_TERMINAL_BYTES: usize = 512;
const MAX_DEPTH: usize = 16;
const MAX_FST_STEPS: usize = 32;
const MAX_FST_TRANSITIONS: usize = 256;
const MAX_SEARCH_NODES: usize = 4096;

pub const MECHANISMS: &[&str] = &["pcfg-generation", "finite-state-generation"];

#[derive(Clone, Debug, PartialEq)]
pub struct GenerationAnswer {
    pub text: String,
    /// Confidence refers to satisfying the declared grammar/path, not truth.
    pub confidence: f32,
    pub mechanism: &'static str,
}

#[derive(Clone, Debug)]
enum Symbol {
    Terminal(String),
    Nonterminal(String),
}

#[derive(Clone, Debug)]
struct Alternative {
    weight: u32,
    symbols: Vec<Symbol>,
}

#[derive(Clone, Debug)]
struct Pcfg {
    start: String,
    rules: BTreeMap<String, Vec<Alternative>>,
}

#[derive(Clone, Debug)]
struct Transition {
    target: String,
    weight: u32,
    output: String,
}

#[derive(Clone, Debug)]
struct Fst {
    start: String,
    accepts: BTreeSet<String>,
    steps: usize,
    edges: BTreeMap<String, Vec<Transition>>,
}

#[derive(Clone, Debug)]
struct Rng(u64);

impl Rng {
    fn new(rng_seed: u64) -> Self {
        Self(rng_seed ^ 0x9e37_79b9_7f4a_7c15 | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, upper: u64) -> u64 {
        if upper == 0 {
            0
        } else {
            self.next() % upper
        }
    }
}

fn hash_query_rng_seed(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn valid_ident(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        && name.len() <= 48
}

fn parse_ref(text: &str) -> Option<String> {
    let inner = text.trim().strip_prefix('<')?.strip_suffix('>')?.trim();
    valid_ident(inner).then(|| inner.to_string())
}

fn split_alternatives(text: &str) -> Option<Vec<&str>> {
    let mut alternatives = Vec::new();
    let mut quoted = false;
    let mut escaped = false;
    let mut start = 0;
    for (index, ch) in text.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
        } else if ch == '"' {
            quoted = true;
        } else if ch == '|' {
            alternatives.push(text[start..index].trim());
            start = index + ch.len_utf8();
        }
    }
    if quoted || escaped {
        return None;
    }
    alternatives.push(text[start..].trim());
    (!alternatives.is_empty() && alternatives.iter().all(|part| !part.is_empty()))
        .then_some(alternatives)
}

fn parse_quoted(text: &str) -> Option<(String, &str)> {
    let mut chars = text.char_indices();
    if chars.next()?.1 != '"' {
        return None;
    }
    let mut output = String::new();
    let mut escaped = false;
    for (index, ch) in chars {
        if escaped {
            output.push(match ch {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '"' => '"',
                '\\' => '\\',
                _ => return None,
            });
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            if output.len() > MAX_TERMINAL_BYTES {
                return None;
            }
            let end = index + ch.len_utf8();
            return Some((output, &text[end..]));
        } else {
            output.push(ch);
            if output.len() > MAX_TERMINAL_BYTES {
                return None;
            }
        }
    }
    None
}

fn optional_weight(text: &str) -> Option<(u32, &str)> {
    let trimmed = text.trim_start();
    let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
    let token = &trimmed[..end];
    if let Some(digits) = token.strip_suffix(':') {
        if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) {
            let weight = digits.parse::<u32>().ok()?;
            if weight == 0 {
                return None;
            }
            return Some((weight, trimmed[end..].trim_start()));
        }
    }
    Some((1, trimmed))
}

fn parse_symbols(text: &str) -> Option<(u32, Vec<Symbol>)> {
    let (weight, mut rest) = optional_weight(text)?;
    let mut symbols = Vec::new();
    while !rest.trim_start().is_empty() {
        rest = rest.trim_start();
        let (symbol, tail) = match rest.chars().next()? {
            '"' => {
                let (terminal, tail) = parse_quoted(rest)?;
                (Symbol::Terminal(terminal), tail)
            }
            '<' => {
                let end = rest.find('>')? + 1;
                let name = parse_ref(&rest[..end])?;
                (Symbol::Nonterminal(name), &rest[end..])
            }
            _ => return None,
        };
        symbols.push(symbol);
        if symbols.len() > MAX_SYMBOLS_PER_ALTERNATIVE {
            return None;
        }
        rest = tail;
    }
    (!symbols.is_empty()).then_some((weight, symbols))
}

fn command_options<'a>(header: &'a str, command: &str) -> Option<Vec<&'a str>> {
    let mut words = header.split_whitespace();
    let first = words.next()?;
    if first.eq_ignore_ascii_case("generate") {
        if !words.next()?.eq_ignore_ascii_case(command) {
            return None;
        }
    } else if !first.eq_ignore_ascii_case(command) {
        return None;
    }
    Some(words.collect())
}

fn named_options<'a>(header: &'a str, command: &str) -> Option<Vec<(&'a str, &'a str)>> {
    let fields = command_options(header, command)?;
    let mut options = Vec::new();
    let mut index = 0;
    while index < fields.len() {
        let field = fields[index];
        if let Some(value) = field.strip_prefix("--rng-seed=") {
            options.push(("rng_seed", value));
            index += 1;
        } else if field == "--rng-seed" {
            options.push(("rng_seed", *fields.get(index + 1)?));
            index += 2;
        } else {
            options.push(field.split_once('=')?);
            index += 1;
        }
    }
    Some(options)
}

fn parse_pcfg(header: &str, body: &str, query: &str) -> Option<(Pcfg, usize, u64)> {
    let mut start = "S".to_string();
    let mut depth = 8usize;
    let mut rng_seed = hash_query_rng_seed(query);
    for (key, value) in named_options(header, "pcfg")? {
        match key {
            "start" if valid_ident(value) => start = value.to_string(),
            "depth" => {
                depth = value.parse().ok()?;
                if depth > MAX_DEPTH {
                    return None;
                }
            }
            "rng_seed" => rng_seed = value.parse().ok()?,
            _ => return None,
        }
    }

    let mut rules = BTreeMap::<String, Vec<Alternative>>::new();
    let mut alternative_count = 0usize;
    for line in body.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if rules.len() >= MAX_GRAMMAR_RULES && !line.is_empty() {
            return None;
        }
        let (lhs, rhs) = line.split_once("->")?;
        let lhs = parse_ref(lhs.trim())?;
        let mut alternatives = Vec::new();
        for raw in split_alternatives(rhs)? {
            alternative_count += 1;
            if alternative_count > MAX_ALTERNATIVES {
                return None;
            }
            let (weight, symbols) = parse_symbols(raw)?;
            alternatives.push(Alternative { weight, symbols });
        }
        if rules.insert(lhs, alternatives).is_some() {
            return None;
        }
    }
    if !rules.contains_key(&start) {
        return None;
    }
    for alternatives in rules.values() {
        for alternative in alternatives {
            for symbol in &alternative.symbols {
                if let Symbol::Nonterminal(name) = symbol {
                    if !rules.contains_key(name) {
                        return None;
                    }
                }
            }
        }
    }
    Some((Pcfg { start, rules }, depth, rng_seed))
}

fn weighted_order(weights: &[u32], rng: &mut Rng) -> Vec<usize> {
    let mut remaining: Vec<usize> = (0..weights.len()).collect();
    let mut order = Vec::with_capacity(remaining.len());
    while !remaining.is_empty() {
        let total = remaining
            .iter()
            .map(|index| weights[*index] as u64)
            .sum::<u64>();
        let mut pick = rng.below(total);
        let mut selected = 0;
        for (position, index) in remaining.iter().enumerate() {
            let weight = weights[*index] as u64;
            if pick < weight {
                selected = position;
                break;
            }
            pick -= weight;
        }
        order.push(remaining.remove(selected));
    }
    order
}

fn expand_pcfg(
    name: &str,
    depth: usize,
    max_depth: usize,
    grammar: &Pcfg,
    rng: &mut Rng,
    nodes: &mut usize,
    output: &mut String,
) -> bool {
    if depth > max_depth || *nodes >= MAX_SEARCH_NODES {
        return false;
    }
    *nodes += 1;
    let Some(alternatives) = grammar.rules.get(name) else {
        return false;
    };
    let weights: Vec<u32> = alternatives
        .iter()
        .map(|alternative| alternative.weight)
        .collect();
    for index in weighted_order(&weights, rng) {
        let checkpoint = output.len();
        let mut success = true;
        for symbol in &alternatives[index].symbols {
            match symbol {
                Symbol::Terminal(text) => {
                    if output.len().saturating_add(text.len()) > MAX_OUTPUT_BYTES {
                        success = false;
                        break;
                    }
                    output.push_str(text);
                }
                Symbol::Nonterminal(child) => {
                    if !expand_pcfg(child, depth + 1, max_depth, grammar, rng, nodes, output) {
                        success = false;
                        break;
                    }
                }
            }
        }
        if success {
            return true;
        }
        output.truncate(checkpoint);
    }
    false
}

fn generate_pcfg(grammar: &Pcfg, depth: usize, rng_seed: u64) -> Option<String> {
    let mut rng = Rng::new(rng_seed);
    let mut nodes = 0usize;
    let mut output = String::new();
    expand_pcfg(
        &grammar.start,
        0,
        depth,
        grammar,
        &mut rng,
        &mut nodes,
        &mut output,
    )
    .then(|| output.trim().to_string())
    .filter(|text| !text.is_empty())
}

fn parse_fst(header: &str, body: &str, query: &str) -> Option<(Fst, u64)> {
    let mut start = "start".to_string();
    let mut accepts = BTreeSet::new();
    let mut steps = 8usize;
    let mut rng_seed = hash_query_rng_seed(query);
    for (key, value) in named_options(header, "fst")? {
        match key {
            "start" if valid_ident(value) => start = value.to_string(),
            "accept" => {
                for state in value.split(',') {
                    if !valid_ident(state) || !accepts.insert(state.to_string()) {
                        return None;
                    }
                }
            }
            "steps" => {
                steps = value.parse().ok()?;
                if steps == 0 || steps > MAX_FST_STEPS {
                    return None;
                }
            }
            "rng_seed" => rng_seed = value.parse().ok()?,
            _ => return None,
        }
    }
    if accepts.is_empty() {
        return None;
    }

    let mut edges = BTreeMap::<String, Vec<Transition>>::new();
    let mut count = 0usize;
    for line in body.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        count += 1;
        if count > MAX_FST_TRANSITIONS {
            return None;
        }
        let (source, rhs) = line.split_once("->")?;
        let source = source.trim();
        if !valid_ident(source) {
            return None;
        }
        let rhs = rhs.trim_start();
        let target_end = rhs.find(char::is_whitespace).unwrap_or(rhs.len());
        let target = &rhs[..target_end];
        if !valid_ident(target) {
            return None;
        }
        let (weight, output_text) = optional_weight(&rhs[target_end..])?;
        let (output, trailing) = parse_quoted(output_text.trim_start())?;
        if !trailing.trim().is_empty() {
            return None;
        }
        edges
            .entry(source.to_string())
            .or_default()
            .push(Transition {
                target: target.to_string(),
                weight,
                output,
            });
    }
    if !edges.contains_key(&start) {
        return None;
    }
    Some((
        Fst {
            start,
            accepts,
            steps,
            edges,
        },
        rng_seed,
    ))
}

fn walk_fst(
    state: &str,
    remaining_steps: usize,
    fst: &Fst,
    rng: &mut Rng,
    nodes: &mut usize,
    output: &mut String,
) -> bool {
    *nodes += 1;
    if *nodes > MAX_SEARCH_NODES {
        return false;
    }
    if fst.accepts.contains(state) {
        return !output.trim().is_empty();
    }
    if remaining_steps == 0 {
        return false;
    }
    let Some(transitions) = fst.edges.get(state) else {
        return false;
    };
    let weights: Vec<u32> = transitions
        .iter()
        .map(|transition| transition.weight)
        .collect();
    for index in weighted_order(&weights, rng) {
        let transition = &transitions[index];
        if output.len().saturating_add(transition.output.len()) > MAX_OUTPUT_BYTES {
            continue;
        }
        let checkpoint = output.len();
        output.push_str(&transition.output);
        if walk_fst(
            &transition.target,
            remaining_steps - 1,
            fst,
            rng,
            nodes,
            output,
        ) {
            return true;
        }
        output.truncate(checkpoint);
    }
    false
}

fn generate_fst(fst: &Fst, rng_seed: u64) -> Option<String> {
    let mut rng = Rng::new(rng_seed);
    let mut nodes = 0usize;
    let mut output = String::new();
    walk_fst(
        &fst.start,
        fst.steps,
        fst,
        &mut rng,
        &mut nodes,
        &mut output,
    )
    .then(|| output.trim().to_string())
    .filter(|text| !text.is_empty())
}

fn parse_request<'a>(query: &'a str, command: &str) -> Option<(&'a str, &'a str)> {
    let (header, body) = query.split_once(':')?;
    command_options(header, command).map(|_| (header, body))
}

pub fn answer(query: &str) -> Option<GenerationAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    if let Some((header, body)) = parse_request(query.trim(), "pcfg") {
        let (grammar, depth, rng_seed) = parse_pcfg(header.trim(), body, query)?;
        return generate_pcfg(&grammar, depth, rng_seed).map(|text| GenerationAnswer {
            text,
            confidence: 0.95,
            mechanism: "pcfg-generation",
        });
    }
    if let Some((header, body)) = parse_request(query.trim(), "fst") {
        let (fst, rng_seed) = parse_fst(header.trim(), body, query)?;
        return generate_fst(&fst, rng_seed).map(|text| GenerationAnswer {
            text,
            confidence: 0.95,
            mechanism: "finite-state-generation",
        });
    }
    None
}

/// Approximate code/table footprint; grammars and transducers are per-request.
pub fn resident_bytes() -> usize {
    12_288 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pseudo_ai::PseudoEngine;

    #[test]
    fn fixed_rng_seed_pcfg_generation_is_reproducible_and_within_grammar() {
        let prompt = r#"pcfg rng_seed=42 depth=8 start=S:
<S> -> 3: "I " <verb> " " <thing> "." | 1: "We " <verb> " " <thing> "."
<verb> -> 1: "like" | 1: "build"
<thing> -> 1: "Rust tools" | 1: "small games""#;
        let first = answer(prompt).unwrap();
        let second = answer(prompt).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            answer(&prompt.replacen("rng_seed=42", "--rng-seed=42", 1)).unwrap(),
            first
        );
        assert_eq!(
            answer(&prompt.replacen("rng_seed=42", "--rng-seed 42", 1)).unwrap(),
            first
        );
        assert!(answer(&prompt.replacen("rng_seed=42", "seed=42", 1)).is_none());
        let alias = prompt.replacen("pcfg", "generate pcfg", 1);
        assert_eq!(answer(&alias).unwrap(), first);
        assert_eq!(first.mechanism, "pcfg-generation");
        assert!(
            [
                "I like Rust tools.",
                "I like small games.",
                "I build Rust tools.",
                "I build small games.",
                "We like Rust tools.",
                "We like small games.",
                "We build Rust tools.",
                "We build small games.",
            ]
            .contains(&first.text.as_str()),
            "{}",
            first.text
        );
    }

    #[test]
    fn pcfg_backtracks_from_recursion_and_rejects_bad_grammars() {
        let recursive = r#"pcfg rng_seed=9 depth=0:
<S> -> 9: <S> | 1: "bounded"
"#;
        assert_eq!(answer(recursive).unwrap().text, "bounded");
        assert!(answer("pcfg: <S> -> <missing>").is_none());
        assert!(answer("pcfg: <S> -> 0: \"never\"").is_none());
        assert!(answer(&format!("pcfg: {}", "x".repeat(MAX_QUERY_BYTES))).is_none());
    }

    #[test]
    fn fst_generation_finds_an_accepting_path_within_step_bound() {
        let prompt = r#"fst rng_seed=3 start=ready accept=done steps=3:
ready -> dead 100: "bad "
ready -> middle 1: "good "
middle -> done 1: "path"
"#;
        let generated = answer(prompt).unwrap();
        assert_eq!(generated.text, "good path");
        assert_eq!(generated.mechanism, "finite-state-generation");
        assert_eq!(answer(prompt).unwrap(), generated);
        assert_eq!(
            answer(&prompt.replacen("rng_seed=3", "--rng-seed=3", 1)).unwrap(),
            generated
        );
        let alias = prompt.replacen("fst", "generate fst", 1);
        assert_eq!(answer(&alias).unwrap(), generated);

        let impossible = r#"fst start=loop accept=done steps=2:
loop -> loop 1: "x"
"#;
        assert!(answer(impossible).is_none());
    }

    #[test]
    fn pseudo_engine_routes_the_new_generators() {
        let prompt = "pcfg rng_seed=1: <S> -> \"Hello from Pseudo-AI.\"";
        let result = PseudoEngine::with_builtins().answer(prompt).unwrap();
        assert_eq!(result.text, "Hello from Pseudo-AI.");
        assert_eq!(result.mechanism, "pcfg-generation");
    }
}
