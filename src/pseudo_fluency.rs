//! Pseudo-AI fluency layer (Stanley, 2026-12-12): fix templates
//! feeling canned on novel phrasing + long-form fluency, without
//! generation. Mechanisms:
//!   - paraphrase variation engine: synonym groups, contraction
//!     toggling by voice formality, structure transforms
//!     (because->since fronting, sentence join/split), discourse
//!     openers; seeded RNG so a persona is consistent per seed and
//!     varied across seeds/turns. Protected tokens (numbers,
//!     proper nouns, code spans, URLs, quotes) are never altered.
//!   - template rendering from variant banks with slot filling.
//!   - compositional sentence generation from facts/KG triples:
//!     subject grouping, pronoun substitution, relative clauses,
//!     discourse connectors, optional citations.
//!   - extractive long-form stitching: outline -> sections ->
//!     MMR-selected cited sentences with connectors, intro and
//!     conclusion composed (not fabricated: body sentences are
//!     verbatim from sources, every one cited).
//!   - constrained Markov blending: order-2 chain, seeded
//!     weighted sampling, topic-keyword bias + rejection.
//!   - fuzzy intent matching for novel phrasing: canonical
//!     synonyms + token Dice + char-trigram Dice + edit-distance
//!     token alignment against intent exemplars.
//!   - naturalness metrics: distinct-1/2, repetition, sentence
//!     length variance, connector density.
//! Honest ceiling: this varies and stitches; it does not invent
//! content. Long-form without sources declines, as does paraphrase
//! with nothing safe to change. Standalone module, no dependencies.

use std::collections::{HashMap, HashSet};

// ================= seeded RNG =================
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E3779B97F4A7C15 | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
    pub fn chance(&mut self, p: f32) -> bool {
        (self.next_u64() % 10_000) as f32 / 10_000.0 < p
    }
    pub fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }
}
pub fn hash_seed(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

// ================= persona voice =================
#[derive(Clone, Debug)]
pub struct Voice {
    pub name: &'static str,
    /// 0 casual .. 1 formal (contractions, opener/connector pools)
    pub formality: f32,
    /// 0 neutral .. 1 warm (openers, closers, acknowledgement)
    pub warmth: f32,
    /// 0 terse .. 1 expansive (connector/opener frequency)
    pub verbosity: f32,
    pub seed: u64,
}
impl Voice {
    pub fn orion(seed: u64) -> Self {
        Voice {
            name: "Orion-Synthexis",
            formality: 0.35,
            warmth: 0.6,
            verbosity: 0.5,
            seed,
        }
    }
    pub fn formal(seed: u64) -> Self {
        Voice {
            name: "formal",
            formality: 0.9,
            warmth: 0.3,
            verbosity: 0.6,
            seed,
        }
    }
    pub fn casual(seed: u64) -> Self {
        Voice {
            name: "casual",
            formality: 0.1,
            warmth: 0.8,
            verbosity: 0.4,
            seed,
        }
    }
    /// Advance per turn: same persona, fresh variation each reply,
    /// reproducible for a given (seed, turn).
    pub fn for_turn(&self, turn: u64) -> Voice {
        let mut v = self.clone();
        v.seed = self.seed ^ turn.wrapping_mul(0x2545F4914F6CDD1D);
        v
    }
    fn rng(&self, salt: &str) -> Rng {
        Rng::new(self.seed ^ hash_seed(salt))
    }
}

// ================= variation engine =================
const SYN_GROUPS: &[&[&str]] = &[
    &["big", "large", "sizeable"],
    &["small", "compact", "modest"],
    &["fast", "quick", "rapid"],
    &["slow", "gradual", "unhurried"],
    &["happy", "glad", "pleased"],
    &["sad", "unhappy", "down"],
    &["good", "solid", "sound"],
    &["bad", "poor", "weak"],
    &["important", "key", "central"],
    &["use", "apply", "employ"],
    &["make", "build", "create"],
    &["get", "obtain", "receive"],
    &["show", "display", "present"],
    &["help", "assist", "support"],
    &["start", "begin", "kick off"],
    &["end", "finish", "wrap up"],
    &["buy", "purchase", "pick up"],
    &["ask", "inquire", "check"],
    &["tell", "inform", "let know"],
    &["need", "require", "call for"],
    &["want", "would like", "wish for"],
    &["very", "highly", "really"],
    &["often", "frequently", "regularly"],
    &["always", "invariably", "consistently"],
    &["about", "roughly", "around"],
    &["many", "numerous", "plenty of"],
    &["check", "verify", "confirm"],
    &["fix", "repair", "sort out"],
    &["try", "attempt", "give it a go"],
    &["keep", "retain", "hold onto"],
    &["change", "adjust", "modify"],
    &["add", "include", "bring in"],
    &["remove", "drop", "take out"],
    &["choose", "pick", "select"],
    &["think", "believe", "reckon"],
    &["say", "mention", "note"],
    &["work", "function", "operate"],
    &["run", "execute", "launch"],
    &["store", "save", "keep"],
    &["send", "forward", "pass along"],
    &["find", "locate", "track down"],
    &["look", "check", "glance"],
    &["new", "fresh", "recent"],
    &["old", "earlier", "previous"],
    &["easy", "simple", "straightforward"],
    &["hard", "difficult", "tricky"],
    &["clear", "plain", "obvious"],
    &["sure", "certain", "confident"],
    &["ready", "set", "prepared"],
    &["next", "following", "upcoming"],
    &["first", "initial", "opening"],
    &["last", "final", "closing"],
    &["main", "primary", "principal"],
    &["whole", "entire", "full"],
    &["way", "approach", "method"],
    &["also", "as well", "too"],
    &["but", "however", "though"],
    &["so", "therefore", "as a result"],
    &["because", "since", "as"],
    &["if", "when", "provided"],
    &["maybe", "perhaps", "possibly"],
    &["probably", "likely", "most likely"],
    &["actually", "in fact", "really"],
    &["just", "simply", "only"],
    &["now", "currently", "at the moment"],
    &["later", "afterwards", "down the line"],
    &["soon", "shortly", "before long"],
    &["today", "this day"],
    &["great", "excellent", "fantastic"],
    &["nice", "pleasant", "lovely"],
    &["interesting", "noteworthy", "curious"],
    &["useful", "handy", "helpful"],
    &["strong", "robust", "sturdy"],
    &["light", "lightweight", "lean"],
    &["heavy", "weighty", "dense"],
    &["busy", "occupied", "tied up"],
    &["able", "capable", "equipped"],
    &["willing", "happy", "glad"],
];
const CONTRACTIONS: &[(&str, &str)] = &[
    ("do not", "don't"),
    ("cannot", "can't"),
    ("will not", "won't"),
    ("it is", "it's"),
    ("i am", "i'm"),
    ("you are", "you're"),
    ("we are", "we're"),
    ("they are", "they're"),
    ("that is", "that's"),
    ("there is", "there's"),
    ("i will", "i'll"),
    ("you will", "you'll"),
    ("i have", "i've"),
    ("we have", "we've"),
    ("is not", "isn't"),
    ("are not", "aren't"),
    ("does not", "doesn't"),
    ("did not", "didn't"),
    ("would not", "wouldn't"),
    ("could not", "couldn't"),
    ("should not", "shouldn't"),
    ("let us", "let's"),
];
const OPENERS_WARM: &[&str] = &[
    "Honestly, ",
    "Good news — ",
    "Here's the thing: ",
    "Quick note: ",
    "Worth knowing: ",
];
const OPENERS_FORMAL: &[&str] = &["In short, ", "To summarize, ", "Notably, ", "In practice, "];
const CONNECTORS_ADD: &[&str] = &[
    "Also, ",
    "On top of that, ",
    "Beyond that, ",
    "Alongside that, ",
];
const CONNECTORS_ADD_FORMAL: &[&str] = &[
    "Furthermore, ",
    "Additionally, ",
    "Moreover, ",
    "In addition, ",
];
const CONNECTORS_CONTRAST: &[&str] =
    &["That said, ", "Even so, ", "On the other hand, ", "Still, "];
const CONNECTORS_RESULT: &[&str] = &["As a result, ", "That means ", "So, ", "In turn, "];

fn is_protected(core: &str, sentence_start: bool) -> bool {
    if core.is_empty() {
        return true;
    }
    if core.chars().any(|c| c.is_ascii_digit()) {
        return true;
    }
    if core.contains("://")
        || core.contains('@')
        || core.contains('_')
        || core.contains('/')
        || core.contains('\\')
    {
        return true;
    }
    // Proper noun: capitalized and not a common sentence word;
    // "I" always. Sentence-initial names ("Stanley, ...") are
    // protected too — lowercasing them after an opener is the
    // canned-template tell this layer exists to remove.
    if core == "I" {
        return true;
    }
    if core
        .chars()
        .next()
        .map(|c| c.is_uppercase())
        .unwrap_or(false)
    {
        const COMMON: &[&str] = &[
            "the", "it", "this", "that", "done", "here", "there", "what", "how", "when", "why",
            "who", "all", "one", "first", "next", "also", "but", "and", "so", "if", "in", "on",
            "for", "with", "a", "an", "good", "great", "quick", "worth", "honestly", "note",
            "sure", "yes", "no", "well", "now", "then",
        ];
        let lc = core.to_lowercase();
        let in_syn = SYN_GROUPS.iter().any(|g| g.contains(&lc.as_str()));
        if !in_syn && (!sentence_start || !COMMON.contains(&lc.as_str())) {
            return true;
        }
    }
    // ALL-CAPS acronyms.
    if core.len() > 1 && core.chars().all(|c| !c.is_lowercase()) {
        return true;
    }
    false
}
fn split_punct(w: &str) -> (String, String, String) {
    let lead: String = w
        .chars()
        .take_while(|c| !c.is_alphanumeric() && *c != '\'')
        .collect();
    let rest = &w[lead.len()..];
    let trail_len = rest
        .chars()
        .rev()
        .take_while(|c| !c.is_alphanumeric() && *c != '\'')
        .map(|c| c.len_utf8())
        .sum::<usize>();
    let core = &rest[..rest.len() - trail_len];
    (
        lead,
        core.to_string(),
        rest[rest.len() - trail_len..].to_string(),
    )
}
fn title(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}
fn sentences_of(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let s = cur.trim().to_string();
            if s.split_whitespace().count() >= 2 {
                out.push(s);
            }
            cur.clear();
        }
    }
    let s = cur.trim().to_string();
    if s.split_whitespace().count() >= 2 {
        out.push(s);
    }
    out
}

/// Structure transforms on one sentence (meaning-preserving).
fn structure_vary(sent: &str, rng: &mut Rng) -> String {
    let lower = sent.to_lowercase();
    // "A because B." -> "Since B, a." (fronted reason)
    if let Some(i) = lower.find(" because ") {
        if rng.chance(0.6) {
            let a = sent[..i].trim();
            let b = sent[i + 9..].trim().trim_end_matches('.');
            if a.split_whitespace().count() >= 2
                && b.split_whitespace().count() >= 2
                && !a.contains(',')
            {
                let a_low = {
                    let first = a.split_whitespace().next().unwrap_or("");
                    if is_protected(first, true) || first == "I" {
                        a.to_string()
                    } else {
                        let mut cs = a.chars();
                        match cs.next() {
                            Some(f) => f.to_lowercase().collect::<String>() + cs.as_str(),
                            None => a.to_string(),
                        }
                    }
                };
                return format!("Since {}, {}.", b, a_low);
            }
        }
    }
    // "A, and B" long sentence -> split with additive connector.
    if sent.split_whitespace().count() >= 14 {
        if let Some(i) = lower.find(", and ") {
            if rng.chance(0.5) {
                let a = sent[..i].trim();
                let b = sent[i + 6..].trim().trim_end_matches('.');
                if b.split_whitespace().count() >= 4 {
                    return format!("{}. {}{}.", a, rng.pick(CONNECTORS_ADD), title(b));
                }
            }
        }
    }
    sent.to_string()
}

/// Vary one text: synonym swaps (seeded choice among group
/// alternatives), contraction toggling by formality, structure
/// transforms, optional discourse opener, short-sentence joining.
/// `strength` 0..1 = per-eligible-word swap probability scale.
/// Returns None when nothing changed (fail upward, never echo
/// pretending to paraphrase).
pub fn vary(text: &str, voice: &Voice, strength: f32) -> Option<String> {
    let mut rng = voice.rng(text);
    let sents = sentences_of(text);
    if sents.is_empty() {
        return None;
    }
    let mut changed = false;
    let mut out_sents: Vec<String> = Vec::new();
    for (si, sent) in sents.iter().enumerate() {
        let mut s = structure_vary(sent, &mut rng);
        if s != *sent {
            changed = true;
        }
        // Contraction toggle (phrase level, before word swaps).
        let mut low = s.to_lowercase();
        if voice.formality < 0.6 {
            for (long, short) in CONTRACTIONS {
                if low.contains(long) && rng.chance(0.8) {
                    s = replace_case_insensitive(&s, long, short);
                    low = s.to_lowercase();
                    changed = true;
                }
            }
        } else {
            for (long, short) in CONTRACTIONS {
                if low.contains(short) && rng.chance(0.8) {
                    s = replace_case_insensitive(&s, short, long);
                    low = s.to_lowercase();
                    changed = true;
                }
            }
        }
        // Word-level synonym swaps, protected tokens untouched.
        let words: Vec<&str> = s.split_whitespace().collect();
        let mut out_words: Vec<String> = Vec::new();
        for (wi, w) in words.iter().enumerate() {
            let (lead, core, trail) = split_punct(w);
            let sentence_start = wi == 0;
            if is_protected(&core, sentence_start) || core.contains('`') || core.contains('"') {
                out_words.push(w.to_string());
                continue;
            }
            let lc = core.to_lowercase();
            let group = SYN_GROUPS.iter().find(|g| g.contains(&lc.as_str()));
            match group {
                Some(g) if rng.chance(0.25 + 0.65 * strength) => {
                    let alts: Vec<&&str> = g.iter().filter(|a| **a != lc.as_str()).collect();
                    if alts.is_empty() {
                        out_words.push(w.to_string());
                    } else {
                        let alt = **rng.pick(&alts);
                        let alt = if core
                            .chars()
                            .next()
                            .map(|c| c.is_uppercase())
                            .unwrap_or(false)
                        {
                            title(alt)
                        } else {
                            alt.to_string()
                        };
                        out_words.push(format!("{}{}{}", lead, alt, trail));
                        changed = true;
                    }
                }
                _ => out_words.push(w.to_string()),
            }
        }
        let mut joined = out_words.join(" ");
        // Discourse opener on first sentence, voice-gated.
        if si == 0 && sents.len() >= 1 && rng.chance(0.15 + 0.45 * voice.warmth * voice.verbosity) {
            let pool: &[&str] = if voice.formality >= 0.6 {
                OPENERS_FORMAL
            } else {
                OPENERS_WARM
            };
            let opener = *rng.pick(pool);
            let first = joined.split_whitespace().next().unwrap_or("");
            if !is_protected(first, true) && first != "I" {
                let mut cs = joined.chars();
                if let Some(f) = cs.next() {
                    joined = format!(
                        "{}{}{}",
                        opener,
                        f.to_lowercase().collect::<String>(),
                        cs.as_str()
                    );
                    changed = true;
                }
            }
        }
        out_sents.push(joined);
    }
    // Join adjacent short sentences with "; " sometimes.
    let mut merged: Vec<String> = Vec::new();
    let mut i = 0;
    while i < out_sents.len() {
        if i + 1 < out_sents.len()
            && out_sents[i].split_whitespace().count() <= 7
            && out_sents[i + 1].split_whitespace().count() <= 9
            && out_sents[i].ends_with('.')
            && rng.chance(0.4)
        {
            let b = out_sents[i + 1].clone();
            let first = b.split_whitespace().next().unwrap_or("");
            let b_low = if is_protected(first, true) || first == "I" {
                b.clone()
            } else {
                let mut cs = b.chars();
                match cs.next() {
                    Some(f) => f.to_lowercase().collect::<String>() + cs.as_str(),
                    None => b.clone(),
                }
            };
            merged.push(format!("{}; {}", out_sents[i].trim_end_matches('.'), b_low));
            changed = true;
            i += 2;
        } else {
            merged.push(out_sents[i].clone());
            i += 1;
        }
    }
    if !changed {
        return None;
    }
    Some(merged.join(" "))
}
fn replace_case_insensitive(s: &str, from: &str, to: &str) -> String {
    let low = s.to_lowercase();
    let mut out = String::new();
    let mut rest = s;
    let mut rest_low = low.as_str();
    while let Some(i) = rest_low.find(from) {
        out.push_str(&rest[..i]);
        let matched = &rest[i..i + from.len()];
        if matched
            .chars()
            .next()
            .map(|c| c.is_uppercase())
            .unwrap_or(false)
        {
            out.push_str(&title(to));
        } else {
            out.push_str(to);
        }
        rest = &rest[i + from.len()..];
        rest_low = &rest_low[i + from.len()..];
    }
    out.push_str(rest);
    out
}

/// N distinct variations of one text (different turn seeds).
pub fn variations(text: &str, voice: &Voice, n: usize) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for t in 0..(n * 4) {
        if out.len() >= n {
            break;
        }
        let v = voice.for_turn(t as u64 + 1);
        if let Some(s) = vary(text, &v, 0.8) {
            if seen.insert(s.clone()) {
                out.push(s);
            }
        }
    }
    out
}

/// Render from a variant bank: seeded template choice + {slot}
/// filling + light variation. This is the anti-canned path for
/// template answers: same facts, different surface per turn.
pub fn render_variants(
    templates: &[&str],
    slots: &HashMap<&str, &str>,
    voice: &Voice,
) -> Option<String> {
    if templates.is_empty() {
        return None;
    }
    let mut rng = voice.rng(&templates.join("|"));
    let tpl = *rng.pick(templates);
    let mut s = tpl.to_string();
    for (k, v) in slots {
        s = s.replace(&format!("{{{}}}", k), v);
    }
    if s.contains('{') {
        return None;
    } // unfilled slot: fail upward
    Some(vary(&s, voice, 0.4).unwrap_or(s))
}

// ================= compositional facts/KG =================
#[derive(Clone, Debug)]
pub struct Fact {
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub source: Option<usize>,
}
impl Fact {
    pub fn new(s: &str, p: &str, o: &str) -> Self {
        Fact {
            subject: s.into(),
            predicate: p.into(),
            object: o.into(),
            source: None,
        }
    }
    pub fn cited(mut self, src: usize) -> Self {
        self.source = Some(src);
        self
    }
}
fn pronoun_for(subject: &str) -> &'static str {
    let s = subject.to_lowercase();
    if s.ends_with('s') && !s.ends_with("ss") {
        "They"
    } else {
        "It"
    }
}
/// Compose fluent prose from facts: group by subject, first
/// mention full, later mentions pronoun, "is" facts folded into
/// relative clauses, connectors rotated by voice/seed.
pub fn compose_facts(facts: &[Fact], voice: &Voice) -> Option<String> {
    if facts.is_empty() {
        return None;
    }
    let mut rng = voice.rng("compose");
    let mut order: Vec<String> = Vec::new();
    let mut by_subject: HashMap<String, Vec<&Fact>> = HashMap::new();
    for f in facts {
        if !by_subject.contains_key(&f.subject) {
            order.push(f.subject.clone());
        }
        by_subject.entry(f.subject.clone()).or_default().push(f);
    }
    let add_pool: &[&str] = if voice.formality >= 0.6 {
        CONNECTORS_ADD_FORMAL
    } else {
        CONNECTORS_ADD
    };
    let mut sentences: Vec<String> = Vec::new();
    for subject in &order {
        let group = &by_subject[subject];
        let mut idx = 0;
        // Fold a leading "is/are" fact into a relative clause on
        // the next fact about the same subject.
        let mut prefix = title(subject);
        if group.len() >= 2 && matches!(group[0].predicate.as_str(), "is" | "are") {
            prefix = format!(
                "{}, which {} {},",
                title(subject),
                group[0].predicate,
                group[0].object
            );
            idx = 1;
            if let Some(src) = group[0].source {
                prefix = format!("{} [{}]", prefix.trim_end_matches(','), src);
                prefix.push(',');
            }
        }
        let mut first = true;
        while idx < group.len() {
            let f = group[idx];
            let subj = if first {
                prefix.clone()
            } else {
                pronoun_for(subject).to_string()
            };
            let mut sent = format!("{} {} {}", subj, f.predicate, f.object);
            if let Some(src) = f.source {
                sent = format!("{} [{}]", sent, src);
            }
            sent.push('.');
            if !sentences.is_empty() && rng.chance(0.35 + 0.4 * voice.verbosity) {
                let pool = if rng.chance(0.2) {
                    CONNECTORS_RESULT
                } else {
                    add_pool
                };
                let conn = *rng.pick(pool);
                let first_word = sent.split_whitespace().next().unwrap_or("");
                if !is_protected(first_word, true) {
                    let mut cs = sent.chars();
                    if let Some(c0) = cs.next() {
                        sent = format!(
                            "{}{}{}",
                            conn,
                            c0.to_lowercase().collect::<String>(),
                            cs.as_str()
                        );
                    }
                }
            }
            sentences.push(sent);
            first = false;
            idx += 1;
        }
    }
    let text = sentences.join(" ");
    Some(vary(&text, voice, 0.35).unwrap_or(text))
}

// ================= extractive long-form =================
#[derive(Clone, Debug)]
pub struct Source {
    pub title: String,
    pub text: String,
}
const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was",
    "were", "be", "been", "it", "its", "this", "that", "these", "those", "as", "at", "by", "from",
    "an", "into", "than", "then", "so", "such", "can", "could", "will", "would", "may", "might",
    "has", "have", "had", "not", "but", "also", "more", "most", "other", "some", "any", "each",
    "when", "which", "who", "what", "how", "all", "one", "two", "over", "under",
];
fn content_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 2 && !STOP.contains(w))
        .map(|w| w.to_string())
        .collect()
}
struct CitedSentence {
    text: String,
    source: usize, // 1-based
    words: HashSet<String>,
    score: f32,
}
fn collect_sentences(topic: &str, sources: &[Source]) -> Vec<CitedSentence> {
    let topic_words: HashSet<String> = content_words(topic).into_iter().collect();
    let mut tf: HashMap<String, usize> = HashMap::new();
    for s in sources {
        for w in content_words(&s.text) {
            *tf.entry(w).or_insert(0) += 1;
        }
    }
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (i, src) in sources.iter().enumerate() {
        for sent in sentences_of(&src.text) {
            let key = sent.to_lowercase();
            if !seen.insert(key) {
                continue;
            }
            let words: HashSet<String> = content_words(&sent).into_iter().collect();
            if words.len() < 3 {
                continue;
            }
            let centrality: f32 = words
                .iter()
                .map(|w| (*tf.get(w).unwrap_or(&0) as f32).ln_1p())
                .sum::<f32>()
                / words.len() as f32;
            let topic_hit = words.intersection(&topic_words).count() as f32;
            out.push(CitedSentence {
                text: sent.trim_end_matches(['.', '!', '?']).to_string(),
                source: i + 1,
                words,
                score: centrality + 0.8 * topic_hit,
            });
        }
    }
    out
}
/// Outline headings for a topic over sources (keyword clusters).
pub fn outline(topic: &str, sources: &[Source], max_sections: usize) -> Vec<String> {
    let sents = collect_sentences(topic, sources);
    cluster_sections(&sents, max_sections)
        .iter()
        .map(|(h, _)| h.clone())
        .collect()
}
fn cluster_sections(sents: &[CitedSentence], max_sections: usize) -> Vec<(String, Vec<usize>)> {
    // Greedy keyword clustering: seed each section with the
    // highest-scoring unassigned sentence, absorb sentences
    // sharing >=2 content words with the seed, MMR within.
    let mut order: Vec<usize> = (0..sents.len()).collect();
    order.sort_by(|&a, &b| sents[b].score.partial_cmp(&sents[a].score).unwrap());
    let mut assigned = vec![false; sents.len()];
    let mut sections: Vec<(String, Vec<usize>)> = Vec::new();
    for &seed in &order {
        if sections.len() >= max_sections {
            break;
        }
        if assigned[seed] {
            continue;
        }
        let mut members = vec![seed];
        assigned[seed] = true;
        for &cand in &order {
            if members.len() >= 5 {
                break;
            }
            if assigned[cand] {
                continue;
            }
            let shared = sents[cand].words.intersection(&sents[seed].words).count();
            // MMR: penalize near-duplicates of chosen members.
            let dup = members.iter().any(|&m| {
                let inter = sents[cand].words.intersection(&sents[m].words).count() as f32;
                let union = sents[cand].words.union(&sents[m].words).count() as f32;
                union > 0.0 && inter / union > 0.7
            });
            if shared >= 1 && !dup {
                members.push(cand);
                assigned[cand] = true;
            }
        }
        // Heading: two most frequent content words in section.
        let mut freq: HashMap<&str, usize> = HashMap::new();
        for &m in &members {
            for w in &sents[m].words {
                *freq.entry(w.as_str()).or_insert(0) += 1;
            }
        }
        let mut top: Vec<(&str, usize)> = freq
            .into_iter()
            .filter(|(w, _)| !w.ends_with("ed") && !w.ends_with("ing") && !w.ends_with("ly"))
            .collect();
        if top.is_empty() {
            top = members
                .iter()
                .flat_map(|&m| sents[m].words.iter())
                .map(|w| (w.as_str(), 1))
                .collect();
        }
        top.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(b.0.len().cmp(&a.0.len()))
                .then(a.0.cmp(b.0))
        });
        let heading = top
            .iter()
            .take(2)
            .map(|(w, _)| title(w))
            .collect::<Vec<_>>()
            .join(" and ");
        sections.push((
            if heading.is_empty() {
                "Overview".into()
            } else {
                heading
            },
            members,
        ));
    }
    // Leftovers join the last section (capped) rather than vanish.
    if let Some((_, members)) = sections.last_mut() {
        for &i in &order {
            if !assigned[i] && members.len() < 6 {
                members.push(i);
            }
        }
    }
    sections
}
const INTROS: &[&str] = &[
    "This piece looks at {topic}, drawing on {n} source(s).",
    "What follows is an overview of {topic}, stitched from {n} source(s) with every claim cited.",
    "Here is {topic} in brief, assembled from {n} source(s) so each point can be checked.",
];
const CONCLUSIONS: &[&str] = &[
    "Taken together, the sources point the same way on {topic}, and the citations above show where each claim comes from.",
    "That is the shape of {topic} as the sources tell it; anything beyond them would need fresh evidence.",
    "In the end, {topic} is best judged from the cited material itself rather than from a summary of it.",
];
/// Long-form extractive article: title, composed intro, headed
/// sections of cited verbatim sentences with discourse
/// connectors, composed conclusion. None when sources hold
/// fewer than 4 usable sentences — no sources, no article
/// (fabrication requires a configured model route and verification).
pub fn long_form(
    topic: &str,
    sources: &[Source],
    voice: &Voice,
    max_sections: usize,
) -> Option<String> {
    let sents = collect_sentences(topic, sources);
    if sents.len() < 4 {
        return None;
    }
    let sections = cluster_sections(&sents, max_sections.max(1));
    if sections.is_empty() {
        return None;
    }
    let mut rng = voice.rng(topic);
    let mut slots: HashMap<&str, &str> = HashMap::new();
    let n_str = sources.len().to_string();
    slots.insert("topic", topic);
    slots.insert("n", &n_str);
    let intro = render_variants(INTROS, &slots, voice)
        .unwrap_or_else(|| format!("An overview of {}.", topic));
    let conclusion = render_variants(CONCLUSIONS, &slots, &voice.for_turn(7))
        .unwrap_or_else(|| "That covers the cited material.".into());
    let add_pool: &[&str] = if voice.formality >= 0.6 {
        CONNECTORS_ADD_FORMAL
    } else {
        CONNECTORS_ADD
    };
    let mut out = format!("# {}\n\n{}\n", title(topic), intro);
    for (heading, members) in &sections {
        out.push_str(&format!("\n## {}\n\n", heading));
        let mut para: Vec<String> = Vec::new();
        for (j, &m) in members.iter().enumerate() {
            let s = &sents[m];
            let mut sent = format!("{} [{}].", s.text, s.source);
            if j > 0 {
                let low = s.text.to_lowercase();
                let contrast = ["however", "although", "despite", "whereas", "in contrast"]
                    .iter()
                    .any(|w| low.contains(w));
                if contrast && !low.starts_with("however") && rng.chance(0.7) {
                    let conn = *rng.pick(CONNECTORS_CONTRAST);
                    sent = format!("{}{}", conn, lower_first(&sent));
                } else if rng.chance(0.3 + 0.4 * voice.verbosity) {
                    let conn = *rng.pick(add_pool);
                    sent = format!("{}{}", conn, lower_first(&sent));
                }
            }
            para.push(sent);
        }
        out.push_str(&para.join(" "));
        out.push('\n');
    }
    out.push_str(&format!("\n## Conclusion\n\n{}\n", conclusion));
    out.push_str("\nSources:\n");
    for (i, s) in sources.iter().enumerate() {
        out.push_str(&format!("[{}] {}\n", i + 1, s.title));
    }
    Some(out)
}
fn lower_first(s: &str) -> String {
    let first = s.split_whitespace().next().unwrap_or("");
    // Common sentence-initial nouns/verbs lower after a
    // connector; anything else capitalized stays protected
    // (proper nouns), as do acronyms and "I".
    const COMMON_START: &[&str] = &[
        "tool",
        "generation",
        "mixing",
        "retrieval",
        "seeded",
        "symbolic",
        "inactive",
        "active",
        "memory",
        "weights",
        "coefficients",
        "experts",
        "tiles",
        "blending",
        "answers",
        "sources",
        "users",
        "people",
        "systems",
        "models",
        "data",
        "code",
        "text",
        "results",
        "work",
        "time",
        "cost",
        "speed",
        "quality",
        "design",
        "library",
        "conductor",
        "router",
        "verifier",
        "cache",
        "training",
        "inference",
        "storage",
        "compute",
        "latency",
        "however",
        "also",
        "still",
        "instead",
        "finally",
    ];
    let lc = first
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_lowercase();
    if (is_protected(first, true) && !COMMON_START.contains(&lc.as_str())) || first == "I" {
        return s.to_string();
    }
    let mut cs = s.chars();
    match cs.next() {
        Some(f) => f.to_lowercase().collect::<String>() + cs.as_str(),
        None => s.to_string(),
    }
}

// ================= constrained Markov blending =================
pub struct ConstrainedMarkov {
    map: HashMap<(String, String), Vec<(String, usize)>>,
    keyword_neighbours: HashMap<String, HashSet<String>>,
    pub bytes: usize,
}
impl ConstrainedMarkov {
    pub fn train(corpus: &[&str]) -> Self {
        let mut counts: HashMap<(String, String), HashMap<String, usize>> = HashMap::new();
        let mut neighbours: HashMap<String, HashSet<String>> = HashMap::new();
        let mut bytes = 0usize;
        for line in corpus {
            let ws: Vec<String> = line
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric() && c != '\'')
                .filter(|w| !w.is_empty())
                .map(|w| w.to_string())
                .collect();
            for w in ws.windows(3) {
                *counts
                    .entry((w[0].clone(), w[1].clone()))
                    .or_default()
                    .entry(w[2].clone())
                    .or_insert(0) += 1;
                bytes += w[2].len() + 16;
            }
            for (i, w) in ws.iter().enumerate() {
                for d in 1..=3usize {
                    if i + d < ws.len() {
                        neighbours
                            .entry(w.clone())
                            .or_default()
                            .insert(ws[i + d].clone());
                        neighbours
                            .entry(ws[i + d].clone())
                            .or_default()
                            .insert(w.clone());
                    }
                }
            }
        }
        let map = counts
            .into_iter()
            .map(|(k, v)| {
                let mut xs: Vec<(String, usize)> = v.into_iter().collect();
                xs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                (k, xs)
            })
            .collect();
        ConstrainedMarkov {
            map,
            keyword_neighbours: neighbours,
            bytes,
        }
    }
    /// Seeded weighted sampling (not argmax: argmax is the canned
    /// failure mode), biased toward topic keywords and their
    /// corpus neighbours; rejection-sampled until a keyword
    /// appears (when keywords are given). Confidence = mean
    /// chosen-candidate share.
    pub fn generate(
        &self,
        seed_phrase: &str,
        keywords: &[&str],
        max_words: usize,
        voice: &Voice,
    ) -> Option<(String, f32)> {
        let kw: HashSet<String> = keywords.iter().map(|k| k.to_lowercase()).collect();
        for attempt in 0..8u64 {
            let mut rng = voice.for_turn(attempt + 1).rng(seed_phrase);
            let mut ws: Vec<String> = seed_phrase
                .to_lowercase()
                .split_whitespace()
                .map(|w| w.to_string())
                .collect();
            if ws.len() < 2 {
                return None;
            }
            let mut out: Vec<String> = Vec::new();
            let mut shares = Vec::new();
            for _ in 0..max_words {
                let key = (ws[ws.len() - 2].clone(), ws[ws.len() - 1].clone());
                let cands = match self.map.get(&key) {
                    Some(c) => c,
                    None => break,
                };
                let weighted: Vec<(&String, f32)> = cands
                    .iter()
                    .map(|(w, n)| {
                        let mut weight = *n as f32;
                        if kw.contains(w) {
                            weight *= 6.0;
                        } else if kw.iter().any(|k| {
                            self.keyword_neighbours
                                .get(k)
                                .map(|s| s.contains(w))
                                .unwrap_or(false)
                        }) {
                            weight *= 2.0;
                        }
                        (w, weight)
                    })
                    .collect();
                let total: f32 = weighted.iter().map(|(_, w)| w).sum();
                let mut roll = (rng.next_u64() % 10_000) as f32 / 10_000.0 * total;
                let mut chosen = weighted[0].0.clone();
                let mut chosen_share = weighted[0].1 / total;
                for (w, weight) in &weighted {
                    if roll < *weight {
                        chosen = (*w).clone();
                        chosen_share = weight / total;
                        break;
                    }
                    roll -= weight;
                }
                shares.push(chosen_share);
                out.push(chosen.clone());
                ws.push(chosen);
            }
            if out.len() < 3 {
                continue;
            }
            if !kw.is_empty() && !out.iter().any(|w| kw.contains(w)) {
                continue; // rejection: off-topic blend
            }
            let conf = shares.iter().sum::<f32>() / shares.len().max(1) as f32;
            return Some((
                format!(
                    "{} {}",
                    seed_phrase.trim_end_matches(['.', ' ']),
                    out.join(" ")
                ),
                conf.clamp(0.0, 1.0),
            ));
        }
        None
    }
}

// ================= fuzzy intent for novel phrasing =================
const CANON: &[(&str, &str)] = &[
    ("wanna", "want"),
    ("gonna", "going"),
    ("pls", "please"),
    ("plz", "please"),
    ("thx", "thanks"),
    ("ty", "thanks"),
    ("hi", "hello"),
    ("hey", "hello"),
    ("heyy", "hello"),
    ("hiya", "hello"),
    ("yo", "hello"),
    ("bye", "goodbye"),
    ("cya", "goodbye"),
    ("info", "information"),
    ("pics", "pictures"),
    ("pic", "picture"),
    ("docs", "documents"),
    ("app", "application"),
    ("code", "code"),
    ("program", "code"),
    ("script", "code"),
    ("fix", "repair"),
    ("crash", "repair"),
    ("crashing", "repair"),
    ("broken", "repair"),
    ("bug", "repair"),
    ("error", "repair"),
    ("remind", "reminder"),
    ("alarm", "reminder"),
    ("summarise", "summarize"),
    ("tldr", "summarize"),
    ("explain", "explain"),
    ("describe", "explain"),
    ("weather", "weather"),
    ("forecast", "weather"),
    ("rain", "weather"),
    ("temperature", "weather"),
];
fn canon_tokens(q: &str) -> Vec<String> {
    q.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| {
            !w.is_empty()
                && !matches!(
                    *w,
                    "please"
                        | "the"
                        | "a"
                        | "an"
                        | "my"
                        | "me"
                        | "to"
                        | "for"
                        | "with"
                        | "this"
                        | "that"
                        | "it"
                        | "is"
                        | "are"
                        | "i"
                        | "you"
                        | "can"
                        | "could"
                        | "keeps"
                        | "keep"
                        | "just"
                )
        })
        .map(|w| {
            // Collapse elongated spellings: heyy->hey, sooo->so.
            let mut collapsed = String::new();
            let mut run = 0usize;
            let mut prev = '\0';
            for c in w.chars() {
                if c == prev {
                    run += 1;
                } else {
                    run = 1;
                    prev = c;
                }
                if run <= 2 {
                    collapsed.push(c);
                }
            }
            let w = collapsed.trim_end_matches('\'');
            let w = match w {
                "how's" => "how",
                "what's" => "what",
                "don't" => "do",
                "cant" | "can't" => "cannot",
                "u" => "you",
                "ur" => "your",
                other => other,
            };
            CANON
                .iter()
                .find(|(a, _)| *a == w)
                .map(|(_, b)| b.to_string())
                .unwrap_or_else(|| w.to_string())
        })
        .collect()
}
fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i];
        for j in 1..=b.len() {
            cur.push(
                (prev[j] + 1)
                    .min(cur[j - 1] + 1)
                    .min(prev[j - 1] + if a[i - 1] == b[j - 1] { 0 } else { 1 }),
            );
        }
        prev = cur;
    }
    prev[b.len()]
}
fn token_sim(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    if a.len() >= 4
        && b.len() >= 4
        && (a.starts_with(&b[..4.min(b.len())]) || b.starts_with(&a[..4.min(a.len())]))
    {
        return 0.8;
    }
    let d = edit_distance(a, b);
    let max = a.len().max(b.len());
    if max >= 5 && d <= 2 {
        1.0 - d as f32 / max as f32
    } else {
        0.0
    }
}
fn trigrams(s: &str) -> HashSet<String> {
    let padded = format!("  {} ", s);
    let cs: Vec<char> = padded.chars().collect();
    cs.windows(3).map(|w| w.iter().collect()).collect()
}
/// Fuzzy intent match: best exemplar score =
/// 0.65 * soft token Dice (edit-distance aligned) +
/// 0.35 * char-trigram Dice, over canonicalized tokens.
/// Returns (intent, score) at/above `bar`, else None.
pub fn fuzzy_intent(query: &str, exemplars: &[(&str, &[&str])], bar: f32) -> Option<(String, f32)> {
    let qt = canon_tokens(query);
    if qt.is_empty() {
        return None;
    }
    let q_tri = trigrams(&qt.join(" "));
    let mut best: Option<(String, f32)> = None;
    for (intent, phrases) in exemplars {
        for phrase in *phrases {
            let pt = canon_tokens(phrase);
            if pt.is_empty() {
                continue;
            }
            // Soft Dice: each query token's best alignment.
            let aligned: f32 = qt
                .iter()
                .map(|a| pt.iter().map(|b| token_sim(a, b)).fold(0.0f32, f32::max))
                .sum();
            let token_dice = 2.0 * aligned / (qt.len() + pt.len()) as f32;
            // Coverage: exemplar contained in a longer novel
            // phrasing still counts ("my program keeps crashing
            // with an error" contains code+repair).
            let coverage: f32 = pt
                .iter()
                .map(|b| qt.iter().map(|a| token_sim(a, b)).fold(0.0f32, f32::max))
                .sum::<f32>()
                / pt.len() as f32;
            let token_dice = 0.5 * token_dice + 0.5 * coverage;
            let p_tri = trigrams(&pt.join(" "));
            let inter = q_tri.intersection(&p_tri).count() as f32;
            let tri_dice = 2.0 * inter / (q_tri.len() + p_tri.len()).max(1) as f32;
            let score = 0.65 * token_dice + 0.35 * tri_dice;
            if best.as_ref().map(|(_, c)| score > *c).unwrap_or(true) {
                best = Some((intent.to_string(), score));
            }
        }
    }
    best.filter(|(_, c)| *c >= bar)
}
pub const BUILTIN_INTENTS: &[(&str, &[&str])] = &[
    (
        "greeting",
        &[
            "hello",
            "hello there",
            "good morning",
            "good afternoon",
            "how are you",
            "how is it going",
            "how are things",
        ],
    ),
    (
        "farewell",
        &["goodbye", "see you later", "talk soon", "good night"],
    ),
    (
        "thanks",
        &["thanks", "thank you very much", "appreciate it"],
    ),
    (
        "reminder",
        &["remind me to", "set a reminder", "do not let me forget"],
    ),
    (
        "summarize",
        &[
            "summarize this",
            "give me the summary",
            "short version please",
        ],
    ),
    (
        "explain",
        &["explain this", "how does this work", "what does this mean"],
    ),
    (
        "code_help",
        &[
            "help with code",
            "this code is broken",
            "debug this program",
            "write a function",
        ],
    ),
    (
        "weather",
        &[
            "what is the weather",
            "will it rain",
            "weather forecast today",
        ],
    ),
    (
        "search",
        &[
            "search the web for",
            "look this up online",
            "find information about",
        ],
    ),
    (
        "long_form",
        &[
            "write an essay about",
            "write a report on",
            "long article about",
            "detailed writeup",
        ],
    ),
];

// ================= naturalness metrics =================
#[derive(Clone, Debug, Default)]
pub struct Naturalness {
    pub distinct1: f32,
    pub distinct2: f32,
    pub repetition: f32,
    pub avg_sentence_len: f32,
    pub sentence_len_variance: f32,
    pub connector_density: f32,
}
pub fn naturalness(texts: &[String]) -> Naturalness {
    let mut unigrams: HashMap<String, usize> = HashMap::new();
    let mut bigrams: HashMap<(String, String), usize> = HashMap::new();
    let mut total_words = 0usize;
    let mut total_bigrams = 0usize;
    let mut sent_lens: Vec<f32> = Vec::new();
    let mut connectors = 0usize;
    let connector_words = [
        "also",
        "however",
        "therefore",
        "since",
        "because",
        "although",
        "meanwhile",
        "furthermore",
        "additionally",
        "still",
        "instead",
        "finally",
        "first",
        "next",
        "then",
        "so",
    ];
    for text in texts {
        let ws: Vec<String> = text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|w| !w.is_empty())
            .map(|w| w.to_string())
            .collect();
        total_words += ws.len();
        for w in &ws {
            *unigrams.entry(w.clone()).or_insert(0) += 1;
            if connector_words.contains(&w.as_str()) {
                connectors += 1;
            }
        }
        for pair in ws.windows(2) {
            *bigrams
                .entry((pair[0].clone(), pair[1].clone()))
                .or_insert(0) += 1;
            total_bigrams += 1;
        }
        for s in sentences_of(text) {
            sent_lens.push(s.split_whitespace().count() as f32);
        }
    }
    if total_words == 0 {
        return Naturalness::default();
    }
    let avg = if sent_lens.is_empty() {
        0.0
    } else {
        sent_lens.iter().sum::<f32>() / sent_lens.len() as f32
    };
    let var = if sent_lens.is_empty() {
        0.0
    } else {
        sent_lens.iter().map(|l| (l - avg).powi(2)).sum::<f32>() / sent_lens.len() as f32
    };
    Naturalness {
        distinct1: unigrams.len() as f32 / total_words as f32,
        distinct2: if total_bigrams == 0 {
            0.0
        } else {
            bigrams.len() as f32 / total_bigrams as f32
        },
        repetition: 1.0 - unigrams.len() as f32 / total_words as f32,
        avg_sentence_len: avg,
        sentence_len_variance: var,
        connector_density: connectors as f32 / total_words as f32,
    }
}
pub fn resident_bytes() -> usize {
    SYN_GROUPS
        .iter()
        .flat_map(|g| g.iter())
        .map(|w| w.len() + 16)
        .sum::<usize>()
        + CONTRACTIONS
            .iter()
            .map(|(a, b)| a.len() + b.len() + 16)
            .sum::<usize>()
        + BUILTIN_INTENTS
            .iter()
            .flat_map(|(_, ps)| ps.iter())
            .map(|p| p.len() + 16)
            .sum::<usize>()
        + 4096
}

// ================= cascade dispatch =================
/// Explicit-shape dispatch for the cascade pseudo tier:
/// paraphrase/reword, compose-from-facts, long-form from
/// supplied sources. Anything else declines (fail upward);
/// long-form without sources declines rather than fabricate.
pub fn answer(q: &str, voice: &Voice) -> Option<(String, f32)> {
    let lower = q.to_lowercase();
    for prefix in [
        "paraphrase:",
        "reword:",
        "say this differently:",
        "say it differently:",
    ] {
        if lower.starts_with(prefix) {
            let text = q[prefix.len()..].trim();
            return vary(text, voice, 0.8).map(|t| (t, 0.85));
        }
    }
    if let Some(rest) = lower.strip_prefix("compose from facts:") {
        let facts: Vec<Fact> = q[q.len() - rest.len()..]
            .split(';')
            .filter_map(|triple| {
                let parts: Vec<&str> = triple.split('|').map(|p| p.trim()).collect();
                if parts.len() == 3 {
                    Some(Fact::new(parts[0], parts[1], parts[2]))
                } else {
                    None
                }
            })
            .collect();
        return compose_facts(&facts, voice).map(|t| (t, 0.9));
    }
    // Long-form: "... about TOPIC based on: TEXT" (also
    // "sources:" / "using:"). Topic = text after last "about".
    let wants_long = [
        "essay",
        "report",
        "article",
        "long-form",
        "long form",
        "writeup",
        "write-up",
    ]
    .iter()
    .any(|w| lower.contains(w));
    if wants_long {
        for marker in ["based on:", "sources:", "using:"] {
            if let Some(i) = lower.find(marker) {
                let head = &q[..i];
                let body = q[i + marker.len()..].trim();
                let topic = head
                    .to_lowercase()
                    .rfind("about")
                    .map(|j| {
                        head[j + 5..]
                            .trim()
                            .trim_end_matches(['.', ','])
                            .to_string()
                    })
                    .filter(|t| !t.is_empty())
                    .unwrap_or_else(|| "the topic".to_string());
                let sources = vec![Source {
                    title: "supplied text".into(),
                    text: body.to_string(),
                }];
                return long_form(&topic, &sources, voice, 4).map(|t| (t, 0.88));
            }
        }
        return None; // no sources: decline, do not fabricate
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn variation_distinct_and_protected() {
        let voice = Voice::orion(42);
        let text = "The big system is fast and it is easy to use \
            because the design is simple. Orion-Synthexis runs 2048 \
            tokens in 12 ms.";
        let vars = variations(text, &voice, 8);
        assert!(vars.len() >= 5, "only {} variants", vars.len());
        for v in &vars {
            assert!(v.contains("2048"), "number altered: {}", v);
            assert!(v.contains("12"), "number altered: {}", v);
            assert!(v.contains("Orion-Synthexis"), "proper noun altered: {}", v);
        }
        let uniq: HashSet<&String> = vars.iter().collect();
        assert_eq!(uniq.len(), vars.len());
    }
    #[test]
    fn variation_deterministic_per_seed() {
        let text = "It is a good and useful tool because it is fast.";
        let a = vary(text, &Voice::orion(7), 0.8);
        let b = vary(text, &Voice::orion(7), 0.8);
        assert_eq!(a, b);
        assert!(a.is_some());
    }
    #[test]
    fn render_variants_slots() {
        let mut slots = HashMap::new();
        slots.insert("name", "Test User");
        slots.insert("n", "23");
        let out = render_variants(
            &[
                "Done, {name}: {n} files are ready.",
                "{name}, all {n} files are set.",
            ],
            &slots,
            &Voice::orion(3),
        )
        .unwrap();
        assert!(out.contains("Test User") && out.contains("23"));
        let mut bad = HashMap::new();
        bad.insert("name", "Test User");
        assert!(render_variants(&["Hi {name}, {missing}"], &bad, &Voice::orion(3)).is_none());
    }
    #[test]
    fn compose_facts_fluent() {
        let facts = vec![
            Fact::new("the local index", "is", "disk-backed"),
            Fact::new("the local index", "contains", "23 verified records"),
            Fact::new("the local index", "runs on", "disk"),
            Fact::new("the Pseudo-AI tier", "answers", "exact tasks"),
        ];
        let out = compose_facts(&facts, &Voice::orion(5)).unwrap();
        assert!(out.contains("23 verified records"));
        assert!(out.contains("which is disk-backed") || out.contains("which is"));
        assert!(
            out.matches("local index").count() <= 2,
            "subject repeated canned-style: {}",
            out
        );
    }
    #[test]
    fn long_form_cited_sections() {
        let sources = vec![
            Source {
                title: "A".into(),
                text: "Compact recurrence weights support bounded inference. \
                 The active parameter set stays small while processing each step. \
                 Optional backends are loaded only when selected. \
                 Generation reuses the configured local backend."
                    .into(),
            },
            Source {
                title: "B".into(),
                text: "Pseudo-AI tiers answer exact tasks deterministically. \
                 Symbolic math never hallucinates arithmetic results. \
                 Retrieval answers cite their sources verbatim. \
                 However, open-ended writing still needs generation."
                    .into(),
            },
        ];
        let out = long_form("local inference", &sources, &Voice::orion(9), 3).unwrap();
        assert!(out.contains("## "));
        assert!(out.contains("[1]") && out.contains("[2]"));
        assert!(out.contains("Conclusion"));
        assert!(out.split_whitespace().count() > 60);
        // No sources / too thin: decline, never fabricate.
        assert!(long_form("x", &[], &Voice::orion(1), 3).is_none());
        let thin = vec![Source {
            title: "T".into(),
            text: "One short sentence here.".into(),
        }];
        assert!(long_form("x", &thin, &Voice::orion(1), 3).is_none());
    }
    #[test]
    fn markov_constrained_keyword() {
        let corpus = [
            "the local index is stored on disk and streams records",
            "the local index keeps inactive records on disk",
            "records on disk cost nothing until the route needs them",
            "the router selects a backend when confidence runs low",
            "memory stays bounded while the index grows on disk",
        ];
        let m = ConstrainedMarkov::train(&corpus);
        let (out, conf) = m
            .generate("the local", &["disk"], 10, &Voice::orion(11))
            .unwrap();
        assert!(out.contains("disk"), "keyword missing: {}", out);
        assert!(conf > 0.0 && conf <= 1.0);
    }
    #[test]
    fn fuzzy_intent_novel_phrasing() {
        let cases = [
            ("heyy, how's it going", "greeting"),
            ("pls dont let me forget the meeting", "reminder"),
            ("can u summarise that for me", "summarize"),
            ("my program keeps crashing with an error", "code_help"),
            ("is it gonna rain tomorrow", "weather"),
            ("thx a lot", "thanks"),
        ];
        for (q, want) in cases {
            let got = fuzzy_intent(q, BUILTIN_INTENTS, 0.35);
            assert_eq!(got.map(|(i, _)| i).as_deref(), Some(want), "query: {}", q);
        }
        assert!(fuzzy_intent(
            "quantum chromodynamics lattice gauge",
            BUILTIN_INTENTS,
            0.45
        )
        .is_none());
    }
    #[test]
    fn naturalness_varied_beats_canned() {
        let canned: Vec<String> = (0..10)
            .map(|_| "Done. The files are ready. The files are ready.".into())
            .collect();
        let varied = variations(
            "The big system is fast and easy to use because the \
             design is simple and clear.",
            &Voice::orion(2),
            10,
        );
        let c = naturalness(&canned);
        let v = naturalness(&varied);
        assert!(
            v.distinct2 > c.distinct2,
            "varied {} vs canned {}",
            v.distinct2,
            c.distinct2
        );
    }
    #[test]
    fn answer_dispatch_shapes() {
        let voice = Voice::orion(4);
        assert!(answer("paraphrase: It is a big and fast system", &voice).is_some());
        assert!(
            answer("write an essay about local inference", &voice).is_none(),
            "no sources must decline"
        );
        let body = "Compact local weights stream from disk in bounded tiles. \
            Optional backends load only when selected. Coefficients stay \
            compact on disk. Each cited claim can be checked against its source. \
            Temporary tiles are discarded after use.";
        let q = format!("write a report about local inference based on: {}", body);
        let (out, conf) = answer(&q, &voice).unwrap();
        assert!(out.contains("[1]") && conf >= 0.8);
        assert!(answer(
            "compose from facts: the core | is | small; \
            the core | runs | fast",
            &voice
        )
        .is_some());
        assert!(answer("what is the capital of France", &voice).is_none());
    }
}
