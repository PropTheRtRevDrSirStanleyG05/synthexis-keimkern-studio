//! Pseudo-AI sweep: self-contained, dependency-free NLP / code / media
//! heuristics.
//!
//! Everything here is deterministic, training-free and offline: classic
//! algorithms (Porter stemming, readability formulae, autocorrelation
//! pitch, average-hash), small hand-checked lexicons/gazetteers, and
//! explicitly-labelled heuristics (POS, NER, NLI, stance, emotion,
//! planners). Heuristic answers carry lower confidence and say what they
//! are; nothing here fabricates facts — planners emit structured
//! scaffolds with `[evidence needed]` slots, translation marks unknown
//! words, and cloze declines when it has no basis for a choice.
//!
//! Entry point: [`answer`] with an *explicit* `prefix:` directive.
//! Unprefixed queries decline (`None`) so the normal cascade can route
//! them. Prefixes:
//!
//! ```text
//! stem: running relational            syllables: beautiful queue
//! readability: <text>                 pos: The cat sat quickly.
//! ner: <text>                         chunk: The big cat chased the mouse.
//! nli: <premise> ||| <hypothesis>     stance: <target> ||| <text>
//! claim: <text>                       emotion: <text>
//! rhyme: cat, hat   (or rhyme: cat)   meter: <line> / <line>
//! synonym:|antonym:|hypernym:|thesaurus: happy
//! translate-es:|translate-fr:|translate-de: good morning friend
//! cloze: The capital of France is ____. ||| London, Paris, Berlin
//! cyclomatic:|dead-code:|big-o:|clone-hash: <code>
//! clone-hash: <code A> ||| <code B>   api-diff: <old sigs> ||| <new sigs>
//! semver: 1.2.3 -> 1.3.0              license-scan:|secret-scan: <text>
//! sql-explain: SELECT ...             regex-explain: ^\d{3}-\d{4}$
//! jsonpath: $.a.b[0] ||| {"a":{"b":[7]}}
//! csv-profile: a,b\n1,2\n3,4          (real newlines in the query)
//! image-histogram:|dominant-color: 255,0,0; 0,255,0; ...
//! phash: <64 grayscale values>  (or two grids separated by |||)
//! pitch: 8000: <samples>              vad: 8000: <samples>
//! tempo: 0.0,0.5,1.0,1.5   (onset seconds; or `sr: samples`)
//! palette: #ff0000, #00ffff           harmony: #3366cc
//! react-plan:|tot-plan:|debate-plan: <goal/problem/motion>
//! pii-redact: <text>                  fairness: A: tp=.. fp=.. tn=.. fn=..; B: ...
//! dp-noise: value=10 epsilon=1 sensitivity=1 seed=42
//! sweep-help:
//! ```

use std::collections::HashMap;

type Ans = (String, f32, &'static str);

const MAX_QUERY_BYTES: usize = 262_144;

fn ok(text: String, confidence: f32, mechanism: &'static str) -> Option<Ans> {
    Some((text, confidence.clamp(0.0, 0.99), mechanism))
}

/// Route an explicitly-prefixed query. Returns `None` for anything
/// without a known prefix (or with an empty/malformed payload).
pub fn answer(query: &str) -> Option<Ans> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let q = query.trim();
    let (prefix, payload) = q.split_once(':')?;
    let prefix = prefix.trim().to_ascii_lowercase();
    let payload = payload.trim();
    if payload.is_empty() && prefix != "sweep-help" {
        return None;
    }
    match prefix.as_str() {
        "sweep-help" => ok(HELP.to_string(), 0.99, "sweep-help"),
        "stem" => h_stem(payload),
        "syllables" => h_syllables(payload),
        "readability" => h_readability(payload),
        "pos" => h_pos(payload),
        "ner" => h_ner(payload),
        "chunk" => h_chunk(payload),
        "nli" => h_nli(payload),
        "stance" => h_stance(payload),
        "claim" => h_claim(payload),
        "emotion" => h_emotion(payload),
        "rhyme" => h_rhyme(payload),
        "meter" => h_meter(payload),
        "synonym" => h_thesaurus(payload, 0),
        "antonym" => h_thesaurus(payload, 1),
        "hypernym" => h_thesaurus(payload, 2),
        "thesaurus" => h_thesaurus(payload, 3),
        "translate-es" => h_translate(payload, 0),
        "translate-fr" => h_translate(payload, 1),
        "translate-de" => h_translate(payload, 2),
        "cloze" => h_cloze(payload),
        "cyclomatic" => h_cyclomatic(payload),
        "clone-hash" => h_clone_hash(payload),
        "dead-code" => h_dead_code(payload),
        "big-o" | "bigo" => h_big_o(payload),
        "api-diff" => h_api_diff(payload),
        "semver" => h_semver(payload),
        "license-scan" => h_license_scan(payload),
        "secret-scan" => h_secret_scan(payload),
        "sql-explain" => h_sql(payload),
        "regex-explain" => h_regex(payload),
        "jsonpath" => h_jsonpath(payload),
        "csv-profile" => h_csv(payload),
        "image-histogram" => h_image(payload, false),
        "dominant-color" => h_image(payload, true),
        "phash" => h_phash(payload),
        "pitch" => h_pitch(payload),
        "vad" => h_vad(payload),
        "tempo" => h_tempo(payload),
        "palette" => h_palette(payload),
        "harmony" => h_harmony(payload),
        "react-plan" => h_react(payload),
        "tot-plan" | "tree-of-thoughts" => h_tot(payload),
        "debate-plan" => h_debate(payload),
        "pii-redact" => h_pii(payload),
        "fairness" => h_fairness(payload),
        "dp-noise" | "laplace" => h_dp(payload),
        _ => None,
    }
}

const HELP: &str = "Explicit prefixes: stem:, syllables:, readability:, pos:, ner:, \
chunk:, nli: (premise ||| hypothesis), stance: (target ||| text), claim:, emotion:, \
rhyme:, meter:, synonym:, antonym:, hypernym:, thesaurus:, translate-es:/-fr:/-de:, \
cloze: (passage ____ ||| options), cyclomatic:, clone-hash:, dead-code:, big-o:, \
api-diff: (old ||| new), semver:, license-scan:, secret-scan:, sql-explain:, \
regex-explain:, jsonpath: (path ||| json), csv-profile:, image-histogram:, \
dominant-color:, phash:, pitch: (sr: samples), vad: (sr: samples), tempo:, \
palette:, harmony:, react-plan:, tot-plan:, debate-plan:, pii-redact:, \
fairness:, dp-noise: (value= epsilon= sensitivity= seed=).";

/// Approximate resident footprint of the static lexicons/tables.
/// Computed from the tables themselves so it cannot drift far from truth.
pub fn resident_bytes() -> usize {
    fn table_bytes(t: &[(&str, &str, &str, &str)]) -> usize {
        t.iter()
            .map(|r| r.0.len() + r.1.len() + r.2.len() + r.3.len() + 64)
            .sum()
    }
    fn pairs_bytes(t: &[(&str, &str)]) -> usize {
        t.iter().map(|r| r.0.len() + r.1.len() + 32).sum()
    }
    fn words_bytes(t: &[&str]) -> usize {
        t.iter().map(|w| w.len() + 16).sum()
    }
    let mut n = 4096; // code-adjacent statics, HELP, dispatch strings
    n += HELP.len();
    n += table_bytes(THESAURUS);
    n += pairs_bytes(DICT_ES) + pairs_bytes(DICT_FR) + pairs_bytes(DICT_DE);
    n += pairs_bytes(PHRASES_ES) + pairs_bytes(PHRASES_FR) + pairs_bytes(PHRASES_DE);
    for (_, words) in EMOTIONS {
        n += words_bytes(words) + 32;
    }
    n += words_bytes(GAZETTEER_GPE) + words_bytes(GAZETTEER_ORG) + words_bytes(FIRST_NAMES);
    n += words_bytes(RHYME_WORDS) + words_bytes(POS_VERBS) + words_bytes(POS_ADJECTIVES);
    n += pairs_bytes(CLOZE_FACTS) + pairs_bytes(COLLOCATIONS);
    n
}

// ---------------------------------------------------------------- helpers

/// Lowercase alphabetic word tokens (internal apostrophes kept).
pub fn word_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        if c.is_alphabetic() || (c == '\'' && !cur.is_empty()) {
            cur.extend(c.to_lowercase());
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out.into_iter()
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Whitespace tokens with surrounding punctuation trimmed, case preserved.
fn surface_tokens(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|t| {
            t.trim_matches(|c: char| {
                matches!(
                    c,
                    '.' | ',' | '!' | '?' | ';' | ':' | '"' | '(' | ')' | '[' | ']'
                )
            })
            .to_string()
        })
        .filter(|t| !t.is_empty())
        .collect()
}

fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?') {
            let s = cur.trim().to_string();
            if word_tokens(&s).len() >= 1 {
                out.push(s);
            }
            cur.clear();
        }
    }
    let s = cur.trim().to_string();
    if !s.is_empty() && !word_tokens(&s).is_empty() {
        out.push(s);
    }
    out
}

fn parse_floats(text: &str) -> Vec<f64> {
    text.split(|c: char| c == ',' || c.is_whitespace() || c == ';')
        .filter(|t| !t.trim().is_empty())
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect()
}

fn split_pair(payload: &str) -> Option<(&str, &str)> {
    payload
        .split_once("|||")
        .map(|(a, b)| (a.trim(), b.trim()))
        .filter(|(a, b)| !a.is_empty() && !b.is_empty())
}

fn contains_word(haystack: &[String], needle: &str) -> bool {
    haystack.iter().any(|w| w == needle)
}

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "and", "or", "but", "if", "of", "at", "by", "for", "with", "to", "in", "on",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "i",
    "you", "he", "she", "we", "they", "as", "from", "has", "have", "had", "do", "does", "did",
    "will", "would", "can", "could", "should", "not", "no", "yes",
];

fn content_words(text: &str) -> Vec<String> {
    word_tokens(text)
        .into_iter()
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .collect()
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------- Porter

/// The Porter (1980) stemming algorithm, implemented in full.
/// Non-ASCII / very short words are returned lowercased, unchanged.
pub fn porter_stem(word: &str) -> String {
    let w: String = word
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if w.len() <= 2 {
        return w;
    }
    let mut b: Vec<u8> = w.into_bytes();
    // consonant test with Porter's y-rule
    fn cons(b: &[u8], i: usize) -> bool {
        match b[i] {
            b'a' | b'e' | b'i' | b'o' | b'u' => false,
            b'y' => i == 0 || !cons(b, i - 1),
            _ => true,
        }
    }
    fn m(b: &[u8]) -> usize {
        // measure: [C](VC)^m[V]
        let n = b.len();
        let mut i = 0;
        let mut count = 0;
        while i < n && cons(b, i) {
            i += 1;
        }
        while i < n {
            while i < n && !cons(b, i) {
                i += 1;
            }
            if i >= n {
                break;
            }
            while i < n && cons(b, i) {
                i += 1;
            }
            count += 1;
        }
        count
    }
    fn vowel_in(b: &[u8]) -> bool {
        (0..b.len()).any(|i| !cons(b, i))
    }
    fn doublec(b: &[u8]) -> bool {
        b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2] && cons(b, b.len() - 1)
    }
    fn cvc(b: &[u8]) -> bool {
        let n = b.len();
        n >= 3
            && cons(b, n - 3)
            && !cons(b, n - 2)
            && cons(b, n - 1)
            && !matches!(b[n - 1], b'w' | b'x' | b'y')
    }
    fn ends(b: &[u8], suf: &str) -> bool {
        b.len() >= suf.len() && &b[b.len() - suf.len()..] == suf.as_bytes()
    }
    fn set_to(b: &mut Vec<u8>, suf_len: usize, rep: &str) {
        let keep = b.len() - suf_len;
        b.truncate(keep);
        b.extend_from_slice(rep.as_bytes());
    }
    // Step 1a
    if ends(&b, "sses") {
        set_to(&mut b, 4, "ss");
    } else if ends(&b, "ies") {
        set_to(&mut b, 3, "i");
    } else if ends(&b, "ss") {
        // unchanged
    } else if ends(&b, "s") {
        b.pop();
    }
    // Step 1b
    let mut step1b_extra = false;
    if ends(&b, "eed") {
        if m(&b[..b.len() - 3]) > 0 {
            set_to(&mut b, 3, "ee");
        }
    } else if ends(&b, "ed") && vowel_in(&b[..b.len() - 2]) {
        b.truncate(b.len() - 2);
        step1b_extra = true;
    } else if ends(&b, "ing") && vowel_in(&b[..b.len() - 3]) {
        b.truncate(b.len() - 3);
        step1b_extra = true;
    }
    if step1b_extra {
        if ends(&b, "at") || ends(&b, "bl") || ends(&b, "iz") {
            b.push(b'e');
        } else if doublec(&b) && !matches!(b[b.len() - 1], b'l' | b's' | b'z') {
            b.pop();
        } else if m(&b) == 1 && cvc(&b) {
            b.push(b'e');
        }
    }
    // Step 1c
    if ends(&b, "y") && vowel_in(&b[..b.len() - 1]) {
        let n = b.len();
        b[n - 1] = b'i';
    }
    // Step 2 (m > 0)
    const STEP2: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("bli", "ble"),
        ("alli", "al"),
        ("entli", "ent"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
        ("logi", "log"),
    ];
    for (suf, rep) in STEP2 {
        if ends(&b, suf) {
            if m(&b[..b.len() - suf.len()]) > 0 {
                set_to(&mut b, suf.len(), rep);
            }
            break;
        }
    }
    // Step 3 (m > 0)
    const STEP3: &[(&str, &str)] = &[
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ];
    for (suf, rep) in STEP3 {
        if ends(&b, suf) {
            if m(&b[..b.len() - suf.len()]) > 0 {
                set_to(&mut b, suf.len(), rep);
            }
            break;
        }
    }
    // Step 4 (m > 1)
    const STEP4: &[&str] = &[
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion",
        "ism", "ate", "iti", "ous", "ive", "ize",
    ];
    for suf in STEP4 {
        if ends(&b, suf) {
            let stem = &b[..b.len() - suf.len()];
            let ion_ok = *suf != "ion" || stem.last().map_or(false, |c| matches!(c, b's' | b't'));
            if m(stem) > 1 && ion_ok {
                b.truncate(b.len() - suf.len());
            }
            break;
        }
    }
    // Step 5a
    if ends(&b, "e") {
        let stem = &b[..b.len() - 1];
        if m(stem) > 1 || (m(stem) == 1 && !cvc(stem)) {
            b.pop();
        }
    }
    // Step 5b
    if m(&b) > 1 && doublec(&b) && b[b.len() - 1] == b'l' {
        b.pop();
    }
    String::from_utf8(b).unwrap_or_default()
}

fn h_stem(payload: &str) -> Option<Ans> {
    let words = word_tokens(payload);
    if words.is_empty() || words.len() > 200 {
        return None;
    }
    let lines: Vec<String> = words
        .iter()
        .map(|w| format!("{} -> {}", w, porter_stem(w)))
        .collect();
    ok(lines.join("\n"), 0.97, "porter-stemmer")
}

// ------------------------------------------------------- syllables/readability

/// Heuristic English syllable count (vowel groups + silent-e/-le rules,
/// small exception table). Exact for most common words, not all.
pub fn count_syllables(word: &str) -> usize {
    let w: String = word
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if w.is_empty() {
        return 0;
    }
    const EXCEPTIONS: &[(&str, usize)] = &[
        ("business", 2),
        ("poem", 2),
        ("poetry", 3),
        ("science", 2),
        ("quiet", 2),
        ("being", 2),
        ("create", 2),
        ("area", 3),
        ("idea", 3),
        ("radio", 3),
        ("video", 3),
        ("every", 2),
        ("family", 3),
        ("chocolate", 2),
        ("aisle", 1),
        ("queue", 1),
        ("people", 2),
        ("simile", 3),
        ("recipe", 3),
        ("catastrophe", 4),
    ];
    if let Some((_, n)) = EXCEPTIONS.iter().find(|(k, _)| *k == w) {
        return *n;
    }
    if w.len() <= 3 {
        return 1;
    }
    let bytes = w.as_bytes();
    let is_vowel = |i: usize| -> bool {
        matches!(bytes[i], b'a' | b'e' | b'i' | b'o' | b'u')
            || (bytes[i] == b'y'
                && i > 0
                && !matches!(bytes[i - 1], b'a' | b'e' | b'i' | b'o' | b'u'))
    };
    let mut count = 0usize;
    let mut prev_vowel = false;
    for i in 0..bytes.len() {
        let v = is_vowel(i);
        if v && !prev_vowel {
            count += 1;
        }
        prev_vowel = v;
    }
    // silent final e (but -le after consonant is its own syllable)
    if w.ends_with('e') {
        let le_syllable = w.ends_with("le")
            && w.len() > 2
            && !matches!(bytes[w.len() - 3], b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
        if !le_syllable && count > 1 {
            count -= 1;
        }
    }
    // -ed / -es endings that add no syllable
    if (w.ends_with("ed") && !w.ends_with("ted") && !w.ends_with("ded"))
        || (w.ends_with("es")
            && !w.ends_with("ses")
            && !w.ends_with("xes")
            && !w.ends_with("zes")
            && !w.ends_with("ches")
            && !w.ends_with("shes"))
    {
        if count > 1 {
            count -= 1;
        }
    }
    count.max(1)
}

fn h_syllables(payload: &str) -> Option<Ans> {
    let words = word_tokens(payload);
    if words.is_empty() || words.len() > 200 {
        return None;
    }
    let total: usize = words.iter().map(|w| count_syllables(w)).sum();
    let parts: Vec<String> = words
        .iter()
        .map(|w| format!("{}={}", w, count_syllables(w)))
        .collect();
    ok(
        format!("{} (total {})", parts.join(", "), total),
        0.85,
        "syllable-counter",
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Readability {
    pub words: usize,
    pub sentences: usize,
    pub syllables: usize,
    pub flesch_reading_ease: f64,
    pub flesch_kincaid_grade: f64,
    pub gunning_fog: f64,
    pub smog: f64,
    pub automated_readability_index: f64,
    pub coleman_liau: f64,
}

pub fn readability(text: &str) -> Option<Readability> {
    let words = word_tokens(text);
    let sents = sentences(text);
    if words.len() < 3 || sents.is_empty() {
        return None;
    }
    let syllables: usize = words.iter().map(|w| count_syllables(w)).sum();
    let complex = words.iter().filter(|w| count_syllables(w) >= 3).count();
    let chars: usize = words.iter().map(|w| w.chars().count()).sum();
    let (w, s, sy) = (words.len() as f64, sents.len() as f64, syllables as f64);
    let asl = w / s;
    let asw = sy / w;
    Some(Readability {
        words: words.len(),
        sentences: sents.len(),
        syllables,
        flesch_reading_ease: 206.835 - 1.015 * asl - 84.6 * asw,
        flesch_kincaid_grade: 0.39 * asl + 11.8 * asw - 15.59,
        gunning_fog: 0.4 * (asl + 100.0 * complex as f64 / w),
        smog: 1.043 * ((complex as f64 * 30.0 / s).sqrt()) + 3.1291,
        automated_readability_index: 4.71 * (chars as f64 / w) + 0.5 * asl - 21.43,
        coleman_liau: 0.0588 * (chars as f64 / w * 100.0) - 0.296 * (s / w * 100.0) - 15.8,
    })
}

fn h_readability(payload: &str) -> Option<Ans> {
    let r = readability(payload)?;
    let band = if r.flesch_reading_ease >= 90.0 {
        "very easy"
    } else if r.flesch_reading_ease >= 70.0 {
        "easy"
    } else if r.flesch_reading_ease >= 50.0 {
        "fairly difficult"
    } else if r.flesch_reading_ease >= 30.0 {
        "difficult"
    } else {
        "very difficult / academic"
    };
    ok(
        format!(
            "{} words, {} sentence(s), {} syllables ({:.2}/word, {:.1} words/sentence)\n\
             Flesch Reading Ease: {:.1} ({})\nFlesch-Kincaid Grade: {:.1}\n\
             Gunning Fog: {:.1}\nSMOG: {:.1}\nARI: {:.1}\nColeman-Liau: {:.1}",
            r.words,
            r.sentences,
            r.syllables,
            r.syllables as f64 / r.words as f64,
            r.words as f64 / r.sentences as f64,
            r.flesch_reading_ease,
            band,
            r.flesch_kincaid_grade,
            r.gunning_fog,
            r.smog,
            r.automated_readability_index,
            r.coleman_liau
        ),
        0.9,
        "readability-formulae",
    )
}

// ---------------------------------------------------------------- POS

const POS_DETERMINERS: &[&str] = &[
    "the", "a", "an", "this", "that", "these", "those", "each", "every", "any", "some", "no",
    "another", "either", "neither", "all", "both", "few", "many", "much", "several",
];
const POS_PRONOUNS: &[&str] = &[
    "i",
    "you",
    "he",
    "she",
    "it",
    "we",
    "they",
    "me",
    "him",
    "her",
    "us",
    "them",
    "who",
    "whom",
    "what",
    "which",
    "myself",
    "yourself",
    "himself",
    "herself",
    "itself",
    "ourselves",
    "themselves",
    "one",
    "someone",
    "everyone",
    "anyone",
    "nobody",
];
const POS_POSSESSIVE: &[&str] = &[
    "my", "your", "his", "its", "our", "their", "mine", "yours", "hers", "ours", "theirs",
];
const POS_PREPOSITIONS: &[&str] = &[
    "in",
    "on",
    "at",
    "by",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "from",
    "up",
    "down",
    "of",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "near",
    "behind",
    "beside",
    "across",
    "along",
    "among",
    "around",
    "because",
    "besides",
    "beyond",
    "inside",
    "outside",
    "toward",
    "towards",
    "upon",
    "within",
    "without",
    "per",
    "via",
    "onto",
    "until",
    "since",
    "despite",
    "throughout",
];
const POS_CONJUNCTIONS: &[&str] = &[
    "and", "but", "or", "nor", "so", "yet", "although", "though", "while", "whereas", "unless",
    "whereas", "whether", "if", "when", "where", "than", "as",
];
const POS_MODALS: &[&str] = &[
    "can", "could", "may", "might", "must", "shall", "should", "will", "would", "ought",
];
const POS_AUX: &[&str] = &[
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", "do",
    "does", "did", "done", "doing",
];
const POS_ADVERBS: &[&str] = &[
    "very",
    "quite",
    "rather",
    "too",
    "also",
    "just",
    "only",
    "even",
    "still",
    "already",
    "always",
    "never",
    "often",
    "sometimes",
    "rarely",
    "now",
    "today",
    "yesterday",
    "tomorrow",
    "here",
    "there",
    "well",
    "fast",
    "hard",
    "together",
    "almost",
    "nearly",
    "really",
    "actually",
    "probably",
    "perhaps",
    "maybe",
    "however",
    "therefore",
    "thus",
    "instead",
    "meanwhile",
    "finally",
    "first",
    "second",
    "not",
    "n't",
    "again",
];
const POS_VERBS: &[&str] = &[
    "go",
    "goes",
    "went",
    "come",
    "came",
    "see",
    "saw",
    "know",
    "knew",
    "get",
    "got",
    "make",
    "made",
    "take",
    "took",
    "say",
    "said",
    "think",
    "thought",
    "give",
    "gave",
    "find",
    "found",
    "tell",
    "told",
    "become",
    "became",
    "leave",
    "left",
    "feel",
    "felt",
    "put",
    "bring",
    "brought",
    "begin",
    "began",
    "keep",
    "kept",
    "hold",
    "held",
    "write",
    "wrote",
    "stand",
    "stood",
    "hear",
    "heard",
    "let",
    "mean",
    "meant",
    "set",
    "meet",
    "met",
    "run",
    "ran",
    "pay",
    "paid",
    "sit",
    "sat",
    "speak",
    "spoke",
    "lie",
    "lay",
    "lead",
    "led",
    "read",
    "grow",
    "grew",
    "lose",
    "lost",
    "fall",
    "fell",
    "send",
    "sent",
    "build",
    "built",
    "understand",
    "understood",
    "draw",
    "drew",
    "break",
    "broke",
    "spend",
    "spent",
    "cut",
    "rise",
    "rose",
    "drive",
    "drove",
    "buy",
    "bought",
    "wear",
    "wore",
    "choose",
    "chose",
    "eat",
    "ate",
    "sleep",
    "slept",
    "sing",
    "sang",
    "drink",
    "drank",
    "swim",
    "swam",
    "teach",
    "taught",
    "catch",
    "caught",
    "win",
    "won",
    "fight",
    "fought",
    "throw",
    "threw",
    "fly",
    "flew",
    "forget",
    "forgot",
    "hide",
    "hid",
    "hit",
    "beat",
    "bite",
    "bit",
    "blow",
    "blew",
    "burn",
    "deal",
    "dealt",
    "dig",
    "dug",
    "feed",
    "fed",
    "freeze",
    "froze",
    "hang",
    "hung",
    "hurt",
    "lay",
    "laid",
    "learn",
    "learnt",
    "lend",
    "lent",
    "light",
    "lit",
    "ride",
    "rode",
    "ring",
    "rang",
    "shake",
    "shook",
    "shine",
    "shone",
    "shoot",
    "shot",
    "shut",
    "sink",
    "sank",
    "slide",
    "slid",
    "spin",
    "spun",
    "steal",
    "stole",
    "stick",
    "stuck",
    "sting",
    "stung",
    "strike",
    "struck",
    "sweep",
    "swept",
    "tear",
    "tore",
    "wake",
    "woke",
    "weep",
    "wept",
    "chase",
    "chased",
    "watch",
    "watched",
    "look",
    "looked",
    "want",
    "wanted",
    "need",
    "needed",
    "like",
    "liked",
    "love",
    "loved",
    "hate",
    "hated",
    "work",
    "worked",
    "play",
    "played",
    "live",
    "lived",
    "die",
    "died",
    "help",
    "helped",
    "ask",
    "asked",
    "try",
    "tried",
    "use",
    "used",
    "call",
    "called",
    "seem",
    "seemed",
    "show",
    "showed",
    "move",
    "moved",
    "believe",
    "believed",
    "happen",
    "happened",
    "provide",
    "provided",
    "include",
    "included",
    "continue",
    "continued",
    "change",
    "changed",
    "follow",
    "followed",
    "stop",
    "stopped",
    "create",
    "created",
    "allow",
    "allowed",
    "add",
    "added",
    "open",
    "opened",
    "walk",
    "walked",
    "talk",
    "talked",
    "start",
    "started",
    "turn",
    "turned",
    "study",
    "studied",
    "learn",
    "learned",
    "wait",
    "waited",
    "sit",
    "visit",
    "visited",
    "arrive",
    "arrived",
    "decide",
    "decided",
    "hope",
    "hoped",
    "wish",
    "wished",
    "bark",
    "barked",
    "jump",
    "jumped",
    "kick",
    "kicked",
    "kiss",
    "kissed",
    "laugh",
    "laughed",
    "smile",
    "smiled",
    "cry",
    "cried",
    "dance",
    "danced",
    "cook",
    "cooked",
    "clean",
    "cleaned",
    "rain",
    "rained",
    "snow",
    "snowed",
];
const POS_ADJECTIVES: &[&str] = &[
    "good",
    "bad",
    "big",
    "small",
    "large",
    "little",
    "long",
    "short",
    "high",
    "low",
    "great",
    "new",
    "old",
    "young",
    "important",
    "different",
    "same",
    "able",
    "happy",
    "sad",
    "hot",
    "cold",
    "warm",
    "cool",
    "fast",
    "slow",
    "easy",
    "hard",
    "difficult",
    "strong",
    "weak",
    "beautiful",
    "ugly",
    "red",
    "blue",
    "green",
    "black",
    "white",
    "yellow",
    "orange",
    "purple",
    "brown",
    "gray",
    "grey",
    "pink",
    "quick",
    "bright",
    "dark",
    "light",
    "heavy",
    "full",
    "empty",
    "open",
    "closed",
    "free",
    "busy",
    "ready",
    "sure",
    "certain",
    "possible",
    "impossible",
    "true",
    "false",
    "right",
    "wrong",
    "best",
    "worst",
    "better",
    "worse",
    "first",
    "last",
    "next",
    "early",
    "late",
    "far",
    "near",
    "rich",
    "poor",
    "safe",
    "dangerous",
    "clean",
    "dirty",
    "quiet",
    "loud",
    "soft",
    "rough",
    "smooth",
    "sharp",
    "sweet",
    "sour",
    "bitter",
    "fresh",
    "dry",
    "wet",
    "thick",
    "thin",
    "wide",
    "narrow",
    "deep",
    "shallow",
    "tall",
    "round",
    "square",
    "flat",
    "straight",
    "curved",
    "ancient",
    "modern",
    "famous",
    "common",
    "rare",
    "strange",
    "normal",
    "special",
    "general",
    "local",
    "national",
    "public",
    "private",
    "lazy",
    "sleepy",
    "hungry",
    "thirsty",
    "angry",
    "funny",
    "pretty",
    "human",
    "natural",
    "social",
    "political",
    "economic",
    "military",
    "legal",
];

fn pos_base(word: &str, surface: &str, sentence_initial: bool) -> &'static str {
    let w = word;
    if w.chars()
        .all(|c| c.is_ascii_digit() || c == '.' || c == ',')
        && !w.is_empty()
    {
        return "CD";
    }
    if POS_DETERMINERS.contains(&w) {
        return "DT";
    }
    if POS_POSSESSIVE.contains(&w) {
        return "PRP$";
    }
    if POS_PRONOUNS.contains(&w) {
        return "PRP";
    }
    if w == "to" {
        return "TO";
    }
    if POS_MODALS.contains(&w) {
        return "MD";
    }
    if POS_PREPOSITIONS.contains(&w) {
        return "IN";
    }
    if POS_CONJUNCTIONS.contains(&w) {
        return "CC";
    }
    if POS_ADVERBS.contains(&w) {
        return "RB";
    }
    if matches!(w, "am" | "is" | "are") {
        return "VBP";
    }
    if matches!(w, "was" | "were") {
        return "VBD";
    }
    if POS_AUX.contains(&w) {
        return if w.ends_with("ing") {
            "VBG"
        } else if w.ends_with("ed") || matches!(w, "been" | "done" | "had" | "did") {
            "VBN"
        } else {
            "VB"
        };
    }
    if POS_VERBS.contains(&w) {
        if w.ends_with("ing") {
            return "VBG";
        }
        if w.ends_with("ed")
            || matches!(
                w,
                "went"
                    | "came"
                    | "saw"
                    | "knew"
                    | "got"
                    | "made"
                    | "took"
                    | "said"
                    | "thought"
                    | "gave"
                    | "found"
                    | "told"
                    | "became"
                    | "left"
                    | "felt"
                    | "brought"
                    | "began"
                    | "kept"
                    | "held"
                    | "wrote"
                    | "stood"
                    | "heard"
                    | "meant"
                    | "met"
                    | "ran"
                    | "paid"
                    | "sat"
                    | "spoke"
                    | "led"
                    | "grew"
                    | "lost"
                    | "fell"
                    | "sent"
                    | "built"
                    | "understood"
                    | "drew"
                    | "broke"
                    | "spent"
                    | "rose"
                    | "drove"
                    | "bought"
                    | "wore"
                    | "chose"
                    | "ate"
                    | "slept"
                    | "sang"
                    | "drank"
                    | "swam"
                    | "taught"
                    | "caught"
                    | "won"
                    | "fought"
                    | "threw"
                    | "flew"
                    | "forgot"
                    | "hid"
                    | "bit"
                    | "blew"
                    | "dealt"
                    | "dug"
                    | "fed"
                    | "froze"
                    | "hung"
                    | "laid"
                    | "lent"
                    | "lit"
                    | "rode"
                    | "rang"
                    | "shook"
                    | "shone"
                    | "shot"
                    | "sank"
                    | "slid"
                    | "spun"
                    | "stole"
                    | "stuck"
                    | "stung"
                    | "struck"
                    | "swept"
                    | "tore"
                    | "woke"
                    | "wept"
            )
        {
            return "VBD";
        }
        if w.ends_with('s') && !matches!(w, "is") {
            return "VBZ";
        }
        return "VB";
    }
    if POS_ADJECTIVES.contains(&w) {
        return if matches!(w, "best" | "worst") {
            "JJS"
        } else if matches!(w, "better" | "worse") {
            "JJR"
        } else {
            "JJ"
        };
    }
    // capitalised mid-sentence -> proper noun
    if !sentence_initial && surface.chars().next().map_or(false, |c| c.is_uppercase()) {
        return if w.ends_with('s') { "NNPS" } else { "NNP" };
    }
    // suffix rules
    if w.len() > 4 && w.ends_with("ly") {
        return "RB";
    }
    if w.len() > 5 && (w.ends_with("ing")) {
        return "VBG";
    }
    if w.len() > 4 && w.ends_with("ed") {
        return "VBD";
    }
    if w.len() > 5
        && (w.ends_with("tion")
            || w.ends_with("sion")
            || w.ends_with("ness")
            || w.ends_with("ment")
            || w.ends_with("ity")
            || w.ends_with("ance")
            || w.ends_with("ence")
            || w.ends_with("ship")
            || w.ends_with("hood")
            || w.ends_with("dom")
            || w.ends_with("ism")
            || w.ends_with("ist")
            || w.ends_with("age")
            || w.ends_with("ure")
            || w.ends_with("sis"))
    {
        return "NN";
    }
    if w.len() > 4
        && (w.ends_with("ous")
            || w.ends_with("ful")
            || w.ends_with("less")
            || w.ends_with("able")
            || w.ends_with("ible")
            || w.ends_with("ive")
            || w.ends_with("ical")
            || w.ends_with("ic")
            || w.ends_with("al")
            || w.ends_with("ish")
            || w.ends_with("like")
            || w.ends_with("worthy"))
    {
        return "JJ";
    }
    if w.len() > 4
        && (w.ends_with("ize") || w.ends_with("ise") || w.ends_with("ify") || w.ends_with("ate"))
    {
        return "VB";
    }
    if w.len() > 5 && w.ends_with("est") {
        return "JJS";
    }
    if w.len() > 4 && w.ends_with("er") {
        return "JJR";
    }
    if w.len() > 3
        && w.ends_with('s')
        && !w.ends_with("ss")
        && !w.ends_with("us")
        && !w.ends_with("is")
    {
        return "NNS";
    }
    "NN"
}

/// Rule/lexicon POS tagger (Penn-Treebank-style tags). Heuristic: good on
/// plain prose, fallible on ambiguity — labelled as such in `answer`.
pub fn pos_tag(text: &str) -> Vec<(String, &'static str)> {
    let surfaces = surface_tokens(text);
    let mut tags: Vec<&'static str> = Vec::with_capacity(surfaces.len());
    for (i, s) in surfaces.iter().enumerate() {
        let w = s.to_ascii_lowercase();
        let initial = i == 0;
        tags.push(pos_base(&w, s, initial));
    }
    // context pass
    for i in 0..surfaces.len() {
        let w = surfaces[i].to_ascii_lowercase();
        let prev = if i > 0 { Some(tags[i - 1]) } else { None };
        match prev {
            Some("MD") | Some("TO") => {
                if matches!(tags[i], "NN" | "NNS" | "JJ") && !POS_ADJECTIVES.contains(&w.as_str()) {
                    tags[i] = "VB";
                }
            }
            Some("DT") | Some("PRP$") => {
                if tags[i] == "VB" || tags[i] == "VBZ" {
                    tags[i] = "NN";
                } else if tags[i] == "VBG" {
                    tags[i] = "JJ";
                }
            }
            Some("PRP") => {
                if tags[i] == "NN" && POS_VERBS.contains(&w.as_str()) {
                    tags[i] = "VBP";
                }
            }
            Some("NN") | Some("NNP") => {
                if tags[i] == "NNS" {
                    tags[i] = "VBZ";
                }
            }
            Some("RB") => {
                if tags[i] == "NN" && w.ends_with("ed") {
                    tags[i] = "VBN";
                }
            }
            _ => {}
        }
        // "will" as noun after determiner handled above; "can" likewise.
        if w == "will" && prev == Some("DT") {
            tags[i] = "NN";
        }
    }
    surfaces.into_iter().zip(tags).collect()
}

fn h_pos(payload: &str) -> Option<Ans> {
    let tagged = pos_tag(payload);
    if tagged.is_empty() || tagged.len() > 300 {
        return None;
    }
    let out: Vec<String> = tagged.iter().map(|(w, t)| format!("{}/{}", w, t)).collect();
    ok(
        format!(
            "{}\n(rule/lexicon tagger; ambiguous words may be mistagged)",
            out.join(" ")
        ),
        0.72,
        "rule-pos-tagger",
    )
}

// ---------------------------------------------------------------- NER

const GAZETTEER_GPE: &[&str] = &[
    "France",
    "Germany",
    "Spain",
    "Italy",
    "Portugal",
    "England",
    "Scotland",
    "Wales",
    "Ireland",
    "Canada",
    "Mexico",
    "Brazil",
    "Argentina",
    "Chile",
    "Peru",
    "Colombia",
    "Japan",
    "China",
    "India",
    "Pakistan",
    "Bangladesh",
    "Indonesia",
    "Vietnam",
    "Thailand",
    "Malaysia",
    "Philippines",
    "Australia",
    "Egypt",
    "Nigeria",
    "Kenya",
    "Ethiopia",
    "Morocco",
    "Algeria",
    "Turkey",
    "Iran",
    "Iraq",
    "Israel",
    "Jordan",
    "Lebanon",
    "Syria",
    "Yemen",
    "Ukraine",
    "Poland",
    "Romania",
    "Hungary",
    "Austria",
    "Switzerland",
    "Belgium",
    "Netherlands",
    "Denmark",
    "Norway",
    "Sweden",
    "Finland",
    "Iceland",
    "Greece",
    "Russia",
    "Paris",
    "London",
    "Berlin",
    "Madrid",
    "Rome",
    "Lisbon",
    "Dublin",
    "Toronto",
    "Vancouver",
    "Tokyo",
    "Beijing",
    "Shanghai",
    "Delhi",
    "Mumbai",
    "Sydney",
    "Melbourne",
    "Cairo",
    "Lagos",
    "Nairobi",
    "Istanbul",
    "Tehran",
    "Baghdad",
    "Jerusalem",
    "Kyiv",
    "Warsaw",
    "Vienna",
    "Zurich",
    "Brussels",
    "Amsterdam",
    "Copenhagen",
    "Oslo",
    "Stockholm",
    "Helsinki",
    "Athens",
    "Moscow",
    "Washington",
    "Seattle",
    "Portland",
    "Chicago",
    "Boston",
    "Denver",
    "Austin",
    "Dallas",
    "Houston",
    "Phoenix",
    "Atlanta",
    "Miami",
    "Tacoma",
    "California",
    "Texas",
    "Florida",
    "Oregon",
    "Nevada",
    "Arizona",
    "Colorado",
    "Georgia",
    "Virginia",
    "Maryland",
    "Delaware",
    "Vermont",
    "Maine",
    "Alaska",
    "Hawaii",
    "America",
    "Europe",
    "Asia",
    "Africa",
    "Oceania",
    "Antarctica",
    "United States",
    "United Kingdom",
    "New York",
    "Los Angeles",
    "San Francisco",
    "South Korea",
    "North Korea",
    "Saudi Arabia",
    "New Zealand",
    "South Africa",
    "Czech Republic",
    "Hong Kong",
    "Rio de Janeiro",
    "Buenos Aires",
];
const GAZETTEER_ORG: &[&str] = &[
    "Google",
    "Microsoft",
    "Apple",
    "Amazon",
    "Meta",
    "Facebook",
    "Netflix",
    "Tesla",
    "SpaceX",
    "NASA",
    "FBI",
    "CIA",
    "NSA",
    "United Nations",
    "World Bank",
    "Red Cross",
    "Harvard",
    "Stanford",
    "Oxford",
    "Cambridge",
    "MIT",
    "GitHub",
    "Wikipedia",
    "WordPress",
    "Mozilla",
    "Linux",
    "Boeing",
    "Airbus",
    "Toyota",
    "Ford",
    "Samsung",
    "Intel",
    "Nvidia",
    "Oracle",
    "Adobe",
    "Disney",
    "BBC",
    "CNN",
    "Reuters",
];
const FIRST_NAMES: &[&str] = &[
    "James",
    "Mary",
    "John",
    "Patricia",
    "Robert",
    "Jennifer",
    "Michael",
    "Linda",
    "William",
    "Elizabeth",
    "David",
    "Barbara",
    "Richard",
    "Susan",
    "Joseph",
    "Jessica",
    "Thomas",
    "Sarah",
    "Charles",
    "Karen",
    "Daniel",
    "Nancy",
    "Matthew",
    "Lisa",
    "Anthony",
    "Betty",
    "Mark",
    "Margaret",
    "Donald",
    "Sandra",
    "Steven",
    "Ashley",
    "Paul",
    "Kimberly",
    "Andrew",
    "Emily",
    "Joshua",
    "Michelle",
    "Kenneth",
    "Dorothy",
    "Kevin",
    "Amanda",
    "Brian",
    "Melissa",
    "George",
    "Deborah",
    "Timothy",
    "Stephanie",
    "Ronald",
    "Rebecca",
    "Stanley",
    "Alice",
    "Bob",
    "Carol",
    "Eve",
    "Frank",
    "Grace",
    "Henry",
    "Irene",
    "Jack",
    "Kate",
    "Leo",
    "Mia",
    "Noah",
    "Olivia",
    "Peter",
    "Quinn",
    "Rosa",
    "Sam",
    "Tina",
    "Uma",
    "Victor",
    "Wendy",
    "Yusuf",
    "Zara",
    "Ahmed",
    "Fatima",
    "Priya",
    "Raj",
    "Chen",
    "Wei",
    "Yuki",
    "Hiro",
    "Ivan",
    "Olga",
    "Pierre",
    "Marie",
    "Hans",
    "Greta",
    "Carlos",
    "Lucia",
    "Mateo",
    "Sofia",
    "Liam",
    "Emma",
    "Ava",
    "Lucas",
    "Amelia",
];
const ORG_SUFFIXES: &[&str] = &[
    "Inc",
    "Corp",
    "Corporation",
    "Company",
    "Co",
    "Ltd",
    "LLC",
    "University",
    "College",
    "Institute",
    "Hospital",
    "Bank",
    "Airlines",
    "Studios",
    "Labs",
    "Systems",
    "Technologies",
    "Foundation",
    "Association",
    "Department",
    "Ministry",
    "School",
    "Museum",
    "Library",
    "Church",
    "Group",
    "Holdings",
    "Partners",
    "Networks",
];
const MONTHS: &[&str] = &[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn is_email(tok: &str) -> bool {
    let t = tok.trim_matches(|c: char| matches!(c, '.' | ',' | ';' | '(' | ')' | '<' | '>'));
    match t.split_once('@') {
        Some((local, domain)) => {
            !local.is_empty()
                && domain.contains('.')
                && domain.rsplit('.').next().map_or(false, |tld| {
                    tld.len() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic())
                })
                && t.chars().all(|c| !c.is_whitespace())
        }
        None => false,
    }
}

/// Gazetteer + pattern NER. Returns (surface, type) pairs in text order.
pub fn extract_entities(text: &str) -> Vec<(String, &'static str)> {
    let mut out: Vec<(String, &'static str)> = Vec::new();
    // pattern entities over whitespace tokens
    for raw in text.split_whitespace() {
        let tok = raw.trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '"' | '\''));
        if is_email(tok) {
            out.push((tok.trim_end_matches('.').to_string(), "EMAIL"));
        } else if tok.starts_with("http://")
            || tok.starts_with("https://")
            || tok.starts_with("www.")
        {
            out.push((tok.trim_end_matches('.').to_string(), "URL"));
        } else if (tok.starts_with('$') || tok.starts_with('€') || tok.starts_with('£'))
            && tok[1..]
                .chars()
                .next()
                .map_or(false, |c| c.is_ascii_digit())
        {
            out.push((
                tok.trim_end_matches(|c| c == '.' || c == ',').to_string(),
                "MONEY",
            ));
        } else if tok.ends_with('%')
            && tok[..tok.len() - 1]
                .chars()
                .all(|c| c.is_ascii_digit() || c == '.')
            && tok.len() > 1
        {
            out.push((tok.to_string(), "PERCENT"));
        } else if is_iso_date(tok.trim_end_matches(|c| c == '.' || c == ',')) {
            out.push((
                tok.trim_end_matches(|c| c == '.' || c == ',').to_string(),
                "DATE",
            ));
        }
    }
    // gazetteer (longest first so "New York" beats "York"-style fragments)
    let mut gaz: Vec<(&str, &'static str)> = GAZETTEER_GPE
        .iter()
        .map(|g| (*g, "GPE"))
        .chain(GAZETTEER_ORG.iter().map(|g| (*g, "ORG")))
        .collect();
    gaz.sort_by_key(|(g, _)| std::cmp::Reverse(g.len()));
    let mut claimed: Vec<(usize, usize)> = Vec::new();
    for (name, kind) in &gaz {
        let mut start = 0;
        while let Some(pos) = text[start..].find(name) {
            let s = start + pos;
            let e = s + name.len();
            let before_ok = s == 0
                || !text[..s]
                    .chars()
                    .last()
                    .map_or(false, |c| c.is_alphanumeric());
            let after_ok = e >= text.len()
                || !text[e..]
                    .chars()
                    .next()
                    .map_or(false, |c| c.is_alphanumeric());
            if before_ok && after_ok && !claimed.iter().any(|(a, b)| s < *b && e > *a) {
                claimed.push((s, e));
                out.push((name.to_string(), kind));
            }
            start = e.max(s + 1);
        }
    }
    // capitalised sequences: PERSON / ORG-by-suffix / DATE-by-month
    let surfaces: Vec<&str> = text.split_whitespace().collect();
    let clean = |t: &str| {
        t.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '(' | ')'))
            .to_string()
    };
    let mut i = 0;
    while i < surfaces.len() {
        let tok = clean(surfaces[i]);
        let cap = tok.chars().next().map_or(false, |c| c.is_uppercase())
            && tok.chars().any(|c| c.is_lowercase());
        let title = matches!(
            tok.as_str(),
            "Mr" | "Mrs"
                | "Ms"
                | "Miss"
                | "Dr"
                | "Prof"
                | "Professor"
                | "President"
                | "Senator"
                | "Governor"
                | "Captain"
                | "Sir"
                | "Madam"
        );
        if title && i + 1 < surfaces.len() {
            let mut name = Vec::new();
            let mut j = i + 1;
            while j < surfaces.len() && name.len() < 3 {
                let t = clean(surfaces[j]);
                if t.chars().next().map_or(false, |c| c.is_uppercase()) {
                    name.push(t);
                    j += 1;
                } else {
                    break;
                }
            }
            if !name.is_empty() {
                push_unique(&mut out, name.join(" "), "PERSON");
                i = j;
                continue;
            }
        }
        if MONTHS.contains(&tok.as_str()) {
            // Month D[,] YYYY  |  Month YYYY
            let mut parts = vec![tok.clone()];
            let mut j = i + 1;
            while j < surfaces.len() && parts.len() < 3 {
                let t = clean(surfaces[j]);
                if t.chars().all(|c| c.is_ascii_digit()) && !t.is_empty() {
                    parts.push(t);
                    j += 1;
                } else {
                    break;
                }
            }
            if parts.len() > 1 {
                push_unique(&mut out, parts.join(" "), "DATE");
                i = j;
                continue;
            }
        }
        if cap && i > 0 {
            // gather capitalised run
            let mut run = vec![tok.clone()];
            let mut j = i + 1;
            while j < surfaces.len() && run.len() < 4 {
                let t = clean(surfaces[j]);
                if t.chars().next().map_or(false, |c| c.is_uppercase())
                    && t.chars().any(|c| c.is_lowercase())
                {
                    run.push(t);
                    j += 1;
                } else {
                    break;
                }
            }
            let joined = run.join(" ");
            let already = out.iter().any(|(s, _)| s == &joined) || claimed.iter().any(|_| false);
            if !already {
                if run.iter().any(|t| ORG_SUFFIXES.contains(&t.as_str())) {
                    push_unique(&mut out, joined, "ORG");
                } else if run.len() >= 2 && FIRST_NAMES.contains(&run[0].as_str()) {
                    push_unique(&mut out, joined, "PERSON");
                } else if run.len() == 1 && FIRST_NAMES.contains(&run[0].as_str()) {
                    push_unique(&mut out, joined, "PERSON");
                }
            }
            i = j.max(i + 1);
            continue;
        }
        i += 1;
    }
    out
}

fn push_unique(out: &mut Vec<(String, &'static str)>, surface: String, kind: &'static str) {
    if !out.iter().any(|(s, k)| s == &surface && *k == kind) {
        out.push((surface, kind));
    }
}

fn is_iso_date(tok: &str) -> bool {
    let parts: Vec<&str> = tok.split('-').collect();
    parts.len() == 3
        && parts[0].len() == 4
        && parts[0].chars().all(|c| c.is_ascii_digit())
        && parts[1].len() == 2
        && parts[2].len() == 2
        && parts[1]
            .parse::<u32>()
            .map_or(false, |m| (1..=12).contains(&m))
        && parts[2]
            .parse::<u32>()
            .map_or(false, |d| (1..=31).contains(&d))
}

fn h_ner(payload: &str) -> Option<Ans> {
    if word_tokens(payload).is_empty() {
        return None;
    }
    let ents = extract_entities(payload);
    if ents.is_empty() {
        return ok(
            "No entities found (gazetteer/pattern NER; absence is not proof none exist)."
                .to_string(),
            0.55,
            "gazetteer-ner",
        );
    }
    let lines: Vec<String> = ents.iter().map(|(s, k)| format!("{}: {}", k, s)).collect();
    ok(lines.join("\n"), 0.78, "gazetteer-ner")
}

// ------------------------------------------------------- chunking / deps-ish

fn h_chunk(payload: &str) -> Option<Ans> {
    let tagged = pos_tag(payload);
    if tagged.len() < 2 || tagged.len() > 200 {
        return None;
    }
    #[derive(Debug)]
    struct Chunk {
        kind: &'static str,
        words: Vec<String>,
        head: String,
    }
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut i = 0;
    while i < tagged.len() {
        let (w, t) = &tagged[i];
        match *t {
            "DT" | "PRP$" | "PRP" | "NN" | "NNS" | "NNP" | "NNPS" | "JJ" | "JJR" | "JJS" | "CD" => {
                let start = i;
                let mut head = w.clone();
                while i < tagged.len()
                    && matches!(
                        tagged[i].1,
                        "DT" | "PRP$"
                            | "JJ"
                            | "JJR"
                            | "JJS"
                            | "CD"
                            | "NN"
                            | "NNS"
                            | "NNP"
                            | "NNPS"
                            | "PRP"
                    )
                {
                    if matches!(tagged[i].1, "NN" | "NNS" | "NNP" | "NNPS" | "PRP") {
                        head = tagged[i].0.clone();
                    }
                    i += 1;
                    // stop NP after its head noun unless another noun follows
                    if matches!(tagged[i - 1].1, "NN" | "NNS" | "NNP" | "NNPS" | "PRP")
                        && !(i < tagged.len()
                            && matches!(tagged[i].1, "NN" | "NNS" | "NNP" | "NNPS"))
                    {
                        break;
                    }
                }
                chunks.push(Chunk {
                    kind: "NP",
                    words: tagged[start..i].iter().map(|x| x.0.clone()).collect(),
                    head,
                });
            }
            "VB" | "VBD" | "VBG" | "VBN" | "VBP" | "VBZ" | "MD" | "RB" => {
                let start = i;
                let mut head = w.clone();
                while i < tagged.len()
                    && matches!(
                        tagged[i].1,
                        "VB" | "VBD" | "VBG" | "VBN" | "VBP" | "VBZ" | "MD" | "RB" | "TO"
                    )
                {
                    if tagged[i].1.starts_with("VB") {
                        head = tagged[i].0.clone();
                    }
                    i += 1;
                }
                // trailing RB-only chunk is ADVP
                let kind = if tagged[start..i].iter().all(|x| x.1 == "RB") {
                    "ADVP"
                } else {
                    "VP"
                };
                chunks.push(Chunk {
                    kind,
                    words: tagged[start..i].iter().map(|x| x.0.clone()).collect(),
                    head,
                });
            }
            "IN" | "TO"
                if *t == "IN"
                    || tagged.get(i + 1).map_or(false, |n| {
                        matches!(n.1, "DT" | "PRP$" | "PRP" | "NN" | "NNS" | "NNP" | "JJ")
                    }) =>
            {
                // PP = preposition + following NP (consumed next as its own NP,
                // here we fold it in)
                let prep = w.clone();
                i += 1;
                let start = i;
                let mut head = String::new();
                while i < tagged.len()
                    && matches!(
                        tagged[i].1,
                        "DT" | "PRP$"
                            | "JJ"
                            | "JJR"
                            | "JJS"
                            | "CD"
                            | "NN"
                            | "NNS"
                            | "NNP"
                            | "NNPS"
                            | "PRP"
                    )
                {
                    if matches!(tagged[i].1, "NN" | "NNS" | "NNP" | "NNPS" | "PRP") {
                        head = tagged[i].0.clone();
                    }
                    i += 1;
                    if matches!(tagged[i - 1].1, "NN" | "NNS" | "NNP" | "NNPS" | "PRP")
                        && !(i < tagged.len()
                            && matches!(tagged[i].1, "NN" | "NNS" | "NNP" | "NNPS"))
                    {
                        break;
                    }
                }
                let mut words = vec![prep];
                words.extend(tagged[start..i].iter().map(|x| x.0.clone()));
                chunks.push(Chunk {
                    kind: "PP",
                    words,
                    head,
                });
            }
            _ => {
                chunks.push(Chunk {
                    kind: "OTHER",
                    words: vec![w.clone()],
                    head: w.clone(),
                });
                i += 1;
            }
        }
    }
    let mut out = String::new();
    for c in &chunks {
        out.push_str(&format!("[{} {}] ", c.kind, c.words.join(" ")));
    }
    out.push('\n');
    // dependency-ish relations around the first VP (root)
    if let Some(vp) = chunks.iter().position(|c| c.kind == "VP") {
        let root = &chunks[vp].head;
        out.push_str(&format!("root: {}\n", root));
        if let Some(subj) = chunks[..vp].iter().rev().find(|c| c.kind == "NP") {
            out.push_str(&format!("nsubj({}, {})\n", root, subj.head));
        }
        let mut seen_obj = false;
        for c in &chunks[vp + 1..] {
            match c.kind {
                "NP" if !seen_obj => {
                    out.push_str(&format!("dobj({}, {})\n", root, c.head));
                    seen_obj = true;
                }
                "PP" => {
                    out.push_str(&format!(
                        "prep_{}({}, {})\n",
                        c.words[0].to_ascii_lowercase(),
                        root,
                        c.head
                    ));
                }
                "ADVP" => {
                    out.push_str(&format!("advmod({}, {})\n", root, c.head));
                }
                _ => {}
            }
        }
    } else {
        out.push_str("(no verb phrase found; chunks only)\n");
    }
    out.push_str("(shallow chunking + head relations, not a full dependency parse)");
    ok(out, 0.66, "chunking-dependency-heuristic")
}

// ---------------------------------------------------------------- NLI

const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("hot", "cold"),
    ("big", "small"),
    ("large", "small"),
    ("fast", "slow"),
    ("good", "bad"),
    ("happy", "sad"),
    ("alive", "dead"),
    ("open", "closed"),
    ("up", "down"),
    ("left", "right"),
    ("more", "less"),
    ("always", "never"),
    ("all", "none"),
    ("everyone", "nobody"),
    ("love", "hate"),
    ("win", "lose"),
    ("won", "lost"),
    ("rich", "poor"),
    ("young", "old"),
    ("new", "old"),
    ("true", "false"),
    ("yes", "no"),
    ("before", "after"),
    ("first", "last"),
    ("high", "low"),
    ("strong", "weak"),
    ("easy", "hard"),
    ("safe", "dangerous"),
    ("full", "empty"),
    ("light", "dark"),
    ("day", "night"),
    ("start", "end"),
    ("begin", "end"),
    ("increase", "decrease"),
    ("rise", "fall"),
    ("buy", "sell"),
    ("give", "take"),
    ("come", "go"),
    ("arrive", "leave"),
    ("remember", "forget"),
    ("present", "absent"),
    ("inside", "outside"),
    ("above", "below"),
    ("over", "under"),
];

fn has_negation(words: &[String]) -> bool {
    words.iter().any(|w| {
        matches!(
            w.as_str(),
            "not"
                | "no"
                | "never"
                | "none"
                | "nobody"
                | "nothing"
                | "neither"
                | "nor"
                | "cannot"
                | "can't"
                | "don't"
                | "doesn't"
                | "didn't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "won't"
                | "wouldn't"
                | "shouldn't"
                | "without"
        ) || w.ends_with("n't")
    })
}

fn numbers_in(text: &str) -> Vec<f64> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '.'))
        .filter(|t| !t.is_empty() && *t != ".")
        .filter_map(|t| t.parse::<f64>().ok())
        .collect()
}

/// Heuristic NLI: lexical overlap, negation, antonyms, numeric and
/// quantifier mismatch. Returns (label, score 0..1, reasons).
pub fn nli(premise: &str, hypothesis: &str) -> (&'static str, f64, Vec<String>) {
    let p = content_words(premise);
    let h = content_words(hypothesis);
    let p_stems: Vec<String> = p.iter().map(|w| porter_stem(w)).collect();
    let h_stems: Vec<String> = h.iter().map(|w| porter_stem(w)).collect();
    let mut reasons = Vec::new();
    if h_stems.is_empty() {
        return ("neutral", 0.5, vec!["empty hypothesis".into()]);
    }
    let covered = h_stems.iter().filter(|s| p_stems.contains(s)).count();
    let overlap = covered as f64 / h_stems.len() as f64;
    reasons.push(format!(
        "hypothesis content-word coverage {:.0}%",
        overlap * 100.0
    ));
    let p_words = word_tokens(premise);
    let h_words = word_tokens(hypothesis);
    let neg_flip = has_negation(&p_words) != has_negation(&h_words);
    let mut contradiction = 0.0f64;
    if neg_flip && overlap > 0.4 {
        contradiction += 0.65;
        reasons.push("negation present on one side only".into());
    }
    for (a, b) in ANTONYM_PAIRS {
        let (pa, pb) = (contains_word(&p_words, a), contains_word(&p_words, b));
        let (ha, hb) = (contains_word(&h_words, a), contains_word(&h_words, b));
        if (pa && hb && !pb && !ha) || (pb && ha && !pa && !hb) {
            contradiction += 0.6;
            reasons.push(format!("antonym clash: {} vs {}", a, b));
        }
    }
    let (pn, hn) = (numbers_in(premise), numbers_in(hypothesis));
    if !pn.is_empty() && !hn.is_empty() && hn.iter().any(|n| !pn.contains(n)) && overlap > 0.3 {
        contradiction += 0.55;
        reasons.push(format!(
            "numeric mismatch: premise {:?} vs hypothesis {:?}",
            pn, hn
        ));
    }
    // quantifier strengthening: some -> all is not entailed
    let p_some = p_words
        .iter()
        .any(|w| matches!(w.as_str(), "some" | "many" | "few" | "several"));
    let h_all = h_words
        .iter()
        .any(|w| matches!(w.as_str(), "all" | "every" | "always" | "everyone"));
    if p_some && h_all {
        reasons.push("quantifier strengthening (some -> all) is not entailed".into());
        if contradiction < 0.5 {
            return ("neutral", 0.62, reasons);
        }
    }
    if contradiction >= 0.55 {
        return (
            "contradiction",
            (0.55 + contradiction * 0.35).min(0.92),
            reasons,
        );
    }
    if overlap >= 0.8 {
        ("entailment", 0.55 + overlap * 0.35, reasons)
    } else if overlap >= 0.5 {
        ("entailment", 0.52 + overlap * 0.2, reasons)
    } else {
        reasons.push("hypothesis introduces material not in the premise".into());
        ("neutral", 0.55 + (1.0 - overlap) * 0.25, reasons)
    }
}

fn h_nli(payload: &str) -> Option<Ans> {
    let (premise, hypothesis) = split_pair(payload)?;
    let (label, score, reasons) = nli(premise, hypothesis);
    ok(
        format!(
            "{} (heuristic score {:.2})\n{}",
            label,
            score,
            reasons
                .iter()
                .map(|r| format!("- {}", r))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        (score as f32) * 0.85,
        "nli-heuristic",
    )
}

// ------------------------------------------------------- stance / claim

const SUPPORT_MARKERS: &[&str] = &[
    "support",
    "supports",
    "supported",
    "favor",
    "favours",
    "favors",
    "endorse",
    "endorses",
    "back",
    "backs",
    "approve",
    "approves",
    "welcome",
    "welcomes",
    "praise",
    "praises",
    "beneficial",
    "necessary",
    "essential",
    "should adopt",
    "in favor",
    "in favour",
    "good idea",
    "step forward",
    "champion",
    "advocate",
    "defend",
    "defends",
];
const OPPOSE_MARKERS: &[&str] = &[
    "oppose",
    "opposes",
    "opposed",
    "against",
    "reject",
    "rejects",
    "ban",
    "bans",
    "condemn",
    "condemns",
    "criticize",
    "criticise",
    "harmful",
    "dangerous",
    "must stop",
    "should not",
    "must not",
    "terrible idea",
    "step backward",
    "protest",
    "resist",
    "abolish",
    "scrap",
    "block",
    "blocks",
    "veto",
    "denounce",
    "deplore",
];

fn marker_hits(text_lower: &str, words: &[String], markers: &[&str]) -> Vec<String> {
    let mut hits = Vec::new();
    for m in markers {
        if m.contains(' ') {
            if text_lower.contains(m) {
                hits.push(m.to_string());
            }
        } else if contains_word(words, m) {
            hits.push(m.to_string());
        }
    }
    hits
}

fn h_stance(payload: &str) -> Option<Ans> {
    let (target, text) = split_pair(payload)?;
    let words = word_tokens(text);
    let lower = text.to_ascii_lowercase();
    let target_words = content_words(target);
    let mentions = target_words
        .iter()
        .filter(|t| words.contains(t) || words.iter().any(|w| porter_stem(w) == porter_stem(t)))
        .count();
    let support = marker_hits(&lower, &words, SUPPORT_MARKERS);
    let oppose = marker_hits(&lower, &words, OPPOSE_MARKERS);
    let (label, conf) = if mentions == 0 {
        ("no stance expressed (target not mentioned)", 0.6)
    } else if support.len() > oppose.len() {
        (
            "in favor",
            0.55 + 0.1 * (support.len() - oppose.len()) as f32,
        )
    } else if oppose.len() > support.len() {
        (
            "against",
            0.55 + 0.1 * (oppose.len() - support.len()) as f32,
        )
    } else if support.is_empty() {
        ("neutral / reporting", 0.58)
    } else {
        ("mixed", 0.55)
    };
    ok(
        format!(
            "stance toward \"{}\": {}\nsupport markers: {}\noppose markers: {}",
            target,
            label,
            if support.is_empty() {
                "none".into()
            } else {
                support.join(", ")
            },
            if oppose.is_empty() {
                "none".into()
            } else {
                oppose.join(", ")
            }
        ),
        conf.min(0.85),
        "stance-marker-heuristic",
    )
}

const CLAIM_MARKERS: &[&str] = &[
    "studies show",
    "research shows",
    "scientists say",
    "experts say",
    "proven",
    "proves",
    "clearly",
    "obviously",
    "undeniably",
    "everyone knows",
    "it is known",
    "fact is",
    "will cause",
    "leads to",
    "causes",
    "increases",
    "decreases",
    "reduces",
    "raises",
    "more than",
    "less than",
    "most",
    "best",
    "worst",
    "first ever",
    "record",
    "always",
    "never",
    "must",
    "should",
    "guaranteed",
    "miracle",
    "secret",
    "they don't want",
];

fn h_claim(payload: &str) -> Option<Ans> {
    let sents = sentences(payload);
    if sents.is_empty() {
        return None;
    }
    let mut scored: Vec<(f64, String, Vec<String>)> = Vec::new();
    for s in &sents {
        let words = word_tokens(s);
        let lower = s.to_ascii_lowercase();
        let mut hits = marker_hits(&lower, &words, CLAIM_MARKERS);
        let mut score = hits.len() as f64;
        if !numbers_in(s).is_empty() {
            score += 1.5;
            hits.push("statistic/number".into());
        }
        if s.contains('%') {
            score += 1.0;
            hits.push("percentage".into());
        }
        if words.len() >= 6 {
            score += 0.5;
        }
        scored.push((score, s.clone(), hits));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = String::from("check-worthiness (heuristic, higher = more claim-like):\n");
    for (score, s, hits) in &scored {
        out.push_str(&format!(
            "[{:.1}] {}{}\n",
            score,
            s,
            if hits.is_empty() {
                String::new()
            } else {
                format!("  ({})", hits.join(", "))
            }
        ));
    }
    out.push_str("This flags claim-like sentences; it does not verify them.");
    ok(out, 0.68, "claim-detection-heuristic")
}

// ---------------------------------------------------------------- emotion

const EMOTIONS: &[(&str, &[&str])] = &[
    (
        "joy",
        &[
            "happy",
            "joy",
            "joyful",
            "delight",
            "delighted",
            "glad",
            "cheerful",
            "elated",
            "thrilled",
            "wonderful",
            "fantastic",
            "great",
            "love",
            "loved",
            "beautiful",
            "smile",
            "laugh",
            "celebrate",
            "bliss",
            "grateful",
            "pleased",
            "excited",
            "amazing",
            "brilliant",
            "sunny",
            "warm",
        ],
    ),
    (
        "anger",
        &[
            "angry",
            "anger",
            "furious",
            "rage",
            "outrage",
            "annoyed",
            "irritated",
            "hate",
            "hated",
            "stupid",
            "idiot",
            "damn",
            "frustrated",
            "frustrating",
            "unfair",
            "injustice",
            "betrayed",
            "hostile",
            "mad",
            "livid",
            "resent",
            "blame",
            "corrupt",
            "disgrace",
            "shameful",
            "infuriating",
        ],
    ),
    (
        "fear",
        &[
            "afraid",
            "fear",
            "scared",
            "terrified",
            "panic",
            "anxious",
            "anxiety",
            "worried",
            "worry",
            "dread",
            "horror",
            "frightened",
            "nervous",
            "threat",
            "danger",
            "dangerous",
            "risk",
            "uncertain",
            "helpless",
            "trembling",
            "alarm",
            "uneasy",
            "phobia",
            "terror",
            "nightmare",
        ],
    ),
    (
        "sadness",
        &[
            "sad",
            "sadness",
            "grief",
            "sorrow",
            "depressed",
            "depression",
            "cry",
            "cried",
            "tears",
            "lonely",
            "alone",
            "miss",
            "missing",
            "loss",
            "lost",
            "hurt",
            "pain",
            "suffering",
            "miserable",
            "hopeless",
            "regret",
            "sorry",
            "disappointed",
            "heartbroken",
            "gloomy",
            "melancholy",
        ],
    ),
    (
        "disgust",
        &[
            "disgusting",
            "disgust",
            "gross",
            "revolting",
            "repulsive",
            "vile",
            "nasty",
            "filthy",
            "sickening",
            "loathsome",
            "abhorrent",
            "contempt",
            "despise",
            "rotten",
            "foul",
            "hideous",
            "repugnant",
            "nauseating",
            "appalling",
            "deplorable",
        ],
    ),
    (
        "surprise",
        &[
            "surprised",
            "surprise",
            "amazed",
            "astonished",
            "shocked",
            "wow",
            "unexpected",
            "suddenly",
            "incredible",
            "unbelievable",
            "stunned",
            "startled",
            "astounding",
            "remarkable",
            "extraordinary",
            "whoa",
            "gasp",
        ],
    ),
    (
        "trust",
        &[
            "trust",
            "trusted",
            "reliable",
            "honest",
            "faith",
            "believe",
            "confident",
            "confidence",
            "safe",
            "secure",
            "loyal",
            "dependable",
            "sincere",
            "genuine",
            "integrity",
            "promise",
            "committed",
            "steady",
            "proven",
            "credible",
        ],
    ),
    (
        "anticipation",
        &[
            "expect",
            "expected",
            "anticipate",
            "hope",
            "hopeful",
            "waiting",
            "soon",
            "future",
            "plan",
            "planned",
            "prepare",
            "ready",
            "eager",
            "looking",
            "forward",
            "upcoming",
            "tomorrow",
            "next",
            "will",
            "predict",
            "forecast",
        ],
    ),
];

fn h_emotion(payload: &str) -> Option<Ans> {
    let words = word_tokens(payload);
    if words.is_empty() {
        return None;
    }
    let mut scores: Vec<(&str, f64, Vec<String>)> = Vec::new();
    for (name, lexicon) in EMOTIONS {
        let mut score = 0.0;
        let mut hits = Vec::new();
        for (i, w) in words.iter().enumerate() {
            if lexicon.contains(&w.as_str()) {
                let mut weight = 1.0;
                // intensifier / negation window
                if i > 0
                    && matches!(
                        words[i - 1].as_str(),
                        "very" | "so" | "really" | "extremely" | "totally"
                    )
                {
                    weight = 1.5;
                }
                if i > 0 && matches!(words[i - 1].as_str(), "not" | "never" | "no") {
                    weight = -0.8;
                }
                score += weight;
                hits.push(w.clone());
            }
        }
        scores.push((name, score, hits));
    }
    let total: f64 = scores.iter().map(|(_, s, _)| s.max(0.0)).sum();
    if total <= 0.0 {
        return ok(
            "No emotion-lexicon words found; text reads neutral to this lexicon.".into(),
            0.55,
            "emotion-lexicon",
        );
    }
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = String::new();
    for (name, score, hits) in &scores {
        if *score > 0.0 {
            out.push_str(&format!(
                "{}: {:.0}% ({})\n",
                name,
                score / total * 100.0,
                hits.join(", ")
            ));
        }
    }
    let valence = (scores
        .iter()
        .filter(|(n, _, _)| matches!(*n, "joy" | "trust" | "anticipation"))
        .map(|(_, s, _)| s.max(0.0))
        .sum::<f64>()
        - scores
            .iter()
            .filter(|(n, _, _)| matches!(*n, "anger" | "fear" | "sadness" | "disgust"))
            .map(|(_, s, _)| s.max(0.0))
            .sum::<f64>())
        / total;
    out.push_str(&format!(
        "dominant: {}; valence {:+.2} (-1 negative .. +1 positive)\n(lexicon heuristic; sarcasm/negation beyond one word will fool it)",
        scores[0].0, valence
    ));
    ok(out, 0.66, "emotion-lexicon")
}

// ------------------------------------------------------------- rhyme/meter

/// Orthographic rhyme tail: from the last stressed-looking vowel group
/// to the end, with silent-e and common digraphs normalised. This is an
/// approximation of the phonetic rime, not a pronunciation dictionary.
fn rhyme_tail(word: &str) -> String {
    let mut w: String = word
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if w.len() > 2 && w.ends_with('e') && !w.ends_with("le") {
        let b = w.as_bytes();
        let prev_consonant = !matches!(b[b.len() - 2], b'a' | b'e' | b'i' | b'o' | b'u');
        let earlier_vowel = b[..b.len() - 2]
            .iter()
            .any(|c| matches!(c, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'));
        if prev_consonant && earlier_vowel {
            w.pop();
        }
    }
    // normalise digraphs that usually share a sound
    let w = w
        .replace("ight", "ite")
        .replace("ough", "uff")
        .replace("eigh", "ay")
        .replace("aigh", "ay")
        .replace("ph", "f")
        .replace("ck", "k")
        .replace("qu", "kw");
    let bytes = w.as_bytes();
    let is_vowel = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
    // find start of last vowel group that is not word-initial-only
    let mut start = 0;
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        if is_vowel(bytes[i]) {
            start = i;
            while start > 0 && is_vowel(bytes[start - 1]) {
                start -= 1;
            }
            break;
        }
    }
    // canonicalise the vowel group
    let tail = &w[start..];
    let mut vg_end = 0;
    for c in tail.chars() {
        if "aeiouy".contains(c) {
            vg_end += c.len_utf8();
        } else {
            break;
        }
    }
    let (vg, coda) = tail.split_at(vg_end);
    let vg_canon = match vg {
        "ay" | "ey" | "ai" | "ei" | "a" => "A",
        "ie" if coda.is_empty() => "Y",
        "ee" | "ea" | "e" | "ie" | "y" => "E",
        "i" if coda.is_empty() => "Y",
        "i" => "I",
        "ow" if !coda.is_empty() => "OW",
        "o" | "oa" | "ow" | "oe" => "O",
        "oo" | "u" | "ue" | "ew" => "U",
        "ou" => "OW",
        "au" | "aw" => "AW",
        "oi" | "oy" => "OY",
        other => other,
    };
    // final silent-ish consonant normalisation
    let coda = coda
        .replace("mb", "m")
        .replace("gn", "n")
        .replace("kn", "n");
    format!("{}{}", vg_canon, coda)
}

const RHYME_WORDS: &[&str] = &[
    "cat", "hat", "bat", "rat", "mat", "flat", "chat", "dog", "fog", "log", "frog", "day", "way",
    "say", "play", "stay", "gray", "tree", "free", "see", "sea", "bee", "key", "light", "night",
    "bright", "flight", "right", "sight", "moon", "soon", "tune", "june", "spoon", "star", "far",
    "car", "bar", "jar", "heart", "part", "start", "art", "smart", "love", "dove", "above",
    "glove", "time", "rhyme", "climb", "chime", "prime", "fire", "higher", "wire", "desire", "sky",
    "fly", "high", "by", "my", "try", "rain", "pain", "again", "plain", "train", "brain", "snow",
    "glow", "flow", "show", "know", "grow", "wind", "mind", "kind", "find", "behind", "gold",
    "old", "cold", "hold", "told", "bold", "dream", "stream", "team", "seem", "gleam", "song",
    "long", "strong", "wrong", "along", "stone", "alone", "bone", "tone", "known", "green", "seen",
    "queen", "scene", "clean", "blue", "true", "you", "through", "new", "two", "red", "bed",
    "head", "said", "dead", "bread", "run", "sun", "fun", "done", "one", "begun", "book", "look",
    "took", "cook", "shook", "air", "fair", "hair", "care", "there", "where", "shore", "more",
    "door", "floor", "before", "wave", "brave", "cave", "grave", "save", "hill", "still", "will",
    "fill", "chill", "fall", "call", "all", "wall", "small", "tall", "deep", "sleep", "keep",
    "weep", "steep", "wide", "side", "tide", "ride", "hide", "pride", "world", "word", "heard",
    "bird", "third",
];

fn h_rhyme(payload: &str) -> Option<Ans> {
    let words = word_tokens(payload);
    if words.is_empty() || words.len() > 20 {
        return None;
    }
    if words.len() == 1 {
        let target = &words[0];
        let tail = rhyme_tail(target);
        let mut perfect: Vec<&str> = RHYME_WORDS
            .iter()
            .copied()
            .filter(|w| *w != target.as_str() && rhyme_tail(w) == tail)
            .collect();
        perfect.sort_unstable();
        perfect.dedup();
        // slant: same coda, different vowel (or vice versa)
        let coda = |t: &str| {
            t.chars()
                .skip_while(|c| c.is_ascii_uppercase())
                .collect::<String>()
        };
        let slant: Vec<&str> = RHYME_WORDS
            .iter()
            .copied()
            .filter(|w| {
                *w != target.as_str()
                    && rhyme_tail(w) != tail
                    && !coda(&tail).is_empty()
                    && coda(&rhyme_tail(w)) == coda(&tail)
            })
            .take(10)
            .collect();
        return ok(
            format!(
                "rhymes for \"{}\" (rime ~{}):\nperfect: {}\nslant: {}",
                target,
                tail,
                if perfect.is_empty() {
                    "none in built-in list".into()
                } else {
                    perfect.join(", ")
                },
                if slant.is_empty() {
                    "none".into()
                } else {
                    slant.join(", ")
                }
            ),
            0.7,
            "rhyme-tail-heuristic",
        );
    }
    let mut out = Vec::new();
    for pair in words.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let (ta, tb) = (rhyme_tail(a), rhyme_tail(b));
        let kind = if ta == tb {
            "perfect rhyme"
        } else {
            let coda = |t: &str| {
                t.chars()
                    .skip_while(|c| c.is_ascii_uppercase())
                    .collect::<String>()
            };
            let vow = |t: &str| {
                t.chars()
                    .take_while(|c| c.is_ascii_uppercase())
                    .collect::<String>()
            };
            if (!coda(&ta).is_empty() && coda(&ta) == coda(&tb))
                || (vow(&ta) == vow(&tb) && !vow(&ta).is_empty())
            {
                "slant rhyme"
            } else {
                "no rhyme"
            }
        };
        out.push(format!("{} / {}: {} (~{} / ~{})", a, b, kind, ta, tb));
    }
    ok(out.join("\n"), 0.72, "rhyme-tail-heuristic")
}

fn stress_pattern(line: &str) -> (usize, String) {
    let words = word_tokens(line);
    let mut total = 0;
    let mut pat = String::new();
    const UNSTRESSED: &[&str] = &[
        "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "by", "for", "with",
        "is", "are", "was", "were", "it", "its", "as", "from", "that", "this",
    ];
    for w in &words {
        let syl = count_syllables(w);
        total += syl;
        if syl == 1 {
            pat.push(if UNSTRESSED.contains(&w.as_str()) {
                'x'
            } else {
                '/'
            });
        } else {
            // crude: initial stress unless -tion/-ic style ending (penultimate)
            let penult = w.ends_with("tion")
                || w.ends_with("sion")
                || w.ends_with("ic")
                || w.ends_with("ical");
            for i in 0..syl {
                let stressed = if penult { i + 2 == syl } else { i == 0 };
                pat.push(if stressed { '/' } else { 'x' });
            }
        }
        pat.push(' ');
    }
    (total, pat.trim().to_string())
}

fn meter_name(syllables: usize, pattern: &str) -> &'static str {
    let feet = pattern.replace(' ', "");
    let iambic = feet.starts_with("x/") && feet.matches("x/").count() * 2 >= feet.len() - 1;
    let trochaic = feet.starts_with("/x") && feet.matches("/x").count() * 2 >= feet.len() - 1;
    match (syllables, iambic, trochaic) {
        (10, true, _) => "iambic pentameter",
        (8, true, _) => "iambic tetrameter",
        (6, true, _) => "iambic trimeter",
        (12, true, _) => "iambic hexameter (alexandrine-ish)",
        (14, true, _) => "iambic heptameter (fourteeners)",
        (8, _, true) => "trochaic tetrameter",
        (7, _, true) => "trochaic tetrameter catalectic",
        (6, _, true) => "trochaic trimeter",
        (5, _, _) => "pentasyllabic (haiku line 1/3 length)",
        (7, _, _) => "heptasyllabic (haiku line 2 length)",
        _ => "irregular / free verse (by this heuristic)",
    }
}

fn h_meter(payload: &str) -> Option<Ans> {
    let lines: Vec<&str> = payload
        .split(|c| c == '/' || c == '\n' || c == '|')
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() || lines.len() > 50 {
        return None;
    }
    let mut out = Vec::new();
    for line in &lines {
        let (syl, pat) = stress_pattern(line);
        out.push(format!(
            "\"{}\" — {} syllables, stress {}, {}",
            line,
            syl,
            pat,
            meter_name(syl, &pat)
        ));
    }
    // rhyme scheme over line-final words
    if lines.len() >= 2 {
        let tails: Vec<String> = lines
            .iter()
            .filter_map(|l| word_tokens(l).last().map(|w| rhyme_tail(w)))
            .collect();
        let mut scheme = String::new();
        let mut seen: Vec<String> = Vec::new();
        for t in &tails {
            if let Some(idx) = seen.iter().position(|s| s == t) {
                scheme.push((b'A' + idx as u8) as char);
            } else {
                seen.push(t.clone());
                scheme.push((b'A' + (seen.len() - 1) as u8) as char);
            }
        }
        out.push(format!("rhyme scheme (by line-final rime): {}", scheme));
    }
    ok(out.join("\n"), 0.68, "meter-heuristic")
}

// -------------------------------------------------------------- thesaurus
// (word, synonyms, antonyms, hypernym) — small, hand-checked.
const THESAURUS: &[(&str, &str, &str, &str)] = &[
    (
        "happy",
        "glad, joyful, cheerful, delighted, content",
        "sad, unhappy, miserable",
        "emotion",
    ),
    (
        "sad",
        "unhappy, sorrowful, gloomy, downcast",
        "happy, joyful, cheerful",
        "emotion",
    ),
    (
        "big",
        "large, huge, enormous, vast, massive",
        "small, tiny, little",
        "size",
    ),
    (
        "small",
        "little, tiny, miniature, compact",
        "big, large, huge",
        "size",
    ),
    (
        "fast",
        "quick, rapid, swift, speedy",
        "slow, sluggish",
        "speed",
    ),
    (
        "slow",
        "unhurried, sluggish, gradual",
        "fast, quick, rapid",
        "speed",
    ),
    (
        "good",
        "fine, excellent, sound, beneficial",
        "bad, poor, harmful",
        "quality",
    ),
    (
        "bad",
        "poor, awful, harmful, dreadful",
        "good, excellent",
        "quality",
    ),
    (
        "hot",
        "warm, heated, scorching, boiling",
        "cold, cool, freezing",
        "temperature",
    ),
    (
        "cold",
        "cool, chilly, freezing, icy",
        "hot, warm",
        "temperature",
    ),
    (
        "bright",
        "shining, vivid, brilliant, luminous",
        "dark, dim, dull",
        "light",
    ),
    (
        "dark",
        "dim, shadowy, black, gloomy",
        "bright, light",
        "light",
    ),
    (
        "strong",
        "powerful, sturdy, robust, mighty",
        "weak, feeble, fragile",
        "strength",
    ),
    (
        "weak",
        "feeble, frail, fragile, powerless",
        "strong, powerful",
        "strength",
    ),
    (
        "begin",
        "start, commence, initiate, launch",
        "end, finish, conclude",
        "event",
    ),
    (
        "end",
        "finish, conclude, terminate, close",
        "begin, start",
        "event",
    ),
    (
        "buy",
        "purchase, acquire, obtain",
        "sell, vend",
        "transaction",
    ),
    (
        "sell",
        "vend, market, trade",
        "buy, purchase",
        "transaction",
    ),
    ("dog", "canine, hound, puppy", "", "animal"),
    ("cat", "feline, kitten, tomcat", "", "animal"),
    ("car", "automobile, vehicle, sedan", "", "vehicle"),
    (
        "house",
        "home, dwelling, residence, cottage",
        "",
        "building",
    ),
    ("book", "volume, text, novel, tome", "", "publication"),
    ("child", "kid, youngster, minor, youth", "adult", "person"),
    ("adult", "grown-up, mature person", "child", "person"),
    ("man", "male, gentleman, guy", "woman", "person"),
    ("woman", "female, lady", "man", "person"),
    ("king", "monarch, sovereign, ruler", "subject", "ruler"),
    (
        "city",
        "town, metropolis, municipality",
        "village, countryside",
        "settlement",
    ),
    ("river", "stream, waterway, brook", "", "watercourse"),
    ("mountain", "peak, summit, alp", "valley, plain", "landform"),
    ("ocean", "sea, deep, main", "land", "body of water"),
    ("tree", "oak, pine, sapling (examples)", "", "plant"),
    ("flower", "blossom, bloom, petal (part)", "", "plant"),
    (
        "food",
        "nourishment, cuisine, fare, provisions",
        "famine (absence)",
        "substance",
    ),
    ("water", "aqua, H2O", "fire (elemental opposite)", "liquid"),
    (
        "fire",
        "flame, blaze, inferno",
        "water (elemental opposite)",
        "combustion",
    ),
    (
        "love",
        "adore, cherish, affection, devotion",
        "hate, loathe, detest",
        "emotion",
    ),
    (
        "hate",
        "loathe, detest, despise, abhor",
        "love, adore",
        "emotion",
    ),
    (
        "beautiful",
        "lovely, gorgeous, stunning, pretty",
        "ugly, hideous",
        "appearance",
    ),
    (
        "ugly",
        "hideous, unattractive, unsightly",
        "beautiful, lovely",
        "appearance",
    ),
    (
        "smart",
        "intelligent, clever, bright, sharp",
        "stupid, foolish, dull",
        "intellect",
    ),
    (
        "stupid",
        "foolish, idiotic, dull, senseless",
        "smart, intelligent",
        "intellect",
    ),
    (
        "rich",
        "wealthy, affluent, prosperous",
        "poor, destitute",
        "wealth",
    ),
    (
        "poor",
        "destitute, impoverished, needy",
        "rich, wealthy",
        "wealth",
    ),
    (
        "young",
        "youthful, juvenile, adolescent",
        "old, elderly, aged",
        "age",
    ),
    (
        "old",
        "aged, elderly, ancient, antique",
        "young, new",
        "age",
    ),
    (
        "new",
        "novel, fresh, recent, modern",
        "old, ancient, stale",
        "age",
    ),
    (
        "easy",
        "simple, effortless, straightforward",
        "hard, difficult, tough",
        "difficulty",
    ),
    (
        "hard",
        "difficult, tough, challenging; solid, firm",
        "easy, simple; soft",
        "difficulty",
    ),
    (
        "true",
        "correct, accurate, genuine, real",
        "false, untrue, fake",
        "truth value",
    ),
    (
        "false",
        "untrue, incorrect, fake, bogus",
        "true, correct, genuine",
        "truth value",
    ),
    ("quick", "fast, rapid, swift, speedy", "slow", "speed"),
    (
        "angry",
        "furious, irate, annoyed, enraged",
        "calm, pleased",
        "emotion",
    ),
    (
        "calm",
        "peaceful, serene, tranquil, composed",
        "angry, agitated, anxious",
        "state",
    ),
    (
        "brave",
        "courageous, bold, fearless, heroic",
        "cowardly, timid, afraid",
        "trait",
    ),
    (
        "afraid",
        "scared, frightened, fearful, terrified",
        "brave, fearless, confident",
        "emotion",
    ),
    (
        "important",
        "significant, crucial, vital, essential",
        "trivial, insignificant, minor",
        "significance",
    ),
    (
        "difficult",
        "hard, tough, challenging, arduous",
        "easy, simple",
        "difficulty",
    ),
    (
        "simple",
        "easy, plain, straightforward, basic",
        "complex, complicated, difficult",
        "complexity",
    ),
    (
        "complex",
        "complicated, intricate, elaborate",
        "simple, plain",
        "complexity",
    ),
    (
        "answer",
        "reply, response, solution",
        "question, query",
        "utterance",
    ),
    (
        "question",
        "query, inquiry, interrogation",
        "answer, reply",
        "utterance",
    ),
    ("idea", "concept, notion, thought, plan", "", "thought"),
    (
        "road",
        "street, avenue, route, highway, path",
        "",
        "thoroughfare",
    ),
    (
        "friend",
        "companion, ally, pal, buddy",
        "enemy, foe, rival",
        "person",
    ),
    (
        "enemy",
        "foe, adversary, opponent, rival",
        "friend, ally",
        "person",
    ),
    (
        "teacher",
        "instructor, tutor, educator, mentor",
        "student, pupil",
        "person",
    ),
    ("student", "pupil, learner, scholar", "teacher", "person"),
    ("doctor", "physician, medic, surgeon", "patient", "person"),
    (
        "patient",
        "case, sufferer; tolerant, forbearing",
        "doctor; impatient",
        "person",
    ),
];

fn thesaurus_lookup(
    word: &str,
) -> Option<&'static (&'static str, &'static str, &'static str, &'static str)> {
    let w = word.trim().to_ascii_lowercase();
    THESAURUS
        .iter()
        .find(|r| r.0.trim() == w && !r.1.is_empty())
}

fn h_thesaurus(payload: &str, which: u8) -> Option<Ans> {
    let word = word_tokens(payload).into_iter().next()?;
    match thesaurus_lookup(&word) {
        Some((w, syn, ant, hyp)) => {
            let text = match which {
                0 => format!("synonyms of {}: {}", w, syn),
                1 => {
                    if ant.is_empty() {
                        format!("no common antonym recorded for {}", w)
                    } else {
                        format!("antonyms of {}: {}", w, ant)
                    }
                }
                2 => format!("{} is a kind of: {}", w, hyp),
                _ => format!(
                    "{}\nsynonyms: {}\nantonyms: {}\nhypernym (is-a): {}",
                    w,
                    syn,
                    if ant.is_empty() { "none recorded" } else { ant },
                    hyp
                ),
            };
            ok(text, 0.92, "hand-checked-thesaurus")
        }
        None => ok(
            format!(
                "\"{}\" is not in the small built-in thesaurus ({} entries); declining to guess.",
                word,
                THESAURUS.len()
            ),
            0.4,
            "hand-checked-thesaurus",
        ),
    }
}

// ------------------------------------------------------------ translation
// Small hand-checked core dictionaries (EN -> ES/FR/DE). Word-by-word
// with phrase table; grammar/gender/agreement beyond the table is NOT
// modelled and unknown words are marked, never invented.

const PHRASES_ES: &[(&str, &str)] = &[
    ("thank you", "gracias"),
    ("good morning", "buenos días"),
    ("good afternoon", "buenas tardes"),
    ("good night", "buenas noches"),
    ("how are you", "cómo estás"),
    ("please", "por favor"),
    ("excuse me", "perdón"),
    ("see you later", "hasta luego"),
    ("i love you", "te quiero"),
    ("of course", "por supuesto"),
];
const PHRASES_FR: &[(&str, &str)] = &[
    ("thank you", "merci"),
    ("good morning", "bonjour"),
    ("good afternoon", "bon après-midi"),
    ("good night", "bonne nuit"),
    ("how are you", "comment allez-vous"),
    ("please", "s'il vous plaît"),
    ("excuse me", "excusez-moi"),
    ("see you later", "à plus tard"),
    ("i love you", "je t'aime"),
    ("of course", "bien sûr"),
];
const PHRASES_DE: &[(&str, &str)] = &[
    ("thank you", "danke"),
    ("good morning", "guten Morgen"),
    ("good afternoon", "guten Tag"),
    ("good night", "gute Nacht"),
    ("how are you", "wie geht es dir"),
    ("please", "bitte"),
    ("excuse me", "Entschuldigung"),
    ("see you later", "bis später"),
    ("i love you", "ich liebe dich"),
    ("of course", "natürlich"),
];

macro_rules! dict {
    ($name:ident, $(($en:expr, $t:expr)),* $(,)?) => {
        const $name: &[(&str, &str)] = &[$(($en, $t)),*];
    };
}

dict!(
    DICT_ES,
    ("hello", "hola"),
    ("goodbye", "adiós"),
    ("yes", "sí"),
    ("no", "no"),
    ("and", "y"),
    ("or", "o"),
    ("but", "pero"),
    ("the", "el/la"),
    ("a", "un/una"),
    ("is", "es"),
    ("are", "son"),
    ("i", "yo"),
    ("you", "tú"),
    ("he", "él"),
    ("she", "ella"),
    ("we", "nosotros"),
    ("they", "ellos"),
    ("my", "mi"),
    ("your", "tu"),
    ("this", "esto"),
    ("that", "eso"),
    ("what", "qué"),
    ("where", "dónde"),
    ("when", "cuándo"),
    ("why", "por qué"),
    ("how", "cómo"),
    ("who", "quién"),
    ("cat", "gato"),
    ("dog", "perro"),
    ("house", "casa"),
    ("water", "agua"),
    ("food", "comida"),
    ("friend", "amigo"),
    ("love", "amor"),
    ("day", "día"),
    ("night", "noche"),
    ("morning", "mañana"),
    ("today", "hoy"),
    ("tomorrow", "mañana"),
    ("yesterday", "ayer"),
    ("good", "bueno"),
    ("bad", "malo"),
    ("big", "grande"),
    ("small", "pequeño"),
    ("new", "nuevo"),
    ("old", "viejo"),
    ("happy", "feliz"),
    ("sad", "triste"),
    ("red", "rojo"),
    ("blue", "azul"),
    ("green", "verde"),
    ("black", "negro"),
    ("white", "blanco"),
    ("one", "uno"),
    ("two", "dos"),
    ("three", "tres"),
    ("four", "cuatro"),
    ("five", "cinco"),
    ("ten", "diez"),
    ("man", "hombre"),
    ("woman", "mujer"),
    ("child", "niño"),
    ("book", "libro"),
    ("city", "ciudad"),
    ("world", "mundo"),
    ("time", "tiempo"),
    ("year", "año"),
    ("go", "ir"),
    ("come", "venir"),
    ("see", "ver"),
    ("want", "querer"),
    ("need", "necesitar"),
    ("like", "gustar"),
    ("eat", "comer"),
    ("drink", "beber"),
    ("sleep", "dormir"),
    ("work", "trabajar"),
    ("speak", "hablar"),
    ("help", "ayuda"),
    ("name", "nombre"),
    ("family", "familia"),
    ("school", "escuela"),
    ("money", "dinero"),
    ("car", "coche"),
    ("sun", "sol"),
    ("moon", "luna"),
    ("sea", "mar"),
    ("mountain", "montaña"),
    ("river", "río"),
    ("tree", "árbol"),
    ("flower", "flor"),
    ("very", "muy"),
    ("much", "mucho"),
    ("little", "poco"),
    ("more", "más"),
    ("less", "menos"),
    ("now", "ahora"),
    ("here", "aquí"),
    ("there", "allí"),
    ("with", "con"),
    ("without", "sin"),
    ("for", "para"),
    ("from", "desde"),
    ("in", "en"),
    ("on", "sobre"),
    ("of", "de"),
    ("to", "a"),
    ("not", "no"),
    ("always", "siempre"),
    ("never", "nunca"),
    ("beautiful", "hermoso"),
    ("fast", "rápido"),
    ("slow", "lento"),
    ("hot", "caliente"),
    ("cold", "frío"),
    ("welcome", "bienvenido"),
    ("sorry", "lo siento")
);
dict!(
    DICT_FR,
    ("hello", "bonjour"),
    ("goodbye", "au revoir"),
    ("yes", "oui"),
    ("no", "non"),
    ("and", "et"),
    ("or", "ou"),
    ("but", "mais"),
    ("the", "le/la"),
    ("a", "un/une"),
    ("is", "est"),
    ("are", "sont"),
    ("i", "je"),
    ("you", "tu"),
    ("he", "il"),
    ("she", "elle"),
    ("we", "nous"),
    ("they", "ils"),
    ("my", "mon"),
    ("your", "ton"),
    ("this", "ceci"),
    ("that", "cela"),
    ("what", "quoi"),
    ("where", "où"),
    ("when", "quand"),
    ("why", "pourquoi"),
    ("how", "comment"),
    ("who", "qui"),
    ("cat", "chat"),
    ("dog", "chien"),
    ("house", "maison"),
    ("water", "eau"),
    ("food", "nourriture"),
    ("friend", "ami"),
    ("love", "amour"),
    ("day", "jour"),
    ("night", "nuit"),
    ("morning", "matin"),
    ("today", "aujourd'hui"),
    ("tomorrow", "demain"),
    ("yesterday", "hier"),
    ("good", "bon"),
    ("bad", "mauvais"),
    ("big", "grand"),
    ("small", "petit"),
    ("new", "nouveau"),
    ("old", "vieux"),
    ("happy", "heureux"),
    ("sad", "triste"),
    ("red", "rouge"),
    ("blue", "bleu"),
    ("green", "vert"),
    ("black", "noir"),
    ("white", "blanc"),
    ("one", "un"),
    ("two", "deux"),
    ("three", "trois"),
    ("four", "quatre"),
    ("five", "cinq"),
    ("ten", "dix"),
    ("man", "homme"),
    ("woman", "femme"),
    ("child", "enfant"),
    ("book", "livre"),
    ("city", "ville"),
    ("world", "monde"),
    ("time", "temps"),
    ("year", "an"),
    ("go", "aller"),
    ("come", "venir"),
    ("see", "voir"),
    ("want", "vouloir"),
    ("need", "avoir besoin"),
    ("like", "aimer"),
    ("eat", "manger"),
    ("drink", "boire"),
    ("sleep", "dormir"),
    ("work", "travailler"),
    ("speak", "parler"),
    ("help", "aide"),
    ("name", "nom"),
    ("family", "famille"),
    ("school", "école"),
    ("money", "argent"),
    ("car", "voiture"),
    ("sun", "soleil"),
    ("moon", "lune"),
    ("sea", "mer"),
    ("mountain", "montagne"),
    ("river", "rivière"),
    ("tree", "arbre"),
    ("flower", "fleur"),
    ("very", "très"),
    ("much", "beaucoup"),
    ("little", "peu"),
    ("more", "plus"),
    ("less", "moins"),
    ("now", "maintenant"),
    ("here", "ici"),
    ("there", "là"),
    ("with", "avec"),
    ("without", "sans"),
    ("for", "pour"),
    ("from", "de"),
    ("in", "dans"),
    ("on", "sur"),
    ("of", "de"),
    ("to", "à"),
    ("not", "ne...pas"),
    ("always", "toujours"),
    ("never", "jamais"),
    ("beautiful", "beau"),
    ("fast", "rapide"),
    ("slow", "lent"),
    ("hot", "chaud"),
    ("cold", "froid"),
    ("welcome", "bienvenue"),
    ("sorry", "désolé")
);
dict!(
    DICT_DE,
    ("hello", "hallo"),
    ("goodbye", "auf Wiedersehen"),
    ("yes", "ja"),
    ("no", "nein"),
    ("and", "und"),
    ("or", "oder"),
    ("but", "aber"),
    ("the", "der/die/das"),
    ("a", "ein/eine"),
    ("is", "ist"),
    ("are", "sind"),
    ("i", "ich"),
    ("you", "du"),
    ("he", "er"),
    ("she", "sie"),
    ("we", "wir"),
    ("they", "sie"),
    ("my", "mein"),
    ("your", "dein"),
    ("this", "dies"),
    ("that", "das"),
    ("what", "was"),
    ("where", "wo"),
    ("when", "wann"),
    ("why", "warum"),
    ("how", "wie"),
    ("who", "wer"),
    ("cat", "Katze"),
    ("dog", "Hund"),
    ("house", "Haus"),
    ("water", "Wasser"),
    ("food", "Essen"),
    ("friend", "Freund"),
    ("love", "Liebe"),
    ("day", "Tag"),
    ("night", "Nacht"),
    ("morning", "Morgen"),
    ("today", "heute"),
    ("tomorrow", "morgen"),
    ("yesterday", "gestern"),
    ("good", "gut"),
    ("bad", "schlecht"),
    ("big", "groß"),
    ("small", "klein"),
    ("new", "neu"),
    ("old", "alt"),
    ("happy", "glücklich"),
    ("sad", "traurig"),
    ("red", "rot"),
    ("blue", "blau"),
    ("green", "grün"),
    ("black", "schwarz"),
    ("white", "weiß"),
    ("one", "eins"),
    ("two", "zwei"),
    ("three", "drei"),
    ("four", "vier"),
    ("five", "fünf"),
    ("ten", "zehn"),
    ("man", "Mann"),
    ("woman", "Frau"),
    ("child", "Kind"),
    ("book", "Buch"),
    ("city", "Stadt"),
    ("world", "Welt"),
    ("time", "Zeit"),
    ("year", "Jahr"),
    ("go", "gehen"),
    ("come", "kommen"),
    ("see", "sehen"),
    ("want", "wollen"),
    ("need", "brauchen"),
    ("like", "mögen"),
    ("eat", "essen"),
    ("drink", "trinken"),
    ("sleep", "schlafen"),
    ("work", "arbeiten"),
    ("speak", "sprechen"),
    ("help", "Hilfe"),
    ("name", "Name"),
    ("family", "Familie"),
    ("school", "Schule"),
    ("money", "Geld"),
    ("car", "Auto"),
    ("sun", "Sonne"),
    ("moon", "Mond"),
    ("sea", "Meer"),
    ("mountain", "Berg"),
    ("river", "Fluss"),
    ("tree", "Baum"),
    ("flower", "Blume"),
    ("very", "sehr"),
    ("much", "viel"),
    ("little", "wenig"),
    ("more", "mehr"),
    ("less", "weniger"),
    ("now", "jetzt"),
    ("here", "hier"),
    ("there", "dort"),
    ("with", "mit"),
    ("without", "ohne"),
    ("for", "für"),
    ("from", "von"),
    ("in", "in"),
    ("on", "auf"),
    ("of", "von"),
    ("to", "zu"),
    ("not", "nicht"),
    ("always", "immer"),
    ("never", "nie"),
    ("beautiful", "schön"),
    ("fast", "schnell"),
    ("slow", "langsam"),
    ("hot", "heiß"),
    ("cold", "kalt"),
    ("welcome", "willkommen"),
    ("sorry", "Entschuldigung")
);

fn h_translate(payload: &str, lang: u8) -> Option<Ans> {
    let (dict, phrases, name) = match lang {
        0 => (DICT_ES, PHRASES_ES, "Spanish"),
        1 => (DICT_FR, PHRASES_FR, "French"),
        _ => (DICT_DE, PHRASES_DE, "German"),
    };
    let lower = payload.to_ascii_lowercase();
    // whole-phrase hit first
    let trimmed = lower
        .trim()
        .trim_end_matches(|c| matches!(c, '.' | '!' | '?'));
    if let Some((_, t)) = phrases.iter().find(|(p, _)| *p == trimmed) {
        return ok(format!("{} ({})", t, name), 0.95, "dictionary-translation");
    }
    let mut text = format!(" {} ", trimmed);
    for (p, t) in phrases {
        text = text.replace(&format!(" {} ", p), &format!(" \u{1}{}\u{1} ", t));
    }
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() || tokens.len() > 100 {
        return None;
    }
    let mut known = 0usize;
    let mut total = 0usize;
    let mut out: Vec<String> = Vec::new();
    for tok in tokens {
        if tok.starts_with('\u{1}') {
            out.push(tok.trim_matches('\u{1}').to_string());
            known += 1;
            total += 1;
            continue;
        }
        let clean = tok.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';'));
        let punct: String = tok
            .chars()
            .filter(|c| matches!(c, '.' | ',' | '!' | '?'))
            .collect();
        total += 1;
        match dict.iter().find(|(en, _)| *en == clean) {
            Some((_, t)) => {
                known += 1;
                out.push(format!("{}{}", t, punct));
            }
            None => out.push(format!("[?{}]{}", clean, punct)),
        }
    }
    let coverage = known as f64 / total.max(1) as f64;
    ok(
        format!(
            "{} ({}, word-by-word dictionary; {:.0}% known — grammar/gender not modelled)",
            out.join(" "),
            name,
            coverage * 100.0
        ),
        (0.35 + coverage * 0.55) as f32,
        "dictionary-translation",
    )
}

// ------------------------------------------------------------------ cloze

const CLOZE_FACTS: &[(&str, &str)] = &[
    ("capital of france", "Paris"),
    ("capital of spain", "Madrid"),
    ("capital of germany", "Berlin"),
    ("capital of italy", "Rome"),
    ("capital of japan", "Tokyo"),
    ("capital of canada", "Ottawa"),
    ("capital of australia", "Canberra"),
    ("capital of brazil", "Brasília"),
    ("capital of egypt", "Cairo"),
    ("capital of india", "New Delhi"),
    ("capital of china", "Beijing"),
    ("capital of russia", "Moscow"),
    ("capital of england", "London"),
    ("capital of ireland", "Dublin"),
    ("largest planet", "Jupiter"),
    ("closest star", "the Sun"),
    ("chemical symbol for water", "H2O"),
    ("chemical symbol for gold", "Au"),
    ("chemical symbol for iron", "Fe"),
    ("chemical symbol for oxygen", "O"),
    ("boiling point of water", "100°C"),
    ("freezing point of water", "0°C"),
    ("author of hamlet", "Shakespeare"),
    ("painter of the mona lisa", "Leonardo da Vinci"),
    ("first president of the united states", "George Washington"),
    ("largest ocean", "Pacific"),
    ("longest river", "the Nile"),
    ("tallest mountain", "Mount Everest"),
    ("smallest prime", "2"),
    ("speed of light", "299,792 km/s"),
    ("powerhouse of the cell", "mitochondria"),
    ("currency of japan", "yen"),
    ("currency of the united kingdom", "pound sterling"),
    ("language of brazil", "Portuguese"),
    ("language of austria", "German"),
];

const COLLOCATIONS: &[(&str, &str)] = &[
    ("peanut butter and", "jelly"),
    ("salt and", "pepper"),
    ("fish and", "chips"),
    ("bread and", "butter"),
    ("black and", "white"),
    ("up and", "down"),
    ("day and", "night"),
    ("husband and", "wife"),
    ("ladies and", "gentlemen"),
    ("trial and", "error"),
    ("pros and", "cons"),
    ("back and", "forth"),
    ("here and", "there"),
    ("now and", "then"),
    ("safe and", "sound"),
    ("once upon a", "time"),
    ("happily ever", "after"),
    ("in the long", "run"),
    ("as soon as", "possible"),
    ("on the other", "hand"),
    ("in other", "words"),
    ("for example", ""),
    ("hydrogen and", "oxygen"),
    ("supply and", "demand"),
    ("cause and", "effect"),
    ("question and", "answer"),
    ("beginning and", "end"),
    ("rise and", "fall"),
    ("give and", "take"),
    ("win or", "lose"),
];

fn h_cloze(payload: &str) -> Option<Ans> {
    let (passage, options_raw) = match split_pair(payload) {
        Some((p, o)) => (p, Some(o)),
        None => (payload, None),
    };
    if !passage.contains("____") && !passage.contains("[blank]") && !passage.contains("___") {
        return None;
    }
    let lower = passage.to_ascii_lowercase();
    let before_blank = lower
        .split("____")
        .next()
        .unwrap_or("")
        .split("[blank]")
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    // fact / collocation basis
    let mut basis: Option<(String, &'static str)> = None;
    for (key, answer) in CLOZE_FACTS {
        if lower.contains(key) {
            basis = Some((answer.to_string(), "built-in fact table"));
            break;
        }
    }
    if basis.is_none() {
        for (key, answer) in COLLOCATIONS {
            if !answer.is_empty() && before_blank.ends_with(key) {
                basis = Some((answer.to_string(), "collocation table"));
                break;
            }
        }
    }
    // article agreement: "a ____" before vowel-initial option etc. handled
    // via option scoring below; bare "an ____" with no options declines.
    match options_raw {
        Some(opts) => {
            let options: Vec<String> = opts
                .split(',')
                .map(|o| o.trim().to_string())
                .filter(|o| !o.is_empty())
                .collect();
            if options.len() < 2 || options.len() > 10 {
                return None;
            }
            let passage_words = content_words(&lower.replace("____", " "));
            let mut scored: Vec<(f64, String, String)> = Vec::new();
            for opt in &options {
                let ol = opt.to_ascii_lowercase();
                let mut score = 0.0;
                let mut why = String::new();
                if let Some((answer, src)) = &basis {
                    if answer.eq_ignore_ascii_case(opt)
                        || ol.contains(&answer.to_ascii_lowercase())
                        || answer.to_ascii_lowercase().contains(&ol)
                    {
                        score += 10.0;
                        why = src.to_string();
                    }
                }
                // option words already in passage (topic fit), excluding
                // the option merely repeating the blank's neighbours
                for w in content_words(&ol) {
                    if passage_words.contains(&w) {
                        score += 1.0;
                    }
                }
                // article agreement
                if before_blank.ends_with(" an") || before_blank == "an" {
                    if ol.chars().next().map_or(false, |c| "aeiou".contains(c)) {
                        score += 3.0;
                        why = "a/an agreement".into();
                    } else {
                        score -= 3.0;
                    }
                } else if before_blank.ends_with(" a") || before_blank == "a" {
                    if ol.chars().next().map_or(false, |c| "aeiou".contains(c)) {
                        score -= 3.0;
                    } else {
                        score += 3.0;
                        why = "a/an agreement".into();
                    }
                }
                scored.push((score, opt.clone(), why));
            }
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            if scored[0].0 <= 0.0 || (scored.len() > 1 && (scored[0].0 - scored[1].0).abs() < 0.5) {
                return ok(
                    format!(
                        "Cannot determine the blank from the built-in tables; options {} are not distinguished by fact/collocation/agreement. Declining rather than guessing.",
                        options.join(", ")
                    ),
                    0.3,
                    "cloze-qa",
                );
            }
            let filled = passage.replacen("____", &scored[0].1, 1);
            ok(
                format!(
                    "{}\nanswer: {} ({})",
                    filled,
                    scored[0].1,
                    if scored[0].2.is_empty() { "topic-word fit".into() } else { scored[0].2.clone() }
                ),
                if scored[0].0 >= 10.0 { 0.9 } else { 0.62 },
                "cloze-qa",
            )
        }
        None => match basis {
            Some((answer, src)) => ok(
                format!(
                    "{}\nanswer: {} ({})",
                    passage.replacen("____", &answer, 1),
                    answer,
                    src
                ),
                0.88,
                "cloze-qa",
            ),
            None => ok(
                "No fact/collocation basis for this blank in the built-in tables; supply options after ||| or rephrase. Declining rather than guessing.".into(),
                0.3,
                "cloze-qa",
            ),
        },
    }
}

// ------------------------------------------------------------ code metrics

/// Strip string/char literals and comments so keyword counting is not
/// fooled by them. Handles //, /* */, #, "...", '...' (roughly, across
/// C-like, Rust, Python, JS).
fn strip_code_noise(code: &str) -> String {
    let chars: Vec<char> = code.chars().collect();
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && next == Some('*') {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(chars.len());
        } else if c == '#' && (i == 0 || chars[i - 1] == '\n' || chars[i - 1].is_whitespace()) {
            // Python/shell comment (but not Rust attributes #[..] / C #include)
            if next == Some('[')
                || code[i..].starts_with("#include")
                || code[i..].starts_with("#define")
            {
                out.push(c);
                i += 1;
            } else {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
        } else if c == '"' || c == '\'' || c == '`' {
            let quote = c;
            out.push_str(if quote == '\'' { "'x'" } else { "\"s\"" });
            i += 1;
            while i < chars.len() && chars[i] != quote {
                if chars[i] == '\\' {
                    i += 1;
                }
                if i < chars.len() && chars[i] == '\n' && quote != '`' {
                    break;
                }
                i += 1;
            }
            i = (i + 1).min(chars.len());
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

fn code_tokens(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in code.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if !c.is_whitespace() {
                out.push(c.to_string());
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn cyclomatic_complexity(code: &str) -> (usize, Vec<(String, usize)>) {
    let clean = strip_code_noise(code);
    let tokens = code_tokens(&clean);
    const KEYWORDS: &[&str] = &[
        "if", "elif", "for", "while", "case", "catch", "when", "guard",
    ];
    let mut counts: Vec<(String, usize)> = Vec::new();
    let bump = |name: &str, counts: &mut Vec<(String, usize)>| {
        if let Some(e) = counts.iter_mut().find(|(n, _)| n == name) {
            e.1 += 1;
        } else {
            counts.push((name.to_string(), 1));
        }
    };
    let mut i = 0;
    while i < tokens.len() {
        let t = &tokens[i];
        if KEYWORDS.contains(&t.as_str()) {
            // `else if` counts once (the if); plain `else` does not count
            bump(t, &mut counts);
        } else if t == "&" && tokens.get(i + 1).map(|s| s.as_str()) == Some("&") {
            bump("&&", &mut counts);
            i += 1;
        } else if t == "|" && tokens.get(i + 1).map(|s| s.as_str()) == Some("|") {
            bump("||", &mut counts);
            i += 1;
        } else if t == "?" {
            // ternary / Rust `?` also adds a path; count it, labelled
            bump("? (ternary/try)", &mut counts);
        }
        i += 1;
    }
    // Python boolean operators
    for t in &tokens {
        if t == "and" || t == "or" {
            bump(t, &mut counts);
        }
    }
    let total = 1 + counts.iter().map(|(_, n)| n).sum::<usize>();
    (total, counts)
}

fn h_cyclomatic(payload: &str) -> Option<Ans> {
    if payload.trim().is_empty() {
        return None;
    }
    let (total, counts) = cyclomatic_complexity(payload);
    let rating = match total {
        1..=10 => "simple, low risk",
        11..=20 => "moderate complexity",
        21..=50 => "complex, consider splitting",
        _ => "very complex, high risk — split it",
    };
    let detail: Vec<String> = counts.iter().map(|(n, c)| format!("{}×{}", n, c)).collect();
    ok(
        format!(
            "cyclomatic complexity: {} ({})\ndecision points: {}\n(1 + decision points; strings/comments excluded)",
            total,
            rating,
            if detail.is_empty() { "none".into() } else { detail.join(", ") }
        ),
        0.9,
        "cyclomatic-complexity",
    )
}

fn normalized_clone_tokens(code: &str) -> Vec<String> {
    let clean = strip_code_noise(code);
    const KEYWORDS: &[&str] = &[
        "fn", "let", "mut", "if", "else", "for", "while", "return", "match", "struct", "enum",
        "impl", "pub", "def", "class", "function", "var", "const", "int", "void", "public",
        "private", "static", "new", "try", "catch", "throw", "break", "continue", "in", "of",
        "import", "from", "async", "await", "true", "false", "null", "None", "self", "this",
    ];
    code_tokens(&clean)
        .into_iter()
        .map(|t| {
            if KEYWORDS.contains(&t.as_str()) {
                t
            } else if t.chars().all(|c| c.is_ascii_digit() || c == '.')
                && t.chars().any(|c| c.is_ascii_digit())
            {
                "NUM".to_string()
            } else if t
                .chars()
                .next()
                .map_or(false, |c| c.is_alphabetic() || c == '_')
            {
                "ID".to_string()
            } else {
                t
            }
        })
        .collect()
}

fn h_clone_hash(payload: &str) -> Option<Ans> {
    if let Some((a, b)) = split_pair(payload) {
        let ta = normalized_clone_tokens(a);
        let tb = normalized_clone_tokens(b);
        if ta.is_empty() || tb.is_empty() {
            return None;
        }
        let shingles = |t: &[String]| -> Vec<u64> {
            if t.len() < 5 {
                return vec![fnv1a(t.join(" ").as_bytes())];
            }
            t.windows(5)
                .map(|w| fnv1a(w.join(" ").as_bytes()))
                .collect()
        };
        let (sa, sb) = (shingles(&ta), shingles(&tb));
        let inter = sa.iter().filter(|s| sb.contains(s)).count();
        let union = sa.len() + sb.len() - inter;
        let jaccard = inter as f64 / union.max(1) as f64;
        let verdict = if jaccard > 0.9 {
            "near-identical clone (Type-1/2)"
        } else if jaccard > 0.6 {
            "likely clone with edits (Type-3)"
        } else if jaccard > 0.3 {
            "some structural similarity"
        } else {
            "not clones by token shingles"
        };
        return ok(
            format!(
                "clone similarity (5-token shingle Jaccard, identifiers/numbers normalised): {:.2} — {}\nhash A: {:016x}\nhash B: {:016x}",
                jaccard,
                verdict,
                fnv1a(ta.join(" ").as_bytes()),
                fnv1a(tb.join(" ").as_bytes())
            ),
            0.88,
            "clone-hash",
        );
    }
    let tokens = normalized_clone_tokens(payload);
    if tokens.is_empty() {
        return None;
    }
    ok(
        format!(
            "normalised clone hash: {:016x} ({} normalised tokens; identifiers→ID, numbers→NUM, strings/comments stripped)",
            fnv1a(tokens.join(" ").as_bytes()),
            tokens.len()
        ),
        0.9,
        "clone-hash",
    )
}

fn h_dead_code(payload: &str) -> Option<Ans> {
    let clean = strip_code_noise(payload);
    let lines: Vec<&str> = clean.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let mut findings: Vec<String> = Vec::new();
    // unreachable after unconditional exit at same-or-deeper indent
    let indent = |l: &str| l.len() - l.trim_start().len();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        let exits = t.starts_with("return")
            || t == "break"
            || t.starts_with("break;")
            || t.starts_with("break ")
            || t == "continue"
            || t.starts_with("continue;")
            || t.starts_with("throw ")
            || t.starts_with("raise ")
            || t.starts_with("panic!(")
            || t.starts_with("todo!(")
            || t.starts_with("process.exit")
            || t.starts_with("os.Exit");
        if exits && !t.contains("if") {
            let ind = indent(line);
            for (j, later) in lines.iter().enumerate().skip(i + 1) {
                let lt = later.trim();
                if lt.is_empty() || lt == "}" || lt == ")" || lt == "else" || lt.starts_with("else")
                {
                    if lt == "}" && indent(later) < ind {
                        break;
                    }
                    continue;
                }
                if indent(later) >= ind && !lt.starts_with('}') {
                    findings.push(format!(
                        "line {}: possibly unreachable (after `{}` on line {}): {}",
                        j + 1,
                        t.chars().take(40).collect::<String>(),
                        i + 1,
                        lt.chars().take(60).collect::<String>()
                    ));
                }
                break;
            }
        }
    }
    // unused locals: let/var/const NAME = ... never mentioned again;
    // unused functions: fn/def NAME never called elsewhere.
    let whole = clean.clone();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        let decl = ["let ", "let mut ", "var ", "const ", "val "]
            .iter()
            .find_map(|p| t.strip_prefix(p));
        if let Some(rest) = decl {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if name.len() > 1 && !name.starts_with('_') {
                let uses = whole.matches(&name).count();
                if uses <= 1 {
                    findings.push(format!(
                        "line {}: `{}` is assigned but never used in this snippet",
                        i + 1,
                        name
                    ));
                }
            }
        }
        let fdecl = ["fn ", "def ", "function "]
            .iter()
            .find_map(|p| t.strip_prefix(p))
            .or_else(|| t.strip_prefix("pub fn "));
        if let Some(rest) = fdecl {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if name.len() > 1 && name != "main" {
                let uses = whole.matches(&name).count();
                if uses <= 1 {
                    findings.push(format!(
                        "line {}: function `{}` is defined but never called in this snippet (may be an entry point / exported)",
                        i + 1,
                        name
                    ));
                }
            }
        }
    }
    // constant-condition branches
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim().replace(' ', "");
        if t.contains("if(false)") || t.contains("ifFalse:") || t.starts_with("ifFalse") {
            findings.push(format!("line {}: branch guarded by constant false", i + 1));
        }
        if t.contains("while(false)") {
            findings.push(format!("line {}: loop guarded by constant false", i + 1));
        }
    }
    if findings.is_empty() {
        return ok(
            "No dead code detected by these heuristics (unreachable-after-exit, unused locals/functions, constant-false branches).".into(),
            0.7,
            "dead-code-heuristic",
        );
    }
    ok(findings.join("\n"), 0.74, "dead-code-heuristic")
}

fn h_big_o(payload: &str) -> Option<Ans> {
    let clean = strip_code_noise(payload);
    if clean.trim().is_empty() {
        return None;
    }
    // loop nesting via brace depth / indentation tracking
    let mut max_nesting = 0usize;
    let mut loop_depth_stack: Vec<i32> = Vec::new(); // brace depth at loop entry
    let mut brace_depth: i32 = 0;
    let mut indent_stack: Vec<usize> = Vec::new();
    let mut has_sort = false;
    let mut has_binary_search = false;
    let mut recursive_calls = 0usize;
    let mut fn_name: Option<String> = None;
    let mut halving = false;
    for line in clean.lines() {
        let t = line.trim();
        if t.contains(".sort")
            || t.contains("sorted(")
            || t.contains("sort_by")
            || t.contains("Arrays.sort")
            || t.contains("qsort")
        {
            has_sort = true;
        }
        if t.contains("binary_search") || t.contains("bisect") {
            has_binary_search = true;
        }
        if t.contains("/= 2")
            || t.contains("/ 2")
            || t.contains(">> 1")
            || t.contains("mid") && t.contains('/')
        {
            halving = true;
        }
        if let Some(rest) = ["fn ", "def ", "function "]
            .iter()
            .find_map(|p| t.strip_prefix(p))
            .or_else(|| t.strip_prefix("pub fn "))
        {
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                fn_name = Some(name);
            }
        } else if let Some(name) = &fn_name {
            if t.contains(&format!("{}(", name)) {
                recursive_calls += t.matches(&format!("{}(", name)).count();
            }
        }
        let is_loop = t.starts_with("for ")
            || t.starts_with("for(")
            || t.starts_with("while ")
            || t.starts_with("while(")
            || t.contains(" for ") && t.contains(" in ")
            || t.starts_with("loop ")
            || t == "loop {";
        let ind = line.len() - line.trim_start().len();
        // pop indent-based loops that ended
        while let Some(&top) = indent_stack.last() {
            if ind <= top && !t.is_empty() {
                indent_stack.pop();
            } else {
                break;
            }
        }
        if is_loop {
            indent_stack.push(ind);
            loop_depth_stack.push(brace_depth);
            max_nesting = max_nesting.max(indent_stack.len());
        }
        brace_depth += t.matches('{').count() as i32 - t.matches('}').count() as i32;
    }
    let _ = loop_depth_stack;
    // Brace-scope loop nesting (handles several loops on one line,
    // which indentation tracking cannot see).
    {
        let mut stack: Vec<bool> = Vec::new(); // per brace: is it a loop body?
        let mut pending_loops = 0usize;
        let mut paren_depth = 0i32;
        for tok in code_tokens(&clean) {
            match tok.as_str() {
                "for" | "while" | "loop" => pending_loops += 1,
                "(" => paren_depth += 1,
                ")" => paren_depth -= 1,
                "{" => {
                    stack.push(pending_loops > 0);
                    pending_loops = pending_loops.saturating_sub(1);
                    let depth = stack.iter().filter(|b| **b).count() + pending_loops;
                    max_nesting = max_nesting.max(depth);
                }
                "}" => {
                    stack.pop();
                }
                ";" if paren_depth <= 0 => {
                    // a braceless loop statement ended
                    pending_loops = 0;
                }
                _ => {}
            }
        }
    }
    let mut notes: Vec<String> = Vec::new();
    let estimate = if recursive_calls >= 2 && !halving {
        notes.push(format!(
            "{} recursive call sites without visible halving — branching recursion (e.g. naive Fibonacci shape)",
            recursive_calls
        ));
        "O(2^n) worst case (branching recursion)"
    } else if max_nesting >= 3 {
        notes.push(format!("{} nested loops", max_nesting));
        "O(n^3) or worse (triple-nested loops)"
    } else if max_nesting == 2 {
        notes.push("doubly nested loops".into());
        if has_sort {
            "O(n^2) (nested loops dominate the sort)"
        } else {
            "O(n^2)"
        }
    } else if max_nesting == 1 && has_sort {
        notes.push("one loop plus a sort".into());
        "O(n log n)"
    } else if max_nesting == 1 {
        notes.push("single loop over the input".into());
        "O(n)"
    } else if has_sort {
        notes.push("sort with no explicit loops".into());
        "O(n log n)"
    } else if has_binary_search || (recursive_calls == 1 && halving) {
        notes.push("halving / binary search pattern".into());
        "O(log n)"
    } else if recursive_calls == 1 {
        notes.push("single self-recursive call, no halving seen".into());
        "O(n) (linear recursion)"
    } else {
        notes.push("no loops, sort, or recursion detected".into());
        "O(1) with respect to input size (as far as this snippet shows)"
    };
    if has_sort && max_nesting == 0 {
        // already covered
    }
    ok(
        format!(
            "estimated time complexity: {}\n{}\n(loop-nesting/recursion heuristic; hidden library costs and input-size definitions can change this)",
            estimate,
            notes
                .iter()
                .map(|n| format!("- {}", n))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        0.72,
        "big-o-loop-estimator",
    )
}

// ------------------------------------------------------------- API diff

fn parse_signatures(text: &str) -> Vec<(String, String)> {
    // (name, normalised signature) per non-empty line
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim().trim_end_matches(|c| c == ';' || c == '{');
        if t.is_empty() || t.starts_with("//") || t.starts_with('#') {
            continue;
        }
        let name = t
            .split(|c: char| c == '(' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .last()
            .unwrap_or("")
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '_')
            .to_string();
        // prefer identifier immediately before '('
        let name = if let Some(pos) = t.find('(') {
            let before = &t[..pos];
            before
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|s| !s.is_empty())
                .last()
                .unwrap_or(&name)
                .to_string()
        } else {
            name
        };
        if !name.is_empty() {
            let norm = t.split_whitespace().collect::<Vec<_>>().join(" ");
            out.push((name, norm));
        }
    }
    out
}

fn h_api_diff(payload: &str) -> Option<Ans> {
    let (old, new) = split_pair(payload)?;
    let old_sigs = parse_signatures(old);
    let new_sigs = parse_signatures(new);
    if old_sigs.is_empty() && new_sigs.is_empty() {
        return None;
    }
    let old_map: HashMap<&str, &str> = old_sigs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let new_map: HashMap<&str, &str> = new_sigs
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut changed = Vec::new();
    for (name, sig) in &new_sigs {
        match old_map.get(name.as_str()) {
            None => added.push(sig.clone()),
            Some(old_sig) if *old_sig != sig.as_str() => {
                changed.push(format!("{}  ->  {}", old_sig, sig))
            }
            _ => {}
        }
    }
    for (name, sig) in &old_sigs {
        if !new_map.contains_key(name.as_str()) {
            removed.push(sig.clone());
        }
    }
    let breaking = !removed.is_empty() || !changed.is_empty();
    let bump = if breaking {
        "MAJOR (breaking)"
    } else if !added.is_empty() {
        "MINOR (additive)"
    } else {
        "PATCH / none"
    };
    let section = |title: &str, items: &[String]| -> String {
        if items.is_empty() {
            format!("{}: none\n", title)
        } else {
            format!(
                "{} ({}):\n{}\n",
                title,
                items.len(),
                items
                    .iter()
                    .map(|i| format!("  {}", i))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        }
    };
    ok(
        format!(
            "{}{}{}suggested semver bump: {}",
            section("added", &added),
            section("removed", &removed),
            section("changed signatures", &changed),
            bump
        ),
        0.9,
        "api-diff",
    )
}

// ---------------------------------------------------------------- semver

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
    pub prerelease: Vec<String>,
}

pub fn parse_semver(s: &str) -> Option<SemVer> {
    let s = s.trim().trim_start_matches('v');
    let (core_pre, _build) = match s.split_once('+') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    let (core, pre) = match core_pre.split_once('-') {
        Some((a, b)) => (a, Some(b)),
        None => (core_pre, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3 {
        return None;
    }
    let mut nums = [0u64; 3];
    for (i, p) in parts.iter().enumerate() {
        if p.is_empty() || !p.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        if p.len() > 1 && p.starts_with('0') {
            return None; // leading zeros invalid in semver core
        }
        nums[i] = p.parse().ok()?;
    }
    let prerelease = match pre {
        Some(p) => {
            if p.is_empty()
                || p.split('.').any(|id| {
                    id.is_empty() || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
                })
            {
                return None;
            }
            p.split('.').map(|x| x.to_string()).collect()
        }
        None => Vec::new(),
    };
    Some(SemVer {
        major: nums[0],
        minor: nums[1],
        patch: nums[2],
        prerelease,
    })
}

pub fn semver_cmp(a: &SemVer, b: &SemVer) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    match (a.major, a.minor, a.patch).cmp(&(b.major, b.minor, b.patch)) {
        Equal => {}
        other => return other,
    }
    // release > prerelease
    match (a.prerelease.is_empty(), b.prerelease.is_empty()) {
        (true, true) => Equal,
        (true, false) => Greater,
        (false, true) => Less,
        (false, false) => {
            for i in 0..a.prerelease.len().max(b.prerelease.len()) {
                match (a.prerelease.get(i), b.prerelease.get(i)) {
                    (None, Some(_)) => return Less,
                    (Some(_), None) => return Greater,
                    (Some(x), Some(y)) => {
                        let ord = match (x.parse::<u64>(), y.parse::<u64>()) {
                            (Ok(nx), Ok(ny)) => nx.cmp(&ny),
                            (Ok(_), Err(_)) => Less, // numeric < alphanumeric
                            (Err(_), Ok(_)) => Greater,
                            _ => x.cmp(y),
                        };
                        if ord != Equal {
                            return ord;
                        }
                    }
                    (None, None) => break,
                }
            }
            Equal
        }
    }
}

fn h_semver(payload: &str) -> Option<Ans> {
    let cleaned = payload.replace("->", " ").replace(',', " ");
    let parts: Vec<&str> = cleaned.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 2 {
        return None;
    }
    let a = parse_semver(parts[0])?;
    if parts.len() == 1 {
        return ok(
            format!(
                "{} is valid semver (major {}, minor {}, patch {}{})",
                parts[0],
                a.major,
                a.minor,
                a.patch,
                if a.prerelease.is_empty() {
                    String::new()
                } else {
                    format!(", prerelease {}", a.prerelease.join("."))
                }
            ),
            0.97,
            "semver",
        );
    }
    let b = parse_semver(parts[1])?;
    use std::cmp::Ordering::*;
    let rel = match semver_cmp(&a, &b) {
        Less => format!("{} < {}", parts[0], parts[1]),
        Greater => format!("{} > {}", parts[0], parts[1]),
        Equal => format!("{} == {} (precedence)", parts[0], parts[1]),
    };
    let bump = if a.major != b.major {
        "major"
    } else if a.minor != b.minor {
        "minor"
    } else if a.patch != b.patch {
        "patch"
    } else if a.prerelease != b.prerelease {
        "prerelease only"
    } else {
        "none"
    };
    ok(format!("{}\nbump kind: {}", rel, bump), 0.97, "semver")
}

// ------------------------------------------------------- license / secrets

fn h_license_scan(payload: &str) -> Option<Ans> {
    let lower = payload.to_ascii_lowercase();
    // (needle, name, class)
    const LICENSES: &[(&str, &str, &str)] = &[
        (
            "gnu affero general public license",
            "AGPL",
            "strong copyleft (network use triggers source offer)",
        ),
        (
            "gnu lesser general public license",
            "LGPL",
            "weak copyleft (library linking usually OK)",
        ),
        (
            "gnu general public license",
            "GPL",
            "strong copyleft (derivatives must be GPL)",
        ),
        ("mozilla public license", "MPL-2.0", "file-level copyleft"),
        ("eclipse public license", "EPL", "weak copyleft"),
        ("apache license", "Apache-2.0", "permissive + patent grant"),
        ("mit license", "MIT", "permissive"),
        (
            "permission is hereby granted, free of charge",
            "MIT-style",
            "permissive",
        ),
        (
            "redistribution and use in source and binary forms",
            "BSD",
            "permissive",
        ),
        ("isc license", "ISC", "permissive"),
        ("the unlicense", "Unlicense", "public-domain dedication"),
        ("cc0", "CC0", "public-domain dedication"),
        (
            "creative commons attribution-noncommercial",
            "CC BY-NC",
            "non-commercial only",
        ),
        (
            "creative commons attribution-sharealike",
            "CC BY-SA",
            "share-alike",
        ),
        (
            "creative commons attribution",
            "CC BY",
            "attribution required",
        ),
        ("boost software license", "BSL-1.0", "permissive"),
        ("zlib license", "zlib", "permissive"),
        ("spdx-license-identifier: mit", "MIT (SPDX)", "permissive"),
        (
            "spdx-license-identifier: apache-2.0",
            "Apache-2.0 (SPDX)",
            "permissive + patent grant",
        ),
        (
            "spdx-license-identifier: gpl",
            "GPL (SPDX)",
            "strong copyleft",
        ),
        (
            "spdx-license-identifier: lgpl",
            "LGPL (SPDX)",
            "weak copyleft",
        ),
        ("spdx-license-identifier: bsd", "BSD (SPDX)", "permissive"),
        (
            "spdx-license-identifier: mpl",
            "MPL (SPDX)",
            "file-level copyleft",
        ),
        (
            "all rights reserved",
            "(proprietary marker)",
            "no licence granted by this text alone",
        ),
    ];
    let mut found: Vec<String> = Vec::new();
    for (needle, name, class) in LICENSES {
        if lower.contains(needle) && !found.iter().any(|f| f.starts_with(name)) {
            found.push(format!("{} — {}", name, class));
        }
    }
    if found.is_empty() {
        return ok(
            "No known licence text recognised. Absence of a licence normally means all rights reserved, not free to use.".into(),
            0.7,
            "license-scan",
        );
    }
    ok(
        format!(
            "detected:\n{}\n(text-pattern scan, not legal advice; check the full licence file)",
            found
                .iter()
                .map(|f| format!("- {}", f))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        0.85,
        "license-scan",
    )
}

fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 128];
    let mut total = 0usize;
    for b in s.bytes() {
        if (b as usize) < 128 {
            counts[b as usize] += 1;
            total += 1;
        }
    }
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / total as f64;
            -p * p.log2()
        })
        .sum()
}

fn mask_secret(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= 8 {
        return "********".to_string();
    }
    format!(
        "{}…{} ({} chars, redacted)",
        chars[..4].iter().collect::<String>(),
        chars[chars.len() - 2..].iter().collect::<String>(),
        chars.len()
    )
}

fn h_secret_scan(payload: &str) -> Option<Ans> {
    let mut findings: Vec<String> = Vec::new();
    for (i, line) in payload.lines().enumerate() {
        let lineno = i + 1;
        let lower = line.to_ascii_lowercase();
        if line.contains("-----BEGIN") && line.contains("PRIVATE KEY-----") {
            findings.push(format!("line {}: private key block header", lineno));
        }
        for tok in line.split(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '"' | '\'' | ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}'
                )
        }) {
            let tok = tok.trim();
            if tok.len() < 8 {
                continue;
            }
            let kind = if tok.starts_with("AKIA")
                && tok.len() == 20
                && tok
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
            {
                Some("AWS access key id")
            } else if tok.starts_with("ghp_")
                || tok.starts_with("gho_")
                || tok.starts_with("github_pat_")
            {
                Some("GitHub token")
            } else if tok.starts_with("sk-") && tok.len() >= 20 {
                Some("API secret key (sk-…) ")
            } else if tok.starts_with("xoxb-") || tok.starts_with("xoxp-") {
                Some("Slack token")
            } else if tok.starts_with("AIza") && tok.len() >= 30 {
                Some("Google API key")
            } else if tok.matches('.').count() == 2 && tok.starts_with("eyJ") && tok.len() > 30 {
                Some("JWT")
            } else {
                None
            };
            if let Some(kind) = kind {
                findings.push(format!(
                    "line {}: {} {}",
                    lineno,
                    kind.trim(),
                    mask_secret(tok)
                ));
            }
        }
        // generic assignments: password = "...", api_key: ...
        for key in [
            "password", "passwd", "api_key", "apikey", "secret", "token", "auth",
        ] {
            if let Some(pos) = lower.find(key) {
                let rest = &line[pos + key.len()..];
                let rest = rest.trim_start();
                if rest.starts_with('=') || rest.starts_with(':') {
                    let value = rest[1..]
                        .trim()
                        .trim_matches(|c| matches!(c, '"' | '\'' | ',' | ';'))
                        .split_whitespace()
                        .next()
                        .unwrap_or("");
                    let placeholder = value.is_empty()
                        || matches!(
                            value.to_ascii_lowercase().as_str(),
                            "null"
                                | "none"
                                | "true"
                                | "false"
                                | "changeme"
                                | "example"
                                | "your-key-here"
                                | "xxx"
                                | "***"
                                | "redacted"
                        )
                        || value.starts_with("${")
                        || value.starts_with("env")
                        || value.contains("process.env")
                        || value.contains("os.environ");
                    if !placeholder && value.len() >= 6 {
                        findings.push(format!(
                            "line {}: hardcoded {} assignment {}",
                            lineno,
                            key,
                            mask_secret(value)
                        ));
                    }
                }
            }
        }
        if lower.contains("bearer ") {
            let after = &line[lower.find("bearer ").unwrap() + 7..];
            let tok = after.split_whitespace().next().unwrap_or("");
            if tok.len() >= 16 {
                findings.push(format!(
                    "line {}: bearer token {}",
                    lineno,
                    mask_secret(tok.trim_matches(|c| matches!(c, '"' | '\'' | ',')))
                ));
            }
        }
        // high-entropy long token (only when it looks key-like)
        for tok in line.split(|c: char| {
            !(c.is_ascii_alphanumeric() || c == '+' || c == '/' || c == '=' || c == '_' || c == '-')
        }) {
            if tok.len() >= 32
                && tok.chars().any(|c| c.is_ascii_digit())
                && tok.chars().any(|c| c.is_ascii_alphabetic())
                && shannon_entropy(tok) > 4.5
                && !tok.starts_with("http")
            {
                findings.push(format!(
                    "line {}: high-entropy token (entropy {:.1} bits/char) {}",
                    lineno,
                    shannon_entropy(tok),
                    mask_secret(tok)
                ));
                break;
            }
        }
    }
    findings.sort();
    findings.dedup();
    if findings.is_empty() {
        return ok(
            "No secrets detected by pattern/entropy scan (not a guarantee — rotate anything ever committed).".into(),
            0.72,
            "secret-scan",
        );
    }
    ok(
        format!(
            "{} possible secret(s) — values redacted in this report:\n{}",
            findings.len(),
            findings.join("\n")
        ),
        0.85,
        "secret-scan",
    )
}

// ------------------------------------------------------------------- SQL

fn h_sql(payload: &str) -> Option<Ans> {
    let sql = payload.trim().trim_end_matches(';');
    if sql.is_empty() {
        return None;
    }
    let upper = sql.to_ascii_uppercase();
    let first = upper.split_whitespace().next().unwrap_or("");
    let clause = |kw: &str| -> Option<String> {
        // find " KW " at word boundary, return text up to next clause kw
        const KWS: &[&str] = &[
            "SELECT",
            "FROM",
            "WHERE",
            "GROUP BY",
            "HAVING",
            "ORDER BY",
            "LIMIT",
            "OFFSET",
            "JOIN",
            "LEFT JOIN",
            "RIGHT JOIN",
            "INNER JOIN",
            "OUTER JOIN",
            "UNION",
            "VALUES",
            "SET",
            "INTO",
            "ON CONFLICT",
            "RETURNING",
        ];
        let hay = format!(" {} ", upper);
        let needle = format!(" {} ", kw);
        let pos = hay.find(&needle)?;
        let start = pos + needle.len() - 1;
        let mut end = hay.len();
        for other in KWS {
            if *other == kw {
                continue;
            }
            let n2 = format!(" {} ", other);
            if let Some(p) = hay[start..].find(&n2) {
                end = end.min(start + p);
            }
        }
        Some(
            sql[(start - 1).min(sql.len())..(end - 1).min(sql.len())]
                .trim()
                .to_string(),
        )
    };
    let mut out: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    match first {
        "SELECT" | "WITH" => {
            if let Some(cols) = clause("SELECT") {
                if cols.trim() == "*" {
                    out.push("Read all columns (*)".into());
                    warnings
                        .push("SELECT * fetches every column; name the columns you need".into());
                } else {
                    out.push(format!("Read columns: {}", cols));
                }
            }
            if upper.contains("DISTINCT") {
                out.push("…deduplicating rows (DISTINCT)".into());
            }
            if let Some(t) = clause("FROM") {
                out.push(format!("…from table(s): {}", t));
            }
            for join_kw in ["LEFT JOIN", "RIGHT JOIN", "INNER JOIN", "JOIN"] {
                if upper.contains(join_kw) {
                    out.push(format!(
                        "…with a {} (rows combined on a matching condition)",
                        join_kw.to_lowercase()
                    ));
                    break;
                }
            }
            if let Some(w) = clause("WHERE") {
                out.push(format!("…keeping only rows where {}", w));
            } else {
                warnings.push("no WHERE clause: this scans/returns the whole table".into());
            }
            if let Some(g) = clause("GROUP BY") {
                out.push(format!("…grouping rows by {}", g));
            }
            if let Some(h) = clause("HAVING") {
                out.push(format!("…keeping groups where {}", h));
            }
            if let Some(o) = clause("ORDER BY") {
                out.push(format!("…sorted by {}", o));
            }
            if let Some(l) = clause("LIMIT") {
                out.push(format!("…returning at most {} row(s)", l));
            }
            if upper.contains("UNION") {
                out.push("…combined with another result set (UNION)".into());
            }
            for agg in ["COUNT(", "SUM(", "AVG(", "MAX(", "MIN("] {
                if upper.contains(agg) {
                    out.push(format!("…using aggregate {}", agg.trim_end_matches('(')));
                }
            }
        }
        "INSERT" => {
            out.push("Insert new row(s)".into());
            if let Some(t) = clause("INTO") {
                out.push(format!("…into {}", t));
            }
            if upper.contains("ON CONFLICT") {
                out.push("…with upsert behaviour on conflict".into());
            }
        }
        "UPDATE" => {
            out.push("Update existing rows".into());
            if let Some(s) = clause("SET") {
                out.push(format!("…setting {}", s));
            }
            if let Some(w) = clause("WHERE") {
                out.push(format!("…only where {}", w));
            } else {
                warnings.push("UPDATE with no WHERE rewrites every row".into());
            }
        }
        "DELETE" => {
            out.push("Delete rows".into());
            if let Some(w) = clause("WHERE") {
                out.push(format!("…only where {}", w));
            } else {
                warnings.push("DELETE with no WHERE empties the table".into());
            }
        }
        "CREATE" => out.push("Create a database object (table/index/view)".into()),
        "DROP" => {
            out.push("Drop (permanently delete) a database object".into());
            warnings.push("DROP is destructive and usually irreversible".into());
        }
        "ALTER" => out.push("Alter an existing database object's structure".into()),
        _ => return None,
    }
    if upper.contains(" OR ") && upper.contains("WHERE") {
        warnings.push("OR in WHERE can defeat index use on some planners".into());
    }
    if upper.contains("LIKE '%") {
        warnings.push("leading-wildcard LIKE ('%…') cannot use a normal B-tree index".into());
    }
    let mut text = out.join("\n");
    if !warnings.is_empty() {
        text.push_str("\nwarnings:\n");
        text.push_str(
            &warnings
                .iter()
                .map(|w| format!("- {}", w))
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    ok(text, 0.88, "sql-explain")
}

// ----------------------------------------------------------------- regex

fn h_regex(payload: &str) -> Option<Ans> {
    let pat = payload.trim();
    if pat.is_empty() || pat.len() > 500 {
        return None;
    }
    // strip /.../flags wrapper
    let (pat, flags) = if pat.starts_with('/') && pat.matches('/').count() >= 2 {
        let last = pat.rfind('/').unwrap();
        (&pat[1..last], &pat[last + 1..])
    } else {
        (pat, "")
    };
    let chars: Vec<char> = pat.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    let mut depth = 0i32;
    let mut literal = String::new();
    let flush = |lit: &mut String, out: &mut Vec<String>| {
        if !lit.is_empty() {
            out.push(format!("literal \"{}\"", lit));
            lit.clear();
        }
    };
    while i < chars.len() {
        let c = chars[i];
        match c {
            '^' => {
                flush(&mut literal, &mut out);
                out.push("anchor: start of string/line".into());
                i += 1;
            }
            '$' => {
                flush(&mut literal, &mut out);
                out.push("anchor: end of string/line".into());
                i += 1;
            }
            '.' => {
                flush(&mut literal, &mut out);
                out.push("any character (except newline, usually)".into());
                i += 1;
            }
            '\\' => {
                flush(&mut literal, &mut out);
                let n = chars.get(i + 1).copied();
                let desc = match n {
                    Some('d') => "a digit [0-9]".to_string(),
                    Some('D') => "a non-digit".to_string(),
                    Some('w') => "a word character [A-Za-z0-9_]".to_string(),
                    Some('W') => "a non-word character".to_string(),
                    Some('s') => "whitespace".to_string(),
                    Some('S') => "non-whitespace".to_string(),
                    Some('b') => "a word boundary".to_string(),
                    Some('B') => "not a word boundary".to_string(),
                    Some('n') => "a newline".to_string(),
                    Some('t') => "a tab".to_string(),
                    Some(other) if other.is_ascii_digit() => {
                        format!("backreference to group {}", other)
                    }
                    Some(other) => format!("literal \"{}\" (escaped)", other),
                    None => return None, // trailing backslash: invalid
                };
                out.push(desc);
                i += 2;
            }
            '[' => {
                flush(&mut literal, &mut out);
                let mut j = i + 1;
                let negated = chars.get(j) == Some(&'^');
                if negated {
                    j += 1;
                }
                let mut inner = String::new();
                while j < chars.len() && chars[j] != ']' {
                    inner.push(chars[j]);
                    j += 1;
                }
                if j >= chars.len() {
                    return None; // unterminated class
                }
                out.push(format!(
                    "one character {} the set [{}]",
                    if negated { "NOT in" } else { "in" },
                    inner
                ));
                i = j + 1;
            }
            '(' => {
                flush(&mut literal, &mut out);
                depth += 1;
                let rest: String = chars[i..].iter().take(4).collect();
                let kind = if rest.starts_with("(?:") {
                    i += 2;
                    "non-capturing group start"
                } else if rest.starts_with("(?=") {
                    i += 2;
                    "positive lookahead start (must follow, not consumed)"
                } else if rest.starts_with("(?!") {
                    i += 2;
                    "negative lookahead start (must NOT follow)"
                } else if rest.starts_with("(?<=") {
                    i += 3;
                    "positive lookbehind start"
                } else if rest.starts_with("(?<!") {
                    i += 3;
                    "negative lookbehind start"
                } else if rest.starts_with("(?<") || rest.starts_with("(?P<") {
                    "named capturing group start"
                } else {
                    "capturing group start"
                };
                out.push(kind.into());
                i += 1;
            }
            ')' => {
                flush(&mut literal, &mut out);
                depth -= 1;
                if depth < 0 {
                    return None;
                }
                out.push("group end".into());
                i += 1;
            }
            '|' => {
                flush(&mut literal, &mut out);
                out.push("OR: alternative branch".into());
                i += 1;
            }
            '*' | '+' | '?' => {
                flush(&mut literal, &mut out);
                let lazy = chars.get(i + 1) == Some(&'?');
                let base = match c {
                    '*' => "previous item, 0 or more times",
                    '+' => "previous item, 1 or more times",
                    _ => "previous item, optional (0 or 1 time)",
                };
                out.push(format!(
                    "{}{}",
                    base,
                    if lazy {
                        ", lazy (as few as possible)"
                    } else {
                        ", greedy"
                    }
                ));
                i += if lazy { 2 } else { 1 };
            }
            '{' => {
                flush(&mut literal, &mut out);
                let mut j = i + 1;
                let mut inner = String::new();
                while j < chars.len() && chars[j] != '}' {
                    inner.push(chars[j]);
                    j += 1;
                }
                if j >= chars.len() {
                    literal.push(c);
                    i += 1;
                    continue;
                }
                let lazy = chars.get(j + 1) == Some(&'?');
                let desc = if let Some((lo, hi)) = inner.split_once(',') {
                    if hi.is_empty() {
                        format!("previous item, at least {} times", lo)
                    } else {
                        format!("previous item, {} to {} times", lo, hi)
                    }
                } else {
                    format!("previous item, exactly {} times", inner)
                };
                out.push(format!("{}{}", desc, if lazy { ", lazy" } else { "" }));
                i = j + 1 + if lazy { 1 } else { 0 };
            }
            _ => {
                literal.push(c);
                i += 1;
            }
        }
    }
    flush(&mut literal, &mut out);
    if depth != 0 {
        return None;
    }
    let mut text = format!("/{}/ matches:\n", pat);
    text.push_str(
        &out.iter()
            .enumerate()
            .map(|(i, s)| format!("{}. {}", i + 1, s))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    if !flags.is_empty() {
        let mut fdesc = Vec::new();
        for f in flags.chars() {
            fdesc.push(match f {
                'i' => "i=case-insensitive",
                'g' => "g=global (all matches)",
                'm' => "m=multiline anchors",
                's' => "s=dot matches newline",
                'x' => "x=extended/verbose",
                _ => "unknown flag",
            });
        }
        text.push_str(&format!("\nflags: {}", fdesc.join(", ")));
    }
    // catastrophic-backtracking smell
    if pat.contains(")+") || pat.contains(")*") {
        text.push_str("\nwarning: quantified group — check for nested quantifiers (catastrophic backtracking risk)");
    }
    ok(text, 0.9, "regex-explain")
}

// ------------------------------------------------------ JSON + JSONPath

#[derive(Clone, Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

struct JsonParser<'a> {
    chars: Vec<char>,
    pos: usize,
    _src: &'a str,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            chars: src.chars().collect(),
            pos: 0,
            _src: src,
        }
    }
    fn ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.ws();
        self.chars.get(self.pos).copied()
    }
    fn value(&mut self) -> Option<Json> {
        match self.peek()? {
            '{' => {
                self.pos += 1;
                let mut obj = Vec::new();
                if self.peek() == Some('}') {
                    self.pos += 1;
                    return Some(Json::Obj(obj));
                }
                loop {
                    let key = match self.value()? {
                        Json::Str(s) => s,
                        _ => return None,
                    };
                    if self.peek() != Some(':') {
                        return None;
                    }
                    self.pos += 1;
                    let val = self.value()?;
                    obj.push((key, val));
                    match self.peek()? {
                        ',' => self.pos += 1,
                        '}' => {
                            self.pos += 1;
                            return Some(Json::Obj(obj));
                        }
                        _ => return None,
                    }
                }
            }
            '[' => {
                self.pos += 1;
                let mut arr = Vec::new();
                if self.peek() == Some(']') {
                    self.pos += 1;
                    return Some(Json::Arr(arr));
                }
                loop {
                    arr.push(self.value()?);
                    match self.peek()? {
                        ',' => self.pos += 1,
                        ']' => {
                            self.pos += 1;
                            return Some(Json::Arr(arr));
                        }
                        _ => return None,
                    }
                }
            }
            '"' => {
                self.pos += 1;
                let mut s = String::new();
                while self.pos < self.chars.len() {
                    let c = self.chars[self.pos];
                    self.pos += 1;
                    match c {
                        '"' => return Some(Json::Str(s)),
                        '\\' => {
                            let e = *self.chars.get(self.pos)?;
                            self.pos += 1;
                            match e {
                                '"' => s.push('"'),
                                '\\' => s.push('\\'),
                                '/' => s.push('/'),
                                'n' => s.push('\n'),
                                't' => s.push('\t'),
                                'r' => s.push('\r'),
                                'b' => s.push('\u{8}'),
                                'f' => s.push('\u{c}'),
                                'u' => {
                                    let hex: String =
                                        self.chars.iter().skip(self.pos).take(4).collect();
                                    if hex.len() != 4 {
                                        return None;
                                    }
                                    self.pos += 4;
                                    let code = u32::from_str_radix(&hex, 16).ok()?;
                                    s.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                                }
                                _ => return None,
                            }
                        }
                        _ => s.push(c),
                    }
                }
                None
            }
            't' => self.literal("true", Json::Bool(true)),
            'f' => self.literal("false", Json::Bool(false)),
            'n' => self.literal("null", Json::Null),
            c if c == '-' || c.is_ascii_digit() => {
                let start = self.pos;
                while self.pos < self.chars.len()
                    && matches!(
                        self.chars[self.pos],
                        '-' | '+' | '.' | 'e' | 'E' | '0'..='9'
                    )
                {
                    self.pos += 1;
                }
                let text: String = self.chars[start..self.pos].iter().collect();
                text.parse::<f64>().ok().map(Json::Num)
            }
            _ => None,
        }
    }
    fn literal(&mut self, word: &str, val: Json) -> Option<Json> {
        let slice: String = self.chars.iter().skip(self.pos).take(word.len()).collect();
        if slice == word {
            self.pos += word.len();
            Some(val)
        } else {
            None
        }
    }
}

fn json_render(j: &Json) -> String {
    match j {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => {
            if n.fract() == 0.0 && n.abs() < 1e15 {
                format!("{}", *n as i64)
            } else {
                format!("{}", n)
            }
        }
        Json::Str(s) => format!(
            "\"{}\"",
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
        ),
        Json::Arr(items) => format!(
            "[{}]",
            items.iter().map(json_render).collect::<Vec<_>>().join(", ")
        ),
        Json::Obj(pairs) => format!(
            "{{{}}}",
            pairs
                .iter()
                .map(|(k, v)| format!("\"{}\": {}", k, json_render(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

#[derive(Debug)]
enum PathStep {
    Key(String),
    Index(i64),
    Wildcard,
    RecursiveKey(String),
}

fn parse_jsonpath(path: &str) -> Option<Vec<PathStep>> {
    let chars: Vec<char> = path.trim().chars().collect();
    if chars.first() != Some(&'$') {
        return None;
    }
    let mut steps = Vec::new();
    let mut i = 1;
    while i < chars.len() {
        match chars[i] {
            '.' => {
                if chars.get(i + 1) == Some(&'.') {
                    // recursive descent ..name or ..*
                    i += 2;
                    if chars.get(i) == Some(&'*') {
                        steps.push(PathStep::RecursiveKey("*".into()));
                        i += 1;
                    } else {
                        let start = i;
                        while i < chars.len()
                            && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '-')
                        {
                            i += 1;
                        }
                        if start == i {
                            return None;
                        }
                        steps.push(PathStep::RecursiveKey(chars[start..i].iter().collect()));
                    }
                } else if chars.get(i + 1) == Some(&'*') {
                    steps.push(PathStep::Wildcard);
                    i += 2;
                } else {
                    i += 1;
                    let start = i;
                    while i < chars.len()
                        && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '-')
                    {
                        i += 1;
                    }
                    if start == i {
                        return None;
                    }
                    steps.push(PathStep::Key(chars[start..i].iter().collect()));
                }
            }
            '[' => {
                let mut j = i + 1;
                let mut inner = String::new();
                while j < chars.len() && chars[j] != ']' {
                    inner.push(chars[j]);
                    j += 1;
                }
                if j >= chars.len() {
                    return None;
                }
                let inner = inner.trim();
                if inner == "*" {
                    steps.push(PathStep::Wildcard);
                } else if (inner.starts_with('\'') && inner.ends_with('\''))
                    || (inner.starts_with('"') && inner.ends_with('"'))
                {
                    steps.push(PathStep::Key(inner[1..inner.len() - 1].to_string()));
                } else if let Ok(idx) = inner.parse::<i64>() {
                    steps.push(PathStep::Index(idx));
                } else {
                    return None;
                }
                i = j + 1;
            }
            _ => return None,
        }
    }
    Some(steps)
}

fn jsonpath_eval<'a>(root: &'a Json, steps: &[PathStep]) -> Vec<&'a Json> {
    let mut current: Vec<&Json> = vec![root];
    for step in steps {
        let mut next: Vec<&Json> = Vec::new();
        for node in current {
            match step {
                PathStep::Key(k) => {
                    if let Json::Obj(pairs) = node {
                        if let Some((_, v)) = pairs.iter().find(|(key, _)| key == k) {
                            next.push(v);
                        }
                    }
                }
                PathStep::Index(idx) => {
                    if let Json::Arr(items) = node {
                        let real = if *idx < 0 {
                            items.len() as i64 + idx
                        } else {
                            *idx
                        };
                        if real >= 0 && (real as usize) < items.len() {
                            next.push(&items[real as usize]);
                        }
                    }
                }
                PathStep::Wildcard => match node {
                    Json::Arr(items) => next.extend(items.iter()),
                    Json::Obj(pairs) => next.extend(pairs.iter().map(|(_, v)| v)),
                    _ => {}
                },
                PathStep::RecursiveKey(k) => {
                    fn collect<'a>(node: &'a Json, k: &str, out: &mut Vec<&'a Json>) {
                        match node {
                            Json::Obj(pairs) => {
                                for (key, v) in pairs {
                                    if k == "*" || key == k {
                                        out.push(v);
                                    }
                                    collect(v, k, out);
                                }
                            }
                            Json::Arr(items) => {
                                for item in items {
                                    if k == "*" {
                                        out.push(item);
                                    }
                                    collect(item, k, out);
                                }
                            }
                            _ => {}
                        }
                    }
                    collect(node, k, &mut next);
                }
            }
        }
        current = next;
        if current.is_empty() {
            break;
        }
    }
    current
}

fn h_jsonpath(payload: &str) -> Option<Ans> {
    let (path, json_text) = split_pair(payload)?;
    let steps = parse_jsonpath(path)?;
    let mut parser = JsonParser::new(json_text);
    let root = parser.value()?;
    let matches = jsonpath_eval(&root, &steps);
    if matches.is_empty() {
        return ok(
            format!("{} matched nothing in the supplied JSON", path),
            0.9,
            "jsonpath-subset",
        );
    }
    let rendered: Vec<String> = matches.iter().map(|m| json_render(m)).collect();
    ok(
        format!(
            "{} match(es) for {}:\n{}",
            rendered.len(),
            path,
            rendered.join("\n")
        ),
        0.95,
        "jsonpath-subset",
    )
}

// ------------------------------------------------------------------- CSV

fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_quotes {
            if c == '"' {
                if chars.get(i + 1) == Some(&'"') {
                    field.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
                i += 1;
                continue;
            }
            field.push(c);
            i += 1;
            continue;
        }
        match c {
            '"' if field.is_empty() => {
                in_quotes = true;
                i += 1;
            }
            ',' => {
                row.push(std::mem::take(&mut field));
                i += 1;
            }
            '\n' | '\r' => {
                if c == '\r' && chars.get(i + 1) == Some(&'\n') {
                    i += 1;
                }
                row.push(std::mem::take(&mut field));
                if row.iter().any(|f| !f.trim().is_empty()) {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
                i += 1;
            }
            _ => {
                field.push(c);
                i += 1;
            }
        }
    }
    row.push(field);
    if row.iter().any(|f| !f.trim().is_empty()) {
        rows.push(row);
    }
    rows
}

fn h_csv(payload: &str) -> Option<Ans> {
    // allow literal \n escapes when the caller could not send newlines
    let text = if payload.contains("\\n") && !payload.contains('\n') {
        payload.replace("\\n", "\n")
    } else {
        payload.to_string()
    };
    let rows = parse_csv(&text);
    if rows.len() < 2 {
        return None;
    }
    let header = &rows[0];
    let data = &rows[1..];
    let ncols = header.len();
    let mut out = format!("{} data row(s) × {} column(s)\n", data.len(), ncols);
    for (ci, name) in header.iter().enumerate() {
        let values: Vec<String> = data
            .iter()
            .map(|r| r.get(ci).cloned().unwrap_or_default().trim().to_string())
            .collect();
        let nulls = values
            .iter()
            .filter(|v| {
                v.is_empty()
                    || matches!(
                        v.to_ascii_lowercase().as_str(),
                        "null" | "na" | "n/a" | "none"
                    )
            })
            .count();
        let present: Vec<&String> = values
            .iter()
            .filter(|v| {
                !v.is_empty()
                    && !matches!(
                        v.to_ascii_lowercase().as_str(),
                        "null" | "na" | "n/a" | "none"
                    )
            })
            .collect();
        let mut distinct: Vec<&str> = present.iter().map(|v| v.as_str()).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let nums: Vec<f64> = present
            .iter()
            .filter_map(|v| v.replace(',', "").parse::<f64>().ok())
            .collect();
        let all_bool = !present.is_empty()
            && present.iter().all(|v| {
                matches!(
                    v.to_ascii_lowercase().as_str(),
                    "true" | "false" | "yes" | "no"
                )
            });
        let all_date = !present.is_empty() && present.iter().all(|v| is_iso_date(v));
        let kind = if all_bool {
            "boolean"
        } else if all_date {
            "date"
        } else if nums.len() == present.len() && !present.is_empty() {
            if present.iter().all(|v| v.parse::<i64>().is_ok()) {
                "integer"
            } else {
                "numeric"
            }
        } else {
            "text"
        };
        out.push_str(&format!(
            "- {}: {}, {} null(s), {} distinct",
            name.trim(),
            kind,
            nulls,
            distinct.len()
        ));
        if (kind == "integer" || kind == "numeric") && !nums.is_empty() {
            let mut sorted = nums.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mean = nums.iter().sum::<f64>() / nums.len() as f64;
            let median = if sorted.len() % 2 == 1 {
                sorted[sorted.len() / 2]
            } else {
                (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
            };
            let var = nums.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / nums.len() as f64;
            out.push_str(&format!(
                "; min {:.4}, max {:.4}, mean {:.4}, median {:.4}, sd {:.4}",
                sorted[0],
                sorted[sorted.len() - 1],
                mean,
                median,
                var.sqrt()
            ));
        } else if kind == "text" && !present.is_empty() {
            let mut freq: HashMap<&str, usize> = HashMap::new();
            for v in &present {
                *freq.entry(v.as_str()).or_insert(0) += 1;
            }
            let mut top: Vec<(&str, usize)> = freq.into_iter().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            out.push_str(&format!(
                "; top: {}",
                top.iter()
                    .take(3)
                    .map(|(v, c)| format!("\"{}\"×{}", v, c))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        out.push('\n');
    }
    let ragged = data.iter().filter(|r| r.len() != ncols).count();
    if ragged > 0 {
        out.push_str(&format!(
            "warning: {} row(s) have a different column count than the header\n",
            ragged
        ));
    }
    ok(out.trim_end().to_string(), 0.94, "csv-profiler")
}

// ------------------------------------------------------------ image/audio

/// Parse pixels: `r,g,b; r,g,b; ...` or bare grayscale values.
fn parse_pixels(payload: &str) -> Option<Vec<(u8, u8, u8)>> {
    let mut pixels = Vec::new();
    if payload.contains(';') {
        for chunk in payload.split(';') {
            let nums = parse_floats(chunk);
            match nums.len() {
                0 => continue,
                1 => {
                    let v = nums[0].clamp(0.0, 255.0) as u8;
                    pixels.push((v, v, v));
                }
                3 | 4 => pixels.push((
                    nums[0].clamp(0.0, 255.0) as u8,
                    nums[1].clamp(0.0, 255.0) as u8,
                    nums[2].clamp(0.0, 255.0) as u8,
                )),
                _ => return None,
            }
        }
    } else {
        let nums = parse_floats(payload);
        if nums.is_empty() {
            return None;
        }
        // heuristic: multiples of 3 with values >1 and commas in groups
        // are ambiguous; treat bare lists as grayscale unless payload
        // uses parentheses (r,g,b) groups.
        if payload.contains('(') {
            for group in payload.split('(').skip(1) {
                let inner = group.split(')').next().unwrap_or("");
                let g = parse_floats(inner);
                if g.len() >= 3 {
                    pixels.push((
                        g[0].clamp(0.0, 255.0) as u8,
                        g[1].clamp(0.0, 255.0) as u8,
                        g[2].clamp(0.0, 255.0) as u8,
                    ));
                }
            }
        } else {
            for n in nums {
                let v = if n <= 1.0 { n * 255.0 } else { n }.clamp(0.0, 255.0) as u8;
                pixels.push((v, v, v));
            }
        }
    }
    if pixels.is_empty() || pixels.len() > 1_000_000 {
        None
    } else {
        Some(pixels)
    }
}

fn luminance(p: (u8, u8, u8)) -> f64 {
    0.2126 * p.0 as f64 + 0.7152 * p.1 as f64 + 0.0722 * p.2 as f64
}

fn nearest_color_name(r: u8, g: u8, b: u8) -> &'static str {
    const COLORS: &[(&str, u8, u8, u8)] = &[
        ("black", 0, 0, 0),
        ("white", 255, 255, 255),
        ("gray", 128, 128, 128),
        ("red", 255, 0, 0),
        ("maroon", 128, 0, 0),
        ("orange", 255, 128, 0),
        ("yellow", 255, 255, 0),
        ("olive", 128, 128, 0),
        ("green", 0, 200, 0),
        ("dark green", 0, 100, 0),
        ("cyan", 0, 255, 255),
        ("teal", 0, 128, 128),
        ("blue", 0, 0, 255),
        ("navy", 0, 0, 128),
        ("purple", 128, 0, 255),
        ("magenta", 255, 0, 255),
        ("pink", 255, 160, 200),
        ("brown", 150, 90, 40),
        ("beige", 230, 215, 180),
        ("gold", 220, 180, 40),
        ("silver", 190, 190, 190),
    ];
    COLORS
        .iter()
        .min_by_key(|(_, cr, cg, cb)| {
            let (dr, dg, db) = (
                r as i32 - *cr as i32,
                g as i32 - *cg as i32,
                b as i32 - *cb as i32,
            );
            dr * dr + dg * dg + db * db
        })
        .map(|(n, _, _, _)| *n)
        .unwrap_or("unknown")
}

fn h_image(payload: &str, dominant_only: bool) -> Option<Ans> {
    let pixels = parse_pixels(payload)?;
    let n = pixels.len() as f64;
    let mean = (
        pixels.iter().map(|p| p.0 as f64).sum::<f64>() / n,
        pixels.iter().map(|p| p.1 as f64).sum::<f64>() / n,
        pixels.iter().map(|p| p.2 as f64).sum::<f64>() / n,
    );
    // dominant colour by 5-bit-per-channel quantisation buckets
    let mut buckets: HashMap<(u8, u8, u8), (usize, (u64, u64, u64))> = HashMap::new();
    for p in &pixels {
        let key = (p.0 >> 3, p.1 >> 3, p.2 >> 3);
        let e = buckets.entry(key).or_insert((0, (0, 0, 0)));
        e.0 += 1;
        e.1 .0 += p.0 as u64;
        e.1 .1 += p.1 as u64;
        e.1 .2 += p.2 as u64;
    }
    let mut ranked: Vec<(usize, (u8, u8, u8))> = buckets
        .values()
        .map(|(count, sums)| {
            (
                *count,
                (
                    (sums.0 / *count as u64) as u8,
                    (sums.1 / *count as u64) as u8,
                    (sums.2 / *count as u64) as u8,
                ),
            )
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0));
    if dominant_only {
        let top: Vec<String> = ranked
            .iter()
            .take(5)
            .map(|(count, (r, g, b))| {
                format!(
                    "#{:02x}{:02x}{:02x} {} ({:.1}%)",
                    r,
                    g,
                    b,
                    nearest_color_name(*r, *g, *b),
                    *count as f64 / n * 100.0
                )
            })
            .collect();
        return ok(
            format!(
                "dominant colours over {} pixel(s):\n{}",
                pixels.len(),
                top.join("\n")
            ),
            0.95,
            "dominant-color",
        );
    }
    // 16-bin luminance histogram + channel means
    let mut bins = [0usize; 16];
    for p in &pixels {
        let bin = ((luminance(*p) / 256.0) * 16.0) as usize;
        bins[bin.min(15)] += 1;
    }
    let max_bin = *bins.iter().max().unwrap_or(&1) as f64;
    let mut out = format!(
        "{} pixel(s); mean RGB ({:.0}, {:.0}, {:.0}) ~{}\n\
         luminance histogram (16 bins, 0=black .. 255=white):\n",
        pixels.len(),
        mean.0,
        mean.1,
        mean.2,
        nearest_color_name(mean.0 as u8, mean.1 as u8, mean.2 as u8)
    );
    for (i, count) in bins.iter().enumerate() {
        let bar_len = (*count as f64 / max_bin * 30.0).round() as usize;
        out.push_str(&format!(
            "{:3}-{:3}: {:>6} {}\n",
            i * 16,
            i * 16 + 15,
            count,
            "#".repeat(bar_len)
        ));
    }
    if let Some((count, (r, g, b))) = ranked.first() {
        out.push_str(&format!(
            "dominant: #{:02x}{:02x}{:02x} {} ({:.1}%)",
            r,
            g,
            b,
            nearest_color_name(*r, *g, *b),
            *count as f64 / n * 100.0
        ));
    }
    ok(out, 0.95, "image-histogram")
}

/// Average hash (aHash): 64 grayscale values (8x8) -> 64-bit hash.
pub fn average_hash(gray64: &[f64]) -> Option<u64> {
    if gray64.len() != 64 {
        return None;
    }
    let mean = gray64.iter().sum::<f64>() / 64.0;
    let mut hash = 0u64;
    for (i, v) in gray64.iter().enumerate() {
        if *v >= mean {
            hash |= 1u64 << (63 - i);
        }
    }
    Some(hash)
}

fn h_phash(payload: &str) -> Option<Ans> {
    let grid = |text: &str| -> Option<Vec<f64>> {
        let nums = parse_floats(&text.replace(';', " "));
        // accept 8x8=64 (aHash) or 9x8=72 (dHash: horizontal gradient)
        if nums.len() == 64 || nums.len() == 72 {
            Some(nums)
        } else {
            None
        }
    };
    let hash_of = |nums: &[f64]| -> (u64, &'static str) {
        if nums.len() == 64 {
            (average_hash(nums).unwrap_or(0), "aHash")
        } else {
            // dHash over 9-wide rows
            let mut h = 0u64;
            let mut bit = 63;
            for row in 0..8 {
                for col in 0..8 {
                    if nums[row * 9 + col] > nums[row * 9 + col + 1] {
                        h |= 1u64 << bit;
                    }
                    bit -= 1;
                }
            }
            (h, "dHash")
        }
    };
    if let Some((a, b)) = split_pair(payload) {
        let (ga, gb) = (grid(a)?, grid(b)?);
        if ga.len() != gb.len() {
            return None;
        }
        let (ha, kind) = hash_of(&ga);
        let (hb, _) = hash_of(&gb);
        let dist = (ha ^ hb).count_ones();
        let verdict = match dist {
            0 => "identical hash",
            1..=5 => "very similar (likely same image, minor edits)",
            6..=10 => "similar",
            11..=20 => "somewhat different",
            _ => "different images",
        };
        return ok(
            format!(
                "{} A: {:016x}\n{} B: {:016x}\nHamming distance: {}/64 — {}",
                kind, ha, kind, hb, dist, verdict
            ),
            0.93,
            "perceptual-hash",
        );
    }
    let g = grid(payload)?;
    let (h, kind) = hash_of(&g);
    ok(
        format!(
            "{}: {:016x} (compare two grids with ||| for Hamming distance)",
            kind, h
        ),
        0.93,
        "perceptual-hash",
    )
}

/// Autocorrelation pitch estimate. Returns Hz.
pub fn estimate_pitch(samples: &[f64], sample_rate: f64) -> Option<f64> {
    if samples.len() < 64 || sample_rate <= 0.0 {
        return None;
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let x: Vec<f64> = samples.iter().map(|s| s - mean).collect();
    let energy: f64 = x.iter().map(|v| v * v).sum();
    if energy <= 1e-12 {
        return None;
    }
    let min_lag = (sample_rate / 1000.0).floor() as usize; // 1000 Hz ceiling
    let max_lag = ((sample_rate / 50.0).ceil() as usize).min(samples.len() / 2); // 50 Hz floor
    if max_lag <= min_lag + 1 {
        return None;
    }
    let mut best_lag = min_lag;
    let mut best_corr = f64::NEG_INFINITY;
    let mut corrs: Vec<f64> = Vec::with_capacity(max_lag - min_lag + 1);
    for lag in min_lag..=max_lag {
        let mut sum = 0.0;
        for i in 0..samples.len() - lag {
            sum += x[i] * x[i + lag];
        }
        let corr = sum / energy;
        corrs.push(corr);
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
    }
    if best_corr < 0.3 {
        return None; // no clear periodicity
    }
    // prefer the first strong peak (avoids octave-down errors): walk
    // from small lags, accept a local peak within 90% of the best.
    let mut chosen = best_lag;
    for (idx, &corr) in corrs.iter().enumerate() {
        let lag = min_lag + idx;
        let is_peak = (idx == 0 || corr >= corrs[idx - 1])
            && (idx + 1 >= corrs.len() || corr >= corrs[idx + 1]);
        if is_peak && corr >= best_corr * 0.9 && corr > 0.5 {
            chosen = lag;
            break;
        }
    }
    // parabolic interpolation around the chosen lag
    let idx = chosen - min_lag;
    let refined = if idx > 0 && idx + 1 < corrs.len() {
        let (a, b, c) = (corrs[idx - 1], corrs[idx], corrs[idx + 1]);
        let denom = a - 2.0 * b + c;
        if denom.abs() > 1e-12 {
            chosen as f64 + 0.5 * (a - c) / denom
        } else {
            chosen as f64
        }
    } else {
        chosen as f64
    };
    Some(sample_rate / refined)
}

fn note_name(freq: f64) -> (String, f64) {
    const NAMES: &[&str] = &[
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let midi = 69.0 + 12.0 * (freq / 440.0).log2();
    let nearest = midi.round();
    let cents = (midi - nearest) * 100.0;
    let idx = ((nearest as i64) % 12 + 12) % 12;
    let octave = (nearest as i64) / 12 - 1;
    (format!("{}{}", NAMES[idx as usize], octave), cents)
}

fn parse_sr_samples(payload: &str) -> Option<(f64, Vec<f64>)> {
    let (sr_text, rest) = payload.split_once(':')?;
    let sr: f64 = sr_text.trim().parse().ok()?;
    if !(1000.0..=192_000.0).contains(&sr) {
        return None;
    }
    let samples = parse_floats(rest);
    if samples.len() < 16 || samples.len() > 2_000_000 {
        return None;
    }
    Some((sr, samples))
}

fn h_pitch(payload: &str) -> Option<Ans> {
    let (sr, samples) = parse_sr_samples(payload)?;
    match estimate_pitch(&samples, sr) {
        Some(freq) => {
            let (note, cents) = note_name(freq);
            ok(
                format!(
                    "pitch ≈ {:.1} Hz (nearest note {}, {:+.0} cents) by autocorrelation over {} samples @ {} Hz",
                    freq,
                    note,
                    cents,
                    samples.len(),
                    sr
                ),
                0.88,
                "autocorrelation-pitch",
            )
        }
        None => ok(
            "No clear periodic pitch found (silence, noise, or fundamental outside 50–1000 Hz)."
                .into(),
            0.6,
            "autocorrelation-pitch",
        ),
    }
}

fn h_vad(payload: &str) -> Option<Ans> {
    let (sr, samples) = parse_sr_samples(payload)?;
    let frame = ((sr / 50.0) as usize).max(1); // 20 ms frames
    let n_frames = samples.len() / frame;
    if n_frames == 0 {
        return None;
    }
    let energies: Vec<f64> = (0..n_frames)
        .map(|f| {
            let seg = &samples[f * frame..(f + 1) * frame];
            (seg.iter().map(|s| s * s).sum::<f64>() / frame as f64).sqrt()
        })
        .collect();
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise_floor = sorted[(sorted.len() as f64 * 0.1) as usize];
    let peak = *sorted.last().unwrap_or(&0.0);
    if peak <= 1e-9 {
        return ok("All silence (zero energy).".into(), 0.9, "energy-vad");
    }
    let threshold = (noise_floor * 3.0).max(peak * 0.08);
    let active: Vec<bool> = energies.iter().map(|e| *e > threshold).collect();
    // merge gaps shorter than 5 frames (100 ms), drop blips < 3 frames
    let mut segments: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n_frames {
        if active[i] {
            let start = i;
            let mut last_active = i;
            let mut gap = 0;
            i += 1;
            while i < n_frames {
                if active[i] {
                    last_active = i;
                    gap = 0;
                } else {
                    gap += 1;
                    if gap > 5 {
                        break;
                    }
                }
                i += 1;
            }
            if last_active + 1 - start >= 3 {
                segments.push((start, last_active + 1));
            }
        } else {
            i += 1;
        }
    }
    let frame_secs = frame as f64 / sr;
    let speech_frames: usize = segments.iter().map(|(a, b)| b - a).sum();
    let mut out = format!(
        "voice activity: {:.1}% speech over {:.2}s (20ms energy frames, adaptive threshold)\n",
        speech_frames as f64 / n_frames as f64 * 100.0,
        n_frames as f64 * frame_secs
    );
    if segments.is_empty() {
        out.push_str("no speech segments detected");
    } else {
        for (a, b) in &segments {
            out.push_str(&format!(
                "- {:.2}s .. {:.2}s\n",
                *a as f64 * frame_secs,
                *b as f64 * frame_secs
            ));
        }
    }
    ok(out.trim_end().to_string(), 0.82, "energy-vad")
}

fn h_tempo(payload: &str) -> Option<Ans> {
    if payload.contains(':') {
        // samples: envelope autocorrelation over beat lags
        let (sr, samples) = parse_sr_samples(payload)?;
        let hop = ((sr / 100.0) as usize).max(1); // 10 ms envelope
        let env: Vec<f64> = samples
            .chunks(hop)
            .map(|c| c.iter().map(|s| s.abs()).sum::<f64>() / c.len() as f64)
            .collect();
        if env.len() < 200 {
            return None;
        }
        let mean = env.iter().sum::<f64>() / env.len() as f64;
        let x: Vec<f64> = env.iter().map(|v| v - mean).collect();
        // 40..200 BPM -> lag 150..30 envelope frames (100 fps)
        let (min_lag, max_lag) = (30usize, 150usize.min(env.len() / 2));
        let mut best = (min_lag, f64::NEG_INFINITY);
        for lag in min_lag..=max_lag {
            let mut sum = 0.0;
            for i in 0..env.len() - lag {
                sum += x[i] * x[i + lag];
            }
            if sum > best.1 {
                best = (lag, sum);
            }
        }
        let bpm = 60.0 * 100.0 / best.0 as f64;
        return ok(
            format!(
                "tempo ≈ {:.0} BPM (envelope autocorrelation; octave errors ×2/÷2 are common)",
                bpm
            ),
            0.7,
            "tempo-autocorrelation",
        );
    }
    // onset times in seconds
    let mut onsets = parse_floats(payload);
    if onsets.len() < 3 {
        return None;
    }
    onsets.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut intervals: Vec<f64> = onsets
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|d| *d > 0.05)
        .collect();
    if intervals.is_empty() {
        return None;
    }
    intervals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = intervals[intervals.len() / 2];
    let bpm = 60.0 / median;
    let mean_interval = intervals.iter().sum::<f64>() / intervals.len() as f64;
    let jitter = (intervals
        .iter()
        .map(|d| (d - mean_interval).powi(2))
        .sum::<f64>()
        / intervals.len() as f64)
        .sqrt()
        / mean_interval
        * 100.0;
    ok(
        format!(
            "tempo ≈ {:.1} BPM (median onset interval {:.3}s over {} onsets; interval jitter {:.1}%)",
            bpm,
            median,
            onsets.len(),
            jitter
        ),
        0.9,
        "tempo-onsets",
    )
}

// ---------------------------------------------------------------- colour

fn parse_hex_color(s: &str) -> Option<(u8, u8, u8)> {
    let s = s.trim().trim_start_matches('#');
    if s.len() == 3 && s.chars().all(|c| c.is_ascii_hexdigit()) {
        let v: Vec<u8> = s
            .chars()
            .map(|c| u8::from_str_radix(&format!("{}{}", c, c), 16).unwrap_or(0))
            .collect();
        return Some((v[0], v[1], v[2]));
    }
    if s.len() == 6 && s.chars().all(|c| c.is_ascii_hexdigit()) {
        return Some((
            u8::from_str_radix(&s[0..2], 16).ok()?,
            u8::from_str_radix(&s[2..4], 16).ok()?,
            u8::from_str_radix(&s[4..6], 16).ok()?,
        ));
    }
    None
}

fn rgb_to_hsl(r: u8, g: u8, b: u8) -> (f64, f64, f64) {
    let (r, g, b) = (r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) / 2.0;
    if (max - min).abs() < 1e-9 {
        return (0.0, 0.0, l);
    }
    let d = max - min;
    let s = if l > 0.5 {
        d / (2.0 - max - min)
    } else {
        d / (max + min)
    };
    let h = if max == r {
        60.0 * (((g - b) / d) % 6.0)
    } else if max == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    ((h + 360.0) % 360.0, s, l)
}

fn hsl_to_rgb(h: f64, s: f64, l: f64) -> (u8, u8, u8) {
    let h = ((h % 360.0) + 360.0) % 360.0;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r, g, b) = if h < 60.0 {
        (c, x, 0.0)
    } else if h < 120.0 {
        (x, c, 0.0)
    } else if h < 180.0 {
        (0.0, c, x)
    } else if h < 240.0 {
        (0.0, x, c)
    } else if h < 300.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    (
        ((r + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((g + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((b + m) * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

fn hex_of(c: (u8, u8, u8)) -> String {
    format!("#{:02x}{:02x}{:02x}", c.0, c.1, c.2)
}

fn hue_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).abs() % 360.0;
    d.min(360.0 - d)
}

fn h_palette(payload: &str) -> Option<Ans> {
    let colors: Vec<(u8, u8, u8)> = payload
        .split(|c: char| c == ',' || c.is_whitespace() || c == ';')
        .filter(|t| !t.trim().is_empty())
        .filter_map(parse_hex_color)
        .collect();
    if colors.len() < 2 || colors.len() > 12 {
        return None;
    }
    let hsls: Vec<(f64, f64, f64)> = colors.iter().map(|c| rgb_to_hsl(c.0, c.1, c.2)).collect();
    let saturated_hues: Vec<f64> = hsls
        .iter()
        .filter(|(_, s, _)| *s > 0.12)
        .map(|(h, _, _)| *h)
        .collect();
    let harmony = if saturated_hues.len() < 2 {
        "achromatic / monochromatic (near-greys)"
    } else {
        let mut gaps: Vec<f64> = Vec::new();
        for i in 0..saturated_hues.len() {
            for j in i + 1..saturated_hues.len() {
                gaps.push(hue_gap(saturated_hues[i], saturated_hues[j]));
            }
        }
        let max_gap = gaps.iter().cloned().fold(0.0, f64::max);
        let has = |target: f64, tol: f64| gaps.iter().any(|g| (g - target).abs() <= tol);
        if max_gap <= 20.0 {
            "monochromatic"
        } else if max_gap <= 60.0 {
            "analogous"
        } else if saturated_hues.len() == 2 && has(180.0, 15.0) {
            "complementary"
        } else if saturated_hues.len() >= 3 && has(120.0, 15.0) {
            "triadic"
        } else if saturated_hues.len() >= 3 && has(150.0, 15.0) {
            "split-complementary"
        } else if saturated_hues.len() >= 4 && has(90.0, 15.0) {
            "tetradic / square"
        } else if has(180.0, 20.0) {
            "complementary-leaning"
        } else {
            "mixed / no classic harmony"
        }
    };
    let mut out = format!("palette harmony: {}\n", harmony);
    for (c, (h, s, l)) in colors.iter().zip(&hsls) {
        // WCAG contrast vs white and black
        let lum = {
            let f = |v: u8| {
                let v = v as f64 / 255.0;
                if v <= 0.03928 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * f(c.0) + 0.7152 * f(c.1) + 0.0722 * f(c.2)
        };
        let vs_white = 1.05 / (lum + 0.05);
        let vs_black = (lum + 0.05) / 0.05;
        out.push_str(&format!(
            "- {} {} hsl({:.0}, {:.0}%, {:.0}%) contrast vs white {:.2}:1, vs black {:.2}:1\n",
            hex_of(*c),
            nearest_color_name(c.0, c.1, c.2),
            h,
            s * 100.0,
            l * 100.0,
            vs_white,
            vs_black
        ));
    }
    ok(out.trim_end().to_string(), 0.9, "palette-harmony")
}

fn h_harmony(payload: &str) -> Option<Ans> {
    let base = parse_hex_color(payload.split_whitespace().next()?)?;
    let (h, s, l) = rgb_to_hsl(base.0, base.1, base.2);
    let at = |dh: f64| hex_of(hsl_to_rgb(h + dh, s, l));
    let shades: Vec<String> = [0.25, 0.4, 0.55, 0.7]
        .iter()
        .map(|&nl| hex_of(hsl_to_rgb(h, s, nl)))
        .collect();
    ok(
        format!(
            "harmonies for {} {} (hsl {:.0}, {:.0}%, {:.0}%):\n\
             complementary: {} + {}\n\
             analogous: {}, {}, {}\n\
             triadic: {}, {}, {}\n\
             split-complementary: {}, {}, {}\n\
             tetradic: {}, {}, {}, {}\n\
             monochromatic shades: {}",
            hex_of(base),
            nearest_color_name(base.0, base.1, base.2),
            h,
            s * 100.0,
            l * 100.0,
            hex_of(base),
            at(180.0),
            at(-30.0),
            hex_of(base),
            at(30.0),
            hex_of(base),
            at(120.0),
            at(240.0),
            hex_of(base),
            at(150.0),
            at(210.0),
            hex_of(base),
            at(90.0),
            at(180.0),
            at(270.0),
            shades.join(", ")
        ),
        0.95,
        "palette-harmony",
    )
}

// -------------------------------------------------------------- planners
// Structured scaffolds only: these organise reasoning, they do not
// supply facts. Evidence slots are explicit so a model/human fills them.

fn h_react(payload: &str) -> Option<Ans> {
    let (goal, tools_raw) = match split_pair(payload) {
        Some((g, t)) => (g, Some(t)),
        None => (payload, None),
    };
    if goal.is_empty() {
        return None;
    }
    let tools: Vec<String> = tools_raw
        .map(|t| {
            t.split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_else(|| {
            vec![
                "search/lookup".into(),
                "calculate".into(),
                "inspect files/data".into(),
                "ask the user".into(),
            ]
        });
    let goal_words = content_words(goal);
    let mut out = format!(
        "ReAct plan for: {}\ntools available: {}\n\n",
        goal,
        tools.join(", ")
    );
    let steps: Vec<(String, String, String)> = vec![
        (
            format!(
                "Restate the goal and list what is unknown. Key terms: {}.",
                if goal_words.is_empty() {
                    "(none extracted)".into()
                } else {
                    goal_words.join(", ")
                }
            ),
            format!("{}[clarify scope / constraints]", tools[0]),
            "A one-sentence success criterion and the constraint list.".into(),
        ),
        (
            "Gather the cheapest decisive evidence first; do not plan past missing facts.".into(),
            format!("{}[the single most informative lookup]", tools[0]),
            "Evidence with a source; note anything that contradicts the initial assumption.".into(),
        ),
        (
            "Form a candidate approach from the evidence; state its main risk.".into(),
            format!(
                "{}[draft the approach / compute the key quantity]",
                tools.get(1).unwrap_or(&tools[0])
            ),
            "A checkable intermediate result (number, draft, or test outcome).".into(),
        ),
        (
            "Verify the intermediate result against the success criterion from step 1.".into(),
            format!("{}[run the check]", tools.get(2).unwrap_or(&tools[0])),
            "Pass/fail with the actual observed value, not an assumption.".into(),
        ),
        (
            "If the check failed, revise the approach (loop to step 2 with the new \
             information); if it passed, finish."
                .into(),
            "finish[final answer citing the observations]".into(),
            "Final answer that traces each claim to an observation above.".into(),
        ),
    ];
    for (i, (thought, action, observation)) in steps.iter().enumerate() {
        out.push_str(&format!(
            "Step {}:\n  Thought: {}\n  Action: {}\n  Observation to record: {}\n",
            i + 1,
            thought,
            action,
            observation
        ));
    }
    out.push_str(
        "\nRules: one action per step; never invent an observation; stop and escalate \
         after 3 failed loops or when a needed tool/permission is missing.",
    );
    ok(out, 0.8, "react-planner")
}

fn h_tot(payload: &str) -> Option<Ans> {
    let problem = payload.trim();
    if problem.is_empty() {
        return None;
    }
    let out = format!(
        "Tree-of-Thoughts plan for: {problem}\n\n\
         Branch generation (produce 3–4 genuinely different first moves):\n\
         A. Decompose: split the problem into independent sub-problems; solve the \
         smallest first.\n\
         B. Work backwards: state the desired end state, then the step that must \
         precede it, recursively.\n\
         C. Analogy: find a solved problem with the same structure and map its solution \
         across, listing where the mapping breaks.\n\
         D. Constraint-first: enumerate hard constraints; eliminate any approach that \
         violates one before optimising.\n\n\
         Evaluation rubric (score each branch 0–2 per criterion, with a reason):\n\
         - feasibility with available tools/time\n\
         - evidence so far [evidence needed per branch]\n\
         - risk / reversibility if wrong\n\
         - cost to test the next step\n\n\
         Search policy:\n\
         1. Expand each branch by ONE step; score with the rubric.\n\
         2. Keep the top 2 branches (beam width 2); prune the rest but record why.\n\
         3. Repeat to depth 3 or until a branch reaches a verifiable result.\n\
         4. If all branches score 0 on feasibility, backtrack to branch generation \
         with the failure reasons as new constraints.\n\n\
         Output contract: the winning path with per-step scores, the pruned branches \
         and their prune reasons, and any [evidence needed] slots still open.",
        problem = problem
    );
    ok(out, 0.8, "tree-of-thoughts-planner")
}

fn h_debate(payload: &str) -> Option<Ans> {
    let motion = payload.trim();
    if motion.is_empty() {
        return None;
    }
    let out = format!(
        "Debate plan — motion: {motion}\n\n\
         PRO (for the motion):\n\
         1. Claim: the strongest benefit, stated in one sentence. [evidence needed]\n\
         2. Mechanism: why the benefit follows (causal chain, not correlation).\n\
         3. Magnitude: how big, for whom, compared with what baseline. [evidence needed]\n\
         4. Pre-empt: the best opposing point, answered fairly (steelman first).\n\n\
         CON (against the motion):\n\
         1. Claim: the strongest harm or failure mode. [evidence needed]\n\
         2. Mechanism: why the harm follows.\n\
         3. Alternative: a cheaper/safer way to get the pro side's benefit.\n\
         4. Pre-empt: the best pro point, answered fairly.\n\n\
         Rebuttal round: each side attacks the other's MECHANISM and EVIDENCE \
         quality (not motives); concede any point that is actually right.\n\n\
         Judging criteria: evidence quality, mechanism validity, magnitude honesty, \
         responsiveness in rebuttal. Verdict must name the criterion that decided it \
         and what new evidence would flip it.",
        motion = motion
    );
    ok(out, 0.8, "debate-planner")
}

// -------------------------------------------------------------------- PII

fn luhn_ok(digits: &str) -> bool {
    if digits.len() < 13 || digits.len() > 19 {
        return false;
    }
    let mut sum = 0u32;
    for (i, c) in digits.chars().rev().enumerate() {
        let mut d = c.to_digit(10).unwrap_or(0);
        if i % 2 == 1 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    sum % 10 == 0
}

/// Redact emails, phone numbers, SSNs, Luhn-valid card numbers and IPv4
/// addresses. Returns (redacted text, counts by type).
pub fn redact_pii(text: &str) -> (String, Vec<(&'static str, usize)>) {
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    let bump = |kind: &'static str, counts: &mut HashMap<&'static str, usize>| {
        *counts.entry(kind).or_insert(0) += 1;
    };
    // token-level pass preserves surrounding punctuation
    let mut out = String::with_capacity(text.len());
    for token in text.split_inclusive(|c: char| c.is_whitespace()) {
        let trimmed = token.trim_end();
        let trailing_ws = &token[trimmed.len()..];
        let core = trimmed.trim_matches(|c: char| {
            matches!(
                c,
                ',' | ';' | '.' | '!' | '?' | '(' | ')' | '<' | '>' | '"' | '\''
            )
        });
        let lead_len = trimmed.find(core).unwrap_or(0);
        let lead = &trimmed[..lead_len];
        let trail = &trimmed[lead_len + core.len()..];
        let digits: String = core.chars().filter(|c| c.is_ascii_digit()).collect();
        let replacement: Option<&'static str> = if is_email(core) {
            Some("[EMAIL]")
        } else if is_ssn(core) {
            Some("[SSN]")
        } else if is_ipv4(core) {
            Some("[IP]")
        } else if (13..=19).contains(&digits.len())
            && core
                .chars()
                .all(|c| c.is_ascii_digit() || c == '-' || c == ' ')
            && luhn_ok(&digits)
        {
            Some("[CARD]")
        } else if is_phone(core) {
            Some("[PHONE]")
        } else {
            None
        };
        match replacement {
            Some(kind) => {
                bump(kind, &mut counts);
                out.push_str(lead);
                out.push_str(kind);
                out.push_str(trail);
                out.push_str(trailing_ws);
            }
            None => out.push_str(token),
        }
    }
    // multi-token card numbers: 4 groups of 4 digits
    let mut final_text = String::with_capacity(out.len());
    let words: Vec<&str> = out.split(' ').collect();
    let mut i = 0;
    while i < words.len() {
        if i + 3 < words.len()
            && words[i..i + 4].iter().all(|w| {
                let w = w.trim_end_matches(|c| matches!(c, '.' | ',' | '!' | '?'));
                w.len() == 4 && w.chars().all(|c| c.is_ascii_digit())
            })
        {
            let joined: String = words[i..i + 4]
                .iter()
                .map(|w| w.trim_end_matches(|c| matches!(c, '.' | ',' | '!' | '?')))
                .collect();
            if luhn_ok(&joined) {
                bump("[CARD]", &mut counts);
                final_text.push_str("[CARD]");
                i += 4;
                if i < words.len() {
                    final_text.push(' ');
                }
                continue;
            }
        }
        final_text.push_str(words[i]);
        i += 1;
        if i < words.len() {
            final_text.push(' ');
        }
    }
    let mut summary: Vec<(&'static str, usize)> = counts.into_iter().collect();
    summary.sort();
    (final_text, summary)
}

fn is_ssn(tok: &str) -> bool {
    let parts: Vec<&str> = tok.split('-').collect();
    if parts.len() != 3 || parts[0].len() != 3 || parts[1].len() != 2 || parts[2].len() != 4 {
        return false;
    }
    if !parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let area: u32 = parts[0].parse().unwrap_or(0);
    let group: u32 = parts[1].parse().unwrap_or(0);
    let serial: u32 = parts[2].parse().unwrap_or(0);
    area != 0 && area != 666 && area < 900 && group != 0 && serial != 0
}

fn is_ipv4(tok: &str) -> bool {
    let parts: Vec<&str> = tok.split('.').collect();
    parts.len() == 4
        && parts.iter().all(|p| {
            !p.is_empty()
                && p.len() <= 3
                && p.chars().all(|c| c.is_ascii_digit())
                && p.parse::<u32>().map_or(false, |n| n <= 255)
        })
}

fn is_phone(tok: &str) -> bool {
    let digits: String = tok.chars().filter(|c| c.is_ascii_digit()).collect();
    if !(7..=15).contains(&digits.len()) {
        return false;
    }
    // must look phone-like: separators or leading +, not a bare long number
    let has_sep = tok
        .chars()
        .any(|c| matches!(c, '-' | '.' | '(' | ')' | '+'));
    if !has_sep {
        return false;
    }
    if !tok
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '-' | '.' | '(' | ')' | '+' | ' '))
    {
        return false;
    }
    // avoid redacting ISO dates / version numbers
    if is_iso_date(tok) {
        return false;
    }
    digits.len() >= 10 || tok.starts_with('+')
}

fn h_pii(payload: &str) -> Option<Ans> {
    if payload.trim().is_empty() {
        return None;
    }
    let (redacted, counts) = redact_pii(payload);
    let summary = if counts.is_empty() {
        "nothing redacted (no email/phone/SSN/card/IP patterns matched)".to_string()
    } else {
        counts
            .iter()
            .map(|(k, n)| format!("{}×{}", k, n))
            .collect::<Vec<_>>()
            .join(", ")
    };
    ok(
        format!("{}\nredacted: {}", redacted, summary),
        0.88,
        "pii-redaction",
    )
}

// --------------------------------------------------------------- fairness

fn h_fairness(payload: &str) -> Option<Ans> {
    // format: A: tp=40 fp=10 tn=40 fn=10; B: tp=20 fp=5 tn=55 fn=20
    #[derive(Default)]
    struct Group {
        name: String,
        tp: f64,
        fp: f64,
        tn: f64,
        fn_: f64,
    }
    let mut groups: Vec<Group> = Vec::new();
    for chunk in payload.split(';') {
        let chunk = chunk.trim();
        if chunk.is_empty() {
            continue;
        }
        let (name, rest) = chunk.split_once(':')?;
        let mut g = Group {
            name: name.trim().to_string(),
            ..Default::default()
        };
        for pair in rest.split(|c: char| c.is_whitespace() || c == ',') {
            if pair.trim().is_empty() {
                continue;
            }
            let (k, v) = pair.split_once('=')?;
            let val: f64 = v.trim().parse().ok()?;
            if val < 0.0 {
                return None;
            }
            match k.trim().to_ascii_lowercase().as_str() {
                "tp" => g.tp = val,
                "fp" => g.fp = val,
                "tn" => g.tn = val,
                "fn" => g.fn_ = val,
                _ => return None,
            }
        }
        if g.tp + g.fp + g.tn + g.fn_ <= 0.0 {
            return None;
        }
        groups.push(g);
    }
    if groups.len() < 2 {
        return None;
    }
    let rate = |num: f64, den: f64| if den > 0.0 { num / den } else { f64::NAN };
    let mut out = String::new();
    let mut selection = Vec::new();
    let mut tpr = Vec::new();
    let mut fpr = Vec::new();
    let mut ppv = Vec::new();
    for g in &groups {
        let n = g.tp + g.fp + g.tn + g.fn_;
        let sel = rate(g.tp + g.fp, n);
        let t = rate(g.tp, g.tp + g.fn_);
        let f = rate(g.fp, g.fp + g.tn);
        let p = rate(g.tp, g.tp + g.fp);
        let acc = rate(g.tp + g.tn, n);
        selection.push(sel);
        tpr.push(t);
        fpr.push(f);
        ppv.push(p);
        out.push_str(&format!(
            "{}: n={:.0} selection rate {:.3}, TPR {:.3}, FPR {:.3}, precision {:.3}, accuracy {:.3}\n",
            g.name, n, sel, t, f, p, acc
        ));
    }
    let spread = |v: &[f64]| -> (f64, f64) {
        let finite: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
        if finite.len() < 2 {
            return (f64::NAN, f64::NAN);
        }
        let max = finite.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let min = finite.iter().cloned().fold(f64::INFINITY, f64::min);
        (max - min, if max > 0.0 { min / max } else { f64::NAN })
    };
    let (dp_diff, dp_ratio) = spread(&selection);
    let (eo_diff, _) = spread(&tpr);
    let (fpr_diff, _) = spread(&fpr);
    let (pp_diff, _) = spread(&ppv);
    out.push_str(&format!(
        "demographic parity difference: {:.3} (ratio {:.3}; four-fifths rule needs ratio ≥ 0.80 — {})\n\
         equal opportunity difference (|ΔTPR|): {:.3}\n\
         equalized odds gap (max of |ΔTPR|, |ΔFPR|): {:.3}\n\
         predictive parity difference (|Δprecision|): {:.3}\n\
         (group metrics from supplied counts; small groups make these noisy)",
        dp_diff,
        dp_ratio,
        if dp_ratio >= 0.8 { "passes" } else { "FAILS" },
        eo_diff,
        eo_diff.max(fpr_diff),
        pp_diff
    ));
    ok(out, 0.95, "fairness-metrics")
}

// ----------------------------------------------------- differential privacy

/// xorshift64* PRNG — deterministic for a given seed (reproducible
/// tests/demos; NOT a cryptographic source).
struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0.max(1);
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_unit(&mut self) -> f64 {
        // uniform in (0,1), exclusive of endpoints
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// One Laplace(0, b) draw by inverse CDF.
pub fn laplace_noise(scale: f64, rng_state: &mut u64) -> f64 {
    let mut rng = XorShift64(*rng_state);
    let u = rng.next_unit() - 0.5;
    *rng_state = rng.0;
    -scale * u.signum() * (1.0 - 2.0 * u.abs()).ln()
}

fn h_dp(payload: &str) -> Option<Ans> {
    let mut value: Option<f64> = None;
    let mut epsilon: Option<f64> = None;
    let mut sensitivity = 1.0f64;
    let mut seed: u64 = 42;
    let mut count: usize = 1;
    for pair in payload.split(|c: char| c.is_whitespace() || c == ',') {
        if pair.trim().is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=')?;
        match k.trim().to_ascii_lowercase().as_str() {
            "value" => value = v.trim().parse().ok(),
            "epsilon" | "eps" => epsilon = v.trim().parse().ok(),
            "sensitivity" | "delta" => sensitivity = v.trim().parse().ok()?,
            "seed" => seed = v.trim().parse().ok()?,
            "count" | "n" => count = v.trim().parse().ok()?,
            _ => return None,
        }
    }
    let value = value?;
    let epsilon = epsilon?;
    if epsilon <= 0.0 || sensitivity < 0.0 || count == 0 || count > 100 {
        return None;
    }
    let scale = sensitivity / epsilon;
    let mut state = seed.max(1);
    let draws: Vec<String> = (0..count)
        .map(|_| {
            let noise = laplace_noise(scale, &mut state);
            format!("{:.4} (noise {:+.4})", value + noise, noise)
        })
        .collect();
    ok(
        format!(
            "Laplace mechanism: value {}, sensitivity {}, ε {} → scale b = Δ/ε = {:.4}\n\
             noisy release(s): {}\n\
             (ε-differential privacy for this single release if sensitivity is correct; \
             seeded PRNG here is for reproducibility — use a CSPRNG in production, and \
             account ε composition across releases)",
            value,
            sensitivity,
            epsilon,
            scale,
            draws.join(", ")
        ),
        0.95,
        "laplace-dp-noise",
    )
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    fn ans(q: &str) -> (String, f32, &'static str) {
        answer(q).unwrap_or_else(|| panic!("expected answer for {:?}", q))
    }
    fn contains(q: &str, needle: &str) {
        let (text, _, _) = ans(q);
        assert!(
            text.contains(needle),
            "{:?} -> {:?} missing {:?}",
            q,
            text,
            needle
        );
    }

    #[test]
    fn dispatch_requires_explicit_prefix() {
        assert!(answer("running").is_none());
        assert!(answer("what is the capital of France?").is_none());
        assert!(answer("bogus: hello").is_none());
        assert!(answer("stem:").is_none());
        assert!(answer("").is_none());
        contains("sweep-help:", "stem:");
        assert!(
            resident_bytes() > 8_192 && resident_bytes() < 262_144,
            "resident_bytes={}",
            resident_bytes()
        );
    }

    #[test]
    fn porter_known_vectors() {
        // canonical Porter test vocabulary (subset)
        let cases = [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("ties", "ti"),
            ("caress", "caress"),
            ("cats", "cat"),
            ("feed", "feed"),
            ("agreed", "agre"),
            ("plastered", "plaster"),
            ("bled", "bled"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflat"),
            ("troubled", "troubl"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("tanned", "tan"),
            ("falling", "fall"),
            ("hissing", "hiss"),
            ("fizzed", "fizz"),
            ("failing", "fail"),
            ("filing", "file"),
            ("happy", "happi"),
            ("sky", "sky"),
            ("relational", "relat"),
            ("conditional", "condit"),
            ("rational", "ration"),
            ("valenci", "valenc"),
            ("hesitanci", "hesit"),
            ("digitizer", "digit"),
            ("radicalli", "radic"),
            ("differentli", "differ"),
            ("vileli", "vile"),
            ("analogousli", "analog"),
            ("vietnamization", "vietnam"),
            ("predication", "predic"),
            ("operator", "oper"),
            ("feudalism", "feudal"),
            ("decisiveness", "decis"),
            ("hopefulness", "hope"),
            ("callousness", "callous"),
            ("formaliti", "formal"),
            ("sensitiviti", "sensit"),
            ("sensibiliti", "sensibl"),
            ("triplicate", "triplic"),
            ("formative", "form"),
            ("formalize", "formal"),
            ("electriciti", "electr"),
            ("electrical", "electr"),
            ("hopeful", "hope"),
            ("goodness", "good"),
            ("revival", "reviv"),
            ("allowance", "allow"),
            ("inference", "infer"),
            ("airliner", "airlin"),
            ("gyroscopic", "gyroscop"),
            ("adjustable", "adjust"),
            ("defensible", "defens"),
            ("irritant", "irrit"),
            ("replacement", "replac"),
            ("adjustment", "adjust"),
            ("dependent", "depend"),
            ("adoption", "adopt"),
            ("communism", "commun"),
            ("activate", "activ"),
            ("angulariti", "angular"),
            ("effective", "effect"),
            ("bowdlerize", "bowdler"),
            ("probate", "probat"),
            ("rate", "rate"),
            ("cease", "ceas"),
            ("controll", "control"),
            ("roll", "roll"),
            ("running", "run"),
            ("runs", "run"),
            ("runner", "runner"),
        ];
        for (input, expected) in cases {
            assert_eq!(porter_stem(input), expected, "stem({})", input);
        }
        contains("stem: running cats", "running -> run");
    }

    #[test]
    fn syllables_and_readability() {
        assert_eq!(count_syllables("cat"), 1);
        assert_eq!(count_syllables("hello"), 2);
        assert_eq!(count_syllables("beautiful"), 3);
        assert_eq!(count_syllables("queue"), 1);
        assert_eq!(count_syllables("table"), 2);
        assert_eq!(count_syllables("people"), 2);
        assert_eq!(count_syllables("syllable"), 3);
        assert_eq!(count_syllables("computer"), 3);
        assert_eq!(count_syllables("walked"), 1);
        assert_eq!(count_syllables("wanted"), 2);
        contains("syllables: beautiful cat", "beautiful=3");
        let easy = readability("The cat sat on the mat. The dog ran fast.").unwrap();
        let hard = readability(
            "The epistemological ramifications of phenomenological hermeneutics \
             necessitate a comprehensive reconceptualization of intersubjective \
             intentionality within contemporary philosophical discourse.",
        )
        .unwrap();
        assert!(easy.flesch_reading_ease > hard.flesch_reading_ease);
        assert!(easy.flesch_kincaid_grade < hard.flesch_kincaid_grade);
        contains(
            "readability: The cat sat on the mat. It was warm.",
            "Flesch Reading Ease",
        );
        assert!(answer("readability: hi").is_none());
    }

    #[test]
    fn pos_tagging() {
        let tagged = pos_tag("The quick brown fox jumps over the lazy dog");
        let map: HashMap<&str, &str> = tagged.iter().map(|(w, t)| (w.as_str(), *t)).collect();
        assert_eq!(map["The"], "DT");
        assert_eq!(map["quick"], "JJ");
        assert_eq!(map["brown"], "JJ");
        assert_eq!(map["over"], "IN");
        assert_eq!(map["lazy"], "JJ");
        let tagged = pos_tag("She can swim quickly");
        assert_eq!(tagged[0].1, "PRP");
        assert_eq!(tagged[1].1, "MD");
        assert_eq!(tagged[3].1, "RB");
        let tagged = pos_tag("They were running yesterday");
        assert_eq!(tagged[2].1, "VBG");
        contains("pos: The cat sat", "cat/NN");
        let tagged = pos_tag("The fox jumps");
        assert_eq!(tagged[2].1, "VBZ");
    }

    #[test]
    fn ner_gazetteer_and_patterns() {
        let ents = extract_entities(
            "Dr. Alice Smith visited Paris and New York for Google on January 5 2026, \
             spending $500 (up 12%) — contact alice@example.com or https://example.com/x",
        );
        let has = |kind: &str, surf: &str| ents.iter().any(|(s, k)| *k == kind && s.contains(surf));
        assert!(has("PERSON", "Alice Smith"), "{:?}", ents);
        assert!(has("GPE", "Paris"), "{:?}", ents);
        assert!(has("GPE", "New York"), "{:?}", ents);
        assert!(has("ORG", "Google"), "{:?}", ents);
        assert!(has("DATE", "January"), "{:?}", ents);
        assert!(has("MONEY", "$500"), "{:?}", ents);
        assert!(has("PERCENT", "12%"), "{:?}", ents);
        assert!(has("EMAIL", "alice@example.com"), "{:?}", ents);
        assert!(has("URL", "https://"), "{:?}", ents);
        let ents = extract_entities("The meeting is on 2026-12-18 at Acme Technologies");
        assert!(
            ents.iter().any(|(s, k)| *k == "DATE" && s == "2026-12-18"),
            "{:?}",
            ents
        );
        assert!(ents.iter().any(|(_, k)| *k == "ORG"), "{:?}", ents);
        contains("ner: Bob went to London", "GPE: London");
        contains("ner: the cat sat quietly", "No entities");
    }

    #[test]
    fn chunking_relations() {
        let (text, _, _) = ans("chunk: The big cat chased the small mouse in the garden");
        assert!(text.contains("[NP The big cat]"), "{}", text);
        assert!(text.contains("[VP chased]"), "{}", text);
        assert!(text.contains("nsubj(chased, cat)"), "{}", text);
        assert!(text.contains("dobj(chased, mouse)"), "{}", text);
        assert!(text.contains("prep_in(chased, garden)"), "{}", text);
        let (text, _, _) = ans("chunk: She gave the book to Mary");
        assert!(text.contains("[PP to Mary]"), "{}", text);
        assert!(text.contains("prep_to(gave, Mary)"), "{}", text);
    }

    #[test]
    fn nli_labels() {
        assert_eq!(
            nli("The cat is on the mat", "The cat is on the mat").0,
            "entailment"
        );
        assert_eq!(
            nli("The door is open", "The door is not open").0,
            "contradiction"
        );
        assert_eq!(
            nli("It is hot today", "It is cold today").0,
            "contradiction"
        );
        assert_eq!(
            nli("She bought 3 apples", "She bought 5 apples").0,
            "contradiction"
        );
        assert_eq!(
            nli("Some students passed", "All students passed").0,
            "neutral"
        );
        assert_eq!(
            nli("The cat slept all afternoon", "The stock market rose").0,
            "neutral"
        );
        contains(
            "nli: A man is sleeping ||| A man is not sleeping",
            "contradiction",
        );
    }

    #[test]
    fn stance_and_claim() {
        contains(
            "stance: the new tax ||| We strongly support the new tax; it is necessary and beneficial.",
            "in favor",
        );
        contains(
            "stance: the new tax ||| We oppose the new tax and will protest against it.",
            "against",
        );
        contains(
            "stance: the new tax ||| The committee met on Tuesday.",
            "no stance",
        );
        let (text, _, _) =
            ans("claim: Studies show the miracle drug increases lifespan by 40%. The sky is blue.");
        let first_line = text.lines().nth(1).unwrap_or("");
        assert!(first_line.contains("miracle"), "{}", text);
        assert!(text.contains("does not verify"));
    }

    #[test]
    fn emotion_lexicon() {
        contains(
            "emotion: I am so happy and joyful, what a wonderful day",
            "joy",
        );
        contains(
            "emotion: I am furious and angry about this unfair betrayal",
            "anger",
        );
        let (text, _, _) = ans("emotion: happy joyful wonderful");
        assert!(text.contains("valence +"), "{}", text);
        contains("emotion: the table is wooden", "neutral");
    }

    #[test]
    fn rhyme_and_meter() {
        contains("rhyme: cat, hat", "perfect rhyme");
        contains("rhyme: light, night", "perfect rhyme");
        contains("rhyme: cat, dog", "no rhyme");
        let (text, _, _) = ans("rhyme: cat");
        assert!(text.contains("hat"), "{}", text);
        // iambic pentameter-ish: 10 syllables
        let (text, _, _) = ans("meter: the cat sat on the mat and ate the fish / the dog ran fast");
        assert!(text.contains("10 syllables"), "{}", text);
        assert!(text.contains("rhyme scheme"), "{}", text);
        let (text, _, _) = ans("meter: twinkle twinkle little star / how i wonder what you are");
        assert!(text.contains("AA"), "{}", text);
    }

    #[test]
    fn thesaurus_and_translation() {
        contains("synonym: happy", "joyful");
        contains("antonym: hot", "cold");
        contains("hypernym: dog", "animal");
        contains("thesaurus: brave", "courageous");
        contains("synonym: zzzqqq", "not in the small built-in thesaurus");
        contains("translate-es: thank you", "gracias");
        contains("translate-es: the cat is happy", "gato");
        contains("translate-fr: good morning friend", "bonjour");
        contains("translate-fr: the dog", "chien");
        contains("translate-de: thank you", "danke");
        contains("translate-de: the house is big", "Haus");
        let (text, conf, _) = ans("translate-es: quantum entanglement zzz");
        assert!(text.contains("[?quantum]"), "{}", text);
        assert!(conf < 0.6);
    }

    #[test]
    fn cloze_qa() {
        contains(
            "cloze: The capital of France is ____. ||| London, Paris, Berlin",
            "answer: Paris",
        );
        contains("cloze: The capital of Japan is ____.", "Tokyo");
        contains("cloze: peanut butter and ____", "jelly");
        contains(
            "cloze: She ate an ____ for lunch. ||| banana, apple, sandwich",
            "apple",
        );
        let (text, conf, _) = ans("cloze: The ____ sat. ||| cat, dog, fish");
        assert!(text.contains("Declining"), "{}", text);
        assert!(conf <= 0.35);
        assert!(answer("cloze: no blank here").is_none());
    }

    #[test]
    fn code_metrics() {
        let (total, _) = cyclomatic_complexity(
            "fn f(x) { if x > 0 && x < 10 { for i in 0..x { while i > 0 { break; } } } }",
        );
        assert_eq!(total, 5); // 1 + if + && + for + while
        let (total, _) = cyclomatic_complexity("let s = \"if for while\"; // if if if\nreturn 1;");
        assert_eq!(total, 1);
        contains("cyclomatic: if a { } else if b { }", "complexity: 3");

        let (text, _, _) =
            ans("clone-hash: fn add(a, b) { return a + b; } ||| fn sum(x, y) { return x + y; }");
        assert!(
            text.contains("1.00") || text.contains("near-identical"),
            "{}",
            text
        );
        contains("clone-hash: let x = 1;", "clone hash:");

        let (text, _, _) = ans("dead-code: fn f() {\n return 1;\n println!(\"never\");\n}");
        assert!(text.contains("unreachable"), "{}", text);
        let (text, _, _) = ans("dead-code: let unused_var = 5;\nlet used = 2;\nprint(used);");
        assert!(text.contains("unused_var"), "{}", text);
        contains("dead-code: let x = 1;\nprint(x);", "No dead code");

        contains(
            "big-o: for i in a { for j in b { print(i, j); } }",
            "O(n^2)",
        );
        contains("big-o: items.sort();", "O(n log n)");
        contains("big-o: return x + 1;", "O(1)");
        contains("big-o: def fib(n):\n return fib(n-1) + fib(n-2)", "O(2^n)");
    }

    #[test]
    fn api_diff_and_semver() {
        let (text, _, _) = ans(
            "api-diff: fn read(path) -> String\nfn write(path, data) ||| \
             fn read(path) -> String\nfn write(path, data, mode)\nfn delete(path)",
        );
        assert!(text.contains("delete"), "{}", text);
        assert!(text.contains("MAJOR"), "{}", text);
        let (text, _, _) = ans("api-diff: fn a() ||| fn a()\nfn b()");
        assert!(text.contains("MINOR"), "{}", text);

        assert!(parse_semver("1.2.3").is_some());
        assert!(parse_semver("v1.2.3-alpha.1+build").is_some());
        assert!(parse_semver("1.2").is_none());
        assert!(parse_semver("01.2.3").is_none());
        assert!(parse_semver("1.2.x").is_none());
        use std::cmp::Ordering::*;
        let cmp =
            |a: &str, b: &str| semver_cmp(&parse_semver(a).unwrap(), &parse_semver(b).unwrap());
        assert_eq!(cmp("1.0.0-alpha", "1.0.0"), Less);
        assert_eq!(cmp("1.0.0-alpha", "1.0.0-alpha.1"), Less);
        assert_eq!(cmp("1.0.0-alpha.1", "1.0.0-alpha.beta"), Less);
        assert_eq!(cmp("1.0.0-beta", "1.0.0-beta.2"), Less);
        assert_eq!(cmp("1.0.0-beta.2", "1.0.0-beta.11"), Less);
        assert_eq!(cmp("1.0.0-rc.1", "1.0.0"), Less);
        assert_eq!(cmp("2.1.1", "2.1.0"), Greater);
        contains("semver: 1.2.3 -> 1.3.0", "minor");
        contains("semver: 1.2.3", "valid semver");
    }

    #[test]
    fn license_and_secret_scan() {
        contains(
            "license-scan: MIT License\n\nPermission is hereby granted, free of charge",
            "MIT",
        );
        contains("license-scan: GNU GENERAL PUBLIC LICENSE Version 3", "GPL");
        contains(
            "license-scan: SPDX-License-Identifier: Apache-2.0",
            "Apache",
        );
        contains("license-scan: hello world", "No known licence");

        let (text, _, _) = ans("secret-scan: let k = \"AKIAIOSFODNN7EXAMPLE\";");
        assert!(text.contains("AWS access key"), "{}", text);
        assert!(
            !text.contains("IOSFODNN7EXAMPLE"),
            "secret leaked: {}",
            text
        );
        contains(
            "secret-scan: password = \"hunter2hunter2\"",
            "hardcoded password",
        );
        contains("secret-scan: token = process.env.TOKEN", "No secrets");
        contains(
            "secret-scan: -----BEGIN RSA PRIVATE KEY-----",
            "private key",
        );
        contains("secret-scan: let x = 1 + 2;", "No secrets");
    }

    #[test]
    fn sql_and_regex_explain() {
        let (text, _, _) =
            ans("sql-explain: SELECT name, age FROM users WHERE age > 18 ORDER BY name LIMIT 10");
        assert!(text.contains("name, age"), "{}", text);
        assert!(text.contains("users"), "{}", text);
        assert!(text.contains("age > 18"), "{}", text);
        contains("sql-explain: DELETE FROM users", "no WHERE");
        contains("sql-explain: SELECT * FROM t WHERE x = 1", "SELECT *");
        assert!(answer("sql-explain: FROBNICATE the thing").is_none());

        let (text, _, _) = ans(r"regex-explain: ^\d{3}-\d{4}$");
        assert!(text.contains("start of string"), "{}", text);
        assert!(text.contains("digit"), "{}", text);
        assert!(text.contains("exactly 3"), "{}", text);
        assert!(text.contains("end of string"), "{}", text);
        let (text, _, _) = ans("regex-explain: /^(cat|dog)+$/i");
        assert!(text.contains("capturing group"), "{}", text);
        assert!(text.contains("case-insensitive"), "{}", text);
        assert!(answer(r"regex-explain: ([a-z").is_none());
    }

    #[test]
    fn jsonpath_subset() {
        contains(
            r#"jsonpath: $.store.book[0].title ||| {"store":{"book":[{"title":"Dune"}]}}"#,
            "\"Dune\"",
        );
        let (text, _, _) = ans(r#"jsonpath: $..price ||| {"a":{"price":3},"b":[{"price":4}]}"#);
        assert!(text.contains("2 match"), "{}", text);
        contains(r#"jsonpath: $.items[-1] ||| {"items":[1,2,3]}"#, "3");
        contains(r#"jsonpath: $.missing ||| {"a":1}"#, "matched nothing");
        contains(r#"jsonpath: $['a b'] ||| {"a b": true}"#, "true");
        assert!(answer("jsonpath: notapath ||| {}").is_none());
        assert!(answer("jsonpath: $.a ||| {broken").is_none());
    }

    #[test]
    fn csv_profiling() {
        let (text, _, _) =
            ans("csv-profile: name,age,score\nAlice,30,9.5\nBob,25,7.0\nAlice,,8.0\nCarol,35,7.0");
        assert!(text.contains("4 data row"), "{}", text);
        assert!(text.contains("age: integer"), "{}", text);
        assert!(text.contains("1 null"), "{}", text);
        assert!(text.contains("mean 30.0000"), "{}", text);
        assert!(text.contains("\"Alice\"×2"), "{}", text);
        let (text, _, _) = ans("csv-profile: a,b\\n\"x,y\",2\\n\"z\",3");
        assert!(text.contains("2 data row"), "{}", text);
        assert!(answer("csv-profile: only,header").is_none());
    }

    #[test]
    fn image_histogram_dominant_phash() {
        let (text, _, _) = ans("dominant-color: 255,0,0; 250,10,10; 0,0,255");
        assert!(text.contains("red"), "{}", text);
        let (text, _, _) = ans("image-histogram: 0; 128; 255; 255");
        assert!(text.contains("4 pixel"), "{}", text);
        assert!(text.contains("histogram"), "{}", text);

        let bright: Vec<String> = (0..64)
            .map(|i| if i < 32 { "255".into() } else { "0".into() })
            .collect();
        let dark: Vec<String> = (0..64)
            .map(|i| if i < 32 { "0".into() } else { "255".into() })
            .collect();
        let (text, _, _) = ans(&format!("phash: {}", bright.join(",")));
        assert!(text.contains("aHash:"), "{}", text);
        let (text, _, _) = ans(&format!(
            "phash: {} ||| {}",
            bright.join(","),
            bright.join(",")
        ));
        assert!(text.contains("Hamming distance: 0/64"), "{}", text);
        let (text, _, _) = ans(&format!(
            "phash: {} ||| {}",
            bright.join(","),
            dark.join(",")
        ));
        assert!(text.contains("64/64"), "{}", text);
        assert!(average_hash(&[0.0; 63]).is_none());
    }

    fn sine(freq: f64, sr: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / sr).sin())
            .collect()
    }
    fn samples_text(samples: &[f64]) -> String {
        samples
            .iter()
            .map(|s| format!("{:.4}", s))
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn audio_pitch_vad_tempo() {
        let sr = 8000.0;
        let samples = sine(440.0, sr, 4000);
        let freq = estimate_pitch(&samples, sr).expect("pitch");
        assert!((freq - 440.0).abs() < 5.0, "freq={}", freq);
        let samples = sine(220.0, sr, 4000);
        let freq = estimate_pitch(&samples, sr).expect("pitch");
        assert!((freq - 220.0).abs() < 4.0, "freq={}", freq);
        assert!(estimate_pitch(&vec![0.0; 1000], sr).is_none());
        contains(
            &format!("pitch: 8000: {}", samples_text(&sine(440.0, sr, 2000))),
            "440",
        );
        contains(
            &format!("pitch: 8000: {}", samples_text(&sine(440.0, sr, 2000))),
            "A4",
        );

        // VAD: 0.5s silence, 1s tone, 0.5s silence @ 8kHz
        let mut sig = vec![0.0; 4000];
        sig.extend(sine(300.0, sr, 8000));
        sig.extend(vec![0.0; 4000]);
        let (text, _, _) = ans(&format!("vad: 8000: {}", samples_text(&sig)));
        assert!(text.contains("0.50s"), "{}", text);
        assert!(text.contains("speech"), "{}", text);
        contains(
            &format!("vad: 8000: {}", samples_text(&vec![0.0; 8000])),
            "silence",
        );

        contains("tempo: 0.0,0.5,1.0,1.5,2.0", "120.0 BPM");
        contains("tempo: 0,1,2,3", "60.0 BPM");
    }

    #[test]
    fn palette_and_harmony() {
        contains("palette: #ff0000, #00ffff", "complementary");
        contains("palette: #ff0000, #ff4400, #ff8800", "analogous");
        contains("palette: #808080, #a0a0a0", "achromatic");
        let (text, _, _) = ans("harmony: #ff0000");
        assert!(text.contains("#00ffff"), "{}", text); // complement of red
        assert!(text.contains("triadic"), "{}", text);
        let (h, s, l) = rgb_to_hsl(255, 0, 0);
        assert!((h - 0.0).abs() < 0.1 && (s - 1.0).abs() < 0.01 && (l - 0.5).abs() < 0.01);
        assert_eq!(hsl_to_rgb(120.0, 1.0, 0.5), (0, 255, 0));
        assert_eq!(parse_hex_color("#f00"), Some((255, 0, 0)));
        assert!(parse_hex_color("#xyz").is_none());
    }

    #[test]
    fn planners_are_structured() {
        let (text, _, mech) =
            ans("react-plan: find the cheapest flight to Berlin ||| search, calculator");
        assert_eq!(mech, "react-planner");
        assert!(text.contains("Thought:"), "{}", text);
        assert!(text.contains("Action:"), "{}", text);
        assert!(text.contains("Observation"), "{}", text);
        assert!(text.contains("calculator"), "{}", text);
        let (text, _, _) = ans("tot-plan: prove the theorem");
        assert!(text.contains("beam width 2"), "{}", text);
        assert!(text.contains("prune"), "{}", text);
        let (text, _, _) = ans("debate-plan: remote work should be the default");
        assert!(text.contains("PRO"), "{}", text);
        assert!(text.contains("CON"), "{}", text);
        assert!(text.contains("[evidence needed]"), "{}", text);
    }

    #[test]
    fn pii_redaction() {
        let (redacted, counts) = redact_pii(
            "Email alice@example.com or call 555-123-4567. SSN 123-45-6789. \
             Card 4242 4242 4242 4242. Server 192.168.1.10. Order 12345 stays.",
        );
        assert!(redacted.contains("[EMAIL]"), "{}", redacted);
        assert!(redacted.contains("[PHONE]"), "{}", redacted);
        assert!(redacted.contains("[SSN]"), "{}", redacted);
        assert!(redacted.contains("[CARD]"), "{}", redacted);
        assert!(redacted.contains("[IP]"), "{}", redacted);
        assert!(redacted.contains("12345 stays"), "{}", redacted);
        assert!(!redacted.contains("alice@example.com"));
        assert_eq!(counts.len(), 5, "{:?}", counts);
        // invalid SSN area / non-Luhn number are not redacted as such
        let (redacted, _) = redact_pii("code 666-45-6789 and number 4242424242424241");
        assert!(redacted.contains("666-45-6789"), "{}", redacted);
        contains("pii-redact: reach me at bob@test.org", "[EMAIL]");
    }

    #[test]
    fn fairness_metrics() {
        // A: sel 50/100=0.5 TPR 40/50=0.8 ; B: sel 25/100=0.25 TPR 20/40=0.5
        let (text, _, _) = ans("fairness: A: tp=40 fp=10 tn=40 fn=10; B: tp=20 fp=5 tn=55 fn=20");
        assert!(
            text.contains("demographic parity difference: 0.250"),
            "{}",
            text
        );
        assert!(text.contains("FAILS"), "{}", text);
        assert!(text.contains("equal opportunity difference"), "{}", text);
        let (text, _, _) = ans("fairness: A: tp=40 fp=10 tn=40 fn=10; B: tp=40 fp=10 tn=40 fn=10");
        assert!(text.contains("difference: 0.000"), "{}", text);
        assert!(text.contains("passes"), "{}", text);
        assert!(answer("fairness: A: tp=1 fp=1 tn=1 fn=1").is_none());
    }

    #[test]
    fn laplace_dp_noise() {
        // deterministic for a seed, different across seeds
        let mut s1 = 42u64;
        let mut s2 = 42u64;
        let mut s3 = 7u64;
        assert_eq!(laplace_noise(1.0, &mut s1), laplace_noise(1.0, &mut s2));
        assert_ne!(laplace_noise(1.0, &mut s1), laplace_noise(1.0, &mut s3));
        // distribution sanity: mean ~0, variance ~2b^2 for b=2
        let mut state = 12345u64;
        let draws: Vec<f64> = (0..20_000)
            .map(|_| laplace_noise(2.0, &mut state))
            .collect();
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let var = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!(mean.abs() < 0.1, "mean={}", mean);
        assert!((var - 8.0).abs() < 1.5, "var={}", var);
        contains(
            "dp-noise: value=100 epsilon=1 sensitivity=1 seed=42",
            "scale b",
        );
        contains(
            "dp-noise: value=100 epsilon=0.5 sensitivity=2 seed=42 count=3",
            "ε",
        );
        assert!(answer("dp-noise: value=100 epsilon=0").is_none());
        assert!(answer("dp-noise: epsilon=1").is_none());
    }

    #[test]
    fn confidence_and_mechanism_shape() {
        for q in [
            "stem: running",
            "pos: The cat sat",
            "ner: Paris",
            "emotion: happy",
            "rhyme: cat, hat",
            "synonym: happy",
            "translate-es: hello",
            "cyclomatic: if a {}",
            "semver: 1.0.0",
            "palette: #ff0000, #00ff00",
            "pii-redact: a@b.com",
            "dp-noise: value=1 epsilon=1",
        ] {
            let (_, conf, mech) = ans(q);
            assert!((0.0..=0.99).contains(&conf), "{} conf {}", q, conf);
            assert!(!mech.is_empty());
        }
    }
}
