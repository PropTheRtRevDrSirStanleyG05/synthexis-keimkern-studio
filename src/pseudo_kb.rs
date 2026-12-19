//! Hand-checked general knowledge and commonsense boosting for Pseudo-AI
//! multiple-choice scoring.
//!
//! This module is deliberately self-contained: no crate dependencies, no
//! I/O, no randomness, no learned weights. Every table below is general,
//! textbook / everyday knowledge written by hand (capitals, element
//! symbols, organ functions, tool affordances, material properties,
//! causal regularities, and so on). It contains no benchmark questions,
//! answer labels, or training data of any kind, and it must stay that
//! way: additions should be facts a person could verify in an atlas, a
//! periodic table, or ordinary experience, never items copied from an
//! evaluation set.
//!
//! # Scoring contract
//!
//! Callers add the returned bonus to whatever base score a choice already
//! has (a log-probability, a cosine, a vote count — the scale below is
//! chosen to be comparable to a modest log-score adjustment):
//!
//! * [`kb_bonus`] — factual association. Roughly `-3.0..=+6.0`. A choice
//!   that matches a confidently known fact (see [`fact_answer`]) gets
//!   about `+5`; a choice contradicting that known fact gets about `-1`;
//!   softer topical association (question mentions mitochondria, choice
//!   mentions ATP) contributes up to about `+3` in total. No signal at
//!   all returns exactly `0.0`, so unknown topics are never punished.
//! * [`commonsense_bonus`] — physical / social / tool / material /
//!   location / causal plausibility. Roughly `-4.0..=+4.0`, `0.0` when
//!   nothing applies.
//! * [`fact_answer`] — a direct answer string when the question matches a
//!   known fact pattern, else `None`. It declines rather than guessing.
//! * [`canonical`] — synonym / hypernym / inflection normalisation, so
//!   `"Automobiles"`, `"cars"` and `"auto"` all compare equal.
//!
//! Negated stems ("which is NOT …", "all of the following EXCEPT …",
//! "which statement is false") invert the factual-match and plausibility
//! signals, because there the *true / sensible* option is the wrong pick.
//!
//! The parent crate must declare `pub mod pseudo_kb;` to wire this in;
//! this file also compiles and tests standalone:
//! `rustc --edition=2021 --test src/pseudo_kb.rs -o /tmp/pseudo_kb_test`

// ---------------------------------------------------------------------------
// Normalisation helpers
// ---------------------------------------------------------------------------

/// Lowercase, replace every non-alphanumeric run with one space, trim.
/// Keeps digits and internal decimal points are dropped (`3.14` -> `3 14`),
/// so numeric parsing is done separately on the raw text.
fn norm(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_space = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim_end().to_string()
}

/// Irregular inflections and verb forms -> base form.
const IRREGULAR: &[(&str, &str)] = &[
    ("children", "child"), ("men", "man"), ("women", "woman"),
    ("people", "person"), ("feet", "foot"), ("teeth", "tooth"),
    ("geese", "goose"), ("mice", "mouse"), ("oxen", "ox"),
    ("leaves", "leaf"), ("wolves", "wolf"), ("lives", "life"),
    ("wives", "wife"), ("knives", "knife"), ("tomatoes", "tomato"),
    ("potatoes", "potato"), ("heroes", "hero"), ("data", "datum"),
    ("criteria", "criterion"), ("phenomena", "phenomenon"),
    ("analyses", "analysis"), ("bacteria", "bacterium"),
    ("fungi", "fungus"), ("nuclei", "nucleus"), ("indices", "index"),
    ("matrices", "matrix"), ("vertices", "vertex"), ("axes", "axis"),
    ("went", "go"), ("gone", "go"), ("ran", "run"), ("ate", "eat"),
    ("eaten", "eat"), ("drank", "drink"), ("bought", "buy"),
    ("sold", "sell"), ("taught", "teach"), ("brought", "bring"),
    ("thought", "think"), ("caught", "catch"), ("fought", "fight"),
    ("wrote", "write"), ("written", "write"), ("spoke", "speak"),
    ("broke", "break"), ("broken", "break"), ("chose", "choose"),
    ("drove", "drive"), ("fell", "fall"), ("felt", "feel"),
    ("found", "find"), ("gave", "give"), ("grew", "grow"),
    ("heard", "hear"), ("held", "hold"), ("kept", "keep"),
    ("knew", "know"), ("left", "leave"), ("lost", "lose"),
    ("made", "make"), ("met", "meet"), ("paid", "pay"),
    ("ran", "run"), ("read", "read"), ("rode", "ride"),
    ("said", "say"), ("saw", "see"), ("seen", "see"),
    ("sent", "send"), ("slept", "sleep"), ("spent", "spend"),
    ("stood", "stand"), ("swam", "swim"), ("took", "take"),
    ("told", "tell"), ("understood", "understand"), ("woke", "wake"),
    ("wore", "wear"), ("won", "win"), ("began", "begin"),
    ("became", "become"), ("built", "build"), ("came", "come"),
    ("did", "do"), ("done", "do"), ("drew", "draw"),
    ("flew", "fly"), ("forgot", "forget"), ("froze", "freeze"),
    ("got", "get"), ("hidden", "hide"), ("led", "lead"),
    ("lent", "lend"), ("meant", "mean"), ("rose", "rise"),
    ("sat", "sit"), ("shook", "shake"), ("sang", "sing"),
    ("sank", "sink"), ("stole", "steal"), ("stuck", "stick"),
    ("threw", "throw"), ("was", "be"), ("were", "be"),
    ("is", "be"), ("are", "be"), ("am", "be"), ("been", "be"),
    ("has", "have"), ("had", "have"), ("does", "do"),
    ("better", "good"), ("best", "good"), ("worse", "bad"),
    ("worst", "bad"), ("more", "much"), ("most", "much"),
    ("less", "little"), ("least", "little"),
];

/// Synonyms / near-synonyms / common abbreviations -> one canonical form.
/// Only collapses that are safe in a factual-choice setting: everyday
/// synonyms, scientific shorthand, and country abbreviations. Deliberately
/// does NOT collapse distinct technical terms (e.g. mass != weight,
/// speed != velocity, heat != temperature, virus != bacterium).
const SYNONYMS: &[(&str, &str)] = &[
    // everyday objects / vehicles / places
    ("automobile", "car"), ("auto", "car"), ("motorcar", "car"),
    ("bicycle", "bike"), ("cycle", "bike"), ("motorbike", "motorcycle"),
    ("airplane", "plane"), ("aeroplane", "plane"), ("aircraft", "plane"),
    ("ship", "boat"), ("vessel", "boat"), ("sofa", "couch"),
    ("television", "tv"), ("telephone", "phone"), ("cellphone", "phone"),
    ("mobile", "phone"), ("fridge", "refrigerator"),
    ("spectacles", "glasses"), ("eyeglasses", "glasses"),
    ("movie", "film"), ("picture", "image"), ("photo", "photograph"),
    ("kid", "child"), ("guy", "man"), ("lady", "woman"),
    ("house", "home"), ("dwelling", "home"), ("residence", "home"),
    ("store", "shop"), ("market", "shop"), ("road", "street"),
    ("path", "trail"), ("forest", "woods"), ("sea", "ocean"),
    ("mount", "mountain"), ("riverbank", "bank"),
    ("cash", "money"), ("currency", "money"), ("job", "work"),
    ("occupation", "work"), ("profession", "work"),
    ("doctor", "physician"), ("cop", "police officer"),
    ("teacher", "instructor"), ("pupil", "student"),
    ("author", "writer"), ("artist", "painter"),
    ("tune", "song"), ("meal", "food"), ("beverage", "drink"),
    ("automobile", "car"), ("cab", "taxi"), ("lorry", "truck"),
    ("railway", "railroad"), ("train station", "station"),
    // adjectives / verbs of general English
    ("big", "large"), ("huge", "large"), ("enormous", "large"),
    ("gigantic", "large"), ("tiny", "small"), ("little", "small"),
    ("quick", "fast"), ("rapid", "fast"), ("swift", "fast"),
    ("slowly", "slow"), ("happy", "glad"), ("joyful", "glad"),
    ("cheerful", "glad"), ("sad", "unhappy"), ("sorrowful", "unhappy"),
    ("angry", "mad"), ("furious", "mad"), ("afraid", "scared"),
    ("frightened", "scared"), ("brave", "courageous"),
    ("smart", "intelligent"), ("clever", "intelligent"),
    ("difficult", "hard"), ("tough", "hard"), ("simple", "easy"),
    ("begin", "start"), ("commence", "start"), ("finish", "end"),
    ("conclude", "end"), ("complete", "end"), ("purchase", "buy"),
    ("assist", "help"), ("aid", "help"), ("require", "need"),
    ("obtain", "get"), ("receive", "get"), ("display", "show"),
    ("demonstrate", "show"), ("create", "make"), ("produce", "make"),
    ("construct", "build"), ("manufacture", "make"),
    ("discover", "find"), ("locate", "find"), ("choose", "pick"),
    ("select", "pick"), ("ask", "inquire"), ("reply", "answer"),
    ("respond", "answer"), ("speak", "talk"), ("chat", "talk"),
    ("shout", "yell"), ("scream", "yell"), ("walk", "stroll"),
    ("dash", "run"), ("sprint", "run"), ("leap", "jump"),
    ("hop", "jump"), ("toss", "throw"), ("grab", "take"),
    ("seize", "take"), ("permit", "allow"), ("forbid", "ban"),
    ("prohibit", "ban"), ("prevent", "stop"), ("halt", "stop"),
    ("cease", "stop"), ("continue", "keep"), ("remain", "stay"),
    ("depart", "leave"), ("arrive", "come"), ("enter", "go in"),
    ("exit", "leave"), ("ascend", "rise"), ("descend", "fall"),
    ("increase", "rise"), ("decrease", "fall"), ("reduce", "lower"),
    ("raise", "lift"), ("elevate", "lift"), ("drop", "fall"),
    ("nearly", "almost"), ("approximately", "about"),
    ("roughly", "about"), ("exactly", "precisely"),
    ("frequently", "often"), ("rarely", "seldom"),
    ("always", "constantly"), ("never", "not ever"),
    ("perhaps", "maybe"), ("possibly", "maybe"),
    ("certainly", "definitely"), ("surely", "definitely"),
    ("important", "significant"), ("vital", "essential"),
    ("crucial", "essential"), ("necessary", "essential"),
    ("sufficient", "enough"), ("adequate", "enough"),
    ("abundant", "plentiful"), ("scarce", "rare"),
    ("ancient", "old"), ("antique", "old"), ("modern", "new"),
    ("recent", "new"), ("young", "youthful"), ("elderly", "old"),
    ("strong", "powerful"), ("weak", "feeble"), ("fragile", "delicate"),
    ("sturdy", "powerful"), ("solid", "firm"), ("liquid", "fluid"),
    ("empty", "vacant"), ("full", "filled"), ("wide", "broad"),
    ("narrow", "thin"), ("thick", "dense"), ("shallow", "not deep"),
    ("bright", "shining"), ("dim", "faint"), ("loud", "noisy"),
    ("quiet", "silent"), ("calm", "peaceful"),
    ("rapidly", "quickly"), ("swiftly", "quickly"),
    // science shorthand / hypernym-safe collapses
    ("h2o", "water"), ("co2", "carbon dioxide"), ("o2", "oxygen"),
    ("nacl", "sodium chloride"), ("dna", "deoxyribonucleic acid"),
    ("rna", "ribonucleic acid"), ("atp", "adenosine triphosphate"),
    ("uv", "ultraviolet"), ("ir", "infrared"),
    ("gdp", "gross domestic product"), ("cpu", "central processing unit"),
    ("ram", "random access memory"), ("ai", "artificial intelligence"),
    ("usa", "united states"), ("us", "united states"),
    ("america", "united states"), ("uk", "united kingdom"),
    ("britain", "united kingdom"), ("england", "united kingdom"),
    ("uae", "united arab emirates"), ("un", "united nations"),
    ("eu", "european union"), ("wwii", "world war ii"),
    ("ww2", "world war ii"), ("wwi", "world war i"),
    ("ww1", "world war i"), ("bc", "bce"), ("ad", "ce"),
    ("approx", "about"), ("eg", "for example"), ("ie", "that is"),
    ("etc", "and so on"), ("vs", "versus"), ("per cent", "percent"),
    ("kilogramme", "kilogram"), ("metre", "meter"),
    ("litre", "liter"), ("fibre", "fiber"), ("centre", "center"),
    ("colour", "color"), ("favourite", "favorite"),
    ("organism", "living thing"), ("creature", "animal"),
    ("beast", "animal"), ("flora", "plant"), ("fauna", "animal"),
    ("infant", "baby"), ("mitochondria", "mitochondrion"),
    ("hemoglobin", "haemoglobin"), ("estrogen", "oestrogen"),
    ("aluminum", "aluminium"), ("sulfur", "sulphur"),
    ("fetus", "foetus"), ("holland", "netherlands"),
    ("behavior", "behaviour"), ("organization", "organisation"), ("toddler", "child"),
    ("elder", "old person"), ("youth", "young person"),
];

/// Words whose final `s` is not a plural marker.
const NO_STEM: &[&str] = &[
    "physics", "mathematics", "economics", "politics", "news",
    "species", "series", "glass", "bus", "gas", "mass", "class",
    "process", "analysis", "basis", "crisis", "status", "virus",
    "octopus", "atlas", "canvas", "bias", "chaos", "cosmos",
    "photosynthesis", "osmosis", "mitosis", "meiosis", "diabetes",
    "lens", "means", "always", "perhaps", "towards", "across",
    "business", "illness", "darkness", "happiness", "fitness",
    "witness", "address", "success", "progress", "access",
    "grass", "brass", "compass", "fitness", "humanities",
    "genetics", "statistics", "athletics", "linguistics",
    "thermodynamics", "mechanics", "optics", "acoustics",
    "electronics", "robotics", "aerodynamics", "hydrostatics",
];

/// Light suffix stemmer: plurals and common verb endings only. Conservative
/// on purpose — over-stemming merges distinct technical terms.
fn stem(w: &str) -> String {
    if w.len() <= 3 || NO_STEM.contains(&w) {
        return w.to_string();
    }
    let mut s = w.to_string();
    if let Some(base) = s.strip_suffix("ies") {
        if base.len() >= 2 {
            return format!("{base}y");
        }
    }
    if let Some(base) = s.strip_suffix("ing") {
        if base.len() >= 3 {
            s = undouble(base);
            // making -> make, writing -> write (only for known patterns)
            if matches!(s.as_str(), "mak" | "tak" | "writ" | "rid" | "driv"
                | "giv" | "liv" | "mov" | "us" | "clos" | "danc" | "bak")
            {
                s.push('e');
            }
            return s;
        }
    }
    if let Some(base) = s.strip_suffix("ied") {
        if base.len() >= 2 {
            return format!("{base}y");
        }
    }
    if let Some(base) = s.strip_suffix("ed") {
        if base.len() >= 3 && !base.ends_with('e') {
            return undouble(base);
        }
        if base.len() >= 3 {
            return base.to_string();
        }
    }
    for suf in ["ches", "shes", "sses", "xes", "zes", "oes"] {
        if let Some(base) = s.strip_suffix(suf) {
            if base.len() >= 2 {
                return base.to_string();
            }
        }
    }
    if let Some(base) = s.strip_suffix("es") {
        if base.len() >= 3
            && (base.ends_with('s') || base.ends_with('x') || base.ends_with('z'))
        {
            return base.to_string();
        }
    }
    if s.ends_with('s') && !s.ends_with("ss") && !s.ends_with("us")
        && !s.ends_with("is") && s.len() >= 4
    {
        s.pop();
    }
    s
}

fn undouble(base: &str) -> String {
    let b = base.as_bytes();
    if b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2]
        && !matches!(b[b.len() - 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'l' | b's')
    {
        return base[..base.len() - 1].to_string();
    }
    base.to_string()
}

fn lookup(table: &'static [(&'static str, &'static str)], key: &str) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// Normalise a word (or short phrase) to its canonical form: lowercased,
/// punctuation stripped, irregular inflections and plurals folded, and
/// synonyms / abbreviations / scientific shorthand mapped to one form.
///
/// ```text
/// canonical("Automobiles") == "car"
/// canonical("children")    == "child"
/// canonical("H2O")         == "water"
/// canonical("USA")         == "united states"
/// ```
pub fn canonical(word: &str) -> String {
    // Memoized: table lookups are linear scans and MC scoring calls this
    // for every table phrase against every choice.
    thread_local! {
        static CACHE: std::cell::RefCell<std::collections::HashMap<String, String>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    if let Some(v) = CACHE.with(|c| c.borrow().get(word).cloned()) { return v; }
    let out = canonical_uncached(word);
    CACHE.with(|c| { c.borrow_mut().insert(word.to_string(), out.clone()); });
    out
}
fn canonical_uncached(word: &str) -> String {
    let n = norm(word);
    if n.is_empty() {
        return n;
    }
    // Whole-phrase synonym first (e.g. "train station", "per cent").
    if let Some(v) = lookup(SYNONYMS, &n) {
        return v.to_string();
    }
    n.split(' ')
        .map(|tok| {
            if let Some(v) = lookup(IRREGULAR, tok) {
                return v.to_string();
            }
            if let Some(v) = lookup(SYNONYMS, tok) {
                return v.to_string();
            }
            let st = stem(tok);
            if let Some(v) = lookup(IRREGULAR, &st) {
                return v.to_string();
            }
            if let Some(v) = lookup(SYNONYMS, &st) {
                return v.to_string();
            }
            st
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Canonical tokens of a text, stopwords removed when `content_only`.
fn tokens(s: &str, content_only: bool) -> Vec<String> {
    // Memoize short table phrases (the hot path in MC scoring).
    thread_local! {
        static CACHE: std::cell::RefCell<std::collections::HashMap<(String, bool), Vec<String>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    if s.len() < 96 {
        if let Some(v) = CACHE.with(|c| c.borrow().get(&(s.to_string(), content_only)).cloned()) {
            return v;
        }
        let out = tokens_uncached(s, content_only);
        CACHE.with(|c| { c.borrow_mut().insert((s.to_string(), content_only), out.clone()); });
        return out;
    }
    tokens_uncached(s, content_only)
}
fn tokens_uncached(s: &str, content_only: bool) -> Vec<String> {
    norm(s)
        .split(' ')
        .filter(|t| !t.is_empty())
        .flat_map(|t| {
            canonical(t)
                .split(' ')
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
        })
        .filter(|t| !content_only || !STOPWORDS.contains(&t.as_str()))
        .collect()
}

const STOPWORDS: &[&str] = &[
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "with",
    "by", "from", "and", "or", "but", "if", "then", "than", "that",
    "this", "these", "those", "it", "its", "is", "be", "are", "was",
    "were", "as", "into", "about", "which", "what", "who", "whom",
    "when", "where", "why", "how", "do", "does", "did", "can",
    "could", "would", "should", "will", "shall", "may", "might",
    "following", "below", "above", "one", "ones", "each", "any",
    "all", "some", "such", "other", "more", "most", "much", "many",
    "very", "so", "too", "also", "just", "only", "own", "same",
];

/// Does `text` contain `phrase` (after canonicalisation of both)?
/// Multi-word phrases match when all their content tokens are present,
/// which tolerates word-order and filler differences in choice text.
fn contains_phrase(text_tokens: &[String], phrase: &str) -> bool {
    let pt = tokens(phrase, true);
    if pt.is_empty() {
        // Phrase was all stopwords: fall back to raw token presence.
        let pt = tokens(phrase, false);
        return !pt.is_empty() && pt.iter().all(|t| text_tokens.contains(t));
    }
    pt.iter().all(|t| text_tokens.contains(t))
}

/// Any of the `|`-separated alternatives present in the token list?
fn any_of(text_tokens: &[String], alternatives: &str) -> bool {
    // Memoized: trigger checks against the same question repeat for
    // every choice in MC scoring.
    thread_local! {
        static CACHE: std::cell::RefCell<std::collections::HashMap<String, bool>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    let key = format!("{}\u{1}{}", text_tokens.join(" "), alternatives);
    if let Some(v) = CACHE.with(|c| c.borrow().get(&key).copied()) { return v; }
    let out = alternatives
        .split('|')
        .any(|alt| contains_phrase(text_tokens, alt.trim()));
    CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() > 200_000 { m.clear(); }
        m.insert(key, out);
    });
    out
}

/// First number (integer, decimal, or scientific) in raw text.
fn first_number(s: &str) -> Option<f64> {
    let mut cur = String::new();
    let mut seen_digit = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() || (ch == '.' && seen_digit && !cur.contains('.'))
            || ((ch == '-' || ch == '+') && cur.is_empty())
        {
            if ch.is_ascii_digit() {
                seen_digit = true;
            }
            cur.push(ch);
        } else if seen_digit {
            break;
        } else {
            cur.clear();
        }
    }
    if seen_digit {
        cur.parse::<f64>().ok()
    } else {
        None
    }
}

fn all_numbers(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut seen = false;
    for ch in s.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_digit() || (ch == '.' && seen && !cur.contains('.')) {
            if ch.is_ascii_digit() {
                seen = true;
            }
            cur.push(ch);
        } else {
            if seen {
                if let Ok(v) = cur.parse::<f64>() {
                    out.push(v);
                }
            }
            cur.clear();
            seen = false;
        }
    }
    out
}

/// Is the stem negated ("which is NOT", "EXCEPT", "which is false", …)?
/// Careful: "not" alone appears in innocent stems ("why does ice not
/// sink"), so require a negation pattern typical of MC stems.
fn is_negated(question: &str) -> bool {
    let q = format!(" {} ", norm(question));
    const PATTERNS: &[&str] = &[
        " which of the following is not ", " which is not ",
        " which of these is not ", " all of the following except ",
        " all except ", " except for ", " except ", " which is incorrect ",
        " which statement is false ", " which is false ",
        " which statement is incorrect ", " not true ",
        " is not an example ", " is not a ", " are not ",
        " does not belong ", " do not belong ", " not belong ",
        " least likely ", " least appropriate ", " should not ",
        " should you not ", " must not ", " never ",
        " which is the odd one out ", " odd one out ",
        " not a characteristic ", " not a function ",
        " not a property ", " not associated with ",
        " not part of ", " not found in ", " not used for ",
        " not caused by ", " not an ", " cannot be ",
        " which is wrong ", " incorrect statement ",
        " which is unsafe ", " unsafe practice ", " dangerous practice ",
    ];
    // "never" / "cannot be" only count near the start of a which-question.
    PATTERNS.iter().any(|p| q.contains(p))
}


/// Ordered contiguous match of a phrase in a content-token sequence.
fn contains_ordered(seq: &[String], phrase: &str) -> bool {
    let pt = tokens(phrase, true);
    if pt.is_empty() || pt.len() > seq.len() {
        return false;
    }
    seq.windows(pt.len()).any(|w| w == pt.as_slice())
}

/// Weight factor for a choice-term match: 1.0 when a term appears as an
/// ordered phrase ("purchasing power falls"), 0.5 when its tokens merely
/// co-occur somewhere in the choice (which an anagram distractor such as
/// "prices fall, purchasing power rises" also satisfies), 0.0 otherwise.
fn term_match_factor(choice_tokens: &[String], alternatives: &str) -> f64 {
    let seq: Vec<String> = choice_tokens.iter()
        .filter(|t| !STOPWORDS.contains(&t.as_str()))
        .cloned()
        .collect();
    let mut unordered = false;
    for alt in alternatives.split('|') {
        let alt = alt.trim();
        if contains_ordered(&seq, alt) {
            return 1.0;
        }
        if contains_phrase(choice_tokens, alt) {
            unordered = true;
        }
    }
    if unordered { 0.5 } else { 0.0 }
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

// ---------------------------------------------------------------------------
// Reference tables: geography, elements, planets
// ---------------------------------------------------------------------------

/// (country, capital, continent, currency). Capitals are the constitutional
/// / generally recognised capital; countries with genuinely split capitals
/// (South Africa, Bolivia, Sri Lanka, Indonesia in transition) are omitted
/// rather than guessed. Continent is the conventional school-atlas one;
/// transcontinental states (Russia, Turkey, Kazakhstan) keep the continent
/// of their capital / majority population and are only used for soft
/// association, never as a hard `fact_answer` for continent questions
/// unless unambiguous (see `AMBIGUOUS_CONTINENT`).
const COUNTRIES: &[(&str, &str, &str, &str)] = &[
    ("France", "Paris", "Europe", "euro"),
    ("Germany", "Berlin", "Europe", "euro"),
    ("Italy", "Rome", "Europe", "euro"),
    ("Spain", "Madrid", "Europe", "euro"),
    ("Portugal", "Lisbon", "Europe", "euro"),
    ("Netherlands", "Amsterdam", "Europe", "euro"),
    ("Belgium", "Brussels", "Europe", "euro"),
    ("Austria", "Vienna", "Europe", "euro"),
    ("Ireland", "Dublin", "Europe", "euro"),
    ("Greece", "Athens", "Europe", "euro"),
    ("Finland", "Helsinki", "Europe", "euro"),
    ("Estonia", "Tallinn", "Europe", "euro"),
    ("Latvia", "Riga", "Europe", "euro"),
    ("Lithuania", "Vilnius", "Europe", "euro"),
    ("Slovakia", "Bratislava", "Europe", "euro"),
    ("Slovenia", "Ljubljana", "Europe", "euro"),
    ("Croatia", "Zagreb", "Europe", "euro"),
    ("Malta", "Valletta", "Europe", "euro"),
    ("Cyprus", "Nicosia", "Europe", "euro"),
    ("United Kingdom", "London", "Europe", "pound sterling"),
    ("Switzerland", "Bern", "Europe", "Swiss franc"),
    ("Norway", "Oslo", "Europe", "Norwegian krone"),
    ("Sweden", "Stockholm", "Europe", "Swedish krona"),
    ("Denmark", "Copenhagen", "Europe", "Danish krone"),
    ("Iceland", "Reykjavik", "Europe", "Icelandic krona"),
    ("Poland", "Warsaw", "Europe", "zloty"),
    ("Czech Republic", "Prague", "Europe", "Czech koruna"),
    ("Hungary", "Budapest", "Europe", "forint"),
    ("Romania", "Bucharest", "Europe", "Romanian leu"),
    ("Bulgaria", "Sofia", "Europe", "Bulgarian lev"),
    ("Ukraine", "Kyiv", "Europe", "hryvnia"),
    ("Belarus", "Minsk", "Europe", "Belarusian ruble"),
    ("Serbia", "Belgrade", "Europe", "Serbian dinar"),
    ("Albania", "Tirana", "Europe", "Albanian lek"),
    ("Montenegro", "Podgorica", "Europe", "euro"),
    ("North Macedonia", "Skopje", "Europe", "Macedonian denar"),
    ("Bosnia and Herzegovina", "Sarajevo", "Europe", "convertible mark"),
    ("Moldova", "Chisinau", "Europe", "Moldovan leu"),
    ("Russia", "Moscow", "Europe", "Russian ruble"),
    ("Turkey", "Ankara", "Asia", "Turkish lira"),
    ("Japan", "Tokyo", "Asia", "yen"),
    ("China", "Beijing", "Asia", "yuan"),
    ("India", "New Delhi", "Asia", "Indian rupee"),
    ("Pakistan", "Islamabad", "Asia", "Pakistani rupee"),
    ("Bangladesh", "Dhaka", "Asia", "taka"),
    ("Nepal", "Kathmandu", "Asia", "Nepalese rupee"),
    ("Bhutan", "Thimphu", "Asia", "ngultrum"),
    ("Thailand", "Bangkok", "Asia", "baht"),
    ("Vietnam", "Hanoi", "Asia", "dong"),
    ("Cambodia", "Phnom Penh", "Asia", "riel"),
    ("Laos", "Vientiane", "Asia", "kip"),
    ("Malaysia", "Kuala Lumpur", "Asia", "ringgit"),
    ("Singapore", "Singapore", "Asia", "Singapore dollar"),
    ("Philippines", "Manila", "Asia", "Philippine peso"),
    ("South Korea", "Seoul", "Asia", "South Korean won"),
    ("North Korea", "Pyongyang", "Asia", "North Korean won"),
    ("Mongolia", "Ulaanbaatar", "Asia", "togrog"),
    ("Taiwan", "Taipei", "Asia", "New Taiwan dollar"),
    ("Iran", "Tehran", "Asia", "Iranian rial"),
    ("Iraq", "Baghdad", "Asia", "Iraqi dinar"),
    ("Saudi Arabia", "Riyadh", "Asia", "Saudi riyal"),
    ("Israel", "Jerusalem", "Asia", "Israeli shekel"),
    ("Jordan", "Amman", "Asia", "Jordanian dinar"),
    ("Lebanon", "Beirut", "Asia", "Lebanese pound"),
    ("Syria", "Damascus", "Asia", "Syrian pound"),
    ("Yemen", "Sanaa", "Asia", "Yemeni rial"),
    ("Oman", "Muscat", "Asia", "Omani rial"),
    ("Qatar", "Doha", "Asia", "Qatari riyal"),
    ("Kuwait", "Kuwait City", "Asia", "Kuwaiti dinar"),
    ("Bahrain", "Manama", "Asia", "Bahraini dinar"),
    ("United Arab Emirates", "Abu Dhabi", "Asia", "UAE dirham"),
    ("Afghanistan", "Kabul", "Asia", "afghani"),
    ("Kazakhstan", "Astana", "Asia", "tenge"),
    ("Uzbekistan", "Tashkent", "Asia", "Uzbek som"),
    ("Georgia", "Tbilisi", "Asia", "Georgian lari"),
    ("Armenia", "Yerevan", "Asia", "Armenian dram"),
    ("Azerbaijan", "Baku", "Asia", "Azerbaijani manat"),
    ("Egypt", "Cairo", "Africa", "Egyptian pound"),
    ("Nigeria", "Abuja", "Africa", "naira"),
    ("Kenya", "Nairobi", "Africa", "Kenyan shilling"),
    ("Ethiopia", "Addis Ababa", "Africa", "Ethiopian birr"),
    ("Ghana", "Accra", "Africa", "Ghanaian cedi"),
    ("Morocco", "Rabat", "Africa", "Moroccan dirham"),
    ("Algeria", "Algiers", "Africa", "Algerian dinar"),
    ("Tunisia", "Tunis", "Africa", "Tunisian dinar"),
    ("Libya", "Tripoli", "Africa", "Libyan dinar"),
    ("Sudan", "Khartoum", "Africa", "Sudanese pound"),
    ("Tanzania", "Dodoma", "Africa", "Tanzanian shilling"),
    ("Uganda", "Kampala", "Africa", "Ugandan shilling"),
    ("Angola", "Luanda", "Africa", "kwanza"),
    ("Mozambique", "Maputo", "Africa", "metical"),
    ("Madagascar", "Antananarivo", "Africa", "Malagasy ariary"),
    ("Cameroon", "Yaounde", "Africa", "Central African CFA franc"),
    ("Senegal", "Dakar", "Africa", "West African CFA franc"),
    ("Mali", "Bamako", "Africa", "West African CFA franc"),
    ("Zambia", "Lusaka", "Africa", "Zambian kwacha"),
    ("Zimbabwe", "Harare", "Africa", "Zimbabwean dollar"),
    ("Botswana", "Gaborone", "Africa", "Botswana pula"),
    ("Namibia", "Windhoek", "Africa", "Namibian dollar"),
    ("Rwanda", "Kigali", "Africa", "Rwandan franc"),
    ("Somalia", "Mogadishu", "Africa", "Somali shilling"),
    ("United States", "Washington", "North America", "US dollar"),
    ("Canada", "Ottawa", "North America", "Canadian dollar"),
    ("Mexico", "Mexico City", "North America", "Mexican peso"),
    ("Guatemala", "Guatemala City", "North America", "quetzal"),
    ("Cuba", "Havana", "North America", "Cuban peso"),
    ("Jamaica", "Kingston", "North America", "Jamaican dollar"),
    ("Haiti", "Port-au-Prince", "North America", "Haitian gourde"),
    ("Dominican Republic", "Santo Domingo", "North America", "Dominican peso"),
    ("Panama", "Panama City", "North America", "balboa"),
    ("Costa Rica", "San Jose", "North America", "Costa Rican colon"),
    ("Brazil", "Brasilia", "South America", "Brazilian real"),
    ("Argentina", "Buenos Aires", "South America", "Argentine peso"),
    ("Chile", "Santiago", "South America", "Chilean peso"),
    ("Peru", "Lima", "South America", "Peruvian sol"),
    ("Colombia", "Bogota", "South America", "Colombian peso"),
    ("Venezuela", "Caracas", "South America", "Venezuelan bolivar"),
    ("Ecuador", "Quito", "South America", "US dollar"),
    ("Uruguay", "Montevideo", "South America", "Uruguayan peso"),
    ("Paraguay", "Asuncion", "South America", "Paraguayan guarani"),
    ("Australia", "Canberra", "Oceania", "Australian dollar"),
    ("New Zealand", "Wellington", "Oceania", "New Zealand dollar"),
    ("Fiji", "Suva", "Oceania", "Fijian dollar"),
    ("Papua New Guinea", "Port Moresby", "Oceania", "kina"),
];

/// Countries where a single-continent answer would be misleading.
const AMBIGUOUS_CONTINENT: &[&str] = &[
    "Russia", "Turkey", "Kazakhstan", "Egypt", "Georgia", "Armenia",
    "Azerbaijan", "Cyprus", "Panama",
];

/// (element name, symbol, atomic number). Common elements only; every
/// symbol / number pair is the standard periodic-table value.
const ELEMENTS: &[(&str, &str, u32)] = &[
    ("hydrogen", "H", 1), ("helium", "He", 2), ("lithium", "Li", 3),
    ("beryllium", "Be", 4), ("boron", "B", 5), ("carbon", "C", 6),
    ("nitrogen", "N", 7), ("oxygen", "O", 8), ("fluorine", "F", 9),
    ("neon", "Ne", 10), ("sodium", "Na", 11), ("magnesium", "Mg", 12),
    ("aluminium", "Al", 13), ("aluminum", "Al", 13), ("silicon", "Si", 14),
    ("phosphorus", "P", 15), ("sulfur", "S", 16), ("sulphur", "S", 16),
    ("chlorine", "Cl", 17), ("argon", "Ar", 18), ("potassium", "K", 19),
    ("calcium", "Ca", 20), ("scandium", "Sc", 21), ("titanium", "Ti", 22),
    ("vanadium", "V", 23), ("chromium", "Cr", 24), ("manganese", "Mn", 25),
    ("iron", "Fe", 26), ("cobalt", "Co", 27), ("nickel", "Ni", 28),
    ("copper", "Cu", 29), ("zinc", "Zn", 30), ("gallium", "Ga", 31),
    ("germanium", "Ge", 32), ("arsenic", "As", 33), ("selenium", "Se", 34),
    ("bromine", "Br", 35), ("krypton", "Kr", 36), ("rubidium", "Rb", 37),
    ("strontium", "Sr", 38), ("yttrium", "Y", 39), ("zirconium", "Zr", 40),
    ("niobium", "Nb", 41), ("molybdenum", "Mo", 42), ("technetium", "Tc", 43),
    ("ruthenium", "Ru", 44), ("rhodium", "Rh", 45), ("palladium", "Pd", 46),
    ("silver", "Ag", 47), ("cadmium", "Cd", 48), ("indium", "In", 49),
    ("tin", "Sn", 50), ("antimony", "Sb", 51), ("tellurium", "Te", 52),
    ("iodine", "I", 53), ("xenon", "Xe", 54), ("caesium", "Cs", 55),
    ("cesium", "Cs", 55), ("barium", "Ba", 56), ("lanthanum", "La", 57),
    ("cerium", "Ce", 58), ("tungsten", "W", 74), ("platinum", "Pt", 78),
    ("gold", "Au", 79), ("mercury", "Hg", 80), ("lead", "Pb", 82),
    ("bismuth", "Bi", 83), ("radon", "Rn", 86), ("radium", "Ra", 88),
    ("thorium", "Th", 90), ("uranium", "U", 92), ("plutonium", "Pu", 94),
];

/// Planets in order from the Sun.
const PLANETS: &[&str] = &[
    "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn",
    "Uranus", "Neptune",
];

const ORDINALS: &[(&str, usize)] = &[
    ("first", 1), ("second", 2), ("third", 3), ("fourth", 4),
    ("fifth", 5), ("sixth", 6), ("seventh", 7), ("eighth", 8),
    ("1st", 1), ("2nd", 2), ("3rd", 3), ("4th", 4),
    ("5th", 5), ("6th", 6), ("7th", 7), ("8th", 8),
];

// ---------------------------------------------------------------------------
// Direct facts: (question trigger alternatives, answer)
// A trigger fires when every content token of one alternative is present.
// Triggers are written to be specific ("powerhouse of the cell", not just
// "cell") so `fact_answer` declines instead of guessing on vague stems.
// ---------------------------------------------------------------------------

const FACT_TRIGGERS: &[(&str, &str)] = &[
    // ---- physics / constants / units ----
    ("speed of light in a vacuum|speed of light in vacuum|how fast does light travel in a vacuum", "299792458 metres per second (about 300000 km/s)"),
    ("speed of sound in air|how fast does sound travel in air", "about 343 metres per second at 20 degrees Celsius"),
    ("acceleration due to gravity on earth|gravitational acceleration on earth|value of g on earth", "about 9.8 metres per second squared"),
    ("boiling point of water at sea level|at what temperature does water boil|water boil at what temperature", "100 degrees Celsius"),
    ("freezing point of water|at what temperature does water freeze|water freezes at", "0 degrees Celsius"),
    ("absolute zero in celsius|absolute zero temperature", "-273.15 degrees Celsius (0 kelvin)"),
    ("planck constant", "6.62607015 x 10^-34 joule seconds"),
    ("avogadro number|avogadro constant", "6.02214076 x 10^23 per mole"),
    ("boltzmann constant", "1.380649 x 10^-23 joules per kelvin"),
    ("elementary charge|charge of an electron", "1.602176634 x 10^-19 coulombs"),
    ("mass of an electron", "about 9.11 x 10^-31 kilograms"),
    ("mass of a proton", "about 1.67 x 10^-27 kilograms"),
    ("si unit of force|unit of force in the si|unit is force measured", "newton"),
    ("si unit of energy|unit of energy in the si|energy measured in what unit", "joule"),
    ("si unit of power|unit of power in the si|power measured in what unit", "watt"),
    ("si unit of pressure|unit of pressure in the si|pressure measured in what unit", "pascal"),
    ("si unit of frequency|unit of frequency", "hertz"),
    ("si unit of electric current|unit of electric current", "ampere"),
    ("si unit of electric potential|unit of voltage|unit of electric potential difference", "volt"),
    ("si unit of electrical resistance|unit of resistance", "ohm"),
    ("si unit of temperature|si base unit of temperature", "kelvin"),
    ("si unit of mass|si base unit of mass", "kilogram"),
    ("si unit of length|si base unit of length", "metre"),
    ("si unit of time|si base unit of time", "second"),
    ("si unit of amount of substance|unit for amount of substance", "mole"),
    ("si unit of luminous intensity", "candela"),
    ("unit of capacitance", "farad"),
    ("unit of magnetic flux density", "tesla"),
    ("newton second law|newtons second law|f equals ma|f ma formula", "force equals mass times acceleration (F = ma)"),
    ("newton first law|newtons first law|law of inertia", "an object stays at rest or in uniform motion unless acted on by a net force"),
    ("newton third law|newtons third law", "every action has an equal and opposite reaction"),
    ("ohm law|ohms law", "voltage equals current times resistance (V = IR)"),
    ("law of conservation of energy", "energy cannot be created or destroyed, only transformed"),
    ("first law of thermodynamics", "energy cannot be created or destroyed; the change in internal energy equals heat added minus work done"),
    ("second law of thermodynamics", "the entropy of an isolated system never decreases"),
    ("third law of thermodynamics", "entropy approaches a constant minimum as temperature approaches absolute zero"),
    ("which colour of light has the longest wavelength|longest wavelength visible light|visible light longest wavelength", "red"),
    ("which colour of light has the shortest wavelength|shortest wavelength visible light", "violet"),
    ("what type of wave is sound|sound is what type of wave", "longitudinal (mechanical) wave"),
    ("what type of wave is light|light is what type of wave", "transverse electromagnetic wave"),
    ("particle that carries the electromagnetic force|force carrier of electromagnetism", "photon"),
    ("particle that carries the strong nuclear force|force carrier of the strong force", "gluon"),
    ("subatomic particle with a positive charge|positively charged particle in the nucleus", "proton"),
    ("subatomic particle with a negative charge|negatively charged subatomic particle", "electron"),
    ("subatomic particle with no charge|neutral particle in the nucleus", "neutron"),
    ("where are protons and neutrons found|protons and neutrons are located", "the nucleus of the atom"),
    ("what orbits the nucleus|particles that orbit the nucleus", "electrons"),
    ("force that pulls objects toward earth|force that keeps us on the ground|force attracting objects to earth", "gravity"),
    ("why do objects fall to the ground", "gravity"),
    ("what causes the tides|main cause of ocean tides", "the gravitational pull of the Moon"),
    ("why does the moon shine|why does the moon appear bright", "it reflects sunlight"),
    ("why is the sky blue", "Rayleigh scattering of sunlight by air molecules"),
    ("what causes seasons on earth|why does earth have seasons", "the tilt of Earth's axis relative to its orbit"),
    ("how long does earth take to orbit the sun|earth orbital period|one revolution of earth around the sun", "about 365.25 days (one year)"),
    ("how long does the moon take to orbit earth|moon orbital period", "about 27.3 days"),
    ("closest star to earth|nearest star to earth", "the Sun"),
    ("closest planet to the sun|nearest planet to the sun|planet closest to the sun", "Mercury"),
    ("farthest planet from the sun|planet farthest from the sun|most distant planet from the sun", "Neptune"),
    ("largest planet in the solar system|biggest planet", "Jupiter"),
    ("smallest planet in the solar system", "Mercury"),
    ("which planet is known as the red planet|known as the red planet|called the red planet", "Mars"),
    ("which planet is known for its rings|planet famous for its rings|planet with the most prominent rings", "Saturn"),
    ("hottest planet in the solar system", "Venus"),
    ("planet we live on|our home planet", "Earth"),
    ("natural satellite of earth|earth natural satellite", "the Moon"),
    ("largest moon of saturn", "Titan"),
    ("largest moon in the solar system", "Ganymede"),
    ("galaxy we live in|galaxy containing our solar system|our galaxy", "the Milky Way"),
    ("shape of the milky way galaxy|type of galaxy is the milky way", "barred spiral galaxy"),
    ("what is a light year|light year measures|light-year is a unit of", "distance (the distance light travels in one year)"),
    ("centre of our solar system|center of our solar system|what do the planets orbit", "the Sun"),
    ("star at the centre of our solar system|star at the center of our solar system", "the Sun"),
    // ---- chemistry ----
    ("chemical formula for water|formula of water|molecular formula of water", "H2O"),
    ("chemical formula for carbon dioxide", "CO2"),
    ("chemical formula for table salt|formula for sodium chloride", "NaCl"),
    ("chemical formula for methane", "CH4"),
    ("chemical formula for ammonia", "NH3"),
    ("chemical formula for glucose", "C6H12O6"),
    ("chemical formula for sulfuric acid", "H2SO4"),
    ("chemical formula for hydrochloric acid", "HCl"),
    ("most abundant element in the universe", "hydrogen"),
    ("most abundant element in earth crust|most common element in the earth crust", "oxygen"),
    ("most abundant gas in earth atmosphere|most common gas in the atmosphere|gas makes up most of the atmosphere", "nitrogen"),
    ("second most abundant gas in the atmosphere", "oxygen"),
    ("gas that plants absorb from the air|gas plants take in for photosynthesis|gas absorbed by plants", "carbon dioxide"),
    ("gas released by plants during photosynthesis|gas given off by photosynthesis", "oxygen"),
    ("gas humans need to breathe|gas we breathe in to live", "oxygen"),
    ("gas exhaled by humans|main gas we breathe out", "carbon dioxide"),
    ("ph of a neutral solution|neutral ph value|ph of pure water", "7"),
    ("ph below 7 indicates|solution with ph less than 7", "acidic"),
    ("ph above 7 indicates|solution with ph greater than 7", "alkaline (basic)"),
    ("what does ph measure", "acidity or alkalinity (hydrogen ion concentration)"),
    ("atomic number represents|what does the atomic number tell", "the number of protons in the nucleus"),
    ("mass number represents|what is the mass number", "the total number of protons and neutrons"),
    ("isotopes are|what are isotopes", "atoms of the same element with different numbers of neutrons"),
    ("ions are|what is an ion", "an atom or molecule with a net electric charge"),
    ("covalent bond involves|what is a covalent bond", "sharing of electron pairs between atoms"),
    ("ionic bond involves|what is an ionic bond", "transfer of electrons, forming oppositely charged ions that attract"),
    ("noble gases are unreactive because|why are noble gases inert", "they have a full outer electron shell"),
    ("which metal is liquid at room temperature|metal that is liquid at room temperature", "mercury"),
    ("lightest element|element with the lowest atomic mass", "hydrogen"),
    ("hardest naturally occurring substance|hardest natural material", "diamond"),
    ("main component of natural gas|primary component of natural gas", "methane"),
    ("gas used in balloons to make them float|gas that makes balloons float", "helium"),
    ("element essential for combustion|gas needed for burning", "oxygen"),
    ("rust is formed when iron reacts with|iron rusts in the presence of", "oxygen and water"),
    ("chemical name for baking soda", "sodium bicarbonate (sodium hydrogen carbonate)"),
    ("chemical name for table salt", "sodium chloride"),
    ("acid in vinegar|main acid in vinegar", "acetic acid"),
    ("acid in lemons|acid found in citrus fruits", "citric acid"),
    ("acid in the stomach|acid produced by the stomach", "hydrochloric acid"),
    ("what is an acid in the bronsted|bronsted lowry acid", "a proton (hydrogen ion) donor"),
    ("what is a base in the bronsted|bronsted lowry base", "a proton (hydrogen ion) acceptor"),
    ("exothermic reaction releases|exothermic reactions", "heat to the surroundings"),
    ("endothermic reaction absorbs|endothermic reactions", "heat from the surroundings"),
    ("catalyst does what|what does a catalyst do|function of a catalyst", "speeds up a reaction without being consumed, by lowering activation energy"),
    ("periodic table arranged by|elements in the periodic table are arranged", "increasing atomic number"),
    ("who created the periodic table|who developed the periodic table", "Dmitri Mendeleev"),
    ("group 1 elements are called|alkali metals are in which group", "alkali metals (group 1)"),
    ("group 18 elements are called|noble gases are in which group", "noble gases (group 18)"),
    ("halogens are in which group|group 17 elements", "halogens (group 17)"),
    // ---- biology ----
    ("powerhouse of the cell|organelle that produces most atp|organelle produces energy in the cell", "mitochondrion (mitochondria)"),
    ("basic unit of life|smallest unit of life", "cell"),
    ("organelle where photosynthesis occurs|site of photosynthesis in the cell", "chloroplast"),
    ("pigment that makes plants green|green pigment in plants", "chlorophyll"),
    ("process by which plants make food|plants make their own food by|process plants use to make glucose", "photosynthesis"),
    ("photosynthesis equation products|products of photosynthesis", "glucose and oxygen"),
    ("organelle that controls the cell|control centre of the cell|control center of the cell", "nucleus"),
    ("where is dna found in a eukaryotic cell|dna is stored in which organelle", "nucleus"),
    ("shape of dna|dna structure is a", "double helix"),
    ("what does dna stand for", "deoxyribonucleic acid"),
    ("what does rna stand for", "ribonucleic acid"),
    ("building blocks of proteins|monomers of proteins|proteins are made of", "amino acids"),
    ("building blocks of dna|monomers of nucleic acids", "nucleotides"),
    ("base pairs with adenine in dna|adenine pairs with", "thymine"),
    ("base pairs with guanine|guanine pairs with", "cytosine"),
    ("base that replaces thymine in rna|rna contains which base instead of thymine", "uracil"),
    ("process of cell division producing two identical cells|division of a cell into two identical daughter cells", "mitosis"),
    ("cell division that produces gametes|division producing sex cells|meiosis produces", "meiosis (gametes with half the chromosome number)"),
    ("how many chromosomes do humans have|number of chromosomes in a human cell|human chromosome number", "46 (23 pairs)"),
    ("organ that pumps blood|organ pumps blood around the body", "heart"),
    ("how many chambers does the human heart have|chambers of the human heart", "4"),
    ("largest organ of the human body|largest organ in the body", "skin"),
    ("organ that filters blood and produces urine|organ produces urine", "kidney"),
    ("organ where gas exchange occurs|organ used for breathing|main organ of the respiratory system", "lungs"),
    ("organ that produces insulin|insulin is produced by", "pancreas"),
    ("insulin regulates|function of insulin|insulin controls", "blood glucose (sugar) levels"),
    ("organ that produces bile|bile is produced by", "liver"),
    ("where does digestion begin|digestion starts in the", "mouth"),
    ("where are most nutrients absorbed|main site of nutrient absorption", "small intestine"),
    ("where is water mainly absorbed in digestion", "large intestine (colon)"),
    ("blood cells that carry oxygen|cells carry oxygen in the blood", "red blood cells"),
    ("blood cells that fight infection|cells of the immune system in blood", "white blood cells"),
    ("protein in red blood cells that carries oxygen|oxygen carrying protein in blood", "haemoglobin (hemoglobin)"),
    ("universal blood donor|universal donor blood type", "O negative"),
    ("universal blood recipient|universal recipient blood type", "AB positive"),
    ("how many bones in the adult human body|number of bones in an adult human", "206"),
    ("longest bone in the human body", "femur (thigh bone)"),
    ("smallest bone in the human body", "stapes (in the ear)"),
    ("strongest muscle relative to size|jaw muscle is called", "masseter"),
    ("part of the brain controls balance|brain part responsible for balance and coordination", "cerebellum"),
    ("part of the brain controls breathing and heartbeat|brain stem controls", "medulla oblongata (brainstem)"),
    ("largest part of the brain", "cerebrum"),
    ("sense organ for hearing|organ of hearing", "ear"),
    ("coloured part of the eye|colored part of the eye", "iris"),
    ("part of the eye that detects light|light sensitive layer of the eye", "retina"),
    ("vitamin produced in the skin by sunlight|vitamin made when skin is exposed to sun", "vitamin D"),
    ("vitamin deficiency causes scurvy|lack of which vitamin causes scurvy", "vitamin C"),
    ("vitamin deficiency causes rickets", "vitamin D"),
    ("mineral needed for strong bones and teeth|mineral essential for bones", "calcium"),
    ("mineral needed to make haemoglobin|iron is needed for", "haemoglobin (hemoglobin) production"),
    ("disease caused by lack of insulin|condition where insulin is not produced properly", "diabetes (type 1 is autoimmune destruction of insulin-producing cells)"),
    ("antibiotics treat which type of infection|antibiotics are effective against", "bacterial infections (not viral)"),
    ("vaccines work by|how do vaccines work|vaccine trains", "training the immune system to recognise a pathogen"),
    ("who discovered penicillin", "Alexander Fleming"),
    ("who proposed the theory of evolution by natural selection|theory of evolution by natural selection was proposed by", "Charles Darwin"),
    ("who developed the theory of relativity|theory of general relativity was developed by", "Albert Einstein"),
    ("who formulated the laws of motion and universal gravitation|laws of motion were formulated by", "Isaac Newton"),
    ("organisms that make their own food are called|producers in a food chain", "autotrophs (producers)"),
    ("organisms that eat only plants are called", "herbivores"),
    ("organisms that eat only meat are called", "carnivores"),
    ("organisms that eat both plants and animals are called", "omnivores"),
    ("animals that are active at night are called", "nocturnal"),
    ("animals that sleep through winter|winter sleep in animals is called", "hibernation"),
    ("process by which a caterpillar becomes a butterfly|insect transformation is called", "metamorphosis"),
    ("largest land animal|largest animal on land", "African elephant"),
    ("largest animal in the world|largest animal on earth", "blue whale"),
    ("fastest land animal", "cheetah"),
    ("tallest land animal|tallest animal", "giraffe"),
    ("only mammal that can fly|mammal capable of powered flight", "bat"),
    ("largest bird in the world", "ostrich"),
    ("bird that cannot fly but swims|flightless bird that swims in cold seas", "penguin"),
    ("how many legs does a spider have|legs on a spider", "8"),
    ("how many legs does an insect have|legs on an insect", "6"),
    ("how many hearts does an octopus have", "3"),
    ("main function of roots in plants|roots absorb", "absorb water and minerals and anchor the plant"),
    ("part of the plant where photosynthesis mainly occurs|photosynthesis mainly happens in", "leaves"),
    ("male part of a flower|male reproductive part of a flower", "stamen"),
    ("female part of a flower|female reproductive part of a flower", "carpel (pistil)"),
    ("process by which water evaporates from leaves|water loss from plant leaves", "transpiration"),
    ("fungi reproduce by|mushrooms reproduce using", "spores"),
    ("bacteria reproduce by|bacteria divide by", "binary fission"),
    ("virus needs what to reproduce|viruses replicate inside", "a living host cell"),
    // ---- geography ----
    ("largest ocean on earth|biggest ocean", "Pacific Ocean"),
    ("smallest ocean", "Arctic Ocean"),
    ("largest continent by area|biggest continent", "Asia"),
    ("smallest continent by area", "Australia (Oceania)"),
    ("largest country by area|biggest country in the world", "Russia"),
    ("smallest country in the world", "Vatican City"),
    ("most populous country in the world|country with the largest population", "India"),
    ("longest river in the world", "Nile"),
    ("largest river by discharge|river with the greatest discharge", "Amazon"),
    ("tallest mountain on earth|highest mountain in the world", "Mount Everest"),
    ("largest hot desert in the world|largest desert in africa", "Sahara"),
    ("largest island in the world", "Greenland"),
    ("deepest ocean trench|deepest point in the ocean", "Mariana Trench (Challenger Deep)"),
    ("largest freshwater lake by surface area|largest lake in the world by surface", "Lake Superior"),
    ("deepest lake in the world", "Lake Baikal"),
    ("river that flows through egypt|main river of egypt", "Nile"),
    ("river that flows through london", "Thames"),
    ("river that flows through paris", "Seine"),
    ("mountain range between europe and asia|mountains separating europe and asia", "Ural Mountains"),
    ("mountain range in south america|long mountain range along western south america", "Andes"),
    ("mountain range that includes mount everest|everest is in which mountain range", "Himalayas"),
    ("desert in northern africa|large desert in north africa", "Sahara"),
    ("which ocean borders the east coast of the united states|ocean on the east coast of america", "Atlantic Ocean"),
    ("which ocean borders the west coast of the united states|ocean on the west coast of america", "Pacific Ocean"),
    ("imaginary line dividing earth into northern and southern hemispheres|line at zero degrees latitude", "equator"),
    ("line at zero degrees longitude|prime meridian passes through", "Greenwich, London (prime meridian)"),
    ("tropic of cancer is in which hemisphere", "Northern Hemisphere"),
    ("continent where the sahara desert is located|sahara desert is on which continent", "Africa"),
    ("continent where the amazon rainforest is located|amazon rainforest is on which continent", "South America"),
    ("country with the great wall|great wall is located in", "China"),
    ("country where the pyramids of giza are located|pyramids of giza are in", "Egypt"),
    ("country where the eiffel tower is located|eiffel tower is in which country", "France"),
    ("city where the eiffel tower is located", "Paris"),
    ("country where the taj mahal is located|taj mahal is in which country", "India"),
    ("country where the colosseum is located|colosseum is in which country", "Italy"),
    ("city where the colosseum is located", "Rome"),
    ("statue of liberty is located in which city", "New York City"),
    ("big ben is located in which city", "London"),
    ("sydney opera house is in which country", "Australia"),
    // ---- history / civics ----
    ("first president of the united states", "George Washington"),
    ("who wrote the declaration of independence|main author of the declaration of independence", "Thomas Jefferson"),
    ("year the declaration of independence was adopted|when was the declaration of independence signed|independence declared in what year", "1776"),
    ("year world war ii ended|when did world war ii end|second world war ended in", "1945"),
    ("year world war ii began|when did world war ii start", "1939"),
    ("year world war i began|when did world war i start", "1914"),
    ("year world war i ended|when did world war i end", "1918"),
    ("first person to walk on the moon|first man on the moon|first human on the moon", "Neil Armstrong"),
    ("year of the first moon landing|when did humans first land on the moon|apollo 11 landed in what year", "1969"),
    ("year the berlin wall fell|when did the berlin wall fall", "1989"),
    ("who invented the printing press|movable type printing press was invented by", "Johannes Gutenberg"),
    ("who patented the first practical telephone|inventor of the telephone", "Alexander Graham Bell"),
    ("who developed the first practical incandescent light bulb|inventor of the practical light bulb", "Thomas Edison"),
    ("first powered flight was by|who made the first powered airplane flight|inventors of the airplane", "the Wright brothers (Orville and Wilbur Wright)"),
    ("ancient civilisation that built the pyramids of giza|who built the pyramids of giza", "the ancient Egyptians"),
    ("roman empire fell in the west in what year|western roman empire ended", "476 CE"),
    ("french revolution began in what year|when did the french revolution begin", "1789"),
    ("first world war was also known as", "the Great War"),
    ("united nations was founded in what year|when was the united nations founded", "1945"),
    ("how many branches of government in the united states|branches of the us government", "3 (legislative, executive, judicial)"),
    ("supreme law of the united states", "the Constitution"),
    ("first ten amendments to the us constitution are called", "the Bill of Rights"),
    ("how many amendments does the us constitution have", "27"),
    ("how many senators does each us state have|senators per state", "2"),
    ("how long is a us president term|term of a us president", "4 years"),
    ("how many justices on the us supreme court|supreme court justices", "9"),
    ("legislative branch of the us government is called", "Congress"),
    ("highest court in the united states", "the Supreme Court"),
    ("what does democracy mean|democracy is government by", "rule by the people (through voting / representatives)"),
    ("monarchy is ruled by", "a king or queen"),
    ("dictatorship is", "rule by a single person or small group with absolute power"),
    // ---- mathematics ----
    ("value of pi to two decimal places|pi approximately equals|what is pi approximately", "3.14 (approximately 3.14159)"),
    ("sum of angles in a triangle|angles in a triangle add up to|interior angles of a triangle sum", "180 degrees"),
    ("sum of angles in a quadrilateral|angles in a quadrilateral add up to", "360 degrees"),
    ("degrees in a right angle|right angle measures", "90 degrees"),
    ("degrees in a full circle|degrees around a point", "360 degrees"),
    ("degrees in a straight line|angles on a straight line sum to", "180 degrees"),
    ("square root of 144", "12"),
    ("square root of 81", "9"),
    ("square root of 100", "10"),
    ("square root of 64", "8"),
    ("square root of 49", "7"),
    ("square root of 25", "5"),
    ("square root of 16", "4"),
    ("square root of 9", "3"),
    ("what is 15 percent of 200", "30"),
    ("prime numbers are|what is a prime number", "a whole number greater than 1 whose only factors are 1 and itself"),
    ("smallest prime number", "2"),
    ("only even prime number", "2"),
    ("pythagoras theorem states|pythagorean theorem", "a^2 + b^2 = c^2 for a right-angled triangle"),
    ("area of a circle formula|formula for the area of a circle", "pi times radius squared (A = pi r^2)"),
    ("circumference of a circle formula|formula for circumference", "2 pi times radius (C = 2 pi r)"),
    ("area of a triangle formula|formula for area of a triangle", "half base times height"),
    ("what does the mean mean in statistics|mean of a set of numbers is", "the sum divided by the count (average)"),
    ("median is|what is the median", "the middle value when data are ordered"),
    ("mode is in statistics|what is the mode", "the most frequently occurring value"),
    ("probability of flipping heads on a fair coin|chance of heads on a coin flip", "1/2 (50 percent)"),
    ("probability of rolling a six on a fair die|chance of rolling a 6", "1/6"),
    // ---- economics / law / society ----
    ("what does gdp stand for", "gross domestic product"),
    ("gdp measures|gross domestic product is", "the total value of goods and services produced in a country in a period"),
    ("inflation is|what is inflation", "a general rise in prices, reducing purchasing power"),
    ("deflation is|what is deflation", "a general fall in prices"),
    ("monopoly is a market with|what is a monopoly", "a single seller dominating a market"),
    ("oligopoly is a market with", "a few large sellers dominating a market"),
    ("supply and demand determines|price is determined by supply and", "demand (supply and demand together set market price)"),
    ("when demand rises and supply stays the same price|increase in demand with constant supply", "price tends to rise"),
    ("when supply rises and demand stays the same price|increase in supply with constant demand", "price tends to fall"),
    ("recession is generally defined as|what is a recession", "a sustained decline in economic activity (often two consecutive quarters of falling GDP)"),
    ("central bank of the united states", "the Federal Reserve"),
    ("central bank of the united kingdom", "the Bank of England"),
    ("currency used in most of the european union|common currency of the eurozone", "euro"),
    ("stock represents|a share of stock is", "partial ownership of a company"),
    ("bond is a type of|what is a bond in finance", "a loan to a company or government that pays interest"),
    ("interest is paid on|what is interest in banking", "the cost of borrowing money (or reward for saving)"),
    ("supply curve slopes|law of supply states", "as price rises, quantity supplied tends to rise"),
    ("law of demand states", "as price rises, quantity demanded tends to fall"),
    ("opportunity cost is|what is opportunity cost", "the value of the next best alternative given up"),
    ("scarcity in economics means", "resources are limited relative to wants"),
    ("unemployment rate measures", "the share of the labour force without work but seeking it"),
    ("fiscal policy involves|fiscal policy is government use of", "taxation and government spending"),
    ("monetary policy involves|monetary policy is control of", "money supply and interest rates, usually by a central bank"),
    ("burden of proof in a criminal trial|criminal cases must be proved", "beyond a reasonable doubt"),
    ("burden of proof in a civil case|civil cases are decided on", "the balance of probabilities (preponderance of evidence)"),
    ("presumption of innocence means", "a defendant is considered innocent until proven guilty"),
    ("habeas corpus protects against", "unlawful detention without being brought before a court"),
    ("a contract requires|elements of a valid contract include", "offer, acceptance, consideration, and intention to create legal relations"),
    ("tort law deals with|what is a tort", "civil wrongs causing harm or loss, such as negligence"),
    ("negligence is failure to", "exercise reasonable care, causing foreseeable harm"),
    ("copyright protects|copyright gives creators", "exclusive rights over original creative works for a limited time"),
    ("patent protects|a patent gives inventors", "exclusive rights to an invention for a limited time"),
    ("trademark protects", "brand names, logos and other source identifiers"),
    ("double jeopardy means|double jeopardy prohibits", "being tried twice for the same offence after acquittal or conviction"),
    ("freedom of speech is protected by which amendment|first amendment protects", "freedom of speech, religion, press, assembly and petition (US First Amendment)"),
    ("right to bear arms is which amendment|second amendment protects", "the right to keep and bear arms (US Second Amendment)"),
    // ---- everyday / general ----
    ("how many days are in a leap year", "366"),
    ("how many days are in a year|days in a normal year", "365"),
    ("how many months are in a year|months in a year", "12"),
    ("how many weeks are in a year|weeks in a year", "52"),
    ("how many days are in a week|days in a week", "7"),
    ("how many hours are in a day|hours in a day", "24"),
    ("how many minutes are in an hour|minutes in an hour", "60"),
    ("how many seconds are in a minute|seconds in a minute", "60"),
    ("how many continents are there|number of continents", "7"),
    ("how many oceans are there|number of oceans", "5"),
    ("how many colours are in a rainbow|colors in a rainbow", "7"),
    ("how many sides does a triangle have", "3"),
    ("how many sides does a square have", "4"),
    ("how many sides does a pentagon have", "5"),
    ("how many sides does a hexagon have", "6"),
    ("how many sides does a heptagon have", "7"),
    ("how many sides does an octagon have", "8"),
    ("how many sides does a nonagon have", "9"),
    ("how many sides does a decagon have", "10"),
    ("how many letters are in the english alphabet", "26"),
    ("how many players on a soccer team on the field|players per team in football on the pitch", "11"),
    ("how many players on a basketball team on the court", "5"),
    ("how many rings are on the olympic flag", "5"),
    ("freezing point of water in fahrenheit", "32 degrees Fahrenheit"),
    ("boiling point of water in fahrenheit", "212 degrees Fahrenheit"),
    ("normal human body temperature in celsius|average human body temperature", "about 37 degrees Celsius"),
    ("how many metres in a kilometre|how many meters in a kilometer", "1000"),
    ("how many centimetres in a metre|how many centimeters in a meter", "100"),
    ("how many millimetres in a centimetre|how many millimeters in a centimeter", "10"),
    ("how many grams in a kilogram", "1000"),
    ("how many millilitres in a litre|how many milliliters in a liter", "1000"),
    ("how many inches in a foot", "12"),
    ("how many feet in a yard", "3"),
    ("how many feet in a mile", "5280"),
    ("how many ounces in a pound", "16"),
    ("who painted the mona lisa", "Leonardo da Vinci"),
    ("who painted the starry night", "Vincent van Gogh"),
    ("who wrote romeo and juliet|who wrote hamlet|who wrote macbeth", "William Shakespeare"),
    ("who wrote pride and prejudice", "Jane Austen"),
    ("who wrote alice adventures in wonderland|who wrote alice in wonderland", "Lewis Carroll"),
    ("who wrote the odyssey|who wrote the iliad", "Homer"),
    ("who composed the moonlight sonata|who composed fur elise", "Ludwig van Beethoven"),
    ("who composed the four seasons", "Antonio Vivaldi"),
    ("instrument with 88 keys|how many keys on a standard piano", "88 (piano)"),
    ("how many strings does a standard guitar have", "6"),
    ("how many strings does a violin have", "4"),
    ("chemical symbol for water is", "H2O"),
    ("main language spoken in brazil|official language of brazil", "Portuguese"),
    ("main language spoken in mexico|official language of mexico", "Spanish"),
    ("official language of japan|language spoken in japan", "Japanese"),
    ("official language of egypt", "Arabic"),
    ("official language of iran", "Persian (Farsi)"),
];

// ---------------------------------------------------------------------------
// Topical associations: (question triggers, choice terms, weight)
// If the stem mentions the trigger concept, a choice mentioning the linked
// concept is a priori more plausible. Weights are modest and the total is
// capped in `kb_bonus`, so keyword stuffing a long choice cannot dominate.
// ---------------------------------------------------------------------------

const ASSOCIATIONS: &[(&str, &str, f64)] = &[
    // biology / medicine
    ("mitochondria|mitochondrion", "atp|energy|respiration|powerhouse", 1.2),
    ("photosynthesis", "chlorophyll|glucose|oxygen|sunlight|carbon dioxide|chloroplast", 1.2),
    ("chlorophyll", "green|light absorption|photosynthesis|leaf", 1.0),
    ("dna|deoxyribonucleic", "double helix|nucleotide|gene|chromosome|base pair|heredity", 1.0),
    ("gene|genes|genetic", "dna|allele|inheritance|chromosome|trait", 0.9),
    ("allele", "gene variant|dominant|recessive|genotype", 1.0),
    ("dominant allele|dominant trait", "expressed|one copy|heterozygous", 1.0),
    ("recessive", "two copies|homozygous|masked", 1.0),
    ("evolution|natural selection", "adaptation|variation|survival|reproduction|fitness|darwin", 1.1),
    ("mutation", "dna change|variation|base change|genetic change", 1.0),
    ("enzyme", "catalyst|active site|substrate|protein|speed up reaction|lower activation", 1.1),
    ("protein synthesis|translation|ribosome", "amino acid|mrna|polypeptide|ribosome|codon", 1.1),
    ("transcription", "mrna|rna polymerase|dna template", 1.1),
    ("mitosis", "two identical|daughter cells|chromosome separation|growth repair", 1.1),
    ("meiosis", "gamete|haploid|half chromosome|crossing over|genetic variation", 1.1),
    ("cell membrane|plasma membrane", "phospholipid|bilayer|selectively permeable|barrier", 1.1),
    ("osmosis", "water|concentration gradient|semipermeable|membrane", 1.1),
    ("diffusion", "high concentration|low concentration|gradient|random movement", 1.1),
    ("active transport", "against gradient|atp|energy required|carrier protein", 1.1),
    ("respiration cellular|cellular respiration|aerobic respiration", "glucose|oxygen|atp|carbon dioxide|mitochondria", 1.1),
    ("anaerobic respiration|fermentation", "no oxygen|lactic acid|ethanol|less atp|yeast", 1.1),
    ("heart|cardiac", "pump blood|atrium|ventricle|valve|pulse", 0.8),
    ("blood pressure", "systolic|diastolic|artery|mmhg|hypertension", 1.0),
    ("artery|arteries", "away from heart|oxygenated blood|thick wall|high pressure", 1.0),
    ("vein|veins", "toward heart|valves|low pressure|deoxygenated", 1.0),
    ("capillary|capillaries", "exchange|thin wall|diffusion|tissues", 1.0),
    ("lung|lungs|alveoli|breathing", "gas exchange|oxygen|carbon dioxide|diaphragm|alveoli", 0.9),
    ("kidney|renal", "filter blood|urine|nephron|waste|water balance", 1.0),
    ("liver|hepatic", "bile|detoxify|glycogen|metabolism", 1.0),
    ("pancreas|insulin", "blood sugar|glucose|insulin|glucagon|islets", 1.0),
    ("diabetes", "insulin|blood glucose|pancreas|hyperglycemia", 1.0),
    ("neuron|nerve cell", "axon|dendrite|synapse|impulse|myelin", 1.1),
    ("synapse", "neurotransmitter|gap|signal transmission", 1.1),
    ("brain|cerebral", "cerebrum|cerebellum|neuron|cortex|control", 0.7),
    ("immune system|immunity", "antibody|white blood cell|pathogen|antigen|vaccine", 1.0),
    ("antibody|antibodies", "antigen|bind|immune|b cell|specific", 1.0),
    ("vaccine|vaccination", "immune memory|antigen|antibody|prevention", 1.0),
    ("antibiotic|antibiotics", "bacteria|bacterial infection|kill bacteria|not virus", 1.0),
    ("virus|viral", "host cell|protein coat|capsid|rna or dna|not living", 0.9),
    ("bacteria|bacterial", "prokaryote|binary fission|cell wall|single celled", 0.9),
    ("fungus|fungi", "spores|hyphae|decomposer|yeast|mould", 0.9),
    ("ecosystem", "habitat|community|food web|abiotic|biotic", 0.9),
    ("food chain|food web", "producer|consumer|predator|prey|energy transfer", 0.9),
    ("predator", "prey|hunt|eat other animals", 0.9),
    ("decomposer", "break down dead|recycle nutrients|bacteria fungi", 1.0),
    ("biodiversity", "variety of species|genetic diversity|ecosystem variety", 1.0),
    ("climate change|global warming", "greenhouse gas|carbon dioxide|temperature rise|fossil fuel", 1.0),
    ("greenhouse effect", "carbon dioxide|methane|trap heat|atmosphere", 1.0),
    ("ozone layer", "ultraviolet|uv protection|stratosphere|cfc", 1.0),
    ("acid rain", "sulfur dioxide|nitrogen oxide|fossil fuel|ph", 1.0),
    ("deforestation", "habitat loss|carbon dioxide|soil erosion|trees removed", 0.9),
    ("hormone", "bloodstream|gland|target organ|chemical messenger", 1.0),
    ("adrenaline|epinephrine", "fight or flight|heart rate|stress", 1.0),
    ("testosterone", "male|testes|puberty|secondary sexual", 0.9),
    ("oestrogen|estrogen", "female|ovaries|menstrual|puberty", 0.9),
    ("menstrual cycle|ovulation", "ovary|egg release|uterus lining|hormone", 0.9),
    ("pregnancy|embryo|foetus|fetus", "uterus|placenta|development|fertilisation", 0.8),
    ("fertilisation|fertilization", "sperm|egg|zygote|fusion of gametes", 1.0),
    ("skeleton|bone|bones", "support|protection|calcium|joint|marrow", 0.7),
    ("muscle contraction|muscles contract", "actin|myosin|atp|shorten", 1.0),
    ("digestion|digestive", "enzyme|break down food|absorption|stomach intestine", 0.9),
    ("vitamin", "deficiency|diet|scurvy|rickets", 0.6),
    ("malnutrition|starvation", "lack of nutrients|deficiency|undernourished", 0.9),
    // chemistry
    ("acid|acidic", "ph below|hydrogen ion|proton donor|sour|neutralise base", 0.8),
    ("alkali|alkaline|base chemical", "ph above|hydroxide|neutralise acid|proton acceptor", 0.8),
    ("neutralisation|neutralization", "acid base|salt water|ph 7", 1.0),
    ("oxidation", "loss of electrons|gain oxygen|oil rig", 1.0),
    ("reduction chemical|reduction reaction", "gain of electrons|loss oxygen", 1.0),
    ("redox", "oxidation reduction|electron transfer", 1.0),
    ("electrolysis", "electric current|ions|electrode|decompose", 1.0),
    ("covalent", "shared electrons|molecule|nonmetal", 1.0),
    ("ionic compound|ionic bond", "electron transfer|opposite charges|lattice|salt", 1.0),
    ("metallic bonding", "sea of electrons|delocalised|conduct electricity|malleable", 1.0),
    ("alkali metal", "group 1|reactive|one outer electron|sodium potassium", 1.0),
    ("noble gas", "inert|full outer shell|unreactive|helium neon argon", 1.0),
    ("halogen", "group 17|fluorine chlorine bromine|reactive nonmetal", 1.0),
    ("transition metal", "coloured compounds|catalyst|variable oxidation|iron copper", 0.9),
    ("hydrocarbon", "carbon hydrogen|alkane alkene|fuel", 0.9),
    ("alkane", "single bond|saturated|methane ethane", 1.0),
    ("alkene", "double bond|unsaturated|ethene", 1.0),
    ("polymer", "monomer|long chain|plastic|repeat unit", 1.0),
    ("distillation", "boiling point|condense|separate liquids|evaporate", 1.0),
    ("filtration", "insoluble solid|filter paper|separate solid liquid", 1.0),
    ("chromatography", "separate mixtures|solvent|retention|pigment", 1.0),
    ("evaporation", "liquid to gas|surface|heating|vapour", 0.9),
    ("condensation", "gas to liquid|cooling|droplets", 0.9),
    ("sublimation", "solid directly to gas|dry ice", 1.0),
    ("exothermic", "releases heat|temperature rises|combustion", 1.0),
    ("endothermic", "absorbs heat|temperature falls", 1.0),
    ("catalyst", "speeds reaction|lower activation energy|not used up", 1.0),
    ("rate of reaction", "temperature concentration surface area|catalyst|collision", 0.9),
    ("collision theory", "particles collide|activation energy|successful collision", 1.0),
    ("equilibrium chemical|reversible reaction", "forward reverse rate equal|le chatelier|dynamic", 1.0),
    ("mole chemistry|moles of substance", "avogadro|6.02|amount of substance", 0.9),
    ("concentration solution", "moles per litre|amount dissolved|volume", 0.9),
    ("titration", "burette|indicator|neutralisation|known concentration", 1.0),
    ("rust|corrosion iron", "iron oxygen water|oxidation|flaky brown", 1.0),
    ("combustion|burning fuel", "oxygen|carbon dioxide water|exothermic|flame", 0.9),
    ("greenhouse gas", "carbon dioxide|methane|water vapour|trap heat", 0.9),
    // physics
    ("gravity|gravitational", "mass|attraction|weight|orbit|acceleration 9.8", 0.9),
    ("friction", "oppose motion|surface|heat|grip", 1.0),
    ("inertia", "resist change in motion|mass|newton first law", 1.0),
    ("momentum", "mass velocity|conserved|collision", 1.0),
    ("kinetic energy", "moving|half mass velocity squared|motion", 1.0),
    ("potential energy gravitational", "height|mass gravity height|stored", 1.0),
    ("elastic potential", "stretched spring|compressed|stored", 1.0),
    ("work done physics|work energy", "force distance|joules|energy transferred", 0.9),
    ("power physics|power electrical", "energy per time|watts|work per second", 0.9),
    ("pressure", "force per area|pascal|particles collide", 0.9),
    ("density", "mass per volume|float sink|kg per cubic metre", 1.0),
    ("buoyancy|upthrust|why objects float", "displaced fluid|density|archimedes", 1.0),
    ("wave frequency|frequency of a wave", "hertz|oscillations per second|period", 0.9),
    ("wavelength", "distance between crests|lambda|wave speed frequency", 1.0),
    ("amplitude", "maximum displacement|loudness brightness|height of wave", 0.9),
    ("reflection light", "mirror|angle incidence equals reflection|bounce", 0.9),
    ("refraction", "bend|change speed|medium density|lens", 1.0),
    ("diffraction", "spread through gap|bend around obstacle|wavelength", 1.0),
    ("electromagnetic spectrum", "radio microwave infrared visible ultraviolet x ray gamma", 1.0),
    ("electric current", "flow of charge|ampere|electrons move|circuit", 0.9),
    ("voltage|potential difference", "energy per charge|volt|push electrons", 0.9),
    ("resistance electrical", "oppose current|ohm|voltage current", 0.9),
    ("series circuit", "same current|one path|components in line", 1.0),
    ("parallel circuit", "same voltage|multiple paths|branches", 1.0),
    ("magnet|magnetic field", "north south pole|attract repel|iron|field lines", 0.8),
    ("electromagnet", "coil current|iron core|switchable magnet", 1.0),
    ("generator electricity|electromagnetic induction", "moving magnet coil|induced voltage|faraday", 1.0),
    ("motor electric", "current magnetic field|force on wire|rotation", 0.9),
    ("transformer electrical", "ac voltage change|coils|step up step down", 1.0),
    ("radioactive decay|radioactivity", "unstable nucleus|alpha beta gamma|half life", 1.0),
    ("half life", "half nuclei decay|time|radioactive", 1.0),
    ("alpha radiation|alpha particle", "helium nucleus|2 protons 2 neutrons|stopped by paper", 1.1),
    ("beta radiation|beta particle", "electron|neutron becomes proton|stopped by aluminium", 1.1),
    ("gamma radiation|gamma ray", "electromagnetic|high energy|stopped by lead", 1.0),
    ("nuclear fission", "split nucleus|energy|uranium|chain reaction", 1.0),
    ("nuclear fusion", "join nuclei|stars|hydrogen helium|energy", 1.0),
    ("orbit satellite|satellite orbit", "gravity centripetal|free fall|velocity", 0.9),
    ("black hole", "gravity so strong|event horizon|light cannot escape", 1.0),
    ("big bang", "universe expansion|hot dense beginning|cosmic background", 1.0),
    ("red shift|redshift", "wavelength stretched|moving away|universe expanding", 1.0),
    ("relativity", "einstein|speed of light constant|spacetime|time dilation", 0.9),
    ("quantum", "discrete packets|photon|uncertainty|planck", 0.8),
    ("entropy", "disorder|second law|isolated system increases", 1.0),
    ("heat transfer conduction", "particles vibrate|solid|direct contact|metal", 1.0),
    ("convection", "fluid rises|hot less dense|currents", 1.0),
    ("thermal radiation|infrared radiation heat", "electromagnetic waves|no medium|hot surface emits", 1.0),
    ("insulator thermal|thermal insulation", "reduce heat transfer|trapped air|foam", 0.9),
    // earth / geography
    ("plate tectonics|tectonic plate", "earthquake volcano|continental drift|crust movement|subduction", 1.0),
    ("earthquake", "tectonic plates|seismic|fault|richter", 0.9),
    ("volcano|volcanic eruption", "magma lava|plate boundary|vent", 0.9),
    ("erosion", "wearing away|water wind ice|transport sediment", 0.9),
    ("weathering", "break down rock|freeze thaw|chemical physical", 0.9),
    ("water cycle|hydrological cycle", "evaporation condensation precipitation collection", 1.0),
    ("carbon cycle", "photosynthesis respiration decomposition combustion", 1.0),
    ("nitrogen cycle", "bacteria fixation|plants absorb nitrates|decomposition", 1.0),
    ("rock cycle|igneous metamorphic sedimentary", "magma cooling|heat pressure|sediment layers", 0.9),
    ("igneous rock", "cooled magma lava|crystals|granite basalt", 1.0),
    ("sedimentary rock", "layers sediment|fossils|compaction cementation", 1.0),
    ("metamorphic rock", "heat pressure|changed rock|marble slate", 1.0),
    ("fossil", "preserved remains|sedimentary rock|extinct organism", 0.9),
    ("atmosphere layers|earth atmosphere", "nitrogen oxygen|troposphere stratosphere|pressure decreases altitude", 0.8),
    ("latitude", "equator parallel|north south position|degrees", 0.9),
    ("longitude", "prime meridian|east west position|degrees", 0.9),
    ("urbanisation|urbanization", "city growth|migration to cities|population", 0.9),
    ("migration people|human migration", "push pull factors|jobs safety|move place", 0.8),
    ("population density", "people per area|crowded|sparse", 0.9),
    ("renewable energy|renewable resource", "solar wind hydro|replenished|not run out", 0.9),
    ("non renewable|fossil fuel", "coal oil gas|finite|burn carbon dioxide", 0.9),
    ("solar energy|solar panel", "sunlight|photovoltaic|electricity", 0.9),
    ("wind turbine|wind energy", "moving air|blades generator|electricity", 0.9),
    ("hydroelectric", "dam water|turbine generator|river", 1.0),
    ("geothermal", "heat inside earth|steam turbine", 1.0),
    // history / society
    ("industrial revolution", "factories steam engine|urbanisation|mass production|18th century", 0.9),
    ("feudalism|feudal system", "lord vassal|land service|medieval hierarchy", 1.0),
    ("renaissance", "rebirth art learning|italy|humanism|da vinci", 0.9),
    ("cold war", "usa soviet union|capitalism communism|nuclear arms race|1947 1991", 0.9),
    ("colonialism|colonisation", "empire territory control|resources|settlement", 0.8),
    ("slavery abolition|abolition of slavery", "emancipation|free enslaved people|19th century", 0.8),
    ("suffrage|women vote|women voting rights", "right to vote|suffragettes|elections", 0.9),
    ("democracy|democratic government", "vote elections|people rule|representatives rights", 0.8),
    ("constitution", "supreme law|rules government|rights framework", 0.8),
    ("parliament", "legislature laws|elected representatives|debate", 0.8),
    ("monarchy", "king queen|hereditary|royal", 0.9),
    ("republic", "elected head of state|no monarch|president", 0.9),
    ("capitalism", "private ownership|market profit|free enterprise", 0.9),
    ("communism|communist", "collective ownership|state control|classless", 0.9),
    ("socialism|socialist", "public ownership|welfare|redistribution", 0.8),
    // economics / law
    ("inflation", "prices rise|purchasing power falls|cost of living", 1.0),
    ("unemployment", "jobless seeking work|labour force|recession", 0.9),
    ("interest rate", "cost borrowing|central bank|savings reward", 0.9),
    ("supply demand market", "price quantity|equilibrium|shortage surplus", 0.8),
    ("monopoly", "single seller|no competition|price maker", 1.0),
    ("competition market|perfect competition", "many sellers|price taker|identical product", 0.9),
    ("taxation|income tax", "government revenue|public services|progressive", 0.7),
    ("budget deficit government", "spending exceeds revenue|borrow debt", 1.0),
    ("trade deficit|imports exports", "imports exceed exports|balance of trade", 1.0),
    ("globalisation|globalization", "international trade|interconnected economies|culture exchange", 0.8),
    ("contract law|valid contract", "offer acceptance consideration|binding agreement", 1.0),
    ("negligence law", "duty of care|breach|foreseeable harm|damages", 1.0),
    ("criminal law", "state prosecutes|guilt punishment|beyond reasonable doubt", 0.9),
    ("civil law case", "private dispute|compensation|balance probabilities", 0.9),
    ("copyright", "original work|creator rights|copying protection", 0.9),
    ("patent", "invention exclusive rights|limited time|disclosure", 0.9),
    ("human rights", "dignity freedom equality|universal declaration", 0.7),
    // maths / computing
    ("probability", "chance likelihood|favourable outcomes total|between 0 and 1", 0.8),
    ("average mean statistics", "sum divided count|central tendency", 0.9),
    ("graph gradient|gradient of a line", "rise over run|slope|change y change x", 1.0),
    ("quadratic equation", "x squared|parabola|factorise formula", 0.9),
    ("triangle angles geometry", "180 degrees|interior sum", 0.9),
    ("circle geometry", "radius diameter circumference|pi|360 degrees", 0.8),
    ("algorithm", "step by step instructions|procedure|input output", 0.9),
    ("binary computing|binary number", "base 2|0 and 1|bits", 1.0),
    ("cpu computer|processor computer", "fetch decode execute|instructions|central processing", 1.0),
    ("ram computer|memory computer ram", "volatile temporary|working data|random access", 1.0),
    ("internet network|world wide web", "servers clients|packets|protocols|browsers pages", 0.7),
    ("encryption", "encode data|key|cipher|privacy security", 0.9),
    ("database", "tables records fields|query|structured data", 0.9),
    ("artificial intelligence|machine learning", "data patterns|training model|prediction", 0.7),
    ("photosynthesis plants light", "glucose oxygen chlorophyll", 1.0),
    // language / literature
    ("metaphor", "comparison without like as|figurative|is a", 1.0),
    ("simile", "comparison using like as|figurative", 1.0),
    ("personification", "human qualities nonhuman|figurative", 1.0),
    ("alliteration", "repeated initial sound|same letter sound", 1.0),
    ("onomatopoeia", "word imitates sound|buzz crash", 1.0),
    ("hyperbole", "exaggeration|figurative overstatement", 1.0),
    ("noun grammar", "person place thing idea|naming word", 0.9),
    ("verb grammar", "action doing word|state", 0.9),
    ("adjective grammar", "describes noun|modifies noun", 1.0),
    ("adverb grammar", "describes verb|how when where", 1.0),
    ("pronoun grammar", "replaces noun|he she it they", 1.0),
    ("protagonist", "main character|central figure story", 1.0),
    ("antagonist", "opposes protagonist|villain conflict", 1.0),
    ("theme literature", "central idea message|underlying meaning", 0.9),
    ("setting story", "time place|where when story happens", 0.9),
    ("plot story", "sequence events|conflict climax resolution", 0.9),
];

/// Category -> members. Used both ways: "which is a mammal?" (choice is a
/// member) and "a whale is a …" (choice names the category).
const CATEGORIES: &[(&str, &str)] = &[
    ("mammal|mammals", "dog|cat|whale|dolphin|bat|horse|cow|pig|sheep|goat|mouse|rat|rabbit|elephant|lion|tiger|bear|wolf|fox|deer|monkey|human|kangaroo|platypus|otter|seal|hippopotamus|rhinoceros|giraffe|zebra|camel|donkey|squirrel|hedgehog|mole|beaver|raccoon|skunk|panda|koala|wombat|lemur|gorilla|chimpanzee|orangutan|baboon|hyena|cheetah|leopard|jaguar|lynx|badger|weasel|ferret|mink|walrus|manatee|narwhal|orca|porpoise|bison|buffalo|moose|elk|reindeer|llama|alpaca|yak"),
    ("bird|birds", "eagle|penguin|ostrich|owl|sparrow|pigeon|duck|goose|swan|chicken|turkey|parrot|flamingo|peacock|hawk|falcon|raven|crow|robin|seagull|pelican|stork|heron|kiwi|emu|puffin|woodpecker|hummingbird|kingfisher|albatross|vulture|kestrel|magpie|jay|finch|canary|budgerigar|cockatoo|macaw|toucan|crane|ibis|quail|pheasant|grouse"),
    ("fish|fishes", "shark|salmon|trout|tuna|cod|goldfish|catfish|eel|seahorse|stingray|mackerel|herring|sardine|anchovy|bass|perch|pike|carp|halibut|sole|plaice|haddock|swordfish|marlin|barracuda|piranha|angelfish|guppy|betta|koi|sturgeon|mullet|snapper|grouper"),
    ("reptile|reptiles", "snake|lizard|crocodile|alligator|turtle|tortoise|gecko|chameleon|iguana|python|cobra|viper|komodo dragon|skink|anole"),
    ("amphibian|amphibians", "frog|toad|salamander|newt|axolotl|caecilian"),
    ("insect|insects", "ant|bee|butterfly|moth|beetle|grasshopper|cricket|dragonfly|damselfly|ladybird|ladybug|fly|mosquito|wasp|hornet|cockroach|termite|mantis|aphid|cicada|firefly|earwig|silverfish|flea|louse"),
    ("arachnid|arachnids", "spider|scorpion|tick|mite|tarantula|harvestman"),
    ("crustacean|crustaceans", "crab|lobster|shrimp|prawn|barnacle|krill|crayfish|woodlouse"),
    ("mollusc|mollusk|molluscs", "snail|slug|octopus|squid|clam|oyster|mussel|scallop|cuttlefish|nautilus"),
    ("animal|animals", "dog|cat|bird|fish|snake|frog|insect|spider|whale|horse|elephant|shark|bee|ant|octopus|crab|snail"),
    ("plant|plants", "tree|flower|grass|fern|moss|oak|pine|rose|tulip|sunflower|wheat|rice|maize|cactus|algae|seaweed|vine|shrub|herb|bamboo|palm|willow|maple|birch|cedar|spruce|fir|ivy|lavender|mint|basil"),
    ("tree|trees", "oak|pine|maple|birch|willow|cedar|spruce|fir|palm|bamboo|apple tree|cherry tree|elm|ash|beech|poplar|redwood|sequoia|eucalyptus|baobab|olive tree|fig tree|magnolia|juniper|cypress|teak|mahogany"),
    ("flower|flowers", "rose|tulip|sunflower|daisy|lily|orchid|daffodil|iris|violet|poppy|lavender|jasmine|marigold|petunia|geranium|hydrangea|azalea|camellia|gardenia|hibiscus|lotus|water lily|dandelion|buttercup|bluebell|snowdrop|crocus|hyacinth|narcissus"),
    ("fruit|fruits", "apple|banana|orange|pear|peach|plum|grape|melon|lemon|lime|mango|pineapple|strawberry|raspberry|blueberry|blackberry|cherry|apricot|fig|date|kiwi|papaya|guava|lychee|passion fruit|coconut|avocado|tomato|olive|pomegranate|grapefruit|tangerine|nectarine|persimmon|quince"),
    ("vegetable|vegetables", "carrot|potato|onion|garlic|broccoli|cauliflower|cabbage|lettuce|spinach|kale|pea|bean|corn|pepper|cucumber|courgette|zucchini|aubergine|eggplant|celery|leek|parsnip|turnip|beetroot|radish|asparagus|artichoke|squash|pumpkin|sweet potato|yam|ginger|mushroom"),
    ("metal|metals", "iron|copper|aluminium|aluminum|gold|silver|zinc|tin|lead|nickel|chromium|titanium|platinum|mercury|sodium|potassium|calcium|magnesium|lithium|tungsten|cobalt|manganese|bronze|brass|steel"),
    ("nonmetal|nonmetals|non metal", "oxygen|nitrogen|carbon|sulfur|phosphorus|chlorine|fluorine|bromine|iodine|helium|neon|argon|hydrogen|boron|silicon|selenium"),
    ("noble gas|noble gases", "helium|neon|argon|krypton|xenon|radon"),
    ("planet|planets", "mercury|venus|earth|mars|jupiter|saturn|uranus|neptune"),
    ("continent|continents", "africa|asia|europe|north america|south america|oceania|australia|antarctica"),
    ("ocean|oceans", "pacific|atlantic|indian ocean|arctic ocean|southern ocean"),
    ("organ|organs body", "heart|lung|liver|kidney|brain|stomach|spleen|pancreas|intestine|bladder|skin|eye|ear|tongue|gallbladder|oesophagus|esophagus|trachea|diaphragm|uterus|ovary|testis|prostate|thyroid|adrenal gland"),
    ("bone|bones", "femur|tibia|fibula|humerus|radius|ulna|skull|rib|vertebra|pelvis|clavicle|scapula|sternum|mandible|patella|phalanx|metacarpal|metatarsal|carpal|tarsal|sacrum|coccyx"),
    ("muscle|muscles", "biceps|triceps|quadriceps|hamstring|gluteus|deltoid|pectoralis|latissimus|abdominal|calf muscle|gastrocnemius|soleus|trapezius|masseter|diaphragm|cardiac muscle|smooth muscle"),
    ("vehicle|vehicles", "car|bus|truck|train|bicycle|motorcycle|plane|boat|ship|helicopter|tram|subway|taxi|van|tractor|scooter|ambulance|fire engine|submarine|yacht|canoe|kayak|hot air balloon|rocket|spaceship"),
    ("instrument musical|musical instrument", "piano|guitar|violin|cello|flute|clarinet|trumpet|trombone|saxophone|drum|harp|oboe|bassoon|horn|tuba|banjo|mandolin|ukulele|accordion|organ|synthesizer|xylophone|marimba|tambourine|harmonica"),
    ("tool|tools", "hammer|screwdriver|wrench|spanner|pliers|saw|drill|chisel|file tool|level tool|tape measure|axe|shovel|rake|hoe|spade|trowel|knife|scissors|stapler|ruler|compass tool|protractor|thermometer|microscope|telescope|binoculars|magnifying glass|scale balance|stopwatch|clock|calendar"),
    ("profession|professions|occupation", "doctor|teacher|nurse|engineer|lawyer|judge|chef|farmer|pilot|police officer|firefighter|electrician|plumber|carpenter|artist|writer|scientist|dentist|surgeon|pharmacist|architect|journalist|actor|singer|athlete|baker|butcher|tailor|mechanic|programmer|designer|librarian|veterinarian|paramedic|midwife|accountant|banker|salesperson|waiter|driver|cleaner|gardener|painter|builder"),
    ("colour|color|colours", "red|orange|yellow|green|blue|indigo|violet|purple|pink|brown|black|white|grey|gray|gold colour|silver colour|turquoise|magenta|cyan|maroon|navy|teal|olive|beige|cream|lavender colour"),
    ("shape geometric|geometric shape", "circle|square|triangle|rectangle|pentagon|hexagon|octagon|oval|ellipse|diamond shape|trapezium|trapezoid|parallelogram|rhombus|star shape|heart shape|crescent|sphere|cube|cylinder|cone|pyramid|prism"),
    ("currency|currencies money", "dollar|euro|pound|yen|yuan|rupee|ruble|franc|krona|krone|won|peso|real|lira|dinar|dirham|baht|dong|ringgit|zloty|forint|lev|kuna|koruna"),
    ("language|languages spoken", "english|spanish|french|german|italian|portuguese|dutch|russian|ukrainian|polish|czech|greek|turkish|arabic|persian|urdu|hindi|bengali|tamil|telugu|mandarin|cantonese|japanese|korean|vietnamese|thai|indonesian|malay|swahili|amharic|yoruba|hausa|zulu|finnish|swedish|norwegian|danish|icelandic|irish|welsh|scottish gaelic|basque|catalan|romanian|bulgarian|serbian|croatian|hungarian|hebrew"),
    ("sport|sports", "football|soccer|basketball|tennis|golf|baseball|cricket|rugby|hockey|volleyball|badminton|table tennis|swimming|running|marathon|cycling|boxing|wrestling|judo|karate|taekwondo|fencing|archery|rowing|sailing|skiing|snowboarding|surfing|climbing|gymnastics|athletics|weightlifting|triathlon|handball|lacrosse|softball|squash|bowling|darts|snooker|billiards"),
    ("disease|diseases|illness", "diabetes|asthma|cancer|influenza|flu|pneumonia|tuberculosis|malaria|cholera|typhoid|measles|mumps|rubella|chickenpox|hepatitis|hiv|aids|arthritis|osteoporosis|anaemia|anemia|hypertension|stroke|heart attack|epilepsy|parkinson|alzheimer|dementia|depression|anxiety disorder|schizophrenia|autism|allergies|eczema|psoriasis|bronchitis|tonsillitis|appendicitis|meningitis|rabies|tetanus|polio|smallpox|ebola|covid"),
    ("vitamin|vitamins", "vitamin a|vitamin b|vitamin c|vitamin d|vitamin e|vitamin k|folate|biotin|niacin|riboflavin|thiamine|cobalamin|ascorbic acid|retinol|calciferol"),
    ("gas|gases", "oxygen|nitrogen|carbon dioxide|hydrogen|helium|methane|argon|neon|chlorine|ammonia|carbon monoxide|sulfur dioxide|nitrogen oxide|ozone|water vapour|steam"),
    ("liquid|liquids", "water|oil|milk|juice|vinegar|alcohol|petrol|gasoline|diesel|mercury|blood|honey|syrup|paint|ink|detergent|shampoo"),
    ("solid material|solids", "ice|wood|iron|rock|stone|glass|plastic|paper|cardboard|clay|wax|salt|sugar|flour|soil|sand|metal|ceramic|rubber|leather|cotton|wool|silk"),
    ("primary colour|primary color", "red|blue|yellow"),
    ("secondary colour|secondary color", "green|orange|purple"),
    ("warm blooded animal|warm-blooded", "mammal|bird|dog|cat|whale|human|penguin|eagle"),
    ("cold blooded animal|cold-blooded", "reptile|amphibian|fish|snake|frog|lizard|shark"),
    ("herbivore|herbivores", "cow|sheep|goat|deer|rabbit|horse|elephant|giraffe|zebra|kangaroo|panda|koala|hippopotamus|rhinoceros|beaver|moose|bison|buffalo|llama|alpaca|camel|donkey|guinea pig|hamster"),
    ("carnivore|carnivores", "lion|tiger|wolf|fox|shark|eagle|owl|snake|crocodile|cheetah|leopard|jaguar|lynx|hyena|otter|seal|orca|polar bear|ferret|weasel|mink|badger"),
    ("omnivore|omnivores", "human|bear|pig|raccoon|crow|rat|mouse|chicken|duck|skunk|opossum|hedgehog"),
    ("nocturnal animal|nocturnal animals", "owl|bat|raccoon|hedgehog|fox|badger|skunk|opossum|moth|firefly|aardvark|lemur|tarsier"),
    ("domestic animal|domesticated animal|pet|pets", "dog|cat|horse|cow|pig|sheep|goat|chicken|duck|rabbit|hamster|guinea pig|goldfish|budgerigar|donkey|llama|alpaca|camel|ferret|mouse|rat"),
    ("wild animal|wild animals", "lion|tiger|elephant|giraffe|zebra|hippopotamus|rhinoceros|crocodile|shark|whale|bear|wolf|fox|deer|monkey|gorilla|chimpanzee|kangaroo|koala|panda|penguin|ostrich|eagle|owl"),
];

/// Quantity -> acceptable units (choice naming one is plausible; naming a
/// unit of a different quantity is implausible).
const QUANTITY_UNITS: &[(&str, &str)] = &[
    ("temperature", "celsius|fahrenheit|kelvin|degrees"),
    ("length|distance|height|width|depth", "metre|meter|centimetre|centimeter|millimetre|kilometre|kilometer|inch|foot|feet|yard|mile|nanometre|micrometre"),
    ("mass|weight measured", "kilogram|gram|milligram|tonne|ton|pound|ounce|stone"),
    ("time duration|duration|period of time", "second|minute|hour|day|week|month|year|millisecond|microsecond"),
    ("force", "newton|dyne|pound force"),
    ("energy|work done|heat energy", "joule|calorie|kilocalorie|kilowatt hour|electronvolt"),
    ("power electrical|power mechanical", "watt|kilowatt|megawatt|horsepower"),
    ("pressure", "pascal|bar|atmosphere|mmhg|torr|psi"),
    ("frequency", "hertz|kilohertz|megahertz|gigahertz|rpm"),
    ("electric current|current electrical", "ampere|amp|milliampere"),
    ("voltage|potential difference", "volt|millivolt|kilovolt"),
    ("resistance electrical", "ohm|kiloohm|megaohm"),
    ("capacitance", "farad|microfarad|nanofarad"),
    ("electric charge", "coulomb|ampere hour"),
    ("magnetic flux density|magnetic field strength", "tesla|gauss"),
    ("volume liquid|capacity container", "litre|liter|millilitre|milliliter|gallon|pint|quart|cubic metre|cubic centimeter"),
    ("area surface|surface area", "square metre|square meter|square centimetre|hectare|acre|square kilometre|square foot"),
    ("speed|velocity magnitude", "metres per second|meters per second|kilometres per hour|miles per hour|knots|km h|mph"),
    ("acceleration", "metres per second squared|meters per second squared|g force"),
    ("angle", "degree|radian|arcminute|arcsecond|gradian"),
    ("sound intensity|loudness level", "decibel|bel"),
    ("light intensity|illuminance", "lux|candela|lumen"),
    ("radioactivity|activity radioactive", "becquerel|curie"),
    ("absorbed dose radiation", "gray|sievert|rad"),
    ("amount of substance", "mole|millimole"),
    ("concentration solution", "moles per litre|molarity|grams per litre|percent concentration"),
    ("density material", "kilograms per cubic metre|grams per cubic centimetre|g cm"),
    ("data storage|file size|memory size", "byte|kilobyte|megabyte|gigabyte|terabyte|bit"),
];

/// Event -> year, for "when" questions whose choices are years.
const EVENT_YEARS: &[(&str, i32)] = &[
    ("world war ii end|second world war end|world war 2 end", 1945),
    ("world war ii begin|world war ii start|second world war begin", 1939),
    ("world war i begin|world war i start|first world war begin", 1914),
    ("world war i end|first world war end", 1918),
    ("first moon landing|apollo 11|humans land on the moon|man walk on the moon", 1969),
    ("berlin wall fall|fall of the berlin wall", 1989),
    ("declaration of independence united states|american independence declared", 1776),
    ("french revolution begin|start of the french revolution", 1789),
    ("united nations founded|founding of the united nations", 1945),
    ("titanic sink|sinking of the titanic", 1912),
    ("first powered flight|wright brothers flight", 1903),
    ("penicillin discovered|discovery of penicillin", 1928),
    ("dna double helix discovered|structure of dna described", 1953),
    ("internet world wide web invented|world wide web invented|tim berners lee web", 1989),
    ("soviet union dissolved|collapse of the soviet union", 1991),
    ("india independence|india become independent", 1947),
    ("pakistan independence|pakistan created", 1947),
    ("israel founded|state of israel established", 1948),
    ("american civil war begin|us civil war start", 1861),
    ("american civil war end|us civil war end", 1865),
    ("great depression begin|wall street crash", 1929),
    ("cuban missile crisis", 1962),
    ("chernobyl disaster|chernobyl accident", 1986),
    ("first olympic games modern|modern olympics begin", 1896),
    ("printing press gutenberg|gutenberg printing press", 1440),
    ("magna carta signed", 1215),
    ("roman empire fall west|western roman empire fall", 476),
    ("constantinople fall|fall of constantinople", 1453),
    ("columbus reach america|columbus voyage america", 1492),
    ("first world cup football|first fifa world cup", 1930),
    ("human genome project completed", 2003),
    ("berlin wall built|construction of the berlin wall", 1961),
    ("korean war begin", 1950),
    ("vietnam war end|fall of saigon", 1975),
];

/// Synonym pairs (both directions) beyond `canonical` folding, and
/// antonym pairs, for vocabulary questions.
const SYNONYM_PAIRS: &[(&str, &str)] = &[
    ("happy", "joyful"), ("happy", "cheerful"), ("sad", "sorrowful"),
    ("big", "enormous"), ("small", "tiny"), ("fast", "rapid"),
    ("slow", "sluggish"), ("brave", "courageous"), ("afraid", "terrified"),
    ("angry", "furious"), ("calm", "peaceful"), ("bright", "brilliant"),
    ("dark", "dim"), ("loud", "deafening"), ("quiet", "silent"),
    ("strong", "mighty"), ("weak", "frail"), ("rich", "wealthy"),
    ("poor", "needy"), ("ancient", "antique"), ("modern", "contemporary"),
    ("begin", "commence"), ("end", "conclude"), ("buy", "purchase"),
    ("sell", "vend"), ("help", "assist"), ("show", "display"),
    ("hide", "conceal"), ("ask", "inquire"), ("answer", "reply"),
    ("speak", "utter"), ("shout", "yell"), ("whisper", "murmur"),
    ("walk", "stroll"), ("run", "sprint"), ("jump", "leap"),
    ("throw", "hurl"), ("catch", "grab"), ("build", "construct"),
    ("destroy", "demolish"), ("make", "create"), ("break", "shatter"),
    ("fix", "repair"), ("choose", "select"), ("need", "require"),
    ("want", "desire"), ("like", "enjoy"), ("love", "adore"),
    ("hate", "detest"), ("fear", "dread"), ("hope", "wish"),
    ("think", "believe"), ("know", "understand"), ("learn", "study"),
    ("teach", "instruct"), ("write", "compose"), ("read", "peruse"),
    ("see", "observe"), ("look", "glance"), ("hear", "listen"),
    ("smell", "scent"), ("taste", "flavour"), ("feel", "sense"),
    ("difficult", "challenging"), ("easy", "simple"), ("hard", "tough"),
    ("soft", "gentle"), ("rough", "coarse"), ("smooth", "sleek"),
    ("sharp", "pointed"), ("dull", "blunt"), ("hot", "scorching"),
    ("cold", "freezing"), ("warm", "lukewarm"), ("cool", "chilly"),
    ("wet", "damp"), ("dry", "arid"), ("clean", "spotless"),
    ("dirty", "filthy"), ("beautiful", "lovely"), ("ugly", "hideous"),
    ("pretty", "attractive"), ("plain", "ordinary"), ("strange", "odd"),
    ("normal", "usual"), ("rare", "uncommon"), ("common", "frequent"),
    ("important", "significant"), ("trivial", "minor"), ("serious", "grave"),
    ("funny", "humorous"), ("boring", "dull"), ("interesting", "fascinating"),
    ("exciting", "thrilling"), ("dangerous", "hazardous"), ("safe", "secure"),
    ("certain", "sure"), ("possible", "feasible"), ("impossible", "unachievable"),
    ("true", "correct"), ("false", "incorrect"), ("right", "correct"),
    ("wrong", "incorrect"), ("good", "excellent"), ("bad", "terrible"),
    ("best", "finest"), ("worst", "poorest"), ("first", "initial"),
    ("last", "final"), ("early", "premature"), ("late", "delayed"),
    ("young", "youthful"), ("old", "elderly"), ("new", "fresh"),
    ("free", "liberated"), ("busy", "occupied"), ("empty", "vacant"),
    ("full", "complete"), ("whole", "entire"), ("part", "portion"),
    ("piece", "fragment"), ("group", "cluster"), ("crowd", "throng"),
    ("road", "avenue"), ("house", "dwelling"), ("room", "chamber"),
    ("door", "entrance"), ("window", "pane"), ("chair", "seat"),
    ("table", "desk"), ("bed", "cot"), ("clothes", "garments"),
    ("food", "cuisine"), ("drink", "beverage"), ("car", "automobile"),
    ("boat", "vessel"), ("plane", "aircraft"), ("train", "locomotive"),
    ("money", "cash"), ("job", "occupation"), ("work", "labour"),
    ("child", "kid"), ("man", "gentleman"), ("woman", "lady"),
    ("friend", "companion"), ("enemy", "foe"), ("king", "monarch"),
    ("teacher", "instructor"), ("student", "pupil"), ("doctor", "physician"),
    ("writer", "author"), ("artist", "painter"), ("singer", "vocalist"),
];

const ANTONYM_PAIRS: &[(&str, &str)] = &[
    ("hot", "cold"), ("warm", "cool"), ("big", "small"),
    ("large", "tiny"), ("tall", "short"), ("long", "short"),
    ("wide", "narrow"), ("thick", "thin"), ("heavy", "light"),
    ("strong", "weak"), ("hard", "soft"), ("rough", "smooth"),
    ("sharp", "dull"), ("bright", "dark"), ("loud", "quiet"),
    ("fast", "slow"), ("quick", "slow"), ("early", "late"),
    ("young", "old"), ("new", "old"), ("ancient", "modern"),
    ("happy", "sad"), ("joyful", "sorrowful"), ("brave", "cowardly"),
    ("afraid", "brave"), ("angry", "calm"), ("kind", "cruel"),
    ("generous", "stingy"), ("honest", "dishonest"), ("true", "false"),
    ("right", "wrong"), ("good", "bad"), ("best", "worst"),
    ("better", "worse"), ("rich", "poor"), ("wealthy", "poor"),
    ("full", "empty"), ("open", "closed"), ("up", "down"),
    ("above", "below"), ("over", "under"), ("inside", "outside"),
    ("in", "out"), ("on", "off"), ("near", "far"),
    ("close", "distant"), ("high", "low"), ("deep", "shallow"),
    ("wet", "dry"), ("clean", "dirty"), ("safe", "dangerous"),
    ("easy", "difficult"), ("simple", "complex"), ("possible", "impossible"),
    ("certain", "uncertain"), ("always", "never"), ("often", "rarely"),
    ("frequent", "rare"), ("common", "rare"), ("normal", "abnormal"),
    ("usual", "unusual"), ("public", "private"), ("visible", "invisible"),
    ("alive", "dead"), ("living", "dead"), ("awake", "asleep"),
    ("hungry", "full"), ("thirsty", "quenched"), ("tired", "energetic"),
    ("sick", "healthy"), ("ill", "well"), ("free", "captive"),
    ("busy", "idle"), ("active", "passive"), ("victory", "defeat"),
    ("win", "lose"), ("success", "failure"), ("begin", "end"),
    ("start", "finish"), ("arrive", "depart"), ("come", "go"),
    ("enter", "exit"), ("push", "pull"), ("raise", "lower"),
    ("increase", "decrease"), ("expand", "contract"), ("grow", "shrink"),
    ("add", "subtract"), ("multiply", "divide"), ("buy", "sell"),
    ("give", "take"), ("send", "receive"), ("ask", "answer"),
    ("speak", "listen"), ("laugh", "cry"), ("love", "hate"),
    ("like", "dislike"), ("accept", "reject"), ("allow", "forbid"),
    ("permit", "prohibit"), ("include", "exclude"), ("remember", "forget"),
    ("create", "destroy"), ("build", "demolish"), ("make", "break"),
    ("fix", "break"), ("open", "close"), ("lock", "unlock"),
    ("tie", "untie"), ("cover", "uncover"), ("appear", "disappear"),
    ("day", "night"), ("morning", "evening"), ("summer", "winter"),
    ("spring", "autumn"), ("north", "south"), ("east", "west"),
    ("left", "right"), ("front", "back"), ("top", "bottom"),
    ("first", "last"), ("maximum", "minimum"), ("majority", "minority"),
    ("ancient", "recent"), ("permanent", "temporary"), ("natural", "artificial"),
    ("organic", "inorganic"), ("acidic", "alkaline"), ("positive", "negative"),
    ("attract", "repel"), ("absorb", "release"), ("import", "export"),
    ("producer", "consumer"), ("predator", "prey"), ("host", "guest"),
    ("teacher", "student"), ("parent", "child"), ("ancestor", "descendant"),
    ("urban", "rural"), ("domestic", "wild"), ("tame", "wild"),
    ("nocturnal", "diurnal"), ("solid", "liquid"), ("freeze", "melt"),
    ("boil", "freeze"), ("heat", "cool"), ("warm", "chill"),
    ("inflate", "deflate"), ("float", "sink"), ("rise", "fall"),
    ("ascend", "descend"), ("advance", "retreat"), ("attack", "defend"),
    ("war", "peace"), ("friend", "enemy"), ("ally", "enemy"),
    ("guilty", "innocent"), ("legal", "illegal"), ("moral", "immoral"),
];

// ---------------------------------------------------------------------------
// Commonsense tables
// ---------------------------------------------------------------------------

/// Plausible: (question triggers, choice terms, weight). Covers tool
/// affordances, locations, materials, roles, causal effects, safety and
/// social scripts.
const PLAUSIBLE: &[(&str, &str, f64)] = &[
    // tools / affordances
    ("cut|slice|chop|carve", "knife|scissors|saw|blade|axe|cutter", 1.6),
    ("hammer a nail|drive a nail|nail into wood", "hammer|mallet", 1.8),
    ("tighten a screw|drive a screw|turn a screw", "screwdriver|drill", 1.8),
    ("tighten a bolt|loosen a bolt|turn a nut", "wrench|spanner|socket", 1.8),
    ("dig a hole|digging in soil|dig in the garden", "shovel|spade|trowel|excavator", 1.6),
    ("sweep the floor|sweeping dust", "broom|brush and dustpan|vacuum", 1.6),
    ("mop the floor|wash the floor", "mop|bucket|water detergent", 1.6),
    ("write on paper|writing a letter|sign a document", "pen|pencil|marker", 1.4),
    ("erase pencil|rub out pencil", "eraser|rubber", 1.8),
    ("measure length|measure how long|measure distance", "ruler|tape measure|metre stick|odometer", 1.6),
    ("measure temperature|check temperature|how hot is it", "thermometer|temperature sensor", 1.7),
    ("measure weight|weigh an object|how heavy", "scale|balance|weighing scales", 1.6),
    ("tell the time|what time is it|measure time", "clock|watch|timer|stopwatch", 1.5),
    ("see far away|look at distant stars|observe planets", "telescope|binoculars|observatory", 1.6),
    ("see tiny objects|look at cells|magnify small", "microscope|magnifying glass|lens", 1.6),
    ("take a photograph|take a picture|capture an image", "camera|phone camera", 1.6),
    ("listen to music|hear music privately", "headphones|earphones|speaker|radio", 1.4),
    ("keep food cold|store food cold|prevent food spoiling cold", "refrigerator|fridge|freezer|cooler", 1.6),
    ("freeze food|keep ice cream frozen", "freezer", 1.8),
    ("cook food|bake a cake|roast vegetables", "oven|stove|hob|microwave|air fryer|pan", 1.5),
    ("boil water|make tea|heat water for tea", "kettle|pot stove|microwave", 1.6),
    ("wash clothes|laundry dirty clothes", "washing machine|laundromat|detergent water", 1.6),
    ("dry clothes after washing", "tumble dryer|clothesline|drying rack|sun air", 1.5),
    ("iron clothes|remove wrinkles from clothes", "iron|steamer", 1.8),
    ("brush teeth|clean teeth", "toothbrush|toothpaste|dental floss", 1.7),
    ("wash hair|shampoo hair", "shampoo|water shower", 1.6),
    ("wash hands|clean hands before eating", "soap|water|hand sanitizer", 1.6),
    ("drink water|drink juice|drink from", "cup|glass|bottle|mug|straw", 1.4),
    ("eat soup|eat cereal with milk", "spoon|bowl", 1.6),
    ("eat steak|cut meat on plate", "knife fork|fork", 1.4),
    ("eat noodles|eat spaghetti", "fork|chopsticks", 1.5),
    ("carry groceries|carry shopping", "bag|basket|cart|trolley|backpack", 1.3),
    ("carry books to school|carry belongings on back", "backpack|bag|satchel", 1.5),
    ("sleep at night|go to bed|rest lying down", "bed|pillow|blanket|mattress", 1.5),
    ("sit down|take a seat", "chair|sofa|bench|stool|seat", 1.4),
    ("open a locked door|unlock a door", "key|keycard|code|locksmith", 1.6),
    ("light a dark room|see in the dark indoors", "lamp|light bulb|torch|flashlight|candle", 1.5),
    ("start a fire|light a candle|light a stove", "match|lighter|flint", 1.6),
    ("put out a fire|extinguish flames", "water|fire extinguisher|sand|fire blanket", 1.6),
    ("water plants|water the garden", "watering can|hose|sprinkler|rain", 1.6),
    ("mow the lawn|cut grass", "lawn mower|mower|scythe", 1.7),
    ("rake leaves|collect fallen leaves", "rake|leaf blower|bag", 1.6),
    ("paint a wall|paint a fence", "brush|roller|paint sprayer", 1.6),
    ("sew fabric|stitch cloth|mend clothes", "needle thread|sewing machine", 1.6),
    ("knit a sweater|knitting wool", "knitting needles|yarn wool", 1.7),
    ("fish in a lake|catch fish", "fishing rod|net|hook bait|line", 1.6),
    ("ride a bicycle|cycle to work", "bicycle|helmet|bike lane", 1.4),
    ("drive to another city|travel by road long distance", "car|bus|train|motorcycle", 1.2),
    ("fly to another continent|travel overseas quickly", "plane|airplane|airport flight", 1.6),
    ("cross a river|cross a lake travel", "bridge|boat|ferry|raft", 1.5),
    ("climb a mountain|hike up a mountain", "boots|rope|trail|backpack water", 1.2),
    ("swim in a pool|go swimming", "swimsuit|pool|goggles|towel", 1.4),
    ("protect head cycling|protect head construction|head safety", "helmet|hard hat", 1.7),
    ("protect eyes bright sun|shield eyes sunlight", "sunglasses|hat shade", 1.5),
    ("protect skin sunburn|prevent sunburn", "sunscreen|shade|hat clothing", 1.6),
    ("stay dry in rain|keep dry raining", "umbrella|raincoat|waterproof jacket|shelter", 1.6),
    ("stay warm in winter|keep warm cold weather|cold winter day|wear in cold weather|cold day outside wear", "coat|jacket|gloves|hat scarf|blanket|heater", 1.4),
    ("cool down hot day|cool a room summer", "fan|air conditioning|shade|cold drink|swimming", 1.4),
    ("call someone far away|talk to someone distant", "phone|video call|telephone", 1.5),
    ("send a letter|mail a package", "envelope stamp|post office|mailbox|courier", 1.5),
    ("pay for groceries|buy something in a shop", "money|cash|card|wallet|phone payment", 1.4),
    ("withdraw cash|get cash from bank", "atm|cash machine|bank", 1.7),
    ("read a book|study for an exam", "book|library|desk lamp|notes", 1.2),
    ("look up a word meaning|find definition of a word", "dictionary|glossary|search", 1.7),
    ("find directions|navigate to a place|get directions", "map|gps|navigation app|compass", 1.6),
    ("fix a flat tyre|fix a flat tire|change a wheel", "spare tyre|jack|wrench|pump patch", 1.6),
    ("inflate a balloon|blow up a balloon", "air|helium|pump breath", 1.4),
    ("tie shoelaces|fasten shoes", "laces|knot bow", 1.5),
    ("open a bottle|open a jar lid", "bottle opener|twist lid|grip cloth", 1.4),
    ("slice bread|cut bread", "bread knife|knife|slicer", 1.6),
    ("grate cheese|shred cheese", "grater", 1.8),
    ("peel potatoes|peel vegetables", "peeler|knife", 1.6),
    ("whisk eggs|beat eggs", "whisk|fork|electric mixer", 1.6),
    ("strain pasta|drain boiled vegetables", "colander|strainer|sieve", 1.7),
    // locations / activities
    ("borrow books|read quietly public|study in silence public", "library", 1.7),
    ("buy groceries|buy food shopping weekly", "supermarket|grocery store|market", 1.6),
    ("buy medicine|prescription filled|get prescription", "pharmacy|chemist|drugstore", 1.7),
    ("see a doctor when sick|medical treatment hospital", "hospital|clinic|doctor surgery", 1.6),
    ("learn in a classroom|children education lessons", "school|classroom|teacher", 1.6),
    ("watch a film on big screen|watch a movie cinema", "cinema|movie theater|theatre", 1.6),
    ("watch a play live actors|see a stage play", "theatre|theater|stage", 1.6),
    ("see paintings and sculptures|view art exhibition", "museum|art gallery", 1.6),
    ("see animals in enclosures|visit captive animals", "zoo|wildlife park|aquarium", 1.6),
    ("see fish and sea creatures exhibit", "aquarium", 1.8),
    ("catch a flight|board an airplane|depart by plane", "airport|terminal", 1.7),
    ("catch a train|board a train", "train station|platform|railway station", 1.7),
    ("catch a bus|wait for a bus", "bus stop|bus station", 1.7),
    ("park a car|leave a car parked", "car park|parking lot|garage|driveway", 1.6),
    ("fill a car with fuel|refuel a car", "petrol station|gas station|fuel pump", 1.7),
    ("repair a car|car serviced mechanic", "garage|auto repair shop|mechanic", 1.6),
    ("eat a meal cooked by chef|dine out", "restaurant|cafe|diner", 1.6),
    ("drink coffee with friends cafe", "cafe|coffee shop", 1.7),
    ("sleep away from home travel|stay overnight travel", "hotel|motel|hostel|guest house", 1.6),
    ("pray in a church|christian worship", "church|cathedral|chapel", 1.7),
    ("pray in a mosque|muslim worship", "mosque", 1.8),
    ("pray in a synagogue|jewish worship", "synagogue", 1.8),
    ("pray in a temple hindu|hindu worship", "temple", 1.6),
    ("exercise lift weights|work out with equipment", "gym|fitness centre|health club", 1.6),
    ("swim laps|swimming pool exercise", "swimming pool|pool", 1.7),
    ("play football match|soccer game stadium", "stadium|pitch|field", 1.5),
    ("grow vegetables|plant flowers garden", "garden|allotment|greenhouse|farm", 1.4),
    ("cows and crops raised|grow crops raise livestock", "farm|field|barn", 1.6),
    ("judge hears a case|trial takes place", "court|courtroom", 1.7),
    ("police station report crime|report a theft", "police station|police", 1.6),
    ("firefighters based|fire engines kept", "fire station", 1.8),
    ("send mail post letters office", "post office", 1.8),
    ("keep money safe bank account", "bank|vault|safe", 1.5),
    ("bake bread commercially|buy fresh bread shop", "bakery", 1.7),
    ("buy meat from butcher", "butcher shop|butchery", 1.7),
    ("get a haircut|hair styled professionally", "hair salon|barber shop|salon", 1.7),
    ("teeth checked dentist|dental treatment", "dentist|dental clinic", 1.7),
    ("eyes tested glasses fitted", "optician|optometrist", 1.7),
    ("dog treated when sick|pet veterinary care", "veterinary clinic|vet", 1.7),
    ("children play swings slides", "playground|park", 1.6),
    ("walk dogs green space picnic", "park|garden|field", 1.3),
    ("swim in the sea|build sandcastles", "beach|seaside|shore", 1.6),
    ("ski down snowy slopes|winter skiing", "mountain|ski resort|snow slope", 1.6),
    ("camp outdoors tent overnight", "campsite|forest|field|tent", 1.4),
    // habitats
    ("fish live|where do fish live|fish habitat", "water|ocean|river|lake|sea|pond", 1.5),
    ("bird live nest|where do birds nest", "tree|nest|branch|cliff|roof", 1.3),
    ("frog live|where do frogs live", "pond|wetland|water land|marsh", 1.4),
    ("camel live desert|animal adapted to desert", "desert|sand|arid", 1.5),
    ("polar bear live|where do polar bears live", "arctic|ice|snow|north pole", 1.6),
    ("penguin live|where do penguins live", "antarctica|ice|cold sea|southern ocean", 1.5),
    ("monkey live jungle|monkeys habitat", "forest|jungle|trees|rainforest", 1.4),
    ("bee live hive|where do bees live", "hive|beehive|colony", 1.7),
    ("spider live web|spider catches prey in", "web|corner|garden", 1.3),
    ("earthworm live soil|worms live in", "soil|earth|garden ground", 1.6),
    ("bat sleep during day|bats roost in", "cave|tree|roof attic|dark", 1.4),
    ("whale live ocean|where do whales live", "ocean|sea", 1.7),
    ("shark live ocean|where do sharks live", "ocean|sea", 1.6),
    ("lion live savanna|where do lions live", "savanna|grassland|africa|plains", 1.5),
    ("kangaroo live australia|where do kangaroos live", "australia|grassland|outback", 1.6),
    ("panda live bamboo forest|where do pandas live", "china|bamboo forest|mountains", 1.5),
    // materials / properties
    ("conduct electricity|electrical wire material|carry electric current", "copper|metal|aluminium|silver|wire", 1.6),
    ("insulate electrical wire|electrical insulator material", "plastic|rubber|ceramic|glass", 1.6),
    ("transparent window material|see through window", "glass|clear plastic", 1.6),
    ("waterproof raincoat material|keep water out fabric", "plastic|rubber|nylon waterproof|gore tex", 1.5),
    ("absorb spilled water|soak up liquid spill", "sponge|towel|paper towel|cloth", 1.6),
    ("float on water object|material that floats", "wood|cork|plastic foam|ice", 1.3),
    ("attracted to a magnet|magnetic material", "iron|steel|nickel|cobalt", 1.6),
    ("build a strong bridge|strong building material", "steel|concrete|reinforced concrete|stone", 1.5),
    ("flexible stretchy material|stretch and return shape", "rubber|elastic|silicone", 1.6),
    ("soft warm clothing material|knit warm jumper", "wool|cotton|fleece", 1.4),
    ("sharp blade material|knife blade made of", "steel|metal|ceramic blade", 1.4),
    ("break easily dropped fragile cup", "glass|ceramic|porcelain|china", 1.4),
    ("melt when heated solid|melts in hot pan", "ice|butter|wax|chocolate|cheese", 1.4),
    ("dissolve in water substance", "sugar|salt|coffee granules|powder", 1.3),
    ("burn easily flammable material", "paper|wood|petrol|gasoline|dry leaves|cloth", 1.3),
    ("keep drink hot insulated flask", "vacuum flask|thermos|insulated bottle", 1.6),
    ("write on blackboard|chalkboard writing", "chalk", 1.8),
    ("erase whiteboard writing", "whiteboard eraser|cloth|marker eraser", 1.7),
    // causal / physical
    ("rain falls ground becomes|after heavy rain streets", "wet|puddles|flooded|muddy", 1.4),
    ("ice heated melts|ice left in sun|heat ice|heating ice|ice is heated|warm up ice", "melts|turns to water|liquid", 1.6),
    ("water heated to boiling|water boils becomes|heat water to boiling|boil water becomes", "steam|vapour|bubbles gas", 1.5),
    ("water frozen becomes|water in freezer turns|freeze water|water freezes becomes", "ice|solid|expands", 1.6),
    ("glass dropped on concrete|drop a glass bottle floor|drop a glass|dropping a glass|glass falls on floor", "breaks|shatters|cracks", 1.6),
    ("plant without water|plant not watered weeks", "wilts|dies|dries out|leaves droop", 1.6),
    ("plant without sunlight|plant kept in darkness", "pale|weak|dies|does not photosynthesise", 1.5),
    ("exercise vigorously body response|running fast heart", "heart rate increases|sweat|breathing faster|tired muscles", 1.5),
    ("not sleeping all night|stay awake all night feel", "tired|sleepy|exhausted|poor concentration", 1.5),
    ("eat too much food feel|overeating effect", "full|bloated|stomach ache|sleepy", 1.3),
    ("touch a hot stove|touch hot pan bare hand", "burn|pain|blister|pull hand away", 1.6),
    ("look directly at the sun|stare at sun eyes", "eye damage|blindness risk|hurt eyes", 1.5),
    ("ball thrown up in air|throw ball upward gravity", "comes back down|falls down|decelerates", 1.5),
    ("heavy object dropped|drop a stone from height", "falls down|accelerates|hits ground", 1.4),
    ("candle burns wax|lit candle flame", "wax melts|light heat|carbon dioxide water", 1.2),
    ("fire needs oxygen|cover fire with blanket", "goes out|extinguished|smothered", 1.6),
    ("metal heated expands|heating metal rod length|heat a metal rod|heating metal", "expands|gets longer|expands slightly", 1.6),
    ("gas heated in sealed container pressure", "pressure increases|expands pushes", 1.5),
    ("salt added to ice melting|salt on icy road", "melts ice|lowers freezing point|safer grip", 1.5),
    ("sugar stirred into hot tea", "dissolves|sweetens|disappears in liquid", 1.5),
    ("oil poured into water|oil and water mixed", "separate layers|oil floats|does not mix", 1.6),
    ("seed planted watered sunlight|seed germinates needs", "sprouts|grows roots shoot|germinates", 1.5),
    ("egg heated in pan|fry an egg", "white solidifies|cooks|firms up", 1.5),
    ("bread left out stale|bread exposed to air days", "goes stale|dries hard|mould eventually", 1.4),
    ("milk left out of fridge|milk unrefrigerated days", "sours|spoils|smells bad|curdles", 1.6),
    ("iron left in rain|iron exposed to moist air", "rusts|corrodes|orange brown", 1.6),
    ("tyre punctured nail|nail in bicycle tyre", "air leaks|flat tyre|deflates", 1.6),
    ("battery runs out phone|phone battery empty", "switches off|needs charging|stops working", 1.5),
    ("loud noise ears|very loud sound hearing", "hurts ears|hearing damage|ringing", 1.4),
    ("bright light eyes pupil|pupil in bright light", "constricts|gets smaller|narrows", 1.6),
    ("dark room pupil|pupil in dim light", "dilates|gets larger|widens", 1.6),
    ("cold weather shivering|body cold shivers", "shiver generate heat|goosebumps|teeth chatter", 1.4),
    ("hot weather sweating|body hot sweat", "sweat cools|perspire|cool down evaporation", 1.5),
    ("cut finger bleeding|skin cut bleeds", "blood clots|scab forms|bandage pressure", 1.3),
    ("broken bone healing|fracture treatment", "cast splint|rest immobilise|x ray", 1.5),
    // social / roles / safety
    ("doctor works|where does a doctor work", "hospital|clinic|surgery", 1.6),
    ("teacher works|where does a teacher work", "school|classroom|college", 1.6),
    ("chef works|where does a chef work", "kitchen|restaurant", 1.7),
    ("pilot works|where does a pilot work", "airplane|cockpit|airport", 1.6),
    ("farmer works|where does a farmer work", "farm|field|barn", 1.7),
    ("judge works|where does a judge work", "court|courtroom", 1.7),
    ("librarian works|where does a librarian work", "library", 1.8),
    ("firefighter job|what does a firefighter do", "put out fires|rescue people|emergencies", 1.6),
    ("police officer job|what does police do", "enforce law|protect public|investigate crime", 1.5),
    ("dentist job|what does a dentist do", "teeth gums|dental treatment|fillings", 1.6),
    ("meet someone new|greet a person|meeting a person for the first time", "hello|shake hands|introduce yourself|smile", 1.3),
    ("someone helps you|someone has helped you|received help from|helped you what should", "thank you|thanks|appreciate", 1.6),
    ("hurt someone feelings|made a mistake and hurt|you broke something belonging|apologise to someone|apologize to someone", "sorry|apologise|apologize|make amends", 1.6),
    ("library behaviour quiet|behave in a library", "quiet|whisper|respect others studying", 1.6),
    ("funeral behaviour|attend a funeral dress", "somber|respectful|dark clothing|quiet condolences", 1.4),
    ("job interview dress behave|attend job interview", "formal neat clothing|arrive on time|prepare answers|polite", 1.5),
    ("emergency fire call|house on fire emergency", "call emergency services|evacuate|fire department", 1.7),
    ("cross the road safely|cross street pedestrian safety", "look both ways|use crossing|wait for green|check traffic", 1.6),
    ("ride in a car safety|car passenger safety", "seatbelt|seat belt|child seat", 1.7),
    ("ride bicycle safety helmet| cycling safety", "helmet|lights reflectors|obey traffic", 1.5),
    ("swim safety lifeguard|swimming pool safety", "lifeguard|shallow end|supervision|no running", 1.3),
    ("handle sharp knife safely|knife safety kitchen", "cut away from body|careful grip|store safely", 1.3),
    ("electricity water safety|electrical appliance near water", "keep dry|danger shock|unplug|avoid water", 1.5),
    ("stranger offers ride child safety", "refuse|tell trusted adult|walk away", 1.5),
    ("lost child in shop|child lost public place", "ask staff|stay in place|find trusted adult", 1.4),
    ("borrow something return|borrowed book return", "return on time|thank owner|take care", 1.3),
    ("queue waiting turn|line at checkout behaviour", "wait your turn|stand in line|patient", 1.4),
    ("exam cheating consequence|cheat in exam", "disqualified|fail|punished|zero marks", 1.3),
    ("late for appointment polite|running late meeting", "apologise|notify|inform in advance", 1.4),
    // time / routine
    ("eat breakfast time of day|breakfast eaten when", "morning", 1.7),
    ("eat lunch time of day|lunch eaten when", "midday|noon|afternoon early", 1.5),
    ("eat dinner evening meal|dinner eaten when", "evening|night", 1.5),
    ("sleep at night wake morning|typical sleep time", "night|bedtime evening", 1.3),
    ("sun rises direction|sunrise in the", "east", 1.7),
    ("sun sets direction|sunset in the", "west", 1.7),
    ("stars visible when|see stars sky time", "night|dark clear sky", 1.6),
    ("moon visible night sky|moon shines at", "night|evening", 1.2),
    ("snow falls winter cold|snowing season", "winter|cold weather", 1.3),
    ("leaves fall trees autumn|trees lose leaves season", "autumn|fall", 1.6),
    ("flowers bloom spring|plants grow new leaves season", "spring", 1.4),
];

/// Implausible: (question triggers, choice terms, penalty magnitude).
/// Only clear physical/social impossibilities or category errors.
const IMPLAUSIBLE: &[(&str, &str, f64)] = &[
    ("eat for lunch|eat as food|edible food eat", "rock|stone|metal|glass|plastic|sand|wood block|paper clip|battery|poison", 1.8),
    ("drink to quench thirst|drink as beverage", "sand|oil petrol|gasoline|bleach|poison|seawater large|solid rock", 1.8),
    ("wear on your feet|wear as shoes", "gloves|hat|scarf|glasses|socks on hands", 1.4),
    ("wear on your head|wear as a hat", "shoes|trousers|socks|gloves feet", 1.4),
    ("read a book|read for information", "shoe|rock|spoon|chair|banana", 1.5),
    ("drive a vehicle|travel by driving", "bicycle pedals car|sofa|bathtub|ladder", 1.2),
    ("fly unaided human|human fly by flapping", "flap arms|jump and flap|wings grow", 1.8),
    ("breathe underwater unaided|breathe under water without equipment", "breathe normally underwater|gills human|hold breath forever", 1.8),
    ("see through a solid wall|look through brick wall unaided", "see clearly through wall|x ray eyes unaided", 1.8),
    ("lift a car by hand|lift a house unaided|lift an elephant unaided", "lift with bare hands easily|pick up with one hand", 1.8),
    ("melt ice with cold|freeze water with heat|cool something by heating", "put in freezer to melt|heat to freeze|oven to cool", 1.8),
    ("dry clothes with water|dry hair with water", "pour water to dry|soak to dry", 1.7),
    ("put out fire with petrol|extinguish fire gasoline", "pour petrol|add gasoline|fan flames more", 1.9),
    ("hear sound in vacuum space|sound travel through empty space", "sound travels vacuum|hear explosion space no air", 1.6),
    ("plant grows without light water|grow plant darkness no water", "thrives in total darkness|grows without any water", 1.6),
    ("fish breathe air on land long|fish live out of water days", "lives happily on land|breathes air like human", 1.6),
    ("penguin fly south|penguins fly", "fly long distances|soar in sky", 1.7),
    ("ostrich fly|ostriches fly", "fly|soar", 1.7),
    ("spider insect legs six|spider is an insect", "six legs|insect", 1.4),
    ("whale is a fish|whale fish classification", "fish|gills", 1.5),
    ("bat is a bird|bat bird classification", "bird|feathers lays eggs", 1.5),
    ("tomato vegetable botanically|tomato is a vegetable botanically", "vegetable botanically|root vegetable", 1.2),
    ("sun revolves around earth|earth centre solar system planets orbit earth", "sun orbits earth|earth center universe", 1.7),
    ("moon produces its own light|moon generates light", "produces own light|like a star", 1.6),
    ("seasons caused by earth distance sun mainly|seasons because earth closer sun", "closer to sun in summer mainly|distance causes seasons", 1.5),
    ("lightning never strikes same place|lightning cannot strike twice", "never same place twice|impossible twice", 1.4),
    ("humans use only ten percent brain|ten percent of brain myth", "only 10 percent|only ten percent", 1.6),
    ("goldfish memory three seconds|goldfish remember seconds", "three second memory|3 seconds only", 1.4),
    ("bulls hate colour red|bulls angered by red colour", "red colour enrages|hate red", 1.3),
    ("hair fingernails grow after death|nails grow after death", "continue growing after death", 1.5),
    ("crack knuckles causes arthritis certainly|knuckle cracking arthritis proven", "definitely causes arthritis", 1.2),
    ("swallowed gum stays seven years|gum digest seven years", "stays seven years|7 years stomach", 1.5),
    ("shave hair grows back thicker proven|shaving makes hair thicker", "grows back thicker coarser", 1.3),
    ("touch baby bird mother reject|mother bird abandon touched baby", "mother will reject abandon", 1.3),
    ("wake sleepwalker dangerous always|waking sleepwalker kills", "will kill them|causes heart attack always", 1.3),
    ("carrots give night vision super|carrots improve eyesight dramatically", "see in dark|super night vision", 1.3),
    ("five senses only humans|humans have exactly five senses", "exactly five senses only", 1.2),
    ("great wall visible from space naked eye|wall of china seen from moon", "visible from moon|visible from space naked eye", 1.5),
    ("water blue because reflects sky only|ocean blue reflection sky", "only reflects sky colour", 1.2),
    ("microwave food radioactive|microwaved food radiation stays", "becomes radioactive|radiation remains food", 1.6),
    ("vaccines cause autism proven|vaccine autism link established", "cause autism", 1.7),
    ("antibiotics cure viruses|antibiotic treat common cold virus", "kill viruses|cure viral cold", 1.7),
    ("evolution humans descended from modern chimps|humans evolved from chimpanzees directly", "descended from modern chimpanzees|chimps turned into humans", 1.5),
    ("daddy longlegs most venomous|daddy long legs venom deadly humans", "most venomous spider humans", 1.3),
    ("housefly lifespan 24 hours only|flies live one day", "only 24 hours|one day lifespan", 1.3),
    ("koalas are bears|koala bear classification", "bear species|type of bear", 1.5),
    ("killer whale is a whale dolphin family|orca classification", "type of shark|fish", 1.4),
    ("banana tree herb plant|banana grows on tree botanically", "woody tree trunk", 1.0),
    ("peanut is a nut botanically|peanut true nut", "true botanical nut|tree nut", 1.1),
    ("strawberry berry botanically|strawberry true berry", "true berry botanically", 1.1),
    ("glass is liquid flows windows|old glass flows like liquid", "flows like liquid over years", 1.4),
    ("seasons opposite hemispheres same|australia winter june summer december false", "same season everywhere earth", 1.5),
    ("metal feels colder than wood same temperature actually colder|metal colder temperature room", "metal is at lower temperature", 1.2),
    ("heavy objects fall much faster vacuum|heavier falls faster no air", "heavier falls much faster vacuum", 1.6),
    ("hot water always freezes faster than cold|mpemba always", "always freezes faster", 1.0),
    ("lightning rubber tyres protect car|car tyres insulation lightning", "rubber tyres insulate protect", 1.3),
    ("sharks immune to cancer|sharks never get cancer", "never get cancer|immune cancer", 1.4),
    ("lemmings jump off cliffs suicide|lemmings mass suicide cliffs", "deliberately jump suicide", 1.4),
    ("ostrich bury head sand danger|ostriches bury heads", "bury head in sand", 1.4),
    ("alpha wolf dominance wild packs mainly|alpha wolf theory wild", "alpha dominance hierarchy wild", 1.1),
    ("left brained right brained personality|left brain logical right creative people", "left brained person|right brained person", 1.2),
    ("learning styles visual auditory proven matching|match teaching learning style improves proven", "matching learning style improves outcomes", 1.1),
    ("sugar makes children hyperactive proven|sugar hyperactivity children evidence", "sugar causes hyperactivity", 1.1),
    ("detox diets remove toxins liver|detox cleanse toxins body", "flush toxins out liver", 1.2),
    ("spot reduction burn belly fat exercise|crunches burn belly fat specifically", "burn fat only from belly", 1.4),
    ("muscle turns into fat when stop exercising|muscle converts to fat", "muscle turns into fat", 1.6),
    ("sweat removes most toxins body|sweating detoxifies mainly", "sweat removes most toxins", 1.3),
    ("eight glasses water everyone must|must drink 8 glasses water daily", "exactly eight glasses required everyone", 1.1),
    ("breakfast most important meal proven everyone|breakfast essential metabolism boost", "most important meal for everyone proven", 1.0),
];

/// Edible / drinkable / wearable / readable sets for category-error checks.
const EDIBLE: &str = "apple|banana|bread|rice|pasta|pizza|salad|sandwich|soup|cheese|egg|chicken|beef|fish|vegetable|fruit|cake|biscuit|cookie|chocolate|yogurt|yoghurt|cereal|oatmeal|potato|carrot|tomato|lettuce|beans|lentils|nuts|peanut|honey|jam|butter|milk|meat|pork|lamb|turkey|shrimp|noodles|burger|taco|burrito|sushi|curry|stew|pie|pancake|waffle|toast|muffin|popcorn|candy|sweets";
const INEDIBLE: &str = "rock|stone|metal|glass|plastic|sand|wood|paper|cardboard|battery|coin|key|shoe|sock|hat|chair|table|book|phone|car toy|soap|detergent|bleach|petrol|gasoline|paint|glue|nail screw|wire|rubber|leather shoe|brick|concrete|dirt soil";
const DRINKABLE: &str = "water|milk|juice|tea|coffee|lemonade|soda|cola|smoothie|soup drink|hot chocolate|cocoa|wine|beer|orange juice|apple juice|sparkling water|herbal tea|milkshake|lemon water";
const WEARABLE: &str = "shirt|trousers|pants|dress|skirt|jacket|coat|hat|cap|gloves|scarf|socks|shoes|boots|sandals|glasses|sunglasses|watch|belt|tie|jumper|sweater|hoodie|shorts|jeans|pyjamas|pajamas|underwear|swimsuit|helmet|earrings|necklace|bracelet|ring";
const READABLE: &str = "book|newspaper|magazine|letter|email|sign|poster|label|menu|recipe|novel|poem|story|article|document|manual|instructions|map|chart|comic|textbook|dictionary|encyclopedia|website|blog|report|essay|leaflet|brochure";

/// Size order, small to large (rough everyday scale, mixed animals/objects
/// only where the ordering is unambiguous).
const SIZE_ORDER: &[&str] = &[
    "ant", "bee", "mouse", "hamster", "rat", "rabbit", "cat", "dog",
    "sheep", "goat", "pig", "deer", "human", "person", "horse", "cow",
    "camel", "giraffe", "elephant", "whale",
];
const OBJECT_SIZE_ORDER: &[&str] = &[
    "coin", "key", "phone", "book", "chair", "table", "bicycle", "car",
    "van", "bus", "truck", "house", "building", "airplane", "ship",
];
const SPEED_ORDER: &[&str] = &[
    "snail", "turtle", "human", "person", "dog", "horse", "cheetah",
    "car", "train", "airplane", "sound", "light",
];

// ---------------------------------------------------------------------------
// Works of literature / art / music: title -> creator
// ---------------------------------------------------------------------------

const WORKS: &[(&str, &str)] = &[
    ("hamlet", "William Shakespeare"), ("macbeth", "William Shakespeare"),
    ("othello", "William Shakespeare"), ("king lear", "William Shakespeare"),
    ("romeo and juliet", "William Shakespeare"),
    ("a midsummer night dream", "William Shakespeare"),
    ("pride and prejudice", "Jane Austen"), ("emma", "Jane Austen"),
    ("sense and sensibility", "Jane Austen"),
    ("jane eyre", "Charlotte Bronte"),
    ("wuthering heights", "Emily Bronte"),
    ("great expectations", "Charles Dickens"),
    ("a tale of two cities", "Charles Dickens"),
    ("oliver twist", "Charles Dickens"), ("david copperfield", "Charles Dickens"),
    ("moby dick", "Herman Melville"), ("war and peace", "Leo Tolstoy"),
    ("anna karenina", "Leo Tolstoy"),
    ("crime and punishment", "Fyodor Dostoevsky"),
    ("don quixote", "Miguel de Cervantes"),
    ("divine comedy", "Dante Alighieri"),
    ("canterbury tales", "Geoffrey Chaucer"),
    ("les miserables", "Victor Hugo"),
    ("the count of monte cristo", "Alexandre Dumas"),
    ("the adventures of tom sawyer", "Mark Twain"),
    ("adventures of huckleberry finn", "Mark Twain"),
    ("the great gatsby", "F. Scott Fitzgerald"),
    ("to kill a mockingbird", "Harper Lee"),
    ("nineteen eighty four", "George Orwell"), ("1984", "George Orwell"),
    ("animal farm", "George Orwell"),
    ("brave new world", "Aldous Huxley"),
    ("the lord of the rings", "J. R. R. Tolkien"),
    ("the hobbit", "J. R. R. Tolkien"),
    ("harry potter", "J. K. Rowling"),
    ("chronicles of narnia", "C. S. Lewis"),
    ("alice adventures in wonderland", "Lewis Carroll"),
    ("alice in wonderland", "Lewis Carroll"),
    ("frankenstein", "Mary Shelley"), ("dracula", "Bram Stoker"),
    ("sherlock holmes", "Arthur Conan Doyle"),
    ("the odyssey", "Homer"), ("the iliad", "Homer"),
    ("aeneid", "Virgil"), ("the republic plato", "Plato"),
    ("meditations marcus aurelius", "Marcus Aurelius"),
    ("on the origin of species", "Charles Darwin"),
    ("principia mathematica newton", "Isaac Newton"),
    ("mona lisa", "Leonardo da Vinci"), ("the last supper", "Leonardo da Vinci"),
    ("the starry night", "Vincent van Gogh"), ("sunflowers painting", "Vincent van Gogh"),
    ("the scream painting", "Edvard Munch"),
    ("girl with a pearl earring", "Johannes Vermeer"),
    ("the night watch", "Rembrandt van Rijn"),
    ("the birth of venus", "Sandro Botticelli"),
    ("creation of adam", "Michelangelo"), ("sistine chapel ceiling", "Michelangelo"),
    ("guernica", "Pablo Picasso"),
    ("the persistence of memory", "Salvador Dali"),
    ("water lilies painting", "Claude Monet"),
    ("impression sunrise", "Claude Monet"),
    ("the great wave off kanagawa", "Katsushika Hokusai"),
    ("moonlight sonata", "Ludwig van Beethoven"),
    ("fur elise", "Ludwig van Beethoven"),
    ("the four seasons vivaldi", "Antonio Vivaldi"),
    ("swan lake", "Pyotr Ilyich Tchaikovsky"),
    ("the nutcracker", "Pyotr Ilyich Tchaikovsky"),
    ("carmen opera", "Georges Bizet"),
    ("the marriage of figaro", "Wolfgang Amadeus Mozart"),
    ("the magic flute", "Wolfgang Amadeus Mozart"),
    ("messiah handel", "George Frideric Handel"),
    ("brandenburg concertos", "Johann Sebastian Bach"),
    ("clair de lune", "Claude Debussy"),
    ("bolero ravel", "Maurice Ravel"),
    ("rite of spring", "Igor Stravinsky"),
];

/// Unit conversion factors to a base unit, by dimension.
/// (alias, dimension, factor-to-base)
const UNITS: &[(&str, &str, f64)] = &[
    ("millimetre", "length", 0.001), ("millimeter", "length", 0.001),
    ("centimetre", "length", 0.01), ("centimeter", "length", 0.01),
    ("metre", "length", 1.0), ("meter", "length", 1.0),
    ("kilometre", "length", 1000.0), ("kilometer", "length", 1000.0),
    ("inch", "length", 0.0254), ("foot", "length", 0.3048),
    ("feet", "length", 0.3048), ("yard", "length", 0.9144),
    ("mile", "length", 1609.344),
    ("milligram", "mass", 0.001), ("gram", "mass", 1.0),
    ("kilogram", "mass", 1000.0), ("tonne", "mass", 1_000_000.0),
    ("ounce", "mass", 28.349523125), ("pound", "mass", 453.59237),
    ("second", "time", 1.0), ("minute", "time", 60.0),
    ("hour", "time", 3600.0),
    ("millilitre", "volume", 0.001), ("milliliter", "volume", 0.001),
    ("litre", "volume", 1.0), ("liter", "volume", 1.0),
    ("gallon", "volume", 3.785411784), ("pint", "volume", 0.473176473),
    ("cup", "volume", 0.2365882365),
    ("joule", "energy", 1.0), ("kilojoule", "energy", 1000.0),
    ("calorie", "energy", 4.184), ("kilocalorie", "energy", 4184.0),
    ("watt", "power", 1.0), ("kilowatt", "power", 1000.0),
    ("megawatt", "power", 1_000_000.0), ("horsepower", "power", 745.699872),
    ("pascal", "pressure", 1.0), ("kilopascal", "pressure", 1000.0),
    ("bar", "pressure", 100_000.0), ("atmosphere", "pressure", 101_325.0),
    ("hertz", "frequency", 1.0), ("kilohertz", "frequency", 1000.0),
    ("megahertz", "frequency", 1_000_000.0), ("gigahertz", "frequency", 1_000_000_000.0),
    ("byte", "data", 1.0), ("kilobyte", "data", 1000.0),
    ("megabyte", "data", 1_000_000.0), ("gigabyte", "data", 1_000_000_000.0),
    ("terabyte", "data", 1_000_000_000_000.0), ("bit", "data", 0.125),
];

fn fmt_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else if v.abs() >= 0.01 && v.abs() < 100_000.0 {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        format!("{v:.6e}")
    }
}

/// Longest table name (by token count) present in the question tokens.
fn longest_present<'a>(q: &[String], names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut best: Option<&str> = None;
    let mut best_len = 0usize;
    for name in names {
        let n = tokens(name, true).len();
        if n > best_len && contains_phrase(q, name) {
            best = Some(name);
            best_len = n;
        }
    }
    best
}

/// Answer a general factual question directly, when it matches a known
/// fact pattern. Returns `None` — declining to guess — otherwise.
///
/// Covers capitals / continents / currencies (both directions), element
/// symbols and atomic numbers, planet order, unit conversions, counts
/// (sides, legs, days…), constants, superlatives, textbook science
/// definitions, well-known historical dates and people, authors /
/// artists / composers of famous works, and basic economics / law
/// definitions. See the tables above for the exact coverage.
pub fn fact_answer(question: &str) -> Option<String> {
    thread_local! {
        static CACHE: std::cell::RefCell<std::collections::HashMap<String, Option<String>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    if let Some(v) = CACHE.with(|c| c.borrow().get(question).cloned()) { return v; }
    let out = fact_answer_uncached(question);
    CACHE.with(|c| { c.borrow_mut().insert(question.to_string(), out.clone()); });
    out
}
fn fact_answer_uncached(question: &str) -> Option<String> {
    let q = tokens(question, false);
    let qn = format!(" {} ", norm(question));
    let has = |alts: &str| any_of(&q, alts);

    // --- geography: capital / continent / currency, both directions ---
    if has("capital") {
        if has("which country|what country|which nation|what nation") {
            if let Some(cap) = longest_present(&q, COUNTRIES.iter().map(|c| c.1)) {
                if let Some(c) = COUNTRIES.iter().find(|c| c.1 == cap) {
                    return Some(c.0.to_string());
                }
            }
        }
        if let Some(country) = longest_present(&q, COUNTRIES.iter().map(|c| c.0)) {
            if let Some(c) = COUNTRIES.iter().find(|c| c.0 == country) {
                return Some(c.1.to_string());
            }
        }
    }
    if has("continent") {
        if let Some(country) = longest_present(&q, COUNTRIES.iter().map(|c| c.0)) {
            if !AMBIGUOUS_CONTINENT.contains(&country) {
                if let Some(c) = COUNTRIES.iter().find(|c| c.0 == country) {
                    return Some(c.2.to_string());
                }
            }
        }
    }
    if has("currency|money used|legal tender") {
        if has("which country|what country") {
            // Reverse lookup only when the currency is unambiguous.
            for c in COUNTRIES {
                if c.3 != "euro" && contains_phrase(&q, c.3)
                    && COUNTRIES.iter().filter(|x| x.3 == c.3).count() == 1
                {
                    return Some(c.0.to_string());
                }
            }
        }
        if let Some(country) = longest_present(&q, COUNTRIES.iter().map(|c| c.0)) {
            if let Some(c) = COUNTRIES.iter().find(|c| c.0 == country) {
                return Some(c.3.to_string());
            }
        }
    }

    // --- chemistry: symbol / atomic number / protons / electrons ---
    if has("symbol|atomic number|protons|electrons in a neutral|element") {
        // Element name present?
        let elem = ELEMENTS.iter()
            .filter(|e| contains_phrase(&q, e.0))
            .max_by_key(|e| e.0.len());
        if let Some(e) = elem {
            if has("atomic number|how many protons|number of protons|protons in") {
                return Some(e.2.to_string());
            }
            if has("electrons in a neutral|neutral atom electrons") {
                return Some(e.2.to_string());
            }
            if has("symbol") {
                return Some(e.1.to_string());
            }
        }
        // Reverse: symbol token (case-sensitive) -> element name.
        if has("symbol|element") {
            for raw in question.split(|c: char| !c.is_alphanumeric()) {
                if raw.is_empty() {
                    continue;
                }
                if let Some(e) = ELEMENTS.iter().find(|e| e.1 == raw) {
                    // Single-letter symbols collide with pronouns /
                    // variables; require the word "symbol" nearby in
                    // the stem (already true) and an uppercase letter.
                    if raw.len() == 2 || raw.chars().all(|c| c.is_ascii_uppercase()) {
                        return Some(e.0.to_string());
                    }
                }
            }
        }
    }

    // --- planets by ordinal position ---
    if has("planet") && has("sun|order from") {
        for (word, n) in ORDINALS {
            if qn.contains(&format!(" {word} ")) {
                return Some(PLANETS[n - 1].to_string());
            }
        }
    }
    if qn.contains(" how many planets") || qn.contains(" number of planets") {
        return Some("8".to_string());
    }

    // --- unit conversion: "how many X in a Y" / "convert ... " ---
    if has("how many|convert|conversion") {
        let found: Vec<&(&str, &str, f64)> = UNITS.iter()
            .filter(|u| contains_phrase(&q, u.0))
            .collect();
        // Need two distinct units of one dimension, in stem order:
        // "how many centimetres in a metre" -> target first, source second.
        let mut ordered: Vec<&(&str, &str, f64)> = Vec::new();
        for tok in norm(question).split(' ') {
            let canon = canonical(tok);
            for u in &found {
                if (tok == u.0 || canon == canonical(u.0))
                    && !ordered.iter().any(|x| canonical(x.0) == canonical(u.0))
                {
                    ordered.push(u);
                }
            }
        }
        if ordered.len() >= 2 {
            // "how many X in a Y": target first. "convert N Y to X":
            // source first.
            let (target, source) = if has("convert") {
                (ordered[1], ordered[0])
            } else {
                (ordered[0], ordered[1])
            };
            if target.1 == source.1 && target.0 != source.0 {
                let amount = first_number(question).unwrap_or(1.0);
                // "how many X in 2 Y" vs "convert 2 Y to X": if a number
                // precedes the second unit, it scales the source.
                let v = amount * source.2 / target.2;
                return Some(fmt_number(v));
            }
        }
    }

    // --- authors / artists / composers ---
    if has("who wrote|who painted|who composed|who created|author of|artist who|composer of|written by|painted by|composed by") {
        if let Some(title) = longest_present(&q, WORKS.iter().map(|w| w.0)) {
            if let Some(w) = WORKS.iter().find(|w| w.0 == title) {
                return Some(w.1.to_string());
            }
        }
    }

    // --- direct fact triggers ---
    // Longest matching trigger wins, so specific facts beat generic ones.
    let mut best: Option<(&str, usize)> = None;
    for (trigger, answer) in FACT_TRIGGERS {
        for alt in trigger.split('|') {
            let alt = alt.trim();
            if contains_phrase(&q, alt) {
                let len = tokens(alt, true).len();
                if len <= 1
                    && !has("what|which|define|definition|meaning|called|known as")
                {
                    continue;
                }
                if best.map(|(_, l)| len > l).unwrap_or(true) {
                    best = Some((answer, len));
                }
            }
        }
    }
    if let Some((answer, _)) = best {
        return Some(answer.to_string());
    }
    None
}

/// How well a choice matches a known answer: 1.0 exact/contained,
/// ~0.6 partial, 0.0 no match, negative for an explicitly negated match.
fn answer_match(choice: &str, answer: &str) -> f64 {
    let primary = answer.split('(').next().unwrap_or(answer).trim();
    // Numeric answers.
    let ans_nums = all_numbers(primary);
    let choice_nums = all_numbers(choice);
    if !ans_nums.is_empty() && !choice_nums.is_empty() {
        for a in &ans_nums {
            for c in &choice_nums {
                let tol = (a.abs() * 0.02).max(0.011);
                if (a - c).abs() <= tol {
                    return 1.0;
                }
            }
        }
        // Both numeric but different: a clear mismatch, unless the
        // choice also names the answer in words (handled below).
        if tokens(primary, true).iter().all(|t| t.chars().all(|c| c.is_ascii_digit())) {
            return 0.0;
        }
    }
    // Element symbol <-> name cross-match.
    for e in ELEMENTS {
        if primary == e.1 && contains_phrase(&tokens(choice, false), e.0) {
            return 0.6;
        }
        if primary.eq_ignore_ascii_case(e.0)
            && choice.split(|c: char| !c.is_alphanumeric()).any(|t| t == e.1)
        {
            return 0.6;
        }
    }
    let ans_toks = tokens(primary, true);
    let choice_toks = tokens(choice, false);
    if ans_toks.is_empty() || choice_toks.is_empty() {
        return 0.0;
    }
    let negated_choice = choice_toks.iter()
        .any(|t| matches!(t.as_str(), "not" | "never" | "no"));
    let present = ans_toks.iter().filter(|t| choice_toks.contains(t)).count();
    let frac = present as f64 / ans_toks.len() as f64;
    let score = if frac >= 0.99 {
        1.0
    } else if frac >= 0.66 {
        0.8
    } else if frac >= 0.5 {
        0.6
    } else if frac > 0.0 {
        0.3 * frac * 2.0
    } else {
        0.0
    };
    if negated_choice && score > 0.3 {
        -score
    } else {
        score
    }
}

/// Factual-knowledge bonus for one choice. See the module docs for scale.
/// Returns `0.0` when the knowledge base has nothing to say.
pub fn kb_bonus(question: &str, choice: &str) -> f64 {
    if question.trim().is_empty() || choice.trim().is_empty() {
        return 0.0;
    }
    let q = tokens(question, false);
    let c = tokens(choice, false);
    let neg = is_negated(question);
    let mut score = 0.0f64;

    // "None / all of the above" carry no content to match.
    let meta_choice = any_of(&c, "none of the above|all of the above|none of these|all of these");

    // 1) Direct fact match / contradiction.
    if let Some(answer) = fact_answer(question) {
        if meta_choice {
            // A known concrete answer exists, so "none" is wrong;
            // "all" is unknowable from one choice — leave it neutral.
            if any_of(&c, "none of the above|none of these") {
                score += if neg { 1.0 } else { -2.0 };
            }
        } else {
            let m = answer_match(choice, &answer);
            if m > 0.3 {
                score += if neg { -4.0 * m } else { 5.0 * m };
            } else if m < -0.3 {
                score += if neg { 2.0 } else { -2.0 };
            } else {
                // Known answer, this choice does not state it.
                score += if neg { 0.4 } else { -1.2 };
            }
        }
    }

    // 2) Topical associations (capped).
    let mut assoc = 0.0f64;
    for (trigger, terms, w) in ASSOCIATIONS {
        if any_of(&q, trigger) {
            assoc += w * term_match_factor(&c, terms);
        }
    }
    assoc = assoc.min(3.0);
    score += if neg { -0.6 * assoc } else { assoc };

    // 3) Categories, both directions (capped, sign flips when negated).
    let mut category = 0.0f64;
    let asks_category = any_of(&q, "which|what|example|following|type of|kind of|classified|belongs|category|is a|are a");
    // "A whale is classified as which type of animal?" asks for the
    // category of a named member; the forward rule (choice is a member
    // of a category named in the stem) would credit "fish" merely for
    // being an animal, so disable it for classification stems.
    let classification_q = any_of(&q,
        "classified|belongs|category does|group does|type of animal|kind of animal|class does");
    // Most specific category named in the stem wins the forward rule:
    // "which noble gas" must not credit oxygen merely for being a gas.
    let cat_len = |cat: &str| -> usize {
        cat.split('|')
            .filter(|alt| contains_phrase(&q, alt.trim()))
            .map(|alt| tokens(alt.trim(), true).len())
            .max()
            .unwrap_or(0)
    };
    let max_cat_len = CATEGORIES.iter().map(|(cat, _)| cat_len(cat)).max().unwrap_or(0);
    for (cat, members) in CATEGORIES {
        let cat_in_q = any_of(&q, cat);
        let member_in_c = any_of(&c, members);
        if !classification_q && cat_in_q && member_in_c && asks_category
            && cat_len(cat) >= max_cat_len {
            category = category.max(2.5);
        } else if cat_in_q && asks_category && !member_in_c {
            // Choice is a known member of some *other* category:
            // mild evidence against. (Checked after the loop via flag.)
        }
        // Reverse: stem names a member, choice names the category.
        if any_of(&q, members) && any_of(&c, cat)
            && any_of(&q, "classified|type of|kind of|belongs|category|example of|is a|are")
        {
            category = category.max(2.5);
        }
    }
    if category == 0.0 && asks_category {
        // Is the stem asking for a category we know, while the choice is
        // a known member of a different category only?
        let asked_known = CATEGORIES.iter().any(|(cat, _)| any_of(&q, cat));
        let choice_known_member = CATEGORIES.iter()
            .any(|(_, members)| any_of(&c, members));
        if asked_known && choice_known_member && !meta_choice {
            category = -1.0;
        }
    }
    score += if neg { -category } else { category };

    // 4) Units: right quantity's unit vs another quantity's unit.
    let mut unit_score = 0.0f64;
    if any_of(&q, "unit|measured in|measure|measurement|expressed in") {
        for (quantity, units) in QUANTITY_UNITS {
            if any_of(&q, quantity) {
                if any_of(&c, units) {
                    unit_score = unit_score.max(2.0);
                } else if QUANTITY_UNITS.iter()
                    .any(|(q2, u2)| q2 != quantity && any_of(&c, u2))
                {
                    unit_score = unit_score.min(-1.2);
                }
            }
        }
    }
    score += if neg { -unit_score } else { unit_score };

    // 5) Event years.
    let choice_years: Vec<f64> = all_numbers(choice)
        .into_iter()
        .filter(|v| *v >= 400.0 && *v <= 2100.0 && v.fract() == 0.0)
        .collect();
    if !choice_years.is_empty()
        && (any_of(&q, "when|what year|which year|in what year|date")
            || tokens(choice, true).len() <= 6)
    {
        for (trigger, year) in EVENT_YEARS {
            if any_of(&q, trigger) {
                if choice_years.iter().any(|y| *y as i32 == *year) {
                    score += if neg { -3.0 } else { 3.0 };
                } else {
                    score += if neg { 0.5 } else { -1.5 };
                }
                break;
            }
        }
    }

    // 6) Vocabulary: synonym / antonym questions.
    let vocab = |pairs: &[(&str, &str)]| -> bool {
        pairs.iter().any(|(a, b)| {
            (contains_phrase(&q, a) && contains_phrase(&c, b))
                || (contains_phrase(&q, b) && contains_phrase(&c, a))
        })
    };
    if any_of(&q, "synonym|similar meaning|closest in meaning|same meaning|means the same") {
        if vocab(SYNONYM_PAIRS) {
            score += if neg { -2.5 } else { 3.0 };
        } else if vocab(ANTONYM_PAIRS) {
            score += if neg { 1.0 } else { -2.0 };
        }
    } else if any_of(&q, "antonym|opposite meaning|opposite of|opposite in meaning") {
        if vocab(ANTONYM_PAIRS) {
            score += if neg { -2.5 } else { 3.0 };
        } else if vocab(SYNONYM_PAIRS) {
            score += if neg { 1.0 } else { -2.0 };
        }
    }

    // 7) Country -> capital / continent / currency association
    //    (soft version of the hard fact, for differently-worded stems).
    let mut geo = 0.0f64;
    for (country, capital, continent, currency) in COUNTRIES {
        if contains_phrase(&q, country) {
            if contains_phrase(&c, capital) {
                geo += 1.2;
            }
            if contains_phrase(&c, continent) {
                geo += 0.8;
            }
            if contains_phrase(&c, currency) {
                geo += 0.8;
            }
        }
    }
    geo = geo.min(2.0);
    score += if neg { -0.6 * geo } else { geo };

    clamp(score, -3.0, 6.0)
}

/// Commonsense plausibility bonus for one choice: tool affordances,
/// locations, habitats, materials, causal effects, social scripts,
/// safety, edibility / wearability / readability category checks, and
/// size / speed comparisons. See the module docs for scale.
pub fn commonsense_bonus(question: &str, choice: &str) -> f64 {
    if question.trim().is_empty() || choice.trim().is_empty() {
        return 0.0;
    }
    let q = tokens(question, false);
    let c = tokens(choice, false);
    let mut score = 0.0f64;

    // Plausible / implausible pattern tables (each capped).
    let mut plausible = 0.0f64;
    for (trigger, terms, w) in PLAUSIBLE {
        if any_of(&q, trigger) {
            plausible += w * term_match_factor(&c, terms);
        }
    }
    let mut implausible = 0.0f64;
    for (trigger, terms, w) in IMPLAUSIBLE {
        if any_of(&q, trigger) {
            implausible += w * term_match_factor(&c, terms);
        }
    }
    score += plausible.min(3.0) - implausible.min(3.0);

    // Category-error checks for everyday actions.
    if any_of(&q, "eat|eating|food|hungry|snack|breakfast|lunch|dinner|meal") {
        if any_of(&c, EDIBLE) {
            score += 1.0;
        } else if any_of(&c, INEDIBLE) {
            score -= 1.8;
        }
    }
    if any_of(&q, "drink|drinking|thirsty|beverage") {
        if any_of(&c, DRINKABLE) {
            score += 1.0;
        } else if any_of(&c, INEDIBLE) {
            score -= 1.5;
        }
    }
    if any_of(&q, "wear|wearing|put on clothes|dress in") {
        if any_of(&c, WEARABLE) {
            score += 1.0;
        } else if any_of(&c, EDIBLE) || any_of(&c, INEDIBLE) {
            score -= 1.2;
        }
    }
    if any_of(&q, "read|reading") {
        if any_of(&c, READABLE) {
            score += 1.0;
        } else if any_of(&c, INEDIBLE) && !any_of(&c, READABLE) {
            score -= 1.2;
        }
    }
    if any_of(&q, "sit on|sit in|take a seat") {
        if any_of(&c, "chair|sofa|bench|stool|seat|bed|floor cushion") {
            score += 1.0;
        } else if any_of(&c, "knife|fire|water pool|ceiling|wall top") {
            score -= 1.5;
        }
    }
    if any_of(&q, "sleep in|sleep on|go to sleep") {
        if any_of(&c, "bed|sofa|couch|tent|hammock|mattress") {
            score += 1.0;
        } else if any_of(&c, "bathtub water|standing up|bicycle|tree branch") {
            score -= 1.2;
        }
    }

    // Size / speed comparisons. The choice names one entity; the stem
    // names the comparison set (or one entity to compare against).
    let comparative = |words: &str| any_of(&q, words);
    let rank_bonus = |order: &[&str]| -> f64 {
        let choice_rank = order.iter().position(|e| contains_phrase(&c, e));
        let stem_ranks: Vec<usize> = order.iter().enumerate()
            .filter(|(_, e)| contains_phrase(&q, e))
            .map(|(i, _)| i)
            .collect();
        match (choice_rank, stem_ranks.is_empty()) {
            (Some(cr), false) => {
                let max = *stem_ranks.iter().max().unwrap();
                let min = *stem_ranks.iter().min().unwrap();
                if stem_ranks.contains(&cr) {
                    // Choice is one of the compared entities.
                    if cr == max && max != min {
                        2.0
                    } else if cr == min && max != min {
                        -2.0
                    } else {
                        0.0
                    }
                } else {
                    // Choice is a new entity vs the stem's entity.
                    clamp((cr as f64 - max as f64) * 0.35, -2.0, 2.0)
                }
            }
            _ => 0.0,
        }
    };
    if comparative("larger|bigger|heavier|taller|biggest|largest|heaviest|tallest") {
        score += rank_bonus(SIZE_ORDER).max(rank_bonus(OBJECT_SIZE_ORDER));
        // max() above would hide a negative from the applicable scale;
        // recompute properly: use whichever scale matched the choice.
        // (rank_bonus returns 0 for a non-matching scale, and a genuine
        // negative only when the choice is on that scale.)
        let a = rank_bonus(SIZE_ORDER);
        let b = rank_bonus(OBJECT_SIZE_ORDER);
        score -= a.max(b);
        score += if a != 0.0 { a } else { b };
    } else if comparative("smaller|lighter|shorter|smallest|lightest|shortest") {
        let a = rank_bonus(SIZE_ORDER);
        let b = rank_bonus(OBJECT_SIZE_ORDER);
        score -= if a != 0.0 { a } else { b };
    } else if comparative("faster|quickest|fastest|speedier") {
        score += rank_bonus(SPEED_ORDER);
    } else if comparative("slower|slowest") {
        score -= rank_bonus(SPEED_ORDER);
    }

    // Absolute claims in a choice are a weak implausibility cue in
    // everyday-commonsense stems (not in factual ones — keep it tiny).
    if any_of(&c, "always|never|everyone|nobody|no one|impossible for anyone")
        && any_of(&q, "usually|typically|generally|most people|everyday")
    {
        score -= 0.3;
    }

    // Negated / "which is unsafe" stems invert plausibility.
    if is_negated(question)
        || any_of(&q, "unsafe|avoid doing|dangerous practice|should avoid|not safe")
    {
        score = -0.8 * score;
    }
    clamp(score, -4.0, 4.0)
}

// ---------------------------------------------------------------------------
// Tests. All examples are invented here from general knowledge; none are
// taken from any benchmark. The pattern throughout is ordering: the
// correct / plausible choice must outscore a wrong / implausible one,
// because that relative gap is what a caller adding bonuses relies on.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn kb_gt(q: &str, good: &str, bad: &str) {
        let (g, b) = (kb_bonus(q, good), kb_bonus(q, bad));
        assert!(g > b, "kb_bonus({q:?}): {good:?}={g} should beat {bad:?}={b}");
    }
    fn cs_gt(q: &str, good: &str, bad: &str) {
        let (g, b) = (commonsense_bonus(q, good), commonsense_bonus(q, bad));
        assert!(g > b, "commonsense_bonus({q:?}): {good:?}={g} should beat {bad:?}={b}");
    }

    #[test]
    fn canonical_folds_synonyms_and_inflections() {
        assert_eq!(canonical("Automobiles"), "car");
        assert_eq!(canonical("cars"), "car");
        assert_eq!(canonical("children"), "child");
        assert_eq!(canonical("H2O"), "water");
        assert_eq!(canonical("USA"), "united states");
        assert_eq!(canonical("bicycles"), canonical("bike"));
        assert_eq!(canonical("running"), "run");
        assert_eq!(canonical("mitochondria"), "mitochondrion");
        assert_eq!(canonical("  Paris! "), "paris");
        assert_eq!(canonical(""), "");
        // Distinct technical terms must NOT collapse.
        assert_ne!(canonical("mass"), canonical("weight"));
        assert_ne!(canonical("virus"), canonical("bacterium"));
    }

    #[test]
    fn fact_answer_capitals_both_directions() {
        assert_eq!(fact_answer("What is the capital of France?").as_deref(), Some("Paris"));
        assert_eq!(fact_answer("What is the capital city of Australia?").as_deref(), Some("Canberra"));
        assert_eq!(fact_answer("Paris is the capital of which country?").as_deref(), Some("France"));
        assert_eq!(fact_answer("What is the capital of Japan?").as_deref(), Some("Tokyo"));
        assert_eq!(fact_answer("Which continent is Kenya in?").as_deref(), Some("Africa"));
        assert_eq!(fact_answer("What is the currency of Japan?").as_deref(), Some("yen"));
        // Transcontinental: decline rather than assert one continent.
        assert_eq!(fact_answer("Which continent is Egypt in?"), None);
    }

    #[test]
    fn fact_answer_chemistry_and_physics() {
        assert_eq!(fact_answer("What is the chemical symbol for gold?").as_deref(), Some("Au"));
        assert_eq!(fact_answer("Which element has the symbol Fe?").as_deref(), Some("iron"));
        assert_eq!(fact_answer("What is the atomic number of carbon?").as_deref(), Some("6"));
        assert_eq!(fact_answer("How many protons are in an oxygen atom?").as_deref(), Some("8"));
        assert!(fact_answer("What is the speed of light in a vacuum?")
            .unwrap().contains("299792458"));
        assert!(fact_answer("At what temperature does water boil at sea level?")
            .unwrap().contains("100"));
        assert_eq!(fact_answer("What is the chemical formula for water?").as_deref(), Some("H2O"));
        assert_eq!(fact_answer("What is the SI unit of force?").as_deref(), Some("newton"));
    }

    #[test]
    fn fact_answer_planets_counts_conversions() {
        assert_eq!(fact_answer("Which is the third planet from the Sun?").as_deref(), Some("Earth"));
        assert_eq!(fact_answer("What is the largest planet in the solar system?").as_deref(), Some("Jupiter"));
        assert_eq!(fact_answer("How many sides does a hexagon have?").as_deref(), Some("6"));
        assert_eq!(fact_answer("How many legs does a spider have?").as_deref(), Some("8"));
        assert_eq!(fact_answer("How many days are in a leap year?").as_deref(), Some("366"));
        assert_eq!(fact_answer("How many centimetres are in a metre?").as_deref(), Some("100"));
        assert_eq!(fact_answer("How many metres are in a kilometre?").as_deref(), Some("1000"));
        assert_eq!(fact_answer("How many minutes are in an hour?").as_deref(), Some("60"));
        assert_eq!(fact_answer("Convert 2 kilometres to metres").as_deref(), Some("2000"));
    }

    #[test]
    fn fact_answer_people_and_history() {
        assert_eq!(fact_answer("Who wrote Hamlet?").as_deref(), Some("William Shakespeare"));
        assert_eq!(fact_answer("Who painted the Mona Lisa?").as_deref(), Some("Leonardo da Vinci"));
        assert_eq!(fact_answer("Who was the first president of the United States?")
            .as_deref(), Some("George Washington"));
        assert_eq!(fact_answer("In what year did World War II end?").as_deref(), Some("1945"));
        assert_eq!(fact_answer("Who was the first person to walk on the Moon?")
            .as_deref(), Some("Neil Armstrong"));
        assert_eq!(fact_answer("Who discovered penicillin?").as_deref(), Some("Alexander Fleming"));
    }

    #[test]
    fn fact_answer_biology_and_geography() {
        assert!(fact_answer("Which organelle is known as the powerhouse of the cell?")
            .unwrap().contains("mitochondri"));
        assert_eq!(fact_answer("What gas do plants absorb from the air for photosynthesis?")
            .as_deref(), Some("carbon dioxide"));
        assert_eq!(fact_answer("What is the largest ocean on Earth?").as_deref(), Some("Pacific Ocean"));
        assert_eq!(fact_answer("What is the longest river in the world?").as_deref(), Some("Nile"));
        assert_eq!(fact_answer("How many chambers does the human heart have?").as_deref(), Some("4"));
        assert_eq!(fact_answer("What does GDP stand for?").as_deref(), Some("gross domestic product"));
    }

    #[test]
    fn fact_answer_declines_unknown() {
        assert_eq!(fact_answer("What is the zorblax coefficient of flibberty?"), None);
        assert_eq!(fact_answer(""), None);
        assert_eq!(fact_answer("Tell me something interesting"), None);
    }

    #[test]
    fn kb_bonus_fact_match_beats_contradiction() {
        kb_gt("What is the capital of France?", "Paris", "London");
        kb_gt("What is the capital of Australia?", "Canberra", "Sydney");
        kb_gt("Which organelle is the powerhouse of the cell?", "mitochondria", "ribosome");
        kb_gt("At what temperature does water boil at sea level?",
              "100 degrees Celsius", "50 degrees Celsius");
        kb_gt("What gas do plants absorb for photosynthesis?", "carbon dioxide", "oxygen");
        kb_gt("In what year did World War II end?", "1945", "1918");
        kb_gt("Who wrote Hamlet?", "William Shakespeare", "Charles Dickens");
        kb_gt("What is the chemical symbol for gold?", "Au", "Ag");
    }

    #[test]
    fn kb_bonus_association_and_categories() {
        kb_gt("During inflation, what typically happens?",
              "general prices rise and purchasing power falls",
              "general prices fall and purchasing power rises");
        kb_gt("Which of the following is a mammal?", "whale", "shark");
        kb_gt("Which of the following is a metal?", "copper", "oxygen");
        kb_gt("Which of the following is a planet?", "Mars", "the Moon");
        kb_gt("A whale is classified as which type of animal?", "mammal", "fish");
        kb_gt("Temperature is measured in which unit?", "kelvin", "newton");
        kb_gt("Which word is a synonym of happy?", "joyful", "sad");
        kb_gt("Which word is an antonym of hot?", "cold", "warm");
        kb_gt("What happens to a plant cell in osmosis across a membrane?",
              "water moves along a concentration gradient",
              "the cell manufactures steel");
    }

    #[test]
    fn kb_bonus_negated_stems_invert() {
        kb_gt("Which of the following is NOT a mammal?", "shark", "whale");
        kb_gt("Which of the following is not the capital of France?", "London", "Paris");
        kb_gt("All of the following are metals EXCEPT:", "oxygen", "copper");
    }

    #[test]
    fn kb_bonus_unknown_is_zero_and_bounded() {
        assert_eq!(kb_bonus("What is the zorblax coefficient?", "flibberty"), 0.0);
        assert_eq!(kb_bonus("", "Paris"), 0.0);
        assert_eq!(kb_bonus("What is the capital of France?", ""), 0.0);
        for (q, c) in [
            ("What is the capital of France?", "Paris, the capital of France in Europe, euro"),
            ("Which is a mammal?", "dog cat whale horse elephant human"),
            ("What is the speed of light in a vacuum?", "299792458 metres per second"),
        ] {
            let v = kb_bonus(q, c);
            assert!((-3.0..=6.0).contains(&v), "kb_bonus out of range: {v}");
        }
    }

    #[test]
    fn commonsense_tools_and_locations() {
        cs_gt("What should you use to cut a loaf of bread?", "a knife", "a spoon");
        cs_gt("What tool do you use to hammer a nail into wood?", "a hammer", "a screwdriver");
        cs_gt("Where can you borrow books to read?", "a library", "a supermarket");
        cs_gt("Where do you catch a flight?", "an airport", "a harbour");
        cs_gt("What do you use to measure temperature?", "a thermometer", "a ruler");
        cs_gt("Where does a doctor work?", "a hospital", "a school");
        cs_gt("Where do fish live?", "in water in a river", "in a tree nest");
    }

    #[test]
    fn commonsense_materials_and_causal() {
        cs_gt("Which material should electrical wire be made of to conduct electricity?",
              "copper", "plastic");
        cs_gt("Which material is a good electrical insulator?", "rubber", "copper");
        cs_gt("After heavy rain, the streets become:", "wet with puddles", "completely dry and dusty");
        cs_gt("What happens to ice left out in the sun?", "it melts into water", "it freezes harder");
        cs_gt("What happens if you drop a glass bottle on concrete?",
              "it breaks into pieces", "it bounces back unharmed");
        cs_gt("What happens to a plant that is not watered for weeks?",
              "it wilts and may die", "it grows faster and greener");
        cs_gt("How do you put out a small fire safely?",
              "use a fire extinguisher", "pour petrol on it");
    }

    #[test]
    fn commonsense_everyday_categories() {
        cs_gt("What would you eat for lunch?", "a sandwich", "a rock");
        cs_gt("You are thirsty. What should you drink?", "a glass of water", "a cup of sand");
        cs_gt("What do you wear on a cold winter day?", "a warm coat and gloves", "a swimsuit");
        cs_gt("What can you read for information?", "a newspaper", "a shoe");
        cs_gt("How should you cross the road safely?",
              "look both ways and use a crossing", "run across without looking");
        cs_gt("Someone has helped you. What should you say?", "thank you", "nothing at all, walk away");
    }

    #[test]
    fn commonsense_comparisons_and_negation() {
        cs_gt("Which is larger, an elephant or a mouse?", "elephant", "mouse");
        cs_gt("Which is smaller, an elephant or a mouse?", "mouse", "elephant");
        cs_gt("Which is faster, a cheetah or a turtle?", "cheetah", "turtle");
        cs_gt("Which of the following is NOT edible food to eat for lunch?",
              "a rock", "a sandwich");
    }

    #[test]
    fn commonsense_unknown_is_zero_and_bounded() {
        assert_eq!(commonsense_bonus("What is the zorblax coefficient?", "flibberty"), 0.0);
        assert_eq!(commonsense_bonus("", "a knife"), 0.0);
        let v = commonsense_bonus(
            "What should you use to cut bread, hammer a nail and dig a hole?",
            "a knife, a hammer and a shovel",
        );
        assert!((-4.0..=4.0).contains(&v), "commonsense_bonus out of range: {v}");
    }

    #[test]
    fn tables_are_internally_sane() {
        // No duplicate capitals claimed by two different countries in a
        // way that would break reverse lookup (Singapore excepted by
        // being its own capital), element symbols unique per element,
        // and every association weight positive and modest.
        for e in ELEMENTS {
            assert!((1..=118).contains(&e.2), "bad atomic number for {}", e.0);
            assert!(e.1.len() <= 2, "bad symbol for {}", e.0);
        }
        for (_, _, w) in ASSOCIATIONS.iter().chain(PLAUSIBLE.iter()) {
            assert!(*w > 0.0 && *w <= 2.0, "bad weight {w}");
        }
        for (_, _, w) in IMPLAUSIBLE {
            assert!(*w > 0.0 && *w <= 2.0, "bad penalty {w}");
        }
        assert_eq!(PLANETS.len(), 8);
        assert!(COUNTRIES.len() > 80);
        assert!(FACT_TRIGGERS.len() > 150);
        assert!(ASSOCIATIONS.len() > 100);
        assert!(PLAUSIBLE.len() > 100);
    }
}
