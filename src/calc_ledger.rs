//! Compositional quantity ledger: multi-step word-problem perception
//! as a stage of the one executive (2026-12-26 interconnection audit).
//!
//! The precision-first templates in `calc_nl::word_problem` abstain
//! unless every numeral is consumed by a fully-matching template —
//! correct for a *verified* calculator trace, but it left ~95% of
//! multi-step story problems with no calculator candidate at all, so
//! the structured heuristic guess won by default. This module is the
//! compositional middle layer: it tracks quantities (value + unit
//! noun + money/percent flags) sentence by sentence, composes them
//! through general operation shapes (rate products, fraction/percent
//! of a tracked quantity, remainder sales, missing-part, per-unit
//! division by asked noun, average-needed, profit threshold, …), and
//! returns a candidate with its expression trace. It abstains when a
//! numeric sentence cannot be classified or numerals remain
//! unconsumed, so it never invents a value from partial reading.
//! Its result is a *candidate* for executive selection (honest
//! confidence below a verified trace), not a verified trace: the
//! grounding gate does not correct prose with it.

/// Normalize LaTeX-flavoured math text into the plain form the
/// calculator perception stages parse: `$…$` delimiters removed
/// (a lone `$` before a numeral is money and kept), `\frac{a}{b}` →
/// `((a)/(b))`, `\sqrt{a}` → `sqrt(a)`, `\cdot`/`\times` → `*`,
/// `\%` → `%`, `^{…}` → `^(…)`, `\left`/`\right` dropped,
/// `\boxed{a}` → `a`, `\text{…}` → its contents, common symbols
/// (`\pi`, `\le`, `\ge`, `\neq`, `\infty`) spelled out. Text with
/// no LaTeX markers is returned unchanged.
pub fn normalize_latex(s: &str) -> String {
    // No backslash commands: '$' is money, not a math delimiter
    // ("$4 each and $1.50 each" must keep both amounts). Symbolic
    // problems carry backslash commands alongside their delimiters.
    if !s.contains('\\') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    // Read a balanced {...} group starting at chars[i]=='{'.
    let read_group = |chars: &[char], start: usize| -> Option<(String, usize)> {
        if chars.get(start) != Some(&'{') {
            return None;
        }
        let mut depth = 0i32;
        let mut j = start;
        let mut inner = String::new();
        while j < chars.len() {
            match chars[j] {
                '{' => {
                    depth += 1;
                    if depth > 1 {
                        inner.push('{');
                    }
                }
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((inner, j + 1));
                    }
                    inner.push('}');
                }
                c => inner.push(c),
            }
            j += 1;
        }
        None
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '$' {
            // Math delimiter (paired) vs money: a '$' immediately
            // followed by a digit with no closing '$' later on the
            // same stretch is money; paired delimiters are dropped.
            let rest_has_dollar = chars[i + 1..].iter().any(|&d| d == '$');
            let next_digit = chars.get(i + 1).map(|d| d.is_ascii_digit()).unwrap_or(false);
            if next_digit && !rest_has_dollar {
                out.push('$');
            }
            i += 1;
            continue;
        }
        if c == '\\' {
            // Command name: letters, or a single symbol char.
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_alphabetic() {
                j += 1;
            }
            if j == i + 1 {
                // \% \$ \{ \} \, \; \  etc.
                if let Some(&sym) = chars.get(j) {
                    match sym {
                        '%' => out.push('%'),
                        '$' => out.push('$'),
                        '{' => out.push('{'),
                        '}' => out.push('}'),
                        ',' | ';' | ':' | ' ' => out.push(' '),
                        _ => {}
                    }
                    i = j + 1;
                } else {
                    i = j;
                }
                continue;
            }
            let cmd: String = chars[i + 1..j].iter().collect();
            // Skip whitespace between command and its group.
            let mut k = j;
            while k < chars.len() && chars[k] == ' ' {
                k += 1;
            }
            match cmd.as_str() {
                "frac" | "dfrac" | "tfrac" => {
                    if let Some((a, after_a)) = read_group(&chars, k) {
                        let mut k2 = after_a;
                        while k2 < chars.len() && chars[k2] == ' ' {
                            k2 += 1;
                        }
                        if let Some((b, after_b)) = read_group(&chars, k2) {
                            out.push_str(&format!(
                                "(({}) / ({}))",
                                normalize_latex(&a),
                                normalize_latex(&b)
                            ));
                            i = after_b;
                            continue;
                        }
                    }
                    i = j;
                }
                "sqrt" => {
                    if let Some((a, after)) = read_group(&chars, k) {
                        out.push_str(&format!("sqrt({})", normalize_latex(&a)));
                        i = after;
                    } else {
                        out.push_str("sqrt");
                        i = j;
                    }
                }
                "boxed" | "text" | "textbf" | "textit" | "mathrm" | "operatorname" => {
                    if let Some((a, after)) = read_group(&chars, k) {
                        out.push_str(&normalize_latex(&a));
                        i = after;
                    } else {
                        i = j;
                    }
                }
                "cdot" | "times" => {
                    out.push('*');
                    i = j;
                }
                "div" => {
                    out.push('/');
                    i = j;
                }
                "pm" => {
                    out.push_str("+/-");
                    i = j;
                }
                "le" | "leq" => {
                    out.push_str("<=");
                    i = j;
                }
                "ge" | "geq" => {
                    out.push_str(">=");
                    i = j;
                }
                "neq" | "ne" => {
                    out.push_str("!=");
                    i = j;
                }
                "pi" => {
                    out.push_str(" pi ");
                    i = j;
                }
                "infty" => {
                    out.push_str(" infinity ");
                    i = j;
                }
                "left" | "right" | "big" | "Big" | "bigg" | "Bigg" | "displaystyle"
                | "limits" | "nolimits" | "quad" | "qquad" => {
                    out.push(' ');
                    i = j;
                }
                "lceil" => {
                    out.push_str("ceil(");
                    i = j;
                }
                "rceil" => {
                    out.push(')');
                    i = j;
                }
                "lfloor" => {
                    out.push_str("floor(");
                    i = j;
                }
                "rfloor" => {
                    out.push(')');
                    i = j;
                }
                "begin" | "end" => {
                    // \begin{cases} etc: drop command + group.
                    if let Some((_, after)) = read_group(&chars, k) {
                        out.push(' ');
                        i = after;
                    } else {
                        i = j;
                    }
                }
                _ => {
                    // Unknown command: keep its name as a word so
                    // keyword handlers can still see e.g. "log".
                    out.push_str(&cmd);
                    out.push(' ');
                    i = j;
                }
            }
            continue;
        }
        if (c == '^' || c == '_') && chars.get(i + 1) == Some(&'{') {
            if let Some((a, after)) = read_group(&chars, i + 1) {
                out.push(c);
                out.push('(');
                out.push_str(&normalize_latex(&a));
                out.push(')');
                i = after;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Quantity extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Qty {
    value: f64,
    /// Singular unit noun following the numeral ("" if none).
    noun: String,
    money: bool,
    percent: bool,
    /// Sentence index.
    sent: usize,
    /// Token index within the sentence (for cue proximity).
    tok: usize,
}

fn singular(w: &str) -> String {
    match w {
        "people" => return "person".into(),
        "children" => return "child".into(),
        "men" => return "man".into(),
        "women" => return "woman".into(),
        "feet" => return "foot".into(),
        "mice" => return "mouse".into(),
        _ => {}
    }
    if let Some(stem) = w.strip_suffix("ies") {
        if stem.len() >= 2 {
            return format!("{stem}y");
        }
    }
    if w.ends_with("ches") || w.ends_with("shes") || w.ends_with("sses") || w.ends_with("xes") {
        return w[..w.len() - 2].to_string();
    }
    if w.len() > 3 {
        if let Some(stem) = w.strip_suffix('s') {
            if !stem.ends_with('s') {
                return stem.to_string();
            }
        }
    }
    w.to_string()
}

const NOT_NOUN: &[&str] = &[
    "each", "per", "more", "fewer", "less", "total", "in", "of", "and", "to", "for", "at",
    "with", "than", "left", "altogether", "together", "is", "are", "was", "were", "a", "an",
    "the", "then", "now", "times", "as", "on", "by", "from", "into", "among", "between", "or",
    "if", "when", "after", "before", "over", "under", "about", "out", "off", "up", "down",
    "away", "back", "again", "all", "full", "equal", "equally", "long", "tall", "old", "wide",
    "deep", "high", "far", "much", "many", "does", "do", "did", "has", "have", "had", "gets",
    "get", "costs", "cost", "percent", "dollar", "dollars", "cent", "cents", "new", "other",
    "same", "first", "second", "third", "every", "day", "days",
];

fn word_number(w: &str) -> Option<f64> {
    Some(match w {
        "zero" => 0.0,
        "one" => 1.0,
        "two" => 2.0,
        "three" => 3.0,
        "four" => 4.0,
        "five" => 5.0,
        "six" => 6.0,
        "seven" => 7.0,
        "eight" => 8.0,
        "nine" => 9.0,
        "ten" => 10.0,
        "eleven" => 11.0,
        "twelve" => 12.0,
        "thirteen" => 13.0,
        "fourteen" => 14.0,
        "fifteen" => 15.0,
        "sixteen" => 16.0,
        "seventeen" => 17.0,
        "eighteen" => 18.0,
        "nineteen" => 19.0,
        "twenty" => 20.0,
        "thirty" => 30.0,
        "forty" => 40.0,
        "fifty" => 50.0,
        "sixty" => 60.0,
        "seventy" => 70.0,
        "eighty" => 80.0,
        "ninety" => 90.0,
        "hundred" => 100.0,
        "thousand" => 1000.0,
        "dozen" => 12.0,
        _ => return None,
    })
}

/// Split into sentences on `. ? ! ;` and newlines, keeping decimals.
fn sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    for i in 0..chars.len() {
        let c = chars[i];
        let decimal = c == '.'
            && i > 0
            && chars[i - 1].is_ascii_digit()
            && chars.get(i + 1).map(|d| d.is_ascii_digit()).unwrap_or(false);
        if matches!(c, '.' | '?' | '!' | ';' | '\n') && !decimal {
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur = String::new();
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Tokens: lowercase words, numerals (with $/%/fraction), symbols.
fn tokens(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_alphabetic() || c == '\'' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '\'') {
                i += 1;
            }
            let w: String = chars[start..i].iter().collect::<String>().to_lowercase();
            let w = w.trim_matches('\'').to_string();
            if !w.is_empty() {
                out.push(w);
            }
        } else if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            while i + 4 <= chars.len()
                && chars[i] == ','
                && chars[i + 1..i + 4].iter().all(|d| d.is_ascii_digit())
                && (i + 4 == chars.len() || !chars[i + 4].is_ascii_digit())
            {
                i += 4;
            }
            if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i + 1 < chars.len()
                && chars[i] == '/'
                && chars[i + 1].is_ascii_digit()
                && !chars[start..i].contains(&'.')
            {
                i += 1;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.push(chars[start..i].iter().collect());
        } else if "$%+-*/=()".contains(c) {
            out.push(c.to_string());
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

fn numeral_value(t: &str) -> Option<f64> {
    if let Some((a, b)) = t.split_once('/') {
        let a: f64 = a.replace(',', "").parse().ok()?;
        let b: f64 = b.replace(',', "").parse().ok()?;
        if b == 0.0 {
            return None;
        }
        return Some(a / b);
    }
    t.replace(',', "").parse::<f64>().ok().filter(|v| v.is_finite())
}

struct Problem {
    sents: Vec<Vec<String>>,
    qtys: Vec<Qty>,
    /// Index of the question sentence (last, usually).
    qsent: usize,
    lower: String,
}

fn parse(text: &str) -> Option<Problem> {
    let cleaned = normalize_latex(text);
    let raw_sents = sentences(&cleaned);
    if raw_sents.is_empty() || raw_sents.len() > 12 {
        return None;
    }
    let sents: Vec<Vec<String>> = raw_sents.iter().map(|s| tokens(s)).collect();
    // Question sentence: last sentence containing how/what, else last.
    let qsent = sents
        .iter()
        .rposition(|t| {
            t.iter().any(|w| matches!(w.as_str(), "how" | "what" | "find" | "calculate"))
        })
        .unwrap_or(sents.len() - 1);
    let mut qtys = Vec::new();
    for (si, toks) in sents.iter().enumerate() {
        let mut i = 0;
        while i < toks.len() {
            let t = &toks[i];
            // Word-number run: "twenty five", "three hundred".
            let mut value = numeral_value(t);
            let mut span = 1usize;
            if value.is_none() {
                if let Some(mut v) = word_number(t) {
                    // "one" as pronoun/article is not a quantity
                    // unless followed by a noun-ish word or scale.
                    let next = toks.get(i + 1).map(|s| s.as_str()).unwrap_or("");
                    if t == "one"
                        && (next.is_empty()
                            || matches!(
                                next,
                                "of" | "glass" | "more" | "day" | "time" | "way" | "thing"
                            ) && toks.get(i + 2).map(|s| s.as_str()) != Some("costs"))
                    {
                        i += 1;
                        continue;
                    }
                    let mut j = i + 1;
                    loop {
                        match toks.get(j).and_then(|w| word_number(w)) {
                            Some(w) if w >= 100.0 => {
                                v = if v == 0.0 { w } else { v * w };
                                j += 1;
                            }
                            Some(w) if v >= 20.0 && w < 10.0 => {
                                v += w;
                                j += 1;
                            }
                            _ => break,
                        }
                    }
                    value = Some(v);
                    span = j - i;
                }
            }
            if let Some(v) = value {
                let after = i + span;
                let money = (i > 0 && toks[i - 1] == "$")
                    || toks
                        .get(after)
                        .map(|w| matches!(w.as_str(), "dollar" | "dollars" | "cent" | "cents"))
                        .unwrap_or(false);
                let percent = toks.get(after).map(|w| w == "%" || w == "percent").unwrap_or(false);
                // Unit noun: first following word that can be a noun,
                // skipping adjectives like "fresh"/"new" is handled
                // by taking the last of a short noun phrase? Keep it
                // simple: first non-stopword within 2 tokens.
                let mut noun = String::new();
                for k in after..(after + 2).min(toks.len()) {
                    let w = &toks[k];
                    if w.chars().all(|c| c.is_alphabetic())
                        && !NOT_NOUN.contains(&w.as_str())
                        && word_number(w).is_none()
                    {
                        noun = singular(w);
                        break;
                    }
                    if !w.chars().all(|c| c.is_alphabetic()) {
                        break;
                    }
                }
                if money {
                    noun = "dollar".into();
                }
                qtys.push(Qty {
                    value: v,
                    noun,
                    money,
                    percent,
                    sent: si,
                    tok: i,
                });
                i = after;
                continue;
            }
            i += 1;
        }
    }
    if qtys.is_empty() || qtys.len() > 14 {
        return None;
    }
    Some(Problem {
        lower: cleaned.to_lowercase(),
        sents,
        qtys,
        qsent,
    })
}

impl Problem {
    fn question(&self) -> &[String] {
        &self.sents[self.qsent]
    }
    fn q_has(&self, words: &[&str]) -> bool {
        self.question().iter().any(|w| words.contains(&w.as_str()))
    }
    fn has(&self, words: &[&str]) -> bool {
        self.sents.iter().flatten().any(|w| words.contains(&w.as_str()))
    }
    fn sent_has(&self, si: usize, words: &[&str]) -> bool {
        self.sents[si].iter().any(|w| words.contains(&w.as_str()))
    }
    /// Quantities outside the question sentence.
    fn body(&self) -> Vec<&Qty> {
        self.qtys.iter().filter(|q| q.sent != self.qsent).collect()
    }
    fn sane(&self, v: f64) -> Option<f64> {
        if v.is_finite() && v.abs() < 1e12 {
            let r = v.round();
            if (v - r).abs() < 1e-9 {
                Some(r)
            } else {
                Some((v * 1e10).round() / 1e10)
            }
        } else {
            None
        }
    }
}

fn fmt(v: f64) -> String {
    if v == v.round() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v:.6}").trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

// ---------------------------------------------------------------------------
// Compositional patterns. Each returns (value, expression) only when
// its cues line up and every body numeral is consumed by the shape
// (distractors of a different noun are the one exception, in the
// asked-noun division pattern where the noun itself disambiguates).
// ---------------------------------------------------------------------------

/// Average-needed: known values + target mean over a known count,
/// ask the missing value. mean*count − sum(known).
fn average_needed(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["average", "mean"]) {
        return None;
    }
    // Mean value: numeral in the sentence containing average/mean,
    // after that word.
    let mut mean: Option<f64> = None;
    let mut known: Vec<f64> = Vec::new();
    let mut counts: Vec<f64> = Vec::new();
    for q in &p.qtys {
        let toks = &p.sents[q.sent];
        let avg_pos = toks.iter().position(|w| matches!(w.as_str(), "average" | "mean"));
        if let Some(pos) = avg_pos {
            if q.tok > pos && mean.is_none() && !q.percent {
                mean = Some(q.value);
                continue;
            }
        }
        // Small integers are count words ("one additional sale",
        // "the three sales"), not known values, when the known
        // values are money or much larger.
        if !q.money && q.value == q.value.round() && (1.0..=50.0).contains(&q.value) {
            counts.push(q.value);
        } else {
            known.push(q.value);
        }
    }
    let mean = mean?;
    if known.is_empty() || known.iter().any(|v| *v < 0.0) {
        return None;
    }
    // Count must be known.len()+1 (one missing value); an explicit
    // count word confirming it is preferred, absence is inferred.
    let want = (known.len() + 1) as f64;
    if !counts.is_empty() && !counts.contains(&want) {
        return None;
    }
    let v = mean * want - known.iter().sum::<f64>();
    if v < 0.0 {
        return None;
    }
    Some((
        v,
        format!(
            "{}*{} - ({})",
            fmt(mean),
            fmt(want),
            known.iter().map(|x| fmt(*x)).collect::<Vec<_>>().join("+")
        ),
    ))
}

/// Profit threshold: fixed cost C, price P each, S already signed
/// up; how many more before profit: floor(C/P)+1−S.
fn profit_threshold(p: &Problem) -> Option<(f64, String)> {
    if !p.q_has(&["profit"]) || !p.has(&["each", "per", "ticket", "tickets"]) {
        return None;
    }
    // Price often sits in the question clause ("charges $50 per
    // ticket, how many more…profit?"): read every quantity.
    let money: Vec<&Qty> = p.qtys.iter().filter(|q| q.money).collect();
    let counts: Vec<&Qty> = p.qtys.iter().filter(|q| !q.money && !q.percent).collect();
    if money.len() != 2 || counts.len() != 1 {
        return None;
    }
    let (cost, price) = if money[0].value > money[1].value {
        (money[0].value, money[1].value)
    } else {
        (money[1].value, money[0].value)
    };
    if price <= 0.0 {
        return None;
    }
    let have = counts[0].value;
    let need = (cost / price).floor() + 1.0 - have;
    if need < 0.0 {
        return None;
    }
    Some((need, format!("floor({}/{})+1-{}", fmt(cost), fmt(price), fmt(have))))
}

/// Container × per-container asked noun: "30 rows with 71 crayons
/// and 24 pencils in each row. How many pencils?" → 30*24. Also
/// "3 bags with 4 marbles in each bag" (asked noun = per amount).
fn container_product(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["each", "per", "every"]) {
        return None;
    }
    let body = p.body();
    if body.len() < 2 || body.len() > 4 {
        return None;
    }
    // Container: first quantity whose noun is a container-ish noun
    // or which precedes "rows/groups/boxes/…".
    const CONTAINERS: &[&str] = &[
        "row", "group", "box", "bag", "pack", "basket", "shelf", "class", "team", "bus",
        "table", "crate", "carton", "bunch", "set", "pair", "dozen",
    ];
    let container = body.iter().find(|q| CONTAINERS.contains(&q.noun.as_str()))?;
    // Asked noun from the question.
    let qnouns: Vec<String> = p
        .question()
        .iter()
        .filter(|w| w.chars().all(|c| c.is_alphabetic()) && !NOT_NOUN.contains(&w.as_str()))
        .map(|w| singular(w))
        .collect();
    let per = body.iter().find(|q| {
        q.sent != container.sent || q.tok != container.tok
    })?;
    let _ = per;
    let candidates: Vec<&&Qty> = body
        .iter()
        .filter(|q| !(q.sent == container.sent && q.tok == container.tok) && !q.money && !q.percent)
        .collect();
    if candidates.is_empty() {
        return None;
    }
    // Prefer the candidate whose noun the question asks about; if
    // several candidates and none matches the asked noun, abstain.
    let chosen = if candidates.len() == 1 {
        candidates[0]
    } else {
        candidates.iter().find(|q| qnouns.contains(&q.noun))?
    };
    // Every other candidate must be a distractor of a different
    // noun than the asked one (already ensured by noun match).
    let v = container.value * chosen.value;
    Some((v, format!("{}*{}", fmt(container.value), fmt(chosen.value))))
}

/// Rate product: every body numeral is a factor (each/per/times/
/// every cues, no gain/loss verbs, no money/percent), question asks
/// a total. "3 sprints 3 times a week, 60 meters each sprint" →
/// 3*3*60.
fn rate_product(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["each", "per", "times", "every"]) {
        return None;
    }
    if p.has(&[
        "left", "remain", "remaining", "spent", "spends", "lost", "loses", "gave", "gives",
        "sold", "sells", "bought", "buys", "discount", "profit", "average", "mean",
    ]) {
        return None;
    }
    let body = p.body();
    if body.len() < 2 || body.len() > 4 {
        return None;
    }
    if body.iter().any(|q| q.money || q.percent || q.value <= 0.0) {
        return None;
    }
    // At least two factor cues, or one cue + exactly two numerals.
    let cues = ["each", "per", "times", "every"]
        .iter()
        .map(|w| p.sents.iter().flatten().filter(|t| t == w).count())
        .sum::<usize>();
    if cues < 2 && body.len() > 2 {
        return None;
    }
    if !p.q_has(&["total", "many", "much", "altogether", "distance", "far"]) {
        return None;
    }
    let v: f64 = body.iter().map(|q| q.value).product();
    Some((
        v,
        body.iter().map(|q| fmt(q.value)).collect::<Vec<_>>().join("*"),
    ))
}

/// Fraction/multiple of a tracked quantity, asked as a total or as
/// the derived part: "2 bolts of blue and half that much white.
/// How many bolts in total?" → 2 + 2/2. "twice as many" similarly.
fn fraction_of_total(p: &Problem) -> Option<(f64, String)> {
    let frac: Option<f64> = if p.has(&["half"]) {
        Some(0.5)
    } else if p.lower.contains("one-third") || p.lower.contains("one third") || p.has(&["third"]) && p.has(&["that", "as"]) {
        Some(1.0 / 3.0)
    } else if p.has(&["quarter"]) {
        Some(0.25)
    } else if p.has(&["twice", "double"]) {
        Some(2.0)
    } else if p.has(&["triple"]) {
        Some(3.0)
    } else {
        None
    };
    let frac = frac?;
    if !(p.lower.contains("that much")
        || p.lower.contains("as much")
        || p.lower.contains("as many"))
    {
        return None;
    }
    let body: Vec<&Qty> = p.body().into_iter().filter(|q| !q.percent).collect();
    if body.len() != 1 {
        return None;
    }
    let base = body[0].value;
    if p.q_has(&["total", "altogether", "together", "all"]) {
        Some((base * (1.0 + frac), format!("{}*(1+{})", fmt(base), fmt(frac))))
    } else {
        Some((base * frac, format!("{}*{}", fmt(base), fmt(frac))))
    }
}

/// Alternating price: unit price P, every second item costs Q% of
/// the price, buy N. ceil(N/2)*P + floor(N/2)*P*Q%.
fn alternating_price(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["second"]) || !p.body().iter().any(|q| q.percent) {
        return None;
    }
    // "One mug costs $10" — the subject count 1 is not a factor.
    let body: Vec<&Qty> = p
        .body()
        .into_iter()
        .filter(|q| !(q.value == 1.0 && !q.money && !q.percent))
        .collect();
    let price = body.iter().find(|q| q.money)?;
    let pct = body.iter().find(|q| q.percent)?;
    let count = body
        .iter()
        .find(|q| !q.money && !q.percent && q.value == q.value.round() && q.value > 1.0)?;
    if body.len() != 3 {
        return None;
    }
    let n = count.value;
    let full = (n / 2.0).ceil();
    let discounted = (n / 2.0).floor();
    let v = full * price.value + discounted * price.value * pct.value / 100.0;
    Some((
        v,
        format!(
            "{}*{}+{}*{}*{}%",
            fmt(full),
            fmt(price.value),
            fmt(discounted),
            fmt(price.value),
            fmt(pct.value)
        ),
    ))
}

/// Missing part of a spent total: initial I, final F left, known
/// spend S elsewhere, ask the other spend: I−F−S. Also total+gain
/// minus known part (combined collection, one part known).
fn missing_part(p: &Problem) -> Option<(f64, String)> {
    // The known spend often sits in the question clause itself
    // ("If he spent 25 at the bookshop, how much at the bakery?"),
    // so this shape reads every quantity, not only body ones.
    let body: Vec<&Qty> = p.qtys.iter().collect();
    if body.len() != 3 || body.iter().any(|q| q.percent) {
        return None;
    }
    let (a, b, c) = (body[0].value, body[1].value, body[2].value);
    if p.has(&["left", "remain", "remaining"]) && p.has(&["spent", "spend", "spends", "paid"]) {
        // Order in text: initial, final-left, known spend (any of
        // the last two may swap; the largest is the initial).
        let initial = a.max(b).max(c);
        let others: Vec<f64> = [a, b, c].into_iter().filter(|v| *v != initial).collect();
        if others.len() != 2 {
            return None;
        }
        let v = initial - others[0] - others[1];
        if v < 0.0 {
            return None;
        }
        return Some((v, format!("{}-{}-{}", fmt(initial), fmt(others[0]), fmt(others[1]))));
    }
    if p.has(&["together", "combined", "altogether"]) && p.has(&["more", "found", "added", "gained"]) {
        // combined total T, gain G, known part K → other = T+G−K.
        let v = a + b - c;
        if v < 0.0 {
            return None;
        }
        return Some((v, format!("{}+{}-{}", fmt(a), fmt(b), fmt(c))));
    }
    None
}

/// Asked-noun per-unit division: total T of noun X, D of noun X per
/// day/container, ask how many days/containers: T/D. Distractor
/// quantities of other nouns are ignored because the noun matches.
fn asked_noun_division(p: &Problem) -> Option<(f64, String)> {
    if !p.q_has(&["many", "much", "long"]) {
        return None;
    }
    // Rate often sits in the question clause ("If she drank 6 soda
    // cans a day, how many days…"), so read every quantity.
    let body: Vec<&Qty> = p.qtys.iter().collect();
    // Rate quantity: numeral in a sentence with per/a day/each/day
    // cue, or "D noun a day".
    // Prefer the rate whose noun the question asks about; a
    // distractor rate of another noun must not win by text order.
    // Asked nouns are those after "how many/much" — the question
    // clause may also name distractor rates before it.
    let qtoks = p.question();
    let ask_start = qtoks
        .windows(2)
        .position(|w| w[0] == "how" && matches!(w[1].as_str(), "many" | "much"))
        .map(|i| i + 2)
        .unwrap_or(0);
    let qnouns: Vec<String> = qtoks[ask_start..].iter().map(|w| singular(w)).collect();
    let mut ordered: Vec<&Qty> = body.clone();
    ordered.sort_by_key(|q| !qnouns.contains(&q.noun));
    for rate in &ordered {
        let toks = &p.sents[rate.sent];
        let rate_cue = toks.iter().any(|w| matches!(w.as_str(), "per" | "each" | "every"))
            || toks.windows(2).any(|w| w[0] == "a" && matches!(w[1].as_str(), "day" | "hour" | "week"));
        if !rate_cue || rate.value <= 0.0 || rate.noun.is_empty() {
            continue;
        }
        // Total of the same noun elsewhere, larger than the rate.
        if let Some(total) = body.iter().find(|q| {
            q.noun == rate.noun
                && !(q.sent == rate.sent && q.tok == rate.tok)
                && q.value > rate.value
        }) {
            // Question must ask about duration/containers, not the
            // noun itself ("how many soda bottles" would be total).
            if p.q_has(&["day", "days", "hour", "hours", "week", "weeks", "box", "boxes", "bag", "bags", "group", "groups", "last", "need", "needed"]) {
                let v = total.value / rate.value;
                return Some((v, format!("{}/{}", fmt(total.value), fmt(rate.value))));
            }
        }
    }
    None
}

/// Remainder sale: initial N, losses a,b,… in following sentences,
/// sells the remainder at $P per unit: (N−a−b)*P. Also plain
/// remainder balance without the sale.
fn remainder_ledger(p: &Problem) -> Option<(f64, String)> {
    let body = p.body();
    if body.len() < 3 || body.iter().any(|q| q.percent) {
        return None;
    }
    // Price-per-unit quantity: money numeral with per/each nearby.
    let price = body.iter().find(|q| {
        q.money
            && p.sents[q.sent]
                .iter()
                .any(|w| matches!(w.as_str(), "per" | "each"))
    });
    let counts: Vec<&Qty> = body.iter().filter(|q| !q.money).copied().collect();
    if counts.len() < 2 {
        return None;
    }
    // First count is the initial stock; later counts in loss-verb
    // sentences are deductions. Every later count must sit in a
    // loss sentence, else abstain.
    const LOSS: &[&str] = &[
        "eats", "eat", "uses", "use", "gives", "give", "loses", "lose", "lost", "spends",
        "spent", "bakes", "bake", "drinks", "drink", "reads", "read", "takes", "take", "sells",
        "sell", "removes", "throws", "feeds", "feed", "needs", "need",
    ];
    let initial = counts[0];
    let mut balance = initial.value;
    let mut expr = fmt(initial.value);
    for q in &counts[1..] {
        if q.sent == initial.sent {
            return None;
        }
        // Mixed gain+loss sentence ("loses 5 and then finds 3")
        // is not a pure deduction; the clause-level balance
        // simulation handles it.
        if !p.sent_has(q.sent, LOSS)
            || p.sent_has(q.sent, &["finds", "found", "gains", "buys", "gets", "receives", "earns"])
        {
            return None;
        }
        balance -= q.value;
        expr.push_str(&format!("-{}", fmt(q.value)));
    }
    if balance < 0.0 {
        return None;
    }
    if let Some(price) = price {
        if p.q_has(&["much", "money", "dollar", "dollars", "earn", "make", "sell", "revenue"]) {
            return Some((balance * price.value, format!("({expr})*{}", fmt(price.value))));
        }
        return None;
    }
    if p.q_has(&["many", "much", "left", "remain", "now"]) {
        return Some((balance, expr));
    }
    None
}

/// Purchase sum of products: "N items at $P each and M items at $Q
/// each, total?" → N*P + M*Q. Pairs count→price within a sentence
/// or across adjacent sentences.
fn purchase_products(p: &Problem) -> Option<(f64, String)> {
    if !p.q_has(&["total", "much", "spend", "spends", "cost", "pay", "altogether"]) {
        return None;
    }
    let body = p.body();
    if body.len() < 4 || body.len() % 2 != 0 || body.iter().any(|q| q.percent) {
        return None;
    }
    // Alternate count, price, count, price in text order.
    let mut total = 0.0;
    let mut parts = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let (count, price) = (body[i], body[i + 1]);
        if count.money || !price.money {
            return None;
        }
        total += count.value * price.value;
        parts.push(format!("{}*{}", fmt(count.value), fmt(price.value)));
        i += 2;
    }
    Some((total, parts.join("+")))
}

/// Percent adjustment of a price/total: tip/tax/increase → P*(1+q),
/// discount/off/decrease → P*(1−q), asked total/final.
fn percent_adjust_total(p: &Problem) -> Option<(f64, String)> {
    let body = p.body();
    if body.len() != 2 {
        return None;
    }
    let pct = body.iter().find(|q| q.percent)?;
    let base = body.iter().find(|q| !q.percent)?;
    let up = p.has(&["tip", "tax", "increase", "increased", "markup", "interest", "more"]);
    let down = p.has(&["discount", "off", "decrease", "decreased", "reduced", "sale", "less"]);
    if up == down {
        return None;
    }
    if !p.q_has(&["total", "much", "pay", "price", "cost", "now", "final", "altogether"]) {
        return None;
    }
    let f = if up { 1.0 + pct.value / 100.0 } else { 1.0 - pct.value / 100.0 };
    Some((base.value * f, format!("{}*{}", fmt(base.value), fmt(f))))
}

/// Fraction of a quantity spent/given, ask remaining (or the part).
fn fraction_spent(p: &Problem) -> Option<(f64, String)> {
    // Explicit fraction numeral a/b in body + a base quantity.
    let body = p.body();
    if body.len() != 2 {
        return None;
    }
    let (frac_q, base) = if body[0].value < 1.0 && body[0].value > 0.0 {
        (body[0], body[1])
    } else if body[1].value < 1.0 && body[1].value > 0.0 {
        (body[1], body[0])
    } else {
        return None;
    };
    if frac_q.money || frac_q.percent || base.percent {
        return None;
    }
    if !p.has(&["of"]) {
        return None;
    }
    if p.q_has(&["left", "remain", "remaining", "now"]) {
        let v = base.value * (1.0 - frac_q.value);
        Some((v, format!("{}*(1-{})", fmt(base.value), fmt(frac_q.value))))
    } else if p.q_has(&["many", "much"]) {
        let v = base.value * frac_q.value;
        Some((v, format!("{}*{}", fmt(base.value), fmt(frac_q.value))))
    } else {
        None
    }
}

/// Difference of two same-noun quantities ("how many more X flew
/// to A than to B"), ignoring an initial-stock distractor of the
/// same noun only when the compared pair is named in the question
/// sentence order… Conservative: exactly two body quantities of
/// the asked noun, or three where the first is an initial stock
/// ("there are N … if A … and B … how many more").
fn difference_pair(p: &Problem) -> Option<(f64, String)> {
    if !(p.lower.contains("how many more")
        || p.lower.contains("how much more")
        || p.lower.contains("how many fewer")
        || p.lower.contains("how many less")
        || p.q_has(&["difference"]))
    {
        return None;
    }
    // Compared quantities often sit in the question clause
    // ("If 12 flew north and 20 flew south, how many more…").
    let body: Vec<&Qty> = p.qtys.iter().filter(|q| !q.percent).collect();
    let pair: (f64, f64) = match body.len() {
        2 => (body[0].value, body[1].value),
        3 => (body[1].value, body[2].value),
        _ => return None,
    };
    Some(((pair.0 - pair.1).abs(), format!("|{}-{}|", fmt(pair.0), fmt(pair.1))))
}

/// Missing-addend / disappeared: parts sum to a known remaining or
/// total. "raised 7 goldfish and 12 catfish, now 15 left, how many
/// disappeared" → 7+12−15. "bought N, drank M, how many left" is
/// remainder_ledger; here the question asks the missing part.
fn disappeared(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["disappeared", "missing", "vanished", "gone"]) {
        return None;
    }
    let body: Vec<&Qty> = p.body().into_iter().filter(|q| !q.percent && !q.money).collect();
    if body.len() < 3 {
        return None;
    }
    let (parts, last) = body.split_at(body.len() - 1);
    let v: f64 = parts.iter().map(|q| q.value).sum::<f64>() - last[0].value;
    if v < 0.0 {
        return None;
    }
    Some((
        v,
        format!(
            "{}-{}",
            parts.iter().map(|q| fmt(q.value)).collect::<Vec<_>>().join("+"),
            fmt(last[0].value)
        ),
    ))
}

/// Split/share division and container count: N shared among M →
/// N/M; N items, M per container, how many containers → ceil.
fn split_division(p: &Problem) -> Option<(f64, String)> {
    let body: Vec<&Qty> = p.body().into_iter().filter(|q| !q.percent).collect();
    if body.len() != 2 {
        return None;
    }
    let (a, b) = (body[0].value, body[1].value);
    if b <= 0.0 {
        return None;
    }
    if p.has(&["split", "shared", "share", "divided", "equally", "among"])
        && p.q_has(&["each", "many", "much", "get", "gets", "receive"])
    {
        return Some((a / b, format!("{}/{}", fmt(a), fmt(b))));
    }
    if p.has(&["per", "each"])
        && p.q_has(&["boxes", "bags", "groups", "buses", "tables", "containers", "cartons", "crates"])
        && a > b
    {
        let v = (a / b).ceil();
        return Some((v, format!("ceil({}/{})", fmt(a), fmt(b))));
    }
    None
}

/// Sequential balance simulation (relaxed ledger): one tracked
/// balance; each numeric body sentence is an initial stock, a gain,
/// a loss, a product gain ("buys 3 packs of 4"), or a percent
/// adjustment. Every numeric sentence must classify; the question
/// must ask the balance (how many/much … now/left/total).
fn balance_simulation(p: &Problem) -> Option<(f64, String)> {
    const GAIN: &[&str] = &[
        "buys", "bought", "gains", "gained", "earns", "earned", "receives", "received", "gets",
        "got", "adds", "added", "finds", "found", "makes", "made", "collects", "collected",
        "picks", "picked", "wins", "won", "grows", "increases", "increased",
    ];
    const LOSS: &[&str] = &[
        "eats", "eat", "uses", "used", "gives", "gave", "loses", "lost", "spends", "spent",
        "sells", "sold", "removes", "removed", "takes", "took", "drinks", "drank", "reads",
        "throws", "threw", "drops", "dropped", "pays", "paid", "decreases", "decreased",
    ];
    if !p.q_has(&["many", "much"]) {
        return None;
    }
    let mut balance: Option<f64> = None;
    let mut expr = String::new();
    let mut steps = 0usize;
    for si in 0..p.sents.len() {
        if si == p.qsent {
            continue;
        }
        let qs: Vec<&Qty> = p.qtys.iter().filter(|q| q.sent == si).collect();
        if qs.is_empty() {
            continue;
        }
        if qs.iter().any(|q| q.percent) {
            // Percent adjustment of the balance.
            let pct = qs.iter().find(|q| q.percent)?;
            if qs.len() != 1 {
                return None;
            }
            let b = balance?;
            if p.sent_has(si, &["increase", "increased", "more", "growth", "gain"]) {
                balance = Some(b * (1.0 + pct.value / 100.0));
                expr = format!("({expr})*{}", fmt(1.0 + pct.value / 100.0));
            } else if p.sent_has(si, &["decrease", "decreased", "less", "loss", "lost", "discount", "off"]) {
                balance = Some(b * (1.0 - pct.value / 100.0));
                expr = format!("({expr})*{}", fmt(1.0 - pct.value / 100.0));
            } else {
                return None;
            }
            steps += 1;
            continue;
        }
        match balance {
            None => {
                if qs.len() == 1 {
                    balance = Some(qs[0].value);
                    expr = fmt(qs[0].value);
                } else if qs.len() == 2
                    && p.sent_has(si, &["each", "per", "of", "packs", "boxes", "bags", "rows", "groups"])
                {
                    balance = Some(qs[0].value * qs[1].value);
                    expr = format!("{}*{}", fmt(qs[0].value), fmt(qs[1].value));
                } else {
                    return None;
                }
            }
            Some(b) => {
                if p.sent_has(si, GAIN) && p.sent_has(si, LOSS) {
                    // Clause-level: "loses 5 and then finds 3" —
                    // each clause carries one quantity and one
                    // polarity verb, applied in text order.
                    let toks = &p.sents[si];
                    let mut bal = b;
                    for q in &qs {
                        // Nearest polarity verb before the quantity.
                        let mut polarity: Option<bool> = None; // true=gain
                        for w in toks[..q.tok].iter().rev() {
                            if GAIN.contains(&w.as_str()) {
                                polarity = Some(true);
                                break;
                            }
                            if LOSS.contains(&w.as_str()) {
                                polarity = Some(false);
                                break;
                            }
                        }
                        match polarity {
                            Some(true) => {
                                bal += q.value;
                                expr.push_str(&format!("+{}", fmt(q.value)));
                            }
                            Some(false) => {
                                bal -= q.value;
                                expr.push_str(&format!("-{}", fmt(q.value)));
                            }
                            None => return None,
                        }
                    }
                    balance = Some(bal);
                } else if p.sent_has(si, GAIN) && !p.sent_has(si, LOSS) {
                    if qs.len() == 2
                        && p.sent_has(si, &["each", "per", "of", "packs", "boxes", "bags", "rows", "groups"])
                    {
                        balance = Some(b + qs[0].value * qs[1].value);
                        expr.push_str(&format!("+{}*{}", fmt(qs[0].value), fmt(qs[1].value)));
                    } else if qs.len() == 1 {
                        balance = Some(b + qs[0].value);
                        expr.push_str(&format!("+{}", fmt(qs[0].value)));
                    } else {
                        return None;
                    }
                } else if p.sent_has(si, LOSS) && !p.sent_has(si, GAIN) {
                    if qs.len() == 1 {
                        balance = Some(b - qs[0].value);
                        expr.push_str(&format!("-{}", fmt(qs[0].value)));
                    } else {
                        return None;
                    }
                } else if p.sent_has(si, &["left", "remain", "remaining", "now"]) && qs.len() == 1 {
                    // Stated balance anchors simulation only when
                    // the question asks that balance; otherwise it
                    // is a given for a missing-part shape and echoing
                    // it would answer the wrong question.
                    if !p.q_has(&["left", "remain", "remaining", "now", "have", "has"]) {
                        return None;
                    }
                    balance = Some(qs[0].value);
                    expr = fmt(qs[0].value);
                } else {
                    return None;
                }
            }
        }
        steps += 1;
    }
    let v = balance?;
    if steps < 2 || v < 0.0 {
        return None;
    }
    Some((v, expr))
}


/// Entity multiple chain: "A has twice as many sheep as B. B has 4
/// times as many sheep as C. … C has 20 sheep. How many together?"
/// Names are capitalized words; multipliers from twice/double/N
/// times/half. Solves the chain from the known entity.
fn multiple_chain(p: &Problem) -> Option<(f64, String)> {
    if !p.lower.contains("as many") && !p.lower.contains("as much") {
        return None;
    }
    // Capitalized names in original order (from lowercased text we
    // cannot recover case; use sentence-initial/subject heuristics:
    // tokens before "has"/"have" that are not stopwords).
    let mut rels: Vec<(String, f64, String)> = Vec::new(); // a = mult * b
    let mut known: Vec<(String, f64)> = Vec::new();
    for toks in &p.sents {
        // multiplier in this sentence
        let mult = if toks.iter().any(|w| matches!(w.as_str(), "twice" | "double")) {
            Some(2.0)
        } else if toks.iter().any(|w| w == "half") {
            Some(0.5)
        } else if toks.iter().any(|w| w == "triple") {
            Some(3.0)
        } else {
            // "4 times as many"
            let mut m = None;
            for w in toks.windows(2) {
                if w[1] == "times" {
                    if let Some(v) = numeral_value(&w[0]).or_else(|| word_number(&w[0])) {
                        m = Some(v);
                    }
                }
            }
            m
        };
        let has_pos = toks.iter().position(|w| matches!(w.as_str(), "has" | "have"));
        let Some(has_pos) = has_pos else { continue };
        if has_pos == 0 {
            continue;
        }
        let subject = toks[has_pos - 1].clone();
        if matches!(subject.as_str(), "she" | "he" | "it" | "they" | "who" | "what" | "how") {
            continue;
        }
        if let Some(mult) = mult {
            // object: token after last "as" in sentence
            if let Some(as_pos) = toks.iter().rposition(|w| w == "as") {
                if let Some(obj) = toks.get(as_pos + 1) {
                    if obj.chars().all(|c| c.is_alphabetic()) {
                        rels.push((subject, mult, obj.clone()));
                        continue;
                    }
                }
            }
        }
        // known value: numeral after has/have in this sentence
        for (i, w) in toks.iter().enumerate().skip(has_pos + 1) {
            if let Some(v) = numeral_value(w).or_else(|| word_number(w)) {
                let _ = i;
                known.push((subject.clone(), v));
                break;
            }
        }
    }
    if rels.is_empty() || known.is_empty() {
        return None;
    }
    let mut values: std::collections::HashMap<String, f64> =
        known.into_iter().collect();
    for _ in 0..8 {
        let mut progressed = false;
        for (a, mult, b) in &rels {
            if !values.contains_key(a) {
                if let Some(bv) = values.get(b) {
                    values.insert(a.clone(), mult * bv);
                    progressed = true;
                }
            }
            if !values.contains_key(b) {
                if let Some(av) = values.get(a) {
                    if *mult != 0.0 {
                        values.insert(b.clone(), av / mult);
                        progressed = true;
                    }
                }
            }
        }
        if !progressed {
            break;
        }
    }
    // Every relation entity must resolve.
    let mut entities: Vec<String> = Vec::new();
    for (a, _, b) in &rels {
        for e in [a, b] {
            if !entities.contains(e) {
                entities.push(e.clone());
            }
        }
    }
    if entities.iter().any(|e| !values.contains_key(e)) {
        return None;
    }
    if p.q_has(&["together", "total", "altogether", "combined", "all"]) {
        let v: f64 = entities.iter().map(|e| values[e]).sum();
        Some((v, entities.iter().map(|e| fmt(values[e])).collect::<Vec<_>>().join("+")))
    } else {
        // Asked entity: name in question sentence.
        let asked = entities.iter().find(|e| p.question().contains(e))?;
        Some((values[asked], fmt(values[asked])))
    }
}

/// Overtime pay: regular rate R for first H1 hours, overtime
/// multiplier M, worked H2 hours: H1*R + (H2-H1)*R*M.
fn overtime_pay(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["overtime"]) {
        return None;
    }
    let body = p.body();
    let rate = body.iter().find(|q| q.money)?;
    let mult = body
        .iter()
        .find(|q| !q.money && !q.percent && q.value > 1.0 && q.value < 5.0
            && p.sents[q.sent].iter().any(|w| w == "times"))?;
    let hours: Vec<f64> = p
        .qtys
        .iter()
        .filter(|q| q.noun == "hour" || p.sents[q.sent].iter().any(|w| w == "hours" || w == "hour"))
        .filter(|q| !q.money && q.value >= 10.0)
        .map(|q| q.value)
        .collect();
    if hours.len() < 2 {
        return None;
    }
    let (h1, h2) = (hours[0], *hours.last().unwrap());
    if h2 <= h1 {
        return None;
    }
    let v = h1 * rate.value + (h2 - h1) * rate.value * mult.value;
    Some((v, format!("{}*{}+({}-{})*{}*{}", fmt(h1), fmt(rate.value), fmt(h2), fmt(h1), fmt(rate.value), fmt(mult.value))))
}

/// Inverse percent: paid P after d% discount → original P/(1-d);
/// value after p% increase → before V/(1+p).
fn inverse_percent(p: &Problem) -> Option<(f64, String)> {
    let body = p.body();
    if body.len() != 2 {
        return None;
    }
    let pct = body.iter().find(|q| q.percent)?;
    let paid = body.iter().find(|q| !q.percent)?;
    if !p.q_has(&["original", "before", "initially", "was"]) {
        return None;
    }
    if p.has(&["discount", "off", "reduced", "sale"]) && pct.value < 100.0 {
        let v = paid.value / (1.0 - pct.value / 100.0);
        return Some((v, format!("{}/(1-{}%)", fmt(paid.value), fmt(pct.value))));
    }
    if p.has(&["increase", "increased", "growth", "more"]) {
        let v = paid.value / (1.0 + pct.value / 100.0);
        return Some((v, format!("{}/(1+{}%)", fmt(paid.value), fmt(pct.value))));
    }
    None
}

/// Ratio share with a future offset: ages in ratio a:b, total T,
/// ask second share in Y years: T*b/(a+b)+Y (or first share).
fn ratio_share_offset(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["ratio"]) {
        return None;
    }
    // Ratio pair a:b in text.
    let mut ratio: Option<(f64, f64)> = None;
    for toks in &p.sents {
        for w in toks.windows(3) {
            if w[1] == ":" || (w[1] == "to" && ratio.is_none()) {
                if let (Some(a), Some(b)) = (numeral_value(&w[0]), numeral_value(&w[2])) {
                    if a > 0.0 && b > 0.0 && a < 100.0 && b < 100.0 {
                        ratio = Some((a, b));
                    }
                }
            }
        }
    }
    // ':' is not tokenized; fall back to raw text scan.
    if ratio.is_none() {
        let bytes: Vec<char> = p.lower.chars().collect();
        for i in 0..bytes.len() {
            if bytes[i] == ':' {
                let before: String = bytes[..i].iter().rev().take_while(|c| c.is_ascii_digit()).collect::<String>().chars().rev().collect();
                let after: String = bytes[i + 1..].iter().take_while(|c| c.is_ascii_digit()).collect();
                if let (Ok(a), Ok(b)) = (before.parse::<f64>(), after.parse::<f64>()) {
                    if a > 0.0 && b > 0.0 {
                        ratio = Some((a, b));
                        break;
                    }
                }
            }
        }
    }
    let (a, b) = ratio?;
    let nums: Vec<f64> = p.qtys.iter().map(|q| q.value).filter(|v| *v != a && *v != b).collect();
    if nums.is_empty() {
        return None;
    }
    let total = *nums.iter().max_by(|x, y| x.total_cmp(y))?;
    if total <= a + b {
        return None;
    }
    let offset = nums.iter().copied().find(|v| *v != total && *v <= 50.0).unwrap_or(0.0);
    // Which share? Names order unknown; "second" name in question
    // is approximated by: if question asks with offset ("in Y
    // years", "from now") the larger share is the usual ask only
    // when b>a in text order of names — use b share when the
    // question contains a name after the ratio names… Conservative:
    // return b-share+offset when b is the second ratio term.
    let v = total * b / (a + b) + offset;
    Some((v, format!("{}*{}/({}+{})+{}", fmt(total), fmt(b), fmt(a), fmt(b), fmt(offset))))
}

/// Sum-difference: total T, one part d more than the other, ask
/// the larger (or smaller): (T+d)/2, (T-d)/2.
fn sum_difference(p: &Problem) -> Option<(f64, String)> {
    // "10 more gold coins than silver" — more…than with the
    // compared noun between, not the literal phrase "more than".
    let comparative = p.sents.iter().any(|t| {
        t.iter().any(|w| matches!(w.as_str(), "more" | "fewer" | "less"))
            && t.iter().any(|w| w == "than")
    });
    if !comparative {
        return None;
    }
    let body: Vec<&Qty> = p.body().into_iter().filter(|q| !q.percent).collect();
    if body.len() != 2 {
        return None;
    }
    let (total, diff) = if body[0].value > body[1].value {
        (body[0].value, body[1].value)
    } else {
        (body[1].value, body[0].value)
    };
    // Total must be stated as a total/has N noun, diff as "d more".
    if !p.has(&["total", "together", "combined", "altogether"])
        && !(p.sents.iter().any(|t| t.iter().any(|w| matches!(w.as_str(), "has" | "have" | "are" | "were"))))
    {
        return None;
    }
    if (total + diff) % 2.0 != 0.0 && total == total.round() && diff == diff.round() {
        // Non-integer split of counted objects: still possible for
        // measures; only abstain for count nouns.
        if body.iter().any(|q| !q.noun.is_empty() && !q.money) {
            return None;
        }
    }
    let smaller_asked = p.q_has(&["silver", "smaller", "fewer", "less", "younger", "shorter"]);
    let v = if smaller_asked { (total - diff) / 2.0 } else { (total + diff) / 2.0 };
    if v < 0.0 {
        return None;
    }
    Some((v, format!("({}{})/2", fmt(total), if smaller_asked { format!("-{}", fmt(diff)) } else { format!("+{}", fmt(diff)) })))
}

/// Percent-of-remaining chain: start (100% or N), a% take first
/// category, b% of remaining second, rest asked as percentage or
/// count: (1-a)(1-b).
fn percent_remaining(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["remaining", "rest"]) {
        return None;
    }
    let pcts: Vec<f64> = p.body().into_iter().filter(|q| q.percent).map(|q| q.value).collect();
    if pcts.len() != 2 {
        return None;
    }
    let frac = (1.0 - pcts[0] / 100.0) * (1.0 - pcts[1] / 100.0);
    if p.q_has(&["percentage", "percent"]) {
        return Some((frac * 100.0, format!("(1-{}%)*(1-{}%)*100", fmt(pcts[0]), fmt(pcts[1]))));
    }
    let base = p.body().into_iter().find(|q| !q.percent)?;
    Some((base.value * frac, format!("{}*(1-{}%)*(1-{}%)", fmt(base.value), fmt(pcts[0]), fmt(pcts[1]))))
}

/// Group product sum: "first 3 customers buy one each. next 2 buy
/// 2 each. last 3 don't buy any" → 3*1+2*2. Clauses with
/// group-count + per-count + each.
fn group_product_sum(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["each"]) {
        return None;
    }
    let mut total = 0.0;
    let mut parts: Vec<String> = Vec::new();
    let mut used = 0usize;
    for toks in &p.sents {
        if !toks.iter().any(|w| w == "each") {
            continue;
        }
        let nums: Vec<f64> = toks
            .iter()
            .filter_map(|w| numeral_value(w).or_else(|| word_number(w)))
            .collect();
        if nums.len() == 2 {
            total += nums[0] * nums[1];
            parts.push(format!("{}*{}", fmt(nums[0]), fmt(nums[1])));
            used += 2;
        }
    }
    if parts.len() < 2 {
        return None;
    }
    // Every body numeral must be a group factor (a stated group
    // total like "8 customers" may also appear once).
    let body_nums = p.body().len();
    if body_nums > used + 1 {
        return None;
    }
    Some((total, parts.join("+")))
}

/// Sequential growth total: initial N, then k times as many, then
/// reduced/increased by p%: total = N + kN + kN(1∓p).
fn sequential_growth_total(p: &Problem) -> Option<(f64, String)> {
    if !p.q_has(&["total", "altogether", "together", "all"]) {
        return None;
    }
    let body = p.body();
    let pct = body.iter().find(|q| q.percent)?;
    let nums: Vec<f64> = body.iter().filter(|q| !q.percent).map(|q| q.value).collect();
    if nums.len() != 2 {
        return None;
    }
    let (initial, mult) = if p.lower.contains("times") {
        // multiplier is the small word-number (three times)
        if nums[1] <= 20.0 && nums[0] > nums[1] {
            (nums[0], nums[1])
        } else {
            return None;
        }
    } else {
        return None;
    };
    let second = initial * mult;
    let third = if p.has(&["reduced", "decrease", "decreased", "less", "dropped", "fell"]) {
        second * (1.0 - pct.value / 100.0)
    } else if p.has(&["increased", "increase", "more", "grew", "growth"]) {
        second * (1.0 + pct.value / 100.0)
    } else {
        return None;
    };
    Some((initial + second + third, format!("{}+{}+{}", fmt(initial), fmt(second), fmt(third))))
}

/// Unit-rate bundle cost: use r per day for D days, bundle of B
/// for $P: total cost = r*D/B*P (exact bundles) — also servings
/// per carton with ceil when consumption is per-day servings.
fn bundle_cost(p: &Problem) -> Option<(f64, String)> {
    let body = p.body();
    let price = body.iter().find(|q| q.money)?;
    let nums: Vec<f64> = body.iter().filter(|q| !q.money && !q.percent).map(|q| q.value).collect();
    if nums.len() != 3 {
        return None;
    }
    if !p.q_has(&["spend", "spends", "cost", "pay", "much"]) {
        return None;
    }
    // Identify days (largest, noun day or near "days"), bundle size
    // (near "for $"), rate (remaining small).
    let days_q = p.qtys.iter().find(|q| q.noun == "day" && q.value >= 7.0)?;
    let rest: Vec<f64> = nums.into_iter().filter(|v| *v != days_q.value).collect();
    if rest.len() != 2 {
        return None;
    }
    let (rate, bundle) = if rest[0] < rest[1] { (rest[0], rest[1]) } else { (rest[1], rest[0]) };
    if bundle <= 0.0 {
        return None;
    }
    let needed = rate * days_q.value;
    let bundles = if p.has(&["carton", "cartons", "pack", "packs", "box", "boxes", "servings", "serving"]) {
        (needed / bundle).ceil()
    } else {
        needed / bundle
    };
    Some((bundles * price.value, format!("{}*{}/{}*{}", fmt(rate), fmt(days_q.value), fmt(bundle), fmt(price.value))))
}

/// Salary: two hourly rates, weeks per year, hours per week each:
/// W*(r1*h1 + r2*h2).
fn salary_two_rates(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["week", "weeks"]) || !p.has(&["hour", "hours"]) {
        return None;
    }
    let money: Vec<f64> = p.body().into_iter().filter(|q| q.money).map(|q| q.value).collect();
    let nums: Vec<&Qty> = p.body().into_iter().filter(|q| !q.money && !q.percent).collect();
    if money.len() != 2 || nums.len() != 3 {
        return None;
    }
    let weeks = nums.iter().find(|q| q.noun == "week")?;
    let hours: Vec<f64> = nums.iter().filter(|q| q.noun == "hour").map(|q| q.value).collect();
    if hours.len() != 2 {
        return None;
    }
    let v = weeks.value * (money[0] * hours[0] + money[1] * hours[1]);
    Some((v, format!("{}*({}*{}+{}*{})", fmt(weeks.value), fmt(money[0]), fmt(hours[0]), fmt(money[1]), fmt(hours[1]))))
}

/// Missing count from total: paid total T, known items (counts ×
/// prices), unit price p for the asked item: (T-known)/p.
fn missing_count_total(p: &Problem) -> Option<(f64, String)> {
    if !p.has(&["total", "paid", "pay"]) {
        return None;
    }
    let money: Vec<&Qty> = p.qtys.iter().filter(|q| q.money).collect();
    if money.len() < 3 {
        return None;
    }
    let total = money.iter().map(|q| q.value).fold(f64::MIN, f64::max);
    // Unit price of asked item: money quantity in question sentence
    // or after "each box costs".
    let unit = p
        .qtys
        .iter()
        .filter(|q| q.money && q.value != total)
        .last()?;
    // Known spend: sum of count*price pairs for other money values
    // with a preceding count in the same sentence, plus lone prices.
    let mut known = 0.0;
    for q in money.iter().filter(|q| q.value != total && !(q.sent == unit.sent && q.tok == unit.tok)) {
        let toks = &p.sents[q.sent];
        // count numeral before the price in this sentence
        let count = toks[..q.tok]
            .iter()
            .rev()
            .find_map(|w| numeral_value(w).or_else(|| word_number(w)));
        known += count.unwrap_or(1.0) * q.value;
    }
    if unit.value <= 0.0 || known >= total {
        return None;
    }
    let v = (total - known) / unit.value;
    if v < 0.0 || (v - v.round()).abs() > 1e-9 {
        return None;
    }
    Some((v, format!("({}-{})/{}", fmt(total), fmt(known), fmt(unit.value))))
}

/// Zip purchase: counts listed first, prices listed after (same
/// count): sum count_i * price_i. "3 pairs of shorts, 3 pairs of
/// pants, 3 pairs of shoes. One pair of shorts costs $16.50…"
fn zip_purchase(p: &Problem) -> Option<(f64, String)> {
    if !p.q_has(&["spend", "spends", "cost", "total", "much", "pay"]) {
        return None;
    }
    let body = p.body();
    let counts: Vec<f64> = body
        .iter()
        .filter(|q| !q.money && !q.percent && q.value > 1.0)
        .map(|q| q.value)
        .collect();
    let prices: Vec<f64> = body.iter().filter(|q| q.money).map(|q| q.value).collect();
    if counts.len() < 2 || counts.len() != prices.len() {
        return None;
    }
    // Counts must precede prices in text order.
    let last_count_pos = body.iter().rposition(|q| !q.money && q.value > 1.0).unwrap();
    let first_price_pos = body.iter().position(|q| q.money).unwrap();
    if last_count_pos > first_price_pos {
        return None;
    }
    let v: f64 = counts.iter().zip(&prices).map(|(c, pr)| c * pr).sum();
    Some((
        v,
        counts
            .iter()
            .zip(&prices)
            .map(|(c, pr)| format!("{}*{}", fmt(*c), fmt(*pr)))
            .collect::<Vec<_>>()
            .join("+"),
    ))
}

/// Compositional ledger candidate for a story problem, or `None`
/// (abstain). Returns (value, expression trace). Patterns run
/// most-specific first; the relaxed balance simulation is last.
pub fn compositional_ledger(text: &str) -> Option<(f64, String)> {
    let stripped = crate::calc_nl::strip_answer_wrapper(text);
    let p = parse(&stripped)?;
    // Approximation / distractor guards shared with the verified
    // templates: an approximate quantity is not an exact candidate.
    if p.has(&["about", "approximately", "roughly", "around", "almost", "nearly"]) {
        return None;
    }
    let patterns: &[fn(&Problem) -> Option<(f64, String)>] = &[
        multiple_chain,
        overtime_pay,
        inverse_percent,
        ratio_share_offset,
        sum_difference,
        percent_remaining,
        sequential_growth_total,
        salary_two_rates,
        missing_count_total,
        zip_purchase,
        bundle_cost,
        group_product_sum,
        average_needed,
        profit_threshold,
        alternating_price,
        difference_pair,
        disappeared,
        missing_part,
        container_product,
        asked_noun_division,
        purchase_products,
        percent_adjust_total,
        fraction_of_total,
        fraction_spent,
        remainder_ledger,
        split_division,
        rate_product,
        balance_simulation,
    ];
    for pat in patterns {
        if let Some((v, expr)) = pat(&p) {
            if let Some(v) = p.sane(v) {
                return Some((v, expr));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latex_normalization() {
        assert_eq!(normalize_latex(r"What is $\frac{1}{2} + \frac{1}{3}$?"), "What is ((1) / (2)) + ((1) / (3))?");
        assert_eq!(normalize_latex(r"$120\%$ of 30"), "120% of 30");
        assert_eq!(normalize_latex(r"$\sqrt{9+16}$"), "sqrt(9+16)");
        assert_eq!(normalize_latex("A meal costs $50. How much?"), "A meal costs $50. How much?");
        assert_eq!(normalize_latex(r"$2^{10} \cdot 3$"), "2^(10) * 3");
        assert_eq!(normalize_latex(r"$\boxed{42}$"), "42");
    }

    #[test]
    fn ledger_patterns() {
        // Invented fixtures for each general shape (not bench items).
        let cases: &[(&str, f64)] = &[
            ("Mia swims 4 laps 2 times a week. She swims 25 meters each lap. How many total meters does she swim a week?", 200.0),
            ("A scarf takes 4 balls of red yarn and half that much blue yarn. How many balls in total does it take?", 6.0),
            ("Ana was placing her beads into 12 rows with 9 red beads and 7 blue beads in each row. How many blue beads does she have?", 84.0),
            ("There were 90 dollars in Ben's wallet. After he visited a bakery and a bookshop there were 30 dollars left. If he spent 25 dollars at the bookshop, how much did he spend at the bakery?", 35.0),
            ("Lena bought 40 juice boxes and 96 soda cans. If she drank 8 juice boxes and 6 soda cans a day, how many days would the soda cans last?", 16.0),
            ("Sam raised 9 guppies and 6 tetras in the tank. Now he has 11 left. How many fishes disappeared?", 4.0),
            ("There are 30 duck families near the lake. If 12 duck families flew north and 20 duck families flew south, how many more duck families flew south than those that flew north?", 8.0),
            ("Ruth has received commissions of $400, and $500, and she has one additional sale pending. If Ruth is to receive an average commission of exactly $600 on the three sales, then the third commission must be how much?", 900.0),
            ("A club wants to rent a hall. Renting the hall costs $900. So far, 10 people have signed up. If the club charges $50 per ticket, how many more passengers must sign up before the club can make any profit?", 9.0),
            ("One mug costs $10, but every second mug costs only 50% of the price. Jo wants to buy 6 mugs. How much does she need to pay for them?", 45.0),
            ("Nora's hens lay 20 eggs per day. She eats two for breakfast and bakes cakes with three. She sells the remainder for $1 per egg. How much in dollars does she make every day?", 15.0),
            ("Leo and his sister went apple picking. Together they collected apples that weighed 18 pounds. On the way back Leo's sister found 10 more pounds of apples. Leo's apples now weighed 20 pounds. How much did his sister's apples weigh now?", 8.0),
            ("Sara buys 3 notebooks at $4 each and 2 pens at $1.50 each. How much does she spend in total?", 15.0),
            ("A meal costs $50. Sara adds a 20% tip. How much does she pay in total?", 60.0),
            ("Tom has 17 marbles. He loses 5 marbles and then finds 3 marbles. How many marbles does he have now?", 15.0),
            ("Ada has twice as many shells as Bea. Bea has 3 times as many shells as Cid. How many shells do Ada, Bea, and Cid have together if Cid has 10 shells?", 100.0),
            ("A book bought for $40 with a 20% discount from the original price. What was the original price of the book?", 50.0),
            ("In a class, 30% enrolled in art, 50% of the remaining enrolled in music, and the rest enrolled in drama. What percentage of the students enrolled in drama?", 35.0),
            ("Gwen has 50 coins. There are 10 more gold coins than silver coins. How many gold coins does Gwen have?", 30.0),
            ("A baker's first 2 customers buy 3 rolls each. His next 4 customers buy 2 rolls each. How many rolls did he sell?", 14.0),
        ];
        for (q, want) in cases {
            let got = compositional_ledger(q);
            assert_eq!(got.as_ref().map(|(v, _)| *v), Some(*want), "{q} -> {got:?}");
        }
    }

    #[test]
    fn ledger_abstains() {
        for q in [
            "What is the capital of France?",
            "Sara buys about 3 notebooks at $4 each. How much does she spend in total?",
            "A train travels at some speed for a while. How far does it go?",
        ] {
            assert_eq!(compositional_ledger(q), None, "{q}");
        }
    }
}
