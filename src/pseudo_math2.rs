//! General, deterministic math word-problem / algebra solver.
//!
//! [`numeric_target2`] recognises a family of *structural* problem shapes
//! (fractions of a quantity, percent change, work rates, ages, systems,
//! consecutive integers, unit conversion, combinatorics/probability,
//! sequences, quadratics, exponents/logs, geometry, remainders, mixtures,
//! interest, distance-rate-time, per/each totals, and change/remainder
//! multi-step problems) and computes the answer from the numbers actually
//! present in the question.
//!
//! It is deliberately conservative: a handler only fires when its keywords,
//! number count, and value ranges all line up, and anything unrecognised
//! returns `None` rather than a guess.  No external crates, no stored
//! problem data — every answer is derived from the input text.

use std::f64::consts::PI;

/// Solve a math word problem / algebra question, returning the numeric
/// answer, or `None` when the shape is not recognised confidently.
///
/// Percentages are returned as percent values (e.g. `25.0` for "25%") when
/// the question asks for a percent, and probabilities as fractions in
/// `0.0..=1.0` unless a percent is explicitly requested.
pub fn numeric_target2(q: &str) -> Option<f64> {
    let s = normalize(q);
    if s.trim().is_empty() {
        return None;
    }
    // Most specific / most explicitly symbolic shapes first; the broad
    // "each/per" and bare-expression handlers run last so they cannot
    // swallow a more structured problem.
    let handlers: &[fn(&str) -> Option<f64>] = &[
        solve_linear_system,
        solve_polynomial_equation,
        exponents_logs,
        probability_combinatorics,
        sequences,
        geometry,
        unit_conversion,
        remainder_divisibility,
        mixture,
        interest,
        age_problem,
        consecutive_integers,
        sum_difference,
        ratio_problem,
        percent_problem,
        fraction_problem,
        work_rates,
        distance_rate_time,
        change_remainder,
        statistics,
        verbal_algebra,
        each_per_totals,
        arithmetic_expression,
    ];
    for h in handlers {
        if let Some(v) = h(&s) {
            return ok(v);
        }
    }
    None
}

fn ok(v: f64) -> Option<f64> {
    if v.is_finite() && v.abs() < 1e15 {
        // Snap near-integers so 0.1-style float noise does not leak out.
        let r = v.round();
        if (v - r).abs() < 1e-9 {
            Some(r)
        } else {
            Some(v)
        }
    } else {
        None
    }
}

fn normalize(q: &str) -> String {
    let mut s = crate::calc_ledger::normalize_latex(q).to_lowercase();
    for (a, b) in [
        ("×", "*"),
        ("·", "*"),
        ("÷", "/"),
        ("−", "-"),
        ("–", "-"),
        ("—", "-"),
        ("²", "^2"),
        ("³", "^3"),
        ("π", " pi "),
        ("√", " sqrt "),
        ("≤", "<="),
        ("≥", ">="),
        ("’", "'"),
        ("$", " $ "),
        ("£", " $ "),
        ("€", " $ "),
    ] {
        s = s.replace(a, b);
    }
    // Hyphen between letters is a word joiner ("twenty-five", "per-hour"
    // style compounds); a hyphen next to digits may be a minus sign.
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, c) in chars.iter().enumerate() {
        if *c == '-'
            && i > 0
            && chars[i - 1].is_alphabetic()
            && chars.get(i + 1).map_or(false, |n| n.is_alphabetic())
        {
            out.push(' ');
        } else {
            out.push(*c);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Number extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct FoundNum {
    v: f64,
    start: usize,
    end: usize,
    /// True when written as an explicit `a/b` fraction.
    is_fraction: bool,
}

fn word_value(w: &str) -> Option<f64> {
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
        _ => return None,
    })
}

fn is_tens(w: &str) -> bool {
    matches!(
        w,
        "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy" | "eighty" | "ninety"
    )
}

/// All numbers in `s`, in order: digits (with decimals, thousands commas,
/// `a/b` fractions, mixed numbers, scientific notation, leading minus) and
/// English number words ("twenty three", "one hundred five", "a dozen" is
/// handled by callers, not here).
fn numbers(s: &str) -> Vec<FoundNum> {
    let bytes = s.as_bytes();
    let mut out: Vec<FoundNum> = Vec::new();

    // --- digit forms ---
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit()
            || (bytes[i] == b'.' && bytes.get(i + 1).map_or(false, |b| b.is_ascii_digit()))
        {
            let start = i;
            let mut j = i;
            let mut seen_dot = false;
            while j < bytes.len() {
                let b = bytes[j];
                if b.is_ascii_digit() {
                    j += 1;
                } else if b == b',' && bytes.get(j + 1).map_or(false, |n| n.is_ascii_digit()) {
                    j += 1;
                } else if b == b'.'
                    && !seen_dot
                    && bytes.get(j + 1).map_or(false, |n| n.is_ascii_digit())
                {
                    seen_dot = true;
                    j += 1;
                } else {
                    break;
                }
            }
            // Scientific notation: 3.5e3 (but not "3 eggs").
            if j < bytes.len() && (bytes[j] == b'e') {
                let mut k = j + 1;
                if k < bytes.len() && (bytes[k] == b'-' || bytes[k] == b'+') {
                    k += 1;
                }
                if k < bytes.len() && bytes[k].is_ascii_digit() {
                    while k < bytes.len() && bytes[k].is_ascii_digit() {
                        k += 1;
                    }
                    j = k;
                }
            }
            let text: String = s[start..j].chars().filter(|c| *c != ',').collect();
            let mut val: f64 = match text.parse() {
                Ok(v) => v,
                Err(_) => {
                    i = j.max(i + 1);
                    continue;
                }
            };
            let mut end = j;
            let mut is_fraction = false;
            // Explicit fraction a/b (integers only, so "1.5/2" stays a
            // division for the expression parser, not a single number).
            if !seen_dot
                && end < bytes.len()
                && bytes[end] == b'/'
                && bytes.get(end + 1).map_or(false, |b| b.is_ascii_digit())
            {
                let dstart = end + 1;
                let mut k = dstart;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    k += 1;
                }
                if let Ok(den) = s[dstart..k].parse::<f64>() {
                    if den != 0.0 {
                        val /= den;
                        end = k;
                        is_fraction = true;
                    }
                }
            }
            // Leading minus: "is -5", "(-5", start of string.  A minus
            // after a digit/")" is binary subtraction, not a sign.
            let mut real_start = start;
            if start >= 1 && bytes[start - 1] == b'-' {
                let before = s[..start - 1].trim_end();
                let sign_ok = before.is_empty()
                    || before.ends_with(|c: char| c.is_alphabetic() || "(=:,<".contains(c));
                if sign_ok {
                    val = -val;
                    real_start = start - 1;
                }
            }
            out.push(FoundNum {
                v: val,
                start: real_start,
                end,
                is_fraction,
            });
            i = end.max(i + 1);
        } else {
            i += 1;
        }
    }

    // Mixed numbers: "1 1/2" -> 1.5 (single space, proper fraction).
    let mut merged: Vec<FoundNum> = Vec::with_capacity(out.len());
    for n in out {
        if n.is_fraction && n.v.abs() < 1.0 && n.v > 0.0 {
            if let Some(prev) = merged.last_mut() {
                let prev: &mut FoundNum = prev;
                if !prev.is_fraction
                    && prev.v.fract() == 0.0
                    && prev.v > 0.0
                    && n.start == prev.end + 1
                    && s.as_bytes().get(prev.end) == Some(&b' ')
                {
                    prev.v += n.v;
                    prev.end = n.end;
                    prev.is_fraction = true;
                    continue;
                }
            }
        }
        merged.push(n);
    }
    let mut out = merged;

    // --- word forms ---
    let words = word_tokens(s);
    let mut wi = 0;
    while wi < words.len() {
        let (w, wstart, _) = &words[wi];
        // "a hundred" / "a thousand"
        if (w == "a" || w == "an")
            && words
                .get(wi + 1)
                .map_or(false, |(n, _, _)| n == "hundred" || n == "thousand")
        {
            let scale = if words[wi + 1].0 == "hundred" {
                100.0
            } else {
                1000.0
            };
            let (rest, consumed) = parse_word_tail(&words, wi + 2);
            out.push(FoundNum {
                v: scale + rest,
                start: *wstart,
                end: words[wi + 1 + consumed].2,
                is_fraction: false,
            });
            wi += 2 + consumed;
            continue;
        }
        if word_value(w).is_none() && w != "hundred" && w != "thousand" {
            wi += 1;
            continue;
        }
        // Pronoun-ish "one": "one of the...", "the larger one".
        if w == "one" {
            let next = words.get(wi + 1).map(|t| t.0.as_str());
            let prev = if wi > 0 {
                Some(words[wi - 1].0.as_str())
            } else {
                None
            };
            if next == Some("of")
                || matches!(
                    prev,
                    Some(
                        "larger"
                            | "smaller"
                            | "other"
                            | "each"
                            | "first"
                            | "second"
                            | "third"
                            | "another"
                    )
                )
            {
                wi += 1;
                continue;
            }
        }
        // "two numbers" / "two people": a count of the unknowns, not a
        // given value; including it would corrupt sum/difference parsing.
        if words.get(wi + 1).map_or(false, |(n, _, _)| {
            n == "numbers" || n == "people" || n == "persons"
        }) {
            wi += 1;
            continue;
        }
        let (val, consumed) = parse_word_number(&words, wi);
        if consumed == 0 {
            wi += 1;
            continue;
        }
        out.push(FoundNum {
            v: val,
            start: *wstart,
            end: words[wi + consumed - 1].2,
            is_fraction: false,
        });
        wi += consumed;
    }

    out.sort_by_key(|n| n.start);
    out
}

/// Parse a word-number phrase starting at `words[i]`; returns value and
/// number of word tokens consumed (0 = not a number phrase).
fn parse_word_number(words: &[(String, usize, usize)], i: usize) -> (f64, usize) {
    let w = words[i].0.as_str();
    if w == "hundred" || w == "thousand" {
        let scale = if w == "hundred" { 100.0 } else { 1000.0 };
        let (rest, c) = parse_word_tail(words, i + 1);
        return (scale + rest, 1 + c);
    }
    let base = match word_value(w) {
        Some(v) => v,
        None => return (0.0, 0),
    };
    // "five hundred ..." / "five thousand ..."
    if base < 20.0 {
        if let Some((n, _, _)) = words.get(i + 1) {
            if n == "hundred" || n == "thousand" {
                let scale = if n == "hundred" { 100.0 } else { 1000.0 };
                let (rest, c) = parse_word_tail(words, i + 2);
                // "five thousand two hundred": tail may itself carry a
                // hundreds part, which parse_word_tail handles.
                return (base * scale + rest, 2 + c);
            }
        }
    }
    // "twenty three"
    if is_tens(w) {
        if let Some((n, _, _)) = words.get(i + 1) {
            if let Some(u) = word_value(n) {
                if u < 10.0 && u > 0.0 {
                    return (base + u, 2);
                }
            }
        }
    }
    (base, 1)
}

/// Optional tail after hundred/thousand: "[and] twenty three" etc.
fn parse_word_tail(words: &[(String, usize, usize)], i: usize) -> (f64, usize) {
    let mut idx = i;
    if words.get(idx).map_or(false, |(w, _, _)| w == "and") {
        idx += 1;
    }
    match words.get(idx) {
        Some((w, _, _)) if word_value(w).is_some() => {
            let (v, c) = parse_word_number(words, idx);
            (v, (idx - i) + c)
        }
        _ => (0.0, 0),
    }
}

fn word_tokens(s: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in s.char_indices() {
        if c.is_alphabetic() || c == '\'' {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(st) = start.take() {
            out.push((s[st..i].trim_matches('\'').to_string(), st, i));
        }
    }
    if let Some(st) = start {
        out.push((s[st..].trim_matches('\'').to_string(), st, s.len()));
    }
    out.retain(|(w, _, _)| !w.is_empty());
    out
}

fn vals(s: &str) -> Vec<f64> {
    numbers(s).iter().map(|n| n.v).collect()
}

fn has(s: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| s.contains(n))
}

/// Byte position of a whole-word occurrence.
fn word_pos(s: &str, word: &str) -> Option<usize> {
    word_tokens(s)
        .into_iter()
        .find(|(w, _, _)| w == word)
        .map(|(_, st, _)| st)
}

fn has_word(s: &str, words: &[&str]) -> bool {
    let toks = word_tokens(s);
    words.iter().any(|w| toks.iter().any(|(t, _, _)| t == w))
}

/// First number at or after the end of the first occurrence of `phrase`.
fn num_after(s: &str, phrase: &str) -> Option<f64> {
    let pos = s.find(phrase)? + phrase.len();
    numbers(s).into_iter().find(|n| n.start >= pos).map(|n| n.v)
}

/// Last number ending at or before the first occurrence of `phrase`.
fn num_before(s: &str, phrase: &str) -> Option<f64> {
    let pos = s.find(phrase)?;
    numbers(s)
        .into_iter()
        .rev()
        .find(|n| n.end <= pos)
        .map(|n| n.v)
}

/// Number immediately before a unit word, e.g. the `6` in "6 hours".
fn num_before_word(s: &str, word: &str) -> Option<f64> {
    let pos = word_pos(s, word)?;
    numbers(s)
        .into_iter()
        .rev()
        .find(|n| n.end <= pos && pos - n.end <= 2)
        .map(|n| n.v)
}

/// Number immediately before the *last* occurrence of a unit word
/// (e.g. the shift in "14 years old ... in 6 years").
fn num_before_word_last(s: &str, word: &str) -> Option<f64> {
    let pos = word_tokens(s)
        .into_iter()
        .rev()
        .find(|(w, _, _)| w == word)
        .map(|(_, st, _)| st)?;
    numbers(s)
        .into_iter()
        .rev()
        .find(|n| n.end <= pos && pos - n.end <= 2)
        .map(|n| n.v)
}

fn is_int(v: f64) -> bool {
    v.is_finite() && (v - v.round()).abs() < 1e-9
}

/// The interrogative tail of the question ("how many ...", "what is ..."),
/// used to decide what quantity is being asked for.
fn question_part(s: &str) -> &str {
    let mut best: Option<usize> = None;
    for kw in ["how ", "what ", "find ", "calculate ", "determine "] {
        if let Some(p) = s.rfind(kw) {
            best = Some(best.map_or(p, |b: usize| b.max(p)));
        }
    }
    match best {
        Some(p) => &s[p..],
        None => s,
    }
}

fn factorial(n: f64) -> Option<f64> {
    if !is_int(n) || n < 0.0 || n > 170.0 {
        return None;
    }
    let mut acc = 1.0;
    let mut k = 2.0;
    while k <= n {
        acc *= k;
        k += 1.0;
    }
    Some(acc)
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

// ---------------------------------------------------------------------------
// Small polynomial / arithmetic expression parser (degree <= 2 in x)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Poly {
    /// [constant, x, x^2]
    c: [f64; 3],
    has_var: bool,
}

impl Poly {
    fn constant(v: f64) -> Self {
        Poly {
            c: [v, 0.0, 0.0],
            has_var: false,
        }
    }
    fn var() -> Self {
        Poly {
            c: [0.0, 1.0, 0.0],
            has_var: true,
        }
    }
    fn add(self, o: Poly) -> Poly {
        Poly {
            c: [self.c[0] + o.c[0], self.c[1] + o.c[1], self.c[2] + o.c[2]],
            has_var: self.has_var || o.has_var,
        }
    }
    fn neg(self) -> Poly {
        Poly {
            c: [-self.c[0], -self.c[1], -self.c[2]],
            has_var: self.has_var,
        }
    }
    fn mul(self, o: Poly) -> Option<Poly> {
        let mut c = [0.0; 3];
        for i in 0..3 {
            for j in 0..3 {
                if self.c[i] != 0.0 && o.c[j] != 0.0 {
                    if i + j > 2 {
                        return None;
                    }
                    c[i + j] += self.c[i] * o.c[j];
                }
            }
        }
        Some(Poly {
            c,
            has_var: self.has_var || o.has_var,
        })
    }
    fn is_constant(&self) -> bool {
        self.c[1] == 0.0 && self.c[2] == 0.0
    }
}

struct ExprParser {
    chars: Vec<char>,
    pos: usize,
}

impl ExprParser {
    fn new(text: &str) -> Self {
        ExprParser {
            chars: text.chars().collect(),
            pos: 0,
        }
    }
    fn peek(&self) -> Option<char> {
        let mut p = self.pos;
        while p < self.chars.len() && self.chars[p] == ' ' {
            p += 1;
        }
        self.chars.get(p).copied()
    }
    fn bump(&mut self) -> Option<char> {
        while self.pos < self.chars.len() && self.chars[self.pos] == ' ' {
            self.pos += 1;
        }
        let c = self.chars.get(self.pos).copied();
        if c.is_some() {
            self.pos += 1;
        }
        c
    }
    fn eat(&mut self, want: char) -> bool {
        if self.peek() == Some(want) {
            self.bump();
            true
        } else {
            false
        }
    }
    fn at_end(&self) -> bool {
        self.peek().is_none()
    }

    fn parse_expr(&mut self) -> Option<Poly> {
        let mut lhs = self.parse_term()?;
        loop {
            if self.eat('+') {
                lhs = lhs.add(self.parse_term()?);
            } else if self.peek() == Some('-') {
                self.bump();
                lhs = lhs.add(self.parse_term()?.neg());
            } else {
                return Some(lhs);
            }
        }
    }

    fn parse_term(&mut self) -> Option<Poly> {
        let mut lhs = self.parse_factor()?;
        loop {
            if self.eat('*') {
                lhs = lhs.mul(self.parse_factor()?)?;
            } else if self.eat('/') {
                let rhs = self.parse_factor()?;
                if !rhs.is_constant() || rhs.c[0] == 0.0 {
                    return None;
                }
                lhs = lhs.mul(Poly::constant(1.0 / rhs.c[0]))?;
            } else if matches!(self.peek(), Some(c) if c == '(' || c.is_alphabetic()) {
                // Implicit multiplication: 2x, 2(x+1), (x+1)(x+2).
                // (A digit here would be a separate number, not a product.)
                lhs = lhs.mul(self.parse_factor()?)?;
            } else {
                return Some(lhs);
            }
        }
    }

    fn parse_factor(&mut self) -> Option<Poly> {
        // Unary sign.
        if self.eat('+') {
            return self.parse_factor();
        }
        if self.peek() == Some('-') {
            self.bump();
            return Some(self.parse_factor()?.neg());
        }
        let mut base = self.parse_atom()?;
        // Postfix factorial / percent on constants.
        loop {
            if self.eat('!') {
                if !base.is_constant() {
                    return None;
                }
                base = Poly::constant(factorial(base.c[0])?);
            } else if self.eat('%') {
                if !base.is_constant() {
                    return None;
                }
                base = Poly::constant(base.c[0] / 100.0);
            } else {
                break;
            }
        }
        if self.eat('^') {
            let exp = self.parse_factor()?;
            if !exp.is_constant() {
                return None;
            }
            let e = exp.c[0];
            if base.is_constant() {
                if base.c[0] < 0.0 && !is_int(e) {
                    return None;
                }
                return Some(Poly::constant(base.c[0].powf(e)));
            }
            // Variable base: only small integer powers stay in degree<=2.
            if !is_int(e) || e < 0.0 || e > 2.0 {
                return None;
            }
            let mut acc = Poly::constant(1.0);
            acc.has_var = base.has_var;
            for _ in 0..(e as i64) {
                acc = acc.mul(base)?;
            }
            return Some(acc);
        }
        Some(base)
    }

    fn parse_atom(&mut self) -> Option<Poly> {
        match self.peek()? {
            '(' => {
                self.bump();
                let inner = self.parse_expr()?;
                if !self.eat(')') {
                    return None;
                }
                Some(inner)
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut text = String::new();
                let mut seen_dot = false;
                while let Some(ch) = self.peek() {
                    if ch.is_ascii_digit() || (ch == '.' && !seen_dot) {
                        if ch == '.' {
                            seen_dot = true;
                        }
                        text.push(ch);
                        self.bump();
                    } else if ch == ',' {
                        self.bump(); // thousands separator
                    } else {
                        break;
                    }
                }
                text.parse::<f64>().ok().map(Poly::constant)
            }
            c if c.is_alphabetic() => {
                let mut word = String::new();
                while let Some(ch) = self.peek() {
                    if ch.is_alphabetic() {
                        word.push(ch);
                        self.bump();
                    } else {
                        break;
                    }
                }
                match word.as_str() {
                    "x" => Some(Poly::var()),
                    "pi" => Some(Poly::constant(PI)),
                    "e" => Some(Poly::constant(std::f64::consts::E)),
                    "sqrt" => {
                        if !self.eat('(') {
                            return None;
                        }
                        let inner = self.parse_expr()?;
                        if !self.eat(')') || !inner.is_constant() || inner.c[0] < 0.0 {
                            return None;
                        }
                        Some(Poly::constant(inner.c[0].sqrt()))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// Parse a whole string as an expression; trailing junk fails.
fn parse_poly(text: &str) -> Option<Poly> {
    let mut p = ExprParser::new(text);
    let v = p.parse_expr()?;
    if p.at_end() {
        Some(v)
    } else {
        None
    }
}

/// Try to read `lhs = rhs` out of a sentence, tolerating leading words
/// ("solve ...", "the roots of ...") and trailing words ("... for x").
/// Returns (lhs - rhs) as a polynomial.
fn parse_equation(s: &str) -> Option<Poly> {
    let eq = s.find('=')?;
    if s[eq..].starts_with("==") || s[..eq].ends_with(|c| "<>!".contains(c)) {
        return None;
    }
    let left = &s[..eq];
    let right_full = &s[eq + 1..];
    // Right side: try prefixes ending at sentence punctuation / words.
    let right_candidates: Vec<&str> = {
        let mut v = vec![right_full.trim()];
        for (i, c) in right_full.char_indices() {
            if c == '?' || c == '.' || c == ',' || c == ';' {
                v.push(right_full[..i].trim());
            }
        }
        // "... = 20 for x" style: drop trailing word groups.
        let mut r = right_full.trim();
        while let Some(sp) = r.rfind(' ') {
            r = r[..sp].trim();
            if !r.is_empty() {
                v.push(r);
            }
        }
        v
    };
    // Left side: try suffixes starting at each word boundary.
    let mut starts: Vec<usize> = vec![0];
    for (i, c) in left.char_indices() {
        if c == ' ' || c == ':' || c == ',' {
            starts.push(i + 1);
        }
    }
    for st in starts {
        let ltext = left[st..].trim();
        if ltext.is_empty() {
            continue;
        }
        let lp = match parse_poly(ltext) {
            Some(p) => p,
            None => continue,
        };
        for rtext in &right_candidates {
            if rtext.is_empty() {
                continue;
            }
            if let Some(rp) = parse_poly(rtext) {
                return Some(lp.add(rp.neg()));
            }
        }
    }
    None
}

fn solve_polynomial_equation(s: &str) -> Option<f64> {
    let has_eq = s.contains('=');
    let mentions_quad = has(
        s,
        &["quadratic", "discriminant", "vertex", "roots of", "root of"],
    );
    if !has_eq && !mentions_quad {
        return None;
    }
    // A bare polynomial with no '=' ("discriminant of x^2+3x+2"): treat
    // the expression after "of" as = 0.
    let poly = if has_eq {
        parse_equation(s)?
    } else {
        let idx = s.rfind(" of ")? + 4;
        parse_poly(s[idx..].trim().trim_end_matches(['?', '.']))?
    };
    if !poly.has_var {
        return None;
    }
    let (c, b, a) = (poly.c[0], poly.c[1], poly.c[2]);
    let q = question_part(s);

    if s.contains("discriminant") {
        if a == 0.0 {
            return None;
        }
        return Some(b * b - 4.0 * a * c);
    }
    if a != 0.0 {
        // Quadratic.
        if s.contains("vertex")
            || has(
                s,
                &["minimum value", "maximum value", "min value", "max value"],
            )
        {
            let xv = -b / (2.0 * a);
            if has(q, &["x coordinate", "x-coordinate", "x value", "where"])
                || s.contains("vertex") && !has(s, &["minimum value", "maximum value"])
            {
                return Some(xv);
            }
            return Some(a * xv * xv + b * xv + c);
        }
        if has(s, &["sum of the roots", "sum of roots"]) {
            return Some(-b / a);
        }
        if has(s, &["product of the roots", "product of roots"]) {
            return Some(c / a);
        }
        let disc = b * b - 4.0 * a * c;
        if disc < -1e-12 {
            return None; // no real roots
        }
        let sq = disc.max(0.0).sqrt();
        let r1 = (-b - sq) / (2.0 * a);
        let r2 = (-b + sq) / (2.0 * a);
        let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
        if (hi - lo).abs() < 1e-12 {
            return Some(lo);
        }
        if has(
            s,
            &["larger root", "greater root", "bigger root", "largest root"],
        ) {
            return Some(hi);
        }
        if has(s, &["smaller root", "lesser root", "smallest root"]) {
            return Some(lo);
        }
        if s.contains("positive root") {
            let pos: Vec<f64> = [lo, hi].into_iter().filter(|r| *r > 0.0).collect();
            if pos.len() == 1 {
                return Some(pos[0]);
            }
            return None;
        }
        if s.contains("negative root") {
            let neg: Vec<f64> = [lo, hi].into_iter().filter(|r| *r < 0.0).collect();
            if neg.len() == 1 {
                return Some(neg[0]);
            }
            return None;
        }
        // Two distinct roots and no selector: ambiguous, stay silent.
        return None;
    }
    // Linear: b x + c = 0.
    if b == 0.0 {
        return None;
    }
    Some(-c / b)
}

/// Two linear equations in x and y, e.g. "x + y = 30, x - y = 8. find x".
fn solve_linear_system(s: &str) -> Option<f64> {
    if !s.contains('x') || !s.contains('y') || s.matches('=').count() < 2 {
        return None;
    }
    // Split into equation fragments on commas/semicolons/"and".
    let cleaned = s.replace(" and ", ",");
    let frags: Vec<&str> = cleaned.split([',', ';']).collect();
    let mut eqs: Vec<(f64, f64, f64)> = Vec::new(); // a x + b y = c
    for frag in frags {
        if !frag.contains('=') {
            continue;
        }
        // Rewrite y as a second marker: parse with y -> coefficient by
        // evaluating the fragment as poly in x after substituting y terms
        // manually is overkill; instead extract coefficients textually.
        if let Some(eq) = parse_xy_equation(frag) {
            eqs.push(eq);
        }
    }
    if eqs.len() != 2 {
        return None;
    }
    let (a1, b1, c1) = eqs[0];
    let (a2, b2, c2) = eqs[1];
    let det = a1 * b2 - a2 * b1;
    if det.abs() < 1e-12 {
        return None;
    }
    let x = (c1 * b2 - c2 * b1) / det;
    let y = (a1 * c2 - a2 * c1) / det;
    let q = question_part(s);
    let asks_x = has(q, &["find x", "what is x", "value of x", "x =", "x="]);
    let asks_y = has(q, &["find y", "what is y", "value of y", "y =", "y="]);
    match (asks_x, asks_y) {
        (true, false) => Some(x),
        (false, true) => Some(y),
        _ => None,
    }
}

/// Parse "2x + 3y = 12" (also with leading words) into (2, 3, 12).
fn parse_xy_equation(frag: &str) -> Option<(f64, f64, f64)> {
    // Drop a trailing sentence after the equation ("= 8. find x.").
    let frag = match frag.find(". ") {
        Some(dot) => &frag[..dot],
        None => frag.trim_end_matches(['.', '?']),
    };
    let eq = frag.find('=')?;
    let parse_side = |text: &str| -> Option<(f64, f64, f64)> {
        // Normalise into signed terms.
        let t = text.replace('-', "+-");
        let mut ax = 0.0;
        let mut by = 0.0;
        let mut k = 0.0;
        let mut saw_any = false;
        for raw in t.split('+') {
            let term = raw.trim();
            if term.is_empty() {
                continue;
            }
            let (sign, body) = if let Some(rest) = term.strip_prefix('-') {
                (-1.0, rest.trim())
            } else {
                (1.0, term)
            };
            // Strip leading words ("solve", "given") from the body.
            let body = body.split_whitespace().last().unwrap_or(body);
            if body.is_empty() {
                continue;
            }
            saw_any = true;
            if let Some(coef) = body.strip_suffix('x') {
                let coef = coef.trim().trim_end_matches('*').trim();
                ax += sign
                    * if coef.is_empty() {
                        1.0
                    } else {
                        coef.parse().ok()?
                    };
            } else if let Some(coef) = body.strip_suffix('y') {
                let coef = coef.trim().trim_end_matches('*').trim();
                by += sign
                    * if coef.is_empty() {
                        1.0
                    } else {
                        coef.parse().ok()?
                    };
            } else {
                k += sign * body.parse::<f64>().ok()?;
            }
        }
        if saw_any {
            Some((ax, by, k))
        } else {
            None
        }
    };
    let (ax, by, k) = parse_side(&frag[..eq])?;
    let (ax2, by2, k2) = parse_side(&frag[eq + 1..])?;
    Some((ax - ax2, by - by2, k2 - k))
}

// ---------------------------------------------------------------------------
// Exponents and logarithms
// ---------------------------------------------------------------------------

fn exponents_logs(s: &str) -> Option<f64> {
    let ns = vals(s);

    // "square root of 144", "cube root of 27", "sqrt(81)".
    if s.contains("square root") {
        let v = num_after(s, "square root of").or_else(|| ns.first().copied())?;
        if v < 0.0 {
            return None;
        }
        return Some(v.sqrt());
    }
    if s.contains("cube root") {
        let v = num_after(s, "cube root of").or_else(|| ns.first().copied())?;
        return Some(v.cbrt());
    }
    if s.contains("sqrt") {
        if let Some(p) = parse_poly(extract_expression(s)?) {
            if p.is_constant() {
                return Some(p.c[0]);
            }
        }
        return None;
    }

    // Logarithms: "log base 2 of 32", "log_2(32)", "log2(32)",
    // "log base 10 of 1000", "ln(e^2)", "natural log of ...".
    if has(s, &["log", "ln(", "ln "]) {
        if let Some(v) = parse_log(s) {
            return Some(v);
        }
        // A log we cannot parse confidently: do not fall through to a
        // handler that might treat its numbers as something else.
        if s.contains("log") {
            return None;
        }
    }

    // "2^x = 32, find x" / "3^x = 81".
    if s.contains("^x") && s.contains('=') {
        let eq = s.find('=')?;
        let base = num_before(s, "^x")?;
        let rhs = num_after(&s[eq..], "=")?;
        if base > 0.0 && base != 1.0 && rhs > 0.0 {
            return Some(rhs.ln() / base.ln());
        }
        return None;
    }

    // "5 squared", "4 cubed", "2 to the power of 10", "3 to the 4th power".
    if has_word(s, &["squared"]) && ns.len() == 1 {
        return Some(ns[0] * ns[0]);
    }
    if has_word(s, &["cubed"]) && ns.len() == 1 {
        return Some(ns[0].powi(3));
    }
    if s.contains("to the power of") && ns.len() >= 2 {
        return Some(ns[0].powf(ns[1]));
    }
    if s.contains("power") && ns.len() == 2 {
        // "2 to the 5th power" — the ordinal 5 is a digit number here.
        return Some(ns[0].powf(ns[1]));
    }

    // Bare power expression "what is 2^10?" / "calculate 3^4 + 1".
    if s.contains('^') && !s.contains('x') {
        if let Some(expr) = extract_expression(s) {
            if let Some(p) = parse_poly(expr) {
                if p.is_constant() {
                    return Some(p.c[0]);
                }
            }
        }
    }
    None
}

fn parse_log(s: &str) -> Option<f64> {
    // ln(...) / natural log of X (X may be e^k).
    if has(s, &["natural log", "ln(", "ln "]) {
        if let Some(idx) = s.find("e^") {
            // ln(e^k) = k, when the e^k is the argument.
            let after = &s[idx + 2..];
            let k: f64 = after
                .trim_start_matches(['(', ' '])
                .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
                .next()?
                .parse()
                .ok()?;
            return Some(k);
        }
        let arg = num_after(s, "natural log of")
            .or_else(|| num_after(s, "ln"))
            .or_else(|| vals(s).first().copied())?;
        if arg > 0.0 {
            return Some(arg.ln());
        }
        return None;
    }
    // log base B of A
    if s.contains("log base") {
        let base = num_after(s, "log base")?;
        let arg = num_after(s, " of ")?;
        if base > 0.0 && base != 1.0 && arg > 0.0 {
            return Some(arg.ln() / base.ln());
        }
        return None;
    }
    // log_B(A) / logB(A) / log(A) (base 10 by school convention).
    let idx = s.find("log")?;
    let rest = &s[idx + 3..];
    let rest = rest.trim_start_matches(['_', ' ']);
    let (base, arg_text) = if let Some(paren) = rest.find('(') {
        let before = rest[..paren].trim();
        let base = if before.is_empty() {
            10.0
        } else {
            before.parse::<f64>().ok()?
        };
        (base, &rest[paren + 1..])
    } else {
        // "log 1000" / "log2 32" already handled the digit-base form
        // above only with parens; here a bare argument means base 10.
        (10.0, rest)
    };
    let arg: f64 = arg_text
        .trim()
        .trim_end_matches([')', '?', '.'])
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    if base > 0.0 && base != 1.0 && arg > 0.0 {
        Some(arg.ln() / base.ln())
    } else {
        None
    }
}

/// Pull a bare arithmetic expression out of "what is ...?" style text.
/// Returns None unless what remains is purely expression characters.
fn extract_expression(s: &str) -> Option<&str> {
    let mut text = s.trim().trim_end_matches(['?', '.', '!']).trim();
    for prefix in [
        "what is",
        "what's",
        "calculate",
        "compute",
        "evaluate",
        "find the value of",
        "find",
        "solve",
        "simplify",
        "how much is",
    ] {
        if let Some(rest) = text.strip_prefix(prefix) {
            text = rest.trim().trim_start_matches(':').trim();
            break;
        }
    }
    if text.is_empty() {
        return None;
    }
    let allowed = text.chars().all(|c| {
        c.is_ascii_digit()
            || c.is_whitespace()
            || "+-*/^().%!,".contains(c)
            || "xpie sqrt".contains(c)
    });
    if !allowed {
        return None;
    }
    // Must contain at least one digit and one operator-ish character.
    if !text.chars().any(|c| c.is_ascii_digit())
        || !text.chars().any(|c| "+-*/^%!".contains(c) || c == '(')
    {
        return None;
    }
    Some(text)
}

// ---------------------------------------------------------------------------
// Probability, combinations, permutations
// ---------------------------------------------------------------------------

fn choose(n: f64, k: f64) -> Option<f64> {
    if !is_int(n) || !is_int(k) || n < 0.0 || k < 0.0 || k > n || n > 1000.0 {
        return None;
    }
    let k = k.min(n - k);
    let mut acc = 1.0;
    let mut i = 1.0;
    while i <= k {
        acc = acc * (n - k + i) / i;
        i += 1.0;
    }
    Some(acc)
}

fn permute(n: f64, k: f64) -> Option<f64> {
    if !is_int(n) || !is_int(k) || n < 0.0 || k < 0.0 || k > n || n > 170.0 {
        return None;
    }
    let mut acc = 1.0;
    let mut i = 0.0;
    while i < k {
        acc *= n - i;
        i += 1.0;
    }
    Some(acc)
}

fn probability_combinatorics(s: &str) -> Option<f64> {
    let ns = vals(s);
    let wants_percent = s.contains("percent") || s.contains('%');

    // Factorial: "5!", "factorial of 6".
    if s.contains("factorial") {
        let n = num_after(s, "factorial of").or_else(|| ns.first().copied())?;
        return factorial(n);
    }
    if s.contains('!') && !s.contains('=') {
        if let Some(expr) = extract_expression(s) {
            if let Some(p) = parse_poly(expr) {
                if p.is_constant() {
                    return Some(p.c[0]);
                }
            }
        }
    }

    // "10 choose 3", "c(10, 3)", "p(7, 4)".
    if s.contains("choose") && ns.len() >= 2 {
        if let Some(n) = num_before(s, "choose") {
            if (n - ns[0]).abs() < 1e-12 {
                return choose(ns[0], ns[1]);
            }
        }
    }
    for (tag, is_perm) in [("c(", false), ("p(", true)] {
        if let Some(idx) = s.find(tag) {
            let inside: Vec<f64> = vals(&s[idx..]);
            if inside.len() >= 2 {
                return if is_perm {
                    permute(inside[0], inside[1])
                } else {
                    choose(inside[0], inside[1])
                };
            }
        }
    }

    let counting = has(
        s,
        &[
            "how many ways",
            "number of ways",
            "combinations",
            "permutations",
            "arrangements",
        ],
    );
    if counting || has_word(s, &["arrange", "arranged", "arranging"]) {
        let order_matters = has(
            s,
            &[
                "permutation",
                "arrange",
                "arrangement",
                "in a line",
                "in a row",
                "order matters",
                "ranked",
                "first, second",
            ],
        );
        // "choose/select/pick K from/of N" and "committee of K from N".
        let pick = num_after(s, "choose")
            .or_else(|| num_after(s, "select"))
            .or_else(|| num_after(s, "pick"))
            .or_else(|| num_after(s, "committee of"))
            .or_else(|| num_after(s, "group of"))
            .or_else(|| num_after(s, "team of"));
        let pool = num_after(s, "from")
            .or_else(|| num_after(s, "out of"))
            .or_else(|| num_after(s, "among"));
        if let (Some(k), Some(n)) = (pick, pool) {
            return if order_matters && !s.contains("combination") {
                permute(n, k)
            } else {
                choose(n, k)
            };
        }
        // "arrange N books/people/letters" -> N!
        if order_matters && ns.len() == 1 {
            return factorial(ns[0]);
        }
        // "permutations of N taken K" / "combinations of N taken K".
        if s.contains("taken") && ns.len() >= 2 {
            return if s.contains("permutation") {
                permute(ns[0], ns[1])
            } else {
                choose(ns[0], ns[1])
            };
        }
        // "choose K ... N ..." with exactly two numbers: larger is pool.
        if has_word(s, &["choose", "select", "pick"]) && ns.len() == 2 {
            let (n, k) = if ns[0] >= ns[1] {
                (ns[0], ns[1])
            } else {
                (ns[1], ns[0])
            };
            return choose(n, k);
        }
        if counting {
            return None; // counting question we cannot pin down
        }
    }

    if !s.contains("probability") && !s.contains("chance") && !s.contains("odds") {
        return None;
    }
    let scale = if wants_percent { 100.0 } else { 1.0 };

    // Coloured-object bag: "3 red and 7 blue marbles, probability of red".
    let colors = [
        "red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink", "brown",
    ];
    let mut counts: Vec<(&str, f64)> = Vec::new();
    for c in colors {
        if let Some(n) = num_before_word(s, c) {
            counts.push((c, n));
        }
    }
    if counts.len() >= 2 {
        let total: f64 = counts.iter().map(|(_, n)| n).sum();
        if total <= 0.0 {
            return None;
        }
        // Asked colour: the one named after "probability/chance".
        let tail_start = s
            .find("probability")
            .or_else(|| s.find("chance"))
            .unwrap_or(0);
        let tail = &s[tail_start..];
        for (c, n) in &counts {
            if has_word(tail, &[c]) {
                let p = if tail.contains("not ") || tail.contains("n't") {
                    (total - n) / total
                } else {
                    n / total
                };
                return Some(p * scale);
            }
        }
        return None;
    }

    // Coin flips.
    if has_word(s, &["coin", "coins"]) {
        if has(s, &["at least one head", "at least one heads"]) {
            let flips = ns.first().copied().unwrap_or(2.0);
            if is_int(flips) && flips >= 1.0 && flips <= 30.0 {
                return Some((1.0 - 0.5f64.powf(flips)) * scale);
            }
            return None;
        }
        if has(s, &["both heads", "two heads", "both tails", "two tails"]) {
            return Some(0.25 * scale);
        }
        if has_word(s, &["heads", "head", "tails", "tail"]) {
            return Some(0.5 * scale);
        }
        return None;
    }

    // Single die.
    if has_word(s, &["die", "dice"]) && !s.contains("two dice") && !s.contains("2 dice") {
        if has_word(s, &["even"]) || has_word(s, &["odd"]) {
            return Some(0.5 * scale);
        }
        if has(s, &["greater than", "more than"]) {
            let t = ns.iter().copied().find(|v| *v >= 1.0 && *v <= 6.0)?;
            return Some(((6.0 - t).max(0.0) / 6.0) * scale);
        }
        if has(s, &["less than", "fewer than"]) {
            let t = ns.iter().copied().find(|v| *v >= 1.0 && *v <= 6.0)?;
            return Some((((t - 1.0).max(0.0)) / 6.0) * scale);
        }
        // A specific face.
        if ns.iter().any(|v| is_int(*v) && *v >= 1.0 && *v <= 6.0) {
            return Some((1.0 / 6.0) * scale);
        }
        return None;
    }

    // Standard 52-card deck.
    if has(s, &["deck", "card"]) {
        let fav = if has_word(s, &["ace", "king", "queen", "jack"]) {
            4.0
        } else if has_word(
            s,
            &[
                "heart", "hearts", "spade", "spades", "club", "clubs", "diamond", "diamonds",
            ],
        ) {
            13.0
        } else if has(s, &["red card", "black card"]) {
            26.0
        } else if has_word(s, &["face"]) {
            12.0
        } else {
            return None;
        };
        return Some((fav / 52.0) * scale);
    }

    // "probability ... 3 out of 10" style explicit counts.
    if s.contains("out of") && ns.len() >= 2 {
        let (fav, total) = (ns[0], ns[1]);
        if total > 0.0 && fav >= 0.0 && fav <= total {
            return Some((fav / total) * scale);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Sequences
// ---------------------------------------------------------------------------

fn ordinal_value(s: &str) -> Option<f64> {
    // "10th term", "term number 10", "tenth term".
    if let Some(n) = num_after(s, "term number") {
        return Some(n);
    }
    for (i, c) in s.char_indices() {
        if c.is_ascii_digit() {
            let rest = &s[i..];
            let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
            let suffix = &rest[digits.len()..];
            if ["st", "nd", "rd", "th"]
                .iter()
                .any(|suf| suffix.starts_with(suf))
            {
                if let Ok(v) = digits.parse::<f64>() {
                    return Some(v);
                }
            }
        }
    }
    let ordinals = [
        ("first", 1.0),
        ("second", 2.0),
        ("third", 3.0),
        ("fourth", 4.0),
        ("fifth", 5.0),
        ("sixth", 6.0),
        ("seventh", 7.0),
        ("eighth", 8.0),
        ("ninth", 9.0),
        ("tenth", 10.0),
        ("eleventh", 11.0),
        ("twelfth", 12.0),
        ("twentieth", 20.0),
    ];
    for (w, v) in ordinals {
        // Only count an ordinal that qualifies "term" (so "first term is 3"
        // in a definition is not mistaken for the asked index when a
        // digit ordinal is also present; digit form was checked first).
        if s.contains(&format!("{} term", w)) && !s.contains(&format!("{} term is", w)) {
            return Some(v);
        }
    }
    None
}

fn sequences(s: &str) -> Option<f64> {
    let ns = vals(s);

    // Sums of ranges: "sum of integers from 1 to 100",
    // "sum of the first 20 positive integers", squares/cubes/evens/odds.
    if s.contains("sum") {
        if let Some(v) = sequence_sum(s, &ns) {
            return Some(v);
        }
    }

    // Explicit arithmetic/geometric definitions.
    let is_arith = s.contains("arithmetic");
    let is_geo = s.contains("geometric");
    if is_arith || is_geo {
        let first = num_after(s, "first term is")
            .or_else(|| num_after(s, "first term"))
            .or_else(|| num_after(s, "starts with"))
            .or_else(|| ns.first().copied())?;
        let idx = ordinal_value(s);
        if is_arith {
            let d = num_after(s, "common difference is")
                .or_else(|| num_after(s, "common difference"))
                .or_else(|| num_after(s, "difference of"))
                .or_else(|| num_after(s, "increases by"))?;
            if s.contains("sum") {
                let n = idx.or_else(|| num_after(s, "first"))?;
                if n >= 1.0 && is_int(n) {
                    return Some(n / 2.0 * (2.0 * first + (n - 1.0) * d));
                }
                return None;
            }
            let n = idx?;
            if n >= 1.0 {
                return Some(first + (n - 1.0) * d);
            }
            return None;
        }
        let r = num_after(s, "common ratio is")
            .or_else(|| num_after(s, "common ratio"))
            .or_else(|| num_after(s, "ratio of"))
            .or_else(|| num_after(s, "multiplied by"))?;
        if s.contains("sum") {
            let n = idx.or_else(|| num_after(s, "first"))?;
            if n >= 1.0 && is_int(n) && r != 1.0 {
                return Some(first * (r.powf(n) - 1.0) / (r - 1.0));
            }
            return None;
        }
        let n = idx?;
        if n >= 1.0 {
            return Some(first * r.powf(n - 1.0));
        }
        return None;
    }

    // Listed sequence: "3, 7, 11, 15, ... next term / 10th term".
    if has_word(s, &["sequence", "series"]) || s.contains("...") || s.contains("next term") {
        // The listed terms are the comma-separated run of numbers.
        if let Some(terms) = listed_terms(s) {
            if terms.len() >= 3 {
                let idx = ordinal_value(s);
                let wants_next = has(s, &["next term", "next number", "comes next"]);
                let target = if wants_next {
                    Some(terms.len() as f64 + 1.0)
                } else {
                    idx
                };
                if let Some(n) = target {
                    if n < 1.0 {
                        return None;
                    }
                    // Arithmetic?
                    let d = terms[1] - terms[0];
                    if terms.windows(2).all(|w| (w[1] - w[0] - d).abs() < 1e-9) {
                        if s.contains("sum") {
                            return Some(n / 2.0 * (2.0 * terms[0] + (n - 1.0) * d));
                        }
                        return Some(terms[0] + (n - 1.0) * d);
                    }
                    // Geometric?
                    if terms[0] != 0.0 {
                        let r = terms[1] / terms[0];
                        if terms
                            .windows(2)
                            .all(|w| w[0] != 0.0 && (w[1] / w[0] - r).abs() < 1e-9)
                        {
                            return Some(terms[0] * r.powf(n - 1.0));
                        }
                    }
                    // Fibonacci-like: each term sums the previous two.
                    if wants_next
                        && terms.len() >= 3
                        && (2..terms.len())
                            .all(|i| (terms[i] - terms[i - 1] - terms[i - 2]).abs() < 1e-9)
                    {
                        return Some(terms[terms.len() - 1] + terms[terms.len() - 2]);
                    }
                }
            }
        }
    }
    None
}

fn sequence_sum(s: &str, ns: &[f64]) -> Option<f64> {
    // "sum of integers/numbers from A to B"
    if s.contains("from") && s.contains(" to ") && ns.len() >= 2 {
        let (a, b) = (ns[0], ns[1]);
        if is_int(a) && is_int(b) && b >= a {
            let count = b - a + 1.0;
            if has_word(s, &["even"]) {
                let first = if (a as i64) % 2 == 0 { a } else { a + 1.0 };
                let last = if (b as i64) % 2 == 0 { b } else { b - 1.0 };
                if last < first {
                    return Some(0.0);
                }
                let cnt = (last - first) / 2.0 + 1.0;
                return Some(cnt * (first + last) / 2.0);
            }
            if has_word(s, &["odd"]) {
                let first = if (a as i64).rem_euclid(2) == 1 {
                    a
                } else {
                    a + 1.0
                };
                let last = if (b as i64).rem_euclid(2) == 1 {
                    b
                } else {
                    b - 1.0
                };
                if last < first {
                    return Some(0.0);
                }
                let cnt = (last - first) / 2.0 + 1.0;
                return Some(cnt * (first + last) / 2.0);
            }
            return Some(count * (a + b) / 2.0);
        }
        return None;
    }
    // "sum of the first N positive integers / natural numbers / squares..."
    if s.contains("first") && ns.len() == 1 {
        let n = ns[0];
        if !is_int(n) || n < 1.0 {
            return None;
        }
        if s.contains("square") {
            return Some(n * (n + 1.0) * (2.0 * n + 1.0) / 6.0);
        }
        if s.contains("cube") {
            let t = n * (n + 1.0) / 2.0;
            return Some(t * t);
        }
        if has_word(s, &["even"]) {
            return Some(n * (n + 1.0));
        }
        if has_word(s, &["odd"]) {
            return Some(n * n);
        }
        if has(
            s,
            &[
                "positive integers",
                "natural numbers",
                "integers",
                "numbers",
            ],
        ) {
            return Some(n * (n + 1.0) / 2.0);
        }
    }
    None
}

/// Extract a comma-separated run of at least three numbers, if present.
fn listed_terms(s: &str) -> Option<Vec<f64>> {
    let nums = numbers(s);
    let mut best: Vec<f64> = Vec::new();
    let mut cur: Vec<f64> = Vec::new();
    for (i, n) in nums.iter().enumerate() {
        if i == 0 {
            cur.push(n.v);
            continue;
        }
        let gap = &s[nums[i - 1].end..n.start];
        if gap.trim() == "," {
            cur.push(n.v);
        } else {
            if cur.len() > best.len() {
                best = cur.clone();
            }
            cur = vec![n.v];
        }
    }
    if cur.len() > best.len() {
        best = cur;
    }
    if best.len() >= 3 {
        Some(best)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

fn geometry(s: &str) -> Option<f64> {
    let ns = vals(s);
    let q = question_part(s);

    // Supplementary / complementary angles.
    if s.contains("supplement") && ns.len() == 1 {
        return Some(180.0 - ns[0]);
    }
    if s.contains("complement") && ns.len() == 1 {
        return Some(90.0 - ns[0]);
    }

    // Polygon angle sums.
    let polygon_sides: Option<f64> = if s.contains("triangle") {
        Some(3.0)
    } else if s.contains("quadrilateral") {
        Some(4.0)
    } else if s.contains("pentagon") {
        Some(5.0)
    } else if s.contains("hexagon") {
        Some(6.0)
    } else if s.contains("heptagon") {
        Some(7.0)
    } else if s.contains("octagon") {
        Some(8.0)
    } else if s.contains("nonagon") {
        Some(9.0)
    } else if s.contains("decagon") {
        Some(10.0)
    } else if s.contains("polygon") {
        ns.iter().copied().find(|v| is_int(*v) && *v >= 3.0)
    } else {
        None
    };
    if let Some(n) = polygon_sides {
        if has(
            s,
            &[
                "sum of the interior angles",
                "sum of interior angles",
                "interior angles sum",
                "sum of the angles",
            ],
        ) {
            return Some((n - 2.0) * 180.0);
        }
        if s.contains("each interior angle") || s.contains("one interior angle") {
            if s.contains("regular") || n != 3.0 {
                return Some((n - 2.0) * 180.0 / n);
            }
        }
        if s.contains("exterior angle") && (s.contains("regular") || s.contains("each")) {
            return Some(360.0 / n);
        }
    }

    // Distance / midpoint between two coordinate points "(0, 0) and (3, 4)".
    if (s.contains("distance between") || s.contains("midpoint")) && ns.len() == 4 {
        let (x1, y1, x2, y2) = (ns[0], ns[1], ns[2], ns[3]);
        if s.contains("midpoint") {
            if has(q, &["x coordinate", "x-coordinate"]) {
                return Some((x1 + x2) / 2.0);
            }
            if has(q, &["y coordinate", "y-coordinate"]) {
                return Some((y1 + y2) / 2.0);
            }
            return None;
        }
        return Some(((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt());
    }
    if s.contains("slope") && ns.len() == 4 {
        let (x1, y1, x2, y2) = (ns[0], ns[1], ns[2], ns[3]);
        if x2 != x1 {
            return Some((y2 - y1) / (x2 - x1));
        }
        return None;
    }

    let wants_area = has_word(q, &["area"])
        || (s.contains("area") && !has_word(q, &["perimeter", "circumference", "volume"]));
    let wants_perimeter = has_word(s, &["perimeter"]);
    let wants_volume = has_word(s, &["volume"]);
    let wants_surface = s.contains("surface area");
    let in_terms_of_pi = s.contains("in terms of pi");
    let pi_factor = if in_terms_of_pi { 1.0 } else { PI };

    // Circle.
    if s.contains("circle") || s.contains("circumference") {
        let radius = num_after(s, "radius of")
            .or_else(|| num_after(s, "radius is"))
            .or_else(|| num_after(s, "radius"))
            .or_else(|| {
                num_after(s, "diameter of")
                    .or_else(|| num_after(s, "diameter is"))
                    .or_else(|| num_after(s, "diameter"))
                    .map(|d| d / 2.0)
            });
        if let Some(r) = radius {
            if r < 0.0 {
                return None;
            }
            if s.contains("circumference") {
                return Some(2.0 * pi_factor * r);
            }
            if wants_area {
                return Some(pi_factor * r * r);
            }
            if has(q, &["diameter"]) {
                return Some(2.0 * r);
            }
            if has(q, &["radius"]) {
                return Some(r);
            }
        }
        return None;
    }

    // Sphere / cone / cylinder (before generic shapes: they mention radius).
    if s.contains("sphere") {
        let r = num_after(s, "radius")?;
        if wants_volume {
            return Some(4.0 / 3.0 * pi_factor * r.powi(3));
        }
        if wants_surface || wants_area {
            return Some(4.0 * pi_factor * r * r);
        }
        return None;
    }
    if s.contains("cylinder") {
        let r = num_after(s, "radius")?;
        let h = num_after(s, "height")?;
        if wants_volume {
            return Some(pi_factor * r * r * h);
        }
        if s.contains("lateral") {
            return Some(2.0 * pi_factor * r * h);
        }
        if wants_surface || wants_area {
            return Some(2.0 * pi_factor * r * h + 2.0 * pi_factor * r * r);
        }
        return None;
    }
    if s.contains("cone") {
        let r = num_after(s, "radius")?;
        let h = num_after(s, "height")?;
        if wants_volume {
            return Some(pi_factor * r * r * h / 3.0);
        }
        return None;
    }

    // Cube.
    if s.contains("cube") && !s.contains("cube root") {
        let side = num_after(s, "side").or_else(|| ns.first().copied())?;
        if wants_volume {
            return Some(side.powi(3));
        }
        if wants_surface || wants_area {
            return Some(6.0 * side * side);
        }
        return None;
    }

    // Rectangular prism / box.
    if has(s, &["rectangular prism", "box", "cuboid"]) && (wants_volume || wants_surface) {
        let l = num_after(s, "length");
        let w = num_after(s, "width");
        let h = num_after(s, "height");
        let (l, w, h) = match (l, w, h) {
            (Some(l), Some(w), Some(h)) => (l, w, h),
            _ if ns.len() == 3 => (ns[0], ns[1], ns[2]),
            _ => return None,
        };
        if wants_volume {
            return Some(l * w * h);
        }
        return Some(2.0 * (l * w + l * h + w * h));
    }

    // Right triangle / hypotenuse.
    if s.contains("hypotenuse")
        || (s.contains("right triangle") && has(q, &["side", "leg", "hypotenuse"]))
    {
        // Legs given, hypotenuse asked.
        let leg_a = num_after(s, "legs of")
            .or_else(|| num_after(s, "leg of"))
            .or_else(|| ns.first().copied());
        if has(q, &["hypotenuse"]) && ns.len() >= 2 {
            let (a, b) = (ns[0], ns[1]);
            return Some((a * a + b * b).sqrt());
        }
        // Hypotenuse + one leg given, other leg asked.
        if let Some(hyp) = num_after(s, "hypotenuse of").or_else(|| num_after(s, "hypotenuse is")) {
            if let Some(leg) = leg_a.filter(|v| (*v - hyp).abs() > 1e-12) {
                if hyp > leg {
                    return Some((hyp * hyp - leg * leg).sqrt());
                }
            }
        }
        return None;
    }

    // Triangle.
    if s.contains("triangle") {
        if wants_area {
            let base = num_after(s, "base of")
                .or_else(|| num_after(s, "base is"))
                .or_else(|| num_after(s, "base"));
            let height = num_after(s, "height of")
                .or_else(|| num_after(s, "height is"))
                .or_else(|| num_after(s, "height"));
            if let (Some(b), Some(h)) = (base, height) {
                return Some(0.5 * b * h);
            }
            if s.contains("equilateral") && ns.len() == 1 {
                return Some((3.0f64.sqrt() / 4.0) * ns[0] * ns[0]);
            }
            return None;
        }
        if wants_perimeter {
            if s.contains("equilateral") && ns.len() == 1 {
                return Some(3.0 * ns[0]);
            }
            if ns.len() == 3 {
                return Some(ns.iter().sum());
            }
            return None;
        }
        // Third angle: "angles of a triangle are 50 and 60, third angle".
        if s.contains("angle") && ns.len() == 2 {
            let v = 180.0 - ns[0] - ns[1];
            if v > 0.0 {
                return Some(v);
            }
        }
        return None;
    }

    // Trapezoid.
    if s.contains("trapezoid") || s.contains("trapezium") {
        if wants_area && ns.len() >= 3 {
            // bases are the two numbers near "bases", height near "height";
            // fall back to order (base, base, height).
            let h = num_after(s, "height").unwrap_or(ns[2]);
            let bases: Vec<f64> = ns
                .iter()
                .copied()
                .filter(|v| (*v - h).abs() > 1e-12)
                .collect();
            if bases.len() >= 2 {
                return Some(0.5 * (bases[0] + bases[1]) * h);
            }
        }
        return None;
    }

    // Parallelogram.
    if s.contains("parallelogram") {
        if wants_area {
            let b = num_after(s, "base")?;
            let h = num_after(s, "height")?;
            return Some(b * h);
        }
        if wants_perimeter && ns.len() == 2 {
            return Some(2.0 * (ns[0] + ns[1]));
        }
        return None;
    }

    // Square (shape, not "square root"/"squared").
    if has_word(s, &["square"]) && !s.contains("square root") {
        let side = num_after(s, "side of")
            .or_else(|| num_after(s, "side is"))
            .or_else(|| num_after(s, "side"))
            .or_else(|| ns.first().copied())?;
        if wants_area {
            return Some(side * side);
        }
        if wants_perimeter {
            return Some(4.0 * side);
        }
        if s.contains("diagonal") {
            return Some(side * 2.0f64.sqrt());
        }
        return None;
    }

    // Rectangle.
    if s.contains("rectangle") || s.contains("rectangular") {
        let l = num_after(s, "length of")
            .or_else(|| num_after(s, "length is"))
            .or_else(|| num_after(s, "length"));
        let w = num_after(s, "width of")
            .or_else(|| num_after(s, "width is"))
            .or_else(|| num_after(s, "width"));
        let (l, w) = match (l, w) {
            (Some(l), Some(w)) => (l, w),
            _ if ns.len() == 2 => (ns[0], ns[1]),
            _ => return None,
        };
        if s.contains("diagonal") {
            return Some((l * l + w * w).sqrt());
        }
        if wants_area {
            return Some(l * w);
        }
        if wants_perimeter {
            return Some(2.0 * (l + w));
        }
        return None;
    }

    None
}

// ---------------------------------------------------------------------------
// Unit conversion
// ---------------------------------------------------------------------------

/// (dimension, factor to base unit) for a unit word, if recognised.
fn unit_info(word: &str) -> Option<(&'static str, f64)> {
    Some(match word {
        // length, base metre
        "millimeter" | "millimeters" | "millimetre" | "millimetres" | "mm" => ("length", 0.001),
        "centimeter" | "centimeters" | "centimetre" | "centimetres" | "cm" => ("length", 0.01),
        "meter" | "meters" | "metre" | "metres" => ("length", 1.0),
        "kilometer" | "kilometers" | "kilometre" | "kilometres" | "km" => ("length", 1000.0),
        "inch" | "inches" => ("length", 0.0254),
        "foot" | "feet" | "ft" => ("length", 0.3048),
        "yard" | "yards" | "yd" => ("length", 0.9144),
        "mile" | "miles" | "mi" => ("length", 1609.344),
        // mass, base gram
        "milligram" | "milligrams" | "mg" => ("mass", 0.001),
        "gram" | "grams" | "g" => ("mass", 1.0),
        "kilogram" | "kilograms" | "kg" => ("mass", 1000.0),
        "ounce" | "ounces" | "oz" => ("mass", 28.349523125),
        "pound" | "pounds" | "lb" | "lbs" => ("mass", 453.59237),
        "tonne" | "tonnes" => ("mass", 1_000_000.0),
        // volume, base litre
        "milliliter" | "milliliters" | "millilitre" | "millilitres" | "ml" => ("volume", 0.001),
        "liter" | "liters" | "litre" | "litres" => ("volume", 1.0),
        "gallon" | "gallons" | "gal" => ("volume", 3.785411784),
        "quart" | "quarts" => ("volume", 0.946352946),
        "pint" | "pints" => ("volume", 0.473176473),
        "cup" | "cups" => ("volume", 0.2365882365),
        // time, base second
        "second" | "seconds" | "sec" | "secs" => ("time", 1.0),
        "minute" | "minutes" | "min" | "mins" => ("time", 60.0),
        "hour" | "hours" | "hr" | "hrs" => ("time", 3600.0),
        "day" | "days" => ("time", 86400.0),
        "week" | "weeks" => ("time", 604800.0),
        "year" | "years" => ("time", 31_536_000.0),
        // money, base cent
        "cent" | "cents" | "penny" | "pennies" => ("money", 1.0),
        "dollar" | "dollars" => ("money", 100.0),
        // count
        "dozen" => ("count", 12.0),
        _ => return None,
    })
}

fn unit_conversion(s: &str) -> Option<f64> {
    let ns = numbers(s);

    // Temperature (affine, handled separately).
    if has_word(s, &["celsius", "fahrenheit", "kelvin"]) {
        if ns.len() != 1 {
            return None;
        }
        let v = ns[0].v;
        let toks = word_tokens(s);
        let units: Vec<&str> = toks
            .iter()
            .map(|(w, _, _)| w.as_str())
            .filter(|w| matches!(*w, "celsius" | "fahrenheit" | "kelvin"))
            .collect();
        if units.len() < 2 {
            return None;
        }
        // Source unit is the one right after the number; target is the other.
        let src = toks
            .iter()
            .filter(|(_, st, _)| *st >= ns[0].end)
            .map(|(w, _, _)| w.as_str())
            .find(|w| matches!(*w, "celsius" | "fahrenheit" | "kelvin"))?;
        let dst = units.iter().copied().find(|u| *u != src)?;
        let celsius = match src {
            "celsius" => v,
            "fahrenheit" => (v - 32.0) * 5.0 / 9.0,
            "kelvin" => v - 273.15,
            _ => return None,
        };
        return Some(match dst {
            "celsius" => celsius,
            "fahrenheit" => celsius * 9.0 / 5.0 + 32.0,
            "kelvin" => celsius + 273.15,
            _ => return None,
        });
    }

    if ns.len() != 1 {
        return None;
    }
    let n = ns[0];
    let toks = word_tokens(s);
    // Unit occurrences (word, start).
    let occ: Vec<(&str, usize, &'static str, f64)> = toks
        .iter()
        .filter_map(|(w, st, _)| unit_info(w).map(|(dim, f)| (w.as_str(), *st, dim, f)))
        .collect();
    if occ.is_empty() {
        return None;
    }
    // Source: first unit word right after the number ("5 kilometers ...").
    let src = occ
        .iter()
        .find(|(_, st, _, _)| *st >= n.end && *st - n.end <= 2)?;
    // "how many eggs in 3 dozen?" — target is a plain count.
    if src.2 == "count" {
        if has(s, &["how many"]) {
            return Some(n.v * src.3);
        }
        return None;
    }
    // Target: another unit of the same dimension elsewhere in the text.
    let dst = occ
        .iter()
        .find(|(w, st, dim, _)| *dim == src.2 && !(*st == src.1 && *w == src.0))?;
    if dst.1 == src.1 {
        return None;
    }
    // Require conversion phrasing so e.g. "a 5 km run in 2 hours" (two
    // numbers anyway) or incidental unit mentions do not fire.
    if !has(
        s,
        &[
            "convert",
            "how many",
            "how much",
            " in ",
            " to ",
            " into ",
            "equal",
            "equals",
            "equivalent",
            "expressed",
        ],
    ) {
        return None;
    }
    Some(n.v * src.3 / dst.3)
}

// ---------------------------------------------------------------------------
// Remainder / divisibility / gcd / lcm
// ---------------------------------------------------------------------------

fn remainder_divisibility(s: &str) -> Option<f64> {
    let ns = vals(s);

    if has(
        s,
        &[
            "greatest common divisor",
            "greatest common factor",
            "gcd",
            "gcf",
        ],
    ) {
        let ints: Vec<i64> = ns
            .iter()
            .filter(|v| is_int(**v) && **v > 0.0)
            .map(|v| *v as i64)
            .collect();
        if ints.len() >= 2 {
            return Some(ints.iter().fold(0i64, |acc, v| gcd(acc, *v)) as f64);
        }
        return None;
    }
    if has(
        s,
        &["least common multiple", "lowest common multiple", "lcm"],
    ) {
        let ints: Vec<i64> = ns
            .iter()
            .filter(|v| is_int(**v) && **v > 0.0)
            .map(|v| *v as i64)
            .collect();
        if ints.len() >= 2 {
            let mut acc: i64 = 1;
            for v in ints {
                acc = acc / gcd(acc, v) * v;
                if acc.abs() > 10_000_000_000 {
                    return None;
                }
            }
            return Some(acc as f64);
        }
        return None;
    }
    // "smallest number divisible by both 4 and 6" -> lcm.
    if has(
        s,
        &[
            "smallest number divisible",
            "smallest positive number divisible",
        ],
    ) && ns.len() >= 2
    {
        let ints: Vec<i64> = ns
            .iter()
            .filter(|v| is_int(**v) && **v > 0.0)
            .map(|v| *v as i64)
            .collect();
        if ints.len() >= 2 {
            let mut acc: i64 = 1;
            for v in ints {
                acc = acc / gcd(acc, v) * v;
            }
            return Some(acc as f64);
        }
        return None;
    }

    // "remainder when 100 is divided by 7", "100 mod 7".
    if has_word(s, &["mod", "modulo"])
        || (s.contains("remainder")
            && has(
                s,
                &[
                    "divided by",
                    "remainder when",
                    "remainder after",
                    "dividing",
                ],
            ))
    {
        if ns.len() >= 2 {
            let (a, b) = (ns[0], ns[1]);
            if b != 0.0 {
                // Euclidean remainder for possibly-negative a.
                let r = a - b * (a / b).floor();
                return Some(r);
            }
        }
        return None;
    }

    // "how many numbers between 1 and 50 are divisible by 7?"
    if s.contains("divisible by") && s.contains("how many") && ns.len() >= 3 {
        let d = num_after(s, "divisible by")?;
        let others: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| (*v - d).abs() > 1e-12)
            .collect();
        if others.len() >= 2 && d > 0.0 {
            let (lo, hi) = if others[0] <= others[1] {
                (others[0], others[1])
            } else {
                (others[1], others[0])
            };
            // Inclusive bounds unless "between" with strict reading is
            // stated via "strictly between".
            let strict = s.contains("strictly between");
            let lo = if strict { lo + 1.0 } else { lo };
            let hi = if strict { hi - 1.0 } else { hi };
            if hi < lo {
                return Some(0.0);
            }
            let count = (hi / d).floor() - ((lo - 1.0) / d).floor();
            return Some(count);
        }
        return None;
    }

    // "how many prime numbers between 1 and 20?"
    if s.contains("prime") && s.contains("how many") && ns.len() >= 2 {
        let (lo, hi) = if ns[0] <= ns[1] {
            (ns[0], ns[1])
        } else {
            (ns[1], ns[0])
        };
        if is_int(lo) && is_int(hi) && hi >= 2.0 && hi <= 1_000_000.0 {
            let is_prime = |mut n: i64| -> bool {
                if n < 2 {
                    return false;
                }
                let mut p = 2i64;
                while p * p <= n {
                    if n % p == 0 {
                        return false;
                    }
                    p += 1;
                }
                let _ = &mut n;
                true
            };
            let mut count = 0.0;
            let mut k = lo.max(2.0) as i64;
            while k <= hi as i64 {
                if is_prime(k) {
                    count += 1.0;
                }
                k += 1;
            }
            return Some(count);
        }
        return None;
    }

    // "how many factors/divisors does 36 have?"
    if has(
        s,
        &[
            "how many factors",
            "how many divisors",
            "number of factors",
            "number of divisors",
        ],
    ) && ns.len() == 1
        && is_int(ns[0])
        && ns[0] > 0.0
    {
        let n = ns[0] as i64;
        let mut count = 0.0;
        let mut d = 1i64;
        while d * d <= n {
            if n % d == 0 {
                count += if d * d == n { 1.0 } else { 2.0 };
            }
            d += 1;
        }
        return Some(count);
    }

    // Digit sum.
    if has(s, &["sum of the digits", "sum of digits", "digits sum"]) && ns.len() == 1 {
        let mut n = ns[0].abs() as i64;
        if !is_int(ns[0]) {
            return None;
        }
        let mut sum = 0.0;
        if n == 0 {
            return Some(0.0);
        }
        while n > 0 {
            sum += (n % 10) as f64;
            n /= 10;
        }
        return Some(sum);
    }

    // Next / largest multiple.
    if s.contains("multiple of") && ns.len() >= 2 {
        let m = num_after(s, "multiple of")?;
        let bound = ns.iter().copied().find(|v| (*v - m).abs() > 1e-12)?;
        if m <= 0.0 {
            return None;
        }
        if has(s, &["next multiple", "smallest multiple", "first multiple"]) && s.contains("after")
        {
            return Some(((bound / m).floor() + 1.0) * m);
        }
        if has(s, &["largest multiple", "greatest multiple"])
            && has(s, &["less than", "below", "under"])
        {
            let mut v = (bound / m).ceil() * m;
            if v >= bound {
                v -= m;
            }
            return Some(v);
        }
        if has(s, &["largest multiple", "greatest multiple"])
            && has(s, &["at most", "no more than", "up to"])
        {
            return Some((bound / m).floor() * m);
        }
    }

    // Packing: "50 items packed in boxes of 6, how many full boxes /
    // how many left over?"
    if has(
        s,
        &[
            "boxes of",
            "groups of",
            "packs of",
            "rows of",
            "bags of",
            "crates of",
        ],
    ) {
        let per = num_after(s, "boxes of")
            .or_else(|| num_after(s, "groups of"))
            .or_else(|| num_after(s, "packs of"))
            .or_else(|| num_after(s, "rows of"))
            .or_else(|| num_after(s, "bags of"))
            .or_else(|| num_after(s, "crates of"))?;
        let total = ns.iter().copied().find(|v| (*v - per).abs() > 1e-12)?;
        if per > 0.0 && total >= 0.0 {
            let q = question_part(s);
            if has(q, &["left", "remain", "leftover", "left over"]) {
                return Some(total - (total / per).floor() * per);
            }
            if has(
                q,
                &[
                    "full",
                    "how many boxes",
                    "how many groups",
                    "how many packs",
                    "how many rows",
                    "how many bags",
                    "how many crates",
                    "needed",
                    "need",
                ],
            ) {
                // "needed" rounds up; "full" rounds down.
                if has(q, &["needed", "need", "required"]) && !q.contains("full") {
                    return Some((total / per).ceil());
                }
                return Some((total / per).floor());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Mixtures
// ---------------------------------------------------------------------------

fn mixture(s: &str) -> Option<f64> {
    let ns = vals(s);
    let is_mixture = has(
        s,
        &[
            "mixture",
            "mix",
            "solution",
            "concentration",
            "alloy",
            "blend",
        ],
    );
    if !is_mixture {
        return None;
    }

    // Dilution with water: "add water to 10 liters of 40% solution to get
    // a 25% solution, how much water?"
    if s.contains("water") && has(s, &["add", "added", "dilute"]) && ns.len() >= 3 {
        // Numbers: volume, initial %, target % (in some order; percents
        // are the ones followed by % / percent).
        let percents = percent_values(s);
        if percents.len() >= 2 {
            let vol = ns.iter().copied().find(|v| !percents.contains(v))?;
            let (initial, target) = (percents[0], percents[1]);
            if target > 0.0 && initial > target {
                return Some(vol * (initial / target - 1.0));
            }
        }
        return None;
    }

    // Unknown amount to add: "how many liters of 10% solution must be
    // added to 20 liters of 50% solution to get 30%?"
    if has(
        s,
        &["added to", "add to", "must be added", "should be added"],
    ) && has(s, &["how many", "how much"])
        && percent_values(s).len() >= 3
    {
        let percents = percent_values(s);
        let vols: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| !percents.contains(v))
            .collect();
        if vols.len() == 1 && percents.len() == 3 {
            let vol = vols[0];
            // Identify target as the percent after "get/make/result".
            let target = num_after(s, "get a")
                .or_else(|| num_after(s, "get"))
                .or_else(|| num_after(s, "make a"))
                .or_else(|| num_after(s, "make"))
                .or_else(|| num_after(s, "resulting"))
                .filter(|v| percents.contains(v))
                .unwrap_or(percents[2]);
            let others: Vec<f64> = percents
                .iter()
                .copied()
                .filter(|v| (*v - target).abs() > 1e-12)
                .collect();
            if others.len() == 2 {
                // Existing solution is the percent adjacent to the volume;
                // the added one is the other.  In the canonical phrasing
                // the added percent comes first, existing second.
                let (added_p, existing_p) = if (percents[0] - target).abs() > 1e-12
                    && (percents[1] - target).abs() > 1e-12
                {
                    (percents[0], percents[1])
                } else {
                    (others[0], others[1])
                };
                let denom = target - added_p;
                if denom.abs() > 1e-12 {
                    let x = vol * (existing_p - target) / denom;
                    if x > 0.0 {
                        return Some(x);
                    }
                }
            }
        }
        return None;
    }

    // Straight blend concentration: "mix 10 liters of 20% with 30 liters
    // of 40%, what is the concentration?"  Numbers come in (vol, %) pairs.
    if s.contains('%') || s.contains("percent") {
        let percents = percent_values(s);
        let vols: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| !percents.contains(v))
            .collect();
        if percents.len() >= 2 && vols.len() == percents.len() {
            // Pair by textual order: interleave check via positions.
            let nums = numbers(s);
            let mut pairs: Vec<(f64, f64)> = Vec::new();
            let mut pending_vol: Option<f64> = None;
            for n in &nums {
                if is_percent_number(s, n) {
                    if let Some(v) = pending_vol.take() {
                        pairs.push((v, n.v));
                    }
                } else {
                    pending_vol = Some(n.v);
                }
            }
            if pairs.len() == percents.len() && pairs.len() >= 2 {
                let total_vol: f64 = pairs.iter().map(|(v, _)| v).sum();
                if total_vol > 0.0 {
                    let solute: f64 = pairs.iter().map(|(v, p)| v * p).sum();
                    return Some(solute / total_vol);
                }
            }
        }
        return None;
    }

    // Priced blend: "mix 5 kg at $4 per kg with 5 kg at $6 per kg,
    // price per kg?"  Numbers in (qty, price) pairs.
    if has(
        s,
        &["per kg", "per pound", "per liter", "per litre", "per gram"],
    ) && ns.len() == 4
    {
        let (q1, p1, q2, p2) = (ns[0], ns[1], ns[2], ns[3]);
        if q1 + q2 > 0.0 {
            return Some((q1 * p1 + q2 * p2) / (q1 + q2));
        }
    }
    None
}

/// Values of numbers written as percents ("20%", "20 percent").
fn percent_values(s: &str) -> Vec<f64> {
    numbers(s)
        .into_iter()
        .filter(|n| is_percent_number(s, n))
        .map(|n| n.v)
        .collect()
}

fn is_percent_number(s: &str, n: &FoundNum) -> bool {
    let rest = s[n.end..].trim_start();
    rest.starts_with('%') || rest.starts_with("percent") || rest.starts_with("per cent")
}

// ---------------------------------------------------------------------------
// Interest
// ---------------------------------------------------------------------------

fn interest(s: &str) -> Option<f64> {
    if !has(s, &["interest", "compounded", "compound"]) {
        return None;
    }
    let ns = numbers(s);
    if ns.len() < 3 {
        return None;
    }
    // Rate: the percent number.  Time: number before years/months.
    let rate = percent_values(s).first().copied()?;
    let (time_years, time_val) = if let Some(t) =
        num_before_word(s, "years").or_else(|| num_before_word(s, "year"))
    {
        (t, t)
    } else if let Some(t) = num_before_word(s, "months").or_else(|| num_before_word(s, "month")) {
        (t / 12.0, t)
    } else {
        return None;
    };
    // Principal: remaining number (prefer one near $ / principal / invest).
    let principal = ns
        .iter()
        .map(|n| n.v)
        .find(|v| (*v - rate).abs() > 1e-12 && (*v - time_val).abs() > 1e-12)
        .or_else(|| num_after(s, "$"))?;
    if principal <= 0.0 || rate < 0.0 || time_years < 0.0 {
        return None;
    }
    let q = question_part(s);
    let wants_total = has(
        q,
        &[
            "total",
            "amount",
            "balance",
            "worth",
            "value",
            "have after",
            "owe",
            "repay",
            "pay back",
            "accumulated",
        ],
    ) && !has(
        q,
        &["interest earned", "interest will", "how much interest"],
    );
    let wants_interest = has(q, &["interest"]) || !wants_total;

    let compound = s.contains("compound");
    let simple = s.contains("simple");
    if compound {
        let periods_per_year = if s.contains("monthly") {
            12.0
        } else if s.contains("quarterly") {
            4.0
        } else if s.contains("semiannually")
            || s.contains("semi annually")
            || s.contains("half yearly")
        {
            2.0
        } else if s.contains("daily") {
            365.0
        } else {
            1.0
        };
        let amount =
            principal * (1.0 + rate / 100.0 / periods_per_year).powf(periods_per_year * time_years);
        return Some(if wants_total && !wants_interest {
            amount
        } else if wants_interest && !wants_total {
            amount - principal
        } else if wants_total {
            amount
        } else {
            amount - principal
        });
    }
    if simple || wants_interest {
        let earned = principal * rate / 100.0 * time_years;
        return Some(if wants_total && !has(q, &["interest"]) {
            principal + earned
        } else {
            earned
        });
    }
    // Unspecified kind, asking for a final amount that "grows": compound
    // annually is the usual reading; otherwise stay silent.
    if has(s, &["grows", "growth", "appreciates"]) {
        let amount = principal * (1.0 + rate / 100.0).powf(time_years);
        return Some(amount);
    }
    None
}

// ---------------------------------------------------------------------------
// Age problems
// ---------------------------------------------------------------------------

const OLDER_WORDS: &[&str] = &[
    "father",
    "mother",
    "parent",
    "grandfather",
    "grandmother",
    "grandpa",
    "grandma",
    "older",
    "man",
    "woman",
    "uncle",
    "aunt",
];
const YOUNGER_WORDS: &[&str] = &[
    "son", "daughter", "child", "younger", "boy", "girl", "kid", "baby", "brother", "sister",
];

/// Which side (older / younger) the question asks about, if determinable
/// from role words or from the name used as subject of the relation.
fn asked_side(s: &str) -> Option<bool> {
    // Returns Some(true) = older person, Some(false) = younger person.
    let q = question_part(s);
    // Name matching: "maria is twice as old as leo ... how old is maria?"
    if let Some(rel) = s.find("as old as") {
        let before = &s[..rel];
        // Subject: word right before "is" preceding the relation, or the
        // first word of the sentence.
        let subject = before.split_whitespace().rev().find(|w| {
            !matches!(
                *w,
                "is" | "was" | "will" | "be" | "twice" | "times" | "as" | "old"
            ) && w.chars().all(|c| c.is_alphabetic())
        });
        let object = s[rel + "as old as".len()..]
            .split_whitespace()
            .find(|w| w.chars().all(|c| c.is_alphabetic()));
        if let (Some(subj), Some(obj)) = (subject, object) {
            if subj != obj {
                if has_word(q, &[subj]) {
                    return Some(true);
                }
                if has_word(q, &[obj]) {
                    return Some(false);
                }
            }
        }
    }
    if let Some(rel) = s.find("older than") {
        let subject = s[..rel].split_whitespace().rev().find(|w| {
            w.chars().all(|c| c.is_alphabetic())
                && !matches!(*w, "is" | "was" | "years" | "year" | "older" | "than")
                && word_value(w).is_none()
        });
        let object = s[rel + "older than".len()..].split_whitespace().find(|w| {
            w.chars().all(|c| c.is_alphabetic())
                && !matches!(*w, "his" | "her" | "their" | "the" | "a" | "an")
        });
        if let (Some(subj), Some(obj)) = (subject, object) {
            if subj != obj {
                if has_word(q, &[subj]) {
                    return Some(true);
                }
                if has_word(q, &[obj]) {
                    return Some(false);
                }
            }
        }
    }
    if has_word(q, OLDER_WORDS) {
        return Some(true);
    }
    if has_word(q, YOUNGER_WORDS) {
        return Some(false);
    }
    None
}

fn age_multiplier(s: &str) -> Option<f64> {
    if s.contains("twice as old") || s.contains("double") && s.contains("old") {
        return Some(2.0);
    }
    if s.contains("three times as old") || s.contains("thrice as old") {
        return Some(3.0);
    }
    if let Some(m) = num_before(s, "times as old") {
        return Some(m);
    }
    if let Some(m) = num_before(s, "times older") {
        return Some(m);
    }
    None
}

fn age_problem(s: &str) -> Option<f64> {
    if !has(s, &["old", "age", "ages", "years old"]) {
        return None;
    }
    let ns = vals(s);
    let mult = age_multiplier(s);

    // Future/past with a known current older age:
    // "in 5 years a father will be twice as old as his son. the father is
    // 40 now. how old is the son now?" (and the "years ago" mirror).
    if let Some(m) = mult {
        let shift = num_before_word(s, "years").filter(|v| {
            // The shift is the years-count tied to in/ago, not an age.
            s.contains(&format!("in {} years", fmt_num(*v)))
                || s.contains(&format!("{} years ago", fmt_num(*v)))
                || s.contains(&format!("after {} years", fmt_num(*v)))
        });
        if let Some(t) = shift {
            let others: Vec<f64> = ns
                .iter()
                .copied()
                .filter(|v| (*v - t).abs() > 1e-12 && (*v - m).abs() > 1e-12)
                .collect();
            if others.len() == 1 && m > 1.0 {
                let older_now = others[0];
                let younger_now = if s.contains("years ago") {
                    (older_now - t) / m + t
                } else {
                    (older_now + t) / m - t
                };
                if younger_now >= 0.0 {
                    return match asked_side(s) {
                        Some(true) => Some(older_now),
                        _ => Some(younger_now),
                    };
                }
                return None;
            }
        }
    }

    // Multiplier + sum of ages.
    if let Some(m) = mult {
        if has(s, &["sum", "together", "combined", "total"]) && m > 0.0 {
            let sums: Vec<f64> = ns
                .iter()
                .copied()
                .filter(|v| (*v - m).abs() > 1e-12)
                .collect();
            if sums.len() == 1 {
                let younger = sums[0] / (m + 1.0);
                let older = m * younger;
                return match asked_side(s) {
                    Some(true) => Some(older),
                    Some(false) => Some(younger),
                    None => None,
                };
            }
        }
        // Multiplier + difference of ages.
        if has(s, &["difference", "older than"]) && m > 1.0 {
            let diffs: Vec<f64> = ns
                .iter()
                .copied()
                .filter(|v| (*v - m).abs() > 1e-12)
                .collect();
            if diffs.len() == 1 {
                let younger = diffs[0] / (m - 1.0);
                let older = m * younger;
                return match asked_side(s) {
                    Some(true) => Some(older),
                    Some(false) => Some(younger),
                    None => None,
                };
            }
        }
        // Direct: "twice as old as a 12 year old" / "3 times as old as
        // his 9-year-old son, how old is he?"
        let others: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| (*v - m).abs() > 1e-12)
            .collect();
        if others.len() == 1 && !has(s, &["sum", "together", "difference"]) {
            return Some(m * others[0]);
        }
    }

    // "A is 5 years older than B; their ages sum to 45."
    let gap = num_before(s, "years older than")
        .or_else(|| num_before(s, "year older than"))
        .or_else(|| num_before(s, "years younger than"));
    if let Some(d) = gap {
        if has(s, &["sum", "together", "combined", "total"]) {
            let sums: Vec<f64> = ns
                .iter()
                .copied()
                .filter(|v| (*v - d).abs() > 1e-12)
                .collect();
            if sums.len() == 1 {
                let older = (sums[0] + d) / 2.0;
                let younger = (sums[0] - d) / 2.0;
                if younger < 0.0 {
                    return None;
                }
                // "years younger than" flips which named side is older;
                // role words in the question still decide.
                return match asked_side(s) {
                    Some(true) => Some(older),
                    Some(false) => Some(younger),
                    None => None,
                };
            }
        }
        // One age known: "sara is 14, her brother is 5 years older, how
        // old is her brother?" / younger mirror.
        let others: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| (*v - d).abs() > 1e-12)
            .collect();
        if others.len() == 1 {
            if s.contains("older than") {
                return Some(others[0] + d);
            }
            if s.contains("younger than") {
                return Some(others[0] - d);
            }
        }
    }

    // Sum of ages with one known: "their ages sum to 50, one is 20..."
    if has(s, &["ages sum", "sum of their ages", "together"]) && ns.len() == 2 {
        let (a, b) = if ns[0] >= ns[1] {
            (ns[0], ns[1])
        } else {
            (ns[1], ns[0])
        };
        return Some(a - b);
    }

    // Simple shift: "mia is 14. how old will she be in 6 years?" /
    // "how old was she 6 years ago?"
    if ns.len() == 2 {
        let (age, shift) = (ns[0], ns[1]);
        if has(s, &["in ", "after "]) && s.contains("years") && has(s, &["will", "be in"]) {
            // Ensure the second number is the shift (tied to "years").
            if num_before_word_last(s, "years") == Some(shift) {
                return Some(age + shift);
            }
        }
        if s.contains("years ago") && num_before_word_last(s, "years") == Some(shift) {
            return Some(age - shift);
        }
    }
    None
}

fn fmt_num(v: f64) -> String {
    if is_int(v) {
        format!("{}", v as i64)
    } else {
        format!("{}", v)
    }
}

// ---------------------------------------------------------------------------
// Consecutive integers
// ---------------------------------------------------------------------------

fn consecutive_integers(s: &str) -> Option<f64> {
    if !s.contains("consecutive") {
        return None;
    }
    let ns = vals(s);
    let step = if has_word(s, &["even", "odd"]) {
        2.0
    } else {
        1.0
    };
    // Count: number right before "consecutive".
    let count = num_before(s, "consecutive")?;
    if !is_int(count) || count < 2.0 || count > 1000.0 {
        return None;
    }
    let others: Vec<f64> = ns
        .iter()
        .copied()
        .filter(|v| (*v - count).abs() > 1e-12)
        .collect();
    let q = question_part(s);

    // Product of two consecutive (even/odd) integers.
    if s.contains("product") && count == 2.0 && others.len() == 1 {
        let p = others[0];
        // n (n + step) = p
        let disc = step * step + 4.0 * p;
        if disc < 0.0 {
            return None;
        }
        let n = (-step + disc.sqrt()) / 2.0;
        if !is_int(n) {
            return None;
        }
        if has(q, &["larger", "greater", "bigger"]) {
            return Some(n + step);
        }
        if has(q, &["smaller", "lesser", "smallest"]) {
            return Some(n);
        }
        return None;
    }

    // Smallest given, sum asked: "the smallest of 4 consecutive integers
    // is 7, what is their sum?"
    if has(s, &["smallest", "first"]) && has(q, &["sum", "total"]) && others.len() == 1 {
        let first = others[0];
        return Some(count * first + step * count * (count - 1.0) / 2.0);
    }

    // Sum given.
    if has(s, &["sum", "add up to", "total"]) && others.len() == 1 {
        let sum = others[0];
        let first = (sum - step * count * (count - 1.0) / 2.0) / count;
        if !is_int(first) {
            return None;
        }
        if step == 2.0 {
            let want_even = has_word(s, &["even"]);
            let is_even = (first as i64).rem_euclid(2) == 0;
            if want_even != is_even {
                return None;
            }
        }
        if has(
            q,
            &["largest", "larger", "greater", "biggest", "bigger", "last"],
        ) {
            return Some(first + step * (count - 1.0));
        }
        if has(q, &["middle"]) {
            if (count as i64) % 2 == 1 {
                return Some(first + step * (count - 1.0) / 2.0);
            }
            return None;
        }
        if has(q, &["smallest", "smaller", "lesser", "first", "least"]) {
            return Some(first);
        }
        // "what are the integers?" has no single numeric answer.
        return None;
    }
    None
}

// ---------------------------------------------------------------------------
// Sum-difference systems
// ---------------------------------------------------------------------------

fn sum_difference(s: &str) -> Option<f64> {
    let ns = vals(s);
    let q = question_part(s);
    let wants_larger = has(q, &["larger", "greater", "bigger", "more"]);
    let wants_smaller = has(q, &["smaller", "lesser", "fewer", "less", "smallest"]);

    // "two numbers sum to 50 and their difference is 10, find the larger"
    if has(s, &["sum", "add up to", "total is", "together"]) && s.contains("difference") {
        if ns.len() == 2 {
            let (sum, diff) = if ns[0] >= ns[1] {
                (ns[0], ns[1])
            } else {
                (ns[1], ns[0])
            };
            // Which is which: the difference is the number tied to the
            // word "difference" when identifiable.
            let (sum, diff) = match num_after(s, "difference is")
                .or_else(|| num_after(s, "difference of"))
                .or_else(|| num_before(s, "difference"))
            {
                Some(d) if (d - sum).abs() > 1e-12 || (d - diff).abs() < 1e-12 => {
                    let other = if (ns[0] - d).abs() < 1e-12 {
                        ns[1]
                    } else {
                        ns[0]
                    };
                    (other, d)
                }
                _ => (sum, diff),
            };
            if sum < diff {
                return None;
            }
            if wants_larger && !wants_smaller {
                return Some((sum + diff) / 2.0);
            }
            if wants_smaller && !wants_larger {
                return Some((sum - diff) / 2.0);
            }
            return None;
        }
    }

    // "together they have 50, ana has 10 more than ben, how many does
    // ana / ben have?"
    if s.contains("more than")
        && has(
            s,
            &["together", "in total", "total", "combined", "altogether"],
        )
    {
        let diff = num_before(s, "more than")?;
        let others: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| (*v - diff).abs() > 1e-12)
            .collect();
        if others.len() == 1 {
            let total = others[0];
            if total < diff {
                return None;
            }
            let larger = (total + diff) / 2.0;
            let smaller = (total - diff) / 2.0;
            // Who has more: subject word before "has ... more than".
            let more_subject = s.find("more than").and_then(|pos| {
                s[..pos]
                    .split_whitespace()
                    .rev()
                    .find(|w| {
                        w.chars().all(|c| c.is_alphabetic())
                            && !matches!(*w, "has" | "have" | "had" | "is")
                    })
                    .map(|w| w.to_string())
            });
            let less_object = s.find("more than").and_then(|pos| {
                s[pos + "more than".len()..]
                    .split_whitespace()
                    .find(|w| w.chars().all(|c| c.is_alphabetic()))
                    .map(|w| w.to_string())
            });
            if let Some(subj) = &more_subject {
                if has_word(q, &[subj.as_str()]) {
                    return Some(larger);
                }
            }
            if let Some(obj) = &less_object {
                if has_word(q, &[obj.as_str()]) {
                    return Some(smaller);
                }
            }
            if wants_larger && !wants_smaller {
                return Some(larger);
            }
            if wants_smaller && !wants_larger {
                return Some(smaller);
            }
            return None;
        }
    }

    // "one number is 3 times another, their sum is 48, find the larger"
    // (non-age multiplier + sum).
    if has(s, &["times"]) && has(s, &["sum", "total", "together"]) && ns.len() == 2 {
        let mult = num_before(s, "times")?;
        let sum = ns.iter().copied().find(|v| (*v - mult).abs() > 1e-12)?;
        if mult > 0.0 {
            let smaller = sum / (mult + 1.0);
            if wants_larger && !wants_smaller {
                return Some(mult * smaller);
            }
            if wants_smaller && !wants_larger {
                return Some(smaller);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Ratios and proportions
// ---------------------------------------------------------------------------

fn ratio_problem(s: &str) -> Option<f64> {
    let ns = vals(s);
    // "ratio of A to B is 3:5 / 3 to 5, total 40, how much is the larger
    // part / first part?"
    if s.contains("ratio") && ns.len() >= 3 {
        // Ratio parts are the two numbers around ':' or right after "is".
        let parts: Option<(f64, f64)> = if let Some(colon) = s.find(':') {
            let a = numbers(&s[..colon]).last().map(|n| n.v);
            let b = numbers(&s[colon..]).first().map(|n| n.v);
            match (a, b) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((a, b)) = parts {
            let total = ns
                .iter()
                .copied()
                .find(|v| (*v - a).abs() > 1e-12 && (*v - b).abs() > 1e-12)
                .or_else(|| num_after(s, "total"))?;
            if a + b <= 0.0 {
                return None;
            }
            let q = question_part(s);
            let unit = total / (a + b);
            if has(q, &["larger", "greater", "bigger"]) {
                return Some(unit * a.max(b));
            }
            if has(q, &["smaller", "lesser"]) {
                return Some(unit * a.min(b));
            }
            if has(q, &["first"]) {
                return Some(unit * a);
            }
            if has(q, &["second"]) {
                return Some(unit * b);
            }
            return None;
        }
    }
    // Proportion: "3/4 = x/20" is handled by the equation parser only if
    // written with x on one side as a term; "x is to 20 as 3 is to 4".
    if s.contains("is to") && ns.len() == 3 {
        // x is to B as C is to D  -> nums are B, C, D
        let (b, c, d) = (ns[0], ns[1], ns[2]);
        if d != 0.0 {
            return Some(b * c / d);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Percents
// ---------------------------------------------------------------------------

fn percent_problem(s: &str) -> Option<f64> {
    let ns = vals(s);
    let percents = percent_values(s);
    let has_percent_word = s.contains("percent") || s.contains('%');
    if !has_percent_word {
        return None;
    }
    let q = question_part(s);

    // Percent change between two values:
    // "increased from 80 to 100, what is the percent increase?"
    if has(
        s,
        &[
            "percent increase",
            "percent decrease",
            "percentage increase",
            "percentage decrease",
            "percent change",
            "percentage change",
        ],
    ) {
        let from = num_after(s, "from");
        let to = num_after(s, " to ");
        let (old, new) = match (from, to) {
            (Some(a), Some(b)) => (a, b),
            _ if ns.len() == 2 => (ns[0], ns[1]),
            _ => return None,
        };
        if old == 0.0 {
            return None;
        }
        let change = (new - old) / old.abs() * 100.0;
        if s.contains("percent change") || s.contains("percentage change") {
            return Some(change);
        }
        return Some(change.abs());
    }

    // "what percent of 200 is 50?" / "50 is what percent of 200?"
    if has(s, &["what percent", "what percentage"]) && ns.len() == 2 {
        // The whole follows "of"; the part is the other number.
        if let Some(whole) = num_after(s, "percent of").or_else(|| num_after(s, "percentage of")) {
            let part = ns.iter().copied().find(|v| (*v - whole).abs() > 1e-12)?;
            if whole != 0.0 {
                return Some(part / whole * 100.0);
            }
            return None;
        }
        // "50 out of 200 is what percent?"
        if ns[1] != 0.0 {
            return Some(ns[0] / ns[1] * 100.0);
        }
        return None;
    }

    if percents.len() != 1 {
        // Multiple percents (e.g. successive discounts) need explicit
        // chaining language; otherwise stay silent.
        if percents.len() == 2
            && has(s, &["then", "followed by", "additional", "another"])
            && ns.len() == 3
        {
            let base = ns.iter().copied().find(|v| !percents.contains(v))?;
            let mut v = base;
            for p in &percents {
                if has(s, &["discount", "off", "decrease", "reduce"]) {
                    v *= 1.0 - p / 100.0;
                } else if has(s, &["increase", "tax", "markup"]) {
                    v *= 1.0 + p / 100.0;
                } else {
                    return None;
                }
            }
            return Some(v);
        }
        return None;
    }
    let p = percents[0];
    let others: Vec<f64> = ns
        .iter()
        .copied()
        .filter(|v| (*v - p).abs() > 1e-12)
        .collect();
    if others.len() != 1 {
        return None;
    }
    let base = others[0];

    // Reverse percent: "after a 20% increase the price is 120, original?"
    // "after a 25% discount the sale price is 60, original price?"
    if has(
        q,
        &[
            "original",
            "before",
            "initial",
            "regular price",
            "list price",
        ],
    ) && has(s, &["after", "sale price", "now costs", "now is"])
    {
        if has(s, &["discount", "off", "decrease", "reduction", "sale"]) {
            if p < 100.0 {
                return Some(base / (1.0 - p / 100.0));
            }
            return None;
        }
        if has(s, &["increase", "markup", "rise", "growth"]) {
            return Some(base / (1.0 + p / 100.0));
        }
    }
    // "20% of a number is 14, what is the number?"
    if has(
        s,
        &["of a number is", "of the number is", "of a quantity is"],
    ) {
        if p != 0.0 {
            return Some(base / (p / 100.0));
        }
        return None;
    }

    let asks_amount_only = has(
        q,
        &[
            "how much is the discount",
            "discount amount",
            "amount of discount",
            "how much do you save",
            "how much saved",
            "how much is saved",
            "tax amount",
            "amount of tax",
            "how much tax",
            "tip amount",
            "how much is the tip",
            "how much is the increase",
            "amount of increase",
        ],
    );

    // Discount / decrease.
    if has(
        s,
        &[
            "discount",
            "off",
            "decrease",
            "decreased",
            "reduce",
            "reduced",
            "reduction",
            "sale",
            "markdown",
            "depreciat",
        ],
    ) {
        if asks_amount_only {
            return Some(base * p / 100.0);
        }
        return Some(base * (1.0 - p / 100.0));
    }
    // Tax / tip / markup / increase.
    if has(
        s,
        &[
            "tax",
            "tip",
            "markup",
            "increase",
            "increased",
            "rise",
            "surcharge",
            "fee of",
        ],
    ) {
        if asks_amount_only {
            return Some(base * p / 100.0);
        }
        // "increase 80 by 25%" and "80 plus 10% tax, total" both land here.
        return Some(base * (1.0 + p / 100.0));
    }
    // Plain "P% of N" (also "P percent of N").
    if s.contains(" of ") || has(q, &["how much", "what is"]) {
        // Remainder flavour: "spent 30% of 200, how much is left?"
        if has(q, &["left", "remain", "remaining"])
            && has(s, &["spent", "used", "gave", "ate", "lost"])
        {
            return Some(base * (1.0 - p / 100.0));
        }
        return Some(base * p / 100.0);
    }
    None
}

// ---------------------------------------------------------------------------
// Fractions of a quantity
// ---------------------------------------------------------------------------

/// A fraction stated in words: "half", "one third", "three quarters",
/// "two fifths", "a quarter".  Returns (value, byte end of the phrase).
fn word_fraction(s: &str) -> Option<(f64, usize)> {
    let denoms: &[(&str, f64)] = &[
        ("half", 2.0),
        ("halves", 2.0),
        ("third", 3.0),
        ("thirds", 3.0),
        ("quarter", 4.0),
        ("quarters", 4.0),
        ("fourth", 4.0),
        ("fourths", 4.0),
        ("fifth", 5.0),
        ("fifths", 5.0),
        ("sixth", 6.0),
        ("sixths", 6.0),
        ("seventh", 7.0),
        ("sevenths", 7.0),
        ("eighth", 8.0),
        ("eighths", 8.0),
        ("ninth", 9.0),
        ("ninths", 9.0),
        ("tenth", 10.0),
        ("tenths", 10.0),
    ];
    let toks = word_tokens(s);
    for (i, (w, _, end)) in toks.iter().enumerate() {
        if let Some((_, d)) = denoms.iter().find(|(name, _)| name == w) {
            // Numerator: preceding number word, else 1 ("a half", "half").
            let num = if i > 0 {
                word_value(&toks[i - 1].0).unwrap_or(1.0)
            } else {
                1.0
            };
            return Some((num / d, *end));
        }
    }
    None
}

fn fraction_problem(s: &str) -> Option<f64> {
    let nums = numbers(s);
    let q = question_part(s);
    let wants_remainder = has(q, &["left", "remain", "remaining", "rest"])
        && has(
            s,
            &[
                "spent", "spend", "used", "use", "gave", "give", "ate", "eat", "lost", "lose",
                "sold", "sell", "removed", "took", "drank", "read",
            ],
        );

    // Explicit a/b fraction.
    let fracs: Vec<&FoundNum> = nums.iter().filter(|n| n.is_fraction).collect();
    if fracs.len() == 1 {
        let f = fracs[0].v;
        let others: Vec<f64> = nums
            .iter()
            .filter(|n| !n.is_fraction)
            .map(|n| n.v)
            .collect();
        // "3/4 of a number is 27, what is the number?"
        if has(
            s,
            &[
                "of a number is",
                "of the number is",
                "of a quantity is",
                "of some number is",
            ],
        ) {
            if others.len() == 1 && f != 0.0 {
                return Some(others[0] / f);
            }
            return None;
        }
        if others.len() == 1 && s.contains(" of ") {
            if wants_remainder {
                return Some((1.0 - f) * others[0]);
            }
            return Some(f * others[0]);
        }
        // "what is 3/4 of 80" already covered; a lone fraction with no
        // quantity is just its decimal value if explicitly asked.
        if others.is_empty() && has(s, &["as a decimal", "decimal form", "in decimal"]) {
            return Some(f);
        }
        return None;
    }
    if fracs.len() > 1 {
        // Sequential: "half of 1/2 of 80" style is rare with digits;
        // chained "1/2 of 1/3 of 90" -> product of all numbers.
        if s.matches(" of ").count() >= fracs.len() && nums.len() == fracs.len() + 1 {
            let mut acc = 1.0;
            for n in &nums {
                acc *= n.v;
            }
            return Some(acc);
        }
        return None;
    }

    // Word fraction: "half of 80", "three quarters of 100",
    // "she ate a third of 60 candies, how many are left?"
    if let Some((f, fend)) = word_fraction(s) {
        let rest = &s[fend..];
        if rest.trim_start().starts_with("of") {
            // Quantity after "of"; ignore a numerator word before the
            // fraction word (it is part of the fraction, but the number
            // extractor also counted it, e.g. "three quarters").
            let qty = numbers(rest).first().map(|n| n.v);
            if let Some(qty) = qty {
                if has(s, &["of a number is", "of the number is"]) {
                    if f != 0.0 {
                        // The known part follows "is".
                        if let Some(part) = num_after(s, " is ") {
                            return Some(part / f);
                        }
                    }
                    return None;
                }
                if wants_remainder {
                    return Some((1.0 - f) * qty);
                }
                return Some(f * qty);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Work rates
// ---------------------------------------------------------------------------

fn work_rates(s: &str) -> Option<f64> {
    let ns = vals(s);
    let together = has(
        s,
        &[
            "together",
            "combined",
            "both open",
            "both are open",
            "both pipes",
            "both working",
            "working together",
            "work together",
            "at the same time",
        ],
    );
    let work_context = has(
        s,
        &[
            "paint",
            "job",
            "task",
            "fill",
            "empty",
            "drain",
            "pipe",
            "tank",
            "complete",
            "finish",
            "build",
            "mow",
            "clean",
            "alone",
            "by himself",
            "by herself",
            "by themselves",
        ],
    );
    if !together || !work_context {
        return None;
    }
    // Times are the numbers tied to a time unit; fall back to all numbers
    // when exactly 2-3 are present.
    let mut times: Vec<f64> = Vec::new();
    for unit in ["hours", "hour", "days", "day", "minutes", "minute"] {
        // Collect every "<n> <unit>" occurrence in order.
        let mut search_from = 0;
        while let Some(rel) = s[search_from..].find(unit) {
            let pos = search_from + rel;
            if let Some(n) = numbers(s)
                .into_iter()
                .rev()
                .find(|n| n.end <= pos && pos - n.end <= 2)
            {
                if !times.iter().any(|t| (*t - n.v).abs() < 1e-12) {
                    times.push(n.v);
                }
            }
            search_from = pos + unit.len();
        }
        if !times.is_empty() {
            break;
        }
    }
    if times.len() < 2 {
        if ns.len() >= 2 && ns.len() <= 3 {
            times = ns.clone();
        } else {
            return None;
        }
    }
    if times.iter().any(|t| *t <= 0.0) {
        return None;
    }

    // Fill vs drain: one pipe fills, another empties.
    let has_fill = has(s, &["fill"]);
    let has_drain = has(s, &["empty", "drain", "leak"]);
    if has_fill && has_drain && times.len() == 2 {
        // The fill time is the one mentioned near "fill"; drain near
        // "empty/drain".  Fall back to order (fill stated first).
        let fill_t = num_after(s, "fill")
            .filter(|v| times.contains(v))
            .unwrap_or(times[0]);
        let drain_t = times
            .iter()
            .copied()
            .find(|v| (*v - fill_t).abs() > 1e-12)
            .unwrap_or(times[1]);
        let rate = 1.0 / fill_t - 1.0 / drain_t;
        if rate <= 0.0 {
            return None; // never fills
        }
        return Some(1.0 / rate);
    }

    // Ordinary combined work: 1 / sum(1/t_i).
    let rate: f64 = times.iter().map(|t| 1.0 / t).sum();
    if rate <= 0.0 {
        return None;
    }
    Some(1.0 / rate)
}

// ---------------------------------------------------------------------------
// Distance / rate / time
// ---------------------------------------------------------------------------

fn distance_rate_time(s: &str) -> Option<f64> {
    let ns = vals(s);
    let q = question_part(s);

    // Meeting: "300 miles apart, drive toward each other at 40 and 60
    // mph, in how many hours do they meet?"
    if has(
        s,
        &[
            "toward each other",
            "towards each other",
            "toward one another",
        ],
    ) && ns.len() >= 3
    {
        // Distance is the number tied to miles/km before "apart", speeds
        // are the remaining two.
        let dist = num_before(s, "miles apart")
            .or_else(|| num_before(s, "kilometers apart"))
            .or_else(|| num_before(s, "km apart"))
            .or_else(|| num_before(s, "apart"))?;
        let explicit = speed_values(s);
        let speeds: Vec<f64> = if explicit.len() == 2 {
            explicit
        } else {
            ns.iter()
                .copied()
                .filter(|v| (*v - dist).abs() > 1e-12)
                .collect()
        };
        if speeds.len() == 2 && speeds[0] + speeds[1] > 0.0 {
            return Some(dist / (speeds[0] + speeds[1]));
        }
        return None;
    }

    // Catch-up with a gap: "a car 60 miles ahead travels at 40 mph, a
    // second car follows at 60 mph, how long to catch up?"
    if has(s, &["catch up", "catches up", "overtake"]) && ns.len() == 3 {
        // Gap is tied to "ahead/behind/apart"; speeds are the rest.
        let gap = num_before(s, "miles ahead")
            .or_else(|| num_before(s, "km ahead"))
            .or_else(|| num_before(s, "ahead"))
            .or_else(|| num_before(s, "apart"));
        if let Some(gap) = gap {
            let explicit = speed_values(s);
            let speeds: Vec<f64> = if explicit.len() == 2 {
                explicit
            } else {
                ns.iter()
                    .copied()
                    .filter(|v| (*v - gap).abs() > 1e-12)
                    .collect()
            };
            if speeds.len() == 2 {
                let (slow, fast) = if speeds[0] <= speeds[1] {
                    (speeds[0], speeds[1])
                } else {
                    (speeds[1], speeds[0])
                };
                if fast > slow {
                    return Some(gap / (fast - slow));
                }
            }
        }
        return None;
    }

    // Round-trip average speed over equal legs.
    if s.contains("average speed") && has(s, &["return", "back", "round trip", "each way"]) {
        let speeds = speed_values(s);
        if speeds.len() == 2 && speeds[0] > 0.0 && speeds[1] > 0.0 {
            return Some(2.0 * speeds[0] * speeds[1] / (speeds[0] + speeds[1]));
        }
    }

    // Boat upstream/downstream speed.
    if has(s, &["upstream", "downstream"]) && has(s, &["current", "stream"]) && ns.len() == 2 {
        let boat = num_after(s, "still water").or_else(|| ns.first().copied())?;
        let current = ns.iter().copied().find(|v| (*v - boat).abs() > 1e-12)?;
        if has(q, &["upstream"]) {
            return Some(boat - current);
        }
        if has(q, &["downstream"]) {
            return Some(boat + current);
        }
        return None;
    }

    // Basic d = r t triangle.  Identify speed and time by their units.
    let speeds = speed_values(s);
    let time_hours = time_in_hours(s);
    let distance = distance_value(s, &speeds);
    let asks_distance = has(
        q,
        &[
            "how far",
            "distance",
            "how many miles",
            "how many kilometers",
            "how many km",
        ],
    );
    let asks_time = has(
        q,
        &[
            "how long",
            "how many hours",
            "how many minutes",
            "time will",
            "time does",
            "time to",
        ],
    );
    let asks_speed = has(q, &["how fast", "speed", "rate", "mph", "per hour"]);

    if asks_distance && speeds.len() == 1 {
        if let Some(t) = time_hours {
            return Some(speeds[0] * t);
        }
    }
    if asks_time && speeds.len() == 1 {
        if let Some(d) = distance {
            if speeds[0] > 0.0 {
                let hours = d / speeds[0];
                if q.contains("minutes") {
                    return Some(hours * 60.0);
                }
                return Some(hours);
            }
        }
    }
    if asks_speed && !asks_distance {
        if let (Some(d), Some(t)) = (distance, time_hours) {
            if t > 0.0 {
                return Some(d / t);
            }
        }
    }
    None
}

/// Numbers stated as speeds: "60 mph", "60 miles per hour", "60 km/h",
/// "at 60 kilometers per hour".
fn speed_values(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    for n in numbers(s) {
        let rest = s[n.end..].trim_start();
        if rest.starts_with("mph")
            || rest.starts_with("km/h")
            || rest.starts_with("miles per hour")
            || rest.starts_with("kilometers per hour")
            || rest.starts_with("kilometres per hour")
            || rest.starts_with("meters per second")
            || rest.starts_with("metres per second")
            || rest.starts_with("m/s")
            || rest.starts_with("km per hour")
        {
            out.push(n.v);
        }
    }
    out
}

/// A duration stated in hours/minutes, converted to hours.  The first
/// such duration wins; speed phrases ("per hour") are excluded because
/// the number must sit immediately before the unit.
fn time_in_hours(s: &str) -> Option<f64> {
    for n in numbers(s) {
        let rest = s[n.end..].trim_start();
        if rest.starts_with("hours") || rest.starts_with("hour") {
            return Some(n.v);
        }
        if rest.starts_with("minutes") || rest.starts_with("minute") {
            return Some(n.v / 60.0);
        }
    }
    None
}

/// A distance stated in miles/km, excluding the distance word inside a
/// speed phrase ("60 miles per hour" is a speed, not a distance).
fn distance_value(s: &str, speeds: &[f64]) -> Option<f64> {
    for n in numbers(s) {
        let rest = s[n.end..].trim_start();
        let is_dist_unit = rest.starts_with("miles")
            || rest.starts_with("mile")
            || rest.starts_with("kilometers")
            || rest.starts_with("kilometres")
            || rest.starts_with("km")
            || rest.starts_with("meters")
            || rest.starts_with("metres");
        if !is_dist_unit {
            continue;
        }
        let after_unit = rest
            .trim_start_matches(|c: char| c.is_alphabetic())
            .trim_start();
        if after_unit.starts_with("per hour") || after_unit.starts_with("/h") {
            continue; // part of a speed
        }
        if speeds.contains(&n.v) && rest.starts_with("mph") {
            continue;
        }
        return Some(n.v);
    }
    None
}

// ---------------------------------------------------------------------------
// Change / remainder multi-step problems
// ---------------------------------------------------------------------------

fn change_remainder(s: &str) -> Option<f64> {
    let nums = numbers(s);
    let ns: Vec<f64> = nums.iter().map(|n| n.v).collect();
    let q = question_part(s);

    // Sell the remainder: "starts with 40, uses 6 and 4, sells the rest
    // at $3 each, how much money?"
    if has(s, &["remainder", "the rest", "remaining"])
        && has(s, &["sell", "sells", "sold"])
        && has(s, &["each", "per "])
        && ns.len() >= 3
    {
        // Price: number tied to "each/per" or right after a $ near them.
        let price = price_per_unit(s)?;
        let initial = ns[0];
        let subtractions: Vec<f64> = ns[1..]
            .iter()
            .copied()
            .filter(|v| (*v - price).abs() > 1e-12)
            .collect();
        // Guard: exactly one price occurrence removed.
        if subtractions.len() + 2 == ns.len() {
            let left = initial - subtractions.iter().sum::<f64>();
            if left >= 0.0 {
                return Some(left * price);
            }
        }
        return None;
    }

    // Change from a payment, possibly for several items:
    // "buys 3 notebooks at $4 each and a pen for $2, pays with $20,
    // how much change?"
    if has(q, &["change"]) || s.contains("change from") || s.contains("change will") {
        let paid = num_after(s, "pays with")
            .or_else(|| num_after(s, "paid with"))
            .or_else(|| num_after(s, "gives the cashier"))
            .or_else(|| num_after(s, "handed"))
            .or_else(|| num_after(s, "with a"))
            .or_else(|| num_after(s, "from $"))
            .or_else(|| num_after(s, "from"));
        if let Some(paid) = paid {
            if let Some(total) = purchase_total(s, paid) {
                let change = paid - total;
                if change >= 0.0 {
                    return Some(change);
                }
            }
        }
        // Simple: "item costs 18, pays with 50, change?" (2 numbers).
        if ns.len() == 2 {
            let (a, b) = if ns[0] >= ns[1] {
                (ns[0], ns[1])
            } else {
                (ns[1], ns[0])
            };
            return Some(a - b);
        }
        return None;
    }

    // Money left after buying: "has $100, buys 3 items at $12 each,
    // how much money is left?"
    if has(q, &["left", "remain"]) && has(s, &["buy", "buys", "bought", "spend", "spends", "spent"])
    {
        let start = num_after(s, "has")
            .or_else(|| num_after(s, "had"))
            .or_else(|| num_after(s, "starts with"))
            .or_else(|| ns.first().copied())?;
        if let Some(total) = purchase_total_after(s, start) {
            let left = start - total;
            if left >= 0.0 {
                return Some(left);
            }
        }
        // "has 100, spends 35, how much left?"
        if ns.len() == 2 {
            return Some(ns[0] - ns[1]);
        }
    }

    // Sequential ledger: "has 50 apples, gives away 12, then buys 8
    // more, how many now?"  Verbs between numbers set the sign.
    if has(q, &["how many", "how much"]) && ns.len() >= 3 && !has(s, &["each", "per "]) {
        if let Some(v) = ledger(s, &nums) {
            return Some(v);
        }
    }

    // "needs 100 chairs and has 37, how many more are needed?"
    if has(s, &["how many more", "how much more"]) && ns.len() == 2 {
        return Some((ns[0] - ns[1]).abs());
    }

    // Pages left / read: "a 240 page book, reads 45 pages, how many
    // pages are left?"
    if has(q, &["left", "remain"])
        && ns.len() == 2
        && has(s, &["read", "reads", "finished", "done", "completed"])
    {
        let v = ns[0] - ns[1];
        if v >= 0.0 {
            return Some(v);
        }
    }

    // Split what remains: "has 60, gives away 12, splits the rest
    // equally among 4 friends, how many does each get?"
    if has(s, &["rest", "remaining", "remainder"])
        && has(s, &["equally", "split", "share", "divided"])
        && ns.len() == 3
    {
        let people = num_after(s, "among")
            .or_else(|| num_after(s, "between"))
            .or_else(|| num_after(s, "into"))?;
        let rest: Vec<f64> = ns
            .iter()
            .copied()
            .filter(|v| (*v - people).abs() > 1e-12)
            .collect();
        if rest.len() == 2 && people > 0.0 {
            let left = rest[0] - rest[1];
            if left >= 0.0 {
                return Some(left / people);
            }
        }
    }
    None
}

/// The per-unit price in "... at $3 each / $3 per egg / 3 dollars each".
fn price_per_unit(s: &str) -> Option<f64> {
    if let Some(v) = num_before(s, "each") {
        // Only if that number is a price (near $ or dollars) or directly
        // precedes "each" ("at 3 each").
        let pos = s.find("each")?;
        let before = &s[..pos];
        if before.trim_end().ends_with(|c: char| c.is_ascii_digit())
            || before.contains('$')
            || before.contains("dollar")
        {
            return Some(v);
        }
    }
    // "$3 per egg" / "3 dollars per egg"
    for n in numbers(s) {
        let rest = s[n.end..].trim_start();
        if rest.starts_with("per ") || rest.starts_with("dollars per") {
            return Some(n.v);
        }
    }
    num_after(s, "for $").or_else(|| num_after(s, "at $"))
}

/// Total cost of the purchases described in `s`, excluding the amount
/// `paid`.  Handles "3 notebooks at $4 each", "a pen for $2",
/// "2 items costing $5 each", and a single "costs $18".
fn purchase_total(s: &str, paid: f64) -> Option<f64> {
    // Work on the text before the payment clause when identifiable.
    let cut = [
        "pays with",
        "paid with",
        "gives the cashier",
        "handed",
        "change from",
    ]
    .iter()
    .filter_map(|p| s.find(p))
    .min()
    .unwrap_or(s.len());
    purchase_total_in(&s[..cut], Some(paid))
}

fn purchase_total_after(s: &str, start_amount: f64) -> Option<f64> {
    // Purchases are described after the starting amount.
    let nums = numbers(s);
    let start_pos = nums
        .iter()
        .find(|n| (n.v - start_amount).abs() < 1e-12)
        .map(|n| n.end)
        .unwrap_or(0);
    purchase_total_in(&s[start_pos..], None)
}

fn purchase_total_in(text: &str, exclude: Option<f64>) -> Option<f64> {
    let nums = numbers(text);
    if nums.is_empty() {
        return None;
    }
    // Pattern A: quantity x unit price, possibly several groups:
    // "3 notebooks at $4 each and 2 pens at $1 each"
    let mut total = 0.0;
    let mut consumed: Vec<usize> = Vec::new(); // indices into nums
    let mut i = 0;
    while i < nums.len() {
        let n = nums[i];
        let rest = text[n.end..].trim_start();
        // "<qty> ... at/for $ <price> each"
        if i + 1 < nums.len() {
            let price = nums[i + 1];
            let between = &text[n.end..price.start];
            let after_price = text[price.end..].trim_start();
            if (between.contains("at") || between.contains("for") || between.contains('$'))
                && (after_price.starts_with("each")
                    || after_price.starts_with("dollars each")
                    || between.contains('$'))
                && exclude.map_or(true, |e| (price.v - e).abs() > 1e-12)
            {
                total += n.v * price.v;
                consumed.push(i);
                consumed.push(i + 1);
                i += 2;
                continue;
            }
        }
        // Single priced item: "for $2", "costs $18", "$2 pen" (price only).
        let before = &text[..n.start];
        if (before.trim_end().ends_with('$')
            || rest.starts_with("dollars")
            || before.contains("cost"))
            && exclude.map_or(true, |e| (n.v - e).abs() > 1e-12)
        {
            total += n.v;
            consumed.push(i);
        }
        i += 1;
    }
    if consumed.is_empty() {
        return None;
    }
    // Every number in the purchase text must be accounted for; an
    // unexplained number means we misread the problem.
    if consumed.len() != nums.len() {
        return None;
    }
    Some(total)
}

/// Start quantity followed by signed changes signalled by verbs.
fn ledger(s: &str, nums: &[FoundNum]) -> Option<f64> {
    let add_verbs = [
        "buys",
        "buy",
        "bought",
        "gets",
        "get",
        "got",
        "receives",
        "receive",
        "received",
        "adds",
        "add",
        "added",
        "finds",
        "found",
        "earns",
        "earned",
        "gains",
        "gained",
        "makes",
        "made",
        "collects",
        "collected",
        "picks",
        "picked",
    ];
    let sub_verbs = [
        "gives", "give", "gave", "loses", "lose", "lost", "eats", "eat", "ate", "uses", "use",
        "used", "spends", "spend", "spent", "sells", "sell", "sold", "drops", "dropped", "removes",
        "removed", "breaks", "broke",
    ];
    if !has(
        s,
        &["has", "had", "starts with", "started with", "begins with"],
    ) {
        return None;
    }
    let mut total = nums[0].v;
    for i in 1..nums.len() {
        let between = &s[nums[i - 1].end..nums[i].start];
        let is_add = has_word(between, &add_verbs);
        let is_sub = has_word(between, &sub_verbs);
        match (is_add, is_sub) {
            (true, false) => total += nums[i].v,
            (false, true) => total -= nums[i].v,
            _ => return None,
        }
    }
    Some(total)
}

// ---------------------------------------------------------------------------
// Mean / median / mode / range
// ---------------------------------------------------------------------------

fn statistics(s: &str) -> Option<f64> {
    let wants_mean = has(s, &["mean", "average"]);
    let wants_median = s.contains("median");
    let wants_mode = s.contains("mode");
    let wants_range = has(s, &["range of", "the range"]);
    if !wants_mean && !wants_median && !wants_mode && !wants_range {
        return None;
    }
    // Weighted average of scores with weights is a different shape;
    // only handle a plain list here.
    if s.contains("weight") {
        return None;
    }
    let terms = listed_terms(s).or_else(|| {
        // "average of 4, 8 and 15" — commas plus a final "and".
        let ns = vals(s);
        if ns.len() >= 2 && (s.contains(',') || s.contains(" and ")) {
            Some(ns)
        } else {
            None
        }
    })?;
    if terms.len() < 2 {
        return None;
    }
    if wants_median {
        let mut sorted = terms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = sorted.len() / 2;
        return Some(if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        });
    }
    if wants_mode {
        let mut best: Option<(f64, usize)> = None;
        let mut tie = false;
        for v in &terms {
            let count = terms.iter().filter(|x| (*x - v).abs() < 1e-12).count();
            match best {
                Some((bv, bc)) if count == bc && (bv - v).abs() > 1e-12 => tie = true,
                Some((_, bc)) if count > bc => {
                    best = Some((*v, count));
                    tie = false;
                }
                None => best = Some((*v, count)),
                _ => {}
            }
        }
        if tie {
            return None;
        }
        return best.map(|(v, _)| v);
    }
    if wants_range {
        let max = terms.iter().copied().fold(f64::MIN, f64::max);
        let min = terms.iter().copied().fold(f64::MAX, f64::min);
        return Some(max - min);
    }
    // Mean.
    Some(terms.iter().sum::<f64>() / terms.len() as f64)
}

// ---------------------------------------------------------------------------
// Verbal algebra and named operations
// ---------------------------------------------------------------------------

fn verbal_algebra(s: &str) -> Option<f64> {
    let ns = vals(s);

    // "the sum/difference/product/quotient of A and B"
    for (word, op) in [
        ("sum of", 0),
        ("difference between", 1),
        ("difference of", 1),
        ("product of", 2),
        ("quotient of", 3),
    ] {
        if s.contains(word) && ns.len() == 2 {
            // Avoid stealing sum-of-ages / sum-of-sequence phrasing.
            if has(
                s,
                &["ages", "sequence", "digits", "interior", "consecutive"],
            ) {
                return None;
            }
            return Some(match op {
                0 => ns[0] + ns[1],
                1 => (ns[0] - ns[1]).abs(),
                2 => ns[0] * ns[1],
                _ => {
                    if ns[1] == 0.0 {
                        return None;
                    }
                    ns[0] / ns[1]
                }
            });
        }
    }

    // "twice a number plus 5 equals 21" / "three times a number minus
    // 4 is 20" / "a number divided by 4 equals 6" /
    // "the sum of a number and 7 is 15" / "5 more than a number is 12".
    if has(s, &["a number", "the number", "some number"]) && ns.len() >= 2 {
        let result = *ns.last()?;
        let given = &ns[..ns.len() - 1];
        // Multiplier forms.
        let mult = if s.contains("twice") {
            Some(2.0)
        } else if let Some(m) =
            num_before(s, "times a number").or_else(|| num_before(s, "times the number"))
        {
            Some(m)
        } else {
            None
        };
        if let Some(m) = mult {
            if m == 0.0 {
                return None;
            }
            let offset_nums: Vec<f64> = given
                .iter()
                .copied()
                .filter(|v| (*v - m).abs() > 1e-12)
                .collect();
            if offset_nums.is_empty() {
                return Some(result / m);
            }
            if offset_nums.len() == 1 {
                let off = offset_nums[0];
                if has(s, &["plus", "increased by", "more than", "added"]) {
                    return Some((result - off) / m);
                }
                if has(s, &["minus", "decreased by", "less than", "subtracted"]) {
                    return Some((result + off) / m);
                }
            }
            return None;
        }
        if given.len() == 1 {
            let g = given[0];
            if has(s, &["divided by", "over"]) {
                return Some(result * g);
            }
            if has(s, &["more than", "plus", "increased by", "sum of"]) {
                return Some(result - g);
            }
            if has(s, &["less than", "minus", "decreased by"]) {
                // "5 less than a number is 12" -> n - 5 = 12 -> 17.
                // "a number minus 5 is 12" -> also 17.
                return Some(result + g);
            }
            if has(s, &["times", "multiplied by", "product of"]) && g != 0.0 {
                return Some(result / g);
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Each / per totals and sharing
// ---------------------------------------------------------------------------

fn each_per_totals(s: &str) -> Option<f64> {
    let ns = vals(s);
    let q = question_part(s);

    // Sharing equally: "48 cookies shared equally among 6 children,
    // how many does each get?"
    if has(
        s,
        &[
            "shared equally",
            "split equally",
            "divided equally",
            "share equally",
            "split among",
            "shared among",
            "divided among",
            "distributed equally",
        ],
    ) && ns.len() == 2
    {
        if ns[1] != 0.0 {
            return Some(ns[0] / ns[1]);
        }
        return None;
    }

    // Unit rate asked: "6 items cost 18 dollars, cost per item?" /
    // "240 miles in 4 hours, miles per hour?"
    if has(s, &["per "])
        && has(q, &["per ", "each", "rate", "unit price", "unit cost"])
        && ns.len() == 2
    {
        // Denominator: number before the unit named after "per".
        if let Some(per_pos) = s.rfind("per ") {
            let unit = s[per_pos + 4..]
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_alphabetic());
            // Pluralise for matching "<n> hours" when unit is "hour".
            for cand in [unit.to_string(), format!("{}s", unit)] {
                if let Some(den) = num_before_word(s, &cand) {
                    if den != 0.0 {
                        let num = ns.iter().copied().find(|v| (*v - den).abs() > 1e-12)?;
                        return Some(num / den);
                    }
                }
            }
        }
        // "costs 18 dollars for 6 items, how much per item" — the count
        // follows "for".
        if let Some(den) = num_after(s, " for ") {
            if den != 0.0 && (den - ns[0]).abs() > 1e-12 {
                return Some(ns[0] / den);
            }
        }
    }

    // Rate x duration/quantity: "produces 12 widgets per hour for 5
    // hours" / "reads 30 pages per day, how many in 7 days?"
    if s.contains("per ")
        && ns.len() >= 2
        && has(q, &["how many", "how much", "total"])
        && !q.contains("per ")
    {
        // The rate is the number right before "per"; the multiplier is
        // the duration/quantity after "in"/"for", else the other number
        // when there are exactly two.
        if let Some(rate) = num_before(s, "per ") {
            let mult = num_after(s, " in ")
                .filter(|v| (*v - rate).abs() > 1e-12)
                .or_else(|| num_after(s, " for ").filter(|v| (*v - rate).abs() > 1e-12))
                .or_else(|| {
                    if ns.len() == 2 {
                        ns.iter().copied().find(|v| (*v - rate).abs() > 1e-12)
                    } else {
                        None
                    }
                })?;
            return Some(rate * mult);
        }
    }

    // "5 boxes with 12 apples in each, how many apples in total?" /
    // "each ticket costs 15 dollars, 4 tickets, total cost?" /
    // "needs 3 cups per batch and makes 7 batches"
    if has(s, &["each", "per ", "every"]) && ns.len() == 2 {
        if has(
            q,
            &[
                "total",
                "how many",
                "how much",
                "altogether",
                "in all",
                "cost",
            ],
        ) {
            // But "how many does each get" is division, handled above;
            // if the question asks per-unit and we got here, do not
            // multiply.
            if has(q, &["does each", "each get", "each receive", "per "]) && !q.contains("total") {
                return None;
            }
            return Some(ns[0] * ns[1]);
        }
    }

    // Groups: "how many groups of 6 can be made from 48?" (also covered
    // by remainder packing, kept here for the plain division reading).
    if has(s, &["groups of", "teams of"]) && ns.len() == 2 {
        let per = num_after(s, "groups of").or_else(|| num_after(s, "teams of"))?;
        let total = ns.iter().copied().find(|v| (*v - per).abs() > 1e-12)?;
        if per > 0.0 {
            return Some(total / per);
        }
    }

    // Dozen pricing/counts: "3 dozen eggs, how many eggs?"
    if s.contains("dozen") && ns.len() == 1 && has(q, &["how many"]) {
        return Some(ns[0] * 12.0);
    }
    None
}

// ---------------------------------------------------------------------------
// Bare arithmetic expression
// ---------------------------------------------------------------------------

fn arithmetic_expression(s: &str) -> Option<f64> {
    let expr = extract_expression(s)?;
    let p = parse_poly(expr)?;
    if p.is_constant() && !p.has_var {
        Some(p.c[0])
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Tests (all examples invented for this module)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::numeric_target2;

    fn close(q: &str, expected: f64) {
        let got = numeric_target2(q);
        assert!(
            got.map_or(false, |v| (v - expected).abs() < 1e-6),
            "q={q:?} expected {expected}, got {got:?}"
        );
    }

    fn none(q: &str) {
        assert_eq!(numeric_target2(q), None, "q={q:?} should be None");
    }

    #[test]
    fn fractions_of_quantity() {
        close("What is 3/4 of 80?", 60.0);
        close("Find two fifths of 50.", 20.0);
        close("What is half of 96?", 48.0);
        close(
            "Three quarters of 100 students passed. How many passed?",
            75.0,
        );
        close(
            "Marta ate 2/5 of 50 grapes. How many grapes are left?",
            30.0,
        );
        close(
            "He spent a third of 90 dollars. How much money is left?",
            60.0,
        );
        close("3/4 of a number is 27. What is the number?", 36.0);
        close("What is 1 1/2 of 20?", 30.0);
    }

    #[test]
    fn percent_change_and_parts() {
        close("What is 15% of 200?", 30.0);
        close("Increase 80 by 25%. What is the new value?", 100.0);
        close("Decrease 80 by 25 percent. What is the result?", 60.0);
        close(
            "A jacket costs 80 dollars with a 25% discount. What is the price?",
            60.0,
        );
        close(
            "A jacket costs 80 dollars with a 25% discount. How much is the discount amount?",
            20.0,
        );
        close(
            "A meal costs 50 dollars plus 10% tax. What is the total?",
            55.0,
        );
        close(
            "Sales rose from 80 to 100. What is the percent increase?",
            25.0,
        );
        close(
            "Sales fell from 100 to 80. What is the percent decrease?",
            20.0,
        );
        close("What percent of 200 is 50?", 25.0);
        close("50 is what percent of 200?", 25.0);
        close(
            "After a 20% increase, the price is 120 dollars. What was the original price?",
            100.0,
        );
        close("20% of a number is 14. What is the number?", 70.0);
    }

    #[test]
    fn rates_and_work() {
        close("Ana can paint a fence in 6 hours and Ben can paint it in 3 hours. Working together, how long will they take?", 2.0);
        close("One pipe can fill a tank in 4 hours and another pipe can empty the tank in 6 hours. If both are open, how long will it take to fill the tank?", 12.0);
        close(
            "A machine produces 12 widgets per hour. How many widgets does it produce in 5 hours?",
            60.0,
        );
        close(
            "A cyclist travels 240 miles in 4 hours. What is her speed in miles per hour?",
            60.0,
        );
    }

    #[test]
    fn ages() {
        close("A father is 3 times as old as his son. Together their ages sum to 48. How old is the son?", 12.0);
        close("A father is 3 times as old as his son. Together their ages sum to 48. How old is the father?", 36.0);
        close(
            "Maria is twice as old as Leo. The sum of their ages is 36. How old is Maria?",
            24.0,
        );
        close("A mother is 5 years older than her daughter and their ages sum to 45. How old is the daughter?", 20.0);
        close("In 5 years, a father will be twice as old as his son. The father is 40 years old now. How old is the son now?", 17.5);
        close("Mia is 14 years old. How old will she be in 6 years?", 20.0);
        close("Tom is 20 years old. How old was he 6 years ago?", 14.0);
    }

    #[test]
    fn sum_difference_systems() {
        close(
            "Two numbers sum to 50 and their difference is 10. What is the larger number?",
            30.0,
        );
        close(
            "Two numbers sum to 50 and their difference is 10. What is the smaller number?",
            20.0,
        );
        close("Together Ana and Ben have 50 marbles. Ana has 10 more than Ben. How many marbles does Ana have?", 30.0);
        close("Together Ana and Ben have 50 marbles. Ana has 10 more than Ben. How many marbles does Ben have?", 20.0);
        close("x + y = 30, x - y = 8. Find x.", 19.0);
        close("x + y = 30, x - y = 8. Find y.", 11.0);
        close("2x + 3y = 12, x - y = 1. What is x?", 3.0);
    }

    #[test]
    fn consecutive_integers() {
        close(
            "The sum of three consecutive integers is 51. What is the smallest integer?",
            16.0,
        );
        close(
            "The sum of three consecutive integers is 51. What is the largest integer?",
            18.0,
        );
        close(
            "The sum of 4 consecutive even integers is 52. What is the smallest?",
            10.0,
        );
        close(
            "The product of two consecutive integers is 72. What is the larger integer?",
            9.0,
        );
        close(
            "The smallest of 4 consecutive integers is 7. What is their sum?",
            34.0,
        );
    }

    #[test]
    fn unit_conversion() {
        close("Convert 5 kilometers to meters.", 5000.0);
        close("How many minutes are in 3 hours?", 180.0);
        close("How many centimeters are in 2.5 meters?", 250.0);
        close("Convert 100 degrees Celsius to Fahrenheit.", 212.0);
        close("Convert 32 degrees Fahrenheit to Celsius.", 0.0);
        close("How many cents are in 7 dollars?", 700.0);
        close("How many eggs are in 3 dozen?", 36.0);
        close("Convert 2 kilograms to grams.", 2000.0);
        close("How many seconds are in 2 minutes?", 120.0);
    }

    #[test]
    fn probability_and_counting() {
        close(
            "In how many ways can a committee of 3 be chosen from 10 people?",
            120.0,
        );
        close(
            "How many permutations are there of 7 items taken 4 at a time?",
            840.0,
        );
        close(
            "In how many ways can 5 books be arranged on a shelf?",
            120.0,
        );
        close("What is 10 choose 3?", 120.0);
        close("What is the factorial of 6?", 720.0);
        close("A bag has 3 red marbles and 7 blue marbles. What is the probability of drawing a red marble?", 0.3);
        close("A bag has 3 red marbles and 7 blue marbles. What is the probability of drawing a blue marble?", 0.7);
        close(
            "What is the probability of rolling a 6 on a fair die?",
            1.0 / 6.0,
        );
        close(
            "What is the probability of rolling an even number on a fair die?",
            0.5,
        );
        close(
            "What is the probability of getting heads when flipping a coin?",
            0.5,
        );
        close(
            "What is the probability of drawing an ace from a standard deck of cards?",
            4.0 / 52.0,
        );
    }

    #[test]
    fn sequences() {
        close("An arithmetic sequence has first term 3 and common difference 4. What is the 10th term?", 39.0);
        close(
            "A geometric sequence has first term 2 and common ratio 3. What is the 5th term?",
            162.0,
        );
        close(
            "What is the next term in the sequence 3, 7, 11, 15, ...?",
            19.0,
        );
        close(
            "What is the next term in the sequence 2, 6, 18, 54, ...?",
            162.0,
        );
        close("What is the sum of the integers from 1 to 100?", 5050.0);
        close("What is the sum of the first 20 positive integers?", 210.0);
        close("What is the sum of the first 10 even numbers?", 110.0);
    }

    #[test]
    fn quadratics_and_linear_equations() {
        close("Solve x^2 - 5x + 6 = 0. What is the larger root?", 3.0);
        close("Solve x^2 - 5x + 6 = 0. What is the smaller root?", 2.0);
        close("What is the sum of the roots of x^2 - 5x + 6 = 0?", 5.0);
        close("What is the product of the roots of x^2 - 5x + 6 = 0?", 6.0);
        close("Solve 3x + 5 = 20 for x.", 5.0);
        close("Solve 2(x + 3) = 14.", 4.0);
        close("Solve x/4 = 6.", 24.0);
        close("What is the discriminant of x^2 + 3x + 2?", 1.0);
    }

    #[test]
    fn exponents_and_logs() {
        close("What is 2^10?", 1024.0);
        close("What is 3 squared?", 9.0);
        close("What is 4 cubed?", 64.0);
        close("What is the square root of 144?", 12.0);
        close("What is the cube root of 27?", 3.0);
        close("What is log base 2 of 32?", 5.0);
        close("What is log base 10 of 1000?", 3.0);
        close("If 2^x = 32, what is x?", 5.0);
        close("What is 2 to the power of 8?", 256.0);
    }

    #[test]
    fn geometry() {
        close(
            "A rectangle has length 8 and width 5. What is its area?",
            40.0,
        );
        close(
            "A rectangle has length 8 and width 5. What is its perimeter?",
            26.0,
        );
        close("A square has side 9. What is its area?", 81.0);
        close(
            "A triangle has base 10 and height 6. What is its area?",
            30.0,
        );
        close(
            "A circle has radius 7. What is its circumference in terms of pi?",
            14.0,
        );
        close(
            "A circle has radius 3. What is its area in terms of pi?",
            9.0,
        );
        close("A cube has side 4. What is its volume?", 64.0);
        close(
            "A box has length 3, width 4, and height 5. What is its volume?",
            60.0,
        );
        close(
            "A right triangle has legs of 3 and 4. What is the hypotenuse?",
            5.0,
        );
        close(
            "What is the sum of the interior angles of a hexagon?",
            720.0,
        );
        close("What is the supplement of a 70 degree angle?", 110.0);
        close("What is the complement of a 35 degree angle?", 55.0);
        close(
            "A cylinder has radius 2 and height 5. What is its volume in terms of pi?",
            20.0,
        );
    }

    #[test]
    fn remainder_and_divisibility() {
        close("What is the remainder when 100 is divided by 7?", 2.0);
        close("What is 100 mod 7?", 2.0);
        close("What is the greatest common divisor of 24 and 36?", 12.0);
        close("What is the least common multiple of 4 and 6?", 12.0);
        close(
            "50 items are packed in boxes of 6. How many full boxes are there?",
            8.0,
        );
        close(
            "50 items are packed in boxes of 6. How many items are left over?",
            2.0,
        );
        close("How many numbers between 1 and 50 are divisible by 7?", 7.0);
        close("How many factors does 36 have?", 9.0);
        close("What is the sum of the digits of 472?", 13.0);
    }

    #[test]
    fn mixtures() {
        close("10 liters of a 20% solution are mixed with 30 liters of a 40% solution. What is the concentration of the mixture?", 35.0);
        close("How many liters of a 10% solution must be added to 20 liters of a 50% solution to get a 30% solution?", 20.0);
        close("Water is added to 10 liters of a 40% solution to get a 25% solution. How much water was added?", 6.0);
    }

    #[test]
    fn interest() {
        close(
            "What is the simple interest on 1000 dollars at 5% per year for 3 years?",
            150.0,
        );
        close("1000 dollars is invested at 10% interest compounded annually for 2 years. What is the total amount?", 1210.0);
        close(
            "500 dollars earns simple interest at 4% for 2 years. How much interest is earned?",
            40.0,
        );
    }

    #[test]
    fn distance_rate_time() {
        close(
            "A car travels at 60 mph for 3 hours. How far does it go?",
            180.0,
        );
        close(
            "A car travels 240 miles at 60 mph. How long does the trip take?",
            4.0,
        );
        close("Two cars are 300 miles apart and drive toward each other at 40 mph and 60 mph. In how many hours do they meet?", 3.0);
        close(
            "A train travels 90 kilometers per hour for 2 hours. What distance does it cover?",
            180.0,
        );
    }

    #[test]
    fn each_per_totals() {
        close(
            "There are 5 boxes with 12 apples in each box. How many apples are there in total?",
            60.0,
        );
        close(
            "Each ticket costs 15 dollars. How much do 4 tickets cost in total?",
            60.0,
        );
        close(
            "48 cookies are shared equally among 6 children. How many cookies does each child get?",
            8.0,
        );
        close("A recipe needs 3 cups of flour per batch. How many cups are needed for 7 batches in total?", 21.0);
        close("6 items cost 18 dollars. What is the cost per item?", 3.0);
    }

    #[test]
    fn change_and_remainder_multistep() {
        close("Sam buys 3 notebooks at $4 each and a pen for $2. He pays with $20. How much change does he get?", 6.0);
        close(
            "An item costs 18 dollars. You pay with 50 dollars. How much change do you get?",
            32.0,
        );
        close("Lena has 100 dollars and buys 3 items at 12 dollars each. How much money does she have left?", 64.0);
        close("A baker starts with 40 rolls, uses 6 for samples and 4 for a display, and sells the remainder for $3 each. How much money does she make?", 90.0);
        close(
            "Jo has 50 apples, gives away 12, then buys 8 more. How many apples does Jo have now?",
            46.0,
        );
        close(
            "A class needs 100 chairs and has 37 chairs. How many more chairs are needed?",
            63.0,
        );
    }

    #[test]
    fn ratios_statistics_and_verbal_algebra() {
        close("The ratio of red to blue pens is 3:5. There are 40 pens in total. How many pens are in the larger part?", 25.0);
        close("What is the mean of 4, 8, 15, and 9?", 9.0);
        close("What is the median of 3, 7, 9, 15, 21?", 9.0);
        close("What is the sum of 17 and 25?", 42.0);
        close("Twice a number plus 5 equals 21. What is the number?", 8.0);
        close(
            "Three times a number minus 4 is 20. What is the number?",
            8.0,
        );
        close("What is (12 + 8) / 4?", 5.0);
        close("Calculate 7 * 8 + 3.", 59.0);
    }

    #[test]
    fn conservative_none() {
        none("");
        none("What is the capital of France?");
        none("Explain why the sky is blue.");
        // Two distinct roots with no selector is ambiguous.
        none("Solve x^2 - 5x + 6 = 0.");
        // No recognisable structure tying the numbers together.
        none("A farmer has 17 fields and 3 barns near a river. Describe the farm.");
        none("Is 144 divisible by 12?");
    }
}
