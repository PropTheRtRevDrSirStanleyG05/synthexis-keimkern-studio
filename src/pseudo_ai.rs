//! Pseudo-AI harness tiers (standalone, no crate deps).
//!
//! Stanley (2026-12-12): add every feasible deterministic / symbolic /
//! classical-ML mechanism that can answer *before* generated AI, keeping
//! reliance on Orion-Synthexis low. Each mechanism answers only when it
//! can do so exactly or above a confidence bar; otherwise it declines
//! (fail-upward) and the cascade escalates. Mechanisms:
//!   symbolic math (parser, functions, percent, gcd/lcm, prime,
//!     factorial, linear solve, polynomial derivative, fraction simplify)
//!   unit + date arithmetic (conversion table, weekday, days-between,
//!     date add/sub, leap year)
//!   grammar/regex-style extraction (email/url/ip/hex/date/number/tag)
//!   template/slot filling, shell/tool macro expansion (never executes)
//!   BM25 search over docs/code, dictionary + knowledge-graph lookup
//!   spellcheck (edit distance) + grammar rules
//!   code oracles: lint checks, formatter, simple type checker,
//!     test-output feedback parser (external tools plug in via trait)
//!   deterministic planners: A* grid path, HTN-style task decomposition
//!   forward-chaining rule engine, ID3 decision tree
//!   compression-based classification (LZ77 length, NCD)
//!   calendar/contacts deterministic lookup
//!   unified-diff patch applier, JSON-schema validator (subset),
//!   citation checker
//!   weighted probabilistic grammars and finite-state text generation
//! Resident bytes are reported honestly; builtins are code+small tables.

use crate::community_knowledge::CommunityKnowledgeStore;
use crate::pseudo_ai_generation_learning::{GenerationMemory, GenerationSource};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct PseudoAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}
fn ans(text: String, confidence: f32, mechanism: &'static str) -> Option<PseudoAnswer> {
    Some(PseudoAnswer {
        text,
        confidence,
        mechanism,
    })
}
pub fn norm(q: &str) -> String {
    q.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.'])
        .to_string()
}
fn words(q: &str) -> Vec<String> {
    norm(q)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}
fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{}", v);
    }
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

// ================= symbolic math =================
#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Id(String),
    Op(char),
}
fn lex_math(s: &str) -> Option<Vec<Tok>> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < cs.len() && cs[i + 1].is_ascii_digit())
        {
            let st = i;
            while i < cs.len() && (cs[i].is_ascii_digit() || cs[i] == '.') {
                i += 1;
            }
            out.push(Tok::Num(cs[st..i].iter().collect::<String>().parse().ok()?));
        } else if c.is_alphabetic() {
            let st = i;
            while i < cs.len() && cs[i].is_alphabetic() {
                i += 1;
            }
            out.push(Tok::Id(cs[st..i].iter().collect::<String>().to_lowercase()));
        } else if "+-*/^%(),!".contains(c) {
            out.push(Tok::Op(c));
            i += 1;
        } else {
            return None;
        }
    }
    Some(out)
}
struct P<'a> {
    t: &'a [Tok],
    i: usize,
}
impl<'a> P<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn expr(&mut self) -> Option<f64> {
        let mut v = self.term()?;
        while matches!(self.peek(), Some(Tok::Op('+')) | Some(Tok::Op('-'))) {
            let op = if self.peek() == Some(&Tok::Op('+')) {
                '+'
            } else {
                '-'
            };
            self.i += 1;
            let r = self.term()?;
            v = if op == '+' { v + r } else { v - r };
        }
        Some(v)
    }
    fn term(&mut self) -> Option<f64> {
        let mut v = self.unary()?;
        loop {
            match self.peek() {
                Some(Tok::Op('*')) => {
                    self.i += 1;
                    v *= self.unary()?;
                }
                Some(Tok::Op('/')) => {
                    self.i += 1;
                    let r = self.unary()?;
                    if r == 0.0 {
                        return None;
                    }
                    v /= r;
                }
                Some(Tok::Op('%')) => {
                    self.i += 1;
                    let r = self.unary()?;
                    if r == 0.0 {
                        return None;
                    }
                    v %= r;
                }
                // implicit multiplication: 2pi, 3(4+1), 2 sqrt(9)
                Some(Tok::Op('(')) | Some(Tok::Id(_)) => {
                    v *= self.unary()?;
                }
                _ => break,
            }
        }
        Some(v)
    }
    fn unary(&mut self) -> Option<f64> {
        match self.peek() {
            Some(Tok::Op('-')) => {
                self.i += 1;
                self.unary().map(|v| -v)
            }
            Some(Tok::Op('+')) => {
                self.i += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }
    fn power(&mut self) -> Option<f64> {
        let base = self.postfix()?;
        if self.peek() == Some(&Tok::Op('^')) {
            self.i += 1;
            let e = self.unary()?; // right-assoc; permits a signed exponent
            Some(base.powf(e))
        } else {
            Some(base)
        }
    }
    fn postfix(&mut self) -> Option<f64> {
        let mut v = self.atom()?;
        while self.peek() == Some(&Tok::Op('!')) {
            self.i += 1;
            if v < 0.0 || v.fract() != 0.0 || v > 170.0 {
                return None;
            }
            v = (1..=(v as u64)).map(|k| k as f64).product();
        }
        Some(v)
    }
    fn atom(&mut self) -> Option<f64> {
        match self.peek()?.clone() {
            Tok::Num(v) => {
                self.i += 1;
                Some(v)
            }
            Tok::Op('(') => {
                self.i += 1;
                let v = self.expr()?;
                if self.peek() == Some(&Tok::Op(')')) {
                    self.i += 1;
                    Some(v)
                } else {
                    None
                }
            }
            Tok::Id(id) => {
                self.i += 1;
                match id.as_str() {
                    "pi" => Some(std::f64::consts::PI),
                    "tau" => Some(std::f64::consts::TAU),
                    "e" => Some(std::f64::consts::E),
                    f => {
                        if self.peek() != Some(&Tok::Op('(')) {
                            return None;
                        }
                        self.i += 1;
                        let mut args = vec![self.expr()?];
                        while self.peek() == Some(&Tok::Op(',')) {
                            self.i += 1;
                            args.push(self.expr()?);
                        }
                        if self.peek() != Some(&Tok::Op(')')) {
                            return None;
                        }
                        self.i += 1;
                        match (f, args.len()) {
                            ("sqrt", 1) if args[0] >= 0.0 => Some(args[0].sqrt()),
                            ("abs", 1) => Some(args[0].abs()),
                            ("ln", 1) if args[0] > 0.0 => Some(args[0].ln()),
                            ("log", 1) if args[0] > 0.0 => Some(args[0].log10()),
                            ("log", 2) if args[0] > 0.0 && args[1] > 0.0 => {
                                Some(args[0].log(args[1]))
                            }
                            ("sin", 1) => Some(args[0].sin()),
                            ("cos", 1) => Some(args[0].cos()),
                            ("tan", 1) => Some(args[0].tan()),
                            ("floor", 1) => Some(args[0].floor()),
                            ("ceil", 1) => Some(args[0].ceil()),
                            ("round", 1) => Some(args[0].round()),
                            ("exp", 1) => Some(args[0].exp()),
                            ("min", _) => args.into_iter().reduce(f64::min),
                            ("max", _) => args.into_iter().reduce(f64::max),
                            _ => None,
                        }
                    }
                }
            }
            _ => None,
        }
    }
}
pub fn eval_math(expr: &str) -> Option<f64> {
    let toks = lex_math(expr)?;
    if toks.is_empty() {
        return None;
    }
    let mut p = P { t: &toks, i: 0 };
    let v = p.expr()?;
    if p.i == toks.len() && v.is_finite() {
        Some(v)
    } else {
        None
    }
}
fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2i64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    true
}
fn math_answer(n: &str) -> Option<PseudoAnswer> {
    // percent: "15% of 200" / "what percent is 30 of 200"
    let t: Vec<&str> = n.split_whitespace().collect();
    if t.len() == 3 && t[0].ends_with('%') && t[1] == "of" {
        if let (Ok(p), Ok(x)) = (
            t[0].trim_end_matches('%').parse::<f64>(),
            t[2].parse::<f64>(),
        ) {
            return ans(fmt_num(p / 100.0 * x), 1.0, "symbolic-math");
        }
    }
    if t.len() == 6 && t[0] == "what" && t[1] == "percent" && t[2] == "is" && t[4] == "of" {
        if let (Ok(a), Ok(b)) = (t[3].parse::<f64>(), t[5].parse::<f64>()) {
            if b != 0.0 {
                return ans(format!("{}%", fmt_num(a / b * 100.0)), 1.0, "symbolic-math");
            }
        }
    }
    // gcd/lcm/prime/factorial/simplify
    for (kw, f) in [("gcd", 0), ("lcm", 1)] {
        if let Some(rest) = n
            .strip_prefix(&format!("{} ", kw))
            .or_else(|| n.strip_prefix(&format!("{}(", kw)))
        {
            let nums: Vec<i64> = rest
                .trim_end_matches(')')
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse().ok())
                .collect();
            if nums.len() >= 2 {
                let g = nums.iter().copied().reduce(gcd)?;
                let v = if f == 0 {
                    g
                } else {
                    nums.iter().copied().reduce(|a, b| a / gcd(a, b) * b)?
                };
                return ans(format!("{}", v), 1.0, "symbolic-math");
            }
        }
    }
    if let Some(rest) = n.strip_prefix("is ").and_then(|r| r.strip_suffix(" prime")) {
        if let Ok(v) = rest.parse::<i64>() {
            return ans(
                if is_prime(v) {
                    "yes".into()
                } else {
                    "no".into()
                },
                1.0,
                "symbolic-math",
            );
        }
    }
    if let Some(rest) = n.strip_prefix("simplify ") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 2 {
            if let (Ok(a), Ok(b)) = (
                parts[0].trim().parse::<i64>(),
                parts[1].trim().parse::<i64>(),
            ) {
                if b != 0 {
                    let g = gcd(a, b).max(1);
                    return ans(format!("{}/{}", a / g, b / g), 1.0, "symbolic-math");
                }
            }
        }
    }
    // linear solve: "solve 2x + 6 = 14" (also "solve for x: ...")
    if let Some(rest) = n
        .strip_prefix("solve for x")
        .map(|r| r.trim_start_matches([':', ' ']))
        .or_else(|| n.strip_prefix("solve "))
    {
        if let Some((lhs, rhs)) = rest.split_once('=') {
            // evaluate lhs at x=0 and x=1 by substitution
            let at = |x: f64| eval_math(&lhs.replace('x', &format!("({})", x)));
            if let (Some(y0), Some(y1), Some(r)) = (at(0.0), at(1.0), eval_math(rhs)) {
                let slope = y1 - y0;
                if slope.abs() > 1e-12 {
                    // verify linearity at x=2 before claiming exactness
                    if let Some(y2) = at(2.0) {
                        if (y2 - (y0 + 2.0 * slope)).abs() < 1e-9 {
                            return ans(
                                format!("x = {}", fmt_num((r - y0) / slope)),
                                1.0,
                                "symbolic-math",
                            );
                        }
                    }
                }
            }
        }
    }
    // polynomial derivative: "derivative of 3x^2 + 2x - 5"
    if let Some(rest) = n.strip_prefix("derivative of ") {
        let s = rest.replace(' ', "").replace('-', "+-");
        let mut terms = Vec::new();
        let mut ok = true;
        for term in s.split('+').filter(|x| !x.is_empty()) {
            if let Some((coef, pow)) = term.split_once("x^") {
                let c: f64 = if coef.is_empty() || coef == "-" {
                    if coef == "-" {
                        -1.0
                    } else {
                        1.0
                    }
                } else {
                    match coef.parse() {
                        Ok(v) => v,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                };
                let p: i64 = match pow.parse() {
                    Ok(v) => v,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                };
                if p == 1 {
                    terms.push(fmt_num(c));
                } else if p != 0 {
                    terms.push(format!("{}x^{}", fmt_num(c * p as f64), p - 1));
                }
            } else if let Some(coef) = term.strip_suffix('x') {
                let c: f64 = if coef.is_empty() {
                    1.0
                } else if coef == "-" {
                    -1.0
                } else {
                    match coef.parse() {
                        Ok(v) => v,
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                };
                terms.push(fmt_num(c));
            } else if term.parse::<f64>().is_err() {
                ok = false;
                break;
            }
        }
        if ok {
            return ans(
                if terms.is_empty() {
                    "0".into()
                } else {
                    terms.join(" + ").replace("+ -", "- ")
                },
                1.0,
                "symbolic-math",
            );
        }
    }
    // general expression
    let stripped = n
        .strip_prefix("what is ")
        .or_else(|| n.strip_prefix("calculate "))
        .or_else(|| n.strip_prefix("compute "))
        .or_else(|| n.strip_prefix("evaluate "))
        .unwrap_or(n);
    if stripped.chars().any(|c| c.is_ascii_digit())
        && stripped
            .chars()
            .all(|c| c.is_alphanumeric() || "+-*/^%().,! ".contains(c))
        && !stripped.chars().any(|c| {
            c.is_alphabetic() && !"sqrtabslnlogincostanfloorceilroundexpminmaxpitaue".contains(c)
        })
    {
        if let Some(v) = eval_math(stripped) {
            // bare number alone is not a question answered
            if stripped.chars().any(|c| "+-*/^%!".contains(c)) || stripped.contains('(') {
                return ans(fmt_num(v), 1.0, "symbolic-math");
            }
        }
    }
    None
}

// ================= units + dates =================
fn unit_factor(u: &str) -> Option<(&'static str, f64)> {
    // (dimension, factor to base) length=m mass=kg time=s data=byte
    Some(match u {
        "mm" => ("len", 0.001),
        "cm" => ("len", 0.01),
        "m" | "meter" | "meters" => ("len", 1.0),
        "km" => ("len", 1000.0),
        "in" | "inch" | "inches" => ("len", 0.0254),
        "ft" | "foot" | "feet" => ("len", 0.3048),
        "yd" | "yard" | "yards" => ("len", 0.9144),
        "mi" | "mile" | "miles" => ("len", 1609.344),
        "g" | "gram" | "grams" => ("mass", 0.001),
        "kg" => ("mass", 1.0),
        "lb" | "lbs" | "pound" | "pounds" => ("mass", 0.45359237),
        "oz" | "ounce" | "ounces" => ("mass", 0.028349523125),
        "t" | "tonne" | "tonnes" => ("mass", 1000.0),
        "ms" => ("time", 0.001),
        "s" | "sec" | "second" | "seconds" => ("time", 1.0),
        "min" | "minute" | "minutes" => ("time", 60.0),
        "h" | "hr" | "hour" | "hours" => ("time", 3600.0),
        "day" | "days" => ("time", 86400.0),
        "week" | "weeks" => ("time", 604800.0),
        "b" | "byte" | "bytes" => ("data", 1.0),
        "kb" => ("data", 1e3),
        "mb" => ("data", 1e6),
        "gb" => ("data", 1e9),
        "tb" => ("data", 1e12),
        "kib" => ("data", 1024.0),
        "mib" => ("data", 1048576.0),
        "gib" => ("data", 1073741824.0),
        "tib" => ("data", 1099511627776.0),
        "l" | "liter" | "liters" | "litre" => ("vol", 1.0),
        "ml" => ("vol", 0.001),
        "gal" | "gallon" | "gallons" => ("vol", 3.785411784),
        _ => return None,
    })
}
fn unit_answer(n: &str) -> Option<PseudoAnswer> {
    let t: Vec<&str> = n.split_whitespace().collect();
    // "convert 5 km to miles" | "5 km in miles" | "how many miles in 5 km"
    let (x, from, to) = if t.len() == 5 && t[0] == "convert" && t[3] == "to" {
        (t[1].parse::<f64>().ok()?, t[2], t[4])
    } else if t.len() == 4 && (t[2] == "in" || t[2] == "to") {
        (t[0].parse::<f64>().ok()?, t[1], t[3])
    } else if t.len() == 6 && t[0] == "how" && t[1] == "many" && t[3] == "in" {
        (t[4].parse::<f64>().ok()?, t[5], t[2])
    } else {
        return None;
    };
    if matches!((from, to), ("c", "f") | ("celsius", "fahrenheit")) {
        return ans(
            format!("{} f", fmt_num(x * 9.0 / 5.0 + 32.0)),
            1.0,
            "unit-date",
        );
    }
    if matches!((from, to), ("f", "c") | ("fahrenheit", "celsius")) {
        return ans(
            format!("{} c", fmt_num((x - 32.0) * 5.0 / 9.0)),
            1.0,
            "unit-date",
        );
    }
    if matches!((from, to), ("c", "k") | ("celsius", "kelvin")) {
        return ans(format!("{} k", fmt_num(x + 273.15)), 1.0, "unit-date");
    }
    if matches!((from, to), ("k", "c") | ("kelvin", "celsius")) {
        return ans(format!("{} c", fmt_num(x - 273.15)), 1.0, "unit-date");
    }
    let (d1, f1) = unit_factor(from)?;
    let (d2, f2) = unit_factor(to)?;
    if d1 != d2 {
        return None;
    }
    ans(format!("{} {}", fmt_num(x * f1 / f2), to), 1.0, "unit-date")
}
// civil date <-> days (Howard Hinnant algorithms)
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = ((m + 9) % 12) as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}
fn parse_date(s: &str) -> Option<(i64, u32, u32)> {
    let p: Vec<&str> = s.trim().split('-').collect();
    if p.len() != 3 {
        return None;
    }
    let (y, m, d) = (
        p[0].parse::<i64>().ok()?,
        p[1].parse::<u32>().ok()?,
        p[2].parse::<u32>().ok()?,
    );
    if !(1..=12).contains(&m) || d == 0 || d > 31 {
        return None;
    }
    // round-trip rejects 2026-02-31 etc.
    if civil_from_days(days_from_civil(y, m, d)) != (y, m, d) {
        return None;
    }
    Some((y, m, d))
}
fn fmt_date((y, m, d): (i64, u32, u32)) -> String {
    format!("{:04}-{:02}-{:02}", y, m, d)
}
fn date_answer(n: &str) -> Option<PseudoAnswer> {
    let t: Vec<&str> = n.split_whitespace().collect();
    // "what day of week is 2026-12-12" / "weekday of 2026-12-12"
    for pat in [
        "what day of week is ",
        "what day of the week is ",
        "weekday of ",
        "what weekday is ",
    ] {
        if let Some(rest) = n.strip_prefix(pat) {
            let (y, m, d) = parse_date(rest)?;
            let wd = (days_from_civil(y, m, d) + 4).rem_euclid(7); // 1970-01-01 Thu
            let name = [
                "Sunday",
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
            ][wd as usize];
            return ans(name.into(), 1.0, "unit-date");
        }
    }
    // "days between 2026-01-01 and 2026-12-12"
    if t.len() == 5 && t[0] == "days" && t[1] == "between" && t[3] == "and" {
        let a = parse_date(t[2])?;
        let b = parse_date(t[4])?;
        let diff = (days_from_civil(b.0, b.1, b.2) - days_from_civil(a.0, a.1, a.2)).abs();
        return ans(format!("{} days", diff), 1.0, "unit-date");
    }
    // "2026-12-12 plus 30 days" / "30 days after 2026-12-12" / minus/before
    let shift = |date_s: &str, days: i64| -> Option<PseudoAnswer> {
        let (y, m, d) = parse_date(date_s)?;
        ans(
            fmt_date(civil_from_days(days_from_civil(y, m, d) + days)),
            1.0,
            "unit-date",
        )
    };
    if t.len() == 4 && (t[1] == "plus" || t[1] == "minus") && t[3] == "days" {
        let k: i64 = t[2].parse().ok()?;
        return shift(t[0], if t[1] == "plus" { k } else { -k });
    }
    if t.len() == 4 && t[1] == "days" && (t[2] == "after" || t[2] == "before") {
        let k: i64 = t[0].parse().ok()?;
        return shift(t[3], if t[2] == "after" { k } else { -k });
    }
    if t.len() == 4 && t[0] == "is" && t[2] == "a" && t[3] == "leap"
        || t.len() == 5 && t[0] == "is" && t[3] == "leap"
    {
        if let Ok(y) = t[1].parse::<i64>() {
            let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
            return ans(
                if leap { "yes".into() } else { "no".into() },
                1.0,
                "unit-date",
            );
        }
    }
    None
}

// ================= extraction (grammar-style scanners) =================
fn scan_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| c.is_whitespace() || ",;()<>\"'".contains(c))
        .map(|s| s.trim_end_matches(['.', '!', '?', ':']).to_string())
        .filter(|s| !s.is_empty())
        .collect()
}
pub fn extract(kind: &str, text: &str) -> Vec<String> {
    let toks = scan_tokens(text);
    match kind {
        "emails" | "email" => toks
            .into_iter()
            .filter(|t| {
                let p: Vec<&str> = t.split('@').collect();
                p.len() == 2
                    && !p[0].is_empty()
                    && p[1].contains('.')
                    && p[1].split('.').all(|s| !s.is_empty())
            })
            .collect(),
        "urls" | "url" | "links" => toks
            .into_iter()
            .filter(|t| {
                t.starts_with("http://") || t.starts_with("https://") || t.starts_with("www.")
            })
            .collect(),
        "ips" | "ip" => toks
            .into_iter()
            .filter(|t| {
                let p: Vec<&str> = t.split('.').collect();
                p.len() == 4
                    && p.iter()
                        .all(|s| s.parse::<u8>().is_ok() && s.chars().all(|c| c.is_ascii_digit()))
            })
            .collect(),
        "hex" | "colors" | "colours" => toks
            .into_iter()
            .filter(|t| {
                t.starts_with('#')
                    && (t.len() == 4 || t.len() == 7)
                    && t[1..].chars().all(|c| c.is_ascii_hexdigit())
            })
            .collect(),
        "dates" | "date" => toks
            .into_iter()
            .filter(|t| parse_date(t).is_some())
            .collect(),
        "numbers" | "number" => toks
            .into_iter()
            .filter(|t| t.parse::<f64>().is_ok())
            .collect(),
        "hashtags" => toks
            .into_iter()
            .filter(|t| t.starts_with('#') && t[1..].chars().any(|c| c.is_alphabetic()))
            .collect(),
        "mentions" => toks
            .into_iter()
            .filter(|t| t.starts_with('@') && t.len() > 1)
            .collect(),
        _ => Vec::new(),
    }
}
fn extract_answer(q: &str, n: &str) -> Option<PseudoAnswer> {
    // "extract emails from: <text>" (payload keeps original case)
    let lower = q.to_lowercase();
    for kind in [
        "emails", "email", "urls", "url", "links", "ips", "ip", "hex", "colors", "colours",
        "dates", "date", "numbers", "number", "hashtags", "mentions",
    ] {
        for pat in [
            format!("extract {} from:", kind),
            format!("extract {} from", kind),
            format!("find {} in:", kind),
            format!("list {} in:", kind),
        ] {
            if lower.starts_with(&pat) {
                let payload = &q[pat.len()..];
                let found = extract(kind, payload);
                return ans(
                    if found.is_empty() {
                        "none found".into()
                    } else {
                        found.join(", ")
                    },
                    1.0,
                    "extraction",
                );
            }
        }
    }
    let _ = n;
    None
}

// ================= BM25 search =================
#[derive(Clone, Debug, Default)]
pub struct Bm25 {
    docs: Vec<String>,
    tf: Vec<HashMap<String, usize>>,
    df: HashMap<String, usize>,
    avg_len: f32,
}
impl Bm25 {
    pub fn add(&mut self, doc: &str) {
        let toks = words(doc);
        let mut tf: HashMap<String, usize> = HashMap::new();
        for t in &toks {
            *tf.entry(t.clone()).or_insert(0) += 1;
        }
        for k in tf.keys() {
            *self.df.entry(k.clone()).or_insert(0) += 1;
        }
        self.docs.push(doc.to_string());
        self.tf.push(tf);
        let total: usize = self.tf.iter().map(|m| m.values().sum::<usize>()).sum();
        self.avg_len = total as f32 / self.docs.len().max(1) as f32;
    }
    pub fn search(&self, q: &str) -> Vec<(usize, f32)> {
        let (k1, b) = (1.5f32, 0.75f32);
        let n_docs = self.docs.len() as f32;
        let mut scores: Vec<(usize, f32)> = self
            .tf
            .iter()
            .enumerate()
            .map(|(i, tf)| {
                let len: usize = tf.values().sum();
                let score: f32 = words(q)
                    .iter()
                    .map(|w| {
                        let f = *tf.get(w).unwrap_or(&0) as f32;
                        if f == 0.0 {
                            return 0.0;
                        }
                        let df = *self.df.get(w).unwrap_or(&0) as f32;
                        let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
                        idf * f * (k1 + 1.0)
                            / (f + k1 * (1.0 - b + b * len as f32 / self.avg_len.max(1.0)))
                    })
                    .sum();
                (i, score)
            })
            .filter(|(_, s)| *s > 0.0)
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores
    }
    pub fn bytes(&self) -> usize {
        self.docs.iter().map(|d| d.len()).sum::<usize>()
            + self.df.iter().map(|(k, _)| k.len() + 24).sum::<usize>()
            + self
                .tf
                .iter()
                .flat_map(|m| m.keys())
                .map(|k| k.len() + 24)
                .sum::<usize>()
    }
}

// ================= spell + grammar =================
fn edit_distance(a: &str, b: &str) -> usize {
    // Damerau-Levenshtein (adjacent transposition costs 1)
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 0..=a.len() {
        d[i][0] = i;
    }
    for j in 0..=b.len() {
        d[0][j] = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            d[i][j] = (d[i - 1][j] + 1)
                .min(d[i][j - 1] + 1)
                .min(d[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
            }
        }
    }
    d[a.len()][b.len()]
}
pub fn grammar_fix(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for w in text.split_whitespace() {
        // doubled word removal
        if out.last().map(|p: &String| p.to_lowercase()) == Some(w.to_lowercase())
            && w.chars().all(|c| c.is_alphabetic())
        {
            continue;
        }
        out.push(w.to_string());
    }
    let mut s = out.join(" ");
    // a/an agreement
    for (bad, good) in [
        (" a apple", " an apple"),
        (" a hour", " an hour"),
        (" a honest", " an honest"),
        (" an university", " a university"),
        (" an user", " a user"),
        (" an one", " a one"),
    ] {
        s = s.replace(bad, good);
    }
    // spacing before punctuation, capitalize sentence start
    for p in [",", ".", "!", "?", ";", ":"] {
        s = s.replace(&format!(" {}", p), p);
    }
    let mut cs: Vec<char> = s.chars().collect();
    if let Some(c) = cs.first_mut() {
        *c = c.to_uppercase().next().unwrap_or(*c);
    }
    for i in 1..cs.len() {
        if cs[i - 1] == ' ' && i >= 2 && ".!?".contains(cs[i - 2]) {
            cs[i] = cs[i].to_uppercase().next().unwrap_or(cs[i]);
        }
    }
    cs.into_iter().collect()
}

// ================= code oracles =================
/// External deterministic tools (rustc, formatters, linters, type
/// checkers, test runners) plug in here; the harness never executes
/// shell itself — sandbox.rs owns execution, this is the verdict shape.
pub trait CodeOracle {
    fn check(&mut self, code: &str) -> Vec<String>; // issues; empty = clean
    fn name(&self) -> &'static str;
}
pub fn lint_code(code: &str) -> Vec<String> {
    let mut issues = Vec::new();
    let mut stack: Vec<(char, usize)> = Vec::new();
    let (mut in_str, mut esc) = (false, false);
    for (ln, line) in code.lines().enumerate() {
        if line.ends_with(char::is_whitespace) && !line.trim().is_empty() {
            issues.push(format!("line {}: trailing whitespace", ln + 1));
        }
        if line.len() > 100 {
            issues.push(format!("line {}: over 100 chars ({})", ln + 1, line.len()));
        }
        if line.contains("\t") && line.contains("    ") {
            issues.push(format!("line {}: mixed tabs and spaces", ln + 1));
        }
        for c in line.chars() {
            if esc {
                esc = false;
                continue;
            }
            if c == '\\' && in_str {
                esc = true;
                continue;
            }
            if c == '"' {
                in_str = !in_str;
                continue;
            }
            if in_str {
                continue;
            }
            match c {
                '(' | '[' | '{' => stack.push((c, ln + 1)),
                ')' | ']' | '}' => {
                    let want = match c {
                        ')' => '(',
                        ']' => '[',
                        _ => '{',
                    };
                    match stack.pop() {
                        Some((o, _)) if o == want => {}
                        _ => issues.push(format!("line {}: unmatched '{}'", ln + 1, c)),
                    }
                }
                _ => {}
            }
        }
    }
    for (o, ln) in stack {
        issues.push(format!("line {}: unclosed '{}'", ln, o));
    }
    issues
}
pub fn format_code(code: &str) -> String {
    // brace-indent formatter (C-family/Rust shape), 4-space levels
    let mut depth = 0i32;
    let mut out = Vec::new();
    for raw in code.lines() {
        let line = raw.trim();
        if line.is_empty() {
            out.push(String::new());
            continue;
        }
        if line.starts_with('}') {
            depth = (depth - 1).max(0);
        }
        out.push(format!("{}{}", "    ".repeat(depth as usize), line));
        let opens = line.matches('{').count() as i32;
        let closes = line.matches('}').count() as i32;
        depth = (depth + opens - closes + if line.starts_with('}') { 1 } else { 0 }).max(0);
        // net above double-counts leading '}': recompute simply
        // (depth already adjusted for the leading close in indent)
    }
    out.join("\n")
}
pub fn typecheck_simple(code: &str) -> Vec<String> {
    // let x: i32 = "text"; / let x: bool = 3; style mismatches
    let mut issues = Vec::new();
    for (ln, line) in code.lines().enumerate() {
        let l = line.trim().trim_end_matches(';');
        if let Some(rest) = l.strip_prefix("let ") {
            if let Some((decl, value)) = rest.split_once('=') {
                if let Some((_, ty)) = decl.split_once(':') {
                    let ty = ty.trim();
                    let v = value.trim();
                    let kind = if v.starts_with('"') {
                        "str"
                    } else if v == "true" || v == "false" {
                        "bool"
                    } else if v.parse::<i64>().is_ok() {
                        "int"
                    } else if v.parse::<f64>().is_ok() {
                        "float"
                    } else {
                        "expr"
                    };
                    let ok = match (ty, kind) {
                        ("i32" | "i64" | "u32" | "u64" | "usize" | "isize", "int") => true,
                        ("f32" | "f64", "int" | "float") => true,
                        ("bool", "bool") => true,
                        ("&str" | "String" | "str", "str") => true,
                        (_, "expr") => true,
                        _ => false,
                    };
                    if !ok {
                        issues.push(format!(
                            "line {}: type mismatch, {} is not {}",
                            ln + 1,
                            kind,
                            ty
                        ));
                    }
                }
            }
        }
    }
    issues
}
pub fn parse_test_output(text: &str) -> Option<String> {
    // cargo-test / generic shapes: "N passed; M failed", "FAILED name"
    let n = text.to_lowercase();
    let grab = |kw: &str| -> Option<usize> {
        let pos = n.find(kw)?;
        n[..pos].split_whitespace().last()?.parse().ok()
    };
    let passed = grab(" passed")?;
    let failed = grab(" failed").unwrap_or(0);
    let first_fail = text
        .lines()
        .find(|l| l.to_lowercase().contains("failed") && l.contains("..."))
        .map(|l| l.trim().to_string());
    Some(format!(
        "{} passed, {} failed{}",
        passed,
        failed,
        first_fail
            .map(|f| format!("; first failure: {}", f))
            .unwrap_or_default()
    ))
}

// ================= planners =================
pub fn astar_grid(
    w: usize,
    h: usize,
    start: (usize, usize),
    goal: (usize, usize),
    walls: &HashSet<(usize, usize)>,
) -> Option<Vec<(usize, usize)>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let heur = |p: (usize, usize)| (p.0.abs_diff(goal.0) + p.1.abs_diff(goal.1)) as i64;
    let mut open = BinaryHeap::new();
    let mut g: HashMap<(usize, usize), i64> = HashMap::new();
    let mut came: HashMap<(usize, usize), (usize, usize)> = HashMap::new();
    g.insert(start, 0);
    open.push((Reverse(heur(start)), start));
    while let Some((_, cur)) = open.pop() {
        if cur == goal {
            let mut path = vec![cur];
            let mut c = cur;
            while let Some(&p) = came.get(&c) {
                path.push(p);
                c = p;
            }
            path.reverse();
            return Some(path);
        }
        let gc = *g.get(&cur).unwrap_or(&i64::MAX);
        for (dx, dy) in [(1i64, 0), (-1, 0), (0, 1), (0, -1)] {
            let nx = cur.0 as i64 + dx;
            let ny = cur.1 as i64 + dy;
            if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                continue;
            }
            let nb = (nx as usize, ny as usize);
            if walls.contains(&nb) {
                continue;
            }
            if gc + 1 < *g.get(&nb).unwrap_or(&i64::MAX) {
                g.insert(nb, gc + 1);
                came.insert(nb, cur);
                open.push((Reverse(gc + 1 + heur(nb)), nb));
            }
        }
    }
    None
}
fn planner_answer(n: &str) -> Option<PseudoAnswer> {
    // "path 5x5 start 0,0 goal 4,4 walls 1,1 2,2"
    if n.starts_with("path ") {
        let t: Vec<&str> = n.split_whitespace().collect();
        let dims: Vec<&str> = t.get(1)?.split('x').collect();
        let (w, h) = (
            dims[0].parse::<usize>().ok()?,
            dims[1].parse::<usize>().ok()?,
        );
        let coord = |s: &str| -> Option<(usize, usize)> {
            let p: Vec<&str> = s.split(',').collect();
            Some((p[0].parse().ok()?, p[1].parse().ok()?))
        };
        let (mut start, mut goal, mut walls) = (None, None, HashSet::new());
        let mut i = 2;
        while i < t.len() {
            match t[i] {
                "start" => {
                    start = coord(t.get(i + 1)?);
                    i += 2;
                }
                "goal" => {
                    goal = coord(t.get(i + 1)?);
                    i += 2;
                }
                "walls" => {
                    i += 1;
                    while i < t.len() && t[i].contains(',') {
                        if let Some(c) = coord(t[i]) {
                            walls.insert(c);
                        }
                        i += 1;
                    }
                }
                _ => i += 1,
            }
        }
        let path = astar_grid(w, h, start?, goal?, &walls)?;
        let s: Vec<String> = path.iter().map(|(x, y)| format!("{},{}", x, y)).collect();
        return ans(
            format!("{} steps: {}", path.len() - 1, s.join(" -> ")),
            1.0,
            "planner-astar",
        );
    }
    // HTN-style decomposition templates
    for (kw, steps) in [
        ("deploy", "1. run tests 2. build release 3. tag version 4. publish artifact 5. verify health 6. announce"),
        ("backup", "1. snapshot data 2. compress 3. checksum 4. copy offsite 5. verify restore"),
        ("migrate", "1. backup 2. dry-run migration 3. apply 4. verify counts 5. rollback plan ready"),
        ("release", "1. changelog 2. version bump 3. tests green 4. build artifacts 5. publish 6. verify downloads"),
    ] {
        if n.starts_with(&format!("plan {} ", kw)) || n == format!("plan {}", kw)
            || n.starts_with(&format!("how to {}", kw)) {
            return ans(steps.into(), 0.9, "planner-htn");
        }
    }
    None
}

// ================= rule engine + decision tree + compression =================
#[derive(Clone, Debug, Default)]
pub struct RuleEngine {
    pub facts: HashSet<String>,
    pub rules: Vec<(Vec<String>, String)>,
}
impl RuleEngine {
    pub fn derive(&self) -> HashSet<String> {
        let mut known = self.facts.clone();
        loop {
            let mut grew = false;
            for (conds, concl) in &self.rules {
                if !known.contains(concl) && conds.iter().all(|c| known.contains(c)) {
                    known.insert(concl.clone());
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        known
    }
}
#[derive(Clone, Debug)]
pub enum Tree {
    Leaf(String),
    Split {
        feature: usize,
        value: String,
        yes: Box<Tree>,
        no: Box<Tree>,
    },
}
pub fn train_tree(rows: &[(Vec<String>, String)], depth: usize) -> Tree {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (_, l) in rows {
        *counts.entry(l.as_str()).or_insert(0) += 1;
    }
    let majority = counts
        .iter()
        .max_by_key(|(_, &c)| c)
        .map(|(l, _)| l.to_string())
        .unwrap_or_default();
    if counts.len() <= 1 || depth == 0 || rows.is_empty() {
        return Tree::Leaf(majority);
    }
    let entropy = |rs: &[(Vec<String>, String)]| -> f64 {
        let mut c: HashMap<&str, usize> = HashMap::new();
        for (_, l) in rs {
            *c.entry(l.as_str()).or_insert(0) += 1;
        }
        c.values()
            .map(|&k| {
                let p = k as f64 / rs.len() as f64;
                -p * p.log2()
            })
            .sum()
    };
    let base = entropy(rows);
    let nfeat = rows[0].0.len();
    let (mut best_gain, mut best) = (0.0f64, None);
    for f in 0..nfeat {
        let mut vals: Vec<&str> = rows.iter().map(|r| r.0[f].as_str()).collect();
        vals.sort();
        vals.dedup();
        for v in vals {
            let (yes, no): (Vec<_>, Vec<_>) = rows.iter().cloned().partition(|r| r.0[f] == v);
            if yes.is_empty() || no.is_empty() {
                continue;
            }
            let gain = base
                - (yes.len() as f64 * entropy(&yes) + no.len() as f64 * entropy(&no))
                    / rows.len() as f64;
            if gain > best_gain {
                best_gain = gain;
                best = Some((f, v.to_string(), yes, no));
            }
        }
    }
    match best {
        None => Tree::Leaf(majority),
        Some((f, v, yes, no)) => Tree::Split {
            feature: f,
            value: v,
            yes: Box::new(train_tree(&yes, depth - 1)),
            no: Box::new(train_tree(&no, depth - 1)),
        },
    }
}
impl Tree {
    pub fn classify(&self, features: &[String]) -> &str {
        match self {
            Tree::Leaf(l) => l,
            Tree::Split {
                feature,
                value,
                yes,
                no,
            } => {
                if features.get(*feature) == Some(value) {
                    yes.classify(features)
                } else {
                    no.classify(features)
                }
            }
        }
    }
    pub fn nodes(&self) -> usize {
        match self {
            Tree::Leaf(_) => 1,
            Tree::Split { yes, no, .. } => 1 + yes.nodes() + no.nodes(),
        }
    }
}
/// Greedy LZ77 compressed length (bytes): literal=2, match=3.
pub fn lz_len(data: &[u8]) -> usize {
    let mut i = 0;
    let mut out = 0;
    while i < data.len() {
        let (mut best_len, mut best_off) = (0usize, 0usize);
        let start = i.saturating_sub(4096);
        for j in start..i {
            let mut l = 0;
            while i + l < data.len() && l < 18 && data[j + l % (i - j).max(1)] == data[i + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_off = i - j;
            }
        }
        let _ = best_off;
        if best_len >= 3 {
            out += 3;
            i += best_len;
        } else {
            out += 2;
            i += 1;
        }
    }
    out
}
pub fn ncd(a: &[u8], b: &[u8]) -> f32 {
    let (ca, cb) = (lz_len(a), lz_len(b));
    let mut ab = a.to_vec();
    ab.extend_from_slice(b);
    let cab = lz_len(&ab);
    (cab as f32 - ca.min(cb) as f32) / ca.max(cb).max(1) as f32
}

// ================= JSON parse + schema validate =================
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}
impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "boolean",
            Json::Num(_) => "number",
            Json::Str(_) => "string",
            Json::Arr(_) => "array",
            Json::Obj(_) => "object",
        }
    }
}
pub fn parse_json(s: &str) -> Option<Json> {
    let cs: Vec<char> = s.chars().collect();
    fn ws(cs: &[char], i: &mut usize) {
        while *i < cs.len() && cs[*i].is_whitespace() {
            *i += 1;
        }
    }
    fn value(cs: &[char], i: &mut usize) -> Option<Json> {
        ws(cs, i);
        match *cs.get(*i)? {
            '{' => {
                *i += 1;
                let mut obj = Vec::new();
                ws(cs, i);
                if cs.get(*i) == Some(&'}') {
                    *i += 1;
                    return Some(Json::Obj(obj));
                }
                loop {
                    let k = match value(cs, i)? {
                        Json::Str(s) => s,
                        _ => return None,
                    };
                    ws(cs, i);
                    if cs.get(*i) != Some(&':') {
                        return None;
                    }
                    *i += 1;
                    let v = value(cs, i)?;
                    obj.push((k, v));
                    ws(cs, i);
                    match cs.get(*i) {
                        Some(',') => {
                            *i += 1;
                        }
                        Some('}') => {
                            *i += 1;
                            return Some(Json::Obj(obj));
                        }
                        _ => return None,
                    }
                }
            }
            '[' => {
                *i += 1;
                let mut arr = Vec::new();
                ws(cs, i);
                if cs.get(*i) == Some(&']') {
                    *i += 1;
                    return Some(Json::Arr(arr));
                }
                loop {
                    arr.push(value(cs, i)?);
                    ws(cs, i);
                    match cs.get(*i) {
                        Some(',') => {
                            *i += 1;
                        }
                        Some(']') => {
                            *i += 1;
                            return Some(Json::Arr(arr));
                        }
                        _ => return None,
                    }
                }
            }
            '"' => {
                *i += 1;
                let mut out = String::new();
                loop {
                    match *cs.get(*i)? {
                        '"' => {
                            *i += 1;
                            return Some(Json::Str(out));
                        }
                        '\\' => {
                            *i += 1;
                            match *cs.get(*i)? {
                                'n' => out.push('\n'),
                                't' => out.push('\t'),
                                'r' => out.push('\r'),
                                '"' => out.push('"'),
                                '\\' => out.push('\\'),
                                '/' => out.push('/'),
                                'u' => {
                                    let hex: String = cs.get(*i + 1..*i + 5)?.iter().collect();
                                    out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                                    *i += 4;
                                }
                                _ => return None,
                            }
                            *i += 1;
                        }
                        c => {
                            out.push(c);
                            *i += 1;
                        }
                    }
                }
            }
            't' => {
                if cs[*i..].starts_with(&['t', 'r', 'u', 'e']) {
                    *i += 4;
                    Some(Json::Bool(true))
                } else {
                    None
                }
            }
            'f' => {
                if cs[*i..].starts_with(&['f', 'a', 'l', 's', 'e']) {
                    *i += 5;
                    Some(Json::Bool(false))
                } else {
                    None
                }
            }
            'n' => {
                if cs[*i..].starts_with(&['n', 'u', 'l', 'l']) {
                    *i += 4;
                    Some(Json::Null)
                } else {
                    None
                }
            }
            _ => {
                let st = *i;
                while *i < cs.len() && "-+0123456789.eE".contains(cs[*i]) {
                    *i += 1;
                }
                if st == *i {
                    return None;
                }
                cs[st..*i]
                    .iter()
                    .collect::<String>()
                    .parse::<f64>()
                    .ok()
                    .map(Json::Num)
            }
        }
    }
    let mut i = 0;
    let v = value(&cs, &mut i)?;
    ws(&cs, &mut i);
    if i == cs.len() {
        Some(v)
    } else {
        None
    }
}
/// JSON-schema subset: type, required, properties, items, enum,
/// minimum/maximum, minLength, minItems. Returns violation list.
pub fn validate_schema(value: &Json, schema: &Json, path: &str) -> Vec<String> {
    let mut errs = Vec::new();
    if let Some(Json::Str(ty)) = schema.get("type") {
        let ok = value.type_name() == ty
            || (ty == "integer" && matches!(value, Json::Num(v) if v.fract() == 0.0));
        if !ok {
            errs.push(format!(
                "{}: expected {}, got {}",
                path,
                ty,
                value.type_name()
            ));
            return errs;
        }
    }
    if let Some(Json::Arr(opts)) = schema.get("enum") {
        if !opts.contains(value) {
            errs.push(format!("{}: not in enum", path));
        }
    }
    match value {
        Json::Num(v) => {
            if let Some(Json::Num(min)) = schema.get("minimum") {
                if v < min {
                    errs.push(format!("{}: {} < minimum {}", path, v, min));
                }
            }
            if let Some(Json::Num(max)) = schema.get("maximum") {
                if v > max {
                    errs.push(format!("{}: {} > maximum {}", path, v, max));
                }
            }
        }
        Json::Str(s) => {
            if let Some(Json::Num(min)) = schema.get("minLength") {
                if (s.chars().count() as f64) < *min {
                    errs.push(format!("{}: shorter than minLength {}", path, min));
                }
            }
        }
        Json::Arr(items) => {
            if let Some(Json::Num(min)) = schema.get("minItems") {
                if (items.len() as f64) < *min {
                    errs.push(format!("{}: fewer than minItems {}", path, min));
                }
            }
            if let Some(sub) = schema.get("items") {
                for (i, it) in items.iter().enumerate() {
                    errs.extend(validate_schema(it, sub, &format!("{}[{}]", path, i)));
                }
            }
        }
        Json::Obj(_) => {
            if let Some(Json::Arr(req)) = schema.get("required") {
                for r in req {
                    if let Json::Str(k) = r {
                        if value.get(k).is_none() {
                            errs.push(format!("{}: missing required '{}'", path, k));
                        }
                    }
                }
            }
            if let Some(Json::Obj(props)) = schema.get("properties") {
                for (k, sub) in props {
                    if let Some(v) = value.get(k) {
                        errs.extend(validate_schema(v, sub, &format!("{}.{}", path, k)));
                    }
                }
            }
        }
        _ => {}
    }
    errs
}

// ================= diff/patch + citations =================
/// Apply a unified diff (single/multi hunk, context verified) to text.
pub fn apply_patch(original: &str, patch: &str) -> Result<String, String> {
    let orig: Vec<&str> = original.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut pos = 0usize; // next original line index consumed
    let mut lines = patch.lines().peekable();
    while let Some(line) = lines.next() {
        if line.starts_with("---") || line.starts_with("+++") {
            continue;
        }
        if let Some(rest) = line.strip_prefix("@@") {
            // @@ -a,b +c,d @@
            let parts: Vec<&str> = rest.split_whitespace().collect();
            let a = parts
                .first()
                .ok_or("bad hunk header")?
                .trim_start_matches('-')
                .split(',')
                .next()
                .ok_or("bad hunk")?
                .parse::<usize>()
                .map_err(|_| "bad hunk start")?;
            let start = a.saturating_sub(1);
            if start < pos {
                return Err("overlapping hunks".into());
            }
            while pos < start && pos < orig.len() {
                out.push(orig[pos].to_string());
                pos += 1;
            }
            continue;
        }
        match line.chars().next() {
            Some(' ') => {
                let want = &line[1..];
                if orig.get(pos) != Some(&want) {
                    return Err(format!("context mismatch at line {}", pos + 1));
                }
                out.push(want.to_string());
                pos += 1;
            }
            Some('-') => {
                if orig.get(pos) != Some(&&line[1..]) {
                    return Err(format!("removal mismatch at line {}", pos + 1));
                }
                pos += 1;
            }
            Some('+') => out.push(line[1..].to_string()),
            _ => {}
        }
    }
    while pos < orig.len() {
        out.push(orig[pos].to_string());
        pos += 1;
    }
    Ok(out.join("\n"))
}
pub fn check_citations(text: &str) -> Vec<String> {
    let (body, refs) = match text.split_once("References:") {
        Some((b, r)) => (b, r),
        None => (text, ""),
    };
    let cited: HashSet<usize> = scan_tokens(body)
        .iter()
        .filter_map(|t| {
            t.trim_matches(|c| c == '[' || c == ']')
                .parse::<usize>()
                .ok()
                .filter(|_| t.starts_with('['))
        })
        .collect();
    let listed: HashSet<usize> = refs
        .lines()
        .filter_map(|l| {
            l.trim()
                .strip_prefix('[')
                .and_then(|r| r.split(']').next())
                .and_then(|n| n.parse::<usize>().ok())
        })
        .collect();
    let mut issues = Vec::new();
    for c in &cited {
        if !listed.contains(c) {
            issues.push(format!("[{}] cited but not in references", c));
        }
    }
    for r in &listed {
        if !cited.contains(r) {
            issues.push(format!("[{}] listed but never cited", r));
        }
    }
    if cited.is_empty() {
        issues.push("no citations found".into());
    }
    issues.sort();
    issues
}

// ================= engine =================

// ================= coding focus layer =================
// Stanley, 2026-12-12 conv+coding focus: broader-language code
// templates, extractive explain-code, debug/error diagnosis,
// refactor transforms, test generation, concept explanations,
// git/sql/bash/regex cheats. Deterministic; novel design declines.
#[path = "pseudo_ai_coding_tasks.rs"]
mod coding_tasks;

fn detect_lang(n: &str) -> Option<&'static str> {
    // order matters: typescript before javascript-ish, c++ before c
    for (pat, lang) in [
        ("gdevelop", "gdevelop"),
        ("gdscript", "gdscript"),
        ("godot", "gdscript"),
        ("typescript", "typescript"),
        ("javascript", "javascript"),
        (" js ", "javascript"),
        ("node.js", "javascript"),
        ("python", "python"),
        ("rust", "rust"),
        ("golang", "go"),
        (" in go", "go"),
        ("go function", "go"),
        ("go code", "go"),
        ("java", "java"),
        ("c++", "cpp"),
        ("cpp", "cpp"),
        ("c#", "csharp"),
        ("csharp", "csharp"),
        (" c function", "c"),
        (" c code", "c"),
        ("c language", "c"),
        ("ruby", "ruby"),
        ("php", "php"),
        ("swift", "swift"),
        ("kotlin", "kotlin"),
        ("bash", "bash"),
        ("shell script", "bash"),
        ("sql", "sql"),
        ("html", "html"),
        ("css", "css"),
    ] {
        if n.contains(pat) {
            return Some(lang);
        }
    }
    None
}

/// (task key, per-language code) — core tasks across languages.
fn code_template(task: &str, lang: &str) -> Option<&'static str> {
    let t: &[(&str, &[(&str, &str)])] = &[
        ("html_form", &[
            ("html", "<!doctype html>\n<html lang=\"en\">\n<head>\n  <meta charset=\"utf-8\">\n  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n  <title>Contact</title>\n</head>\n<body>\n  <main>\n    <h1>Contact us</h1>\n    <form action=\"/contact\" method=\"post\">\n      <label for=\"email\">Email</label>\n      <input id=\"email\" name=\"email\" type=\"email\" autocomplete=\"email\" required>\n      <button type=\"submit\">Send</button>\n    </form>\n  </main>\n</body>\n</html>"),
        ]),
        ("css_center", &[
            ("css", ".container {\n  display: grid;\n  place-items: center;\n  min-height: 100vh;\n}"),
        ]),
        ("collect_coin", &[
            ("gdevelop", "GDevelop event-sheet recipe (create this in the Events editor):\nEvent\n  Condition: Collision between Player and Coin\n  Actions:\n    - Add 1 to the scene variable Score\n    - Delete the Coin object"),
        ]),
        ("hello", &[
            ("python", "print(\"Hello, world!\")"),
            ("javascript", "console.log(\"Hello, world!\");"),
            ("typescript", "console.log(\"Hello, world!\");"),
            ("rust", "fn main() {\n    println!(\"Hello, world!\");\n}"),
            ("gdscript", "extends Node\n\nfunc _ready() -> void:\n\tprint(\"Hello, world!\")"),
            ("gdevelop", "GDevelop event-sheet recipe (create this in the Events editor):\nEvent\n  Condition: At the beginning of the scene\n  Action: For the Text object, use Modify the text and set it to \"Hello, world!\""),
            ("go", "package main\n\nimport \"fmt\"\n\nfunc main() {\n    fmt.Println(\"Hello, world!\")\n}"),
            ("java", "public class Main {\n    public static void main(String[] args) {\n        System.out.println(\"Hello, world!\");\n    }\n}"),
            ("cpp", "#include <iostream>\n\nint main() {\n    std::cout << \"Hello, world!\\n\";\n    return 0;\n}"),
            ("csharp", "using System;\n\nclass Program {\n    static void Main() {\n        Console.WriteLine(\"Hello, world!\");\n    }\n}"),
            ("ruby", "puts \"Hello, world!\""),
            ("php", "<?php\necho \"Hello, world!\\n\";"),
            ("swift", "print(\"Hello, world!\")"),
            ("kotlin", "fun main() {\n    println(\"Hello, world!\")\n}"),
            ("bash", "echo \"Hello, world!\""),
            ("html", "<!DOCTYPE html>\n<html>\n<head><title>Hello</title></head>\n<body><h1>Hello, world!</h1></body>\n</html>"),
        ]),
        ("add", &[
            ("python", "def add(a, b):\n    return a + b"),
            ("javascript", "function add(a, b) {\n  return a + b;\n}"),
            ("typescript", "function add(a: number, b: number): number {\n  return a + b;\n}"),
            ("rust", "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}"),
            ("gdscript", "func add(a: int, b: int) -> int:\n\treturn a + b"),
            ("gdevelop", "JavaScript Code event snippet:\nfunction add(a, b) {\n  return a + b;\n}"),
            ("go", "func add(a int, b int) int {\n    return a + b\n}"),
            ("java", "static int add(int a, int b) {\n    return a + b;\n}"),
            ("cpp", "int add(int a, int b) {\n    return a + b;\n}"),
            ("csharp", "static int Add(int a, int b) {\n    return a + b;\n}"),
            ("ruby", "def add(a, b)\n  a + b\nend"),
            ("php", "function add($a, $b) {\n    return $a + $b;\n}"),
            ("swift", "func add(_ a: Int, _ b: Int) -> Int {\n    return a + b\n}"),
            ("kotlin", "fun add(a: Int, b: Int): Int {\n    return a + b\n}"),
        ]),
        ("factorial", &[
            ("python", "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result"),
            ("javascript", "function factorial(n) {\n  let result = 1;\n  for (let i = 2; i <= n; i++) result *= i;\n  return result;\n}"),
            ("typescript", "function factorial(n: number): number {\n  let result = 1;\n  for (let i = 2; i <= n; i++) result *= i;\n  return result;\n}"),
            ("rust", "fn factorial(n: u64) -> u64 {\n    (1..=n).product()\n}"),
            ("gdscript", "func factorial(n: int) -> int:\n\tassert(n >= 0)\n\tvar result := 1\n\tfor i in range(2, n + 1):\n\t\tresult *= i\n\treturn result"),
            ("go", "func factorial(n int) int {\n    result := 1\n    for i := 2; i <= n; i++ {\n        result *= i\n    }\n    return result\n}"),
            ("java", "static long factorial(int n) {\n    long result = 1;\n    for (int i = 2; i <= n; i++) result *= i;\n    return result;\n}"),
            ("cpp", "long long factorial(int n) {\n    long long result = 1;\n    for (int i = 2; i <= n; i++) result *= i;\n    return result;\n}"),
            ("ruby", "def factorial(n)\n  (1..n).reduce(1, :*)\nend"),
            ("php", "function factorial($n) {\n    $result = 1;\n    for ($i = 2; $i <= $n; $i++) $result *= $i;\n    return $result;\n}"),
            ("swift", "func factorial(_ n: Int) -> Int {\n    return (1...max(n, 1)).reduce(1, *)\n}"),
            ("kotlin", "fun factorial(n: Int): Long {\n    var result = 1L\n    for (i in 2..n) result *= i\n    return result\n}"),
        ]),
        ("fibonacci", &[
            ("python", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
            ("javascript", "function fib(n) {\n  let a = 0, b = 1;\n  for (let i = 0; i < n; i++) [a, b] = [b, a + b];\n  return a;\n}"),
            ("rust", "fn fib(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n { let t = a + b; a = b; b = t; }\n    a\n}"),
            ("gdscript", "func fib(n: int) -> int:\n\tvar a := 0\n\tvar b := 1\n\tfor _i in range(n):\n\t\tvar next := a + b\n\t\ta = b\n\t\tb = next\n\treturn a"),
            ("go", "func fib(n int) int {\n    a, b := 0, 1\n    for i := 0; i < n; i++ { a, b = b, a+b }\n    return a\n}"),
            ("java", "static long fib(int n) {\n    long a = 0, b = 1;\n    for (int i = 0; i < n; i++) { long t = a + b; a = b; b = t; }\n    return a;\n}"),
            ("kotlin", "fun fib(n: Int): Long {\n    var a = 0L; var b = 1L\n    repeat(n) { val t = a + b; a = b; b = t }\n    return a\n}"),
        ]),
        ("reverse_string", &[
            ("python", "def reverse_string(s):\n    return s[::-1]"),
            ("javascript", "function reverseString(s) {\n  return s.split(\"\").reverse().join(\"\");\n}"),
            ("typescript", "function reverseString(s: string): string {\n  return s.split(\"\").reverse().join(\"\");\n}"),
            ("rust", "fn reverse_string(s: &str) -> String {\n    s.chars().rev().collect()\n}"),
            ("gdscript", "func reverse_string(text: String) -> String:\n\treturn text.reverse()"),
            ("go", "func reverseString(s string) string {\n    r := []rune(s)\n    for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {\n        r[i], r[j] = r[j], r[i]\n    }\n    return string(r)\n}"),
            ("java", "static String reverseString(String s) {\n    return new StringBuilder(s).reverse().toString();\n}"),
            ("cpp", "std::string reverseString(std::string s) {\n    std::reverse(s.begin(), s.end());\n    return s;\n}"),
            ("ruby", "def reverse_string(s)\n  s.reverse\nend"),
            ("php", "function reverseString($s) {\n    return strrev($s);\n}"),
            ("swift", "func reverseString(_ s: String) -> String {\n    return String(s.reversed())\n}"),
            ("kotlin", "fun reverseString(s: String): String {\n    return s.reversed()\n}"),
        ]),
        ("palindrome", &[
            ("python", "def is_palindrome(s):\n    return s == s[::-1]"),
            ("javascript", "function isPalindrome(s) {\n  return s === s.split(\"\").reverse().join(\"\");\n}"),
            ("rust", "fn is_palindrome(s: &str) -> bool {\n    s.chars().eq(s.chars().rev())\n}"),
            ("gdscript", "func is_palindrome(text: String) -> bool:\n\treturn text == text.reverse()"),
            ("go", "func isPalindrome(s string) bool {\n    r := []rune(s)\n    for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {\n        if r[i] != r[j] { return false }\n    }\n    return true\n}"),
            ("java", "static boolean isPalindrome(String s) {\n    return s.equals(new StringBuilder(s).reverse().toString());\n}"),
        ]),
        ("fizzbuzz", &[
            ("python", "for i in range(1, 16):\n    if i % 15 == 0:\n        print(\"FizzBuzz\")\n    elif i % 3 == 0:\n        print(\"Fizz\")\n    elif i % 5 == 0:\n        print(\"Buzz\")\n    else:\n        print(i)"),
            ("javascript", "for (let i = 1; i <= 15; i++) {\n  if (i % 15 === 0) console.log(\"FizzBuzz\");\n  else if (i % 3 === 0) console.log(\"Fizz\");\n  else if (i % 5 === 0) console.log(\"Buzz\");\n  else console.log(i);\n}"),
            ("rust", "for i in 1..=15 {\n    match (i % 3, i % 5) {\n        (0, 0) => println!(\"FizzBuzz\"),\n        (0, _) => println!(\"Fizz\"),\n        (_, 0) => println!(\"Buzz\"),\n        _ => println!(\"{}\", i),\n    }\n}"),
            ("cpp", "#include <iostream>\n\nint main() {\n    for (int i = 1; i <= 15; i++) {\n        if (i % 15 == 0) std::cout << \"FizzBuzz\\n\";\n        else if (i % 3 == 0) std::cout << \"Fizz\\n\";\n        else if (i % 5 == 0) std::cout << \"Buzz\\n\";\n        else std::cout << i << \"\\n\";\n    }\n    return 0;\n}"),
            ("go", "for i := 1; i <= 15; i++ {\n    switch {\n    case i%15 == 0:\n        fmt.Println(\"FizzBuzz\")\n    case i%3 == 0:\n        fmt.Println(\"Fizz\")\n    case i%5 == 0:\n        fmt.Println(\"Buzz\")\n    default:\n        fmt.Println(i)\n    }\n}"),
            ("java", "for (int i = 1; i <= 15; i++) {\n    if (i % 15 == 0) System.out.println(\"FizzBuzz\");\n    else if (i % 3 == 0) System.out.println(\"Fizz\");\n    else if (i % 5 == 0) System.out.println(\"Buzz\");\n    else System.out.println(i);\n}"),
        ]),
        ("prime", &[
            ("python", "def is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True"),
            ("javascript", "function isPrime(n) {\n  if (n < 2) return false;\n  for (let i = 2; i * i <= n; i++) {\n    if (n % i === 0) return false;\n  }\n  return true;\n}"),
            ("rust", "fn is_prime(n: u64) -> bool {\n    if n < 2 { return false; }\n    let mut i = 2;\n    while i * i <= n {\n        if n % i == 0 { return false; }\n        i += 1;\n    }\n    true\n}"),
            ("go", "func isPrime(n int) bool {\n    if n < 2 { return false }\n    for i := 2; i*i <= n; i++ {\n        if n%i == 0 { return false }\n    }\n    return true\n}"),
            ("java", "static boolean isPrime(int n) {\n    if (n < 2) return false;\n    for (int i = 2; i * i <= n; i++) {\n        if (n % i == 0) return false;\n    }\n    return true;\n}"),
        ]),
        ("even", &[
            ("python", "def is_even(n):\n    return n % 2 == 0"),
            ("javascript", "function isEven(n) {\n  return n % 2 === 0;\n}"),
            ("rust", "fn is_even(n: i64) -> bool {\n    n % 2 == 0\n}"),
            ("gdscript", "func is_even(n: int) -> bool:\n\treturn n % 2 == 0"),
            ("go", "func isEven(n int) bool {\n    return n%2 == 0\n}"),
            ("swift", "func isEven(_ n: Int) -> Bool {\n    return n % 2 == 0\n}"),
            ("kotlin", "fun isEven(n: Int): Boolean {\n    return n % 2 == 0\n}"),
            ("java", "static boolean isEven(int n) {\n    return n % 2 == 0;\n}"),
        ]),
        ("sum_list", &[
            ("python", "def total(items):\n    return sum(items)"),
            ("javascript", "function sumArray(arr) {\n  return arr.reduce((a, b) => a + b, 0);\n}"),
            ("typescript", "function sumArray(arr: number[]): number {\n  return arr.reduce((a, b) => a + b, 0);\n}"),
            ("rust", "fn total(items: &[i64]) -> i64 {\n    items.iter().sum()\n}"),
            ("gdscript", "func total(items: Array[int]) -> int:\n\tvar sum := 0\n\tfor value in items:\n\t\tsum += value\n\treturn sum"),
            ("go", "func total(items []int) int {\n    sum := 0\n    for _, v := range items { sum += v }\n    return sum\n}"),
            ("java", "static int total(int[] items) {\n    int sum = 0;\n    for (int v : items) sum += v;\n    return sum;\n}"),
        ]),
        ("max_list", &[
            ("python", "def find_max(items):\n    return max(items)"),
            ("javascript", "function findMax(arr) {\n  return Math.max(...arr);\n}"),
            ("rust", "fn find_max(items: &[i64]) -> Option<i64> {\n    items.iter().copied().max()\n}"),
            ("go", "func findMax(items []int) int {\n    m := items[0]\n    for _, v := range items {\n        if v > m { m = v }\n    }\n    return m\n}"),
        ]),
        ("count_vowels", &[
            ("python", "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in \"aeiou\")"),
            ("javascript", "function countVowels(s) {\n  return (s.toLowerCase().match(/[aeiou]/g) || []).length;\n}"),
            ("rust", "fn count_vowels(s: &str) -> usize {\n    s.chars().filter(|c| \"aeiouAEIOU\".contains(*c)).count()\n}"),
        ]),
        ("binary_search", &[
            ("python", "def binary_search(items, target):\n    lo, hi = 0, len(items) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if items[mid] == target:\n            return mid\n        elif items[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"),
            ("javascript", "function binarySearch(arr, target) {\n  let lo = 0, hi = arr.length - 1;\n  while (lo <= hi) {\n    const mid = (lo + hi) >> 1;\n    if (arr[mid] === target) return mid;\n    if (arr[mid] < target) lo = mid + 1;\n    else hi = mid - 1;\n  }\n  return -1;\n}"),
            ("rust", "fn binary_search(items: &[i64], target: i64) -> Option<usize> {\n    items.binary_search(&target).ok()\n}"),
            ("go", "func binarySearch(items []int, target int) int {\n    lo, hi := 0, len(items)-1\n    for lo <= hi {\n        mid := (lo + hi) / 2\n        if items[mid] == target { return mid }\n        if items[mid] < target { lo = mid + 1 } else { hi = mid - 1 }\n    }\n    return -1\n}"),
        ]),
        ("anagram", &[
            ("python", "def is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())"),
            ("javascript", "function isAnagram(a, b) {\n  const norm = s => s.toLowerCase().split(\"\").sort().join(\"\");\n  return norm(a) === norm(b);\n}"),
            ("rust", "fn is_anagram(a: &str, b: &str) -> bool {\n    let mut x: Vec<char> = a.to_lowercase().chars().collect();\n    let mut y: Vec<char> = b.to_lowercase().chars().collect();\n    x.sort(); y.sort();\n    x == y\n}"),
        ]),
        ("dedup", &[
            ("python", "def remove_duplicates(items):\n    return list(dict.fromkeys(items))"),
            ("javascript", "function removeDuplicates(arr) {\n  return [...new Set(arr)];\n}"),
            ("rust", "fn remove_duplicates(items: &mut Vec<i64>) {\n    items.sort();\n    items.dedup();\n}"),
        ]),
        ("read_file", &[
            ("python", "with open(\"file.txt\") as f:\n    content = f.read()"),
            ("javascript", "const fs = require(\"fs\");\nconst content = fs.readFileSync(\"file.txt\", \"utf8\");"),
            ("typescript", "import { readFileSync } from \"fs\";\nconst content = readFileSync(\"file.txt\", \"utf8\");"),
            ("rust", "let content = std::fs::read_to_string(\"file.txt\")?;"),
            ("go", "data, err := os.ReadFile(\"file.txt\")\nif err != nil {\n    log.Fatal(err)\n}\ncontent := string(data)"),
            ("java", "String content = Files.readString(Path.of(\"file.txt\"));"),
            ("bash", "cat file.txt"),
        ]),
        ("write_file", &[
            ("python", "with open(\"file.txt\", \"w\") as f:\n    f.write(\"hello\")"),
            ("javascript", "const fs = require(\"fs\");\nfs.writeFileSync(\"file.txt\", \"hello\");"),
            ("rust", "std::fs::write(\"file.txt\", \"hello\")?;"),
            ("go", "err := os.WriteFile(\"file.txt\", []byte(\"hello\"), 0644)"),
            ("bash", "echo \"hello\" > file.txt"),
        ]),
        ("http_get", &[
            ("python", "import requests\nresponse = requests.get(\"https://example.com\")\nprint(response.text)"),
            ("javascript", "const res = await fetch(\"https://example.com\");\nconst text = await res.text();"),
            ("typescript", "const res = await fetch(\"https://example.com\");\nconst text: string = await res.text();"),
            ("go", "resp, err := http.Get(\"https://example.com\")\nif err != nil {\n    log.Fatal(err)\n}\ndefer resp.Body.Close()"),
            ("bash", "curl https://example.com"),
        ]),
        ("sort_list", &[
            ("python", "items.sort()  # in place\nsorted_items = sorted(items)  # new list"),
            ("javascript", "arr.sort((a, b) => a - b); // numeric ascending"),
            ("rust", "items.sort(); // Vec<T: Ord>\nitems.sort_by(|a, b| a.partial_cmp(b).unwrap()); // floats"),
            ("go", "sort.Ints(items)"),
            ("java", "Arrays.sort(items);"),
            ("cpp", "std::sort(v.begin(), v.end());"),
        ]),
        ("loop", &[
            ("python", "for i in range(10):\n    print(i)"),
            ("javascript", "for (let i = 0; i < 10; i++) {\n  console.log(i);\n}"),
            ("rust", "for i in 0..10 {\n    println!(\"{}\", i);\n}"),
            ("gdscript", "for i in range(10):\n\tprint(i)"),
            ("go", "for i := 0; i < 10; i++ {\n    fmt.Println(i)\n}"),
            ("java", "for (int i = 0; i < 10; i++) {\n    System.out.println(i);\n}"),
            ("bash", "for i in $(seq 1 10); do echo $i; done"),
        ]),
        ("class", &[
            ("python", "class Dog:\n    def __init__(self, name):\n        self.name = name\n\n    def bark(self):\n        return f\"{self.name} says woof\""),
            ("javascript", "class Dog {\n  constructor(name) {\n    this.name = name;\n  }\n  bark() {\n    return `${this.name} says woof`;\n  }\n}"),
            ("typescript", "class Dog {\n  constructor(private name: string) {}\n  bark(): string {\n    return `${this.name} says woof`;\n  }\n}"),
            ("java", "public class Dog {\n    private String name;\n    public Dog(String name) { this.name = name; }\n    public String bark() { return name + \" says woof\"; }\n}"),
            ("rust", "struct Dog {\n    name: String,\n}\n\nimpl Dog {\n    fn bark(&self) -> String {\n        format!(\"{} says woof\", self.name)\n    }\n}"),
            ("gdscript", "class_name Dog\nextends RefCounted\n\nvar name: String\n\nfunc _init(dog_name: String) -> void:\n\tname = dog_name\n\nfunc bark() -> String:\n\treturn name + \" says woof\""),
            ("go", "type Dog struct {\n    Name string\n}\n\nfunc (d Dog) Bark() string {\n    return d.Name + \" says woof\"\n}"),
        ]),
        ("parse_json", &[
            ("python", "import json\ndata = json.loads('{\"name\": \"Stanley\"}')"),
            ("javascript", "const data = JSON.parse('{\"name\": \"Stanley\"}');"),
            ("rust", "let data: serde_json::Value = serde_json::from_str(text)?;"),
            ("go", "var data map[string]any\nerr := json.Unmarshal([]byte(text), &data)"),
        ]),
        ("debounce", &[
            ("javascript", "function debounce(fn, ms) {\n  let timer;\n  return (...args) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), ms);\n  };\n}"),
            ("typescript", "function debounce<T extends (...args: any[]) => void>(fn: T, ms: number) {\n  let timer: ReturnType<typeof setTimeout>;\n  return (...args: Parameters<T>) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), ms);\n  };\n}"),
        ]),
    ];
    for (k, langs) in t {
        if *k == task {
            for (l, code) in *langs {
                if *l == lang {
                    return Some(code);
                }
            }
            return None;
        }
    }
    None
}

fn detect_task(n: &str) -> Option<&'static str> {
    for (pats, task) in [
        (&["html form", "contact form"][..], "html_form"),
        (
            &["center a div", "center an element", "center with css"][..],
            "css_center",
        ),
        (
            &["collect a coin", "collecting a coin", "collect coins"][..],
            "collect_coin",
        ),
        (&["hello world"][..], "hello"),
        (&["factorial"][..], "factorial"),
        (&["fibonacci", "nth fib"][..], "fibonacci"),
        (
            &["reverse a string", "reverse string", "reverse the string"][..],
            "reverse_string",
        ),
        (&["palindrome"][..], "palindrome"),
        (&["fizzbuzz", "fizz buzz"][..], "fizzbuzz"),
        (&["is prime", "check prime", "prime number"][..], "prime"),
        (
            &["is even", "check if a number is even", "even number"][..],
            "even",
        ),
        (&["binary search"][..], "binary_search"),
        (&["anagram"][..], "anagram"),
        (
            &["remove duplicates", "deduplicate", "unique values"][..],
            "dedup",
        ),
        (&["count vowels"][..], "count_vowels"),
        (
            &[
                "maximum in a list",
                "max in a list",
                "largest in a list",
                "find the maximum",
                "find maximum",
            ][..],
            "max_list",
        ),
        (
            &[
                "sum a list",
                "sum an array",
                "sum of a list",
                "sum of an array",
                "add up a list",
            ][..],
            "sum_list",
        ),
        (
            &["read a file", "read file", "open a file"][..],
            "read_file",
        ),
        (
            &["write to a file", "write a file", "write file"][..],
            "write_file",
        ),
        (
            &["http get", "get request", "fetch a url", "fetch url"][..],
            "http_get",
        ),
        (
            &["sort a list", "sort an array", "sort list", "sort array"][..],
            "sort_list",
        ),
        (&["parse json", "parse a json"][..], "parse_json"),
        (&["debounce"][..], "debounce"),
        (&["add two numbers", "add two", "sum of two"][..], "add"),
        (&["for loop", "loop from", "loop through"][..], "loop"),
        (
            &["create a class", "write a class", "define a class"][..],
            "class",
        ),
    ] {
        if pats.iter().any(|p| n.contains(p)) {
            return Some(task);
        }
    }
    None
}

fn explain_code(code: &str) -> String {
    let lines: Vec<&str> = code.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut parts: Vec<String> = Vec::new();
    let lang = if code.contains("def ") || code.contains("import ") && code.contains(':') {
        "Python-like"
    } else if code.contains("fn ") || code.contains("let mut") {
        "Rust-like"
    } else if code.contains("function ") || code.contains("console.log") {
        "JavaScript-like"
    } else if code.contains("func ") {
        "Go-like"
    } else {
        "code"
    };
    parts.push(format!(
        "This is {} code, {} non-empty line(s).",
        lang,
        lines.len()
    ));
    for line in &lines {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("def ") {
            let name = rest.split('(').next().unwrap_or("");
            let params = rest
                .split('(')
                .nth(1)
                .and_then(|s| s.split(')').next())
                .unwrap_or("");
            parts.push(format!(
                "Defines function {} taking parameter(s): {}.",
                name,
                if params.is_empty() { "none" } else { params }
            ));
        } else if let Some(rest) = t.strip_prefix("fn ") {
            let name = rest.split('(').next().unwrap_or("");
            parts.push(format!("Defines Rust function {}.", name));
        } else if let Some(rest) = t.strip_prefix("function ") {
            let name = rest.split('(').next().unwrap_or("");
            parts.push(format!("Defines function {}.", name));
        } else if let Some(rest) = t.strip_prefix("class ") {
            let name = rest.split([':', ' ', '{']).next().unwrap_or("");
            parts.push(format!("Defines class {}.", name));
        } else if t.starts_with("for ") || t.starts_with("while ") {
            parts.push(format!("Loop: `{}` repeats its body.", t));
        } else if t.starts_with("if ") || t.starts_with("elif ") || t.starts_with("else") {
            parts.push(format!("Conditional branch: `{}`.", t));
        } else if let Some(rest) = t.strip_prefix("return ") {
            parts.push(format!("Returns {}.", rest.trim_end_matches(';')));
        } else if t.starts_with("import ")
            || t.starts_with("from ")
            || t.starts_with("use ")
            || t.starts_with("#include")
        {
            parts.push(format!("Imports dependency: `{}`.", t));
        } else if t.contains("print")
            || t.contains("println")
            || t.contains("console.log")
            || t.contains("cout")
        {
            parts.push(format!("Prints output: `{}`.", t));
        }
    }
    if parts.len() == 1 {
        parts.push(
            "No recognizable function/class/loop structure — \
                    paste a larger snippet for a structural breakdown, \
                    or escalate for a semantic explanation."
                .into(),
        );
    }
    parts.join(" ")
}

fn diagnose_error(n: &str) -> Option<&'static str> {
    for (pats, text) in [
        (&["nullpointerexception", "null pointer", "cannot read properties of null",
          "cannot read properties of undefined"][..],
         "A NullPointerException means code used a reference that is null — called a method or accessed a field on an object that was never created or was set to null. Fix: find the line in the stack trace, check where that variable is assigned, initialize it or add a null check before use."),
        (&["indexerror", "index out of range", "indexoutofboundsexception",
          "array index out of"][..],
         "An index error means code accessed a position outside the list/array bounds — index must be between 0 and length-1. Common causes: off-by-one loops (<= length instead of < length), empty list, or a computed index. Fix: check len() before indexing or guard the access."),
        (&["modulenotfounderror", "no module named", "cannot find module"][..],
         "ModuleNotFoundError means the import name isn't installed or isn't on the path. Fix: pip install <module> (Python) / npm install <package> (JS), check spelling, and make sure you're in the right virtual environment / project directory."),
        (&["borrow checker", "cannot borrow", "borrow of moved value",
          "does not live long enough"][..],
         "Rust borrow checker errors mean ownership/reference rules were violated: a value was moved then used, borrowed mutably and immutably at once, or a reference outlives its data. Fix options: clone the value, restructure so borrows don't overlap, use indices instead of references, or extend the owner's lifetime. The compiler message usually suggests the exact fix."),
        (&["segmentation fault", "segfault", "sigsegv"][..],
         "A segmentation fault means the program accessed invalid memory — usually a null/dangling pointer, out-of-bounds array access, or use-after-free in C/C++. Fix: run under a debugger or AddressSanitizer (-fsanitize=address), check pointer initialization and array bounds."),
        (&["stack overflow", "maximum recursion", "recursionerror"][..],
         "Stack overflow usually means infinite or too-deep recursion — the base case is missing or never reached. Fix: verify the base case, make sure each call moves toward it, or convert to an iterative loop."),
        (&["syntaxerror", "syntax error", "unexpected token",
          "expected ':'", "invalid syntax"][..],
         "A syntax error means the parser couldn't read the code — common causes: missing colon/parenthesis/brace, wrong indentation (Python), or a stray character. The error line is often just after the real mistake; check the line above too."),
        (&["nameerror", "is not defined", "cannot find name",
          "undefined variable"][..],
         "A name error means a variable/function is used before it's defined, or the name is misspelled (case matters). Fix: define it before use, check spelling and scope."),
        (&["typeerror", "type mismatch", "cannot convert", "incompatible types"][..],
         "A type error means an operation got the wrong kind of value — e.g. adding a string to a number, or calling something that isn't a function. Fix: check the types at the failing line, convert explicitly (int(), str(), Number()) where intended."),
        (&["keyerror", "key not found"][..],
         "A KeyError means a dictionary/map lookup used a key that isn't present. Fix: use .get(key, default) (Python) or check membership first, and verify the key spelling/type."),
        (&["permission denied", "eacces", "access denied"][..],
         "Permission denied means the OS refused access — file permissions, a read-only location, or a port already in use / privileged. Fix: check ownership/permissions (ls -l), choose a writable path, or pick a different port."),
        (&["connection refused", "econnrefused"][..],
         "Connection refused means nothing is listening at that host:port, or a firewall rejected it. Fix: verify the server is running, the port is right, and you're connecting to the correct host."),
        (&["cors", "cross-origin"][..],
         "CORS errors are the browser blocking a cross-origin request because the server didn't send Access-Control-Allow-Origin headers. Fix on the server side: allow your origin (and handle OPTIONS preflight); you can't fix it from client code alone."),
        (&["404", "not found error"][..],
         "HTTP 404 means the server has no resource at that URL. Fix: check the path spelling, trailing slashes, API version prefix, and that the route/resource actually exists."),
        (&["500", "internal server error"][..],
         "HTTP 500 means the server crashed handling the request. The client can't fix it — check server logs for the stack trace at that timestamp."),
        (&["infinite loop", "loop never ends", "loop won't stop",
          "while true"][..],
         "An infinite loop means the exit condition never becomes false. Debug: print the loop variable each iteration, check it actually changes toward the condition, and add a break safeguard while testing. In while True loops, make sure a reachable break exists."),
        (&["off by one", "off-by-one"][..],
         "Off-by-one errors come from < vs <=, starting at 0 vs 1, or range endpoints. Fix: test with the smallest input (empty, one element) and trace the first/last iteration by hand."),
    ] {
        if pats.iter().any(|p| n.contains(p)) { return Some(text); }
    }
    None
}

fn concept_answer(n: &str) -> Option<&'static str> {
    for (pats, text) in [
        (&["what is recursion", "explain recursion"][..],
         "Recursion is when a function calls itself on a smaller sub-problem. Every recursive function needs a base case that stops the calls, and a recursive step that moves toward it. Example: factorial(n) = n * factorial(n-1), with factorial(0) = 1."),
        (&["what is a closure", "explain closure"][..],
         "A closure is a function that captures variables from the scope where it was defined, and keeps access to them even after that scope exits. Example: a counter factory returns a function that remembers and increments its own count variable."),
        (&["big o", "big-o"][..],
         "Big O notation describes how an algorithm's time or memory grows as input size grows, ignoring constants. O(1) constant, O(log n) binary search, O(n) linear scan, O(n log n) good sorting, O(n^2) nested loops. It measures growth rate, not exact speed."),
        (&["time complexity of binary search"][..],
         "Binary search is O(log n): each comparison halves the remaining search space, so a million items need only about 20 steps."),
        (&["time complexity of linear search", "complexity of linear search"][..],
         "Linear search is O(n): in the worst case it checks every element."),
        (&["time complexity of bubble sort", "complexity of bubble sort"][..],
         "Bubble sort is O(n^2) average and worst case — fine for tiny lists, too slow for large ones. Use the built-in sort (O(n log n)) in real code."),
        (&["time complexity of quicksort", "complexity of quicksort"][..],
         "Quicksort is O(n log n) average, O(n^2) worst case with bad pivots. Randomized/median pivots make the worst case unlikely."),
        (&["stack and a queue", "stack vs queue", "stack versus queue"][..],
         "A stack is LIFO (last in, first out) — like a pile of plates, push/pop at the top. A queue is FIFO (first in, first out) — like a line, enqueue at the back, dequeue from the front."),
        (&["what is a hash map", "what is a hashmap", "what is a dictionary in programming"][..],
         "A hash map (dictionary) stores key-value pairs: a hash function turns each key into a bucket index, giving average O(1) lookup, insert, and delete. Python dict, Java HashMap, Rust HashMap, JS Map/Object."),
        (&["tcp and udp", "tcp vs udp", "tcp versus udp"][..],
         "TCP is connection-oriented and reliable: ordered delivery, retransmission, flow control — used for web, email, files. UDP is connectionless and unreliable but fast/low-latency — used for video, games, DNS. TCP guarantees arrival; UDP guarantees speed."),
        (&["async await", "async/await", "what is async"][..],
         "async/await is syntax for asynchronous code: an async function returns a Promise (JS) / Future, and await pauses that function until the Promise resolves without blocking the thread. It makes async code read like synchronous code; errors are caught with try/catch."),
        (&["what is polymorphism", "explain polymorphism"][..],
         "Polymorphism means one interface, many forms: different types respond to the same method call in their own way, usually via overriding or trait/interface implementations. Code written against the interface works with any implementation."),
        (&["what is inheritance", "explain inheritance"][..],
         "Inheritance lets a class reuse and extend another class's behavior: the subclass gets the parent's methods/fields and can override them. Prefer composition when the relationship isn't truly is-a."),
        (&["what is encapsulation", "explain encapsulation"][..],
         "Encapsulation bundles data with the methods that operate on it and hides internals behind a public interface, so invariants can be enforced and internals can change without breaking callers."),
        (&["what is an api", "what is api"][..],
         "An API (application programming interface) is a defined contract for how software components talk: the functions/endpoints available, their inputs, outputs, and errors — without exposing internal implementation."),
        (&["what is a pointer", "explain pointers"][..],
         "A pointer is a variable holding a memory address. Dereferencing reads/writes the value at that address. Pointers enable dynamic memory and efficient sharing, but null/dangling pointers cause crashes — which is why Rust tracks ownership instead."),
        (&["thread and a process", "thread vs process", "threads vs processes"][..],
         "A process is an independent program with its own memory. Threads live inside a process and share its memory — cheaper to create and communicate, but shared memory means race conditions need synchronization."),
        (&["what is caching", "explain caching"][..],
         "Caching stores results of expensive work so repeat requests are fast, trading memory for speed. The hard parts are invalidation (knowing when cached data is stale) and eviction policy (LRU is common)."),
        (&["sql join", "types of join", "join types"][..],
         "SQL joins combine rows from two tables: INNER JOIN keeps only matches, LEFT JOIN keeps all left rows (NULLs where no match), RIGHT JOIN mirrors that, FULL OUTER keeps everything from both."),
        (&["what is a database index", "database indexes"][..],
         "A database index is a data structure (usually a B-tree) mapping column values to row locations, turning full table scans into fast lookups — at the cost of storage and slower writes."),
        (&["what does len", "len function do", "len() do"][..],
         "len() returns the length — number of elements in a list/string/map (Python, Go). In Go, len works on strings (bytes), slices, arrays, maps, and channels."),
        (&["what is a variable", "explain variables"][..],
         "A variable is a named storage slot for a value. The name lets code refer to and update the value; scope rules decide where the name is visible."),
        (&["what is a function in programming", "what is a function"][..],
         "A function is a reusable named block of code taking inputs (parameters) and optionally returning an output. Functions package logic so it can be called many times and tested in isolation."),
        (&["array and a list", "array vs list", "list vs array"][..],
         "An array is fixed-size contiguous memory of one type. A list (Python list, JS array, Rust Vec) is a dynamic array that grows as needed. Both give O(1) index access."),
        (&["what is an exception", "explain exceptions"][..],
         "An exception is an error signal that unwinds the call stack until a handler (try/catch, try/except) catches it, separating error handling from normal logic. Uncaught exceptions crash the program with a stack trace."),
        (&["singleton pattern", "what is a singleton"][..],
         "The singleton pattern ensures a class has exactly one instance with a global access point — used for config, logging, connection pools. Overuse creates hidden global state; dependency injection is often cleaner."),
        (&["observer pattern"][..],
         "The observer pattern lets objects subscribe to events from a subject; when the subject changes, all observers are notified. It's the basis of event systems and reactive UI updates."),
        (&["what is docker", "explain docker", "docker container"][..],
         "Docker packages an app with its dependencies into a container image that runs the same anywhere. Containers share the host kernel (lighter than VMs) and are built from a Dockerfile."),
        (&["git branch", "what is a branch in git"][..],
         "A git branch is a movable pointer to a commit — a lightweight line of development. Branching lets you work on a feature without disturbing main, then merge it back."),
        (&["merge and rebase", "merge vs rebase"][..],
         "Git merge combines branches with a merge commit, preserving history as it happened. Rebase replays your commits onto the target branch for a linear history — cleaner log, but rewrites commit hashes, so don't rebase shared branches."),
        (&["http methods", "http verbs"][..],
         "Main HTTP methods: GET (read), POST (create), PUT (replace), PATCH (partial update), DELETE (remove). GET/PUT/DELETE are idempotent; POST generally is not."),
        (&["status codes", "http status"][..],
         "HTTP status classes: 2xx success (200 OK, 201 Created), 3xx redirect (301, 304), 4xx client error (400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found), 5xx server error (500, 502, 503)."),
    ] {
        if pats.iter().any(|p| n.contains(p)) { return Some(text); }
    }
    None
}

fn cheat_answer(n: &str) -> Option<&'static str> {
    for (pats, text) in [
        (&["undo the last git commit", "undo last commit", "undo a commit"][..],
         "Undo last commit keeping changes staged: git reset --soft HEAD~1. Discard changes too: git reset --hard HEAD~1. Already pushed? Use git revert HEAD (creates an inverse commit, safe for shared history)."),
        (&["create a new git branch", "create a git branch", "new branch in git"][..],
         "git switch -c my-branch  (or older: git checkout -b my-branch). Just create without switching: git branch my-branch."),
        (&["stash changes", "git stash", "stash in git"][..],
         "git stash  — shelves uncommitted changes. Bring them back: git stash pop. List stashes: git stash list."),
        (&["clone a repo", "clone a repository", "git clone"][..],
         "git clone <url>  — downloads the repository into a new folder. Specific branch: git clone -b <branch> <url>."),
        (&["merge a branch", "merge branch in git"][..],
         "git switch main && git merge my-branch. Resolve any conflicts, then commit. Delete the branch after: git branch -d my-branch."),
        (&["see git status", "check git status"][..],
         "git status --short  — compact view of modified/staged/untracked files."),
        (&["docker build", "build a docker image"][..],
         "docker build -t myapp .  — builds an image from the Dockerfile in the current directory."),
        (&["docker run", "run a docker container"][..],
         "docker run -p 8080:80 myapp  — runs the image, mapping host port 8080 to container port 80. Add -d to detach."),
        (&["list running containers", "docker ps"][..],
         "docker ps  — running containers. docker ps -a includes stopped ones."),
        (&["find all", "find files"][..],
         "find . -name \"*.rs\"  — find files by name pattern under the current directory. Add -type f for files only."),
        (&["search text in files", "grep for", "search in files"][..],
         "grep -rn \"pattern\" .  — recursive search with line numbers. ripgrep (rg \"pattern\") is faster and respects .gitignore."),
        (&["make a file executable", "chmod +x", "chmod executable"][..],
         "chmod +x script.sh  — adds execute permission."),
        (&["select all users", "select users older"][..],
         "SELECT * FROM users WHERE age > 30;"),
        (&["count orders per", "count per customer", "group by count"][..],
         "SELECT customer_id, COUNT(*) AS order_count FROM orders GROUP BY customer_id;"),
        (&["insert into", "insert a row", "sql insert"][..],
         "INSERT INTO users (name, age) VALUES ('Stanley', 30);"),
        (&["update a row", "sql update", "update users set"][..],
         "UPDATE users SET age = 31 WHERE name = 'Stanley';  — always include WHERE unless you mean every row."),
        (&["delete rows", "sql delete", "delete from"][..],
         "DELETE FROM users WHERE age < 18;  — always include WHERE unless you mean every row."),
        (&["regex for an email", "regex for email", "email regex",
          "regular expression for email"][..],
         "^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$"),
        (&["regex for a url", "url regex", "regular expression for url"][..],
         "https?://[^\\s/$.?#].[^\\s]*"),
        (&["regex for a hex color", "hex color regex", "regex for hex"][..],
         "#[0-9a-fA-F]{3}([0-9a-fA-F]{3})?\\b"),
        (&["regex for a date", "date regex"][..],
         "\\d{4}-\\d{2}-\\d{2}  (ISO date YYYY-MM-DD; validate ranges separately)"),
        (&["regex for a phone", "phone regex", "phone number regex"][..],
         "\\+?[0-9][0-9\\-\\s()]{6,}[0-9]  (loose international; strict validation needs a library)"),
        (&["regex for an ip", "ip address regex", "regex for ip"][..],
         "\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b  (validate each octet is 0-255 separately)"),
        (&["regex for a password", "password regex"][..],
         "^(?=.*[a-z])(?=.*[A-Z])(?=.*\\d).{8,}$  (8+ chars, lower+upper+digit)"),
    ] {
        if pats.iter().any(|p| n.contains(p)) { return Some(text); }
    }
    None
}

fn test_template(n: &str, q: &str) -> Option<String> {
    let wants_test = n.contains("write tests")
        || n.contains("write a test")
        || n.contains("write unit tests")
        || n.contains("test for")
        || n.contains("pytest")
        || n.contains("jest test")
        || n.contains("cargo test")
        || n.contains("rust test");
    if !wants_test {
        return None;
    }
    // function name: after "called X" / "for X" / "function X"
    let mut fname = "my_function".to_string();
    for pat in ["called ", "function ", "for "] {
        if let Some(i) = n.find(pat) {
            let rest = &n[i + pat.len()..];
            if let Some(w) = rest.split_whitespace().next() {
                let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
                if !w.is_empty()
                    && !["a", "the", "python", "rust", "javascript", "jest", "pytest"].contains(&w)
                {
                    fname = w.to_string();
                    break;
                }
            }
        }
    }
    let _ = q;
    // known-function example cases
    let (py_cases, js_cases, rs_cases) = match fname.as_str() {
        "add" | "sum" => (
            "    assert add(2, 3) == 5\n    assert add(-1, 1) == 0\n    assert add(0, 0) == 0",
            "  expect(sum(2, 3)).toBe(5);\n  expect(sum(-1, 1)).toBe(0);",
            "    assert_eq!(add(2, 3), 5);\n    assert_eq!(add(-1, 1), 0);"),
        "factorial" => (
            "    assert factorial(0) == 1\n    assert factorial(5) == 120",
            "  expect(factorial(0)).toBe(1);\n  expect(factorial(5)).toBe(120);",
            "    assert_eq!(factorial(0), 1);\n    assert_eq!(factorial(5), 120);"),
        "is_even" | "isEven" => (
            "    assert is_even(4) is True\n    assert is_even(7) is False",
            "  expect(isEven(4)).toBe(true);\n  expect(isEven(7)).toBe(false);",
            "    assert!(is_even(4));\n    assert!(!is_even(7));"),
        "is_palindrome" | "isPalindrome" => (
            "    assert is_palindrome(\"racecar\") is True\n    assert is_palindrome(\"hello\") is False",
            "  expect(isPalindrome(\"racecar\")).toBe(true);",
            "    assert!(is_palindrome(\"racecar\"));"),
        _ => ("    assert FUNC(...) == ...  # fill in a known case",
              "  expect(FUNC(...)).toBe(...);",
              "    assert_eq!(FUNC(...), ...);"),
    };
    let fill = |s: &str| s.replace("FUNC", &fname);
    if n.contains("jest") || n.contains("javascript") {
        Some(format!(
            "test('{} works', () => {{\n{}\n}});",
            fname,
            fill(js_cases)
        ))
    } else if n.contains("rust") || n.contains("cargo") {
        Some(format!(
            "#[cfg(test)]\nmod tests {{\n    use super::*;\n\n    #[test]\n    fn test_{}() {{\n{}\n    }}\n}}",
            fname, fill(rs_cases)))
    } else {
        // default pytest (also covers explicit pytest/python)
        Some(format!("def test_{}():\n{}", fname, fill(py_cases)))
    }
}

fn refactor_answer(q: &str, n: &str) -> Option<String> {
    // rename variable X to Y in: <code>
    if n.starts_with("rename ") {
        // parse from normalized: rename variable x to count in: ...
        if let Some(inpos) = q.to_lowercase().find(" in:") {
            let head = &n[..n.find(" in").unwrap_or(n.len())];
            let words: Vec<&str> = head.split_whitespace().collect();
            // rename [variable] X to Y
            if let Some(tpos) = words.iter().position(|w| *w == "to") {
                if tpos >= 2 && tpos + 1 < words.len() {
                    let from = words[tpos - 1];
                    let to = words[tpos + 1];
                    let code = q[inpos + 4..].trim();
                    // word-boundary replace
                    let mut out = String::new();
                    let mut cur = String::new();
                    for c in code.chars().chain(std::iter::once(' ')) {
                        if c.is_alphanumeric() || c == '_' {
                            cur.push(c);
                        } else {
                            if cur == from {
                                out.push_str(to);
                            } else {
                                out.push_str(&cur);
                            }
                            cur.clear();
                            if c != ' ' || out.len() < code.len() {
                                out.push(c);
                            }
                        }
                    }
                    return Some(out.trim_end().to_string());
                }
            }
        }
    }
    // remove debug prints from: <code>
    for pat in [
        "remove debug prints from:",
        "remove prints from:",
        "strip debug prints from:",
        "remove console.log from:",
    ] {
        if let Some(i) = q.to_lowercase().find(pat) {
            let code = q[i + pat.len()..].trim();
            let kept: Vec<&str> = code
                .lines()
                .filter(|l| {
                    let t = l.trim();
                    !(t.starts_with("print(")
                        || t.starts_with("println!")
                        || t.starts_with("console.log")
                        || t.starts_with("System.out.println")
                        || t.starts_with("puts "))
                })
                .collect();
            return Some(if kept.is_empty() {
                "(all lines were debug prints)".into()
            } else {
                kept.join("\n")
            });
        }
    }
    // convert var to const/let in: <code>
    if n.contains("convert var to") {
        if let Some(i) = q.to_lowercase().find(" in:") {
            let code = q[i + 4..].trim();
            let kw = if n.contains("to let") { "let" } else { "const" };
            return Some(code.replace("var ", &format!("{} ", kw)));
        }
    }
    None
}

/// Coding-focus entry: templates, explain, diagnose, refactor,
/// test-gen, concepts, cheats. None = escalate (novel design etc.).
fn coding_answer(q: &str, n: &str) -> Option<PseudoAnswer> {
    if let Some(s) = coding_tasks::development_task(n, detect_lang(n)) {
        return ans(s, 0.94, "development-code-template");
    }
    // explain code (payload after colon)
    for pat in [
        "explain this code:",
        "explain this code",
        "what does this code do:",
        "what does this code do",
        "explain the code:",
        "explain code:",
    ] {
        if let Some(i) = q.to_lowercase().find(pat) {
            let code = q[i + pat.len()..].trim().trim_start_matches(':').trim();
            if code.len() >= 3 {
                return ans(explain_code(code), 0.9, "explain-code");
            }
        }
    }
    if let Some(s) = refactor_answer(q, n) {
        return ans(s, 0.95, "refactor-transform");
    }
    if let Some(s) = test_template(n, q) {
        return ans(s, 0.92, "test-template");
    }
    // error diagnosis: explicit error names / debug phrasing
    if n.contains("error")
        || n.contains("exception")
        || n.contains("debug")
        || n.contains("why am i getting")
        || n.contains("why do i get")
        || n.contains("segmentation")
        || n.contains("borrow checker")
        || n.contains("infinite loop")
        || n.contains("loop never ends")
        || n.contains("cors")
        || n.contains("off by one")
    {
        if let Some(s) = diagnose_error(n) {
            return ans(s.to_string(), 0.92, "error-diagnosis");
        }
        if n.contains("debug my entire") || n == "debug this" {
            return None; // too vague: escalate
        }
    }
    if let Some(s) = cheat_answer(n) {
        // sql/bash/regex/git/docker cheats; require coding context words
        return ans(s.to_string(), 0.93, "code-cheat");
    }
    // language templates
    let codey = n.contains("write")
        || n.contains("how do i")
        || n.contains("how to")
        || n.contains("create")
        || n.contains("build")
        || n.contains("implement")
        || n.contains("code for")
        || n.contains("function")
        || n.contains("program");
    if codey {
        if let Some(task) = detect_task(n) {
            let lang = detect_lang(n).unwrap_or("python");
            if let Some(code) = code_template(task, lang) {
                return ans(code.to_string(), 0.94, "code-template");
            }
            if lang == "gdevelop" {
                return ans(
                    "GDevelop's native logic is built as Conditions and Actions in the Events editor. Describe the game state that should trigger the behavior and the result you want; use a JavaScript Code event only when you specifically need custom JavaScript.".to_string(),
                    0.58,
                    "gdevelop-guidance",
                );
            }
            // task known, language variant missing: offer python + note
            if let Some(code) = code_template(task, "python") {
                return ans(
                    format!(
                        "No {} template for that yet — here's the Python \
                     version to translate:\n{}",
                        lang, code
                    ),
                    0.75,
                    "code-template",
                );
            }
        }
    }
    if let Some(s) = concept_answer(n) {
        return ans(s.to_string(), 0.92, "code-concept");
    }
    None
}

#[derive(Clone, Debug, Default)]
pub struct PseudoEngine {
    pub bm25: Bm25,
    pub dictionary: HashMap<String, String>,
    /// (subject, predicate) -> object
    pub kg: HashMap<(String, String), String>,
    pub templates: HashMap<String, String>,
    pub macros: HashMap<String, String>,
    /// (date, title)
    pub events: Vec<(String, String)>,
    pub contacts: HashMap<String, String>,
    pub rules: RuleEngine,
    pub tree: Option<(Vec<String>, Tree)>, // feature names + tree
    /// compression-classification exemplars: label -> samples
    pub classes: Vec<(String, Vec<String>)>,
    pub spell_vocab: HashSet<String>,
    /// Bounded exact-query recall from verifier-approved generations.
    /// Shared across API sessions and separate from Chimera recurrence/TTT.
    generation_memory: GenerationMemory,
    /// Separately installed, verifier-approved community packs; never mixed
    /// with private generation memory or the contribution review/export queue.
    community_knowledge: CommunityKnowledgeStore,
}
impl PseudoEngine {
    pub fn with_builtins() -> Self {
        let mut e = PseudoEngine::default();
        for (k, v) in [
            ("greeting", "Hello {name}, welcome to {place}."),
            ("email-intro", "Hi {name},\n\n{body}\n\nBest,\n{sender}"),
            ("commit", "{type}: {summary}"),
            (
                "bug-report",
                "Title: {title}\nSteps: {steps}\nExpected: {expected}\nActual: {actual}",
            ),
        ] {
            e.templates.insert(k.into(), v.into());
        }
        for (k, v) in [
            ("git-status", "git status --short"),
            ("git-log", "git log --oneline -{n}"),
            ("cargo-test", "cargo test --lib {filter}"),
            ("disk", "df -h ~"),
        ] {
            e.macros.insert(k.into(), v.into());
        }
        for w in [
            "the",
            "receive",
            "separate",
            "occurred",
            "environment",
            "government",
            "necessary",
            "accommodate",
            "beginning",
            "believe",
            "calendar",
            "cemetery",
            "conscience",
            "definitely",
            "existence",
            "experience",
            "foreign",
            "grammar",
            "happened",
            "independent",
            "knowledge",
            "library",
            "maintenance",
            "noticeable",
            "occasion",
            "possession",
            "preferred",
            "public",
            "question",
            "rhythm",
            "schedule",
            "successful",
            "tomorrow",
            "unfortunately",
            "until",
            "weird",
            "writing",
            "address",
            "argument",
            "business",
            "category",
            "development",
            "equipment",
            "especially",
            "familiar",
            "generally",
            "immediately",
            "interrupt",
            "language",
            "millennium",
            "original",
            "particularly",
            "pronunciation",
            "recommend",
            "reference",
            "relevant",
            "restaurant",
            "secretary",
            "similar",
            "surprise",
            "tendency",
            "therefore",
            "thorough",
            "truly",
            "vegetable",
            "function",
            "withhold",
            "available",
            "beautiful",
            "character",
            "community",
            "complete",
            "computer",
            "consider",
            "continue",
            "different",
            "education",
            "example",
            "following",
            "important",
            "information",
            "interest",
            "national",
            "possible",
            "present",
            "problem",
            "program",
            "provide",
            "research",
            "service",
            "several",
            "situation",
            "something",
            "structure",
            "support",
            "system",
            "together",
            "understand",
            "university",
            "various",
            "welcome",
            "whether",
            "without",
        ] {
            e.spell_vocab.insert(w.into());
        }
        e
    }
    pub fn resident_bytes(&self) -> usize {
        24576 // code/tables estimate for builtins (incl. coding layer)
            + self.bm25.bytes()
            + self.dictionary.iter().map(|(k, v)| k.len() + v.len() + 48).sum::<usize>()
            + self.kg.iter().map(|((a, b), v)| a.len() + b.len() + v.len() + 48).sum::<usize>()
            + self.templates.iter().map(|(k, v)| k.len() + v.len() + 48).sum::<usize>()
            + self.macros.iter().map(|(k, v)| k.len() + v.len() + 48).sum::<usize>()
            + self.events.iter().map(|(a, b)| a.len() + b.len() + 32).sum::<usize>()
            + self.contacts.iter().map(|(k, v)| k.len() + v.len() + 48).sum::<usize>()
            + self.spell_vocab.iter().map(|w| w.len() + 24).sum::<usize>()
            + self.classes.iter().flat_map(|(l, ss)| ss.iter()
                .map(move |s| l.len() + s.len() + 32)).sum::<usize>()
            + self.generation_memory.resident_bytes()
            + crate::pseudo_generation::resident_bytes()
            + self.tree.as_ref().map(|(_, t)| t.nodes() * 64).unwrap_or(0)
    }
    fn fill_template(&self, name: &str, args: &str) -> Option<String> {
        let tpl = self.templates.get(name).or_else(|| self.macros.get(name))?;
        let mut out = tpl.clone();
        for pair in args.split_whitespace() {
            if let Some((k, v)) = pair.split_once('=') {
                out = out.replace(&format!("{{{}}}", k), v);
            }
        }
        // positional single arg fills first remaining slot
        if !args.contains('=') && !args.trim().is_empty() {
            if let Some(start) = out.find('{') {
                if let Some(end) = out[start..].find('}') {
                    out = format!(
                        "{}{}{}",
                        &out[..start],
                        args.trim(),
                        &out[start + end + 1..]
                    );
                }
            }
        }
        Some(out)
    }
    /// Medium-LLM parity layer (Stanley, 2026-12-12): multi-step word
    /// problems, logic chains, code-template library, passage QA,
    /// instruction transforms, advice templates. Exact mechanisms only;
    /// ambiguous/open-ended declines upward.
    fn medium_answer(&self, q: &str, n: &str, nums: &[f64]) -> Option<PseudoAnswer> {
        let has = |s: &str| n.contains(s);
        // ---- multi-step word problems ----
        if has("remainder") && nums.len() >= 2 && nums[1] != 0.0 {
            return ans(fmt_num(nums[0] % nums[1]), 1.0, "word-problem");
        }
        if has("discount") && has("tax") && nums.len() >= 3 {
            let v = nums[0] * (1.0 - nums[1] / 100.0) * (1.0 + nums[2] / 100.0);
            return ans(
                format!(
                    "{} ({} after discount, plus {}% tax)",
                    fmt_num(v),
                    fmt_num(nums[0] * (1.0 - nums[1] / 100.0)),
                    fmt_num(nums[2])
                ),
                1.0,
                "word-problem",
            );
        }
        if (has("average of") || has("mean of")) && nums.len() >= 2 {
            return ans(
                fmt_num(nums.iter().sum::<f64>() / nums.len() as f64),
                1.0,
                "statistics",
            );
        }
        if has("median of") && nums.len() >= 2 {
            let mut v = nums.to_vec();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let m = if v.len() % 2 == 1 {
                v[v.len() / 2]
            } else {
                (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0
            };
            return ans(fmt_num(m), 1.0, "statistics");
        }
        if has("mode of") && nums.len() >= 2 {
            let mut best = (nums[0], 0usize);
            for x in nums {
                let c = nums.iter().filter(|y| *y == x).count();
                if c > best.1 {
                    best = (*x, c);
                }
            }
            return ans(fmt_num(best.0), 1.0, "statistics");
        }
        if has("rectangle") && nums.len() >= 2 {
            if has("perimeter") {
                return ans(fmt_num(2.0 * (nums[0] + nums[1])), 1.0, "geometry");
            }
            if has("area") {
                return ans(fmt_num(nums[0] * nums[1]), 1.0, "geometry");
            }
        }
        if has("circle") && has("radius") && !nums.is_empty() {
            let pi = if nums.len() >= 2 && (nums[1] - 3.14).abs() < 0.01 {
                nums[1]
            } else {
                std::f64::consts::PI
            };
            if has("area") {
                return ans(fmt_num(pi * nums[0] * nums[0]), 1.0, "geometry");
            }
            if has("circumference") {
                return ans(fmt_num(2.0 * pi * nums[0]), 1.0, "geometry");
            }
        }
        if has("triangle") && has("angle") && has("third") && nums.len() >= 2 {
            return ans(fmt_num(180.0 - nums[0] - nums[1]), 1.0, "geometry");
        }
        if has("workers") && nums.len() >= 3 && nums[2] != 0.0 {
            return ans(
                format!("{} days", fmt_num(nums[0] * nums[1] / nums[2])),
                0.95,
                "word-problem",
            );
        }
        if has("twice as old") && !nums.is_empty() {
            return ans(fmt_num(nums[nums.len() - 1] * 2.0), 0.95, "word-problem");
        }
        if has("three times as old") && !nums.is_empty() {
            return ans(fmt_num(nums[nums.len() - 1] * 3.0), 0.95, "word-problem");
        }
        if has("percent more than") && nums.len() >= 2 {
            return ans(
                fmt_num(nums[1] * (1.0 + nums[0] / 100.0)),
                1.0,
                "word-problem",
            );
        }
        if has("percent less than") && nums.len() >= 2 {
            return ans(
                fmt_num(nums[1] * (1.0 - nums[0] / 100.0)),
                1.0,
                "word-problem",
            );
        }
        if (has("percent increase") || has("percent decrease")) && nums.len() >= 2 && nums[0] != 0.0
        {
            return ans(
                format!("{}%", fmt_num((nums[1] - nums[0]).abs() / nums[0] * 100.0)),
                1.0,
                "word-problem",
            );
        }
        if has("probability") && nums.len() >= 2 {
            let (a, b) = (nums[0] as i64, (nums[0] + nums[1]) as i64);
            if b > 0 {
                let g = gcd(a.abs(), b);
                return ans(format!("{}/{}", a / g, b / g), 0.95, "word-problem");
            }
        }
        if (has("greatest common factor")
            || has("greatest common divisor")
            || has("gcf of")
            || has("gcd of"))
            && nums.len() >= 2
        {
            return ans(
                format!("{}", gcd(nums[0] as i64, nums[1] as i64)),
                1.0,
                "word-problem",
            );
        }
        if has("least common multiple") && nums.len() >= 2 {
            let (a, b) = (nums[0] as i64, nums[1] as i64);
            if a != 0 && b != 0 {
                return ans(
                    format!("{}", (a * b / gcd(a, b)).abs()),
                    1.0,
                    "word-problem",
                );
            }
        }
        if has("per 100 km") && nums.len() >= 3 {
            return ans(
                format!("{} liters", fmt_num(nums[0] * nums[2] / 100.0)),
                0.95,
                "word-problem",
            );
        }
        if has("pages") && has("per day") && nums.len() >= 2 && nums[1] != 0.0 {
            return ans(
                format!("{} days", fmt_num((nums[0] / nums[1]).ceil())),
                0.95,
                "word-problem",
            );
        }
        if has("hours are in a week") || has("hours in a week") {
            return ans("168".into(), 1.0, "unit");
        }
        if has("hours are in a day") {
            return ans("24".into(), 1.0, "unit");
        }
        if has("minutes are in a day") {
            return ans("1440".into(), 1.0, "unit");
        }
        // ---- logic ----
        // syllogism: "all cats are mammals. whiskers is a cat. is whiskers a mammal"
        if n.starts_with("all ") && has(" is a ") && has("are ") {
            let parts: Vec<&str> = n.split(". ").collect();
            if parts.len() >= 3 {
                // all <xs> are <ys> / <z> is a <x> / is <z> a <y>
                let p0: Vec<&str> = parts[0].split_whitespace().collect();
                if p0.len() >= 4 {
                    let class = p0[1].trim_end_matches('s');
                    let group = p0[p0.len() - 1].trim_end_matches('s');
                    if parts[1].contains(class) && parts[2].contains(group) {
                        return ans(
                            format!("Yes — all {}s are {}s, so it is a {}.", class, group, group),
                            0.95,
                            "logic",
                        );
                    }
                }
            }
        }
        // comparison chain: "alice is taller than bob. bob is taller than carol. who is the tallest"
        if has(" than ")
            && (has("tallest")
                || has("shortest")
                || has("oldest")
                || has("youngest")
                || has("biggest")
                || has("smallest"))
        {
            let mut pairs: Vec<(String, String)> = Vec::new();
            for sent in n.split(". ") {
                let w: Vec<&str> = sent.split_whitespace().collect();
                if let Some(pos) = w.iter().position(|x| *x == "than") {
                    if pos >= 3 && pos + 1 < w.len() {
                        pairs.push((w[0].to_string(), w[pos + 1].to_string()));
                    }
                }
            }
            if pairs.len() >= 2 {
                let greater: HashSet<&str> = pairs.iter().map(|(a, _)| a.as_str()).collect();
                let lesser: HashSet<&str> = pairs.iter().map(|(_, b)| b.as_str()).collect();
                let want_max = has("tallest") || has("oldest") || has("biggest");
                let pick = if want_max {
                    greater.iter().find(|a| !lesser.contains(*a))
                } else {
                    lesser.iter().find(|b| !greater.contains(*b))
                };
                if let Some(name) = pick {
                    let mut c = name.chars();
                    let cap = c
                        .next()
                        .map(|f| f.to_uppercase().collect::<String>() + c.as_str())
                        .unwrap_or_default();
                    return ans(cap, 0.95, "logic");
                }
            }
        }
        if n.starts_with("if today is ") && has("what day") && !nums.is_empty() {
            const DAYS: [&str; 7] = [
                "monday",
                "tuesday",
                "wednesday",
                "thursday",
                "friday",
                "saturday",
                "sunday",
            ];
            let w = words(n);
            if let Some(i) = w.iter().position(|x| DAYS.contains(&x.as_str())) {
                let idx = DAYS.iter().position(|d| *d == w[i]).unwrap();
                let out = DAYS[(idx + nums[nums.len() - 1] as usize) % 7];
                let mut c = out.chars();
                return ans(
                    c.next().unwrap().to_uppercase().collect::<String>() + c.as_str(),
                    1.0,
                    "logic",
                );
            }
        }
        // ---- passage QA (extractive, sentence scoring) ----
        if n.starts_with("passage:") && has("question:") {
            if let Some((passage, question)) = q.split_once("Question:") {
                let passage = passage.trim_start_matches("Passage:").trim();
                let qw: HashSet<String> = words(question)
                    .into_iter()
                    .filter(|w| w.len() > 3)
                    .collect();
                let mut best: Option<(usize, &str)> = None;
                for sent in passage.split(". ") {
                    let score = words(sent).iter().filter(|w| qw.contains(*w)).count();
                    if best.map(|(s, _)| score > s).unwrap_or(true) {
                        best = Some((score, sent.trim()));
                    }
                }
                if let Some((score, sent)) = best {
                    if score >= 1 {
                        return ans(sent.trim_end_matches('.').to_string(), 0.9, "extractive-qa");
                    }
                }
            }
        }
        // ---- code template library ----
        const CODE: &[(&str, &str)] = &[
            ("python function to compute the factorial",
             "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result"),
            ("python function to check if a string is a palindrome",
             "def is_palindrome(s):\n    return s == s[::-1]"),
            ("python function to reverse a string",
             "def reverse_string(s):\n    return s[::-1]"),
            ("fizzbuzz",
             "for i in range(1, 16):\n    if i % 15 == 0:\n        print(\"FizzBuzz\")\n    elif i % 3 == 0:\n        print(\"Fizz\")\n    elif i % 5 == 0:\n        print(\"Buzz\")\n    else:\n        print(i)"),
            ("python function to find the maximum",
             "def find_max(items):\n    return max(items)"),
            ("python function to find the minimum",
             "def find_min(items):\n    return min(items)"),
            ("python function to count vowels",
             "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in \"aeiou\")"),
            ("fibonacci",
             "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
            ("rust function to add two i32",
             "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}"),
            ("create a list in python",
             "my_list = [1, 2, 3]  # square brackets, comma-separated"),
            ("what does len() do",
             "len() returns the length (number of items/characters) of a sequence or collection."),
            ("python function to check if a number is even",
             "def is_even(n):\n    return n % 2 == 0"),
            ("python function to sum a list",
             "def total(items):\n    return sum(items)"),
            ("read a file in python",
             "with open(\"file.txt\") as f:\n    content = f.read()"),
            ("for loop in python",
             "for item in items:\n    print(item)"),
            ("for loop in rust",
             "for item in items {\n    println!(\"{}\", item);\n}"),
        ];
        for (pat, code) in CODE {
            if has(pat) {
                return ans(code.to_string(), 0.95, "code-template");
            }
        }
        // ---- expanded facts ----
        const FACTS2: &[(&str, &str)] = &[
            ("chemical symbol for gold", "Au"),
            ("chemical symbol for silver", "Ag"),
            ("chemical symbol for iron", "Fe"),
            ("chemical symbol for oxygen", "O"),
            ("red planet", "Mars"),
            ("powerhouse of the cell", "the mitochondria"),
            ("painted the mona lisa", "Leonardo da Vinci"),
            ("largest mammal", "blue whale"),
            ("bones are in the adult human body", "206"),
            ("gas do plants absorb", "carbon dioxide (CO2)"),
            ("function of red blood cells", "carrying oxygen around the body"),
            ("largest desert", "the Sahara (largest hot desert); Antarctica is the largest desert overall"),
            ("tallest mountain", "Mount Everest"),
            ("longest river", "the Nile"),
            ("smallest planet", "Mercury"),
            ("hottest planet", "Venus"),
            ("who wrote pride and prejudice", "Jane Austen"),
            ("who wrote the odyssey", "Homer"),
            ("first president of the united states", "George Washington"),
            ("year did world war ii end", "1945"),
            ("year did world war i begin", "1914"),
            ("what is recursion",
             "Recursion is when a function calls itself with a smaller input until reaching a base case."),
            ("what is an api",
             "An API (Application Programming Interface) is a defined way for programs to communicate with each other."),
            ("what is a database",
             "A database is an organized collection of data stored for efficient retrieval and update."),
            ("what is a compiler",
             "A compiler translates source code into machine code or another language."),
            ("photosynthesis in one sentence",
             "Photosynthesis is how plants use sunlight, water, and carbon dioxide to make glucose and oxygen."),
            ("what is gravity",
             "Gravity is the attraction between masses; on Earth it pulls objects toward the planet's center."),
            ("what is dna",
             "DNA is the molecule that carries genetic instructions for living organisms."),
        ];
        for (pat, fact) in FACTS2 {
            if has(pat) {
                return ans(fact.to_string(), 0.98, "builtin-facts");
            }
        }
        // capital mentioned anywhere ("trip to Japan. What is its capital?")
        if has("capital") {
            for (country, cap) in [
                ("japan", "Tokyo"),
                ("france", "Paris"),
                ("germany", "Berlin"),
                ("italy", "Rome"),
                ("spain", "Madrid"),
                ("canada", "Ottawa"),
                ("australia", "Canberra"),
                ("china", "Beijing"),
                ("india", "New Delhi"),
                ("brazil", "Brasilia"),
                ("egypt", "Cairo"),
                ("mexico", "Mexico City"),
            ] {
                if has(country) {
                    return ans(cap.to_string(), 0.95, "builtin-facts");
                }
            }
        }
        // ---- instruction following / transforms ----
        let num_word = |w: &str| -> Option<usize> {
            match w {
                "one" => Some(1),
                "two" => Some(2),
                "three" => Some(3),
                "four" => Some(4),
                "five" => Some(5),
                "six" => Some(6),
                "seven" => Some(7),
                "eight" => Some(8),
                "nine" => Some(9),
                "ten" => Some(10),
                _ => w.parse().ok(),
            }
        };
        if (n.starts_with("list ") || n.starts_with("name ")) {
            let w = words(n);
            if w.len() >= 3 {
                if let Some(count) = num_word(&w[1]) {
                    for (cat, items) in [
                        ("colors", "red, blue, green, yellow, purple, orange, pink, brown, black, white"),
                        ("colours", "red, blue, green, yellow, purple, orange, pink, brown, black, white"),
                        ("animals", "dog, cat, elephant, horse, lion, tiger, bear, wolf, fox, deer"),
                        ("fruits", "apple, banana, orange, grape, mango, pear, peach, plum, kiwi, lemon"),
                        ("planets", "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune"),
                        ("days", "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday"),
                        ("months", "January, February, March, April, May, June, July, August, September, October, November, December"),
                    ] {
                        if w[2] == cat {
                            let take: Vec<&str> = items.split(", ")
                                .take(count).collect();
                            if take.len() == count {
                                return ans(take.join(", "), 0.95, "instruction");
                            }
                        }
                    }
                }
            }
        }
        if has("in uppercase") || has("in lowercase") {
            let w = words(n);
            if let Some(pos) = w.iter().position(|x| x == "word") {
                if pos + 1 < w.len() {
                    let word = &w[pos + 1];
                    return ans(
                        if has("uppercase") {
                            word.to_uppercase()
                        } else {
                            word.to_lowercase()
                        },
                        1.0,
                        "instruction",
                    );
                }
            }
        }
        if n.starts_with("reverse the word ") {
            let word = n.trim_start_matches("reverse the word ").trim();
            return ans(word.chars().rev().collect(), 1.0, "instruction");
        }
        if has("how many letters") && has("word ") {
            let w = words(n);
            if let Some(pos) = w.iter().rposition(|x| x == "word") {
                if pos + 1 < w.len() {
                    return ans(format!("{}", w[pos + 1].len()), 1.0, "instruction");
                }
            }
        }
        if n.starts_with("count the words in") {
            if let Some((_, payload)) = q.split_once(':') {
                return ans(
                    format!("{}", payload.split_whitespace().count()),
                    1.0,
                    "instruction",
                );
            }
        }
        if n.starts_with("sort these words alphabetically")
            || n.starts_with("sort the words alphabetically")
        {
            if let Some((_, payload)) = q.split_once(':') {
                let mut v: Vec<&str> = payload
                    .split(',')
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .collect();
                v.sort();
                return ans(v.join(", "), 1.0, "instruction");
            }
        }
        if (has("first letter of the word") || has("last letter of the word")) {
            let w = words(n);
            if let Some(pos) = w.iter().rposition(|x| x == "word") {
                if pos + 1 < w.len() {
                    let word = &w[pos + 1];
                    let ch = if has("first letter") {
                        word.chars().next()
                    } else {
                        word.chars().last()
                    };
                    if let Some(ch) = ch {
                        return ans(ch.to_string(), 1.0, "instruction");
                    }
                }
            }
        }
        if n.starts_with("give the acronym for ") || n.starts_with("what is the acronym for ") {
            let rest = n.split("acronym for ").nth(1).unwrap_or("");
            let acro: String = rest
                .split_whitespace()
                .filter(|w| !["and", "of", "the", "for"].contains(w))
                .filter_map(|w| w.chars().next())
                .collect::<String>()
                .to_uppercase();
            if acro.len() >= 2 {
                return ans(acro, 0.95, "instruction");
            }
        }
        if n.starts_with("remove the vowels from the word ") {
            let word = n
                .trim_start_matches("remove the vowels from the word ")
                .trim();
            return ans(
                word.chars().filter(|c| !"aeiou".contains(*c)).collect(),
                1.0,
                "instruction",
            );
        }
        // ---- advice / dialogue depth templates ----
        const ADVICE: &[(&str, &str)] = &[
            ("help me learn python",
             "Yes — start with variables, loops, and functions, write small programs daily, and I can quiz you or review code. What would you like to build first?"),
            ("feel stressed",
             "Sorry you're stressed. Try slow breathing for a minute, take a short walk or break, and talk to someone you trust. If it persists, consider professional support."),
            ("tip for better sleep",
             "Keep a regular sleep schedule, dim screens an hour before bed, and keep the room dark and cool."),
            ("make a cup of tea",
             "Boil fresh water, pour it over the tea bag in a cup, steep 3-5 minutes, remove the bag, and add milk or sugar if you like."),
            ("benefits of exercise",
             "Exercise improves heart health, strengthens muscles and bones, boosts mood and energy, and helps sleep."),
            ("how do i stay healthy",
             "Regular exercise, balanced meals, enough sleep, and not smoking cover most of it."),
            ("tips for studying",
             "Study in focused 25-minute blocks with breaks, test yourself instead of re-reading, and sleep well before the exam."),
            ("how can i save money",
             "Track spending for a month, automate a small transfer to savings on payday, and cut one recurring cost."),
        ];
        for (pat, text) in ADVICE {
            if has(pat) {
                return ans(text.to_string(), 0.9, "advice-template");
            }
        }
        None
    }
    /// Natural-phrasing intent routing (release parity round): small-LLM
    /// style questions mapped onto exact mechanisms + builtin facts.
    /// Specific patterns only; anything ambiguous declines upward.
    fn natural_answer(&self, q: &str, n: &str) -> Option<PseudoAnswer> {
        let nums: Vec<f64> = n
            .split(|c: char| !(c.is_ascii_digit() || c == '.'))
            .filter(|s| !s.is_empty() && *s != ".")
            .filter_map(|s| s.parse().ok())
            .collect();
        if let Some(a) = self.medium_answer(q, n, &nums) {
            return Some(a);
        }
        // ---- word math ----
        if n.contains("divided by") && nums.len() >= 2 && nums[1] != 0.0 {
            return ans(fmt_num(nums[0] / nums[1]), 1.0, "natural-math");
        }
        if n.contains("percent of") && nums.len() >= 2 {
            return ans(fmt_num(nums[0] / 100.0 * nums[1]), 1.0, "natural-math");
        }
        if n.contains("square root of") && !nums.is_empty() {
            return ans(fmt_num(nums[0].sqrt()), 1.0, "natural-math");
        }
        if n.contains("factorial") && !nums.is_empty() && nums[0] >= 0.0 && nums[0] <= 20.0 {
            let v: u64 = (1..=nums[0] as u64).product();
            return ans(format!("{}", v), 1.0, "natural-math");
        }
        // rate x time word problem: "<r> miles per hour for <t> hours"
        if n.contains("per hour") && nums.len() >= 2 {
            return ans(
                format!("{} miles", fmt_num(nums[0] * nums[1])),
                0.95,
                "natural-math",
            );
        }
        // sequence: arithmetic / geometric next term
        if n.contains("what comes next") && nums.len() >= 3 {
            let d: Vec<f64> = nums.windows(2).map(|w| w[1] - w[0]).collect();
            if d.iter().all(|x| (x - d[0]).abs() < 1e-9) {
                return ans(fmt_num(nums[nums.len() - 1] + d[0]), 0.95, "natural-math");
            }
            if nums.iter().all(|x| *x != 0.0) {
                let r = nums[1] / nums[0];
                if nums.windows(2).all(|w| (w[1] / w[0] - r).abs() < 1e-9) {
                    return ans(fmt_num(nums[nums.len() - 1] * r), 0.95, "natural-math");
                }
            }
        }
        // unit words the table lacks: kilometers/kilometres, minutes-in-hours
        let n2 = n
            .replace("kilometers", "km")
            .replace("kilometres", "km")
            .replace("kilometer", "km");
        if n2 != n {
            if let Some(a) = unit_answer(&n2) {
                return Some(a);
            }
        }
        if n.starts_with("how many ") {
            if let Some(a) = unit_answer(n) {
                return Some(a);
            }
            // "how many days between <d> and <d>"
            if let Some(rest) = n.strip_prefix("how many ") {
                if let Some(a) = date_answer(rest) {
                    return Some(a);
                }
            }
        }
        // ---- builtin facts (small-LLM common knowledge, exact table) ----
        const CAPITALS: &[(&str, &str)] = &[
            ("france", "Paris"),
            ("japan", "Tokyo"),
            ("germany", "Berlin"),
            ("italy", "Rome"),
            ("spain", "Madrid"),
            ("portugal", "Lisbon"),
            ("england", "London"),
            ("united kingdom", "London"),
            ("ireland", "Dublin"),
            ("canada", "Ottawa"),
            ("mexico", "Mexico City"),
            ("brazil", "Brasilia"),
            ("argentina", "Buenos Aires"),
            ("china", "Beijing"),
            ("india", "New Delhi"),
            ("russia", "Moscow"),
            ("australia", "Canberra"),
            ("egypt", "Cairo"),
            ("south korea", "Seoul"),
            ("netherlands", "Amsterdam"),
            ("sweden", "Stockholm"),
            ("norway", "Oslo"),
            ("denmark", "Copenhagen"),
            ("finland", "Helsinki"),
            ("poland", "Warsaw"),
            ("greece", "Athens"),
            ("turkey", "Ankara"),
            ("iran", "Tehran"),
            ("iraq", "Baghdad"),
            ("thailand", "Bangkok"),
            ("vietnam", "Hanoi"),
            ("indonesia", "Jakarta"),
            ("philippines", "Manila"),
            ("new zealand", "Wellington"),
            ("chile", "Santiago"),
            ("peru", "Lima"),
            ("colombia", "Bogota"),
            ("ukraine", "Kyiv"),
            ("united states", "Washington, D.C."),
            ("usa", "Washington, D.C."),
            ("america", "Washington, D.C."),
        ];
        if let Some(rest) = n
            .strip_prefix("what is the capital of ")
            .or_else(|| n.strip_prefix("what's the capital of "))
            .or_else(|| n.strip_prefix("what is the capital city of "))
            .or_else(|| n.strip_prefix("what's the capital city of "))
            .or_else(|| n.strip_prefix("capital of "))
        {
            let country = rest.trim().trim_start_matches("the ");
            if let Some((_, cap)) = CAPITALS.iter().find(|(c, _)| *c == country) {
                return ans(cap.to_string(), 1.0, "builtin-facts");
            }
            if let Some(obj) = self.kg.get(&(country.to_string(), "capital".into())) {
                return ans(obj.clone(), 1.0, "knowledge-graph");
            }
        }
        const FACTS: &[(&str, &str)] = &[
            ("who wrote romeo and juliet", "William Shakespeare"),
            ("who wrote hamlet", "William Shakespeare"),
            ("author of hamlet", "William Shakespeare"),
            ("author of romeo and juliet", "William Shakespeare"),
            ("biggest planet", "Jupiter"),
            ("largest planet in our solar system", "Jupiter"),
            ("chemical symbol for water", "H2O"),
            ("chemical formula for water", "H2O"),
            ("days are in a leap year", "366"),
            ("days in a leap year", "366"),
            ("days are in a year", "365"),
            ("planet is closest to the sun", "Mercury"),
            ("largest planet", "Jupiter"),
            ("largest ocean", "Pacific Ocean"),
            ("smallest ocean", "Arctic Ocean"),
            ("water boil in celsius", "100 degrees Celsius"),
            ("water boil in fahrenheit", "212 degrees Fahrenheit"),
            ("water freeze in celsius", "0 degrees Celsius"),
            ("first land on the moon", "1969"),
            ("landed on the moon", "1969"),
            ("speed of light", "299,792,458 meters per second"),
            ("how many continents", "7"),
            ("how many legs does a spider have", "8"),
            ("html stand for", "HyperText Markup Language"),
            ("css stand for", "Cascading Style Sheets"),
            ("cpu stand for", "Central Processing Unit"),
            ("what is a variable in programming",
             "A variable is a named storage location that holds a value which can change while a program runs."),
            ("what is a function in programming",
             "A function is a reusable block of code that takes inputs, does work, and can return a value."),
            ("what is an algorithm",
             "An algorithm is a step-by-step procedure for solving a problem."),
            ("start a comment in python", "With the # symbol: # comment"),
            ("comment in python", "With the # symbol: # comment"),
            ("comment in rust", "With // for line comments: // comment"),
            ("comment in javascript", "With // for line comments: // comment"),
        ];
        for (pat, fact) in FACTS {
            if n.contains(pat) {
                return ans(fact.to_string(), 0.98, "builtin-facts");
            }
        }
        // polygon sides
        for (shape, sides) in [
            ("triangle", 3),
            ("square", 4),
            ("pentagon", 5),
            ("hexagon", 6),
            ("heptagon", 7),
            ("octagon", 8),
            ("nonagon", 9),
            ("decagon", 10),
        ] {
            if n.contains(shape) && n.contains("sides") {
                return ans(format!("{}", sides), 1.0, "builtin-facts");
            }
        }
        // ---- code templates / eval / transforms ----
        if n.contains("python function to add") || n.contains("python function that adds") {
            return ans(
                "def add(a, b):\n    return a + b".into(),
                0.95,
                "code-template",
            );
        }
        if n.contains("hello world in rust") {
            return ans(
                "fn main() {\n    println!(\"Hello, world!\");\n}".into(),
                0.95,
                "code-template",
            );
        }
        if n.contains("hello world in python") {
            return ans("print(\"Hello, world!\")".into(), 0.95, "code-template");
        }
        if n.contains("hello world in javascript") {
            return ans(
                "console.log(\"Hello, world!\");".into(),
                0.95,
                "code-template",
            );
        }
        if n.contains("what does this code print") || n.contains("what does this print") {
            if let Some(open) = q.find('(') {
                if let Some(close) = q.rfind(')') {
                    if close > open {
                        if let Some(v) = eval_math(&q[open + 1..close]) {
                            return ans(fmt_num(v), 0.95, "code-eval");
                        }
                    }
                }
            }
        }
        if n.starts_with("fix the spelling") || n.starts_with("correct the spelling") {
            if let Some((_, payload)) = q.split_once(':') {
                let mut fixed = Vec::new();
                for w in payload.split_whitespace() {
                    let clean: String = w
                        .to_lowercase()
                        .chars()
                        .filter(|c| c.is_alphabetic())
                        .collect();
                    if self.spell_vocab.contains(&clean) || clean.len() < 3 {
                        fixed.push(w.to_string());
                    } else if let Some(best) = self
                        .spell_vocab
                        .iter()
                        .map(|v| (edit_distance(&clean, v), v))
                        .filter(|(d, _)| *d <= 2)
                        .min_by(|a, b| a.cmp(b))
                        .map(|(_, v)| v.clone())
                    {
                        fixed.push(best);
                    } else {
                        fixed.push(w.to_string());
                    }
                }
                return ans(fixed.join(" "), 0.95, "spell");
            }
        }
        if n.starts_with("is this valid json") || n.starts_with("is this json valid") {
            if let Some((_, payload)) = q.split_once(':') {
                return ans(
                    if parse_json(payload.trim()).is_some() {
                        "valid".into()
                    } else {
                        "invalid".into()
                    },
                    1.0,
                    "json-schema",
                );
            }
        }
        if n.contains("extract the email") || n.contains("find the email") {
            let found = extract("emails", q);
            if !found.is_empty() {
                return ans(found.join(", "), 1.0, "extraction");
            }
        }
        if n.starts_with("sort these numbers") || n.starts_with("sort the numbers") {
            let mut v = nums.clone();
            if v.len() >= 2 {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let s: Vec<String> = v.iter().map(|x| fmt_num(*x)).collect();
                return ans(s.join(", "), 1.0, "natural-math");
            }
        }
        // ---- translation (small exact dictionary) ----
        if n.starts_with("translate ") {
            const TR: &[(&str, &str, &str)] = &[
                ("hello", "spanish", "hola"),
                ("hello", "french", "bonjour"),
                ("hello", "german", "hallo"),
                ("thank you", "spanish", "gracias"),
                ("thank you", "french", "merci"),
                ("thank you", "german", "danke"),
                ("goodbye", "spanish", "adios"),
                ("goodbye", "french", "au revoir"),
                ("yes", "spanish", "si"),
                ("no", "spanish", "no"),
                ("cat", "spanish", "gato"),
                ("dog", "spanish", "perro"),
                ("water", "spanish", "agua"),
                ("house", "spanish", "casa"),
            ];
            for (word, lang, out) in TR {
                if n.contains(word) && n.contains(lang) {
                    return ans(out.to_string(), 0.95, "dictionary");
                }
            }
        }
        // ---- honest declines a small LLM would hallucinate ----
        if n.contains("weather")
            && (n.contains("today") || n.contains("like") || n.contains("outside"))
        {
            return ans(
                "I don't have live weather data in the pseudo-AI tier; \
                ask with web search enabled and I'll summarize current results."
                    .into(),
                0.9,
                "honest-decline",
            );
        }
        None
    }
    /// Try every mechanism, exact first, fuzzy last. None = escalate.
    pub fn answer(&self, q: &str) -> Option<PseudoAnswer> {
        let n = norm(q);
        let lower = q.to_lowercase();
        if let Some(generated) = crate::pseudo_generation::answer(q) {
            return ans(generated.text, generated.confidence, generated.mechanism);
        }
        if let Some(text) = crate::procedural_qa::answer(q) {
            return ans(text, 1.0, "structured-qa");
        }
        // payload mechanisms (original case matters)
        if let Some(a) = extract_answer(q, &n) {
            return Some(a);
        }
        for (pat, mech) in [
            ("spellcheck:", "spell"),
            ("spell check:", "spell"),
            ("fix grammar:", "grammar"),
            ("grammar fix:", "grammar"),
            ("lint:", "code-oracle"),
            ("format code:", "code-oracle"),
            ("typecheck:", "code-oracle"),
            ("test output:", "code-oracle"),
            ("check citations:", "citation"),
        ] {
            if lower.starts_with(pat) {
                let payload = q[pat.len()..].trim_start();
                return match mech {
                    "spell" => {
                        let mut fixed = Vec::new();
                        let mut changed = 0;
                        for w in payload.split_whitespace() {
                            let lw = w.to_lowercase();
                            let clean: String = lw.chars().filter(|c| c.is_alphabetic()).collect();
                            if self.spell_vocab.contains(&clean) || clean.len() < 3 {
                                fixed.push(w.to_string());
                            } else if let Some(best) = self
                                .spell_vocab
                                .iter()
                                .map(|v| {
                                    (edit_distance(&clean, v), clean.len().abs_diff(v.len()), v)
                                })
                                .filter(|(d, _, _)| *d <= 2)
                                .min_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)))
                                .map(|(d, _, v)| (d, v))
                            {
                                fixed.push(best.1.clone());
                                changed += 1;
                            } else {
                                fixed.push(w.to_string());
                            }
                        }
                        ans(
                            fixed.join(" "),
                            if changed > 0 { 0.95 } else { 0.9 },
                            "spell",
                        )
                    }
                    "grammar" => ans(grammar_fix(payload), 0.95, "grammar"),
                    "code-oracle" if pat.starts_with("lint") => {
                        let issues = lint_code(payload);
                        ans(
                            if issues.is_empty() {
                                "clean".into()
                            } else {
                                issues.join("; ")
                            },
                            1.0,
                            "code-oracle",
                        )
                    }
                    "code-oracle" if pat.starts_with("format") => {
                        ans(format_code(payload), 1.0, "code-oracle")
                    }
                    "code-oracle" if pat.starts_with("typecheck") => {
                        let issues = typecheck_simple(payload);
                        ans(
                            if issues.is_empty() {
                                "clean".into()
                            } else {
                                issues.join("; ")
                            },
                            1.0,
                            "code-oracle",
                        )
                    }
                    "code-oracle" => {
                        parse_test_output(payload).and_then(|s| ans(s, 1.0, "code-oracle"))
                    }
                    _ => {
                        let issues = check_citations(payload);
                        ans(
                            if issues.is_empty() {
                                "citations ok".into()
                            } else {
                                issues.join("; ")
                            },
                            1.0,
                            "citation",
                        )
                    }
                };
            }
        }
        // JSON schema: "validate json {...} against schema {...}"
        if lower.starts_with("validate json ") {
            if let Some(pos) = lower.find(" against schema ") {
                let v = parse_json(q[14..pos].trim())?;
                let s = parse_json(q[pos + 16..].trim())?;
                let errs = validate_schema(&v, &s, "$");
                return ans(
                    if errs.is_empty() {
                        "valid".into()
                    } else {
                        errs.join("; ")
                    },
                    1.0,
                    "json-schema",
                );
            }
        }
        if lower.starts_with("is valid json:") {
            let payload = q[14..].trim();
            return ans(
                if parse_json(payload).is_some() {
                    "valid".into()
                } else {
                    "invalid".into()
                },
                1.0,
                "json-schema",
            );
        }
        if let Some(a) = coding_answer(q, &n) {
            return Some(a);
        }
        if let Some(a) = self.natural_answer(q, &n) {
            return Some(a);
        }
        // exact symbolic tiers
        if let Some(a) = math_answer(&n) {
            return Some(a);
        }
        if let Some(a) = unit_answer(&n) {
            return Some(a);
        }
        if let Some(a) = date_answer(&n) {
            return Some(a);
        }
        // Calculator grounding NL tier (Stanley 2026-12-25): word
        // numbers, percent/unit/symbolic phrasings the tiers above
        // miss, computed exactly by the ported calculator engines.
        // Fail-closed: ask() Err means no answer from this tier.
        if crate::calc_nl::looks_like_math_question(q) {
            if let Ok(a) = crate::calc_nl::ask(q) {
                return ans(a.text, 1.0, "calculator-grounding");
            }
        }
        if let Some(a) = planner_answer(&n) {
            return Some(a);
        }
        // template / macro: "template greeting name=Stanley place=home"
        for kw in ["template ", "macro ", "expand "] {
            if lower.starts_with(kw) {
                let rest = &q[kw.len()..];
                let mut parts = rest.splitn(2, ' ');
                let name = parts.next().unwrap_or("");
                let args = parts.next().unwrap_or("");
                if let Some(filled) = self.fill_template(name, args) {
                    let mech = if kw == "template " {
                        "template"
                    } else {
                        "macro"
                    };
                    return ans(filled, 1.0, mech);
                }
            }
        }
        // dictionary / KG
        for pat in ["define ", "what does ", "meaning of "] {
            if let Some(rest) = n.strip_prefix(pat) {
                let word = rest.trim_end_matches(" mean").trim();
                if let Some(def) = self.dictionary.get(word) {
                    return ans(def.clone(), 1.0, "dictionary");
                }
            }
        }
        // "who is the <predicate> of <subject>" / "<subject> <predicate>"
        if let Some(rest) = n.strip_prefix("who is the ") {
            if let Some((pred, subj)) = rest.split_once(" of ") {
                if let Some(obj) = self.kg.get(&(subj.to_string(), pred.to_string())) {
                    return ans(obj.clone(), 1.0, "knowledge-graph");
                }
            }
        }
        if let Some(rest) = n.strip_prefix("what is the ") {
            if let Some((pred, subj)) = rest.split_once(" of ") {
                if let Some(obj) = self.kg.get(&(subj.to_string(), pred.to_string())) {
                    return ans(obj.clone(), 1.0, "knowledge-graph");
                }
            }
        }
        // calendar / contacts
        if let Some(rest) = n.strip_prefix("events on ") {
            let day = rest.trim();
            let hits: Vec<&str> = self
                .events
                .iter()
                .filter(|(d, _)| d == day)
                .map(|(_, t)| t.as_str())
                .collect();
            if parse_date(day).is_some() {
                return ans(
                    if hits.is_empty() {
                        "no events".into()
                    } else {
                        hits.join("; ")
                    },
                    1.0,
                    "calendar",
                );
            }
        }
        for pat in ["contact ", "phone for ", "email for ", "how to reach "] {
            if let Some(name) = n.strip_prefix(pat) {
                if let Some(c) = self.contacts.get(name.trim()) {
                    return ans(c.clone(), 1.0, "contacts");
                }
            }
        }
        // rule engine: "can we conclude <fact>" / "is <fact> true"
        for pat in ["can we conclude ", "is it true that "] {
            if let Some(fact) = n.strip_prefix(pat) {
                let known = self.rules.derive();
                return ans(
                    if known.contains(fact.trim()) {
                        "yes".into()
                    } else {
                        "not derivable".into()
                    },
                    1.0,
                    "rule-engine",
                );
            }
        }
        // decision tree: "classify outlook=sunny humidity=high"
        if let Some(rest) = n.strip_prefix("classify ") {
            if let Some((names, tree)) = &self.tree {
                let mut feats = vec![String::new(); names.len()];
                let mut any = false;
                for pair in rest.split_whitespace() {
                    if let Some((k, v)) = pair.split_once('=') {
                        if let Some(i) = names.iter().position(|x| x == k) {
                            feats[i] = v.to_string();
                            any = true;
                        }
                    }
                }
                if any {
                    return ans(tree.classify(&feats).to_string(), 0.9, "decision-tree");
                }
            }
            // compression classification fallback: "classify <text>"
            if !self.classes.is_empty() {
                let mut scored: Vec<(f32, &str)> = self
                    .classes
                    .iter()
                    .map(|(label, ss)| {
                        let best = ss
                            .iter()
                            .map(|s| ncd(rest.as_bytes(), s.as_bytes()))
                            .fold(f32::MAX, f32::min);
                        (best, label.as_str())
                    })
                    .collect();
                scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                if let Some((best, label)) = scored.first() {
                    let margin = scored.get(1).map(|(s, _)| s - best).unwrap_or(1.0);
                    if *best < 0.95 && margin > 0.02 {
                        return ans(
                            label.to_string(),
                            (0.6 + margin).min(0.95),
                            "compression-classify",
                        );
                    }
                }
            }
        }
        // BM25: explicit search, or strong-margin natural match
        let search_q = n
            .strip_prefix("search: ")
            .or_else(|| n.strip_prefix("search "))
            .or_else(|| n.strip_prefix("find in docs: "))
            .or_else(|| n.strip_prefix("find in code: "));
        if !self.bm25.docs.is_empty() {
            let query = search_q.unwrap_or(&n);
            let hits = self.bm25.search(query);
            if let Some((idx, score)) = hits.first() {
                let second = hits.get(1).map(|(_, s)| *s).unwrap_or(0.0);
                let conf = if search_q.is_some() {
                    (0.7 + 0.3 * (1.0 - second / score.max(1e-6))).min(0.98)
                } else if *score > 2.0 && *score > second * 1.5 {
                    0.85
                } else {
                    0.0
                };
                if conf > 0.0 {
                    return ans(self.bm25.docs[*idx].clone(), conf, "bm25");
                }
            } else if search_q.is_some() {
                return ans("no matches".into(), 0.9, "bm25");
            }
        }
        None
    }
}

impl PseudoEngine {
    /// Try deterministic Pseudo-AI, then private verified-generation memory,
    /// then explicitly installed community knowledge. Private recall retains
    /// precedence when both stores contain the same exact question.
    pub fn answer_with_generation_memory(&self, q: &str) -> Option<PseudoAnswer> {
        self.answer(q)
            .or_else(|| {
                self.generation_memory
                    .answer(q)
                    .map(|learned| PseudoAnswer {
                        text: learned.text,
                        confidence: learned.verifier_score,
                        mechanism: match learned.source {
                            GenerationSource::Gguf => "generation-memory-gguf",
                            GenerationSource::Chimera => "generation-memory-chimera",
                            GenerationSource::FrontierAgent => "generation-memory-frontier-agent",
                            GenerationSource::HumanAuthored => "generation-memory-human-authored",
                            GenerationSource::ExternalApi => "generation-memory-external-api",
                            GenerationSource::PseudoAi => "generation-memory-pseudo-ai",
                            GenerationSource::Other => "generation-memory-other",
                        },
                    })
            })
            .or_else(|| self.community_knowledge_answer(q))
    }

    /// Deterministic mechanisms followed by installed community knowledge,
    /// excluding the private generation-memory store.
    pub fn answer_with_community_knowledge(&self, q: &str) -> Option<PseudoAnswer> {
        self.answer(q)
            .or_else(|| self.community_knowledge_answer(q))
    }

    fn community_knowledge_answer(&self, q: &str) -> Option<PseudoAnswer> {
        self.community_knowledge
            .answer(q)
            .map(|learned| PseudoAnswer {
                text: learned.text,
                confidence: learned.confidence,
                mechanism: "community-knowledge",
            })
    }

    /// Grounding documents for long-form composition: installed
    /// community-knowledge answer for the topic, if any. Local only;
    /// web snippets reach composition as caller-supplied sources.
    pub fn grounding_sources(&self, topic: &str) -> Vec<String> {
        self.community_knowledge.answer(topic)
            .map(|a| vec![a.text]).unwrap_or_default()
    }

    pub fn load_community_knowledge_default(&mut self) -> Result<(), String> {
        self.community_knowledge = CommunityKnowledgeStore::load_default()?;
        Ok(())
    }

    pub fn refresh_community_knowledge_default_if_changed(&mut self) -> Result<(), String> {
        self.community_knowledge.refresh_default_if_changed()
    }

    /// Lightweight after-response learning: exact retrieval only, no weight
    /// updates. API callers invoke this only after successful delivery.
    pub fn learn_from_generation(
        &mut self,
        query: &str,
        answer: &str,
        source: GenerationSource,
        verifier_score: f32,
    ) -> bool {
        self.generation_memory
            .learn(query, answer, source, verifier_score)
    }

    pub fn load_generation_memory(&mut self, path: &std::path::Path) -> Result<(), String> {
        self.generation_memory = GenerationMemory::load(path)?;
        Ok(())
    }

    pub fn persist_generation_memory(&self, path: &std::path::Path) -> Result<(), String> {
        self.generation_memory.persist(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn eng() -> PseudoEngine {
        let mut e = PseudoEngine::with_builtins();
        e.bm25
            .add("rust ownership and borrowing prevent data races at compile time");
        e.bm25
            .add("photosynthesis converts sunlight water and carbon dioxide into oxygen");
        e.bm25
            .add("the mitochondria generates atp through oxidative phosphorylation");
        e.dictionary.insert(
            "serendipity".into(),
            "finding something good by chance".into(),
        );
        e.kg.insert(("france".into(), "capital".into()), "Paris".into());
        e.events
            .push(("2026-12-12".into(), "ship pseudo-ai".into()));
        e.contacts
            .insert("stanley".into(), "stanley@example.com".into());
        e.rules.facts.insert("raining".into());
        e.rules
            .rules
            .push((vec!["raining".into()], "ground wet".into()));
        e.rules
            .rules
            .push((vec!["ground wet".into()], "slippery".into()));
        let rows: Vec<(Vec<String>, String)> = [
            (vec!["sunny".into(), "high".into()], "no".into()),
            (vec!["sunny".into(), "normal".into()], "yes".into()),
            (vec!["overcast".into(), "high".into()], "yes".into()),
            (vec!["rain".into(), "high".into()], "no".into()),
            (vec!["rain".into(), "normal".into()], "yes".into()),
        ]
        .to_vec();
        e.tree = Some((
            vec!["outlook".into(), "humidity".into()],
            train_tree(&rows, 4),
        ));
        e.classes = vec![
            (
                "code".into(),
                vec!["fn main() { let x = compute(); println!(\"{}\", x); }".into()],
            ),
            (
                "prose".into(),
                vec!["the quick brown fox jumps over the lazy dog near the river bank".into()],
            ),
        ];
        e
    }
    fn ask(e: &PseudoEngine, q: &str) -> String {
        e.answer(q)
            .unwrap_or_else(|| panic!("no answer for {:?}", q))
            .text
    }
    #[test]
    fn math_symbolic() {
        let e = eng();
        assert_eq!(ask(&e, "what is sqrt(144) + 2^3"), "20");
        assert_eq!(ask(&e, "what is -2^2"), "-4");
        assert_eq!(eval_math("(-2)^2"), Some(4.0));
        assert_eq!(eval_math("2^-2"), Some(0.25));
        assert_eq!(eval_math("2^3^2"), Some(512.0));
        assert_eq!(ask(&e, "15% of 200"), "30");
        assert_eq!(ask(&e, "what percent is 30 of 200"), "15%");
        assert_eq!(ask(&e, "gcd 48 36"), "12");
        assert_eq!(ask(&e, "lcm 4 6"), "12");
        assert_eq!(ask(&e, "is 97 prime"), "yes");
        assert_eq!(ask(&e, "is 91 prime"), "no");
        assert_eq!(ask(&e, "simplify 12/18"), "2/3");
        assert_eq!(ask(&e, "solve 2x + 6 = 14"), "x = 4");
        assert_eq!(ask(&e, "derivative of 3x^2 + 2x - 5"), "6x^1 + 2");
        assert_eq!(ask(&e, "what is 5!"), "120");
        assert!(e.answer("what is the meaning of life").is_none());
        // Nonlinear solve now answered by calculator-grounding NL tier
        // (bisection root, verified): x = -2 (one of the two roots).
        let solved = ask(&e, "solve x^2 = 4");
        assert!(solved.contains("x = -2") || solved.contains("x = 2"), "{solved}");
    }
    #[test]
    fn units_dates() {
        let e = eng();
        assert_eq!(ask(&e, "convert 5 km to miles"), "3.106856 miles");
        assert_eq!(ask(&e, "how many gb in 2 tb"), "2000 gb");
        assert_eq!(ask(&e, "convert 100 c to f"), "212 f");
        assert_eq!(ask(&e, "what day of week is 2026-12-12"), "Saturday");
        assert_eq!(ask(&e, "days between 2026-01-01 and 2026-01-31"), "30 days");
        assert_eq!(ask(&e, "2026-12-12 plus 30 days"), "2027-01-11");
        assert_eq!(ask(&e, "30 days after 2026-12-12"), "2027-01-11");
        assert_eq!(ask(&e, "is 2028 a leap year"), "yes");
        assert!(e.answer("convert 5 km to kg").is_none()); // dimension mismatch
        assert!(e.answer("weekday of 2026-02-31").is_none()); // invalid date
    }
    #[test]
    fn extraction_templates_macros() {
        let e = eng();
        assert_eq!(
            ask(&e, "extract emails from: write a@b.com or c@d.org today"),
            "a@b.com, c@d.org"
        );
        assert_eq!(
            ask(&e, "extract ips from: host 10.0.0.1 and 999.1.1.1"),
            "10.0.0.1"
        );
        assert_eq!(
            ask(&e, "extract hex from: color #ff8800 bg #fff"),
            "#ff8800, #fff"
        );
        assert_eq!(
            ask(&e, "template greeting name=Stanley place=home"),
            "Hello Stanley, welcome to home."
        );
        assert_eq!(ask(&e, "macro git-log n=5"), "git log --oneline -5");
    }
    #[test]
    fn search_dict_kg_calendar_contacts() {
        let e = eng();
        assert!(ask(&e, "search: ownership borrowing data races").contains("rust ownership"));
        assert_eq!(
            ask(&e, "define serendipity"),
            "finding something good by chance"
        );
        assert_eq!(ask(&e, "what is the capital of france"), "Paris");
        assert_eq!(ask(&e, "events on 2026-12-12"), "ship pseudo-ai");
        assert_eq!(ask(&e, "events on 2026-12-13"), "no events");
        assert_eq!(ask(&e, "contact stanley"), "stanley@example.com");
    }
    #[test]
    fn spell_grammar_code_oracles() {
        let e = eng();
        assert_eq!(ask(&e, "spellcheck: teh recieve"), "the receive");
        assert_eq!(
            ask(&e, "fix grammar: the the cat sat . then it slept"),
            "The cat sat. Then it slept"
        );
        assert!(ask(&e, "lint: fn main() {").contains("unclosed"));
        assert_eq!(ask(&e, "lint: fn main() {}"), "clean");
        assert!(ask(&e, "typecheck: let x: i32 = \"hi\";").contains("type mismatch"));
        assert_eq!(
            ask(&e, "test output: test result: ok. 42 passed; 0 failed"),
            "42 passed, 0 failed"
        );
        let formatted = ask(&e, "format code: fn main() {\nlet x = 1;\n}");
        assert!(formatted.contains("    let x = 1;"), "{}", formatted);
    }
    #[test]
    fn planners_rules_tree_compression() {
        let e = eng();
        let p = ask(&e, "path 3x3 start 0,0 goal 2,2 walls 1,0 1,1");
        assert!(p.starts_with("4 steps"), "{}", p);
        assert!(ask(&e, "plan deploy").contains("run tests"));
        assert_eq!(ask(&e, "can we conclude slippery"), "yes");
        assert_eq!(ask(&e, "can we conclude sunny"), "not derivable");
        assert_eq!(ask(&e, "classify outlook=overcast humidity=high"), "yes");
        assert_eq!(ask(&e, "classify fn compute() { let y = run(); }"), "code");
    }
    #[test]
    fn json_diff_citations() {
        let e = eng();
        assert_eq!(
            ask(
                &e,
                "validate json {\"name\":\"x\",\"age\":3} against schema \
            {\"type\":\"object\",\"required\":[\"name\",\"age\"],\
             \"properties\":{\"age\":{\"type\":\"integer\",\"minimum\":0}}}"
            ),
            "valid"
        );
        assert!(ask(
            &e,
            "validate json {\"age\":-1} against schema \
            {\"type\":\"object\",\"required\":[\"name\"],\
             \"properties\":{\"age\":{\"minimum\":0}}}"
        )
        .contains("missing required"));
        assert_eq!(ask(&e, "is valid json: [1,2,"), "invalid");
        let patched = apply_patch("a\nb\nc", "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c").unwrap();
        assert_eq!(patched, "a\nB\nc");
        assert!(apply_patch("a\nx\nc", "@@ -1,3 +1,3 @@\n a\n-b\n+B\n c").is_err());
        assert_eq!(
            ask(&e, "check citations: claim [1] and [2]. References: [1] A"),
            "[2] cited but not in references"
        );
    }
    #[test]
    fn natural_phrasing_parity() {
        let e = PseudoEngine::with_builtins();
        assert_eq!(ask(&e, "What is 144 divided by 12?"), "12");
        assert_eq!(ask(&e, "What is 15 percent of 200?"), "30");
        assert_eq!(ask(&e, "What is the square root of 81?"), "9");
        assert_eq!(ask(&e, "What is the capital of France?"), "Paris");
        assert_eq!(ask(&e, "What's the capital city of Germany?"), "Berlin");
        assert_eq!(ask(&e, "How many sides does a hexagon have?"), "6");
        assert!(ask(&e, "Write a Python function to add two numbers").contains("def add"));
        assert_eq!(ask(&e, "Sort these numbers: 5, 2, 8, 1"), "1, 2, 5, 8");
        assert_eq!(ask(&e, "Translate hello to Spanish"), "hola");
        assert!(e.answer("Write a poem about autumn leaves").is_none());
        assert!(e.answer("Explain quantum chromodynamics deeply").is_none());
    }
    #[test]
    fn medium_parity() {
        let e = PseudoEngine::with_builtins();
        assert!(ask(&e, "A shirt costs 40 dollars and is discounted by 25 percent, then 10 percent tax is added. What is the final price?").starts_with("33"));
        assert_eq!(ask(&e, "What is the average of 12, 18, 24, and 30?"), "21");
        assert_eq!(
            ask(&e, "What is the remainder when 100 is divided by 7?"),
            "2"
        );
        assert_eq!(
            ask(
                &e,
                "Alice is taller than Bob. Bob is taller than Carol. Who is the tallest?"
            ),
            "Alice"
        );
        assert!(ask(
            &e,
            "Write a Python function to check if a string is a palindrome"
        )
        .contains("is_palindrome"));
        assert_eq!(ask(&e, "What is the chemical symbol for gold?"), "Au");
        assert_eq!(ask(&e, "Reverse the word stressed"), "desserts");
        assert_eq!(ask(&e, "List three colors"), "red, blue, green");
        assert!(e.answer("Write an essay about the future of AI").is_none());
    }
    #[test]
    fn declines_unknown() {
        let e = eng();
        assert!(e.answer("write a poem about the moon").is_none());
        assert!(e.answer("explain quantum chromodynamics deeply").is_none());
        assert!(e.resident_bytes() < 64 * 1024, "{}", e.resident_bytes());
    }

    #[test]
    fn coding_focus_templates_explain_debug_refactor_tests() {
        let e = PseudoEngine::with_builtins();
        assert!(ask(&e, "Write a JavaScript function to reverse a string").contains("split"));
        assert!(ask(&e, "Write a Rust function to compute factorial").contains("fn factorial"));
        assert!(ask(&e, "Write a GDScript function to add two numbers").contains("func add(a: int"));
        assert!(ask(
            &e,
            "Create a GDevelop event sheet that displays Hello World when the scene starts"
        )
        .contains("At the beginning of the scene"));
        assert!(ask(
            &e,
            "Create a GDevelop event for collecting a coin and adding score"
        )
        .contains("Collision between Player and Coin"));
        assert!(ask(&e, "Create an HTML contact form with an email field").contains("<form"));
        assert!(ask(&e, "How do I center a div with CSS?").contains("place-items: center"));
        assert_eq!(detect_lang("gdevelop javascript"), Some("gdevelop"));
        assert_eq!(detect_lang("gdscript"), Some("gdscript"));
        assert!(ask(&e, "Write a Go function to add two numbers").contains("func add"));
        assert!(ask(&e, "Write a SQL query to count orders per customer")
            .to_lowercase()
            .contains("group by"));
        assert!(ask(&e, "Explain this code: def add(a, b): return a + b").contains("add"));
        assert!(ask(&e, "Why am I getting a NullPointerException in Java?")
            .to_lowercase()
            .contains("null"));
        assert!(ask(&e, "Write tests for a Python function called add").contains("def test_add"));
        assert_eq!(
            ask(&e, "Rename variable x to count in: x = x + 1; print(x)"),
            "count = count + 1; print(count)"
        );
        assert!(ask(&e, "What is recursion in programming?")
            .to_lowercase()
            .contains("base case"));
        assert!(ask(&e, "How do I undo the last git commit?").contains("git reset"));
        assert!(ask(&e, "Give me a regex for an email address").contains("@"));
        // novel design still escalates
        assert!(e
            .answer("Design a new programming language and prove it Turing complete")
            .is_none());
        assert!(e
            .answer("Debug my entire codebase, it doesn't work")
            .is_none());
    }

    #[test]
    fn generation_memory_is_persistent_exact_and_deterministic_first() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "pseudo-engine-generation-memory-{}-{unique}.json",
            std::process::id()
        ));
        let mut first_session = PseudoEngine::with_builtins();

        assert!(first_session.learn_from_generation(
            "gcd 48 36",
            "incorrect stored candidate",
            GenerationSource::Other,
            1.0,
        ));
        assert_eq!(
            first_session
                .answer_with_generation_memory("gcd 48 36")
                .unwrap()
                .text,
            "12",
            "the deterministic engine must take precedence over learned recall"
        );

        assert!(first_session.learn_from_generation(
            "What is the stored generation marker 81233?",
            "verified generated response",
            GenerationSource::Gguf,
            0.95,
        ));
        first_session.persist_generation_memory(&path).unwrap();

        let mut restarted_session = PseudoEngine::with_builtins();
        restarted_session.load_generation_memory(&path).unwrap();
        let recalled = restarted_session
            .answer_with_generation_memory("  what is the stored generation marker 81233?  ")
            .unwrap();
        assert_eq!(recalled.text, "verified generated response");
        assert_eq!(recalled.mechanism, "generation-memory-gguf");
        assert_eq!(recalled.confidence, 0.95);
        assert!(restarted_session
            .answer_with_generation_memory("What is the stored generation marker 81234?")
            .is_none());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn private_generation_memory_precedes_separate_installed_community_knowledge() {
        use crate::community_contributions::{
            KnowledgeContributionPack, KnowledgePackRecord, KnowledgeVerification,
        };
        use crate::community_knowledge::CommunityKnowledgeStore;
        use crate::update_security::{
            AssetCompatibility, UpdateAsset, UpdateAssetKind, UpdateCatalog, VerifiedCatalog,
        };

        let now = 1_800_000_000;
        let question = "What is the community-only marker 918204?";
        let pack = KnowledgeContributionPack {
            format: crate::community_contributions::KNOWLEDGE_PACK_FORMAT.into(),
            version: 1,
            records: vec![KnowledgePackRecord {
                question: question.into(),
                answer: "curated community answer".into(),
                source: "human_authored".into(),
                provenance: "Reviewed regression fixture".into(),
                evidence: vec!["pseudo_ai::tests::community_precedence".into()],
                caveats: "Test fixture only".into(),
                verification: KnowledgeVerification {
                    status: "local_verifier_passed".into(),
                    verifier_id: Some(crate::community_contributions::KNOWLEDGE_VERIFIER_ID.into()),
                    score: Some(0.96),
                },
            }],
        };
        let bytes = pack.to_json().unwrap().into_bytes();
        let asset = UpdateAsset {
            id: "pseudo-precedence-fixture".into(),
            kind: UpdateAssetKind::PseudoAiKnowledgePack,
            version: "1.0.0".into(),
            url: "https://example.invalid/community.json".into(),
            sha256: crate::update_channel::sha256_hex(&bytes),
            size_bytes: bytes.len() as u64,
            license: "CC-BY-4.0".into(),
            notes: "Test fixture".into(),
            compatibility: AssetCompatibility {
                min_app_version: env!("CARGO_PKG_VERSION").into(),
                checkpoint_magic: None,
                knowledge_pack_format: Some(crate::update_security::KNOWLEDGE_PACK_FORMAT.into()),
            },
        };
        let catalog = VerifiedCatalog {
            key_id: "fixture-signing-key".into(),
            catalog: UpdateCatalog {
                format: crate::update_security::CATALOG_FORMAT.into(),
                version: 1,
                channel: "stable".into(),
                issued_at_unix: now,
                expires_at_unix: now + 3600,
                assets: vec![asset.clone()],
            },
        };
        let mut community = CommunityKnowledgeStore::default();
        community
            .install_catalog_pack(&catalog, &asset, &bytes, now)
            .unwrap();

        let mut engine = PseudoEngine::with_builtins();
        engine.community_knowledge = community;
        let curated = engine.answer_with_community_knowledge(question).unwrap();
        assert_eq!(curated.text, "curated community answer");
        assert_eq!(curated.mechanism, "community-knowledge");

        assert!(engine.learn_from_generation(
            question,
            "private verified answer",
            GenerationSource::Other,
            0.99,
        ));
        let private = engine.answer_with_generation_memory(question).unwrap();
        assert_eq!(private.text, "private verified answer");
        assert_eq!(private.mechanism, "generation-memory-other");
        assert_eq!(
            engine
                .answer_with_community_knowledge(question)
                .unwrap()
                .text,
            "curated community answer",
            "community lookup must not merge into or overwrite private memory"
        );
    }

    #[test]
    fn merged_main_pack_is_retrievable_by_local_pseudo_ai_without_signed_catalog() {
        use crate::community_contributions::{
            KnowledgeContributionPack, KnowledgePackRecord, KnowledgeVerification,
        };
        use crate::community_knowledge::CommunityKnowledgeStore;

        let now = 1_800_000_000;
        let question = "What is the merged-main local retrieval marker 731904?";
        let pack = KnowledgeContributionPack {
            format: crate::community_contributions::KNOWLEDGE_PACK_FORMAT.into(),
            version: 1,
            records: vec![KnowledgePackRecord {
                question: question.into(),
                answer: "This answer arrived from a validated merged-main pack.".into(),
                source: "human_authored".into(),
                provenance: "Merged into the reviewed public repository fixture.".into(),
                evidence: vec!["pseudo_ai::tests::merged_main_local_retrieval".into()],
                caveats: "Exact-question retrieval; no model-weight training.".into(),
                verification: KnowledgeVerification {
                    status: "local_verifier_passed".into(),
                    verifier_id: Some(crate::community_contributions::KNOWLEDGE_VERIFIER_ID.into()),
                    score: Some(0.96),
                },
            }],
        };
        let bytes = pack.to_json().unwrap().into_bytes();
        let commit = "a".repeat(40);
        let source_url = format!(
            "https://github.com/PropTheRtRevDrSirStanleyG05/synthexis-keimkern-studio/blob/{commit}/community-contributions/packs/local-retrieval.json"
        );
        let mut community = CommunityKnowledgeStore::default();
        let summary = community
            .install_merged_main_pack(
                "merged-main-local-retrieval",
                &format!(
                    "sha256-{}",
                    &crate::update_channel::sha256_hex(&bytes)[..16]
                ),
                &source_url,
                &bytes,
                now,
            )
            .unwrap();
        assert_eq!(summary.active_records, 1);

        let mut engine = PseudoEngine::with_builtins();
        engine.community_knowledge = community;
        let answer = engine.answer_with_community_knowledge(question).unwrap();
        assert_eq!(
            answer.text,
            "This answer arrived from a validated merged-main pack."
        );
        assert_eq!(answer.mechanism, "community-knowledge");
        assert!(engine
            .answer_with_generation_memory(question)
            .is_some_and(|answer| answer.mechanism == "community-knowledge"));
    }
}
