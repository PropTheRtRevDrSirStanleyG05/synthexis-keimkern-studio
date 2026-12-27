//! Natural-language "ask" layer, ported from the STANBEYOND Labs Calculator
//! (`tools-engine.js` `nlAsk` / `wordsToNumbers`, as exposed by the CLI
//! `calc ask "..."`).
//!
//! This is the natural-language perception stage of the one unified
//! executive (Pseudo-AI + calculator + 100M Chimera reasoning core),
//! feeding verified traces into selection and into the Chimera Memory
//! Layers shared across all tiers via the ChimeraState bus — not an
//! optional sidecar the model may choose to invoke.
//!
//! Fail-closed by design: [`ask`] returns `Err` for anything it does not
//! recognise or cannot compute exactly, so a grounding layer can fall back
//! instead of ever surfacing a guessed number.  Expression-based answers are
//! formatted with `crate::calc::format_calc_value_full`; unit conversions go
//! through `crate::calc_tools`; symbolic work through `crate::calc_symbolic`.
//!
//! Ported patterns (JS order): definite integral, indefinite integral,
//! derivative, solve (bisection on `[-10, 10]`, as in JS), factor, primality,
//! gcd/lcm, unit conversion, percent-of, mean, sample standard deviation,
//! expand, Laplace transform, numeric limit, sigma sum, nth prime,
//! binary/hex/octal, square root / squared / cubed, trig-of, element lookup,
//! molar mass, and a guarded bare-expression fallback.  Word numbers and the
//! operator words plus/minus/times/divided-by/multiplied-by are rewritten
//! inside expressions, as in JS.
//!
//! Deliberate deviations / extensions beyond the JS source:
//! * `plot`/`graph` returns `Err` (it is not a computation; JS returned a
//!   plot request object, which a text grounding layer cannot use).
//! * Word numbers additionally accept `and` after a scale ("one hundred and
//!   five"), decimals ("three point five"), fractions ("half", "three
//!   quarters", "one and a half"), "a dozen", hyphenated compounds, and
//!   billion/trillion (JS stopped at million and had none of the rest).
//! * "how many <unit> in <amount> <unit>", "convert ... into ...",
//!   "cube root of", "square/cube of", "to the power of", "limit as x
//!   approaches A of ...", "sum of ... from A to B", parenthesised chemical
//!   formulae, and `t^n` Laplace terms for n > 4 are accepted.
//! * JS bugs fixed: "what is the 10th prime" (the framing strip broke the
//!   JS pattern), hyphenated numbers ("twenty-one" evaluated as 20-1), and
//!   negative factorisation now includes the `-1` factor.
//! * Word problems (story + final question) are perceived by the
//!   precision-first template extractor in the word-problem section below:
//!   every numeral must be consumed, units must agree, and ambiguity
//!   abstains, so the grounding gate only ever receives verified traces.
//! * List patterns (mean/stddev) reject non-numeric tokens instead of
//!   silently dropping them as JS did; the sigma-sum range is capped at
//!   1,000,000 terms (JS allowed 10,000,000 evaluations).

use crate::calc::{eval_expression, format_calc_value_full, CalcValue};
use crate::calc_symbolic::{definite_integral, differentiate, expand, integrate};
use crate::calc_tools::{convert_unit, eval_unit_expression};

/// One computed answer: human-readable text (always containing the result),
/// the numeric value when there is one, and the exact form when known.
#[derive(Debug, Clone, PartialEq)]
pub struct NlAnswer {
    pub text: String,
    pub value: Option<f64>,
    pub exact_text: Option<String>,
}

fn answer(text: String, value: Option<f64>, exact_text: Option<String>) -> NlAnswer {
    NlAnswer {
        text,
        value,
        exact_text,
    }
}

/// Format like the JS `formatResult`: 12 significant digits, exponential
/// outside `[1e-9, 1e15)`, trailing zeros trimmed.
fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{}", v);
    }
    if v == 0.0 {
        return "0".to_string();
    }
    if v.abs() >= 1e15 || v.abs() < 1e-9 {
        let s = format!("{:.8e}", v); // e.g. 1.23000000e15
        if let Some((mant, exp)) = s.split_once('e') {
            let mant = mant.trim_end_matches('0').trim_end_matches('.');
            return format!("{}e{}", mant, exp);
        }
        return s;
    }
    if v == v.trunc() && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    // 12 significant digits via scientific form, then expand to decimal.
    let s = format!("{:.11e}", v);
    let (mant, exp) = match s.split_once('e') {
        Some(p) => p,
        None => return s,
    };
    let exp: i32 = exp.parse().unwrap_or(0);
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if exp >= 0 {
        let int_len = (exp + 1) as usize;
        if digits.len() <= int_len {
            out.push_str(digits);
            out.push_str(&"0".repeat(int_len - digits.len()));
        } else {
            out.push_str(&digits[..int_len]);
            out.push('.');
            out.push_str(&digits[int_len..]);
        }
    } else {
        out.push_str("0.");
        out.push_str(&"0".repeat((-exp - 1) as usize));
        out.push_str(digits);
    }
    out
}

/// Evaluate an expression through the calculator engine and build the
/// `"<label> = <formatted>"` answer JS produced.
fn expr_answer(label: &str, expr: &str) -> Result<NlAnswer, String> {
    let v: CalcValue = eval_expression(expr)?;
    if !v.value.is_finite() {
        return Err("result is not finite".to_string());
    }
    let formatted = format_calc_value_full(&v);
    let exact_text = if v.exact.is_some() {
        Some(formatted.clone())
    } else {
        None
    };
    Ok(answer(
        format!("{} = {}", label, formatted),
        Some(v.value),
        exact_text,
    ))
}

fn value_answer(label: &str, value: f64) -> Result<NlAnswer, String> {
    if !value.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(answer(
        format!("{} = {}", label, fmt_num(value)),
        Some(value),
        None,
    ))
}

// ---------------------------------------------------------------------------
// Word numbers
// ---------------------------------------------------------------------------

fn numword(w: &str) -> Option<f64> {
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
        "thousand" => 1_000.0,
        "million" => 1_000_000.0,
        "billion" => 1_000_000_000.0,
        "trillion" => 1_000_000_000_000.0,
        _ => return None,
    })
}

/// Denominator for fraction words.  `half`/`quarter` may also stand alone;
/// the ordinal forms only count after a cardinal ("one third", not "third").
fn fraction_word(w: &str) -> Option<f64> {
    Some(match w {
        "half" | "halves" => 2.0,
        "quarter" | "quarters" | "fourth" | "fourths" => 4.0,
        "third" | "thirds" => 3.0,
        "fifth" | "fifths" => 5.0,
        "sixth" | "sixths" => 6.0,
        "seventh" | "sevenths" => 7.0,
        "eighth" | "eighths" => 8.0,
        "ninth" | "ninths" => 9.0,
        "tenth" | "tenths" => 10.0,
        _ => return None,
    })
}

#[derive(Debug, Clone, PartialEq)]
enum Item {
    Word(String),
    /// Verbatim non-word text (whitespace, digits, punctuation, operators).
    Sep(String),
}

fn is_space_sep(it: &Item) -> bool {
    matches!(it, Item::Sep(s) if !s.is_empty() && s.chars().all(|c| c.is_whitespace()))
}

/// Index of the next word at or after `i`, skipping whitespace separators.
/// Returns `None` if a non-whitespace separator (or the end) comes first.
fn next_word(items: &[Item], mut i: usize) -> Option<usize> {
    while i < items.len() {
        match &items[i] {
            Item::Word(_) => return Some(i),
            Item::Sep(_) if is_space_sep(&items[i]) => i += 1,
            Item::Sep(_) => return None,
        }
    }
    None
}

fn word_at(items: &[Item], i: usize) -> Option<&str> {
    match items.get(i) {
        Some(Item::Word(w)) => Some(w.as_str()),
        _ => None,
    }
}

/// Does a number run start at word index `i`?
fn starts_number(items: &[Item], i: usize) -> bool {
    let w = match word_at(items, i) {
        Some(w) => w,
        None => return false,
    };
    if numword(w).is_some() || w == "dozen" || w == "half" || w == "quarter" {
        return true;
    }
    if w == "a" || w == "an" {
        if let Some(j) = next_word(items, i + 1) {
            if let Some(nw) = word_at(items, j) {
                return matches!(
                    nw,
                    "dozen"
                        | "hundred"
                        | "thousand"
                        | "million"
                        | "billion"
                        | "trillion"
                        | "half"
                        | "quarter"
                );
            }
        }
    }
    false
}

/// Parse one word-number run starting at word index `start`.
/// Returns `(value, index just past the run)`.
fn parse_num_run(items: &[Item], start: usize) -> Option<(f64, usize)> {
    let mut total = 0.0f64;
    let mut cur = 0.0f64;
    let mut i = start;
    let mut consumed_any = false;
    let mut tens_seen = false;
    let mut ones_seen = false;
    let mut hundred_seen = false;
    let mut dozen_seen = false;
    let mut last_big_scale = f64::INFINITY;
    let mut last_was_scale = false;

    loop {
        let wi = match next_word(items, i) {
            Some(wi) => wi,
            None => break,
        };
        // A run may only continue across whitespace, never across operators.
        if consumed_any && wi != i && !(wi == i + 1 && is_space_sep(&items[i])) {
            // multiple separators: only ok if all whitespace (next_word
            // already guarantees that when it returns Some past a Sep)
            if !(i..wi).all(|k| is_space_sep(&items[k])) {
                break;
            }
        }
        let w = word_at(items, wi).unwrap().to_string();

        // "a dozen" / "a hundred" / "a half" ...
        if (w == "a" || w == "an") && !consumed_any {
            let j = next_word(items, wi + 1)?;
            let nw = word_at(items, j)?.to_string();
            if nw == "half" || nw == "quarter" {
                let d = fraction_word(&nw).unwrap();
                return Some((1.0 / d, j + 1));
            }
            if nw == "dozen" {
                return Some((12.0, j + 1));
            }
            if numword(&nw).map(|v| v >= 100.0).unwrap_or(false) {
                cur = 1.0;
                consumed_any = true;
                i = j;
                continue;
            }
            return None;
        }

        // "and": only after a scale ("one hundred and five"), or the
        // "one and a half" idiom.
        if w == "and" && consumed_any {
            if let Some(j) = next_word(items, wi + 1) {
                let nw = word_at(items, j).unwrap_or("");
                if (nw == "a" || nw == "an") && total == 0.0 && cur > 0.0 {
                    if let Some(k) = next_word(items, j + 1) {
                        if let Some(d) = word_at(items, k).and_then(fraction_word) {
                            if matches!(word_at(items, k), Some("half") | Some("quarter")) {
                                return Some((cur + 1.0 / d, k + 1));
                            }
                        }
                    }
                }
                if last_was_scale && numword(nw).map(|v| v < 100.0).unwrap_or(false) {
                    i = j;
                    last_was_scale = false;
                    continue;
                }
            }
            break;
        }

        // Decimal point: "three point five", "point five".
        if w == "point" {
            let mut j = match next_word(items, wi + 1) {
                Some(j) => j,
                None => break,
            };
            let first = match word_at(items, j).and_then(numword) {
                Some(v) if v < 100.0 => v,
                _ => break,
            };
            let mut frac = String::new();
            if first < 10.0 {
                frac.push_str(&format!("{}", first as i64));
                loop {
                    match next_word(items, j + 1) {
                        Some(k) => match word_at(items, k).and_then(numword) {
                            Some(v) if v < 10.0 => {
                                frac.push_str(&format!("{}", v as i64));
                                j = k;
                            }
                            _ => break,
                        },
                        None => break,
                    }
                }
            } else {
                frac.push_str(&format!("{}", first as i64));
            }
            let decimals: f64 = format!("0.{}", frac).parse().ok()?;
            return Some((total + cur + decimals, j + 1));
        }

        // Fraction words.
        if let Some(denom) = fraction_word(&w) {
            if cur > 0.0 && total == 0.0 {
                // "three quarters"
                return Some((cur / denom, wi + 1));
            }
            if !consumed_any && (w == "half" || w == "quarter") {
                // "half a dozen" / "half dozen"
                if let Some(j) = next_word(items, wi + 1) {
                    let nw = word_at(items, j).unwrap_or("");
                    if nw == "dozen" {
                        return Some((12.0 / denom, j + 1));
                    }
                    if nw == "a" || nw == "an" {
                        if let Some(k) = next_word(items, j + 1) {
                            if word_at(items, k) == Some("dozen") {
                                return Some((12.0 / denom, k + 1));
                            }
                        }
                    }
                }
                return Some((1.0 / denom, wi + 1));
            }
            break;
        }

        if w == "dozen" {
            if dozen_seen {
                break;
            }
            dozen_seen = true;
            cur = if cur == 0.0 { 12.0 } else { cur * 12.0 };
            consumed_any = true;
            last_was_scale = false;
            i = wi + 1;
            continue;
        }

        let v = match numword(&w) {
            Some(v) => v,
            None => break,
        };
        if v == 100.0 {
            if hundred_seen || cur >= 100.0 {
                break;
            }
            hundred_seen = true;
            cur = if cur == 0.0 { 100.0 } else { cur * 100.0 };
            tens_seen = false;
            ones_seen = false;
            last_was_scale = true;
        } else if v >= 1000.0 {
            if v >= last_big_scale {
                break;
            }
            last_big_scale = v;
            cur = if cur == 0.0 { v } else { cur * v };
            total += cur;
            cur = 0.0;
            tens_seen = false;
            ones_seen = false;
            hundred_seen = false;
            last_was_scale = true;
        } else if v >= 20.0 {
            if tens_seen || ones_seen {
                break;
            }
            tens_seen = true;
            cur += v;
            last_was_scale = false;
        } else if v >= 10.0 {
            if tens_seen || ones_seen {
                break;
            }
            ones_seen = true;
            cur += v;
            last_was_scale = false;
        } else {
            if ones_seen {
                break;
            }
            ones_seen = true;
            cur += v;
            last_was_scale = false;
        }
        consumed_any = true;
        i = wi + 1;
    }

    if consumed_any {
        Some((total + cur, i))
    } else {
        None
    }
}

/// Parse a complete word-number phrase: "twenty three", "one hundred and
/// five", "three point five", "half", "a dozen", "three quarters".
/// Also accepts a plain numeric string ("42", "-3.5", "1/2").
/// Returns `None` if the whole string is not exactly one number.
pub fn parse_word_number(s: &str) -> Option<f64> {
    let t = s.trim().to_lowercase().replace('-', " ");
    if t.is_empty() {
        return None;
    }
    if let Ok(v) = t.parse::<f64>() {
        return if v.is_finite() { Some(v) } else { None };
    }
    if let Some((a, b)) = t.split_once('/') {
        if let (Ok(x), Ok(y)) = (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
            if y != 0.0 && x.is_finite() && y.is_finite() {
                return Some(x / y);
            }
        }
        return None;
    }
    let mut words: Vec<&str> = t.split_whitespace().collect();
    let mut sign = 1.0;
    if matches!(words.first(), Some(&"negative") | Some(&"minus")) {
        sign = -1.0;
        words.remove(0);
    }
    if words.is_empty() {
        return None;
    }
    // Every word must belong to a number phrase (fail closed).
    for w in &words {
        let ok = numword(w).is_some()
            || fraction_word(w).is_some()
            || matches!(*w, "and" | "point" | "dozen" | "a" | "an");
        if !ok {
            return None;
        }
    }
    let mut items: Vec<Item> = Vec::new();
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 {
            items.push(Item::Sep(" ".to_string()));
        }
        items.push(Item::Word(w.to_string()));
    }
    if !starts_number(&items, 0) && words[0] != "point" {
        return None;
    }
    let (value, next) = parse_num_run(&items, 0)?;
    // The run must consume every word.
    if next_word(&items, next).is_some() {
        return None;
    }
    let v = sign * value;
    if v.is_finite() {
        Some(v)
    } else {
        None
    }
}

/// Tokenise into words / verbatim separators.  A hyphen between two number
/// words is a compound ("twenty-one"), not a minus sign.
fn tokenise(s: &str) -> Vec<Item> {
    let chars: Vec<char> = s.chars().collect();
    let mut items: Vec<Item> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_alphabetic() {
            let mut j = i;
            while j < chars.len() && chars[j].is_alphabetic() {
                j += 1;
            }
            let word: String = chars[i..j].iter().collect::<String>().to_lowercase();
            items.push(Item::Word(word));
            i = j;
        } else if c == '-'
            && i > 0
            && chars[i - 1].is_alphabetic()
            && i + 1 < chars.len()
            && chars[i + 1].is_alphabetic()
        {
            // Look at the words either side.
            let mut a = i;
            while a > 0 && chars[a - 1].is_alphabetic() {
                a -= 1;
            }
            let prev: String = chars[a..i].iter().collect::<String>().to_lowercase();
            let mut b = i + 1;
            while b < chars.len() && chars[b].is_alphabetic() {
                b += 1;
            }
            let next: String = chars[i + 1..b].iter().collect::<String>().to_lowercase();
            if numword(&prev).is_some() && numword(&next).is_some() {
                items.push(Item::Sep(" ".to_string()));
            } else {
                items.push(Item::Sep("-".to_string()));
            }
            i += 1;
        } else {
            // Group a run of whitespace; keep everything else verbatim,
            // one char at a time so digits/operators stay exact.
            if c.is_whitespace() {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                items.push(Item::Sep(chars[i..j].iter().collect()));
                i = j;
            } else {
                items.push(Item::Sep(c.to_string()));
                i += 1;
            }
        }
    }
    items
}

/// JS `wordsToNumbers`: rewrite word-number runs and operator words in a
/// string, leaving everything else (case included in separators, digits,
/// symbols) untouched.  Words are lowercased, as the JS patterns matched
/// against a lowercased copy.
fn words_to_numbers(s: &str) -> String {
    let items = tokenise(s);
    let mut out = String::new();
    let mut i = 0;
    while i < items.len() {
        match &items[i] {
            Item::Sep(sep) => {
                out.push_str(sep);
                i += 1;
            }
            Item::Word(w) => {
                if starts_number(&items, i) {
                    if let Some((value, next)) = parse_num_run(&items, i) {
                        out.push_str(&fmt_num(value));
                        i = next;
                        continue;
                    }
                }
                // Multi-word operator phrases first.
                let phrase = |words: &[&str]| -> Option<usize> {
                    let mut idx = i;
                    for (n, want) in words.iter().enumerate() {
                        if n > 0 {
                            idx = next_word(&items, idx + 1)?;
                        }
                        if word_at(&items, idx) != Some(want) {
                            return None;
                        }
                    }
                    Some(idx + 1)
                };
                if let Some(next) = phrase(&["divided", "by"]) {
                    out.push('/');
                    i = next;
                } else if let Some(next) = phrase(&["multiplied", "by"]) {
                    out.push('*');
                    i = next;
                } else if let Some(next) = phrase(&["to", "the", "power", "of"]) {
                    out.push('^');
                    i = next;
                } else {
                    match w.as_str() {
                        "plus" => out.push('+'),
                        "minus" => out.push('-'),
                        "times" => out.push('*'),
                        "negative" => {
                            // Only a sign when a number follows.
                            let follows = next_word(&items, i + 1)
                                .map(|j| starts_number(&items, j))
                                .unwrap_or(false)
                                || matches!(items.get(i + 1), Some(Item::Sep(s)) if s.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false));
                            if follows {
                                out.push('-');
                            } else {
                                out.push_str(w);
                            }
                        }
                        "squared" | "cubed" => {
                            // Rewrite mid-expression ("three squared plus
                            // one"); leave a trailing one for the pattern
                            // layer so the answer keeps JS's "(x)²" shape.
                            let rest_has_content = items[i + 1..].iter().any(|it| match it {
                                Item::Word(_) => true,
                                Item::Sep(s) => !s.trim().is_empty() && s.trim() != "?",
                            });
                            if rest_has_content {
                                out.push_str(if w == "squared" { "^2" } else { "^3" });
                            } else {
                                out.push_str(w);
                            }
                        }
                        _ => out.push_str(w),
                    }
                    i += 1;
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Small parsing helpers (no regex; std only)
// ---------------------------------------------------------------------------

/// Strip `prefix` when it is a whole leading phrase (followed by space/end).
fn strip_phrase<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(prefix)?;
    if rest.is_empty() {
        return Some(rest);
    }
    if rest.starts_with(|c: char| c.is_whitespace()) {
        return Some(rest.trim_start());
    }
    None
}

fn strip_any_phrase<'a>(s: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    prefixes.iter().find_map(|p| strip_phrase(s, p))
}

/// Parse a leading decimal number; returns it and the remainder.
fn leading_number(s: &str) -> Option<(f64, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'-' || bytes[i] == b'+') {
        i += 1;
    }
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        let mut j = i + 1;
        let mut frac_digits = 0;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
            frac_digits += 1;
        }
        if digits > 0 || frac_digits > 0 {
            i = j;
            digits += frac_digits;
        }
    }
    if digits == 0 {
        return None;
    }
    // Scientific notation.
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > start {
            i = j;
        }
    }
    let v: f64 = s[..i].parse().ok()?;
    if v.is_finite() {
        Some((v, &s[i..]))
    } else {
        None
    }
}

fn parse_int_strict(s: &str) -> Option<i64> {
    let t = s.trim().replace(',', "");
    if t.is_empty() {
        return None;
    }
    let digits = t
        .strip_prefix('-')
        .or_else(|| t.strip_prefix('+'))
        .unwrap_or(&t);
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    t.parse::<i64>().ok()
}

/// Substitute a standalone variable (`x`, `k`, ...) with `(value)`.
/// Identifiers merely containing the letter (`exp`) are left alone.
fn substitute_var(expr: &str, var: char, value: f64) -> String {
    let chars: Vec<char> = expr.chars().collect();
    let mut out = String::new();
    for (idx, c) in chars.iter().enumerate() {
        if *c == var {
            let prev_alpha = idx > 0 && (chars[idx - 1].is_alphabetic() || chars[idx - 1] == '_');
            let next_alpha =
                idx + 1 < chars.len() && (chars[idx + 1].is_alphabetic() || chars[idx + 1] == '_');
            if !prev_alpha && !next_alpha {
                out.push_str(&format!("({})", fmt_num_precise(value)));
                continue;
            }
        }
        out.push(*c);
    }
    out
}

fn has_standalone_var(expr: &str, var: char) -> bool {
    substitute_var(expr, var, 0.0) != expr
}

/// Full round-trip precision for substituted values.
fn fmt_num_precise(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{:.17e}", v)
    }
}

fn eval_with_var(expr: &str, var: char, value: f64) -> Result<f64, String> {
    let substituted = substitute_var(expr, var, value);
    let v = eval_expression(&substituted)?;
    if v.value.is_finite() {
        Ok(v.value)
    } else {
        Err("function is not finite".to_string())
    }
}

/// Alphabetic tokens that may appear in a bare expression.
fn is_expr_word(w: &str) -> bool {
    matches!(
        w,
        "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "sqrt"
            | "cbrt"
            | "ln"
            | "log"
            | "log2"
            | "exp"
            | "abs"
            | "floor"
            | "ceil"
            | "round"
            | "ncr"
            | "npr"
            | "gcd"
            | "lcm"
            | "gamma"
            | "pi"
            | "e"
            | "tau"
            | "phi"
            | "x"
            | "y"
            | "z"
            | "t"
            | "k"
            | "n"
    )
}

/// Guard for the bare-expression fallback: only expression-shaped text is
/// handed to the engine, so prose can never be "computed".
fn looks_like_expression(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return false;
    }
    let mut has_digit = false;
    let mut has_content = false;
    let mut word = String::new();
    let flush = |word: &mut String| -> bool {
        if word.is_empty() {
            return true;
        }
        let ok = is_expr_word(word);
        word.clear();
        ok
    };
    for c in t.chars() {
        if c.is_alphabetic() {
            word.push(c.to_ascii_lowercase());
            has_content = true;
        } else {
            if !flush(&mut word) {
                return false;
            }
            if c.is_ascii_digit() {
                has_digit = true;
                has_content = true;
            } else if "+-*/^%!(),. ".contains(c) {
                // allowed punctuation
            } else {
                return false;
            }
        }
    }
    if !flush(&mut word) {
        return false;
    }
    has_content && (has_digit || t.chars().any(|c| c.is_alphabetic()))
}

fn is_unit_like(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() || t.len() > 40 {
        return false;
    }
    // Letters, spaces, '/', '^', '-', '°', and exponent digits only;
    // at most three words ("degrees celsius", "meters per second").
    if t.split_whitespace().count() > 3 {
        return false;
    }
    let mut has_letter = false;
    for c in t.chars() {
        if c.is_alphabetic() || c == '°' {
            has_letter = true;
        } else if c.is_whitespace() || "/^-·".contains(c) {
            // allowed
        } else if c.is_ascii_digit() {
            // only as an exponent / suffix, e.g. m2, m^2, cm3
        } else {
            return false;
        }
    }
    has_letter
}

// ---------------------------------------------------------------------------
// Local exact helpers ported from tools-engine.js
// ---------------------------------------------------------------------------

fn is_prime(n: i64) -> bool {
    if n < 2 {
        return false;
    }
    let n = n as u64;
    let small = [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in small {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    // Deterministic Miller-Rabin for u64 (known base set).
    let d0 = n - 1;
    let s = d0.trailing_zeros();
    let d = d0 >> s;
    let mulmod = |a: u64, b: u64| ((a as u128 * b as u128) % n as u128) as u64;
    let powmod = |mut a: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = mulmod(r, a);
            }
            a = mulmod(a, a);
            e >>= 1;
        }
        r
    };
    for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        let a = a % n;
        if a == 0 {
            continue;
        }
        let mut x = powmod(a, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mulmod(x, x);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn prime_factors(n: i64) -> Result<Vec<i64>, String> {
    if n < 2 {
        return Err("needs integer >= 2".to_string());
    }
    if n > 1_000_000_000_000 {
        return Err("too large (limit 1e12)".to_string());
    }
    let mut n = n;
    let mut out = Vec::new();
    let mut d = 2i64;
    while d * d <= n {
        while n % d == 0 {
            out.push(d);
            n /= d;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        out.push(n);
    }
    Ok(out)
}

fn nth_prime(n: i64) -> Result<i64, String> {
    if !(1..=1_000_000).contains(&n) {
        return Err("n must be 1..1000000".to_string());
    }
    let n = n as usize;
    if n <= 6 {
        return Ok([2, 3, 5, 7, 11, 13][n - 1]);
    }
    let nf = n as f64;
    let ub = (nf * (nf.ln() + nf.ln().ln())).ceil() as usize + 10;
    let mut sieve = vec![false; ub + 1];
    let mut count = 0usize;
    for i in 2..=ub {
        if !sieve[i] {
            count += 1;
            if count == n {
                return Ok(i as i64);
            }
            if i * i <= ub {
                let mut j = i * i;
                while j <= ub {
                    sieve[j] = true;
                    j += i;
                }
            }
        }
    }
    Err("bound too low".to_string())
}

/// JS `findRoot`: bisection on a sign-changing bracket.
fn find_root(f: &dyn Fn(f64) -> Result<f64, String>, a0: f64, b0: f64) -> Result<f64, String> {
    let (mut a, mut b) = (a0, b0);
    let mut fa = f(a)?;
    let fb = f(b)?;
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if fa * fb > 0.0 {
        return Err("no sign change in bracket".to_string());
    }
    for _ in 0..200 {
        let m = (a + b) / 2.0;
        let fm = f(m)?;
        if fm == 0.0 || (b - a) / 2.0 < 1e-13 {
            return Ok(m);
        }
        if fa * fm < 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    Ok((a + b) / 2.0)
}

/// JS `numLimit`: approach from both sides, require agreement.
fn num_limit(expr: &str, a: f64) -> Result<f64, String> {
    let side = |dir: f64| -> Result<f64, String> {
        let mut prev = eval_with_var(expr, 'x', a + dir * 0.1)?;
        for k in 2..=8 {
            let h = dir * 10f64.powi(-k);
            prev = eval_with_var(expr, 'x', a + h)?;
        }
        Ok(prev)
    };
    let l = side(-1.0)?;
    let r = side(1.0)?;
    if (l - r).abs() > 1e-6 * l.abs().max(r.abs()).max(1.0) {
        return Err("left and right limits disagree".to_string());
    }
    Ok((l + r) / 2.0)
}

/// JS `laplaceStr` rule table (plus general `t^n`).
fn laplace_term(term: &str) -> Option<String> {
    let t: String = term.chars().filter(|c| !c.is_whitespace()).collect();
    match t.as_str() {
        "1" => return Some("1/s".to_string()),
        "t" => return Some("1/s^2".to_string()),
        "exp(t)" => return Some("1/(s-1)".to_string()),
        "sin(t)" => return Some("1/(s^2+1)".to_string()),
        "cos(t)" => return Some("s/(s^2+1)".to_string()),
        "sinh(t)" => return Some("1/(s^2-1)".to_string()),
        "cosh(t)" => return Some("s/(s^2-1)".to_string()),
        _ => {}
    }
    if let Some(rest) = t.strip_prefix("t^") {
        if let Ok(n) = rest.parse::<u32>() {
            if n <= 20 {
                let fact: u64 = (1..=n as u64).product();
                return Some(format!("{}/s^{}", fact, n + 1));
            }
        }
        return None;
    }
    // exp(a*t), sin(a*t), cos(a*t)
    for (name, template) in [
        ("exp", "1/(s-{a})"),
        ("sin", "{a}/(s^2+{a}^2)"),
        ("cos", "s/(s^2+{a}^2)"),
    ] {
        if let Some(inner) = t
            .strip_prefix(name)
            .and_then(|r| r.strip_prefix('('))
            .and_then(|r| r.strip_suffix(')'))
        {
            if let Some(coef) = inner.strip_suffix("*t") {
                let a = if coef.is_empty() { "1" } else { coef };
                if a.parse::<f64>().is_ok() {
                    return Some(template.replace("{a}", a));
                }
            }
        }
    }
    None
}

fn laplace_str(src: &str) -> Result<String, String> {
    let s: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    if s.is_empty() {
        return Err("empty".to_string());
    }
    // Split the top-level sum, as JS does.
    let mut terms: Vec<String> = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if (c == '+' || c == '-') && depth == 0 && !cur.is_empty() {
            terms.push(std::mem::take(&mut cur));
            if c == '-' {
                cur.push('-');
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        terms.push(cur);
    }
    let mut out: Vec<String> = Vec::new();
    for term in terms {
        let (neg, t) = match term.strip_prefix('-') {
            Some(r) => (true, r.to_string()),
            None => (false, term),
        };
        let (coef, body) = match t.split_once('*') {
            Some((c, b)) if c.parse::<f64>().is_ok() && !b.is_empty() => {
                (Some(c.to_string()), b.to_string())
            }
            _ => (None, t),
        };
        let l = laplace_term(&body).ok_or_else(|| {
            format!(
                "no rule for: {} (try 1, t, t^n, exp(at), sin(at), cos(at), sinh, cosh)",
                body
            )
        })?;
        let res = match coef {
            Some(c) if c != "1" => format!("{}*({})", c, l),
            _ => l,
        };
        out.push(if neg { format!("-{}", res) } else { res });
    }
    Ok(out.join(" + ").replace("+ -", "- "))
}

// Periodic table, ported verbatim from tools-engine.js ELEMENTS:
// (atomic number, symbol, name, atomic mass, group, period, category).
type Element = (u32, &'static str, &'static str, f64, u32, u32, &'static str);
const ELEMENTS: &[Element] = &[
    (1, "H", "Hydrogen", 1.008, 1, 1, "nonmetal"),
    (2, "He", "Helium", 4.003, 18, 1, "noble"),
    (3, "Li", "Lithium", 6.94, 1, 2, "alkali"),
    (4, "Be", "Beryllium", 9.012, 2, 2, "alkaline"),
    (5, "B", "Boron", 10.81, 13, 2, "metalloid"),
    (6, "C", "Carbon", 12.011, 14, 2, "nonmetal"),
    (7, "N", "Nitrogen", 14.007, 15, 2, "nonmetal"),
    (8, "O", "Oxygen", 15.999, 16, 2, "nonmetal"),
    (9, "F", "Fluorine", 18.998, 17, 2, "halogen"),
    (10, "Ne", "Neon", 20.18, 18, 2, "noble"),
    (11, "Na", "Sodium", 22.99, 1, 3, "alkali"),
    (12, "Mg", "Magnesium", 24.305, 2, 3, "alkaline"),
    (13, "Al", "Aluminium", 26.982, 13, 3, "metal"),
    (14, "Si", "Silicon", 28.085, 14, 3, "metalloid"),
    (15, "P", "Phosphorus", 30.974, 15, 3, "nonmetal"),
    (16, "S", "Sulfur", 32.06, 16, 3, "nonmetal"),
    (17, "Cl", "Chlorine", 35.45, 17, 3, "halogen"),
    (18, "Ar", "Argon", 39.948, 18, 3, "noble"),
    (19, "K", "Potassium", 39.098, 1, 4, "alkali"),
    (20, "Ca", "Calcium", 40.078, 2, 4, "alkaline"),
    (21, "Sc", "Scandium", 44.956, 3, 4, "transition"),
    (22, "Ti", "Titanium", 47.867, 4, 4, "transition"),
    (23, "V", "Vanadium", 50.942, 5, 4, "transition"),
    (24, "Cr", "Chromium", 51.996, 6, 4, "transition"),
    (25, "Mn", "Manganese", 54.938, 7, 4, "transition"),
    (26, "Fe", "Iron", 55.845, 8, 4, "transition"),
    (27, "Co", "Cobalt", 58.933, 9, 4, "transition"),
    (28, "Ni", "Nickel", 58.693, 10, 4, "transition"),
    (29, "Cu", "Copper", 63.546, 11, 4, "transition"),
    (30, "Zn", "Zinc", 65.38, 12, 4, "transition"),
    (31, "Ga", "Gallium", 69.723, 13, 4, "metal"),
    (32, "Ge", "Germanium", 72.63, 14, 4, "metalloid"),
    (33, "As", "Arsenic", 74.922, 15, 4, "metalloid"),
    (34, "Se", "Selenium", 78.971, 16, 4, "nonmetal"),
    (35, "Br", "Bromine", 79.904, 17, 4, "halogen"),
    (36, "Kr", "Krypton", 83.798, 18, 4, "noble"),
    (37, "Rb", "Rubidium", 85.468, 1, 5, "alkali"),
    (38, "Sr", "Strontium", 87.62, 2, 5, "alkaline"),
    (39, "Y", "Yttrium", 88.906, 3, 5, "transition"),
    (40, "Zr", "Zirconium", 91.224, 4, 5, "transition"),
    (41, "Nb", "Niobium", 92.906, 5, 5, "transition"),
    (42, "Mo", "Molybdenum", 95.95, 6, 5, "transition"),
    (43, "Tc", "Technetium", 98.0, 7, 5, "transition"),
    (44, "Ru", "Ruthenium", 101.07, 8, 5, "transition"),
    (45, "Rh", "Rhodium", 102.91, 9, 5, "transition"),
    (46, "Pd", "Palladium", 106.42, 10, 5, "transition"),
    (47, "Ag", "Silver", 107.87, 11, 5, "transition"),
    (48, "Cd", "Cadmium", 112.41, 12, 5, "transition"),
    (49, "In", "Indium", 114.82, 13, 5, "metal"),
    (50, "Sn", "Tin", 118.71, 14, 5, "metal"),
    (51, "Sb", "Antimony", 121.76, 15, 5, "metalloid"),
    (52, "Te", "Tellurium", 127.6, 16, 5, "metalloid"),
    (53, "I", "Iodine", 126.9, 17, 5, "halogen"),
    (54, "Xe", "Xenon", 131.29, 18, 5, "noble"),
    (55, "Cs", "Caesium", 132.91, 1, 6, "alkali"),
    (56, "Ba", "Barium", 137.33, 2, 6, "alkaline"),
    (57, "La", "Lanthanum", 138.91, 3, 6, "lanthanide"),
    (58, "Ce", "Cerium", 140.12, 3, 6, "lanthanide"),
    (59, "Pr", "Praseodymium", 140.91, 3, 6, "lanthanide"),
    (60, "Nd", "Neodymium", 144.24, 3, 6, "lanthanide"),
    (61, "Pm", "Promethium", 145.0, 3, 6, "lanthanide"),
    (62, "Sm", "Samarium", 150.36, 3, 6, "lanthanide"),
    (63, "Eu", "Europium", 151.96, 3, 6, "lanthanide"),
    (64, "Gd", "Gadolinium", 157.25, 3, 6, "lanthanide"),
    (65, "Tb", "Terbium", 158.93, 3, 6, "lanthanide"),
    (66, "Dy", "Dysprosium", 162.5, 3, 6, "lanthanide"),
    (67, "Ho", "Holmium", 164.93, 3, 6, "lanthanide"),
    (68, "Er", "Erbium", 167.26, 3, 6, "lanthanide"),
    (69, "Tm", "Thulium", 168.93, 3, 6, "lanthanide"),
    (70, "Yb", "Ytterbium", 173.05, 3, 6, "lanthanide"),
    (71, "Lu", "Lutetium", 174.97, 3, 6, "lanthanide"),
    (72, "Hf", "Hafnium", 178.49, 4, 6, "transition"),
    (73, "Ta", "Tantalum", 180.95, 5, 6, "transition"),
    (74, "W", "Tungsten", 183.84, 6, 6, "transition"),
    (75, "Re", "Rhenium", 186.21, 7, 6, "transition"),
    (76, "Os", "Osmium", 190.23, 8, 6, "transition"),
    (77, "Ir", "Iridium", 192.22, 9, 6, "transition"),
    (78, "Pt", "Platinum", 195.08, 10, 6, "transition"),
    (79, "Au", "Gold", 196.97, 11, 6, "transition"),
    (80, "Hg", "Mercury", 200.59, 12, 6, "transition"),
    (81, "Tl", "Thallium", 204.38, 13, 6, "metal"),
    (82, "Pb", "Lead", 207.2, 14, 6, "metal"),
    (83, "Bi", "Bismuth", 208.98, 15, 6, "metal"),
    (84, "Po", "Polonium", 209.0, 16, 6, "metalloid"),
    (85, "At", "Astatine", 210.0, 17, 6, "halogen"),
    (86, "Rn", "Radon", 222.0, 18, 6, "noble"),
    (87, "Fr", "Francium", 223.0, 1, 7, "alkali"),
    (88, "Ra", "Radium", 226.0, 2, 7, "alkaline"),
    (89, "Ac", "Actinium", 227.0, 3, 7, "actinide"),
    (90, "Th", "Thorium", 232.04, 3, 7, "actinide"),
    (91, "Pa", "Protactinium", 231.04, 3, 7, "actinide"),
    (92, "U", "Uranium", 238.03, 3, 7, "actinide"),
    (93, "Np", "Neptunium", 237.0, 3, 7, "actinide"),
    (94, "Pu", "Plutonium", 244.0, 3, 7, "actinide"),
    (95, "Am", "Americium", 243.0, 3, 7, "actinide"),
    (96, "Cm", "Curium", 247.0, 3, 7, "actinide"),
    (97, "Bk", "Berkelium", 247.0, 3, 7, "actinide"),
    (98, "Cf", "Californium", 251.0, 3, 7, "actinide"),
    (99, "Es", "Einsteinium", 252.0, 3, 7, "actinide"),
    (100, "Fm", "Fermium", 257.0, 3, 7, "actinide"),
    (101, "Md", "Mendelevium", 258.0, 3, 7, "actinide"),
    (102, "No", "Nobelium", 259.0, 3, 7, "actinide"),
    (103, "Lr", "Lawrencium", 266.0, 3, 7, "actinide"),
    (104, "Rf", "Rutherfordium", 267.0, 4, 7, "transition"),
    (105, "Db", "Dubnium", 268.0, 5, 7, "transition"),
    (106, "Sg", "Seaborgium", 269.0, 6, 7, "transition"),
    (107, "Bh", "Bohrium", 270.0, 7, 7, "transition"),
    (108, "Hs", "Hassium", 277.0, 8, 7, "transition"),
    (109, "Mt", "Meitnerium", 278.0, 9, 7, "transition"),
    (110, "Ds", "Darmstadtium", 281.0, 10, 7, "transition"),
    (111, "Rg", "Roentgenium", 282.0, 11, 7, "transition"),
    (112, "Cn", "Copernicium", 285.0, 12, 7, "transition"),
    (113, "Nh", "Nihonium", 286.0, 13, 7, "metal"),
    (114, "Fl", "Flerovium", 289.0, 14, 7, "metal"),
    (115, "Mc", "Moscovium", 290.0, 15, 7, "metal"),
    (116, "Lv", "Livermorium", 293.0, 16, 7, "metal"),
    (117, "Ts", "Tennessine", 294.0, 17, 7, "halogen"),
    (118, "Og", "Oganesson", 294.0, 18, 7, "noble"),
];

fn element_info(
    q: &str,
) -> Result<&'static (u32, &'static str, &'static str, f64, u32, u32, &'static str), String> {
    let q = q.trim().to_lowercase();
    if let Ok(n) = q.parse::<usize>() {
        if (1..=ELEMENTS.len()).contains(&n) {
            return Ok(&ELEMENTS[n - 1]);
        }
        return Err(format!("unknown element: {}", q));
    }
    ELEMENTS
        .iter()
        .find(|e| e.1.to_lowercase() == q || e.2.to_lowercase() == q)
        .ok_or_else(|| format!("unknown element: {}", q))
}

fn element_by_symbol(
    sym: &str,
) -> Option<&'static (u32, &'static str, &'static str, f64, u32, u32, &'static str)> {
    ELEMENTS.iter().find(|e| e.1 == sym)
}

/// Molar mass of a case-sensitive formula, with parenthesised groups
/// (JS accepted only flat formulae such as H2O).
fn molar_mass(formula: &str) -> Result<f64, String> {
    let chars: Vec<char> = formula.chars().collect();
    fn parse_group(chars: &[char], pos: &mut usize) -> Result<f64, String> {
        let mut total = 0.0;
        let mut any = false;
        while *pos < chars.len() {
            let c = chars[*pos];
            if c == ')' {
                break;
            }
            if c == '(' {
                *pos += 1;
                let inner = parse_group(chars, pos)?;
                if *pos >= chars.len() || chars[*pos] != ')' {
                    return Err("bad formula: unbalanced parenthesis".to_string());
                }
                *pos += 1;
                let count = parse_count(chars, pos);
                total += inner * count;
                any = true;
            } else if c.is_ascii_uppercase() {
                let mut sym = c.to_string();
                *pos += 1;
                if *pos < chars.len() && chars[*pos].is_ascii_lowercase() {
                    sym.push(chars[*pos]);
                    *pos += 1;
                }
                let el =
                    element_by_symbol(&sym).ok_or_else(|| format!("unknown element: {}", sym))?;
                let count = parse_count(chars, pos);
                total += el.3 * count;
                any = true;
            } else {
                return Err(format!("bad formula at '{}'", c));
            }
        }
        if any {
            Ok(total)
        } else {
            Err("bad formula".to_string())
        }
    }
    fn parse_count(chars: &[char], pos: &mut usize) -> f64 {
        let mut n = String::new();
        while *pos < chars.len() && chars[*pos].is_ascii_digit() {
            n.push(chars[*pos]);
            *pos += 1;
        }
        if n.is_empty() {
            1.0
        } else {
            n.parse().unwrap_or(1.0)
        }
    }
    let mut pos = 0;
    let total = parse_group(&chars, &mut pos)?;
    if pos != chars.len() {
        return Err("bad formula".to_string());
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// Question normalisation and pattern dispatch
// ---------------------------------------------------------------------------

/// True for a trailing bench/harness instruction line ("Give the final
/// numeric answer.", "Answer with the letter of the correct choice.").
/// Only whole-line / whole-suffix instructions qualify, so production
/// prompts that merely contain these words are untouched.
fn is_answer_instruction(s: &str) -> bool {
    let t = s
        .trim()
        .trim_end_matches(['.', '!', ':'])
        .trim()
        .to_ascii_lowercase();
    [
        "give the final",
        "give final",
        "give your final",
        "give the answer",
        "give your answer",
        "answer with the letter",
        "answer with a letter",
        "answer with the correct",
        "answer with only",
        "respond with the letter",
        "respond with only",
        "reply with the letter",
        "choose the correct",
        "choose the best",
        "select the correct",
        "select the best",
        "pick the correct",
        "final numeric answer",
        "final answer",
    ]
    .iter()
    .any(|p| t == *p || t.starts_with(&format!("{p} ")))
}

/// True for a multiple-choice option line: `A. 32400`, `B) 6000`,
/// `C. C)600` (AQuA double-label shape). The label must be a single
/// capital letter A–J followed by `.` or `)`.
fn is_option_line(s: &str) -> bool {
    let t = s.trim_start();
    let mut chars = t.chars();
    match (chars.next(), chars.next()) {
        (Some(c), Some(sep)) => {
            ('A'..='J').contains(&c)
                && (sep == '.' || sep == ')')
                && !chars.as_str().trim().is_empty()
        }
        _ => false,
    }
}

/// Strip harness wrapper around a question: a leading `Question:`
/// label, trailing answer-instruction lines, and a trailing
/// multiple-choice options block (A. … E. …). Bare production prompts
/// (no wrapper lines) are returned unchanged apart from trimming.
/// Idempotent.
pub fn strip_answer_wrapper(original: &str) -> String {
    let mut text = original.trim().to_string();
    // Leading "Question:" label (bench shape).
    if text.len() > 9 && text.is_char_boundary(9) && text[..9].eq_ignore_ascii_case("question:") {
        text = text[9..].trim_start().to_string();
    }
    loop {
        let trimmed = text.trim_end().to_string();
        // Same-line instruction after the question mark:
        // "...? Give the final numeric answer."
        if let Some(qpos) = trimmed.rfind('?') {
            let suffix = trimmed[qpos + 1..].trim();
            if !suffix.is_empty() && is_answer_instruction(suffix) {
                text = trimmed[..=qpos].to_string();
                continue;
            }
        }
        let mut lines: Vec<&str> = trimmed.lines().collect();
        // Drop trailing blank lines first (lines() already skips a
        // single trailing newline; interior blanks at the end remain).
        while lines.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
            lines.pop();
        }
        let Some(last) = lines.last().copied() else {
            return String::new();
        };
        if lines.len() >= 2 && is_answer_instruction(last) {
            lines.pop();
            text = lines.join("\n");
            continue;
        }
        // Trailing options block: >= 2 contiguous option lines with
        // strictly increasing labels starting at A, preceded by
        // non-option content. A lone option-looking line is kept
        // (could be a list item in a real prompt).
        let mut start = lines.len();
        while start > 0 && is_option_line(lines[start - 1]) {
            start -= 1;
        }
        let block = &lines[start..];
        if start >= 1
            && (2..=10).contains(&block.len())
            && block
                .iter()
                .enumerate()
                .all(|(i, l)| l.trim_start().chars().next() == Some((b'A' + i as u8) as char))
        {
            text = lines[..start].join("\n");
            continue;
        }
        return trimmed;
    }
}

fn normalize_question(q: &str) -> String {
    let pre = q
        .trim()
        .replace("what's", "what is")
        .replace("What's", "what is");
    let mut s = words_to_numbers(&pre);
    s = s.trim().to_string();
    while s.ends_with('?') || s.ends_with('.') {
        // Keep a trailing decimal point on a bare number ("what is 2." is
        // still just punctuation in a question, so stripping is safe).
        s.pop();
        s = s.trim_end().to_string();
    }
    if let Some(rest) = strip_phrase(&s, "please") {
        s = rest.to_string();
    }
    // JS strips leading question framing early so downstream patterns see a
    // clean expression.
    if let Some(rest) = strip_any_phrase(
        &s,
        &["what is", "calculate", "compute", "evaluate", "how much is"],
    ) {
        s = rest.to_string();
    }
    if let Some(rest) = strip_phrase(&s, "please") {
        s = rest.to_string();
    }
    s.trim().to_string()
}

/// Strip one of `prefixes`, also allowing a leading "the"
/// ("what is the derivative of ..." -> "the derivative of ...").
fn strip_pattern<'a>(s: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    if let Some(rest) = strip_any_phrase(s, prefixes) {
        return Some(rest);
    }
    let rest = strip_phrase(s, "the")?;
    strip_any_phrase(rest, prefixes)
}

fn eval_value(expr: &str) -> Result<f64, String> {
    let v = eval_expression(expr)?;
    if v.value.is_finite() {
        Ok(v.value)
    } else {
        Err("result is not finite".to_string())
    }
}

fn parse_number_list(s: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.is_empty() || tok == "and" {
            continue;
        }
        // Fail closed: every token must be a number (JS silently dropped
        // non-numeric tokens via parseFloat/filter).
        if !tok.chars().any(|c| c.is_ascii_digit()) || !looks_like_expression(tok) {
            return Err(format!("not a number: {}", tok));
        }
        out.push(eval_value(tok)?);
    }
    if out.is_empty() {
        return Err("no numbers found".to_string());
    }
    Ok(out)
}

fn convert_answer(amount: f64, source: &str, target: &str) -> Result<NlAnswer, String> {
    let result = match convert_unit(amount, source, target) {
        Ok(v) => v,
        Err(first_err) => {
            // Compound source units may need the unit-expression engine to
            // reduce them first ("5 km/h" -> value in some base unit).
            match eval_unit_expression(&format!("{} {}", fmt_num_precise(amount), source)) {
                Ok((v, unit)) => convert_unit(v, &unit, target).map_err(|_| first_err)?,
                Err(_) => return Err(first_err),
            }
        }
    };
    if !result.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(answer(
        format!(
            "{} {} = {} {}",
            fmt_num(amount),
            source,
            fmt_num(result),
            target
        ),
        Some(result),
        None,
    ))
}

/// Answer a natural-language math question, or `Err` if it is not understood
/// or cannot be computed exactly.  Never guesses.
pub fn ask(question: &str) -> Result<NlAnswer, String> {
    // LaTeX perception: symbolic notation ($\frac{a}{b}$, \%, \cdot,
    // $…$ delimiters) is normalized before any pattern stage, so a
    // symbolic problem reaches the same calculator stages as its
    // plain-text form instead of abstaining at tokenisation.
    let latex = crate::calc_ledger::normalize_latex(question);
    let stripped = strip_answer_wrapper(&latex);
    let original = stripped.trim();
    if original.is_empty() {
        return Err("empty query".to_string());
    }
    let s = normalize_question(original);
    if s.is_empty() {
        return Err("empty query".to_string());
    }
    // Word-problem perception: precision-first story templates. Only the
    // story + final-question shape can match, so the symbolic/NL patterns
    // below are unaffected; abstention falls through to them.
    if let Some(ans) = word_problem(original) {
        return Ok(ans);
    }

    // integrate X from A to B (numeric definite)
    if let Some(rest) = strip_pattern(
        &s,
        &[
            "integrate",
            "integral of",
            "compute the integral of",
            "definite integral of",
        ],
    ) {
        if let Some((fstr, bounds)) = rest.split_once(" from ") {
            let (a_str, b_str) = bounds
                .split_once(" to ")
                .ok_or("definite integral needs 'from A to B'")?;
            let fstr = fstr.trim().strip_suffix(" dx").unwrap_or(fstr.trim());
            if fstr.is_empty() {
                return Err("missing integrand".to_string());
            }
            let a = eval_value(a_str.trim())?;
            let b = eval_value(b_str.trim())?;
            let r = definite_integral(fstr, a, b)?;
            return value_answer(&format!("∫[{},{}] {} dx", fmt_num(a), fmt_num(b), fstr), r);
        }
        // integrate X (symbolic indefinite)
        let fstr = rest.strip_suffix(" dx").unwrap_or(rest).trim();
        if fstr.is_empty() {
            return Err("missing integrand".to_string());
        }
        let result = integrate(fstr)?;
        let suffix = if result.trim_end().ends_with("+ C") {
            ""
        } else {
            " + C"
        };
        return Ok(answer(
            format!("∫{} dx = {}{}", fstr, result, suffix),
            None,
            Some(result),
        ));
    }
    if let Some(rest) = strip_pattern(&s, &["antiderivative of"]) {
        let fstr = rest.strip_suffix(" dx").unwrap_or(rest).trim();
        let result = integrate(fstr)?;
        let suffix = if result.trim_end().ends_with("+ C") {
            ""
        } else {
            " + C"
        };
        return Ok(answer(
            format!("∫{} dx = {}{}", fstr, result, suffix),
            None,
            Some(result),
        ));
    }

    // derivative of X
    if let Some(rest) = strip_pattern(
        &s,
        &[
            "derivative of",
            "differentiate",
            "d/dx of",
            "derive",
            "d/dx",
        ],
    ) {
        let fstr = rest
            .strip_suffix(" with respect to x")
            .unwrap_or(rest)
            .trim();
        if fstr.is_empty() {
            return Err("missing expression to differentiate".to_string());
        }
        let result = differentiate(fstr)?;
        return Ok(answer(
            format!("d/dx[{}] = {}", fstr, result),
            None,
            Some(result),
        ));
    }

    // solve X = Y (numeric root of X-Y, JS brackets)
    if let Some(rest) = strip_pattern(
        &s,
        &[
            "solve for x",
            "solve equation",
            "solve",
            "find x for",
            "find x where",
        ],
    ) {
        let rest = rest.strip_prefix(':').map(|r| r.trim()).unwrap_or(rest);
        let mut parts = rest.splitn(2, '=');
        let lhs = parts.next().unwrap_or("").trim();
        let rhs = match parts.next() {
            Some(r) => r.trim(),
            None => return Err("solve needs an equation with '='".to_string()),
        };
        if lhs.is_empty() || rhs.is_empty() || rhs.contains('=') {
            return Err("malformed equation".to_string());
        }
        if !has_standalone_var(lhs, 'x') && !has_standalone_var(rhs, 'x') {
            return Err("equation has no x to solve for".to_string());
        }
        let diff = format!("({})-({})", lhs, rhs);
        let f = |x: f64| eval_with_var(&diff, 'x', x);
        // Collect every root in [-10, 10], not just the first bracket
        // hit: `x^2=4` has two roots and reporting only one (without
        // saying so) is a wrong answer. Roots on a bracket boundary
        // are found twice and deduplicated.
        let mut roots: Vec<f64> = Vec::new();
        let mut b0 = -10.0;
        while b0 < 10.0 {
            if let Ok(root) = find_root(&f, b0, b0 + 2.0) {
                if root.is_finite()
                    && !roots.iter().any(|r: &f64| (r - root).abs() < 1e-7)
                {
                    roots.push(root);
                }
            }
            b0 += 2.0;
        }
        if roots.is_empty() {
            return Err("no root found in [-10,10] (try a narrower question)".to_string());
        }
        let mut max_residual = 0.0f64;
        for root in &roots {
            max_residual = max_residual.max(f(*root)?.abs());
        }
        let joined = roots
            .iter()
            .map(|r| format!("x = {}", fmt_num(*r)))
            .collect::<Vec<_>>()
            .join(" or ");
        return Ok(answer(
            format!(
                "{}  (verify: |LHS−RHS| <= {} for each root in [-10,10])",
                joined,
                fmt_num(max_residual)
            ),
            Some(roots[0]),
            None,
        ));
    }

    // factorial of N / N factorial (extension; JS engine has postfix !)
    if let Some(rest) = strip_pattern(&s, &["factorial of"]) {
        return expr_answer(&format!("{}!", rest.trim()), &format!("({})!", rest.trim()));
    }
    if let Some(head) = s.strip_suffix(" factorial") {
        return expr_answer(&format!("{}!", head.trim()), &format!("({})!", head.trim()));
    }

    // factor N
    if let Some(rest) = strip_pattern(
        &s,
        &[
            "prime factorization of",
            "prime factors of",
            "factorize",
            "factor",
        ],
    ) {
        let n = parse_int_strict(rest)
            .ok_or_else(|| format!("factor needs an integer, got: {}", rest))?;
        if n == 0 || n == 1 || n == -1 {
            return Err(format!("{} has no prime factorization", n));
        }
        let mut fac = prime_factors(n.abs())?;
        if n < 0 {
            fac.insert(0, -1);
        }
        let joined = fac
            .iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join(" × ");
        return Ok(answer(
            format!("{} = {}", n, joined),
            Some(n as f64),
            Some(joined),
        ));
    }

    // is N prime
    {
        let candidate = strip_phrase(&s, "is").unwrap_or(&s);
        let head = candidate
            .strip_suffix(" a prime number")
            .or_else(|| candidate.strip_suffix(" prime"));
        if let Some(head) = head {
            // Only claim the pattern when it really is "is N prime" shaped;
            // a bare "... prime" with a non-integer head is not understood.
            if s.starts_with("is ") || parse_int_strict(head).is_some() {
                let p = parse_int_strict(head)
                    .ok_or_else(|| format!("primality needs an integer, got: {}", head))?;
                let prime = is_prime(p);
                return Ok(answer(
                    if prime {
                        format!("{} is prime ✓", p)
                    } else {
                        format!("{} is not prime", p)
                    },
                    None,
                    None,
                ));
            }
        }
    }

    // gcd / lcm
    for (prefixes, name) in [
        (vec!["gcd", "greatest common divisor"], "gcd"),
        (vec!["lcm", "least common multiple"], "lcm"),
    ] {
        if let Some(rest) = strip_pattern(&s, &prefixes) {
            let rest = strip_phrase(rest, "of").unwrap_or(rest);
            let nums: Vec<&str> = rest
                .split(|c: char| c == ',' || c.is_whitespace())
                .filter(|t| !t.is_empty() && *t != "and")
                .collect();
            if nums.len() != 2 {
                return Err(format!("{} needs exactly two integers", name));
            }
            let a = parse_int_strict(nums[0]).ok_or_else(|| format!("{} needs integers", name))?;
            let b = parse_int_strict(nums[1]).ok_or_else(|| format!("{} needs integers", name))?;
            return expr_answer(
                &format!("{}({}, {})", name, a, b),
                &format!("{}({},{})", name, a, b),
            );
        }
    }

    // plot X: not a computation — fail closed (JS returned a plot request).
    if strip_pattern(&s, &["plot", "graph"]).is_some() {
        return Err("plotting is not a computation this layer can answer".to_string());
    }

    // N in binary/hex/octal (before unit conversion, which would otherwise
    // see "in" as a unit separator)
    {
        let body = strip_phrase(&s, "convert").unwrap_or(&s);
        if let Some((num, rest)) = leading_number(body) {
            let rest = rest.trim();
            let base_word = strip_phrase(rest, "in")
                .or_else(|| strip_phrase(rest, "to"))
                .or_else(|| strip_phrase(rest, "into"));
            if let Some(base_word) = base_word {
                let base = match base_word.trim() {
                    "binary" => Some(2),
                    "hex" | "hexadecimal" => Some(16),
                    "octal" => Some(8),
                    "decimal" => Some(10),
                    _ => None,
                };
                if let Some(base) = base {
                    if num != num.trunc() || num.abs() > 9.0e15 {
                        return Err("base conversion needs an integer".to_string());
                    }
                    let n = num as i64;
                    let digits = format_radix(n, base);
                    return Ok(answer(
                        format!("{} = {} ({})", n, digits, base_word.trim()),
                        Some(num),
                        Some(digits),
                    ));
                }
            }
        }
    }

    // how many <target> in <amount> <source> (extension of convert)
    if let Some(rest) = strip_phrase(&s, "how many") {
        let split = rest
            .split_once(" are in ")
            .or_else(|| rest.split_once(" in "))
            .or_else(|| rest.split_once(" per "));
        let (target, amount_source) = match split {
            Some(p) => p,
            None => return Err("not understood: expected 'how many X in Y'".to_string()),
        };
        let target = target.trim();
        let amount_source = amount_source.trim();
        let (amount, source) = if let Some((v, r)) = leading_number(amount_source) {
            (v, r.trim())
        } else if let Some(r) =
            strip_phrase(amount_source, "a").or_else(|| strip_phrase(amount_source, "an"))
        {
            (1.0, r.trim())
        } else {
            return Err("not understood: expected an amount in 'how many X in Y'".to_string());
        };
        if !is_unit_like(target) || !is_unit_like(source) {
            return Err("not understood: expected units in 'how many X in Y'".to_string());
        }
        return convert_answer(amount, source, target);
    }

    // convert X unit to unit (also bare "X unit to unit", as in JS)
    {
        let explicit = strip_phrase(&s, "convert");
        let body = explicit.unwrap_or(&s);
        if let Some((amount, rest)) = leading_number(body) {
            let rest = rest.trim();
            let mut found: Option<(&str, &str)> = None;
            for sep in [" into ", " to ", " in "] {
                let mut search_from = 0;
                while let Some(idx) = rest[search_from..].find(sep) {
                    let idx = search_from + idx;
                    let source = rest[..idx].trim();
                    let target = rest[idx + sep.len()..].trim();
                    if is_unit_like(source) && is_unit_like(target) {
                        found = Some((source, target));
                        break;
                    }
                    search_from = idx + sep.len();
                }
                if found.is_some() {
                    break;
                }
            }
            if let Some((source, target)) = found {
                return convert_answer(amount, source, target);
            }
            if explicit.is_some() {
                return Err("not understood: expected 'convert X unit to unit'".to_string());
            }
        } else if explicit.is_some() {
            return Err("not understood: expected 'convert X unit to unit'".to_string());
        }
    }

    // what percent of Y is X (extension)
    if let Some(rest) = strip_phrase(&s, "what percent of") {
        if let Some((y, x)) = rest.split_once(" is ") {
            return expr_answer(
                &format!("what percent of {} is {}", y.trim(), x.trim()),
                &format!("({})/({})*100", x.trim(), y.trim()),
            );
        }
        return Err("not understood: expected 'what percent of Y is X'".to_string());
    }

    // X percent of Y / X% of Y
    if let Some((pct, rest)) = leading_number(&s) {
        let rest = rest.trim_start();
        let after_pct = rest
            .strip_prefix('%')
            .map(|r| r.trim_start())
            .or_else(|| strip_phrase(rest, "percent"));
        if let Some(after_pct) = after_pct {
            if let Some(expr) = strip_phrase(after_pct, "of") {
                // Nested percent-of chains: "10% of 10% of 1000".
                let inner = expr.trim();
                if inner.contains("% of") || inner.contains("percent of") {
                    if let Ok(sub) = ask(inner) {
                        if let Some(v) = sub.value {
                            return expr_answer(
                                &format!("{}% of {}", fmt_num(pct), inner),
                                &format!("{}/100*({})", fmt_num_precise(pct), fmt_num_precise(v)),
                            );
                        }
                    }
                }
                return expr_answer(
                    &format!("{}% of {}", fmt_num(pct), expr.trim()),
                    &format!("{}/100*({})", fmt_num_precise(pct), expr.trim()),
                );
            }
        }
        // half of Y / quarter of Y (word numbers already rewritten)
        if matches!(pct, 0.5 | 0.25 | 0.75) {
            if let Some(expr) = strip_phrase(rest, "of") {
                let name = match pct {
                    0.5 => "half",
                    0.25 => "quarter",
                    _ => "three quarters",
                };
                return expr_answer(
                    &format!("{} of {}", name, expr.trim()),
                    &format!("{}*({})", fmt_num_precise(pct), expr.trim()),
                );
            }
        }
    }

    // average/mean of list
    if let Some(rest) = strip_pattern(&s, &["average of", "mean of"]) {
        let nums = parse_number_list(rest)?;
        let avg = nums.iter().sum::<f64>() / nums.len() as f64;
        let mut a = value_answer("mean", avg)?;
        a.text = format!("mean = {}  (n={})", fmt_num(avg), nums.len());
        return Ok(a);
    }
    // standard deviation (sample, as in JS)
    if let Some(rest) = strip_pattern(&s, &["standard deviation of", "std dev of", "stddev of"]) {
        let nums = parse_number_list(rest)?;
        if nums.len() < 2 {
            return Err("need ≥2 numbers".to_string());
        }
        let mean = nums.iter().sum::<f64>() / nums.len() as f64;
        let var =
            nums.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (nums.len() - 1) as f64;
        let sd = var.sqrt();
        let mut a = value_answer("σ", sd)?;
        a.text = format!("σ = {}  (sample, n={})", fmt_num(sd), nums.len());
        return Ok(a);
    }

    // expand X
    if let Some(rest) = strip_pattern(&s, &["expand"]) {
        let expr = rest.trim();
        if expr.is_empty() || !looks_like_expression(expr) {
            return Err("not understood: expand needs an expression".to_string());
        }
        let result = expand(expr)?;
        return Ok(answer(format!("{} = {}", expr, result), None, Some(result)));
    }

    // laplace of X (including JS's "laplaceof X" and "l{...}")
    {
        let lap = strip_pattern(
            &s,
            &["laplace transform of", "laplace of", "laplaceof", "laplace"],
        )
        .map(|r| r.trim().to_string())
        .or_else(|| {
            s.strip_prefix("l{")
                .map(|r| r.strip_suffix('}').unwrap_or(r).trim().to_string())
        });
        if let Some(mut expr) = lap {
            if let Some(r) = strip_phrase(&expr.clone(), "of") {
                expr = r.to_string();
            }
            if expr.is_empty() {
                return Err("missing expression for Laplace transform".to_string());
            }
            let result = laplace_str(&expr)?;
            return Ok(answer(
                format!("L{{{}}} = {}", expr, result),
                None,
                Some(result),
            ));
        }
    }

    // limit
    {
        // limit as x approaches A of EXPR
        for marker in ["limit as x approaches ", "limit as x -> ", "limit as x → "] {
            if let Some(rest) = s.strip_prefix(marker) {
                let (point, expr) = rest
                    .split_once(" of ")
                    .ok_or("limit needs 'limit as x approaches A of EXPR'")?;
                let a = eval_value(point.trim())?;
                let v = num_limit(expr.trim(), a)?;
                return value_answer(&format!("lim(x→{}) {}", point.trim(), expr.trim()), v);
            }
        }
        {
            let body = strip_pattern(&s, &["limit of", "limit"]).unwrap_or(&s);
            let mut split: Option<(&str, &str)> = None;
            for marker in [" as x approaches ", " as x -> ", " as x → "] {
                if let Some(p) = body.split_once(marker) {
                    split = Some(p);
                    break;
                }
            }
            if let Some((expr, point)) = split {
                let a = eval_value(point.trim())?;
                let v = num_limit(expr.trim(), a)?;
                return value_answer(&format!("lim(x→{}) {}", point.trim(), expr.trim()), v);
            }
            if body != s {
                return Err(
                    "not understood: expected 'limit of EXPR as x approaches A'".to_string()
                );
            }
        }
    }

    // sum from A to B of EXPR / sum of EXPR from A to B
    {
        let sum_body = strip_pattern(&s, &["sum"]).map(|r| r.to_string());
        let bare_from = sum_body.is_none() && s.starts_with("from ");
        if sum_body.is_some() || bare_from {
            let body = sum_body.unwrap_or_else(|| s.clone());
            let parsed = parse_sum(&body);
            match parsed {
                Some((a_str, b_str, expr)) => {
                    // Checked bounds arithmetic: extreme bounds must
                    // error, never overflow `b - a` / `n += 1` (a
                    // saturating f64->i64 cast made `b - a` panic in
                    // debug builds for e.g. -1e30..1e30).
                    let bound = |s: &str| -> Result<i64, String> {
                        let v = eval_value(s)?.round();
                        if !v.is_finite() || v.abs() > 9.0e15 {
                            return Err("sum bound out of range".to_string());
                        }
                        Ok(v as i64)
                    };
                    let a = bound(&a_str)?;
                    let b = bound(&b_str)?;
                    if b < a {
                        return Err("upper bound < lower bound".to_string());
                    }
                    let span = b
                        .checked_sub(a)
                        .ok_or_else(|| "range too large".to_string())?;
                    if span > 1_000_000 {
                        return Err("range too large".to_string());
                    }
                    let var = ['k', 'n', 'i', 'x']
                        .into_iter()
                        .find(|v| has_standalone_var(&expr, *v));
                    let mut total = 0.0;
                    let mut n = a;
                    loop {
                        let term = match var {
                            Some(v) => eval_with_var(&expr, v, n as f64)?,
                            None => eval_value(&expr)?,
                        };
                        total += term;
                        if n == b {
                            break;
                        }
                        n = n
                            .checked_add(1)
                            .ok_or_else(|| "range too large".to_string())?;
                    }
                    return value_answer(&format!("Σ[{},{}] {}", a, b, expr), total);
                }
                None => {
                    if s.starts_with("sum") {
                        return Err(
                            "not understood: expected 'sum from A to B of EXPR'".to_string()
                        );
                    }
                }
            }
        }
    }

    // Nth prime
    {
        let body = strip_phrase(&s, "the").unwrap_or(&s);
        if let Some((num, rest)) = leading_number(body) {
            let rest = rest.trim();
            for suffix in ["st prime", "nd prime", "rd prime", "th prime"] {
                if rest == suffix {
                    if num != num.trunc() {
                        return Err("nth prime needs an integer".to_string());
                    }
                    let p = nth_prime(num as i64)?;
                    return Ok(answer(
                        format!("p({}) = {}", num as i64, p),
                        Some(p as f64),
                        Some(p.to_string()),
                    ));
                }
            }
        }
    }

    // sqrt of X, cube root of X, square/cube of X, X squared, X cubed
    if let Some(rest) = strip_pattern(&s, &["square root of", "sqrt of"]) {
        return expr_answer(
            &format!("√({})", rest.trim()),
            &format!("sqrt({})", rest.trim()),
        );
    }
    if let Some(rest) = strip_pattern(&s, &["cube root of", "cbrt of"]) {
        return expr_answer(
            &format!("∛({})", rest.trim()),
            &format!("cbrt({})", rest.trim()),
        );
    }
    if let Some(rest) = strip_pattern(&s, &["square of"]) {
        return expr_answer(
            &format!("({})²", rest.trim()),
            &format!("({})^2", rest.trim()),
        );
    }
    if let Some(rest) = strip_pattern(&s, &["cube of"]) {
        return expr_answer(
            &format!("({})³", rest.trim()),
            &format!("({})^3", rest.trim()),
        );
    }
    if let Some(head) = s.strip_suffix(" squared") {
        return expr_answer(
            &format!("({})²", head.trim()),
            &format!("({})^2", head.trim()),
        );
    }
    if let Some(head) = s.strip_suffix(" cubed") {
        return expr_answer(
            &format!("({})³", head.trim()),
            &format!("({})^3", head.trim()),
        );
    }

    // trig of X (radians, as JS set before evaluating)
    for name in ["sin", "cos", "tan"] {
        if let Some(rest) = strip_phrase(&s, &format!("{} of", name)) {
            return expr_answer(
                &format!("{}({})", name, rest.trim()),
                &format!("{}({})", name, rest.trim()),
            );
        }
    }

    // molar mass of H2O (formula is case-sensitive: read the original)
    if strip_pattern(&s, &["molar mass of"]).is_some() {
        let lower = original.to_lowercase();
        let idx = lower.find("molar mass of").ok_or("bad formula")? + "molar mass of".len();
        let formula: String = original[idx..]
            .trim()
            .trim_end_matches(['?', '.'])
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if formula.is_empty() {
            return Err("bad formula".to_string());
        }
        let total = molar_mass(&formula)?;
        return Ok(answer(
            format!("M({}) = {:.3} g/mol", formula, total),
            Some(total),
            None,
        ));
    }

    // element lookup / atomic mass
    {
        let body = strip_phrase(&s, "element").unwrap_or(&s);
        if let Some(rest) = strip_any_phrase(body, &["atomic mass of", "mass of"]) {
            let e = element_info(rest.trim())?;
            return Ok(answer(
                format!("{} atomic mass = {} u", e.2, fmt_num(e.3)),
                Some(e.3),
                None,
            ));
        }
        if body != s {
            let e = element_info(body.trim())?;
            return Ok(answer(
                format!(
                    "{} ({}), Z={}, mass={} u, group {}, period {}, {}",
                    e.2,
                    e.1,
                    e.0,
                    fmt_num(e.3),
                    e.4,
                    e.5,
                    e.6
                ),
                Some(e.3),
                None,
            ));
        }
    }

    // Fallback: bare expression (guarded — prose never reaches the engine).
    if looks_like_expression(&s) {
        match expr_answer(&s, &s) {
            Ok(a) => return Ok(a),
            Err(expr_err) => {
                if let Ok(a) = unit_expression_answer(&s) {
                    return Ok(a);
                }
                return Err(expr_err);
            }
        }
    }
    // Unit arithmetic, e.g. "5 km + 300 m".
    if s.chars().any(|c| c.is_ascii_digit())
        && s.chars().any(|c| c.is_alphabetic())
        && s.chars().any(|c| "+-*/".contains(c))
    {
        if let Ok(a) = unit_expression_answer(&s) {
            return Ok(a);
        }
    }

    Err(
        "I don't understand yet. Try: 'integrate x^2 from 0 to 1', 'derivative of sin(x)', \
         'solve x^2=4', 'factor 360', 'is 97 prime', 'convert 5 km to miles'"
            .to_string(),
    )
}

fn unit_expression_answer(s: &str) -> Result<NlAnswer, String> {
    let (value, unit) = eval_unit_expression(s)?;
    if !value.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(answer(
        format!("{} = {} {}", s, fmt_num(value), unit),
        Some(value),
        None,
    ))
}

fn format_radix(mut n: i64, base: u32) -> String {
    if n == 0 {
        return "0".to_string();
    }
    let neg = n < 0;
    if neg {
        n = -n;
    }
    let mut digits = Vec::new();
    while n > 0 {
        let d = (n % base as i64) as u32;
        digits.push(char::from_digit(d, base).unwrap().to_ascii_uppercase());
        n /= base as i64;
    }
    if neg {
        digits.push('-');
    }
    digits.iter().rev().collect()
}

/// Parse the two JS/extension sigma-sum shapes.
/// Returns `(lower, upper, expr)`.
fn parse_sum(body: &str) -> Option<(String, String, String)> {
    let body = body.trim();
    // from A to B of EXPR
    if let Some(rest) = strip_phrase(body, "from") {
        let (a, rest) = rest.split_once(" to ")?;
        let (b, expr) = rest.split_once(" of ")?;
        return Some((clean_bound(a), clean_bound(b), expr.trim().to_string()));
    }
    // of EXPR from A to B  /  EXPR from A to B
    let body = strip_phrase(body, "of").unwrap_or(body);
    let (expr, bounds) = body.split_once(" from ")?;
    let (a, b) = bounds.split_once(" to ")?;
    Some((clean_bound(a), clean_bound(b), expr.trim().to_string()))
}

fn clean_bound(s: &str) -> String {
    let t = s.trim();
    // "k=1" -> "1"
    if let Some((var, value)) = t.split_once('=') {
        if var.trim().len() == 1 && var.trim().chars().all(|c| c.is_alphabetic()) {
            return value.trim().to_string();
        }
    }
    t.to_string()
}

// ---------------------------------------------------------------------------
// Word-problem perception (precision-first, deterministic)
//
// A GSM8K-style story problem is answered only when ALL of the following
// hold; otherwise this layer abstains (`None`) and `ask` falls through to
// the older patterns / Err, so the grounding gate never receives a guessed
// trace:
//
// * a final interrogative sentence is present (the text ends in `?`, with
//   no earlier `?`) and at least one declarative story sentence precedes it;
// * every numeral in story + question is consumed by exactly one template
//   slot (an unconsumed number — a distractor, a year, an age — abstains);
// * date / phone / range / approximation / vague-quantifier guards pass;
// * units are consistent along every operation (money with money, the same
//   count/measure noun, rate time-unit == elapsed time-unit);
// * the result is sane (finite, non-negative, integral for discrete
//   counts, exact division where the wording requires it, percent bounds);
// * ambiguity abstains: every template that fully matches is collected and
//   if two give different values the problem is not answered.
//
// Templates: buys N at $X each (single + multi-item), change from a payment,
// rate x time (and rate division), groups of / packs, ledger gain-loss
// chains, split equally, unit price, percent / discount / tax / tip,
// half / double / twice, relational more / fewer / times-as-many (with
// chains and total / difference questions), sum / difference / product
// chains, and compositions of the above via the entity-ledger engine
// (groups then give-away, rate then extra, purchase then percent, ledger
// then split, relational then ledger, ...).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum WpUnit {
    Money,
    /// Discrete count noun, singularised key + display form as written.
    Count(String, String),
    /// Continuous measure noun (miles, liters, hours, ...).
    Measure(String, String),
    /// Dimensionless / generic total ("how many in all").
    Generic,
}

impl WpUnit {
    fn key(&self) -> &str {
        match self {
            WpUnit::Money => "$",
            WpUnit::Count(k, _) | WpUnit::Measure(k, _) => k,
            WpUnit::Generic => "",
        }
    }
    fn label(&self) -> String {
        match self {
            WpUnit::Money => "dollars".to_string(),
            WpUnit::Count(_, d) | WpUnit::Measure(_, d) => d.clone(),
            WpUnit::Generic => String::new(),
        }
    }
    fn is_discrete(&self) -> bool {
        matches!(self, WpUnit::Count(..))
    }
    /// Same dimension for add/subtract: identical noun, or one side generic.
    fn compatible(&self, other: &WpUnit) -> bool {
        match (self, other) {
            (WpUnit::Generic, _) | (_, WpUnit::Generic) => true,
            (WpUnit::Money, WpUnit::Money) => true,
            _ => self.key() == other.key() && !self.key().is_empty(),
        }
    }
}

#[derive(Debug, Clone)]
struct WpNum {
    value: f64,
    sent: usize,
    tok: usize,
    money: bool,
    percent: bool,
    /// Noun immediately following the number, singularised.
    noun: Option<String>,
    noun_display: Option<String>,
}

#[derive(Debug, Clone)]
struct Wp {
    /// Tokenised sentences; the last is the question.
    sents: Vec<Vec<String>>,
    nums: Vec<WpNum>,
    /// Lowercased proper names found in the original casing.
    names: Vec<String>,
}

impl Wp {
    fn question(&self) -> &[String] {
        self.sents.last().map(|s| s.as_slice()).unwrap_or(&[])
    }
    fn qsent(&self) -> usize {
        self.sents.len() - 1
    }
    fn story_nums(&self) -> impl Iterator<Item = (usize, &WpNum)> {
        let q = self.qsent();
        self.nums.iter().enumerate().filter(move |(_, n)| n.sent < q)
    }
    fn question_nums(&self) -> Vec<usize> {
        let q = self.qsent();
        self.nums
            .iter()
            .enumerate()
            .filter(|(_, n)| n.sent == q)
            .map(|(i, _)| i)
            .collect()
    }
    fn sent_nums(&self, sent: usize) -> Vec<usize> {
        self.nums
            .iter()
            .enumerate()
            .filter(|(_, n)| n.sent == sent)
            .map(|(i, _)| i)
            .collect()
    }
    fn has_word(&self, sent: usize, words: &[&str]) -> bool {
        self.sents
            .get(sent)
            .map(|s| s.iter().any(|t| words.contains(&t.as_str())))
            .unwrap_or(false)
    }
}

#[derive(Debug, Clone)]
struct WpSol {
    value: f64,
    expr: String,
    unit: WpUnit,
    kind: &'static str,
    /// Money result that was rounded to cents (tax/tip/discount).
    rounded_cents: bool,
}

fn wp_singular(w: &str) -> String {
    match w {
        "people" => return "person".to_string(),
        "children" => return "child".to_string(),
        "men" => return "man".to_string(),
        "women" => return "woman".to_string(),
        "feet" => return "foot".to_string(),
        "teeth" => return "tooth".to_string(),
        "geese" => return "goose".to_string(),
        "mice" => return "mouse".to_string(),
        _ => {}
    }
    if let Some(stem) = w.strip_suffix("ies") {
        if stem.len() >= 2 {
            return format!("{}y", stem);
        }
    }
    if w.ends_with("ches") || w.ends_with("shes") || w.ends_with("sses")
        || w.ends_with("xes") || w.ends_with("zes")
    {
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

const WP_MEASURE: &[&str] = &[
    "mile", "kilometer", "kilometre", "meter", "metre", "centimeter", "centimetre",
    "millimeter", "millimetre", "foot", "inch", "yard", "liter", "litre",
    "milliliter", "millilitre", "kilogram", "gram", "milligram", "pound",
    "ounce", "gallon", "cup", "hour", "minute", "second", "day", "week",
    "month", "year", "degree", "watt", "kilowatt", "joule", "calorie",
    "kilocalorie", "ton", "tonne", "acre", "hectare",
];

const WP_TIME: &[&str] = &["hour", "minute", "second", "day", "week", "month", "year"];

fn wp_unit_for(noun: &str, display: &str) -> WpUnit {
    if WP_MEASURE.contains(&noun) {
        WpUnit::Measure(noun.to_string(), display.to_string())
    } else {
        WpUnit::Count(noun.to_string(), display.to_string())
    }
}

/// Words that may follow a number without being its unit noun.
const WP_NOT_NOUN: &[&str] = &[
    "each", "per", "more", "fewer", "less", "total", "in", "of", "and", "to",
    "for", "at", "with", "than", "left", "altogether", "together", "is",
    "are", "was", "were", "a", "an", "the", "then", "now", "altogether",
    "dollars", "dollar", "cents", "cent", "percent", "times", "as", "on",
    "by", "from", "into", "among", "between", "or", "if", "when", "after",
    "before", "over", "under", "about", "out", "off", "up", "down", "away",
    "back", "again", "all", "full", "equal", "equally", "long", "tall",
    "old", "wide", "deep", "high", "far", "much", "many", "does", "do",
    "did", "has", "have", "had", "gets", "get", "costs", "cost",
];

fn wp_is_number_token(t: &str) -> Option<f64> {
    if t.is_empty() || !t.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
        return None;
    }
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

/// Tokenise one sentence: words, numbers (decimals, thousands commas,
/// `a/b` fractions), and single symbol tokens `$ % + - * / = ( )`.
fn wp_tokenise(s: &str) -> Vec<String> {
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
            // Thousands separators: ,ddd groups with no space.
            while i + 4 <= chars.len()
                && chars[i] == ','
                && chars[i + 1..i + 4].iter().all(|d| d.is_ascii_digit())
                && (i + 4 == chars.len() || !chars[i + 4].is_ascii_digit())
            {
                i += 4;
            }
            // Decimal part.
            if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            // Fraction a/b (single slash, digits both sides).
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
        } else if "$%+-*/=()~".contains(c) {
            out.push(c.to_string());
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

fn wp_names(original: &str) -> Vec<String> {
    const NOT_NAME: &[&str] = &[
        "the", "a", "an", "she", "he", "it", "they", "there", "each", "how",
        "what", "in", "on", "after", "then", "first", "second", "third",
        "finally", "next", "if", "when", "now", "today", "yesterday",
        "tomorrow", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "mr", "mrs", "ms", "dr", "i", "this",
        "that", "these", "those", "every", "all", "both", "half", "double",
        "twice", "find", "calculate", "determine", "january", "february",
        "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december", "monday", "tuesday", "wednesday",
        "thursday", "friday", "saturday", "sunday",
    ];
    let mut names: Vec<String> = Vec::new();
    for raw in original.split(|c: char| !c.is_alphabetic() && c != '\'') {
        if raw.len() < 2 {
            continue;
        }
        let mut cs = raw.chars();
        let first = cs.next().unwrap();
        if first.is_uppercase() && cs.clone().any(|c| c.is_lowercase()) {
            let lower = raw.to_lowercase();
            if !NOT_NAME.contains(&lower.as_str()) && !names.contains(&lower) {
                names.push(lower);
            }
        }
    }
    names
}

/// Parse + guard phase. `None` = abstain before any template runs.
fn wp_parse(original: &str) -> Option<Wp> {
    let text = original.trim();
    // Final question required; exactly one '?', at the very end.
    if !text.ends_with('?') || text.matches('?').count() != 1 {
        return None;
    }
    // Digit + scale word ("3 dozen", "5 hundred") is rewritten to a
    // protected marker token so words_to_numbers does not turn the scale
    // word into a second numeral ("3 12 eggs") or glue it ("312 eggs").
    let mut attached = String::with_capacity(text.len());
    let lower_text = text.to_lowercase();
    let mut rest = text;
    let mut rest_lower = lower_text.as_str();
    loop {
        let mut found: Option<(usize, &str)> = None;
        for w in [" dozen", " hundred", " thousand", " million"] {
            let mut from = 0;
            while let Some(rel) = rest_lower[from..].find(w) {
                let idx = from + rel;
                if idx > 0 && rest_lower.as_bytes()[idx - 1].is_ascii_digit() {
                    if found.map(|(f, _)| idx < f).unwrap_or(true) {
                        found = Some((idx, w));
                    }
                    break;
                }
                from = idx + 1;
            }
        }
        let Some((idx, w)) = found else {
            attached.push_str(rest);
            break;
        };
        attached.push_str(&rest[..idx]);
        attached.push_str(&format!(" z{} ", &w[1..]));
        rest = &rest[idx + w.len()..];
        rest_lower = &rest_lower[idx + w.len()..];
    }
    let lowered = words_to_numbers(&attached);
    // Split sentences on . ! ; that are not inside a decimal.
    let chars: Vec<char> = lowered.chars().collect();
    let mut raw_sents: Vec<String> = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c == '?' {
            cur.push(c);
            raw_sents.push(std::mem::take(&mut cur));
        } else if (c == '.' || c == '!' || c == ';')
            && !(c == '.'
                && i > 0
                && chars[i - 1].is_ascii_digit()
                && i + 1 < chars.len()
                && chars[i + 1].is_ascii_digit())
        {
            raw_sents.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        raw_sents.push(cur);
    }
    let tokenised: Vec<Vec<String>> = raw_sents
        .iter()
        .map(|s| wp_tokenise(s))
        .filter(|t| !t.is_empty())
        .collect();
    // Compound story sentences joined by "(and) then" are two ledger
    // events: "loses 5 marbles and then finds 3 marbles".
    let mut sents: Vec<Vec<String>> = Vec::new();
    for (idx, sent) in tokenised.iter().enumerate() {
        if idx + 1 == tokenised.len() {
            sents.push(sent.clone());
            continue;
        }
        let mut start = 0;
        for i in 1..sent.len() {
            // "eats 2 apples and buys 3 apples": split before a second
            // verb clause (purchase lists start with a numeral, not a
            // verb, so they stay intact).
            let and_verb = sent[i] == "and"
                && i + 1 < sent.len()
                && (WP_GAIN_VERBS.contains(&sent[i + 1].as_str())
                    || WP_LOSS_VERBS.contains(&sent[i + 1].as_str())
                    || WP_BUY_VERBS.contains(&sent[i + 1].as_str()))
                && sent[start..i]
                    .iter()
                    .any(|t| wp_is_number_token(t).is_some());
            if and_verb {
                if i > start {
                    sents.push(sent[start..i].to_vec());
                }
                start = i + 1;
                continue;
            }
            if sent[i] == "then" {
                let end = if sent[i - 1] == "and" { i - 1 } else { i };
                if end > start {
                    sents.push(sent[start..end].to_vec());
                }
                start = i + 1;
            }
        }
        if start < sent.len() {
            sents.push(sent[start..].to_vec());
        }
    }
    if sents.len() < 2 {
        // Question-only chains ("What is the sum of 4, 5 and 6?",
        // "What is double 15?") are the one story-free exception.
        let q = &sents[0];
        if !q.iter().any(|t| {
            matches!(t.as_str(), "sum" | "product" | "difference" | "double" | "twice")
        }) {
            return None; // need story + question
        }
    }
    let question = sents.last().unwrap();
    let q_start_ok = matches!(
        question.first().map(|s| s.as_str()),
        Some("how") | Some("what") | Some("find") | Some("calculate") | Some("determine")
    ) || ((question.first().map(|s| s.as_str()) == Some("if")
        || question
            .iter()
            .any(|t| matches!(t.as_str(), "later" | "ago")))
        && question
            .iter()
            .any(|t| matches!(t.as_str(), "how" | "what")));
    if !q_start_ok {
        return None;
    }
    // A second interrogative clause inside the question is ambiguous.
    if question.windows(2).any(|w| {
        (w[0] == "and" || w[0] == "then") && (w[1] == "how" || w[1] == "what")
    }) {
        return None;
    }

    // ---- global guards over the whole token stream ----
    let flat: Vec<&str> = sents.iter().flat_map(|s| s.iter().map(|t| t.as_str())).collect();
    let has_seq = |seq: &[&str]| flat.windows(seq.len()).any(|w| w == seq);
    // Approximation / inequality / vague quantity: never exact.
    const APPROX: &[&str] = &[
        "about", "around", "roughly", "approximately", "approx", "almost",
        "nearly", "estimated", "estimate", "some", "several", "various",
        "certain", "few", "either", "or", "~", "±",
    ];
    if flat.iter().any(|t| APPROX.contains(t)) {
        return None;
    }
    for seq in [
        &["at", "least"][..],
        &["at", "most"][..],
        &["up", "to"][..],
        &["no", "more", "than"][..],
        &["no", "fewer", "than"][..],
        &["no", "less", "than"][..],
        &["or", "so"][..],
        &["more", "or", "less"][..],
        &["does", "not"][..],
        &["do", "not"][..],
        &["did", "not"][..],
        &["no", "longer"][..],
    ] {
        if has_seq(seq) {
            return None;
        }
    }
    // Months / weekdays with a numeral nearby are dates, not quantities.
    const MONTHS: &[&str] = &[
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
    ];
    if flat.iter().any(|t| MONTHS.contains(t)) {
        return None;
    }
    // Returns/refunds/exchanges and conditionals in the story change the
    // quantity in ways no template here models: abstain.
    if flat.iter().any(|t| {
        matches!(
            *t,
            "return" | "returns" | "returned" | "refund" | "refunds"
                | "exchange" | "exchanges" | "cancel" | "cancels" | "cancelled"
                | "instead" | "never"
        )
    }) {
        return None;
    }
    if sents[..sents.len() - 1]
        .iter()
        .any(|sent| sent.iter().any(|t| t == "if"))
    {
        return None;
    }
    // Ordinals (1st, 2nd, ...) are positions, not quantities here.
    // Suffix-strip, never split_at(len-2): that panics mid-char on
    // multibyte tokens ("león" split at byte 3, inside 'ó' — DROP
    // runner panic; IPA token with 'ə' likewise in SQuAD).
    if flat.iter().any(|t| {
        ["st", "nd", "rd", "th"].iter().any(|suf| {
            t.strip_suffix(suf).is_some_and(|digits| {
                !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
            })
        })
    }) {
        return None;
    }
    // Ordinal words outside sentence-initial sequencing position.
    for sent in &sents {
        for (i, t) in sent.iter().enumerate() {
            if matches!(
                t.as_str(),
                "first" | "second" | "third" | "fourth" | "fifth" | "sixth"
                    | "seventh" | "eighth" | "ninth" | "tenth" | "eleventh"
                    | "twelfth" | "thirteenth" | "fourteenth" | "fifteenth"
                    | "sixteenth" | "seventeenth" | "eighteenth" | "nineteenth"
                    | "twentieth"
            ) && i != 0
            {
                return None;
            }
        }
    }
    // Symbolic / analytic shapes no story template models: LaTeX,
    // exponents, equations, coordinate tuples, sequences, fraction
    // parts. Their numerals are not story quantities (a sum-chain over
    // them is a false positive), so abstain before any template runs.
    if text.contains('\\')
        || text.contains('^')
        || text.contains('{')
        || text.contains('}')
        || text.contains('#')
        || text.contains('=')
        || text.contains('<')
        || text.contains('>')
    {
        return None;
    }
    {
        // Coordinate tuple "(3, 1)" / "(-2,5)".
        let chars: Vec<char> = text.chars().collect();
        for i in 0..chars.len() {
            if chars[i] == '(' {
                let mut j = i + 1;
                while j < chars.len() && (chars[j].is_whitespace() || chars[j] == '-') {
                    j += 1;
                }
                let d0 = j;
                while j < chars.len() && (chars[j].is_ascii_digit() || chars[j] == '.') {
                    j += 1;
                }
                if j > d0 {
                    let mut k = j;
                    while k < chars.len() && chars[k].is_whitespace() {
                        k += 1;
                    }
                    if k < chars.len() && chars[k] == ',' {
                        return None;
                    }
                }
            }
        }
    }
    if flat.iter().any(|t| {
        matches!(
            *t,
            "coordinate" | "coordinates" | "midpoint" | "endpoint" | "endpoints"
                | "numerator" | "denominator" | "exponent" | "exponents"
                | "sequence" | "sequences" | "squared" | "cubed"
        )
    }) {
        return None;
    }

    // Distributive "Sara and Tom each have 5 marbles" is not modelled.
    {
        let names = wp_names(text);
        if names.len() >= 2
            && sents[..sents.len() - 1].iter().any(|sent| {
                sent.iter().any(|t| t == "each")
                    && sent.iter().filter(|t| names.contains(t)).count() >= 2
            })
        {
            return None;
        }
    }

    // ---- numeral inventory ----
    let mut nums: Vec<WpNum> = Vec::new();
    for (si, sent) in sents.iter().enumerate() {
        for (ti, tok) in sent.iter().enumerate() {
            let Some(value) = wp_is_number_token(tok) else { continue };
            // "each one costs $2": the rewritten pronoun "one" is not a
            // quantity slot.
            if value == 1.0
                && ti > 0
                && sent[ti - 1] == "each"
                && sent
                    .get(ti + 1)
                    .map(|t| matches!(t.as_str(), "costs" | "cost" | "is" | "gets"))
                    .unwrap_or(false)
            {
                continue;
            }
            // A bare 7+ digit run (no separators) is a phone/id, not a count.
            if tok.len() >= 7 && tok.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            if !(0.0..=1e9).contains(&value) {
                return None;
            }
            let prev = if ti > 0 { sent[ti - 1].as_str() } else { "" };
            let next = sent.get(ti + 1).map(|s| s.as_str()).unwrap_or("");
            let next2 = sent.get(ti + 2).map(|s| s.as_str()).unwrap_or("");
            let money = prev == "$"
                || matches!(next, "dollars" | "dollar" | "cents" | "cent" | "bucks");
            let percent = next == "%" || next == "percent";
            // Digit + scale word ("3 dozen eggs", "5 hundred marbles"):
            // words_to_numbers only rewrites word-number runs.
            let scale = match next {
                "zdozen" => Some(12.0),
                "zhundred" => Some(100.0),
                "zthousand" => Some(1_000.0),
                "zmillion" => Some(1_000_000.0),
                _ => None,
            };
            let (noun, noun_display) = if let Some(_scale) = scale {
                if !next2.is_empty()
                    && next2.chars().all(|c| c.is_alphabetic())
                    && !WP_NOT_NOUN.contains(&next2)
                {
                    (Some(wp_singular(next2)), Some(next2.to_string()))
                } else {
                    (None, None)
                }
            } else if money || percent {
                (None, None)
            } else if !next.is_empty()
                && next.chars().all(|c| c.is_alphabetic())
                && !WP_NOT_NOUN.contains(&next)
            {
                // Adjective + noun ("30 baseball cards", "5 red marbles"):
                // the unit is the second word.
                const ADJECTIVES: &[&str] = &[
                    "red", "blue", "green", "yellow", "black", "white",
                    "orange", "purple", "pink", "brown", "gray", "grey",
                    "big", "small", "large", "little", "new", "baseball",
                    "soccer", "tennis", "golf", "hockey", "football",
                    "basketball", "trading", "comic", "golden", "silver",
                ];
                if ADJECTIVES.contains(&next)
                    && !next2.is_empty()
                    && next2.chars().all(|c| c.is_alphabetic())
                    && !WP_NOT_NOUN.contains(&next2)
                {
                    (Some(wp_singular(next2)), Some(next2.to_string()))
                } else {
                    (Some(wp_singular(next)), Some(next.to_string()))
                }
            } else if matches!(next, "more" | "fewer" | "less")
                && !next2.is_empty()
                && next2.chars().all(|c| c.is_alphabetic())
                && !WP_NOT_NOUN.contains(&next2)
            {
                (Some(wp_singular(next2)), Some(next2.to_string()))
            } else {
                (None, None)
            };
            // Year in date context.
            if value.fract() == 0.0
                && (1900.0..=2099.0).contains(&value)
                && (matches!(prev, "in" | "on" | "during" | "since" | "year")
                    || next == "year")
            {
                return None;
            }
            nums.push(WpNum {
                value: if matches!(next, "cents" | "cent") {
                    value / 100.0
                } else if let Some(scale) = scale {
                    value * scale
                } else {
                    value
                },
                sent: si,
                tok: ti,
                money,
                percent,
                noun,
                noun_display,
            });
        }
    }
    if nums.is_empty()
        || (sents.len() >= 2 && !nums.iter().any(|n| n.sent < sents.len() - 1))
    {
        return None;
    }

    // Numeric-pattern guards: date / phone / range / inequality-before-num.
    for sent in &sents {
        for w in sent.windows(3) {
            let a = wp_is_number_token(&w[0]).is_some();
            let b = wp_is_number_token(&w[2]).is_some();
            if a && b && (w[1] == "-" || w[1] == "/") {
                return None; // date, phone, or range: not story arithmetic
            }
            if a && b && w[1] == "to" {
                return None; // range "3 to 5"
            }
        }
        for w in sent.windows(2) {
            // "more/fewer/less/greater than <num>", "over/under <num>".
            if wp_is_number_token(&w[1]).is_some()
                && matches!(w[0].as_str(), "over" | "under")
            {
                return None;
            }
        }
        for w in sent.windows(3) {
            if wp_is_number_token(&w[2]).is_some()
                && w[1] == "than"
                && matches!(w[0].as_str(), "more" | "fewer" | "less" | "greater")
            {
                return None;
            }
            if w[0] == "between"
                && wp_is_number_token(&w[1]).is_some()
                && !flat.iter().any(|t| *t == "difference")
            {
                return None;
            }
        }
        // Negative quantity / below zero.
        if sent.first().map(|t| t.as_str()) == Some("-") {
            return None;
        }
    }
    if has_seq(&["below", "zero"]) || flat.iter().any(|t| *t == "negative") {
        return None;
    }

    Some(Wp {
        sents,
        nums,
        names: wp_names(text),
    })
}

#[derive(Debug, Clone, PartialEq)]
enum WpQuestion {
    Money,
    Change,
    PerUnitMoney,
    /// Count/measure question; noun key if named ("how many marbles").
    Count(Option<String>),
    /// "how many boxes/packs/groups" — packs-division target noun.
    Containers(String),
    Total,
    Difference,
    RatePer(String), // per <time>
    EachShare,
    Unknown,
}

fn wp_question(wp: &Wp) -> WpQuestion {
    let q = wp.question();
    let has = |words: &[&str]| q.iter().any(|t| words.contains(&t.as_str()));
    let seq = |a: &str, b: &str| q.windows(2).any(|w| w[0] == a && w[1] == b);
    if has(&["change"]) && (seq("how", "much") || has(&["receive", "receives", "get", "gets", "back"])) {
        return WpQuestion::Change;
    }
    if seq("per", "hour") || seq("per", "day") || seq("per", "minute")
        || seq("per", "second") || seq("per", "week") || seq("per", "month")
        || seq("per", "year")
    {
        let pos = q.iter().position(|t| t == "per").unwrap();
        return WpQuestion::RatePer(wp_singular(&q[pos + 1]));
    }
    if (seq("how", "many") && has(&["more", "fewer", "less"]) && has(&["than"]))
        || has(&["difference"])
    {
        return WpQuestion::Difference;
    }
    if has(&["each"]) && (seq("how", "many") || seq("how", "much"))
        && has(&["get", "gets", "receive", "receives", "have", "has"])
        && !has(&["cost", "costs", "pay", "price"])
    {
        return WpQuestion::EachShare;
    }
    if (has(&["each"]) || has(&["per"]) || seq("one", "cost") || has(&["unit"]))
        && has(&["cost", "costs", "price", "pay", "much"])
    {
        return WpQuestion::PerUnitMoney;
    }
    if seq("how", "much")
        && has(&[
            "cost", "costs", "pay", "pays", "paid", "spend", "spends", "spent",
            "price", "money", "change", "charge", "total",
        ])
    {
        return WpQuestion::Money;
    }
    if has(&["cost", "price"]) && has(&["total", "final", "altogether"]) {
        return WpQuestion::Money;
    }
    if seq("how", "many") {
        // Noun after "how many" (skipping full/more/total).
        let pos = q.iter().position(|t| t == "many").unwrap();
        let mut i = pos + 1;
        while i < q.len() && matches!(q[i].as_str(), "full" | "more" | "total") {
            i += 1;
        }
        if i < q.len()
            && q[i].chars().all(|c| c.is_alphabetic())
            && !WP_NOT_NOUN.contains(&q[i].as_str())
            && !matches!(q[i].as_str(), "does" | "do" | "did" | "are" | "is" | "were" | "was")
        {
            let noun = wp_singular(&q[i]);
            if noun == "dollar" || noun == "cent" {
                return WpQuestion::Money;
            }
            if matches!(
                noun.as_str(),
                "box" | "pack" | "bag" | "group" | "crate" | "carton" | "basket"
                    | "shelf" | "row" | "bus" | "van" | "table" | "team" | "class"
            ) && has(&["need", "needed", "needs", "full", "make", "makes", "fill", "fills", "required", "require"])
            {
                return WpQuestion::Containers(noun);
            }
            return WpQuestion::Count(Some(noun));
        }
        if has(&["altogether", "total", "together", "all"]) {
            return WpQuestion::Total;
        }
        return WpQuestion::Count(None);
    }
    if seq("how", "much") {
        // "how much water/distance/..." or bare how much (money-leaning only
        // when the story is money; matchers check unit compatibility).
        let pos = q.iter().position(|t| t == "much").unwrap();
        if let Some(w) = q.get(pos + 1) {
            if w.chars().all(|c| c.is_alphabetic()) && !WP_NOT_NOUN.contains(&w.as_str()) {
                return WpQuestion::Count(Some(wp_singular(w)));
            }
        }
        return WpQuestion::Money;
    }
    if has(&["total", "altogether", "together", "combined", "sum", "product", "double", "twice"]) {
        return WpQuestion::Total;
    }
    if seq("how", "long") || seq("how", "tall") || seq("how", "far")
        || seq("how", "old") || seq("how", "wide") || seq("how", "heavy")
    {
        return WpQuestion::Count(None);
    }
    if has(&["final", "left", "remain", "remains", "remaining"]) {
        return WpQuestion::Count(None);
    }
    WpQuestion::Unknown
}

/// Does a solution unit satisfy the question shape?
fn wp_unit_answers(unit: &WpUnit, q: &WpQuestion) -> bool {
    match q {
        WpQuestion::Money | WpQuestion::Change | WpQuestion::PerUnitMoney => {
            *unit == WpUnit::Money
        }
        WpQuestion::Count(Some(noun)) => unit.key() == noun || *unit == WpUnit::Generic,
        WpQuestion::Count(None) | WpQuestion::EachShare | WpQuestion::Difference => {
            *unit != WpUnit::Money || matches!(q, WpQuestion::Difference)
        }
        WpQuestion::Containers(noun) => unit.key() == noun,
        WpQuestion::Total => true,
        WpQuestion::RatePer(_) => *unit != WpUnit::Generic,
        WpQuestion::Unknown => false,
    }
}

fn wp_is_int(v: f64) -> bool {
    (v - v.round()).abs() < 1e-9
}

/// Final sanity gate shared by every template.
fn wp_sane(sol: &WpSol, q: &WpQuestion) -> bool {
    let v = sol.value;
    if !v.is_finite() || v < 0.0 || v > 1e12 {
        return false;
    }
    if sol.unit.is_discrete() && !wp_is_int(v) {
        return false;
    }
    if sol.unit == WpUnit::Money && sol.rounded_cents {
        if (v * 100.0 - (v * 100.0).round()).abs() > 1e-6 {
            return false;
        }
    }
    wp_unit_answers(&sol.unit, q)
}

// ---- purchase item scan (shared by purchase / change / ledger) ----

#[derive(Debug, Clone)]
struct WpItem {
    total: f64,
    expr: String,
}

const WP_BUY_VERBS: &[&str] = &[
    "buy", "buys", "bought", "purchase", "purchases", "purchased", "order",
    "orders", "ordered", "spend", "spends", "spent", "pay", "pays", "paid",
];

/// Scan story sentences `sents` for purchase items. `exclude` holds numeral
/// indices already claimed (e.g. the payment in a change problem).
/// Returns items plus every numeral index they consumed, or `None` when a
/// money numeral looks like a price but its shape is ambiguous
/// ("3 notebooks cost $12" — each or total?).
fn wp_purchase_items(
    wp: &Wp,
    sents: &[usize],
    exclude: &[usize],
) -> Option<(Vec<WpItem>, Vec<usize>)> {
    let mut items: Vec<WpItem> = Vec::new();
    let mut consumed: Vec<usize> = Vec::new();
    let claimed = |consumed: &[usize], idx: usize| {
        consumed.contains(&idx) || exclude.contains(&idx)
    };
    for &si in sents {
        let sent = &wp.sents[si];
        let buy_ctx = wp.has_word(si, WP_BUY_VERBS)
            || wp.has_word(si, &["cost", "costs", "price", "priced", "each", "per"]);
        for &mi in &wp.sent_nums(si) {
            let m = &wp.nums[mi];
            if !m.money || m.percent || claimed(&consumed, mi) {
                continue;
            }
            if m.value <= 0.0 || (m.value * 100.0 - (m.value * 100.0).round()).abs() > 1e-6 {
                return None;
            }
            let after: Vec<&str> = sent
                .iter()
                .skip(m.tok + 1)
                .take(3)
                .map(|s| s.as_str())
                .collect();
            let before: Vec<&str> = sent
                .iter()
                .take(m.tok)
                .rev()
                .take(4)
                .map(|s| s.as_str())
                .collect();
            let each_price = after.contains(&"each")
                || after.first() == Some(&"per")
                || before.contains(&"each");
            // Count numeral earlier in this sentence (or, for an
            // "each costs $X" sentence, in the immediately preceding one).
            let mut count_idx: Option<usize> = None;
            for &ci in &wp.sent_nums(si) {
                let c = &wp.nums[ci];
                if ci != mi
                    && !c.money
                    && !c.percent
                    && c.tok < m.tok
                    && c.noun.is_some()
                    && wp_is_int(c.value)
                    && c.value > 0.0
                    && !claimed(&consumed, ci)
                {
                    count_idx = Some(ci);
                }
            }
            if count_idx.is_none() && each_price && si > 0 {
                for &ci in &wp.sent_nums(si - 1) {
                    let c = &wp.nums[ci];
                    if !c.money
                        && !c.percent
                        && c.noun.is_some()
                        && wp_is_int(c.value)
                        && c.value > 0.0
                        && !claimed(&consumed, ci)
                    {
                        count_idx = Some(ci);
                    }
                }
            }
            if each_price {
                // "$X each" needs an explicit count; "a book at $5 each"
                // with no count is not a purchase total.
                let ci = count_idx?;
                let c = &wp.nums[ci];
                items.push(WpItem {
                    total: c.value * m.value,
                    expr: format!("{} × {}", fmt_num(c.value), fmt_num(m.value)),
                });
                consumed.push(ci);
                consumed.push(mi);
            } else if before
                .iter()
                .any(|w| matches!(*w, "for" | "at" | "costs" | "cost" | "price" | "is" | "was"))
                && buy_ctx
            {
                // Fixed price: total for the item(s). A count in the same
                // sentence is consumed as the quantity bought for that
                // total ("3 notebooks for $12"), never multiplied.
                if before.contains(&"costs") || before.contains(&"cost") {
                    if count_idx.is_some()
                        && !after.contains(&"total")
                        && !sent.iter().any(|t| t == "altogether" || t == "total")
                    {
                        return None; // each-or-total ambiguity
                    }
                }
                if let Some(ci) = count_idx {
                    consumed.push(ci);
                }
                items.push(WpItem {
                    total: m.value,
                    expr: fmt_num(m.value),
                });
                consumed.push(mi);
            } else {
                return None; // unexplained money numeral
            }
        }
    }
    if items.is_empty() {
        return None;
    }
    Some((items, consumed))
}

/// Optional single percent adjustment (discount / tax / tip) over a base.
fn wp_percent_adjust(
    wp: &Wp,
    base: f64,
    base_expr: &str,
    consumed: &mut Vec<usize>,
) -> Option<(f64, String, bool)> {
    let pcts: Vec<usize> = wp
        .story_nums()
        .filter(|(i, n)| n.percent && !consumed.contains(i))
        .map(|(i, _)| i)
        .collect();
    if pcts.is_empty() {
        return Some((base, base_expr.to_string(), false));
    }
    if pcts.len() > 1 {
        return None;
    }
    let pi = pcts[0];
    let p = wp.nums[pi].value;
    let si = wp.nums[pi].sent;
    let discount = wp.has_word(si, &["discount", "discounted", "off", "sale", "reduced", "reduction"]);
    let surcharge = wp.has_word(si, &["tax", "tip", "surcharge", "fee"]);
    if discount == surcharge {
        return None;
    }
    if discount && !(0.0..=100.0).contains(&p) {
        return None;
    }
    if surcharge && !(0.0..=100.0).contains(&p) {
        return None;
    }
    consumed.push(pi);
    let factor = if discount { 1.0 - p / 100.0 } else { 1.0 + p / 100.0 };
    let raw = base * factor;
    let rounded = (raw * 100.0).round() / 100.0;
    Some((
        rounded,
        format!(
            "({}) × {}",
            base_expr,
            fmt_num(factor)
        ),
        (raw - rounded).abs() > 1e-9,
    ))
}

fn wp_all_consumed(wp: &Wp, consumed: &[usize]) -> bool {
    wp.nums
        .iter()
        .enumerate()
        .all(|(i, _)| consumed.contains(&i))
}

fn wp_purchase(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    if *q != WpQuestion::Money && *q != WpQuestion::Total {
        return Vec::new();
    }
    let sents: Vec<usize> = (0..wp.qsent()).collect();
    let Some((items, mut consumed)) = wp_purchase_items(wp, &sents, &[]) else {
        return Vec::new();
    };
    let total: f64 = items.iter().map(|i| i.total).sum();
    let expr = items
        .iter()
        .map(|i| {
            if i.expr.contains('×') {
                format!("({})", i.expr)
            } else {
                i.expr.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" + ");
    let Some((value, expr, rounded)) = wp_percent_adjust(wp, total, &expr, &mut consumed)
    else {
        return Vec::new();
    };
    if !wp_all_consumed(wp, &consumed) {
        return Vec::new();
    }
    vec![WpSol {
        value,
        expr,
        unit: WpUnit::Money,
        kind: "purchase",
        rounded_cents: rounded,
    }]
}

fn wp_change(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    if *q != WpQuestion::Change && *q != WpQuestion::Money {
        return Vec::new();
    }
    let mut out = Vec::new();
    // Payment candidates: money numeral in a pay-with / bill / has-$ context.
    for (pi, p) in wp.story_nums() {
        if !p.money || p.percent {
            continue;
        }
        let si = p.sent;
        let sent = &wp.sents[si];
        let before: Vec<&str> = sent.iter().take(p.tok).map(|s| s.as_str()).collect();
        let after: Vec<&str> = sent.iter().skip(p.tok + 1).take(2).map(|s| s.as_str()).collect();
        let pay_ctx = before.windows(2).any(|w| w == ["pays", "with"] || w == ["pay", "with"] || w == ["paid", "with"])
            || before.iter().any(|w| matches!(*w, "hands" | "handed" | "gives" | "gave"))
                && sent.iter().any(|t| t == "cashier" || t == "clerk" || t == "seller")
            || after.contains(&"bill")
            || (before.iter().any(|w| matches!(*w, "has" | "have" | "had" | "starts" | "with"))
                && wp.sents[..wp.qsent()]
                    .iter()
                    .any(|s| s.iter().any(|t| WP_BUY_VERBS.contains(&t.as_str()))));
        if !pay_ctx {
            continue;
        }
        let sents: Vec<usize> = (0..wp.qsent()).collect();
        let Some((items, mut consumed)) = wp_purchase_items(wp, &sents, &[pi]) else {
            continue;
        };
        let cost: f64 = items.iter().map(|i| i.total).sum();
        let cost_expr = items
            .iter()
            .map(|i| {
                if i.expr.contains('×') {
                    format!("({})", i.expr)
                } else {
                    i.expr.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" + ");
        let Some((cost, cost_expr, rounded)) =
            wp_percent_adjust(wp, cost, &cost_expr, &mut consumed)
        else {
            continue;
        };
        consumed.push(pi);
        if !wp_all_consumed(wp, &consumed) || cost > p.value + 1e-9 {
            continue;
        }
        out.push(WpSol {
            value: p.value - cost,
            expr: format!("{} − ({})", fmt_num(p.value), cost_expr),
            unit: WpUnit::Money,
            kind: "change",
            rounded_cents: rounded,
        });
    }
    out
}

fn wp_unit_price(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    let story: Vec<usize> = wp.story_nums().map(|(i, _)| i).collect();
    let qnums = wp.question_nums();
    let mut out = Vec::new();
    // Story: count + total price; question: per-unit, cost of M, or
    // how many for $Y.
    if story.len() == 2 {
        let (a, b) = (&wp.nums[story[0]], &wp.nums[story[1]]);
        let (count, price) = if !a.money && b.money {
            (a, b)
        } else if a.money && !b.money {
            (b, a)
        } else {
            return out;
        };
        if count.percent || price.percent || count.value <= 0.0 || !wp_is_int(count.value) {
            return out;
        }
        // People as the count is a split, not a unit price ("Sara and
        // 2 friends share an $18 pizza" has an implicit third person).
        if matches!(
            count.noun.as_deref(),
            Some(
                "friend" | "person" | "people" | "student" | "child" | "kid"
                    | "man" | "woman" | "boy" | "girl" | "teacher" | "worker"
            )
        ) {
            return out;
        }
        let story_ctx = wp.sents[..wp.qsent()].iter().any(|sent| {
            sent.iter().any(|t| {
                matches!(t.as_str(), "cost" | "costs" | "for" | "each" | "per" | "total" | "price")
            })
        });
        if !story_ctx {
            return out;
        }
        let noun = count.noun.clone().unwrap_or_default();
        let unit_price = price.value / count.value;
        match q {
            WpQuestion::PerUnitMoney if qnums.is_empty() => out.push(WpSol {
                value: unit_price,
                expr: format!("{} / {}", fmt_num(price.value), fmt_num(count.value)),
                unit: WpUnit::Money,
                kind: "unit price",
                rounded_cents: false,
            }),
            WpQuestion::Money if qnums.len() == 1 && !wp.nums[qnums[0]].money => {
                let m = wp.nums[qnums[0]].value;
                if wp_is_int(m) && m > 0.0 {
                    out.push(WpSol {
                        value: unit_price * m,
                        expr: format!(
                            "({} / {}) × {}",
                            fmt_num(price.value),
                            fmt_num(count.value),
                            fmt_num(m)
                        ),
                        unit: WpUnit::Money,
                        kind: "unit price × quantity",
                        rounded_cents: false,
                    });
                }
            }
            WpQuestion::Count(Some(n)) if *n == noun && qnums.len() == 1 && wp.nums[qnums[0]].money => {
                let budget = wp.nums[qnums[0]].value;
                if unit_price > 0.0 {
                    let v = budget / unit_price;
                    if wp_is_int(v) {
                        out.push(WpSol {
                            value: v,
                            expr: format!(
                                "{} / ({} / {})",
                                fmt_num(budget),
                                fmt_num(price.value),
                                fmt_num(count.value)
                            ),
                            unit: wp_unit_for(&noun, count.noun_display.as_deref().unwrap_or(&noun)),
                            kind: "quantity for budget",
                            rounded_cents: false,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    // Story: each-price only; question: cost of M items.
    if story.len() == 1 && wp.nums[story[0]].money && qnums.len() == 1 {
        let price = &wp.nums[story[0]];
        let si = price.sent;
        let m = &wp.nums[qnums[0]];
        if wp.has_word(si, &["each", "per"]) && !m.money && wp_is_int(m.value) && m.value > 0.0 {
            out.push(WpSol {
                value: price.value * m.value,
                expr: format!("{} × {}", fmt_num(m.value), fmt_num(price.value)),
                unit: WpUnit::Money,
                kind: "each price × quantity",
                rounded_cents: false,
            });
        }
    }
    out
}

/// Packs division semantics from the question wording.
fn wp_pack_divide(total: f64, per: f64, question: &[String]) -> Option<f64> {
    if per <= 0.0 || total < 0.0 {
        return None;
    }
    let exact = total / per;
    if question.iter().any(|t| t == "full") {
        return Some(exact.floor());
    }
    if question
        .iter()
        .any(|t| matches!(t.as_str(), "need" | "needed" | "needs" | "required" | "require"))
    {
        return Some(exact.ceil());
    }
    if wp_is_int(exact) {
        Some(exact)
    } else {
        None // full boxes vs boxes needed is ambiguous
    }
}

fn wp_packs(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    let story: Vec<usize> = wp.story_nums().map(|(i, _)| i).collect();
    if story.len() != 2 || !wp.question_nums().is_empty() {
        return Vec::new();
    }
    let (a, b) = (&wp.nums[story[0]], &wp.nums[story[1]]);
    if a.money || b.money || a.percent || b.percent {
        return Vec::new();
    }
    // Identify (total, per-container, container noun): the per-container
    // numeral is the one in a "each <container> holds M" / "boxes of M" /
    // "groups of M" / "M per box" context.
    let mut found: Option<(&WpNum, &WpNum, String)> = None;
    for (total, per) in [(a, b), (b, a)] {
        let sent = &wp.sents[per.sent];
        let before: Vec<&str> = sent.iter().take(per.tok).map(|s| s.as_str()).collect();
        let container = before.iter().rev().find(|w| {
            matches!(
                wp_singular(w).as_str(),
                "box" | "pack" | "bag" | "group" | "crate" | "carton" | "basket"
                    | "shelf" | "row" | "bus" | "van" | "table" | "team"
            )
        });
        let ctx = container.is_some()
            && (before.iter().any(|w| matches!(*w, "each" | "holds" | "hold" | "contains" | "contain" | "of" | "into" | "per"))
                || sent.iter().skip(per.tok + 1).take(2).any(|t| t == "per" || t == "each"));
        if ctx {
            if let Some(c) = container {
                found = Some((total, per, wp_singular(c)));
            }
        }
    }
    let Some((total, per, container)) = found else {
        return Vec::new();
    };
    if total.noun.as_deref() == Some(container.as_str()) {
        return Vec::new();
    }
    match q {
        WpQuestion::Containers(n) | WpQuestion::Count(Some(n)) if *n == container => {}
        _ => return Vec::new(),
    }
    let Some(value) = wp_pack_divide(total.value, per.value, wp.question()) else {
        return Vec::new();
    };
    vec![WpSol {
        value,
        expr: format!("{} / {}", fmt_num(total.value), fmt_num(per.value)),
        unit: WpUnit::Count(container.clone(), format!("{}s", container)),
        kind: "packs",
        rounded_cents: false,
    }]
}

fn wp_split(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    let story: Vec<usize> = wp.story_nums().map(|(i, _)| i).collect();
    if story.len() != 2 || !wp.question_nums().is_empty() {
        return Vec::new();
    }
    let (a, b) = (&wp.nums[story[0]], &wp.nums[story[1]]);
    if a.percent || b.percent || b.money {
        return Vec::new();
    }
    let all_text: Vec<&str> = wp.sents[..wp.qsent()]
        .iter()
        .flat_map(|s| s.iter().map(|t| t.as_str()))
        .collect();
    if !all_text
        .iter()
        .any(|t| matches!(*t, "equally" | "among" | "between" | "shared" | "share" | "split" | "divided" | "divide"))
    {
        return Vec::new();
    }
    // The divisor must be introduced by among/between/into/by: "Sara and
    // 2 friends share the cost" has an implicit third person.
    let divisor_ctx = wp.sents[b.sent]
        .iter()
        .take(b.tok)
        .rev()
        .take(2)
        .any(|t| matches!(t.as_str(), "among" | "between" | "into" | "by"));
    if !divisor_ctx {
        return Vec::new();
    }
    if b.value <= 0.0 || !wp_is_int(b.value) {
        return Vec::new();
    }
    let unit = if a.money {
        WpUnit::Money
    } else {
        match (&a.noun, &a.noun_display) {
            (Some(n), Some(d)) => wp_unit_for(n, d),
            _ => WpUnit::Generic,
        }
    };
    match q {
        WpQuestion::EachShare | WpQuestion::Count(_) | WpQuestion::Money => {}
        _ => return Vec::new(),
    }
    vec![WpSol {
        value: a.value / b.value,
        expr: format!("{} / {}", fmt_num(a.value), fmt_num(b.value)),
        unit,
        kind: "split equally",
        rounded_cents: false,
    }]
}

fn wp_percent_single(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    let story: Vec<usize> = wp.story_nums().map(|(i, _)| i).collect();
    if story.len() != 2 || !wp.question_nums().is_empty() {
        return Vec::new();
    }
    let (a, b) = (&wp.nums[story[0]], &wp.nums[story[1]]);
    let (base, pct) = if b.percent && !a.percent {
        (a, b)
    } else if a.percent && !b.percent {
        (b, a)
    } else {
        return Vec::new();
    };
    let p = pct.value;
    let story_words: Vec<&str> = wp.sents[..wp.qsent()]
        .iter()
        .flat_map(|s| s.iter().map(|t| t.as_str()))
        .collect();
    let has = |words: &[&str]| story_words.iter().any(|t| words.contains(t));
    // Percent of a quantity: "P% of N unit are ..." / "P% of N".
    if has(&["of"]) && pct.tok < base.tok && pct.sent == base.sent {
        if !(0.0..=1000.0).contains(&p) {
            return Vec::new();
        }
        let unit = if base.money {
            WpUnit::Money
        } else {
            match (&base.noun, &base.noun_display) {
                (Some(n), Some(d)) => wp_unit_for(n, d),
                _ => WpUnit::Generic,
            }
        };
        return vec![WpSol {
            value: base.value * p / 100.0,
            expr: format!("{}% × {}", fmt_num(p), fmt_num(base.value)),
            unit,
            kind: "percent of",
            rounded_cents: false,
        }];
    }
    if !base.money {
        return Vec::new();
    }
    let discount = has(&["discount", "discounted", "off", "sale", "reduced", "reduction"]);
    let surcharge = has(&["tax", "tip", "surcharge", "fee"]);
    if discount == surcharge || !(0.0..=100.0).contains(&p) {
        return Vec::new();
    }
    if *q != WpQuestion::Money && *q != WpQuestion::Total {
        return Vec::new();
    }
    let factor = if discount { 1.0 - p / 100.0 } else { 1.0 + p / 100.0 };
    let raw = base.value * factor;
    let value = (raw * 100.0).round() / 100.0;
    vec![WpSol {
        value,
        expr: format!("{} × {}", fmt_num(base.value), fmt_num(factor)),
        unit: WpUnit::Money,
        kind: if discount { "discount" } else { "tax/tip" },
        rounded_cents: (raw - value).abs() > 1e-9,
    }]
}

fn wp_sum_diff_product(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    let mut out = Vec::new();
    let story: Vec<usize> = wp.story_nums().map(|(i, _)| i).collect();
    let qnums = wp.question_nums();
    let all_words: Vec<&str> = wp
        .sents
        .iter()
        .flat_map(|s| s.iter().map(|t| t.as_str()))
        .collect();
    let has = |w: &str| all_words.iter().any(|t| *t == w);

    // Precision guards: a chain template consumes only the numerals.
    // An unconsumed multiplier ("which tripled", "doubled", "half of
    // them") or a set-builder question ("sum of all possible values
    // such that ...") changes the meaning, so chains abstain and any
    // ledger template that does model the event decides alone.
    if all_words.iter().any(|t| {
        matches!(
            *t,
            "tripled" | "triples" | "triple" | "quadrupled" | "quadruples"
                | "doubled" | "doubles" | "halved" | "halves"
        )
    }) || (wp.qsent() > 0
        && wp.sents[..wp.qsent()]
            .iter()
            .flat_map(|sent| sent.iter())
            .any(|t| matches!(t.as_str(), "half" | "twice" | "double")))
    {
        return out;
    }
    {
        let qwords: Vec<&str> = wp.question().iter().map(|t| t.as_str()).collect();
        let set_builder = qwords.windows(2).any(|w| {
            matches!(
                w,
                ["such", "that"] | ["for", "which"] | ["possible", "values"]
                    | ["possible", "value"] | ["all", "values"] | ["all", "numbers"]
                    | ["all", "integers"] | ["integer", "values"]
            )
        }) || (qwords.contains(&"all")
            && qwords.iter().any(|t| {
                matches!(*t, "values" | "value" | "numbers" | "integers" | "possible")
            }));
        if set_builder {
            return out;
        }
    }

    // Question-only chains: "What is the sum/product/difference of ...?",
    // "What is double/twice/half of N?" (no story sentence).
    if wp.qsent() == 0 {
        if qnums.len() == 1 && (has("double") || has("twice")) {
            let v = wp.nums[qnums[0]].value;
            out.push(WpSol {
                value: 2.0 * v,
                expr: format!("2 × {}", fmt_num(v)),
                unit: WpUnit::Generic,
                kind: "double/twice",
                rounded_cents: false,
            });
        }
        // Question-only chains must be a bare list ask: any other
        // content word (coordinates, graph, values, ...) means the
        // numerals are not a plain operand list.
        let bare_list_ask = wp.question().iter().all(|t| {
            matches!(
                t.as_str(),
                "what" | "is" | "the" | "sum" | "product" | "difference" | "of"
                    | "between" | "and" | "total" | "+" | "-" | "*" | "/" | "("
                    | ")" | "$" | "%"
            ) || wp_is_number_token(t).is_some()
        });
        if bare_list_ask && qnums.len() >= 2 && (has("sum") || has("product") || has("difference")) {
            let vals: Vec<f64> = qnums.iter().map(|&i| wp.nums[i].value).collect();
            if qnums.iter().any(|&i| wp.nums[i].percent) {
                return out;
            }
            let (value, expr, kind) = if has("sum") {
                (
                    vals.iter().sum(),
                    vals.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(" + "),
                    "sum chain",
                )
            } else if has("product") {
                (
                    vals.iter().product(),
                    vals.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(" × "),
                    "product chain",
                )
            } else if vals.len() == 2 {
                (
                    (vals[0] - vals[1]).abs(),
                    format!("|{} − {}|", fmt_num(vals[0]), fmt_num(vals[1])),
                    "difference",
                )
            } else {
                return out;
            };
            out.push(WpSol {
                value,
                expr,
                unit: WpUnit::Generic,
                kind,
                rounded_cents: false,
            });
        }
        return out;
    }

    if !qnums.is_empty() || story.len() < 2 {
        return out;
    }
    if story.iter().any(|&i| wp.nums[i].percent) {
        return out;
    }
    let all_money = story.iter().all(|&i| wp.nums[i].money);
    let any_money = story.iter().any(|&i| wp.nums[i].money);
    if any_money && !all_money {
        return out; // unit mixing
    }
    let vals: Vec<f64> = story.iter().map(|&i| wp.nums[i].value).collect();
    // Measure nouns must agree; count nouns may differ for a generic total.
    let measure_keys: Vec<&str> = story
        .iter()
        .filter_map(|&i| wp.nums[i].noun.as_deref())
        .filter(|n| WP_MEASURE.contains(n))
        .collect();
    if measure_keys.windows(2).any(|w| w[0] != w[1]) {
        return out;
    }
    let unit = if all_money {
        WpUnit::Money
    } else if measure_keys.len() == story.len() {
        let n = &wp.nums[story[0]];
        wp_unit_for(n.noun.as_deref().unwrap(), n.noun_display.as_deref().unwrap())
    } else {
        // Same count noun everywhere keeps that noun; mixed nouns are a
        // generic total ("5 apples and 3 oranges — how many fruits").
        let nouns: Vec<Option<&str>> =
            story.iter().map(|&i| wp.nums[i].noun.as_deref()).collect();
        if nouns.iter().all(|n| *n == nouns[0]) {
            match (&wp.nums[story[0]].noun, &wp.nums[story[0]].noun_display) {
                (Some(n), Some(d)) => wp_unit_for(n, d),
                _ => WpUnit::Generic,
            }
        } else {
            WpUnit::Generic
        }
    };

    if has("sum") || has("total") && matches!(q, WpQuestion::Total | WpQuestion::Money) {
        // "sum of A, B and C" in the story.
        if wp.sents[..wp.qsent()]
            .iter()
            .any(|s| s.iter().any(|t| t == "sum" || t == "total"))
        {
            out.push(WpSol {
                value: vals.iter().sum(),
                expr: vals.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(" + "),
                unit: unit.clone(),
                kind: "sum chain",
                rounded_cents: false,
            });
        }
    }
    if has("product")
        && wp.sents[..wp.qsent()]
            .iter()
            .any(|s| s.iter().any(|t| t == "product"))
    {
        out.push(WpSol {
            value: vals.iter().product(),
            expr: vals.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(" × "),
            unit: unit.clone(),
            kind: "product chain",
            rounded_cents: false,
        });
    }
    if has("difference") && vals.len() == 2 {
        out.push(WpSol {
            value: (vals[0] - vals[1]).abs(),
            expr: format!("|{} − {}|", fmt_num(vals[0]), fmt_num(vals[1])),
            unit: unit.clone(),
            kind: "difference",
            rounded_cents: false,
        });
    }
    // Difference of two possessed parts in one list sentence:
    // "had 22 bottles of regular soda and 61 bottles of diet soda.
    // How many more bottles of diet soda than regular soda?" The
    // parts share a noun; this is a subtraction, never a product of
    // container counts.
    if matches!(q, WpQuestion::Difference)
        && story.len() == 2
        && wp.nums[story[0]].sent == wp.nums[story[1]].sent
        && !wp.sents[..wp.qsent()]
            .iter()
            .any(|sent| sent.iter().any(|t| t == "than"))
        && (all_money
            || (wp.nums[story[0]].noun.is_some()
                && wp.nums[story[0]].noun == wp.nums[story[1]].noun))
        && wp.sents[..wp.qsent()].iter().all(|sent| {
            sent.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "has" | "have" | "had" | "are" | "is" | "contains" | "contain"
                        | "owns"
                )
            })
        })
    {
        out.push(WpSol {
            value: (vals[0] - vals[1]).abs(),
            expr: format!("|{} − {}|", fmt_num(vals[0]), fmt_num(vals[1])),
            unit: unit.clone(),
            kind: "difference of parts",
            rounded_cents: false,
        });
    }
    // List possession / repeated initials with a total question:
    // "has 5 apples, 3 oranges and 2 pears. How many fruits in all?"
    // "Sara has 5 apples. Sara has 3 oranges. How many in all?"
    if matches!(q, WpQuestion::Total | WpQuestion::Count(_) | WpQuestion::Money)
        && (all_money || !any_money)
        && story
            .iter()
            .all(|&i| wp.nums[i].noun.is_some() || wp.nums[i].money)
        && wp.sents[..wp.qsent()].iter().all(|s| {
            s.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "has" | "have" | "are" | "is" | "contains" | "contain" | "owns"
                )
            })
        })
        && !wp.has_word(0, &["more", "fewer", "less"])
    {
        // A relational second sentence ("B has 3 more than A") is not a list.
        let relational = wp.sents[..wp.qsent()].iter().any(|s| {
            s.iter().any(|t| t == "than")
        });
        // Container + contents ("4 bags, 6 marbles") is a product, not a
        // sum of parts; and a question naming one part's noun ("how many
        // marbles" among marbles+stickers) is not asking for the total.
        let part_nouns: Vec<&str> = story
            .iter()
            .filter_map(|&i| wp.nums[i].noun.as_deref())
            .collect();
        let has_container_part = part_nouns.iter().any(|n| {
            matches!(
                *n,
                "box" | "pack" | "bag" | "group" | "crate" | "carton" | "basket"
                    | "tray" | "shelf" | "row" | "class" | "team"
            )
        });
        let question_noun_ok = match q {
            WpQuestion::Count(Some(n)) => {
                !part_nouns.contains(&n.as_str())
                    || part_nouns.iter().all(|p| *p == n.as_str())
            }
            _ => true,
        };
        // Parts must be one list sentence or repeated initials for the
        // same named subject; two unrelated quantity sentences ("28
        // students. 7 students are absent.") are not additive parts.
        let one_sentence = story
            .iter()
            .all(|&i| wp.nums[i].sent == wp.nums[story[0]].sent);
        let same_subject = wp.names.len() == 1
            && wp.sents[..wp.qsent()]
                .iter()
                .all(|sent| sent.iter().any(|t| *t == wp.names[0]));
        if !relational
            && !has_container_part
            && question_noun_ok
            && (one_sentence || same_subject)
        {
            out.push(WpSol {
                value: vals.iter().sum(),
                expr: vals.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(" + "),
                unit,
                kind: "sum of parts",
                rounded_cents: false,
            });
        }
    }
    out
}

fn wp_rate_division(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    let story: Vec<usize> = wp.story_nums().map(|(i, _)| i).collect();
    if story.len() != 2 || !wp.question_nums().is_empty() {
        return Vec::new();
    }
    let (a, b) = (&wp.nums[story[0]], &wp.nums[story[1]]);
    if a.percent || b.percent {
        return Vec::new();
    }
    let (amount, time) = if b.noun.as_deref().map(|n| WP_TIME.contains(&n)) == Some(true) {
        (a, b)
    } else if a.noun.as_deref().map(|n| WP_TIME.contains(&n)) == Some(true) {
        (b, a)
    } else {
        return Vec::new();
    };
    match q {
        WpQuestion::RatePer(t) if Some(t.as_str()) == time.noun.as_deref() => {}
        WpQuestion::PerUnitMoney => {}
        _ => return Vec::new(),
    }
    if time.value <= 0.0 {
        return Vec::new();
    }
    vec![WpSol {
        value: amount.value / time.value,
        expr: format!("{} / {}", fmt_num(amount.value), fmt_num(time.value)),
        unit: wp_num_unit(amount),
        kind: "rate division",
        rounded_cents: false,
    }]
}

// ---- entity-ledger engine (ledger chains, relational, compositions) ----

#[derive(Debug, Clone)]
struct WpEnt {
    value: f64,
    unit: WpUnit,
    expr: String,
    known: bool,
    /// Money total spent (vs. a money balance that can be spent from).
    spent: bool,
    /// A split/packs division already happened (for each/containers Qs).
    divided: bool,
}

struct WpLedger {
    ents: Vec<(String, WpEnt)>,
    focus: Option<String>,
    focus_ambiguous: bool,
}

impl WpLedger {
    fn get(&self, name: &str) -> Option<&WpEnt> {
        self.ents.iter().find(|(n, _)| n == name).map(|(_, e)| e)
    }
    fn get_mut(&mut self, name: &str) -> Option<&mut WpEnt> {
        self.ents.iter_mut().find(|(n, _)| n == name).map(|(_, e)| e)
    }
    fn set(&mut self, name: &str, ent: WpEnt) {
        if let Some(slot) = self.ents.iter_mut().find(|(n, _)| n == name) {
            slot.1 = ent;
        } else {
            self.ents.push((name.to_string(), ent));
        }
    }
}

const WP_GAIN_VERBS: &[&str] = &[
    "receives", "receive", "received", "gets", "get", "got", "finds", "find",
    "found", "earns", "earn", "earned", "collects", "collect", "collected",
    "gains", "gain", "gained", "wins", "win", "won", "adds", "add", "added",
    "picks", "picked", "makes", "made", "bakes", "baked", "grows", "grew",
    "catches", "caught", "saves", "saved", "deposits", "deposited",
    "scores", "scored", "collects",
];
const WP_LOSS_VERBS: &[&str] = &[
    "loses", "lose", "lost", "eats", "eat", "ate", "uses", "use", "used",
    "removes", "remove", "removed", "drops", "drop", "dropped", "spends",
    "spend", "spent", "sells", "sell", "sold", "breaks", "broke", "drinks",
    "drank", "reads", "read", "writes", "wrote", "throws", "threw",
    "discards", "discarded", "withdraws", "withdrew", "cuts", "cut",
];

fn wp_num_unit(n: &WpNum) -> WpUnit {
    if n.money {
        WpUnit::Money
    } else {
        match (&n.noun, &n.noun_display) {
            (Some(k), Some(d)) => wp_unit_for(k, d),
            _ => WpUnit::Generic,
        }
    }
}

/// Subject entity for a sentence: leading name, pronoun -> focus, else the
/// anonymous main entity. `None` = cannot resolve (abstain).
fn wp_subject(
    wp: &Wp,
    led: &WpLedger,
    si: usize,
) -> Option<String> {
    let sent = &wp.sents[si];
    // First name before the first numeral is the subject candidate, unless
    // it is the object of a transfer ("gives Sara 3 ..."), handled by the
    // transfer classifier before this is consulted for the object.
    let first_num_tok = wp
        .sent_nums(si)
        .first()
        .map(|&i| wp.nums[i].tok)
        .unwrap_or(usize::MAX);
    for (ti, t) in sent.iter().enumerate() {
        if ti >= first_num_tok {
            break;
        }
        if wp.names.contains(t) {
            // "gives Sara 3" — Sara is not the subject.
            if ti > 0 && matches!(sent[ti - 1].as_str(), "gives" | "gave" | "hands" | "handed" | "to") {
                continue;
            }
            return Some(t.clone());
        }
        if matches!(t.as_str(), "she" | "he" | "they") && ti <= 2 {
            if led.focus_ambiguous {
                return None;
            }
            return led.focus.clone().or_else(|| Some("_main".to_string()));
        }
    }
    if led.focus_ambiguous {
        // A nameless sentence after a two-party transfer is ambiguous
        // only if it carries a pronoun; bare verb sentences continue the
        // focus entity's story in these templates.
        if sent.iter().any(|t| matches!(t.as_str(), "she" | "he" | "they" | "her" | "him" | "them")) {
            return None;
        }
    }
    Some(led.focus.clone().unwrap_or_else(|| "_main".to_string()))
}

fn wp_apply_delta(
    led: &mut WpLedger,
    subject: &str,
    delta: f64,
    delta_expr: &str,
    unit: &WpUnit,
    sign: f64,
) -> Option<()> {
    let ent = led.get_mut(subject)?;
    if !ent.known || !ent.unit.compatible(unit) {
        return None;
    }
    if ent.unit == WpUnit::Generic && *unit != WpUnit::Generic {
        ent.unit = unit.clone();
    }
    ent.value += sign * delta;
    if ent.value < -1e-9 {
        return None;
    }
    if ent.value < 0.0 {
        ent.value = 0.0;
    }
    ent.expr = if sign >= 0.0 {
        format!("({}) + {}", ent.expr, delta_expr)
    } else {
        format!("({}) − {}", ent.expr, delta_expr)
    };
    Some(())
}

/// Classify + apply one story sentence. Every numeral in the sentence must
/// be consumed by the classification; otherwise `None` (ledger abstains).
fn wp_ledger_sentence(
    wp: &Wp,
    led: &mut WpLedger,
    si: usize,
    q: &WpQuestion,
) -> Option<()> {
    let sent = wp.sents[si].clone();
    let nums = wp.sent_nums(si);
    let has = |words: &[&str]| sent.iter().any(|t| words.contains(&t.as_str()));
    let subject = wp_subject(wp, led, si)?;

    // -- relational definition --
    // "B has N more/fewer unit than A", "B has N * as many unit as A"
    // (words_to_numbers rewrote "times" to "*"), "B has twice/half as
    // many unit as A", "B is N years older/younger than A".
    if has(&["than"]) || (has(&["as"]) && has(&["many", "much"])) {
        let ref_name = sent
            .iter()
            .rev()
            .find(|t| wp.names.contains(t) && **t != subject)
            .cloned();
        if let Some(ref_name) = ref_name {
            let reference = led.get(&ref_name)?.clone();
            if !reference.known {
                return None;
            }
            if led.get(&subject).map(|e| e.known).unwrap_or(false) {
                return None; // redefinition
            }
            let (value, expr) = if has(&["twice", "double"]) && nums.is_empty() {
                (reference.value * 2.0, format!("2 × ({})", reference.expr))
            } else if nums.len() == 1 && (wp.nums[nums[0]].value - 0.5).abs() < 1e-12
                && has(&["as"])
            {
                (reference.value / 2.0, format!("({}) / 2", reference.expr))
            } else if nums.len() == 1 {
                let n = &wp.nums[nums[0]];
                if n.percent {
                    return None;
                }
                let unit_ok = wp_num_unit(n).compatible(&reference.unit)
                    || matches!(
                        sent.iter().find(|t| {
                            matches!(
                                t.as_str(),
                                "older" | "younger" | "taller" | "shorter" | "heavier"
                                    | "lighter" | "longer"
                            )
                        }),
                        Some(_)
                    );
                if !unit_ok {
                    return None;
                }
                if has(&["*"]) || has(&["times"]) {
                    if n.value <= 0.0 {
                        return None;
                    }
                    (
                        reference.value * n.value,
                        format!("{} × ({})", fmt_num(n.value), reference.expr),
                    )
                } else if has(&["more", "older", "taller", "heavier", "longer"]) {
                    (
                        reference.value + n.value,
                        format!("({}) + {}", reference.expr, fmt_num(n.value)),
                    )
                } else if has(&["fewer", "less", "younger", "shorter", "lighter"]) {
                    (
                        reference.value - n.value,
                        format!("({}) − {}", reference.expr, fmt_num(n.value)),
                    )
                } else {
                    return None;
                }
            } else {
                return None;
            };
            if value < 0.0 {
                return None;
            }
            led.set(
                &subject,
                WpEnt {
                    value,
                    unit: reference.unit.clone(),
                    expr,
                    known: true,
                    spent: false,
                    divided: false,
                },
            );
            led.focus = Some(subject);
            led.focus_ambiguous = false;
            return Some(());
        }
    }

    // -- transfer --
    // "A gives B N unit", "A gives N unit to B", "A gives away N unit",
    // "A receives N unit from B".
    if has(&["gives", "gave", "hands", "handed", "receives", "received"])
        && nums.len() == 1
        && !wp.nums[nums[0]].percent
        && !(wp.nums[nums[0]].value < 1.0 && has(&["of"]))
    {
        let n = wp.nums[nums[0]].clone();
        let unit = wp_num_unit(&n);
        let other = sent
            .iter()
            .find(|t| wp.names.contains(t) && **t != subject)
            .cloned();
        let pronoun_object = has(&["him", "her", "them"]);
        if has(&["away"]) {
            wp_apply_delta(led, &subject, n.value, &fmt_num(n.value), &unit, -1.0)?;
            led.focus = Some(subject);
            return Some(());
        }
        if has(&["receives", "received"]) {
            // Subject gains; the source (if named) loses if known.
            if led.get(&subject).map(|e| e.known).unwrap_or(false) {
                wp_apply_delta(led, &subject, n.value, &fmt_num(n.value), &unit, 1.0)?;
            } else if other.is_none() {
                return None;
            } else {
                // First mention as receiver with no initial: unknown base.
                return None;
            }
            if let Some(other) = &other {
                if led.get(other).map(|e| e.known).unwrap_or(false) {
                    wp_apply_delta(led, other, n.value, &fmt_num(n.value), &unit, -1.0)?;
                }
            }
            led.focus = Some(subject);
            led.focus_ambiguous = other.is_some();
            return Some(());
        }
        // gives/hands: subject loses, object gains (if known).
        if other.is_none() && !pronoun_object {
            return None; // gives N unit — to whom? (away handled above)
        }
        let object = other.clone().or_else(|| led.focus.clone().filter(|f| *f != subject));
        if led.get(&subject).map(|e| e.known).unwrap_or(false) {
            wp_apply_delta(led, &subject, n.value, &fmt_num(n.value), &unit, -1.0)?;
        }
        if let Some(object) = &object {
            if led.get(object).map(|e| e.known).unwrap_or(false) {
                wp_apply_delta(led, object, n.value, &fmt_num(n.value), &unit, 1.0)?;
            } else if !led.get(&subject).map(|e| e.known).unwrap_or(false) {
                return None; // neither side known
            } else {
                led.set(
                    object,
                    WpEnt {
                        value: 0.0,
                        unit: unit.clone(),
                        expr: "?".to_string(),
                        known: false,
                        spent: false,
                        divided: false,
                    },
                );
            }
        }
        led.focus = object.or(Some(subject));
        led.focus_ambiguous = true;
        return Some(());
    }

    // -- groups: N containers of/with M unit each (and reversed) --
    if nums.len() == 2
        && nums.iter().all(|&i| !wp.nums[i].money && !wp.nums[i].percent)
        && has(&["each", "of", "with", "containing", "contains", "in"])
    {
        let (a, b) = (&wp.nums[nums[0]], &wp.nums[nums[1]]);
        let container = |n: &WpNum| {
            n.noun.as_deref().map(|k| {
                matches!(
                    k,
                    "box" | "pack" | "bag" | "group" | "crate" | "carton" | "basket"
                        | "shelf" | "row" | "class" | "team" | "bus" | "van" | "table"
                        | "bunch" | "set" | "pair" | "tray" | "plate" | "bucket"
                        | "jar" | "bottle"
                )
            }) == Some(true)
        };
        let (count, per) = if container(a) && !container(b) {
            (a, b)
        } else if container(b) && !container(a) {
            (b, a)
        } else {
            (a, b) // fallthrough check below rejects without container cue
        };
        let has_container = container(count);
        // "N groups of M students" / "M students in each of N groups" /
        // "N bags with M marbles in each bag".
        let shape = has_container
            && !container(per)
            && count.noun != per.noun
            && per.noun.is_some()
            && wp_is_int(count.value)
            && count.value > 0.0
            && (has(&["each"]) || has(&["of"]) || has(&["with"]));
        if shape {
            let unit = wp_num_unit(per);
            let total = count.value * per.value;
            let expr = format!("{} × {}", fmt_num(count.value), fmt_num(per.value));
            let known = led.get(&subject).map(|e| e.known).unwrap_or(false);
            if !known {
                led.set(
                    &subject,
                    WpEnt {
                        value: total,
                        unit,
                        expr,
                        known: true,
                        spent: false,
                        divided: false,
                    },
                );
            } else if has(&["buys", "bought", "gets", "receives", "more", "adds"]) {
                wp_apply_delta(led, &subject, total, &format!("({})", expr), &unit, 1.0)?;
            } else {
                return None;
            }
            led.focus = Some(subject);
            led.focus_ambiguous = false;
            return Some(());
        }
    }

    // -- rate x time (one or more rate clauses in the sentence) --
    {
        let mut rate_total = 0.0;
        let mut rate_exprs: Vec<String> = Vec::new();
        let mut rate_unit: Option<WpUnit> = None;
        let mut used: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < sent.len() {
            // NUM unit per TIME ... NUM TIME  |  $NUM per TIME ... NUM TIME
            let num_at = |tok: usize| {
                nums.iter()
                    .copied()
                    .find(|&idx| wp.nums[idx].tok == tok)
            };
            if let Some(ri) = num_at(i) {
                let r = wp.nums[ri].clone();
                let after = |k: usize| sent.get(r.tok + k).map(|s| s.as_str()).unwrap_or("");
                let (per_pos, time_word) = if r.money {
                    if matches!(after(1), "per" | "each" | "a") {
                        (r.tok + 1, after(2).to_string())
                    } else {
                        (usize::MAX, String::new())
                    }
                } else if after(2) == "per" || after(2) == "a" || after(2) == "each" {
                    (r.tok + 2, after(3).to_string())
                } else {
                    (usize::MAX, String::new())
                };
                if per_pos != usize::MAX && WP_TIME.contains(&wp_singular(&time_word).as_str()) {
                    // Duration numeral later in the sentence with the same
                    // time unit.
                    let dur = nums.iter().copied().find(|&di| {
                        di != ri
                            && !used.contains(&di)
                            && wp.nums[di].tok > per_pos
                            && wp.nums[di].noun.as_deref()
                                == Some(wp_singular(&time_word).as_str())
                    });
                    if let Some(di) = dur {
                        let d = wp.nums[di].clone();
                        let unit = wp_num_unit(&r);
                        if let Some(u) = &rate_unit {
                            if !u.compatible(&unit) {
                                return None;
                            }
                        } else {
                            rate_unit = Some(unit);
                        }
                        rate_total += r.value * d.value;
                        rate_exprs.push(format!(
                            "{} × {}",
                            fmt_num(r.value),
                            fmt_num(d.value)
                        ));
                        used.push(ri);
                        used.push(di);
                        i = d.tok + 1;
                        continue;
                    }
                }
            }
            i += 1;
        }
        if !rate_exprs.is_empty() {
            if used.len() != nums.len() {
                return None; // extra numeral in a rate sentence
            }
            let unit = rate_unit.unwrap();
            let expr = rate_exprs
                .iter()
                .map(|e| format!("({})", e))
                .collect::<Vec<_>>()
                .join(" + ");
            let known = led.get(&subject).map(|e| e.known).unwrap_or(false);
            if !known {
                led.set(
                    &subject,
                    WpEnt {
                        value: rate_total,
                        unit,
                        expr,
                        known: true,
                        spent: false,
                        divided: false,
                    },
                );
            } else {
                wp_apply_delta(led, &subject, rate_total, &format!("({})", expr), &unit, 1.0)?;
            }
            led.focus = Some(subject);
            led.focus_ambiguous = false;
            return Some(());
        }
    }

    // -- purchase money sentence --
    if has(WP_BUY_VERBS)
        && nums.iter().any(|&i| wp.nums[i].money)
        && wp_purchase_items(wp, &[si], &[]).is_some()
    {
        let (items, mut consumed) = wp_purchase_items(wp, &[si], &[]).unwrap();
        let cost: f64 = items.iter().map(|i| i.total).sum();
        let cost_expr = items
            .iter()
            .map(|i| {
                if i.expr.contains('×') {
                    format!("({})", i.expr)
                } else {
                    i.expr.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" + ");
        // Percent adjustment within this sentence only.
        let pcts: Vec<usize> = nums
            .iter()
            .copied()
            .filter(|&i| wp.nums[i].percent && !consumed.contains(&i))
            .collect();
        let (cost, cost_expr) = if pcts.len() == 1 {
            let p = wp.nums[pcts[0]].value;
            let discount = has(&["discount", "discounted", "off", "sale", "reduced"]);
            let surcharge = has(&["tax", "tip", "surcharge"]);
            if discount == surcharge || !(0.0..=100.0).contains(&p) {
                return None;
            }
            consumed.push(pcts[0]);
            let factor = if discount { 1.0 - p / 100.0 } else { 1.0 + p / 100.0 };
            let raw = cost * factor;
            (
                (raw * 100.0).round() / 100.0,
                format!("({}) × {}", cost_expr, fmt_num(factor)),
            )
        } else if pcts.is_empty() {
            (cost, cost_expr)
        } else {
            return None;
        };
        if consumed.len() != nums.len() {
            return None;
        }
        let known = led.get(&subject).map(|e| e.known).unwrap_or(false);
        if !known {
            led.set(
                &subject,
                WpEnt {
                    value: cost,
                    unit: WpUnit::Money,
                    expr: cost_expr,
                    known: true,
                    spent: true,
                    divided: false,
                },
            );
        } else {
            let ent = led.get(&subject).unwrap();
            if ent.unit != WpUnit::Money {
                return None;
            }
            if ent.spent {
                wp_apply_delta(led, &subject, cost, &format!("({})", cost_expr), &WpUnit::Money, 1.0)?;
            } else {
                wp_apply_delta(led, &subject, cost, &format!("({})", cost_expr), &WpUnit::Money, -1.0)?;
            }
        }
        led.focus = Some(subject);
        led.focus_ambiguous = false;
        return Some(());
    }

    // -- percent event on the running quantity --
    if nums.len() == 1 && wp.nums[nums[0]].percent {
        let p = wp.nums[nums[0]].value;
        let ent = led.get(&subject)?.clone();
        if !ent.known {
            return None;
        }
        let discount = has(&["discount", "discounted", "off", "sale", "reduced", "reduction"]);
        let surcharge = has(&["tax", "tip", "surcharge", "fee"]);
        let increase = has(&["increases", "increased", "increase", "rises", "rose", "grows", "grew"]);
        let decrease = has(&["decreases", "decreased", "decrease", "falls", "fell", "drops", "dropped"]);
        let subset = has(&["are", "is"]) && !discount && !surcharge && !increase && !decrease;
        let (value, expr, unit) = if discount || decrease {
            if !(0.0..=100.0).contains(&p) {
                return None;
            }
            (
                ent.value * (1.0 - p / 100.0),
                format!("({}) × {}", ent.expr, fmt_num(1.0 - p / 100.0)),
                ent.unit.clone(),
            )
        } else if surcharge || increase {
            if !(0.0..=1000.0).contains(&p) || (surcharge && p > 100.0) {
                return None;
            }
            (
                ent.value * (1.0 + p / 100.0),
                format!("({}) × {}", ent.expr, fmt_num(1.0 + p / 100.0)),
                ent.unit.clone(),
            )
        } else if subset {
            if !(0.0..=100.0).contains(&p) {
                return None;
            }
            // "40% are girls" — unit becomes the subset noun if present.
            let pct_tok = wp.nums[nums[0]].tok;
            let subset_noun = sent
                .iter()
                .skip(pct_tok + 1)
                .find(|t| {
                    t.chars().all(|c| c.is_alphabetic())
                        && !matches!(t.as_str(), "are" | "is" | "of" | "them" | "the" | "percent")
                })
                .cloned();
            let unit = match subset_noun {
                Some(n) => wp_unit_for(&wp_singular(&n), &n),
                None => ent.unit.clone(),
            };
            (
                ent.value * p / 100.0,
                format!("{}% × ({})", fmt_num(p), ent.expr),
                unit,
            )
        } else {
            return None;
        };
        let value = if unit == WpUnit::Money {
            (value * 100.0).round() / 100.0
        } else {
            value
        };
        led.set(
            &subject,
            WpEnt {
                value,
                unit,
                expr,
                known: true,
                spent: ent.spent,
                divided: ent.divided,
            },
        );
        led.focus = Some(subject);
        led.focus_ambiguous = false;
        return Some(());
    }

    // -- each-container restatement --
    // "There are 4 bags. Each bag contains 6 marbles." / reverse order is
    // handled in the initial branch below.
    if nums.len() == 1
        && has(&["each"])
        && has(&["contains", "contain", "holds", "hold", "has", "have"])
        && !wp.nums[nums[0]].money
        && !wp.nums[nums[0]].percent
    {
        if let Some(ent) = led.get(&subject).cloned().filter(|e| e.known) {
            let container_key = ent.unit.key().to_string();
            if sent.iter().any(|t| wp_singular(t) == container_key)
                && wp.nums[nums[0]].noun.as_deref() != Some(container_key.as_str())
            {
                let n = wp.nums[nums[0]].clone();
                led.set(
                    &subject,
                    WpEnt {
                        value: ent.value * n.value,
                        unit: wp_num_unit(&n),
                        expr: format!("({}) × {}", ent.expr, fmt_num(n.value)),
                        known: true,
                        spent: false,
                        divided: false,
                    },
                );
                led.focus = Some(subject);
                led.focus_ambiguous = false;
                return Some(());
            }
        }
    }

    // -- split / packs event --
    if nums.len() == 1 && !wp.nums[nums[0]].percent && !wp.nums[nums[0]].money {
        let n = wp.nums[nums[0]].clone();
        let ent = led.get(&subject).cloned();
        if let Some(ent) = ent.filter(|e| e.known) {
            let divisor_ctx = sent
                .iter()
                .take(n.tok)
                .rev()
                .take(2)
                .any(|t| matches!(t.as_str(), "among" | "between" | "into" | "by"));
            if has(&["equally", "among", "between", "shared", "share", "split", "divided", "divide"])
                && divisor_ctx
                && wp_is_int(n.value)
                && n.value > 0.0
            {
                led.set(
                    &subject,
                    WpEnt {
                        value: ent.value / n.value,
                        unit: ent.unit.clone(),
                        expr: format!("({}) / {}", ent.expr, fmt_num(n.value)),
                        known: true,
                        spent: ent.spent,
                        divided: true,
                    },
                );
                led.focus = Some(subject);
                led.focus_ambiguous = false;
                return Some(());
            }
            // Packs: "packs them into boxes of 6" / "each box holds 6".
            let container = sent.iter().find(|t| {
                matches!(
                    wp_singular(t).as_str(),
                    "box" | "pack" | "bag" | "group" | "crate" | "carton" | "basket"
                        | "shelf" | "row"
                )
            });
            if let Some(c) = container {
                if has(&["into", "holds", "hold", "contains", "each", "of"])
                    && n.value > 0.0
                {
                    let value = wp_pack_divide(ent.value, n.value, wp.question())?;
                    let container = wp_singular(c);
                    led.set(
                        &subject,
                        WpEnt {
                            value,
                            unit: WpUnit::Count(
                                container.clone(),
                                format!("{}s", container),
                            ),
                            expr: format!("({}) / {}", ent.expr, fmt_num(n.value)),
                            known: true,
                            spent: false,
                            divided: true,
                        },
                    );
                    led.focus = Some(subject);
                    led.focus_ambiguous = false;
                    return Some(());
                }
            }
        }
    }

    // -- multiply / halve / fraction-of-running --
    {
        let ent = led.get(&subject).cloned().filter(|e| e.known);
        if let Some(ent) = ent {
            let mult: Option<(f64, String)> = if nums.is_empty()
                && has(&["doubles", "doubled", "double", "twice"])
            {
                Some((2.0, format!("2 × ({})", ent.expr)))
            } else if nums.is_empty() && has(&["triples", "tripled", "triple"]) {
                Some((3.0, format!("3 × ({})", ent.expr)))
            } else if nums.len() == 1
                && has(&["*"])
                && has(&["many", "much", "more"])
                && !wp.nums[nums[0]].percent
            {
                let k = wp.nums[nums[0]].value;
                if k > 0.0 {
                    Some((k, format!("{} × ({})", fmt_num(k), ent.expr)))
                } else {
                    None
                }
            } else if nums.len() == 1
                && (wp.nums[nums[0]].value - 0.5).abs() < 1e-12
                && !wp.nums[nums[0]].money
                && !wp.nums[nums[0]].percent
            {
                // "gives away half", "keeps half", "half of them are eaten"
                if has(&["away", "eaten", "removed", "lost", "gone", "keeps", "keep", "left", "remains"]) {
                    Some((0.5, format!("({}) / 2", ent.expr)))
                } else {
                    None
                }
            } else if nums.len() == 1
                && wp.nums[nums[0]].value > 0.0
                && wp.nums[nums[0]].value < 1.0
                && has(&["of"])
                && has(&["them", "these", "those"])
            {
                let f = wp.nums[nums[0]].value;
                if has(&["eaten", "removed", "lost", "gone", "away"]) {
                    Some((1.0 - f, format!("({}) × {}", ent.expr, fmt_num(1.0 - f))))
                } else if has(&["keeps", "keep", "left", "remains", "are"]) {
                    Some((f, format!("({}) × {}", ent.expr, fmt_num(f))))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((factor, expr)) = mult {
                led.set(
                    &subject,
                    WpEnt {
                        value: ent.value * factor,
                        unit: ent.unit.clone(),
                        expr,
                        known: true,
                        spent: ent.spent,
                        divided: ent.divided,
                    },
                );
                led.focus = Some(subject);
                led.focus_ambiguous = false;
                return Some(());
            }
        }
    }

    // -- time passage on an age --
    if nums.len() == 1
        && wp.nums[nums[0]].noun.as_deref() == Some("year")
        && has(&["later", "ago", "pass", "passes", "passed"])
    {
        let ent = led.get(&subject).cloned().filter(|e| e.known)?;
        if ent.unit.key() != "year" {
            return None;
        }
        let sign = if has(&["ago"]) { -1.0 } else { 1.0 };
        wp_apply_delta(
            led,
            &subject,
            wp.nums[nums[0]].value,
            &fmt_num(wp.nums[nums[0]].value),
            &ent.unit.clone(),
            sign,
        )?;
        led.focus = Some(subject);
        return Some(());
    }

    // -- initial quantity --
    if nums.len() == 1
        && !wp.nums[nums[0]].percent
        && (has(&[
            "has", "have", "had", "starts", "started", "begins", "began", "owns",
            "are", "is", "contains", "contain", "holds", "hold", "with",
        ]) || (wp.nums[nums[0]].money && has(&["costs", "cost", "price"])))
        && !has(WP_GAIN_VERBS)
        && !has(WP_LOSS_VERBS)
        && !has(WP_BUY_VERBS)
    {
        let n = wp.nums[nums[0]].clone();
        if led.get(&subject).map(|e| e.known).unwrap_or(false) {
            // "Each bag contains 6 marbles. There are 4 bags." — the
            // container count completes a groups product. (A mere
            // distractor container count is caught by the sum-of-parts
            // template disagreeing, which abstains on ambiguity.)
            let ent = led.get(&subject).unwrap().clone();
            let is_container = n.noun.as_deref().map(|k| {
                matches!(
                    k,
                    "box" | "pack" | "bag" | "group" | "crate" | "carton"
                        | "basket" | "shelf" | "row" | "class" | "team"
                )
            }) == Some(true);
            if is_container && has(&["there"]) && ent.unit.key() != n.noun.as_deref().unwrap_or("") {
                led.set(
                    &subject,
                    WpEnt {
                        value: ent.value * n.value,
                        unit: ent.unit.clone(),
                        expr: format!("({}) × {}", ent.expr, fmt_num(n.value)),
                        known: true,
                        spent: false,
                        divided: false,
                    },
                );
                led.focus = Some(subject);
                led.focus_ambiguous = false;
                return Some(());
            }
            return None; // redefinition / second initial for same entity
        }
        // "There are N unit" and container subjects belong to _main.
        let owner = if has(&["there"]) {
            "_main".to_string()
        } else {
            subject.clone()
        };
        if led.get(&owner).map(|e| e.known).unwrap_or(false) {
            return None;
        }
        led.set(
            &owner,
            WpEnt {
                value: n.value,
                unit: wp_num_unit(&n),
                expr: fmt_num(n.value),
                known: true,
                spent: false,
                divided: false,
            },
        );
        led.focus = Some(owner);
        led.focus_ambiguous = false;
        return Some(());
    }

    // -- gain / loss --
    if nums.len() == 1
        && !wp.nums[nums[0]].percent
        && !(wp.nums[nums[0]].value < 1.0 && has(&["of"]))
    {
        let n = wp.nums[nums[0]].clone();
        let unit = wp_num_unit(&n);
        let explicit_more = has(&["more", "another"]) && !has(&["than"]);
        // Cumulative activity with no prior quantity ("Sara reads 20
        // pages. She reads 5 more. How many in total?") is a gain;
        // with a known quantity it is a loss from the remainder.
        let cumulative_activity = has(&["reads", "read", "writes", "wrote"])
            && led.ents.iter().all(|(_, e)| !e.known)
            && matches!(q, WpQuestion::Total | WpQuestion::Count(_));
        let gain = has(WP_GAIN_VERBS)
            || explicit_more
            || cumulative_activity
            || (has(WP_BUY_VERBS) && !n.money);
        let loss = !explicit_more
            && !cumulative_activity
            && (has(WP_LOSS_VERBS)
                || has(&["away"])
                || (has(&["pays", "pay", "paid"]) && n.money));
        if gain == loss {
            return None;
        }
        // "reads 8 more pages" is a gain even though reads is a loss verb
        // for a pages-remaining ledger; "more" disambiguates to gain.
        let sign = if has(&["more", "another"]) && !has(&["than"]) {
            1.0
        } else if gain {
            1.0
        } else {
            -1.0
        };
        if led.get(&subject).map(|e| e.known).unwrap_or(false) {
            // A restated spend total ("buys 3 pens at $2 each. She
            // spends $6.") must not be subtracted from the spent total.
            if led.get(&subject).map(|e| e.spent).unwrap_or(false)
                && has(&["spends", "spend", "spent"])
            {
                return None;
            }
            wp_apply_delta(led, &subject, n.value, &fmt_num(n.value), &unit, sign)?;
            led.focus = Some(subject);
        } else if sign > 0.0
            && has(&[
                "makes", "made", "bakes", "baked", "reads", "read", "writes",
                "wrote", "collects", "collected", "earns", "earned",
                "catches", "caught", "grows", "grew", "saves", "saved",
                "scores", "scored", "picks", "picked",
            ])
            && led.ents.iter().all(|(_, e)| !e.known)
        {
            // Cumulative activity as the initial quantity ("Sara reads
            // 20 pages. She reads 5 more pages.").
            led.set(
                &subject,
                WpEnt {
                    value: n.value,
                    unit: unit.clone(),
                    expr: fmt_num(n.value),
                    known: true,
                    spent: false,
                    divided: false,
                },
            );
            led.focus = Some(subject);
        } else {
            // The sentence subject acts on the one known quantity
            // ("A rope is 20 meters long. Sara cuts off 5 meters."), or
            // buys containers of it ("12 eggs in a carton. Sara buys
            // 3 cartons.").
            let known: Vec<(String, WpEnt)> = led
                .ents
                .iter()
                .filter(|(_, e)| e.known)
                .cloned()
                .collect();
            if known.len() != 1 {
                return None;
            }
            let (owner, ent) = &known[0];
            if ent.unit.compatible(&unit) {
                let owner = owner.clone();
                wp_apply_delta(led, &owner, n.value, &fmt_num(n.value), &unit, sign)?;
                led.focus = Some(owner);
            } else if sign > 0.0
                && has(WP_BUY_VERBS)
                && n.noun.is_some()
                && wp.sents[..si]
                    .iter()
                    .any(|sent| sent.iter().any(|t| wp_singular(t) == n.noun.as_deref().unwrap()))
            {
                led.set(
                    &subject,
                    WpEnt {
                        value: ent.value * n.value,
                        unit: ent.unit.clone(),
                        expr: format!("({}) × {}", ent.expr, fmt_num(n.value)),
                        known: true,
                        spent: false,
                        divided: false,
                    },
                );
                led.focus = Some(subject);
            } else {
                return None;
            }
        }
        led.focus_ambiguous = false;
        return Some(());
    }

    None
}

fn wp_ledger(wp: &Wp, q: &WpQuestion) -> Vec<WpSol> {
    if wp.qsent() == 0 {
        return Vec::new();
    }
    let mut led = WpLedger {
        ents: Vec::new(),
        focus: None,
        focus_ambiguous: false,
    };
    for si in 0..wp.qsent() {
        if wp_ledger_sentence(wp, &mut led, si, q).is_none() {
            return Vec::new();
        }
    }
    let question = wp.question();
    let qnums = wp.question_nums();
    let qnames: Vec<String> = question
        .iter()
        .filter(|t| wp.names.contains(t))
        .cloned()
        .collect();

    // Resolve target entity.
    let known: Vec<&(String, WpEnt)> =
        led.ents.iter().filter(|(_, e)| e.known).collect();
    if known.is_empty() {
        return Vec::new();
    }
    let mut sol: Option<WpSol> = None;
    if qnames.is_empty()
        && (matches!(q, WpQuestion::Total)
            || question.iter().any(|t| {
                matches!(t.as_str(), "altogether" | "together" | "combined" | "in")
                    && question.iter().any(|t| t == "all")
            }))
    {
        if known.len() >= 2 {
            let unit = known[0].1.unit.clone();
            if known.iter().all(|(_, e)| e.unit.compatible(&unit)) {
                sol = Some(WpSol {
                    value: known.iter().map(|(_, e)| e.value).sum(),
                    expr: known
                        .iter()
                        .map(|(_, e)| format!("({})", e.expr))
                        .collect::<Vec<_>>()
                        .join(" + "),
                    unit,
                    kind: "ledger total",
                    rounded_cents: false,
                });
            }
        }
    }
    if sol.is_none() && matches!(q, WpQuestion::Difference) {
        let pair: Option<(&WpEnt, &WpEnt)> = if qnames.len() >= 2 {
            match (led.get(&qnames[0]), led.get(&qnames[1])) {
                (Some(a), Some(b)) if a.known && b.known => Some((a, b)),
                _ => None,
            }
        } else if known.len() == 2 {
            Some((&known[0].1, &known[1].1))
        } else {
            None
        };
        if let Some((a, b)) = pair {
            if a.unit.compatible(&b.unit) {
                sol = Some(WpSol {
                    value: (a.value - b.value).abs(),
                    expr: format!("|({}) − ({})|", a.expr, b.expr),
                    unit: a.unit.clone(),
                    kind: "ledger difference",
                    rounded_cents: false,
                });
            }
        }
    }
    if sol.is_none() {
        let target = if let Some(name) = qnames.first() {
            Some(name.clone())
        } else if known.len() == 1 {
            Some(known[0].0.clone())
        } else {
            led.focus.clone().filter(|f| {
                led.get(f).map(|e| e.known).unwrap_or(false)
                    && !question
                        .iter()
                        .any(|t| matches!(t.as_str(), "they" | "both" | "each"))
            })
        };
        let Some(target) = target else {
            return Vec::new();
        };
        let Some(ent) = led.get(&target).filter(|e| e.known).cloned() else {
            return Vec::new();
        };
        // Spent-total vs balance question discipline.
        if ent.spent && matches!(q, WpQuestion::Change) {
            return Vec::new();
        }
        if matches!(q, WpQuestion::EachShare) && !ent.divided && qnums.is_empty() {
            return Vec::new();
        }
        if matches!(q, WpQuestion::Containers(_)) && !ent.divided {
            return Vec::new();
        }
        sol = Some(WpSol {
            value: ent.value,
            expr: ent.expr.clone(),
            unit: ent.unit.clone(),
            kind: "ledger",
            rounded_cents: false,
        });
    }
    let Some(mut sol) = sol else {
        return Vec::new();
    };

    // Question-embedded operation: split divisor, or a hypothetical
    // gain/loss ("if she buys 3 more, how many ...?").
    if qnums.len() == 1 {
        let n = &wp.nums[qnums[0]];
        let split_q = question
            .iter()
            .any(|t| matches!(t.as_str(), "each" | "among" | "between" | "shared" | "equally"));
        // Question-embedded polarity. A buy/gain verb in the question
        // is not automatically a gain for the tracked quantity:
        // * a discount amount is subtracted from the price, even
        //   though the question also says "buy";
        // * "bought N from him/her/<name>" removes N from the tracked
        //   holder ("how many would baker still have?");
        // * "how many more can join/fit" asks capacity minus the N
        //   already present;
        // * a bare "more" only signals a gain when it quantifies the
        //   embedded numeral ("buys 3 more"), not in "how many more".
        let q_has = |words: &[&str]| question.iter().any(|t| words.contains(&t.as_str()));
        let discount_q = q_has(&[
            "discount", "discounted", "off", "sale", "reduced", "reduction",
        ]);
        let bought_from_q = q_has(WP_BUY_VERBS)
            && question.windows(2).any(|w| {
                w[0] == "from"
                    && (matches!(w[1].as_str(), "him" | "her" | "them")
                        || wp.names.contains(&w[1]))
            });
        let how_many_more = question
            .windows(3)
            .any(|w| w[0] == "how" && w[1] == "many" && w[2] == "more");
        let capacity_q = how_many_more
            && q_has(&["can", "could"])
            && q_has(&["join", "fit", "enter", "board", "ride"]);
        let more_quantifies_num = question
            .get(n.tok + 1)
            .map(|t| matches!(t.as_str(), "more" | "another"))
            .unwrap_or(false)
            || (n.tok > 0
                && matches!(question[n.tok - 1].as_str(), "another"));
        let loss_pattern_q = discount_q || bought_from_q || capacity_q;
        let gain_q = !loss_pattern_q
            && (question.iter().any(|t| {
                WP_GAIN_VERBS.contains(&t.as_str())
                    || WP_BUY_VERBS.contains(&t.as_str())
            }) || more_quantifies_num)
            && !question.iter().any(|t| t == "than");
        let loss_q = loss_pattern_q
            || question.iter().any(|t| {
                WP_LOSS_VERBS.contains(&t.as_str())
                    || matches!(t.as_str(), "away" | "gives" | "gave" | "hands" | "handed")
            });
        if n.noun.as_deref() == Some("year")
            && sol.unit.key() == "year"
            && question.iter().any(|t| matches!(t.as_str(), "later" | "ago"))
        {
            let sign = if question.iter().any(|t| t == "ago") {
                -1.0
            } else {
                1.0
            };
            sol.value += sign * n.value;
            sol.expr = format!(
                "({}) {} {}",
                sol.expr,
                if sign > 0.0 { "+" } else { "−" },
                fmt_num(n.value)
            );
            sol.kind = "age passage";
        } else if split_q && !loss_pattern_q && !n.money && !n.percent && wp_is_int(n.value) && n.value > 0.0 {
            sol.value /= n.value;
            sol.expr = format!("({}) / {}", sol.expr, fmt_num(n.value));
            sol.kind = "ledger split";
        } else if gain_q && !loss_q && wp_num_unit(n).compatible(&sol.unit) {
            sol.value += n.value;
            sol.expr = format!("({}) + {}", sol.expr, fmt_num(n.value));
            sol.kind = "ledger + question gain";
        } else if loss_q && !gain_q && wp_num_unit(n).compatible(&sol.unit) {
            sol.value -= n.value;
            sol.expr = format!("({}) − {}", sol.expr, fmt_num(n.value));
            sol.kind = "ledger − question loss";
        } else {
            return Vec::new();
        }
        if sol.value < 0.0 {
            return Vec::new();
        }
    } else if !qnums.is_empty() {
        return Vec::new();
    }
    vec![sol]
}

/// Answer a word problem, or abstain. See the section header for the
/// precision contract.
pub fn word_problem(original: &str) -> Option<NlAnswer> {
    let latex = crate::calc_ledger::normalize_latex(original);
    let stripped = strip_answer_wrapper(&latex);
    let wp = wp_parse(&stripped)?;
    let q = wp_question(&wp);
    if q == WpQuestion::Unknown {
        return None;
    }
    let mut sols: Vec<WpSol> = Vec::new();
    sols.extend(wp_ledger(&wp, &q));
    sols.extend(wp_purchase(&wp, &q));
    sols.extend(wp_change(&wp, &q));
    sols.extend(wp_unit_price(&wp, &q));
    sols.extend(wp_packs(&wp, &q));
    sols.extend(wp_split(&wp, &q));
    sols.extend(wp_percent_single(&wp, &q));
    sols.extend(wp_sum_diff_product(&wp, &q));
    sols.extend(wp_rate_division(&wp, &q));
    sols.retain(|s| wp_sane(s, &q));
    if sols.is_empty() {
        return None;
    }
    // Ambiguity abstain: distinct values (or distinct non-generic units)
    // among fully-matching templates.
    let first = sols[0].clone();
    for s in &sols[1..] {
        let scale = first.value.abs().max(s.value.abs()).max(1.0);
        if (first.value - s.value).abs() > 1e-9 * scale {
            return None;
        }
        let (a, b) = (first.unit.key(), s.unit.key());
        if !a.is_empty() && !b.is_empty() && a != b {
            return None;
        }
    }
    // Prefer the most specific unit label / template kind among agreeing
    // solutions (a plain "ledger" trace yields to e.g. "purchase").
    let sol = sols
        .iter()
        .find(|s| !s.unit.key().is_empty() && s.kind != "ledger")
        .or_else(|| sols.iter().find(|s| !s.unit.key().is_empty()))
        .cloned()
        .unwrap_or(first);
    let result_text = if sol.unit == WpUnit::Money {
        format!("${}", fmt_num(sol.value))
    } else if sol.unit.label().is_empty() {
        fmt_num(sol.value)
    } else {
        format!("{} {}", fmt_num(sol.value), sol.unit.label())
    };
    Some(answer(
        format!(
            "word problem ({}): {} = {}{}",
            sol.kind,
            sol.expr,
            result_text,
            if sol.rounded_cents {
                " (rounded to cents)"
            } else {
                ""
            }
        ),
        Some(sol.value),
        Some(result_text),
    ))
}

// ---------------------------------------------------------------------------
// Deterministic trigger helper for the grounding layer
// ---------------------------------------------------------------------------

fn starts_pattern(s: &str, prefixes: &[&str]) -> bool {
    strip_pattern(s, prefixes).is_some()
}

/// Is this plausibly a math question [`ask`] can compute?  Deterministic and
/// conservative: ordinary prose ("what is the capital of France", "expand on
/// that idea", "how many people are there" with no unit amount) is
/// `false`; recognised patterns and expression-shaped text are `true`.
pub fn looks_like_math_question(s: &str) -> bool {
    let stripped = strip_answer_wrapper(s);
    let s = stripped.as_str();
    // A word problem the extractor can verify is a math question; one it
    // abstains on is not claimed here (the gate then leaves prose alone).
    if word_problem(s).is_some() {
        return true;
    }
    let n = normalize_question(s);
    if n.is_empty() {
        return false;
    }
    let has_digit = n.chars().any(|c| c.is_ascii_digit());
    let has_x = has_standalone_var(&n, 'x');

    // Symbolic / named patterns need an expression-ish payload, so that
    // "expand on that idea" and "derivative work" do not trigger.
    if let Some(rest) = strip_pattern(
        &n,
        &[
            "integrate",
            "integral of",
            "antiderivative of",
            "derivative of",
            "differentiate",
            "d/dx of",
            "derive",
            "expand",
            "laplace transform of",
            "laplace of",
            "laplaceof",
        ],
    ) {
        return rest.chars().any(|c| c.is_ascii_digit())
            || has_standalone_var(rest, 'x')
            || rest.contains('(')
            || rest.contains('^');
    }
    if n.starts_with("l{") {
        return true;
    }
    if starts_pattern(
        &n,
        &[
            "solve for x",
            "solve equation",
            "solve",
            "find x for",
            "find x where",
        ],
    ) {
        return n.contains('=') && (has_x || has_digit);
    }
    if let Some(rest) = strip_pattern(
        &n,
        &[
            "prime factorization of",
            "prime factors of",
            "factorize",
            "factor",
            "factorial of",
        ],
    ) {
        return parse_int_strict(rest).is_some();
    }
    if n.strip_suffix(" factorial")
        .map(|h| parse_int_strict(h).is_some())
        .unwrap_or(false)
    {
        return true;
    }
    // is N prime / N prime
    {
        let candidate = strip_phrase(&n, "is").unwrap_or(&n);
        if let Some(head) = candidate
            .strip_suffix(" a prime number")
            .or_else(|| candidate.strip_suffix(" prime"))
        {
            if parse_int_strict(head).is_some() {
                return true;
            }
        }
    }
    if starts_pattern(
        &n,
        &[
            "gcd",
            "greatest common divisor",
            "lcm",
            "least common multiple",
        ],
    ) {
        return has_digit;
    }
    if starts_pattern(&n, &["convert"]) {
        return has_digit;
    }
    if let Some(rest) = strip_phrase(&n, "how many") {
        // Require a unit amount: "how many miles in 5 km" /
        // "how many meters in a kilometer", but not "how many people ...".
        if let Some((target, amount_source)) = rest
            .split_once(" are in ")
            .or_else(|| rest.split_once(" in "))
            .or_else(|| rest.split_once(" per "))
        {
            let amount_source = amount_source.trim();
            let amount_ok = leading_number(amount_source).is_some()
                || strip_phrase(amount_source, "a").is_some()
                || strip_phrase(amount_source, "an").is_some();
            return amount_ok && is_unit_like(target.trim());
        }
        return false;
    }
    // Bare conversion "5 km to miles" / percent-of / base conversion.
    if let Some((_, rest)) = leading_number(&n) {
        let rest = rest.trim();
        if rest.starts_with('%') || starts_pattern(rest, &["percent of"]) {
            return true;
        }
        if matches!(
            n.split_whitespace().next(),
            Some("0.5") | Some("0.25") | Some("0.75")
        ) && starts_pattern(rest, &["of"])
        {
            return true;
        }
        if let Some(base) = strip_phrase(rest, "in")
            .or_else(|| strip_phrase(rest, "to"))
            .or_else(|| strip_phrase(rest, "into"))
        {
            if matches!(
                base.trim(),
                "binary" | "hex" | "hexadecimal" | "octal" | "decimal"
            ) {
                return true;
            }
        }
        for sep in [" into ", " to ", " in "] {
            if let Some((source, target)) = rest.split_once(sep) {
                if is_unit_like(source.trim()) && is_unit_like(target.trim()) {
                    return true;
                }
            }
        }
    }
    if starts_pattern(&n, &["what percent of"]) {
        return has_digit;
    }
    if starts_pattern(
        &n,
        &[
            "average of",
            "mean of",
            "standard deviation of",
            "std dev of",
            "stddev of",
        ],
    ) {
        return has_digit;
    }
    if starts_pattern(
        &n,
        &[
            "limit of",
            "limit as x approaches",
            "limit as x ->",
            "limit as x →",
        ],
    ) {
        return has_x || has_digit;
    }
    if n.contains(" as x approaches ") || n.contains(" as x -> ") || n.contains(" as x → ") {
        return has_x;
    }
    if starts_pattern(&n, &["sum"]) || (n.starts_with("from ") && n.contains(" of ")) {
        return has_digit && n.contains(" to ");
    }
    // Nth prime
    {
        let body = strip_phrase(&n, "the").unwrap_or(&n);
        if let Some((_, rest)) = leading_number(body) {
            if matches!(
                rest.trim(),
                "st prime" | "nd prime" | "rd prime" | "th prime"
            ) {
                return true;
            }
        }
    }
    if starts_pattern(
        &n,
        &[
            "square root of",
            "sqrt of",
            "cube root of",
            "cbrt of",
            "square of",
            "cube of",
            "sin of",
            "cos of",
            "tan of",
            "molar mass of",
        ],
    ) {
        return has_digit || has_x || n.split_whitespace().count() >= 2;
    }
    // Element lookups need a single-token payload ("element 26",
    // "atomic mass of iron"), not prose ("element of surprise").
    if let Some(rest) = strip_pattern(&n, &["atomic mass of", "mass of", "element"]) {
        let rest = rest.trim();
        return !rest.is_empty()
            && !rest.contains(char::is_whitespace)
            && rest.chars().all(|c| c.is_alphanumeric());
    }
    if let Some(head) = n
        .strip_suffix(" squared")
        .or_else(|| n.strip_suffix(" cubed"))
    {
        return head.chars().any(|c| c.is_ascii_digit()) || has_standalone_var(head, 'x');
    }
    // Unit arithmetic with a recognised unit token: "5 km + 300 m".
    if has_digit && n.chars().any(|c| "+-*/".contains(c)) {
        const UNITS: &[&str] = &[
            "km",
            "m",
            "cm",
            "mm",
            "mi",
            "mile",
            "miles",
            "meter",
            "meters",
            "metre",
            "metres",
            "kilometer",
            "kilometers",
            "foot",
            "feet",
            "ft",
            "inch",
            "inches",
            "kg",
            "g",
            "mg",
            "lb",
            "lbs",
            "oz",
            "l",
            "ml",
            "s",
            "sec",
            "min",
            "h",
            "hour",
            "hours",
            "day",
            "days",
            "celsius",
            "fahrenheit",
            "kelvin",
            "mph",
            "kph",
            "w",
            "kw",
            "j",
            "kj",
            "cal",
            "kcal",
            "pa",
            "kpa",
            "hz",
            "khz",
        ];
        let words: Vec<String> = n
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_string())
            .collect();
        if !words.is_empty() && words.iter().all(|w| UNITS.contains(&w.as_str())) {
            return true;
        }
    }
    // Bare / framed expression: digits plus an operator or call, or a lone
    // named constant.  A bare date is not a subtraction.
    if is_date_like(&n) {
        return false;
    }
    if matches!(n.as_str(), "pi" | "e" | "tau" | "phi") {
        return true;
    }
    if looks_like_expression(&n) && has_digit {
        return n.chars().any(|c| "+-*/^%!()".contains(c));
    }
    false
}

fn is_date_like(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    parts.len() == 3
        && parts[0].len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn val(q: &str) -> f64 {
        ask(q)
            .unwrap_or_else(|e| panic!("ask({:?}) failed: {}", q, e))
            .value
            .unwrap_or_else(|| panic!("ask({:?}) has no value", q))
    }
    fn text(q: &str) -> String {
        ask(q)
            .unwrap_or_else(|e| panic!("ask({:?}) failed: {}", q, e))
            .text
    }
    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {}, got {}",
            expected,
            actual
        );
    }

    // --- word numbers ---
    #[test]
    fn word_number_simple() {
        assert_eq!(parse_word_number("twenty three"), Some(23.0));
        assert_eq!(parse_word_number("seven"), Some(7.0));
        assert_eq!(parse_word_number("zero"), Some(0.0));
    }
    #[test]
    fn word_number_hundreds_and_and() {
        assert_eq!(parse_word_number("one hundred and five"), Some(105.0));
        assert_eq!(parse_word_number("one hundred five"), Some(105.0));
        assert_eq!(parse_word_number("two hundred thirty four"), Some(234.0));
    }
    #[test]
    fn word_number_scales() {
        assert_eq!(parse_word_number("one thousand two hundred"), Some(1200.0));
        assert_eq!(
            parse_word_number("three million four hundred thousand"),
            Some(3_400_000.0)
        );
        assert_eq!(parse_word_number("a hundred"), Some(100.0));
    }
    #[test]
    fn word_number_decimal_point() {
        assert_eq!(parse_word_number("three point five"), Some(3.5));
        assert_eq!(parse_word_number("three point one four"), Some(3.14));
        assert_eq!(parse_word_number("point five"), Some(0.5));
    }
    #[test]
    fn word_number_fractions_and_dozen() {
        assert_eq!(parse_word_number("half"), Some(0.5));
        assert_eq!(parse_word_number("a dozen"), Some(12.0));
        assert_eq!(parse_word_number("two dozen"), Some(24.0));
        assert_eq!(parse_word_number("half a dozen"), Some(6.0));
        assert_eq!(parse_word_number("three quarters"), Some(0.75));
        assert_eq!(parse_word_number("one third"), Some(1.0 / 3.0));
        assert_eq!(parse_word_number("one and a half"), Some(1.5));
    }
    #[test]
    fn word_number_hyphen_and_negative() {
        assert_eq!(parse_word_number("twenty-one"), Some(21.0));
        assert_eq!(parse_word_number("negative five"), Some(-5.0));
        assert_eq!(parse_word_number("42"), Some(42.0));
    }
    #[test]
    fn word_number_rejects_non_numbers() {
        assert_eq!(parse_word_number("hello"), None);
        assert_eq!(parse_word_number("twenty elephants"), None);
        assert_eq!(parse_word_number(""), None);
        assert_eq!(parse_word_number("one one"), None);
        assert_eq!(parse_word_number("third"), None);
    }

    // --- operator phrasing / framing ---
    #[test]
    fn plus_phrasing() {
        close(val("one plus one"), 2.0);
        assert!(text("one plus one").contains("= 2"));
        close(val("what is 2 plus 3?"), 5.0);
    }
    #[test]
    fn times_and_minus_phrasing() {
        close(val("twenty two times three"), 66.0);
        close(val("one hundred minus five"), 95.0);
        close(val("twenty-one plus one"), 22.0);
    }
    #[test]
    fn divided_and_multiplied_by() {
        close(val("ten divided by four"), 2.5);
        close(val("six multiplied by seven"), 42.0);
        close(val("what is three point five times two"), 7.0);
    }
    #[test]
    fn framing_and_bare_expression() {
        close(val("calculate 2+2*3"), 8.0);
        close(val("compute (2+3)*4"), 20.0);
        close(val("2+2"), 4.0);
        close(val("how much is 9 / 3"), 3.0);
    }
    #[test]
    fn squared_cubed_sqrt() {
        close(val("5 squared"), 25.0);
        assert!(text("5 squared").contains("(5)² = 25"));
        close(val("three cubed"), 27.0);
        close(val("square root of 9"), 3.0);
        close(val("what is the square root of sixteen"), 4.0);
        close(val("three squared plus one"), 10.0);
    }
    #[test]
    fn percent_of() {
        close(val("20 percent of 50"), 10.0);
        close(val("20% of 50"), 10.0);
        close(val("fifteen percent of two hundred"), 30.0);
        assert!(text("20% of 50").contains("20% of 50 = 10"));
    }
    #[test]
    fn half_of() {
        close(val("half of 10"), 5.0);
        close(val("what is half of twenty"), 10.0);
    }

    // --- units ---
    #[test]
    fn convert_pattern() {
        let a = ask("convert 5 km to miles").unwrap();
        let v = a.value.unwrap();
        assert!((v - 3.1068559611866697).abs() < 1e-6, "got {}", v);
        assert!(a.text.starts_with("5 km = "), "got {}", a.text);
        assert!(a.text.ends_with(" miles"), "got {}", a.text);
    }
    #[test]
    fn convert_bare_and_how_many() {
        let v = val("5 km to miles");
        assert!((v - 3.1068559611866697).abs() < 1e-6);
        let v = val("how many miles in 5 km");
        assert!((v - 3.1068559611866697).abs() < 1e-6);
        close(val("convert two km to meters"), 2000.0);
    }
    #[test]
    fn convert_unknown_unit_errs() {
        assert!(ask("convert 5 blargs to miles").is_err());
        assert!(ask("convert this document to pdf").is_err());
    }

    // --- symbolic patterns (shape; engine supplies the result) ---
    #[test]
    fn integrate_from_to_pattern() {
        let a = ask("integrate x^2 from 0 to 1").unwrap();
        let v = a.value.unwrap();
        assert!((v - 1.0 / 3.0).abs() < 1e-6, "got {}", v);
        assert!(a.text.starts_with("∫[0,1] x^2 dx = "), "got {}", a.text);
    }
    #[test]
    fn integrate_symbolic_pattern() {
        let t = text("integrate x^2");
        assert!(t.starts_with("∫x^2 dx = "), "got {}", t);
        assert!(t.ends_with("+ C"), "got {}", t);
    }
    #[test]
    fn derivative_pattern() {
        let t = text("derivative of x^2");
        assert!(t.starts_with("d/dx[x^2] = "), "got {}", t);
        assert!(t.len() > "d/dx[x^2] = ".len());
        let t = text("what is the derivative of sin(x)");
        assert!(t.starts_with("d/dx[sin(x)] = "), "got {}", t);
    }
    #[test]
    fn expand_pattern() {
        let t = text("expand (x+1)^2");
        assert!(t.starts_with("(x+1)^2 = "), "got {}", t);
        assert!(ask("expand on that idea").is_err());
    }
    #[test]
    fn laplace_pattern() {
        assert!(text("laplace of sin(t)").contains("1/(s^2+1)"));
        assert!(text("laplaceof sin(t)").contains("1/(s^2+1)"));
        assert!(text("laplace of t").contains("1/s^2"));
        assert!(ask("laplace of banana").is_err());
    }

    // --- other JS patterns ---
    #[test]
    fn solve_pattern() {
        let v = val("solve x^2=4");
        assert!((v.abs() - 2.0).abs() < 1e-9, "got {}", v);
        close(val("solve 2*x=10"), 5.0);
        assert!(ask("solve this problem").is_err());
    }
    #[test]
    fn solve_reports_all_roots() {
        // Both roots, not a silently truncated one-root answer.
        let t = text("solve x^2=4");
        assert!(t.contains("x = -2"), "got {t}");
        assert!(t.contains("x = 2"), "got {t}");
        let t = text("solve (x-1)*(x-3)=0");
        assert!(t.contains("x = 1"), "got {t}");
        assert!(t.contains("x = 3"), "got {t}");
        // Single-root equations stay single (boundary root deduped).
        let t = text("solve x^2=0");
        assert_eq!(t.matches("x =").count(), 1, "got {t}");
    }
    #[test]
    fn sigma_extreme_bounds_do_not_overflow() {
        assert!(ask("sum from -1000000000000000000000000000000 to 1000000000000000000000000000000 of k").is_err());
        assert!(ask("sum from 9223372036854775807 to 9223372036854775807 of k").is_err());
        assert!(ask("sum from 1 to 2000000 of k").is_err());
        close(val("sum from -3 to 3 of k"), 0.0);
    }
    #[test]
    fn factor_and_prime() {
        assert_eq!(text("factor 360"), "360 = 2 × 2 × 2 × 3 × 3 × 5");
        assert!(text("is 97 prime").contains("is prime"));
        assert!(text("is 91 prime").contains("is not prime"));
        assert!(ask("factor 1").is_err());
    }
    #[test]
    fn gcd_lcm() {
        close(val("gcd of 12 and 18"), 6.0);
        close(val("lcm of 4 and 6"), 12.0);
        close(val("greatest common divisor of 12 and 18"), 6.0);
    }
    #[test]
    fn mean_and_stddev() {
        close(val("average of 1, 2, 3, 4"), 2.5);
        close(val("mean of 2 4 6"), 4.0);
        let sd = val("standard deviation of 2, 4, 4, 4, 5, 5, 7, 9");
        assert!((sd - 2.138089935299395).abs() < 1e-9, "got {}", sd);
        assert!(ask("average of 1, banana, 3").is_err());
    }
    #[test]
    fn limit_and_sum() {
        let v = val("limit of (x^2-1)/(x-1) as x approaches 1");
        assert!((v - 2.0).abs() < 1e-6, "got {}", v);
        close(val("sum from 1 to 10 of k"), 55.0);
        close(val("sum from 1 to 4 of k^2"), 30.0);
    }
    #[test]
    fn nth_prime_and_bases() {
        close(val("10th prime"), 29.0);
        close(val("what is the 10th prime"), 29.0);
        assert!(text("255 in binary").contains("11111111"));
        assert!(text("255 in hex").contains("FF"));
        assert!(text("8 in octal").contains("10"));
    }
    #[test]
    fn element_and_molar_mass() {
        assert!(text("atomic mass of iron").contains("55.845"));
        assert!(text("element 26").contains("Iron"));
        assert!(text("molar mass of H2O").contains("18.015"));
        assert!(ask("molar mass of Xx2").is_err());
    }
    #[test]
    fn trig_of_shape() {
        let t = text("sin of 0");
        assert!(t.starts_with("sin(0) = "), "got {}", t);
    }

    // --- fail closed ---
    #[test]
    fn unknown_questions_err() {
        assert!(ask("what is the capital of France").is_err());
        assert!(ask("tell me a story").is_err());
        assert!(ask("").is_err());
        assert!(ask("plot sin(x)").is_err());
        assert!(ask("how many people are there").is_err());
        assert!(ask("1/0").is_err());
    }

    // --- trigger helper ---
    #[test]
    fn looks_like_math_true_cases() {
        for q in [
            "what is 2 plus 2?",
            "calculate 15% of 200",
            "integrate x^2 from 0 to 1",
            "derivative of sin(x)",
            "convert 5 km to miles",
            "how many miles in 5 km",
            "is 97 prime",
            "factor 360",
            "twenty two times three",
            "2+2",
            "what is the square root of 9",
            "average of 1, 2, 3",
            "solve x^2=4",
            "expand (x+1)^2",
            "255 in binary",
        ] {
            assert!(looks_like_math_question(q), "expected true: {:?}", q);
        }
    }
    #[test]
    fn looks_like_math_false_cases() {
        for q in [
            "what is the capital of France?",
            "tell me a story about a cat",
            "expand on that idea",
            "how many people are there",
            "convert this document to pdf",
            "the prime minister spoke today",
            "please limit your spending",
            "an average person would agree",
            "solve this problem for me",
            "derivative work is common in film",
            "what is love?",
            "2026-12-25",
            "",
        ] {
            assert!(!looks_like_math_question(q), "expected false: {:?}", q);
        }
    }

    // --- word problems: precision-first fixtures ---
    // GSM8K-style positives across every template family plus negatives
    // that must abstain (approximation, date/phone/range, distractor
    // numerals, vague quantities, unit mismatch, non-exact packs,
    // missing/extra questions, insufficient payment, ...). Precision and
    // recall are measured over the table and printed with --nocapture.
    #[test]
    fn word_problem_fixtures_precision_recall() {
        let cases: Vec<(&str, Option<f64>)> = vec![
            ("Sara buys 3 notebooks at $4 each. How much does she spend in total?", Some(12.0)),
            ("Sara buys 3 notebooks at $4 each and 2 pens at $1.50 each. How much does she spend in total?", Some(15.0)),
            ("Tom buys a book for $12 and pays with $20. How much change does he get?", Some(8.0)),
            ("A car travels 60 miles per hour for 2.5 hours. How many miles does it travel?", Some(150.0)),
            ("Maria reads 12 pages per hour for 3 hours. Then she reads 8 more pages. How many pages does she read in total?", Some(44.0)),
            ("There are 4 bags with 6 marbles in each bag. How many marbles are there in total?", Some(24.0)),
            ("Sara has 5 bags of 6 marbles each. She gives away 4 marbles. How many marbles does she have left?", Some(26.0)),
            ("Tom has 17 marbles. He loses 5 marbles and then finds 3 marbles. How many marbles does he have now?", Some(15.0)),
            ("24 cookies are shared equally among 4 children. How many cookies does each child get?", Some(6.0)),
            ("Sara has 36 stickers. She shares them equally among 6 friends. How many stickers does each friend get?", Some(6.0)),
            ("4 pens cost $12 in total. How much does each pen cost?", Some(3.0)),
            ("4 pens cost $12 in total. How much do 7 pens cost?", Some(21.0)),
            ("A shirt costs $40. It is discounted by 25%. What is the final price?", Some(30.0)),
            ("A meal costs $50. Sara adds a 20% tip. How much does she pay in total?", Some(60.0)),
            ("A jacket costs $80 with a 10% discount and then 5% tax is added. What is the final price?", None), // two percent sentences? one sentence
            ("A class has 30 students. 40% are girls. How many girls are in the class?", Some(12.0)),
            ("Sara has 12 marbles. She doubles her marbles. How many marbles does she have now?", Some(24.0)),
            ("Tom has 20 marbles. He gives away half of his marbles. How many marbles does he have left?", Some(10.0)),
            ("Tom has 5 marbles. Jerry has 3 more marbles than Tom. How many marbles does Jerry have?", Some(8.0)),
            ("Tom has 5 marbles. Jerry has 3 fewer marbles than Tom. How many marbles does Jerry have?", Some(2.0)),
            ("Tom has 5 marbles. Jerry has 4 times as many marbles as Tom. How many marbles does Jerry have?", Some(20.0)),
            ("Tom has 5 marbles. Jerry has twice as many marbles as Tom. How many marbles do they have in all?", Some(15.0)),
            ("Ana has 10 stickers. Ben has 2 more stickers than Ana. Cara has 3 more stickers than Ben. How many stickers does Cara have?", Some(15.0)),
            ("Tom has 14 marbles. Jerry has 6 marbles. How many more marbles does Tom have than Jerry?", Some(8.0)),
            ("Sara has 5 apples, 3 oranges and 2 pears. How many fruits does she have in all?", Some(10.0)),
            ("The sum of 4, 5 and 6 is written on a board. What is the sum?", Some(15.0)),
            ("What is the sum of 4, 5 and 6?", Some(15.0)),
            ("What is the product of 4, 5 and 6?", Some(120.0)),
            ("What is the difference between 15 and 9?", Some(6.0)),
            ("What is double 15?", Some(30.0)),
            ("Sara has 48 pens. She packs them into boxes of 8. How many boxes does she need?", Some(6.0)),
            ("Sara has 50 pens. She packs them into boxes of 8. How many full boxes does she make?", Some(6.0)),
            ("Sara has 50 pens. She packs them into boxes of 8. How many boxes does she need?", Some(7.0)),
            ("Sara has $50. She buys 3 pens at $4 each. How much money does she have left?", Some(38.0)),
            ("Sara earns $15 per hour and works 6 hours. How much money does she earn?", Some(90.0)),
            ("A train travels 120 miles in 2 hours. How many miles per hour does it travel?", Some(60.0)),
            ("There are 4 bags. Each bag contains 6 marbles. How many marbles are there in total?", Some(24.0)),
            ("Each bag contains 6 marbles. There are 4 bags. How many marbles are there in total?", Some(24.0)),
            ("Sara buys three notebooks at $4 each. How much does she spend in total?", Some(12.0)),
            ("Sara buys 4 candies at 50 cents each. How much does she spend in total?", Some(2.0)),
            ("Tom is 10 years old. Jerry is 3 years older than Tom. How old is Jerry?", Some(13.0)),
            ("Sara has 20 marbles. If she buys 3 more marbles, how many marbles will she have?", Some(23.0)),
            ("A baker makes 5 trays of 12 muffins each. He sells 17 muffins. How many muffins does he have left?", Some(43.0)),
            ("Sara buys 2 shirts at $25 each with a 20% discount. How much does she pay in total?", Some(40.0)),
            ("Sara buys about 3 notebooks at $4 each. How much does she spend in total?", None),
            ("Sara has 5 marbles and 3 stickers. How many marbles does she have?", None),
            ("On 2024-01-15, Sara buys 3 notebooks at $4 each. How much does she spend in total?", None),
            ("Sara has 5 marbles. Call her at 555-123-4567. How many marbles does she have?", None),
            ("Children aged 3-5 each get 2 stickers. How many stickers are given out?", None),
            ("Sara has some marbles. She buys 3 more marbles. How many marbles does she have?", None),
            ("Sara has 50 pens. She packs them into boxes of 8. How many boxes does she make?", None),
            ("A car travels 60 miles per hour for 2 days. How many miles does it travel?", None),
            ("Sara buys 3 notebooks at $4 each.", None),
            ("Sara buys 3 notebooks at $4 each. How much does she spend? How many notebooks did she buy?", None),
            ("Tom has 5 marbles. Jerry has more marbles than Tom. How many marbles does Jerry have?", None),
            ("Sara has 10 cookies. She shares them equally among 3 friends. How many cookies does each friend get?", None),
            ("Tom has 5 marbles. He loses 8 marbles. How many marbles does he have left?", None),
            ("A shirt costs $40 with a 150% discount. What is the final price?", None),
            ("Sara has 5 apples and $3. How many does she have in all?", None),
            ("Sara buys 3 notebooks at $4 each and returns the notebooks. How much does she spend in total?", None),
            ("In January, Sara buys 3 notebooks at $4 each. How much does she spend in total?", None),
            ("Sara has between 5 and 9 marbles. How many marbles does she have?", None),
            ("Tom pays with $5 for a book that costs $12 in total. How much change does he get?", None),
            ("Sara has 20 marbles. She gives some marbles to Tom. How many marbles does she have left?", None),
            ("A jacket costs $80. It has a 10% discount. Then a 5% tax is added. What is the final price?", Some(75.6)),
            ("There are 6 marbles in each of 4 bags. How many marbles are there in total?", Some(24.0)),
            ("Maria reads 10 pages per hour for 2 hours and 5 pages per hour for 4 hours. How many pages does she read in total?", Some(40.0)),
            ("Tom has 10 marbles. Jerry has 5 more marbles than Tom. Jerry gives away 3 marbles. How many marbles does Jerry have now?", Some(12.0)),
            ("Sara has 48 cookies. How many cookies does each of the 6 friends get if she shares them equally?", Some(8.0)),
            ("4 pens cost $12 in total. How many pens can Sara buy for $21?", Some(7.0)),
            ("Sara buys 2 books at $9 each and a pen for $2. She pays with $50. How much change does she get?", Some(30.0)),
            ("Sara has $5, $10 and $20 in her wallet. How much money does she have in total?", Some(35.0)),
            ("Tom is 10 years old. 5 years later, how old is Tom?", Some(15.0)),
            ("Sara has 24 apples. One third of them are eaten. How many apples are left?", Some(16.0)),
            ("A rope is 20 meters long. Sara cuts off 5 meters. How many meters of rope are left?", Some(15.0)),
            ("Sara has 3 dozen eggs. She uses 5 eggs. How many eggs does she have left?", Some(31.0)),
            ("Tom has twenty marbles. He gives away five marbles. How many marbles does he have left?", Some(15.0)),
            ("A school has 6 classes with 25 students in each class. How many students are in the school in total?", Some(150.0)),
            ("Sara buys 5 packs of 4 pens each. How many pens does she buy in total?", Some(20.0)),
            ("John earns $200 per week for 4 weeks. He spends $150. How much money does he have left?", Some(650.0)),
            ("A tank holds 100 liters of water. 25 liters are used and then 10 liters are added. How many liters are in the tank now?", Some(85.0)),
            ("Sara has 15 stickers. Tom has half as many stickers as Sara. How many stickers does Tom have?", None), // 7.5 discrete -> abstain
            ("A pizza costs $18. Sara and 2 friends share the cost equally. How much does each person pay?", None), // divisor implicit 3
            ("Sara has 5 marbles. Tom gives her 3 marbles. How many marbles does Sara have now?", Some(8.0)),
            ("Sara has 5 marbles. Tom gives her 3 marbles. How many marbles does Tom have now?", None),
            ("Tom has 10 marbles. He gives Sara 3 marbles. How many marbles does Tom have now?", Some(7.0)),
            ("Tom has 10 marbles. He gives Sara 3 marbles. How many marbles does Sara have now?", None),
            ("Sara buys 3 notebooks. Each one costs $4. How much does she spend in total?", Some(12.0)),
            ("Sara buys 3 notebooks. Each notebook costs $4. How much does she spend in total?", Some(12.0)),
            ("A book costs $19.99 with an 8% tax. What is the final price?", Some(21.59)),
            ("Sara has 100 dollars. She spends 30 dollars on a game. How much money does she have left?", Some(70.0)),
            ("There are 12 eggs in a carton. Sara buys 3 cartons. How many eggs does she buy in total?", Some(36.0)),
            ("Sara runs 3 miles each day for 7 days. How many miles does she run in total?", Some(21.0)),
            ("A factory makes 240 toys per day for 5 days. The toys are packed into boxes of 40. How many boxes are needed?", Some(30.0)),
            ("Sara has 9 apples. She buys 3 bags of 4 apples each. How many apples does she have now?", Some(21.0)),
            ("What is twice 21?", Some(42.0)),
            ("The product of 3 and 7 is written on a board. What is the product?", Some(21.0)),
            ("Sara has 5 marbles or 6 marbles. How many marbles does she have?", None),
            ("Sara has at least 5 marbles. She buys 3 more marbles. How many marbles does she have?", None),
            ("Sara has more than 5 marbles. How many marbles does she have?", None),
            ("A shirt costs $40. The discount is 25%. What is the final price?", Some(30.0)),
            ("Sara saves $20 each week for 6 weeks. How much money does she save in total?", Some(120.0)),
            ("Tom had 30 baseball cards. He sold 12 cards. How many cards does he have left?", Some(18.0)),
            ("A garden has 8 rows of 9 plants each. How many plants are in the garden in total?", Some(72.0)),
            ("Sara has 5 marbles. She buys 3 stickers. How many marbles does she have?", None),
            ("Sara reads 20 pages. She reads 5 more pages. How many pages does she read in total?", Some(25.0)),
            ("A baker bakes 24 muffins. He sells 9 muffins. How many muffins does he have left?", Some(15.0)),
            ("A town has 1000 people. The population increases by 10%. How many people are in the town now?", Some(1100.0)),
            ("Sara has 5 apples. She eats 2 apples and buys 3 apples. How many apples does she have left?", Some(6.0)),
            ("Sara and Tom each have 5 marbles. How many marbles do they have in all?", None),
            ("Sara buys 3 pens at $2 each. She spends $6. How much does she spend in total?", None),
            ("Tom has 10 dollars. He buys a toy for 3 dollars. How much money does he have left?", Some(7.0)),
            ("Sara has 5 marbles. Tom also has 5 marbles. How many marbles do they have in all?", Some(10.0)),
            ("A class has 28 students. 7 students are absent. How many students are present?", None),
            ("Sara has 12 pencils. She gives 4 pencils to Tom and 3 pencils to Jerry. How many pencils does she have left?", None),
            ("Tom scores 15 points in a game. He scores 7 more points. How many points does he have in total?", Some(22.0)),
        ];
        let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
        for (q, expected) in &cases {
            let got = word_problem(q).and_then(|a| a.value);
            let ok = match (got, expected) {
                (Some(g), Some(e)) => (g - e).abs() < 1e-9,
                (None, None) => true,
                _ => false,
            };
            match (got.is_some(), expected.is_some(), ok) {
                (true, true, true) => tp += 1,
                (true, _, false) => fp += 1,
                (false, true, _) => fn_ += 1,
                (false, false, _) => tn += 1,
                _ => unreachable!(),
            }
            assert!(ok, "word_problem({q:?}) = {got:?}, expected {expected:?}");
        }
        let precision = tp as f64 / (tp + fp) as f64;
        let recall = tp as f64 / (tp + fn_) as f64;
        eprintln!(
            "word-problem fixtures: n={} TP={tp} FP={fp} FN={fn_} TN={tn} precision={precision:.3} recall={recall:.3}",
            cases.len()
        );
        assert_eq!(fp, 0, "precision-first: no false positives allowed");
        assert!(precision >= 0.99 && recall >= 0.99);
    }

    #[test]
    fn word_problem_trace_shape_and_ask_wiring() {
        let a = ask("Sara buys 3 notebooks at $4 each and 2 pens at $1.50 each. How much does she spend in total?")
            .expect("word problem via ask");
        assert_eq!(a.value, Some(15.0));
        assert!(a.text.contains("word problem (purchase)"), "{}", a.text);
        assert!(a.text.contains("3 × 4"), "{}", a.text);
        assert_eq!(a.exact_text.as_deref(), Some("$15"));
        // Abstention falls through to the older patterns / Err.
        assert!(ask("Sara has some marbles. How many marbles does she have?").is_err());
        close(val("What is 20% of 150?"), 30.0);
        assert!(looks_like_math_question(
            "Tom has 5 marbles. Jerry has 3 more marbles than Tom. How many marbles does Jerry have?"
        ));
        assert!(!looks_like_math_question(
            "Tom has some marbles. Jerry has more marbles than Tom. How many marbles does Jerry have?"
        ));
    }


    #[test]
    fn bench_wrapper_and_precision_guards() {
        // Wrapper shapes perceive exactly like the bare question.
        assert_eq!(
            strip_answer_wrapper("How many?\nGive the final numeric answer."),
            "How many?"
        );
        assert_eq!(
            strip_answer_wrapper("Question: How many?\nA. A)9\nB. B)15\nAnswer with the letter of the correct choice."),
            "How many?"
        );
        assert_eq!(strip_answer_wrapper("what is 2+2?"), "what is 2+2?");
        let bench = "Tom has 17 marbles. He loses 5 marbles and then finds 3 marbles. How many marbles does he have now?\nGive the final numeric answer.";
        assert_eq!(word_problem(bench).and_then(|a| a.value), Some(15.0));
        assert!(looks_like_math_question(bench));

        // Question-embedded polarity: discount / bought-from /
        // capacity subtract; difference of parts subtracts.
        for (q, expected) in [
            ("Each crate of pens costs 64 dollars. If there is a discount of 19 dollars on each crate, how much do you have to pay to buy each crate?", 45.0),
            ("Marta baked 90 rolls. If her neighbor bought 35 rolls from her, how many rolls would Marta still have?", 55.0),
            ("A bus has 8 rows. Each row can hold 5 people. If there are 13 people on the bus right now, how many more people can join the bus?", 27.0),
            ("A store had 18 bottles of apple juice and 47 bottles of orange juice. How many more bottles of orange juice than apple juice did they have?", 29.0),
        ] {
            assert_eq!(
                word_problem(q).and_then(|a| a.value),
                Some(expected),
                "{q}"
            );
        }

        // Must-abstain equivalents of the false-positive templates:
        // coordinates, exponents/equations, fraction parts in a
        // set-builder sum, unconsumed multiplier, sequence ordinals,
        // remainder possible-values.
        for q in [
            "What is the sum of the coordinates of the midpoint of a segment with endpoints at (2,4) and (6,4)?",
            "What is the sum of all numbers a for which the graph of y = x^2 + a and the graph of y = a x intersect one time?",
            "What is the sum of all integer values of x such that 3/x is greater than 1/3 and less than 3/4?",
            "Leo took his savings of $30 and added an extra $15 to it. He then invested this sum of money, which tripled in a year. How much money did he have after a year?",
            "The sum of 12 and 8 is written on a board. The total then doubled. What is the sum?",
            "A sequence starts with the term 1111. Each succeeding term is found by adding 101 to the previous term. What is the sum of the sixth and seventh terms?",
            "If (x # y) represents the remainder when x is divided by y, what is the sum of all the possible values of y such that (20 # y) = 4?",
        ] {
            assert!(word_problem(q).is_none(), "must abstain: {q} -> {:?}", word_problem(q));
        }
    }

    #[test]
    fn multibyte_tokens_no_char_boundary_panic() {
        // Regression: ordinal check split_at(len-2) panicked inside
        // 'ó' (DROP "Nuevo León", byte 3) and 'ə' (SQuAD IPA token).
        for q in [
            "Nuevo León had 30 apples. Chiapas had 3 apples. How many more apples did Nuevo León have?",
            "The word is pronounced ˈnjuːkɑːsəl and there are 1974 people. How many people are there?",
            "María bought 5 piñatas. José bought 2 piñatas. How many piñatas did they buy in total?",
        ] {
            let _ = word_problem(q); // must not panic; answer or abstain
            let _ = ask(q);
        }
        // Ordinal abstention still fires for real ordinals.
        assert!(word_problem(
            "Ana finished 1st and Ben finished 2nd in a race with 9 runners. How many runners were there?"
        ).is_none());
    }
}
