//! Natural-language "ask" layer, ported from the STANBEYOND Labs Calculator
//! (`tools-engine.js` `nlAsk` / `wordsToNumbers`, as exposed by the CLI
//! `calc ask "..."`).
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
    let original = question.trim();
    if original.is_empty() {
        return Err("empty query".to_string());
    }
    let s = normalize_question(original);
    if s.is_empty() {
        return Err("empty query".to_string());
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
        let mut b0 = -10.0;
        while b0 < 10.0 {
            if let Ok(root) = find_root(&f, b0, b0 + 2.0) {
                if root.is_finite() {
                    let residual = f(root)?;
                    return Ok(answer(
                        format!(
                            "x = {}  (verify: LHS−RHS = {})",
                            fmt_num(root),
                            fmt_num(residual)
                        ),
                        Some(root),
                        None,
                    ));
                }
            }
            b0 += 2.0;
        }
        return Err("no root found in [-10,10] (try a narrower question)".to_string());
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
                    let a = eval_value(&a_str)?.round() as i64;
                    let b = eval_value(&b_str)?.round() as i64;
                    if b < a {
                        return Err("upper bound < lower bound".to_string());
                    }
                    if b - a > 1_000_000 {
                        return Err("range too large".to_string());
                    }
                    let var = ['k', 'n', 'i', 'x']
                        .into_iter()
                        .find(|v| has_standalone_var(&expr, *v));
                    let mut total = 0.0;
                    let mut n = a;
                    while n <= b {
                        let term = match var {
                            Some(v) => eval_with_var(&expr, v, n as f64)?,
                            None => eval_value(&expr)?,
                        };
                        total += term;
                        n += 1;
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
}
