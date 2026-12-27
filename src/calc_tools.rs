//! calc_tools.rs — Rust port of the STANBEYOND Labs Calculator tools engine
//! (`tools-engine.js`, 1671 lines): programmer arithmetic, unit conversion,
//! unit-aware dimensional arithmetic, matrices, statistics, solvers,
//! numerical methods, number theory, complex numbers + expression evaluator,
//! TVM finance, distributions, vectors, modular arithmetic, dates, triangle
//! solvers, numeric limits, polynomial roots (Durand–Kerner), Newton system
//! solver, double integrals, Laplace rule table, inequality solver, DFT,
//! continued fractions, prime tools, natural-language queries, curve fitting,
//! the 118-element table, RK4, 2x2 eigenvalues, truth tables, constants.
//!
//! std-only. Every fallible entry point returns `Result<_, String>` and
//! fails closed on unknown units / domain errors, mirroring the JS throws.
//! Conventions follow the JS source exactly (same tables, factors, sign
//! conventions, tolerances) unless a comment says otherwise.

use crate::calc::{eval_expression, format_calc_value_full, Rational};
use std::f64::consts::PI;

fn finite(x: f64, what: &str) -> Result<f64, String> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(format!("bad {what}"))
    }
}

/* ================= Programmer (two's complement) ================= */

fn mask(bits: u32) -> Result<u128, String> {
    if bits == 0 || bits > 128 {
        return Err("bits must be 1..=128".to_string());
    }
    Ok(if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 })
}

/// Parse an integer string in `base` (2..=16), JS `parseProg` semantics:
/// underscores ignored, optional sign, case-insensitive digits.
pub fn from_base(s: &str, base: u32) -> Result<i128, String> {
    if !(2..=16).contains(&base) {
        return Err(format!("base must be 2..=16, got {base}"));
    }
    let cleaned: String = s.trim().chars().filter(|c| *c != '_').collect();
    if cleaned.is_empty() {
        return Ok(0); // JS parseProg returns 0n for empty input
    }
    let (neg, digits) = match cleaned.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, cleaned.strip_prefix('+').unwrap_or(&cleaned)),
    };
    if digits.is_empty() {
        return Err("empty input".to_string());
    }
    let mut v: i128 = 0;
    for ch in digits.chars() {
        let d = ch
            .to_digit(16)
            .ok_or_else(|| format!("invalid digit \"{ch}\" for base {base}"))?;
        if d >= base {
            return Err(format!("invalid digit \"{ch}\" for base {base}"));
        }
        v = v
            .checked_mul(base as i128)
            .and_then(|x| x.checked_add(d as i128))
            .ok_or_else(|| "overflow (exceeds i128)".to_string())?;
    }
    Ok(if neg { -v } else { v })
}

/// Alias matching the JS name.
pub fn parse_prog(s: &str, base: u32) -> Result<i128, String> {
    from_base(s, base)
}

/// Format `n` in `base` (2..=16), sign-magnitude, uppercase digits.
pub fn to_base(n: i128, base: u32) -> Result<String, String> {
    if !(2..=16).contains(&base) {
        return Err(format!("base must be 2..=16, got {base}"));
    }
    if n == 0 {
        return Ok("0".to_string());
    }
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    let mut out = Vec::new();
    while v > 0 {
        let d = (v % base as u128) as u32;
        out.push(char::from_digit(d, 16).unwrap().to_ascii_uppercase());
        v /= base as u128;
    }
    if neg {
        out.push('-');
    }
    Ok(out.into_iter().rev().collect())
}

/// Unsigned (wrapped) representation of `v` in `base` at `bits` width (JS `fmtProg`).
pub fn fmt_prog(v: i128, base: u32, bits: u32) -> Result<String, String> {
    if !(2..=16).contains(&base) {
        return Err(format!("base must be 2..=16, got {base}"));
    }
    let wrapped = (v as u128) & mask(bits)?;
    if wrapped == 0 {
        return Ok("0".to_string());
    }
    let mut x = wrapped;
    let mut out = Vec::new();
    while x > 0 {
        let d = (x % base as u128) as u32;
        out.push(char::from_digit(d, 16).unwrap().to_ascii_uppercase());
        x /= base as u128;
    }
    Ok(out.into_iter().rev().collect())
}

/// Signed (two's complement) interpretation of `v` at `bits` width (JS `signed`).
pub fn signed_prog(v: i128, bits: u32) -> Result<i128, String> {
    let m = mask(bits)?;
    let wrapped = (v as u128) & m;
    let half = 1u128 << (bits - 1);
    if wrapped >= half {
        Ok((wrapped as i128).wrapping_sub(if bits == 128 {
            i128::MIN // 2^128 does not fit; wrapping arithmetic below covers it
        } else {
            1i128 << bits
        }))
    } else {
        Ok(wrapped as i128)
    }
}

/// Programmer op at a fixed bit width (JS `progOp`). Result is the masked
/// unsigned value reinterpreted as i128. `>>` is arithmetic (on the signed
/// value), exactly as in JS. Ops: AND OR XOR NOT << >> (case-insensitive,
/// also and/or/xor/not/shl/shr).
pub fn prog_op(op: &str, a: i128, b: i128, bits: u32) -> Result<i128, String> {
    let m = mask(bits)?;
    let ua = (a as u128) & m;
    let ub = (b as u128) & m;
    let r = match op.trim().to_ascii_uppercase().as_str() {
        "AND" | "&" => ua & ub,
        "OR" | "|" => ua | ub,
        "XOR" | "^" => ua ^ ub,
        "NOT" | "~" => !ua & m,
        "<<" | "SHL" => {
            if ub >= 128 {
                0
            } else {
                (ua << ub) & m
            }
        }
        ">>" | "SHR" => {
            let s = signed_prog(a, bits)?;
            let shifted = if ub >= 127 {
                if s < 0 { -1 } else { 0 }
            } else {
                s >> ub
            };
            (shifted as u128) & m
        }
        other => return Err(format!("unknown op: {other}")),
    };
    Ok(r as i128)
}

/// Plain i128 bitwise op: and/or/xor/not/shl/shr (also symbols / AND-style).
/// `not` ignores `b`. Shift amounts must be in 0..=127; `shr` is arithmetic.
pub fn bitwise(op: &str, a: i128, b: i128) -> Result<i128, String> {
    match op.trim().to_ascii_lowercase().as_str() {
        "and" | "&" => Ok(a & b),
        "or" | "|" => Ok(a | b),
        "xor" | "^" => Ok(a ^ b),
        "not" | "~" => Ok(!a),
        "shl" | "<<" => {
            if !(0..=127).contains(&b) {
                return Err("shift amount must be 0..=127".to_string());
            }
            Ok(a << b)
        }
        "shr" | ">>" => {
            if !(0..=127).contains(&b) {
                return Err("shift amount must be 0..=127".to_string());
            }
            Ok(a >> b)
        }
        other => Err(format!("unknown op: {other}")),
    }
}

/* ================= Units ================= */

/// (category, [(unit, factor-to-base)]). Verbatim JS `UNITS` table.
static UNITS: &[(&str, &[(&str, f64)])] = &[
    (
        "Length",
        &[
            ("m", 1.0),
            ("km", 1000.0),
            ("cm", 0.01),
            ("mm", 0.001),
            ("mi", 1609.344),
            ("yd", 0.9144),
            ("ft", 0.3048),
            ("in", 0.0254),
            ("nmi", 1852.0),
            ("au", 149597870700.0),
            ("ly", 9460730472580800.0),
        ],
    ),
    (
        "Mass",
        &[
            ("kg", 1.0),
            ("g", 0.001),
            ("mg", 0.000001),
            ("lb", 0.45359237),
            ("oz", 0.028349523125),
            ("t", 1000.0),
            ("st", 6.35029318),
        ],
    ),
    (
        "Time",
        &[
            ("s", 1.0),
            ("ms", 0.001),
            ("min", 60.0),
            ("h", 3600.0),
            ("d", 86400.0),
            ("wk", 604800.0),
            ("yr", 31557600.0),
        ],
    ),
    (
        "Data",
        &[
            ("B", 1.0),
            ("KB", 1024.0),
            ("MB", 1048576.0),
            ("GB", 1073741824.0),
            ("TB", 1099511627776.0),
            ("b", 0.125),
            ("Kb", 128.0),
            ("Mb", 131072.0),
        ],
    ),
    (
        "Angle",
        &[
            ("deg", 1.0),
            ("rad", 57.29577951308232),
            ("grad", 0.9),
            ("turn", 360.0),
        ],
    ),
    (
        "Speed",
        &[
            ("m/s", 1.0),
            ("km/h", 0.2777777777777778),
            ("mph", 0.44704),
            ("ft/s", 0.3048),
            ("knot", 0.5144444444444445),
        ],
    ),
    (
        "Area",
        &[
            ("m²", 1.0),
            ("km²", 1000000.0),
            ("cm²", 0.0001),
            ("ft²", 0.09290304),
            ("in²", 0.00064516),
            ("acre", 4046.8564224),
            ("ha", 10000.0),
        ],
    ),
    (
        "Volume",
        &[
            ("L", 1.0),
            ("mL", 0.001),
            ("m³", 1000.0),
            ("gal", 3.785411784),
            ("qt", 0.946352946),
            ("pt", 0.473176473),
            ("fl oz", 0.0295735295625),
            ("cup", 0.24),
        ],
    ),
    (
        "Pressure",
        &[
            ("Pa", 1.0),
            ("kPa", 1000.0),
            ("bar", 100000.0),
            ("psi", 6894.757293168),
            ("atm", 101325.0),
            ("mmHg", 133.322387415),
        ],
    ),
    (
        "Energy",
        &[
            ("J", 1.0),
            ("kJ", 1000.0),
            ("cal", 4.184),
            ("kcal", 4184.0),
            ("Wh", 3600.0),
            ("kWh", 3600000.0),
            ("eV", 1.602176634e-19),
            ("BTU", 1055.05585262),
        ],
    ),
];

/// Aliases from the JS unit-arithmetic table, accepted by `convert_unit` too.
fn unit_alias(u: &str) -> &str {
    match u {
        "inch" => "in",
        "mile" => "mi",
        "sec" | "second" => "s",
        "hr" | "hour" => "h",
        "day" => "d",
        "meter" | "metre" => "m",
        "kilometer" | "kilometre" => "km",
        "centimeter" | "centimetre" => "cm",
        "millimeter" | "millimetre" => "mm",
        "gram" => "g",
        "kilogram" => "kg",
        "liter" | "litre" => "L",
        "minute" => "min",
        "foot" | "feet" => "ft",
        "yard" => "yd",
        "pound" => "lb",
        "ounce" => "oz",
        other => other,
    }
}

fn lookup_unit_exact(unit: &str) -> Option<(&'static str, f64)> {
    let unit = unit_alias(unit);
    for (cat, table) in UNITS {
        for (name, factor) in *table {
            if *name == unit {
                return Some((cat, *factor));
            }
        }
    }
    None
}

fn lookup_unit(unit: &str) -> Option<(&'static str, f64)> {
    let trimmed = unit.trim();
    // Plural forms ("miles", "hours", "meters") resolve via singular.
    lookup_unit_exact(trimmed)
        .or_else(|| trimmed.strip_suffix("es").and_then(lookup_unit_exact))
        .or_else(|| trimmed.strip_suffix('s').and_then(lookup_unit_exact))
}

fn is_temp_unit(u: &str) -> bool {
    matches!(u.trim(), "C" | "F" | "K" | "R")
}

fn temp_to_c(x: f64, from: &str) -> f64 {
    match from {
        "C" => x,
        "F" => (x - 32.0) * 5.0 / 9.0,
        "K" => x - 273.15,
        "R" => (x - 491.67) * 5.0 / 9.0,
        _ => f64::NAN,
    }
}

fn temp_from_c(x: f64, to: &str) -> f64 {
    match to {
        "C" => x,
        "F" => x * 9.0 / 5.0 + 32.0,
        "K" => x + 273.15,
        "R" => x * 9.0 / 5.0 + 491.67,
        _ => f64::NAN,
    }
}

/// Category ("dimension") of a unit, e.g. "Length", "Temperature".
pub fn unit_dimension(unit: &str) -> Result<&'static str, String> {
    if is_temp_unit(unit) {
        return Ok("Temperature");
    }
    lookup_unit(unit)
        .map(|(cat, _)| cat)
        .ok_or_else(|| format!("unknown unit: {unit}"))
}

/// All unit categories, JS `unitCategories` order (Temperature last).
pub fn unit_categories() -> Vec<&'static str> {
    let mut cats: Vec<&'static str> = UNITS.iter().map(|(c, _)| *c).collect();
    cats.push("Temperature");
    cats
}

/// Units in a category, JS `unitsIn` order.
pub fn units_in(cat: &str) -> Result<Vec<&'static str>, String> {
    if cat == "Temperature" {
        return Ok(vec!["C", "F", "K", "R"]);
    }
    for (c, table) in UNITS {
        if *c == cat {
            return Ok(table.iter().map(|(n, _)| *n).collect());
        }
    }
    Err(format!("unknown category: {cat}"))
}

/// Convert `value` between two units of the same category (temperature
/// included, with offsets). Fails closed on unknown units or a category
/// mismatch — the JS version took the category explicitly; here it is
/// inferred from the units and cross-category conversions are refused.
pub fn convert_unit(value: f64, from: &str, to: &str) -> Result<f64, String> {
    finite(value, "value")?;
    let from = from.trim();
    let to = to.trim();
    if is_temp_unit(from) || is_temp_unit(to) {
        if !(is_temp_unit(from) && is_temp_unit(to)) {
            return Err("unknown temperature unit".to_string());
        }
        return Ok(temp_from_c(temp_to_c(value, from), to));
    }
    let (cat_from, f_from) =
        lookup_unit(from).ok_or_else(|| format!("unknown unit: {from}"))?;
    let (cat_to, f_to) = lookup_unit(to).ok_or_else(|| format!("unknown unit: {to}"))?;
    if cat_from != cat_to {
        return Err(format!(
            "dimension mismatch: {from} is {cat_from}, {to} is {cat_to}"
        ));
    }
    Ok(value * f_from / f_to)
}

/* ================= Unit-aware arithmetic (JS unitCalc) ================= */
// Dimensions: [L, M, T, Th]. Verbatim JS `UA_UNITS` (factor to SI, dim vector).
static UA_UNITS: &[(&str, f64, [i32; 4])] = &[
    ("m", 1.0, [1, 0, 0, 0]),
    ("km", 1000.0, [1, 0, 0, 0]),
    ("cm", 0.01, [1, 0, 0, 0]),
    ("mm", 0.001, [1, 0, 0, 0]),
    ("ft", 0.3048, [1, 0, 0, 0]),
    ("inch", 0.0254, [1, 0, 0, 0]),
    ("in", 0.0254, [1, 0, 0, 0]),
    ("mi", 1609.344, [1, 0, 0, 0]),
    ("mile", 1609.344, [1, 0, 0, 0]),
    ("yd", 0.9144, [1, 0, 0, 0]),
    ("kg", 1.0, [0, 1, 0, 0]),
    ("g", 0.001, [0, 1, 0, 0]),
    ("lb", 0.45359237, [0, 1, 0, 0]),
    ("oz", 0.028349523125, [0, 1, 0, 0]),
    ("s", 1.0, [0, 0, 1, 0]),
    ("sec", 1.0, [0, 0, 1, 0]),
    ("min", 60.0, [0, 0, 1, 0]),
    ("hr", 3600.0, [0, 0, 1, 0]),
    ("h", 3600.0, [0, 0, 1, 0]), // alias beyond JS table (hr/hour)
    ("hour", 3600.0, [0, 0, 1, 0]),
    ("day", 86400.0, [0, 0, 1, 0]),
    ("N", 1.0, [1, 1, -2, 0]),
    ("J", 1.0, [2, 1, -2, 0]),
    ("W", 1.0, [2, 1, -3, 0]),
    ("Pa", 1.0, [-1, 1, -2, 0]),
    ("Hz", 1.0, [0, 0, -1, 0]),
    ("L", 0.001, [3, 0, 0, 0]),
    ("mL", 1e-6, [3, 0, 0, 0]),
    ("gal", 0.00378541, [3, 0, 0, 0]),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Quantity {
    /// Value in SI base units.
    pub value: f64,
    /// Dimension exponents [length, mass, time, temperature].
    pub dim: [i32; 4],
    /// Unit string as written / composed.
    pub unit: String,
}

fn ua_lookup(name: &str) -> Option<(f64, [i32; 4])> {
    UA_UNITS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, f, d)| (*f, *d))
}

/// Scan a JS-style number at the start of `s`: `[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?`.
/// Returns (value, bytes consumed).
fn scan_number(s: &str) -> Option<(f64, usize)> {
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut digits = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > start {
            i = j;
        }
    }
    s[..i].parse::<f64>().ok().map(|v| (v, i))
}

/// Parse one quantity: "5m", "3 ft", "9.8m/s^2", "2kg" (JS `parseUnitExpr`).
pub fn parse_unit_expr(src: &str) -> Result<Quantity, String> {
    let s = src.trim();
    let (val, used) = scan_number(s).ok_or_else(|| format!("bad quantity: {s}"))?;
    let ustr = s[used..].trim();
    if ustr.is_empty() {
        return Ok(Quantity {
            value: val,
            dim: [0, 0, 0, 0],
            unit: String::new(),
        });
    }
    if !ustr
        .chars()
        .all(|c| c.is_ascii_alphabetic() || c == '/' || c == '^' || c.is_ascii_digit())
    {
        return Err(format!("bad quantity: {s}"));
    }
    let mut factor = 1.0f64;
    let mut dim = [0i32; 4];
    for (pi, part) in ustr.split('/').enumerate() {
        let (name, pw_str) = match part.split_once('^') {
            Some((n, p)) => (n, Some(p)),
            None => (part, None),
        };
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphabetic()) {
            return Err(format!("bad unit: {part}"));
        }
        let (f, d) = ua_lookup(name).ok_or_else(|| format!("unknown unit: {name}"))?;
        let pw_mag: i32 = match pw_str {
            Some(p) => p.parse().map_err(|_| format!("bad unit: {part}"))?,
            None => 1,
        };
        let pw = pw_mag * if pi == 0 { 1 } else { -1 };
        factor *= f.powi(pw);
        for i in 0..4 {
            dim[i] += d[i] * pw;
        }
    }
    Ok(Quantity {
        value: val * factor,
        dim,
        unit: ustr.to_string(),
    })
}

#[derive(Debug, Clone)]
enum UaTok {
    Q(Quantity),
    Op(char),
}

/// Dimensional calculator (JS `unitCalc`): quantities with units combined by
/// + - * / ^ and parentheses, e.g. "3 km / 2 h", "2kg * 9.8m/s^2".
/// Addition/subtraction require equal dimensions; the exponent of `^` must
/// be dimensionless. Returns the raw SI quantity.
pub fn unit_calc(src: &str) -> Result<Quantity, String> {
    let s = src.trim();
    if s.is_empty() {
        return Err("empty".to_string());
    }
    let chars: Vec<char> = s.chars().collect();
    let mut toks: Vec<UaTok> = Vec::new();
    let mut i = 0usize; // char index
    let byte_at = |ci: usize| -> usize { chars[..ci].iter().map(|c| c.len_utf8()).sum() };
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        let prev_is_op_or_open = match toks.last() {
            None => true,
            Some(UaTok::Op('(')) => true,
            Some(UaTok::Op(_)) => true,
            Some(UaTok::Q(_)) => false,
        };
        if "+-*/()^".contains(c) && !(c == '-' && prev_is_op_or_open) {
            toks.push(UaTok::Op(c));
            i += 1;
            continue;
        }
        // quantity: number + optional unit (unit may contain /unit and ^n)
        let rest = &s[byte_at(i)..];
        let (_, used) = scan_number(rest)
            .ok_or_else(|| format!("parse error at: {}",
                rest.chars().take(10).collect::<String>()))?;
        let mut end = used;
        let rb = rest.as_bytes();
        let mut j = used;
        while j < rb.len() && (rb[j] as char).is_whitespace() {
            j += 1;
        }
        // unit: [a-zA-Z]+(\^\d+)?(\/[a-zA-Z]+(\^\d+)?)*
        let unit_start = j;
        let mut k = j;
        let scan_unit_part = |mut k: usize| -> usize {
            let start = k;
            while k < rb.len() && (rb[k] as char).is_ascii_alphabetic() {
                k += 1;
            }
            if k == start {
                return start;
            }
            if k < rb.len() && rb[k] == b'^' {
                let mut m = k + 1;
                while m < rb.len() && rb[m].is_ascii_digit() {
                    m += 1;
                }
                if m > k + 1 {
                    k = m;
                }
            }
            k
        };
        k = scan_unit_part(k);
        if k > unit_start {
            loop {
                if k < rb.len() && rb[k] == b'/' {
                    let after = scan_unit_part(k + 1);
                    if after > k + 1 {
                        k = after;
                        continue;
                    }
                }
                break;
            }
            end = k;
        }
        let qtext = &rest[..end];
        toks.push(UaTok::Q(parse_unit_expr(qtext)?));
        i += qtext.chars().count();
    }
    // shunting-yard to RPN (JS precedence, left-associative including ^)
    fn prec(c: char) -> i32 {
        match c {
            '+' | '-' => 1,
            '*' | '/' => 2,
            '^' => 3,
            _ => 0,
        }
    }
    let mut out: Vec<UaTok> = Vec::new();
    let mut ops: Vec<char> = Vec::new();
    for t in toks {
        match t {
            UaTok::Q(_) => out.push(t),
            UaTok::Op('(') => ops.push('('),
            UaTok::Op(')') => {
                loop {
                    match ops.pop() {
                        Some('(') => break,
                        Some(o) => out.push(UaTok::Op(o)),
                        None => return Err("bad expression: unmatched )".to_string()),
                    }
                }
            }
            UaTok::Op(o) => {
                while let Some(&top) = ops.last() {
                    if top != '(' && prec(top) >= prec(o) {
                        out.push(UaTok::Op(ops.pop().unwrap()));
                    } else {
                        break;
                    }
                }
                ops.push(o);
            }
        }
    }
    while let Some(o) = ops.pop() {
        if o == '(' {
            return Err("bad expression: unmatched (".to_string());
        }
        out.push(UaTok::Op(o));
    }
    let mut st: Vec<Quantity> = Vec::new();
    for t in out {
        match t {
            UaTok::Q(q) => st.push(q),
            UaTok::Op(o) => {
                let b = st.pop().ok_or("bad expression")?;
                let a = st.pop().ok_or("bad expression")?;
                let r = match o {
                    '+' | '-' => {
                        if a.dim != b.dim {
                            return Err(format!(
                                "dimension mismatch: cannot {}",
                                if o == '+' { "add" } else { "subtract" }
                            ));
                        }
                        Quantity {
                            value: if o == '+' {
                                a.value + b.value
                            } else {
                                a.value - b.value
                            },
                            dim: a.dim,
                            unit: a.unit.clone(),
                        }
                    }
                    '*' => Quantity {
                        value: a.value * b.value,
                        dim: [
                            a.dim[0] + b.dim[0],
                            a.dim[1] + b.dim[1],
                            a.dim[2] + b.dim[2],
                            a.dim[3] + b.dim[3],
                        ],
                        unit: if !a.unit.is_empty() && !b.unit.is_empty() {
                            format!("{}*{}", a.unit, b.unit)
                        } else if !a.unit.is_empty() {
                            a.unit.clone()
                        } else {
                            b.unit.clone()
                        },
                    },
                    '/' => {
                        if b.value == 0.0 {
                            return Err("division by zero".to_string());
                        }
                        Quantity {
                            value: a.value / b.value,
                            dim: [
                                a.dim[0] - b.dim[0],
                                a.dim[1] - b.dim[1],
                                a.dim[2] - b.dim[2],
                                a.dim[3] - b.dim[3],
                            ],
                            unit: if !a.unit.is_empty() && !b.unit.is_empty() {
                                format!("{}/{}", a.unit, b.unit)
                            } else if !a.unit.is_empty() {
                                a.unit.clone()
                            } else {
                                format!("1/{}", b.unit)
                            },
                        }
                    }
                    '^' => {
                        if b.dim != [0, 0, 0, 0] {
                            return Err("exponent must be dimensionless".to_string());
                        }
                        let e = b.value.round() as i32;
                        Quantity {
                            value: a.value.powf(b.value),
                            dim: [a.dim[0] * e, a.dim[1] * e, a.dim[2] * e, a.dim[3] * e],
                            unit: if a.unit.is_empty() {
                                String::new()
                            } else {
                                format!("{}^{}", a.unit, e)
                            },
                        }
                    }
                    _ => return Err("bad expression".to_string()),
                };
                st.push(r);
            }
        }
    }
    if st.len() != 1 {
        return Err("bad expression".to_string());
    }
    Ok(st.pop().unwrap())
}

/// JS `fmtUnit` scaling: pick a readable unit for an SI quantity.
/// Returns (scaled value, unit).
pub fn scale_unit(q: &Quantity) -> (f64, String) {
    let v = q.value;
    let dim = q.dim;
    let (out, unit): (f64, &str) = if dim == [1, 0, 0, 0] {
        if v.abs() >= 1000.0 {
            (v / 1000.0, "km")
        } else if v.abs() >= 1.0 {
            (v, "m")
        } else if v.abs() >= 0.01 {
            (v * 100.0, "cm")
        } else {
            (v * 1000.0, "mm")
        }
    } else if dim == [0, 1, 0, 0] {
        if v.abs() >= 1.0 {
            (v, "kg")
        } else {
            (v * 1000.0, "g")
        }
    } else if dim == [0, 0, 1, 0] {
        if v.abs() >= 3600.0 {
            (v / 3600.0, "hr")
        } else if v.abs() >= 60.0 {
            (v / 60.0, "min")
        } else {
            (v, "s")
        }
    } else if dim == [1, 1, -2, 0] {
        (v, "N")
    } else if dim == [2, 1, -2, 0] {
        (v, "J")
    } else if dim == [2, 1, -3, 0] {
        (v, "W")
    } else if dim == [0, 0, -1, 0] {
        (v, "Hz")
    } else if dim == [1, 0, -1, 0] {
        if v.abs() >= 10.0 {
            (v * 3.6, "km/h")
        } else {
            (v, "m/s")
        }
    } else if dim == [1, 0, -2, 0] {
        (v, "m/s^2")
    } else if dim == [3, 0, 0, 0] {
        if v.abs() >= 1.0 {
            (v, "m^3")
        } else {
            (v * 1000.0, "L")
        }
    } else {
        (v, q.unit.as_str())
    };
    (out, unit.to_string())
}

/// JS `fmtUnit`: "value unit" string with 8-significant-digit trimming.
pub fn format_unit(q: &Quantity) -> String {
    let (out, unit) = scale_unit(q);
    let sv = if out.abs() >= 1e-4 && out.abs() < 1e10 {
        trim_sig(out, 8)
    } else {
        format!("{out:.4e}")
    };
    if unit.is_empty() {
        sv
    } else {
        format!("{sv} {unit}")
    }
}

/// Evaluate a dimensional expression and return (value, unit) in the
/// readable scaled unit, e.g. "3 km / 2 h" -> (1.5, "km/h")... note the JS
/// scaler only switches speed to km/h at >= 10 m/s, so this yields m/s.
pub fn eval_unit_expression(expr: &str) -> Result<(f64, String), String> {
    let q = unit_calc(expr)?;
    Ok(scale_unit(&q))
}

/// Format with `prec` significant digits, trailing zeros trimmed
/// (JS `String(parseFloat(x.toPrecision(prec)))`).
fn trim_sig(x: f64, prec: usize) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    let exp = x.abs().log10().floor() as i32;
    let decimals = (prec as i32 - 1 - exp).max(0) as usize;
    let s = format!("{x:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/* ================= Matrix ================= */

pub type Matrix = Vec<Vec<f64>>;

fn check_matrix(m: &Matrix) -> Result<(usize, usize), String> {
    if m.is_empty() || m[0].is_empty() {
        return Err("empty matrix".to_string());
    }
    let cols = m[0].len();
    for row in m {
        if row.len() != cols {
            return Err("ragged matrix".to_string());
        }
        for x in row {
            finite(*x, "matrix entry")?;
        }
    }
    Ok((m.len(), cols))
}

fn check_same(a: &Matrix, b: &Matrix) -> Result<(), String> {
    let (ra, ca) = check_matrix(a)?;
    let (rb, cb) = check_matrix(b)?;
    if ra != rb || ca != cb {
        return Err("dimension mismatch".to_string());
    }
    Ok(())
}

fn check_square(m: &Matrix) -> Result<usize, String> {
    let (r, c) = check_matrix(m)?;
    if r != c {
        return Err("needs square matrix".to_string());
    }
    Ok(r)
}

pub fn matrix_add(a: &Matrix, b: &Matrix) -> Result<Matrix, String> {
    check_same(a, b)?;
    Ok(a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x + y).collect())
        .collect())
}

pub fn matrix_sub(a: &Matrix, b: &Matrix) -> Result<Matrix, String> {
    check_same(a, b)?;
    Ok(a.iter()
        .zip(b)
        .map(|(ra, rb)| ra.iter().zip(rb).map(|(x, y)| x - y).collect())
        .collect())
}

pub fn matrix_mul(a: &Matrix, b: &Matrix) -> Result<Matrix, String> {
    let (n, ka) = check_matrix(a)?;
    let (kb, m) = check_matrix(b)?;
    if ka != kb {
        return Err("dimension mismatch for multiply".to_string());
    }
    let mut c = vec![vec![0.0; m]; n];
    for i in 0..n {
        for j in 0..m {
            let mut s = 0.0;
            for t in 0..kb {
                s += a[i][t] * b[t][j];
            }
            c[i][j] = s;
        }
    }
    Ok(c)
}

pub fn matrix_transpose(m: &Matrix) -> Result<Matrix, String> {
    let (r, c) = check_matrix(m)?;
    Ok((0..c).map(|j| (0..r).map(|i| m[i][j]).collect()).collect())
}

/// Determinant via Gaussian elimination with partial pivoting (JS `mDet`;
/// pivot below 1e-12 in magnitude means singular, determinant 0).
pub fn matrix_determinant(m: &Matrix) -> Result<f64, String> {
    let n = check_square(m)?;
    let mut a = m.clone();
    let mut d = 1.0f64;
    for c in 0..n {
        let mut piv = c;
        for r in c + 1..n {
            if a[r][c].abs() > a[piv][c].abs() {
                piv = r;
            }
        }
        if a[piv][c].abs() < 1e-12 {
            return Ok(0.0);
        }
        if piv != c {
            a.swap(c, piv);
            d = -d;
        }
        d *= a[c][c];
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            for k in c..n {
                a[r][k] -= f * a[c][k];
            }
        }
    }
    Ok(d)
}

/// Inverse via Gauss–Jordan with partial pivoting (JS `mInv`).
pub fn matrix_inverse(m: &Matrix) -> Result<Matrix, String> {
    let n = check_square(m)?;
    let mut a: Matrix = m
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { 1.0 } else { 0.0 }));
            r
        })
        .collect();
    for c in 0..n {
        let mut piv = c;
        for r in c + 1..n {
            if a[r][c].abs() > a[piv][c].abs() {
                piv = r;
            }
        }
        if a[piv][c].abs() < 1e-12 {
            return Err("singular matrix (no inverse)".to_string());
        }
        a.swap(c, piv);
        let div = a[c][c];
        for k in 0..2 * n {
            a[c][k] /= div;
        }
        for r in 0..n {
            if r == c {
                continue;
            }
            let f = a[r][c];
            for k in 0..2 * n {
                a[r][k] -= f * a[c][k];
            }
        }
    }
    Ok(a.into_iter().map(|r| r[n..].to_vec()).collect())
}

/// Solve A x = b by Gaussian elimination with partial pivoting
/// (JS `solveLinear`, used by polyFit; pivot < 1e-300 is singular there —
/// here 1e-12 to fail closed on near-singular systems like the rest).
pub fn solve_linear(a: &Matrix, b: &[f64]) -> Result<Vec<f64>, String> {
    let n = check_square(a)?;
    if b.len() != n {
        return Err("dimension mismatch".to_string());
    }
    for x in b {
        finite(*x, "rhs entry")?;
    }
    let mut m: Matrix = a
        .iter()
        .zip(b)
        .map(|(row, bi)| {
            let mut r = row.clone();
            r.push(*bi);
            r
        })
        .collect();
    for c in 0..n {
        let mut piv = c;
        for r in c + 1..n {
            if m[r][c].abs() > m[piv][c].abs() {
                piv = r;
            }
        }
        if m[piv][c].abs() < 1e-12 {
            return Err("singular (collinear?)".to_string());
        }
        m.swap(c, piv);
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            for k in c..=n {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = m[i][n];
        for j in i + 1..n {
            s -= m[i][j] * x[j];
        }
        x[i] = s / m[i][i];
    }
    Ok(x)
}

/* ================= Statistics ================= */

/// Parse a list of numbers separated by commas/semicolons/whitespace (JS `parseList`).
pub fn parse_list(s: &str) -> Result<Vec<f64>, String> {
    let mut xs = Vec::new();
    for tok in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        let v: f64 = tok
            .parse()
            .map_err(|_| "could not parse all values as numbers".to_string())?;
        xs.push(finite(v, "value")?);
    }
    if xs.is_empty() {
        return Err("enter numbers separated by commas or spaces".to_string());
    }
    Ok(xs)
}

fn check_data(xs: &[f64]) -> Result<(), String> {
    if xs.is_empty() {
        return Err("empty data set".to_string());
    }
    for x in xs {
        finite(*x, "value")?;
    }
    Ok(())
}

pub fn stats_sum(xs: &[f64]) -> Result<f64, String> {
    check_data(xs)?;
    Ok(xs.iter().sum())
}

pub fn stats_mean(xs: &[f64]) -> Result<f64, String> {
    Ok(stats_sum(xs)? / xs.len() as f64)
}

pub fn stats_min(xs: &[f64]) -> Result<f64, String> {
    check_data(xs)?;
    Ok(xs.iter().cloned().fold(f64::INFINITY, f64::min))
}

pub fn stats_max(xs: &[f64]) -> Result<f64, String> {
    check_data(xs)?;
    Ok(xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
}

pub fn stats_median(xs: &[f64]) -> Result<f64, String> {
    check_data(xs)?;
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len();
    Ok(if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    })
}

/// Modes, sorted ascending. Empty when every value is distinct (JS `sMode`).
pub fn stats_mode(xs: &[f64]) -> Result<Vec<f64>, String> {
    check_data(xs)?;
    let mut sorted = xs.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut best = 0usize;
    let mut modes: Vec<f64> = Vec::new();
    let mut run_val = sorted[0];
    let mut run_len = 0usize;
    for (idx, x) in sorted.iter().enumerate() {
        if idx == 0 || *x != run_val {
            run_val = *x;
            run_len = 1;
        } else {
            run_len += 1;
        }
        let last_of_run = idx + 1 == sorted.len() || sorted[idx + 1] != run_val;
        if last_of_run {
            if run_len > best {
                best = run_len;
                modes = vec![run_val];
            } else if run_len == best {
                modes.push(run_val);
            }
        }
    }
    if best == 1 && modes.len() == xs.len() {
        return Ok(Vec::new());
    }
    Ok(modes)
}

/// Population variance (JS `sVarP`).
pub fn stats_variance_population(xs: &[f64]) -> Result<f64, String> {
    let m = stats_mean(xs)?;
    Ok(xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64)
}

/// Sample variance (JS `sVarS`, needs >= 2 values).
pub fn stats_variance_sample(xs: &[f64]) -> Result<f64, String> {
    check_data(xs)?;
    if xs.len() < 2 {
        return Err("need at least 2 values for sample variance".to_string());
    }
    let m = stats_mean(xs)?;
    Ok(xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64)
}

pub fn stats_std_population(xs: &[f64]) -> Result<f64, String> {
    Ok(stats_variance_population(xs)?.sqrt())
}

pub fn stats_std_sample(xs: &[f64]) -> Result<f64, String> {
    Ok(stats_variance_sample(xs)?.sqrt())
}

/* ================= Solvers ================= */

/// Roots of a x^2 + b x + c = 0 as (real, imag) pairs. Two real roots,
/// one double root, or a complex-conjugate pair (JS `solveQuad`).
pub fn solve_quadratic(a: f64, b: f64, c: f64) -> Result<Vec<(f64, f64)>, String> {
    finite(a + b + c, "coefficients")?;
    if a == 0.0 {
        return Err("not quadratic (a = 0)".to_string());
    }
    let d = b * b - 4.0 * a * c;
    if d > 0.0 {
        let s = d.sqrt();
        Ok(vec![
            ((-b + s) / (2.0 * a), 0.0),
            ((-b - s) / (2.0 * a), 0.0),
        ])
    } else if d == 0.0 {
        Ok(vec![(-b / (2.0 * a), 0.0)])
    } else {
        let re = -b / (2.0 * a);
        let im = (-d).sqrt() / (2.0 * a).abs();
        Ok(vec![(re, im), (re, -im)])
    }
}

/// Solve a x + b = c.
pub fn solve_linear_eq(a: f64, b: f64, c: f64) -> Result<f64, String> {
    finite(a + b + c, "coefficients")?;
    if a == 0.0 {
        return Err("no unique solution (a = 0)".to_string());
    }
    Ok((c - b) / a)
}

/// Solve a1 x + b1 y = c1, a2 x + b2 y = c2 (JS `solveLin2`).
pub fn solve_lin2(
    a1: f64,
    b1: f64,
    c1: f64,
    a2: f64,
    b2: f64,
    c2: f64,
) -> Result<(f64, f64), String> {
    let d = a1 * b2 - a2 * b1;
    if d.abs() < 1e-12 {
        return Err("no unique solution (parallel or coincident)".to_string());
    }
    Ok(((c1 * b2 - c2 * b1) / d, (a1 * c2 - a2 * c1) / d))
}

/// Solve a 3x3 system given row-major coefficients and RHS (JS `solveLin3`,
/// via matrix inverse).
#[allow(clippy::too_many_arguments)]
pub fn solve_lin3(
    m11: f64,
    m12: f64,
    m13: f64,
    c1: f64,
    m21: f64,
    m22: f64,
    m23: f64,
    c2: f64,
    m31: f64,
    m32: f64,
    m33: f64,
    c3: f64,
) -> Result<(f64, f64, f64), String> {
    let inv = matrix_inverse(&vec![
        vec![m11, m12, m13],
        vec![m21, m22, m23],
        vec![m31, m32, m33],
    ])?;
    let c = [c1, c2, c3];
    let dot = |row: &[f64]| row[0] * c[0] + row[1] * c[1] + row[2] * c[2];
    Ok((dot(&inv[0]), dot(&inv[1]), dot(&inv[2])))
}

/* ================= Numerical methods ================= */

/// Central-difference derivative, h = 6e-6 * max(1, |x|) (JS `numDeriv`).
pub fn numeric_derivative(f: impl Fn(f64) -> f64, x: f64) -> Result<f64, String> {
    finite(x, "point")?;
    let h = 6e-6 * 1.0f64.max(x.abs());
    let fp = f(x + h);
    let fm = f(x - h);
    if !fp.is_finite() || !fm.is_finite() {
        return Err("function not finite near x".to_string());
    }
    Ok((fp - fm) / (2.0 * h))
}

/// Adaptive Simpson integral, tol 1e-10, depth 20 (JS `numInteg`).
pub fn numeric_integral(f: impl Fn(f64) -> f64, a: f64, b: f64) -> Result<f64, String> {
    finite(a + b, "bounds")?;
    if a == b {
        return Ok(0.0);
    }
    let (a, b, flip) = if a > b { (b, a, true) } else { (a, b, false) };
    fn simp(fa: f64, fm: f64, fb: f64, h: f64) -> f64 {
        h / 6.0 * (fa + 4.0 * fm + fb)
    }
    fn rec(
        f: &dyn Fn(f64) -> f64,
        fa: f64,
        fm: f64,
        fb: f64,
        a: f64,
        b: f64,
        whole: f64,
        tol: f64,
        depth: i32,
    ) -> Result<f64, String> {
        let m = (a + b) / 2.0;
        let lm = (a + m) / 2.0;
        let rm = (m + b) / 2.0;
        let flm = f(lm);
        let frm = f(rm);
        if !flm.is_finite() || !frm.is_finite() {
            return Err("function not finite in interval".to_string());
        }
        let left = simp(fa, flm, fm, m - a);
        let right = simp(fm, frm, fb, b - m);
        let delta = left + right - whole;
        if depth <= 0 || delta.abs() < 15.0 * tol {
            return Ok(left + right + delta / 15.0);
        }
        Ok(rec(f, fa, flm, fm, a, m, left, tol / 2.0, depth - 1)?
            + rec(f, fm, frm, fb, m, b, right, tol / 2.0, depth - 1)?)
    }
    let fa = f(a);
    let fb = f(b);
    let m0 = (a + b) / 2.0;
    let fm = f(m0);
    if !fa.is_finite() || !fb.is_finite() || !fm.is_finite() {
        return Err("function not finite at bounds".to_string());
    }
    let r = rec(&f, fa, fm, fb, a, b, simp(fa, fm, fb, b - a), 1e-10, 20)?;
    Ok(if flip { -r } else { r })
}

/// Bisection root finder on a sign-change bracket (JS `findRoot`).
pub fn find_root_bisection(f: impl Fn(f64) -> f64, a: f64, b: f64) -> Result<f64, String> {
    let (mut a, mut b) = (a, b);
    let mut fa = f(a);
    let fb = f(b);
    if !fa.is_finite() || !fb.is_finite() {
        return Err("function not finite at bracket ends".to_string());
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if fa * fb > 0.0 {
        return Err("no sign change: f(a) and f(b) have the same sign".to_string());
    }
    for _ in 0..200 {
        let m = (a + b) / 2.0;
        let fm = f(m);
        if !fm.is_finite() {
            return Err("function not finite inside bracket".to_string());
        }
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

/// Newton root finder from an initial guess, numeric derivative.
/// (The JS engine's root finder is bracketed bisection, above; this is the
/// Newton variant the API asks for, same tolerances spirit.)
pub fn numeric_root(f: impl Fn(f64) -> f64, x0: f64) -> Result<f64, String> {
    finite(x0, "initial guess")?;
    let mut x = x0;
    for _ in 0..100 {
        let fx = f(x);
        if !fx.is_finite() {
            return Err("function not finite during iteration".to_string());
        }
        if fx.abs() < 1e-13 {
            return Ok(x);
        }
        let d = numeric_derivative(&f, x)?;
        if d.abs() < 1e-300 {
            return Err("derivative vanished (no Newton step)".to_string());
        }
        let step = fx / d;
        x -= step;
        if !x.is_finite() {
            return Err("diverged".to_string());
        }
        if step.abs() < 1e-14 * 1.0f64.max(x.abs()) {
            return Ok(x);
        }
    }
    if f(x).abs() < 1e-9 {
        Ok(x)
    } else {
        Err("no convergence in 100 iterations".to_string())
    }
}

/// Sum f(n) for n in n1..=n2 (JS `sigmaSum`, range capped at 1e7).
pub fn sigma_sum(f: impl Fn(i64) -> f64, n1: i64, n2: i64) -> Result<f64, String> {
    if n2 < n1 {
        return Err("upper bound < lower bound".to_string());
    }
    if n2 - n1 > 10_000_000 {
        return Err("range too large".to_string());
    }
    let mut s = 0.0;
    for n in n1..=n2 {
        let v = f(n);
        if !v.is_finite() {
            return Err(format!("non-finite term at n={n}"));
        }
        s += v;
    }
    Ok(s)
}

/// Numeric two-sided limit (JS `numLimit`): sample h = 10^-k, k=2..=8 from
/// both sides; refuse if the sides disagree.
pub fn numeric_limit(f: impl Fn(f64) -> f64, a: f64) -> Result<f64, String> {
    finite(a, "point")?;
    let side = |dir: f64| -> Result<f64, String> {
        let mut prev = f(a + dir * 0.1);
        for k in 2..=8 {
            let h = dir * 10f64.powi(-k);
            let v = f(a + h);
            if !v.is_finite() {
                return Err("not finite near a".to_string());
            }
            prev = v;
        }
        Ok(prev)
    };
    let l = side(-1.0)?;
    let r = side(1.0)?;
    if (l - r).abs() > 1e-6 * 1.0f64.max(l.abs()).max(r.abs()) {
        return Err("left and right limits disagree".to_string());
    }
    Ok((l + r) / 2.0)
}

/// Double integral over a rectangle, composite Simpson n=200 each axis
/// (JS `doubleInteg`).
pub fn double_integral(
    f: impl Fn(f64, f64) -> f64,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
) -> Result<f64, String> {
    finite(x0 + x1 + y0 + y1, "bounds")?;
    let inner = |y: f64| -> f64 {
        let n = 200usize;
        let h = (x1 - x0) / n as f64;
        let mut s = f(x0, y) + f(x1, y);
        for i in 1..n {
            s += f(x0 + i as f64 * h, y) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        s * h / 3.0
    };
    let n = 200usize;
    let h = (y1 - y0) / n as f64;
    let mut s = inner(y0) + inner(y1);
    for j in 1..n {
        s += inner(y0 + j as f64 * h) * if j % 2 == 1 { 4.0 } else { 2.0 };
    }
    let r = s * h / 3.0;
    finite(r, "integral (function not finite in rectangle?)")
}

/// RK4 ODE solver: dy/dx = f(x, y) from (x0, y0) to x1 in n steps
/// (JS `rk4`, default 200, max 10000). Returns all points including start.
pub fn rk4(
    f: impl Fn(f64, f64) -> f64,
    x0: f64,
    y0: f64,
    x1: f64,
    n: usize,
) -> Result<Vec<(f64, f64)>, String> {
    let n = if n == 0 { 200 } else { n };
    if n > 10000 {
        return Err("steps must be 1..10000".to_string());
    }
    finite(x0 + y0 + x1, "initial conditions")?;
    let h = (x1 - x0) / n as f64;
    let (mut x, mut y) = (x0, y0);
    let mut pts = vec![(x, y)];
    for _ in 0..n {
        let k1 = f(x, y);
        let k2 = f(x + h / 2.0, y + h * k1 / 2.0);
        let k3 = f(x + h / 2.0, y + h * k2 / 2.0);
        let k4 = f(x + h, y + h * k3);
        if ![k1, k2, k3, k4].iter().all(|k| k.is_finite()) {
            return Err("solution blew up (non-finite)".to_string());
        }
        y += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        x += h;
        pts.push((x, y));
    }
    Ok(pts)
}

/* ================= Number theory ================= */

fn add_mod(a: u128, b: u128, m: u128) -> u128 {
    // a, b < m <= i128::MAX, so a + b fits u128.
    let s = a + b;
    if s >= m {
        s - m
    } else {
        s
    }
}

fn mul_mod(a: u128, b: u128, m: u128) -> u128 {
    // Binary method; exact for any m <= i128::MAX (JS used BigInt).
    let mut result = 0u128;
    let mut a = a % m;
    let mut b = b;
    while b > 0 {
        if b & 1 == 1 {
            result = add_mod(result, a, m);
        }
        a = add_mod(a, a, m);
        b >>= 1;
    }
    result
}

/// (base^exp) mod modulus, JS `modPow` (BigInt there; i128 here).
/// Negative bases are reduced into [0, modulus).
pub fn mod_pow(base: i128, exp: i128, modulus: i128) -> Result<i128, String> {
    if modulus <= 0 {
        return Err("modulus must be positive".to_string());
    }
    if exp < 0 {
        return Err("exponent must be non-negative".to_string());
    }
    if modulus == 1 {
        return Ok(0);
    }
    let m = modulus as u128;
    let mut b = ((base % modulus) + modulus) % modulus;
    let mut e = exp as u128;
    let mut r: u128 = 1;
    let mut bb = b as u128;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, bb, m);
        }
        bb = mul_mod(bb, bb, m);
        e >>= 1;
    }
    let _ = &mut b;
    Ok(r as i128)
}

/// Miller–Rabin primality (JS `isPrime`: small-prime trial division, then
/// bases 2, 7, 61 — deterministic below 2^32; extended here with the first
/// primes as extra bases, deterministic far beyond JS Number range).
pub fn is_prime(n: i128) -> bool {
    if n < 2 {
        return false;
    }
    let small: [i128; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in small {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    for a in small {
        let a = a % n;
        if a == 0 {
            continue;
        }
        let mut x = mod_pow(a, d, n).unwrap_or(0);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut cont = false;
        for _ in 1..s {
            x = mul_mod(x as u128, x as u128, n as u128) as i128;
            if x == n - 1 {
                cont = true;
                break;
            }
        }
        if !cont {
            return false;
        }
    }
    true
}

/// Prime factorization with multiplicity, ascending (JS `primeFactors`,
/// limit 1e12).
pub fn prime_factors(n: i128) -> Result<Vec<i128>, String> {
    if n < 2 {
        return Err("needs integer >= 2".to_string());
    }
    if n > 1_000_000_000_000 {
        return Err("too large (limit 1e12)".to_string());
    }
    let mut n = n;
    let mut f = Vec::new();
    let mut d: i128 = 2;
    while d * d <= n {
        while n % d == 0 {
            f.push(d);
            n /= d;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if n > 1 {
        f.push(n);
    }
    Ok(f)
}

/// Modular inverse via extended Euclid (JS `modInv`).
pub fn mod_inv(a: i128, m: i128) -> Result<i128, String> {
    if m <= 0 {
        return Err("modulus must be positive".to_string());
    }
    let a = ((a % m) + m) % m;
    let (mut t, mut nt) = (0i128, 1i128);
    let (mut r, mut nr) = (m, a);
    while nr != 0 {
        let q = r / nr;
        let tmp = nt;
        nt = t - q * nt;
        t = tmp;
        let tmp = nr;
        nr = r - q * nr;
        r = tmp;
    }
    if r != 1 {
        return Err("no inverse (not coprime)".to_string());
    }
    Ok(((t % m) + m) % m)
}

/// Euler's totient (JS `totient`).
pub fn totient(n: i128) -> Result<i128, String> {
    if n < 1 {
        return Err("needs positive integer".to_string());
    }
    let mut r = n;
    let mut nn = n;
    let mut p: i128 = 2;
    while p * p <= nn {
        if nn % p == 0 {
            while nn % p == 0 {
                nn /= p;
            }
            r -= r / p;
        }
        p += if p == 2 { 1 } else { 2 };
    }
    if nn > 1 {
        r -= r / nn;
    }
    Ok(r)
}

/// n-th prime, 1-indexed, n <= 1_000_000 (JS `nthPrime`, sieve).
pub fn nth_prime(n: u64) -> Result<u64, String> {
    if n < 1 || n > 1_000_000 {
        return Err("n must be 1..1000000".to_string());
    }
    if n <= 6 {
        return Ok([2, 3, 5, 7, 11, 13][(n - 1) as usize]);
    }
    let nf = n as f64;
    let ub = (nf * (nf.ln() + nf.ln().ln())).ceil() as usize + 10;
    let mut sieve = vec![false; ub + 1];
    let mut count = 0u64;
    for i in 2..=ub {
        if !sieve[i] {
            count += 1;
            if count == n {
                return Ok(i as u64);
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

/// Prime-counting function pi(x), x <= 1e8 (JS `primePi`, sieve).
pub fn prime_pi(x: u64) -> Result<u64, String> {
    if x < 2 {
        return Ok(0);
    }
    if x > 100_000_000 {
        return Err("x too large (max 1e8)".to_string());
    }
    let x = x as usize;
    let mut sieve = vec![false; x + 1];
    let mut count = 0u64;
    for i in 2..=x {
        if !sieve[i] {
            count += 1;
            if i * i <= x {
                let mut j = i * i;
                while j <= x {
                    sieve[j] = true;
                    j += i;
                }
            }
        }
    }
    Ok(count)
}

/* ================= Regression & fractions ================= */

/// Least-squares line: (slope, intercept, r^2) (JS `linReg`).
pub fn linear_regression(pairs: &[(f64, f64)]) -> Result<(f64, f64, f64), String> {
    let n = pairs.len();
    if n < 2 {
        return Err("need at least 2 points".to_string());
    }
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (px, py) in pairs {
        finite(px + py, "point")?;
        sx += px;
        sy += py;
        sxx += px * px;
        sxy += px * py;
    }
    let nf = n as f64;
    let denom = nf * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        return Err("undefined slope (vertical line)".to_string());
    }
    let m = (nf * sxy - sx * sy) / denom;
    let b = (sy - m * sx) / nf;
    let ym = sy / nf;
    let (mut ss_tot, mut ss_res) = (0.0, 0.0);
    for (px, py) in pairs {
        let d = py - ym;
        ss_tot += d * d;
        let r = py - (m * px + b);
        ss_res += r * r;
    }
    Ok((m, b, if ss_tot == 0.0 { 1.0 } else { 1.0 - ss_res / ss_tot }))
}

fn r2_of(pairs: &[(f64, f64)], predict: impl Fn(f64) -> f64) -> f64 {
    let n = pairs.len() as f64;
    let ymean = pairs.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut ss_t, mut ss_r) = (0.0, 0.0);
    for p in pairs {
        let yh = predict(p.0);
        ss_t += (p.1 - ymean) * (p.1 - ymean);
        ss_r += (p.1 - yh) * (p.1 - yh);
    }
    if ss_t < 1e-300 {
        1.0
    } else {
        1.0 - ss_r / ss_t
    }
}

/// Polynomial least-squares fit (JS `polyFit`, normal equations).
/// Returns (coefficients ascending: c0 + c1 x + ... , r^2).
pub fn fit_polynomial(xs: &[f64], ys: &[f64], degree: usize) -> Result<(Vec<f64>, f64), String> {
    if xs.len() != ys.len() {
        return Err("dimension mismatch".to_string());
    }
    let pairs: Vec<(f64, f64)> = xs.iter().cloned().zip(ys.iter().cloned()).collect();
    poly_fit(&pairs, degree)
}

/// JS `polyFit` on point pairs.
pub fn poly_fit(pairs: &[(f64, f64)], degree: usize) -> Result<(Vec<f64>, f64), String> {
    if pairs.len() < degree + 1 {
        return Err(format!("need ≥{} points", degree + 1));
    }
    for (x, y) in pairs {
        finite(x + y, "point")?;
    }
    let m = degree + 1;
    let mut a = vec![vec![0.0; m]; m];
    let mut b = vec![0.0; m];
    for (x, y) in pairs {
        for i in 0..m {
            for j in 0..m {
                a[i][j] += x.powi((i + j) as i32);
            }
            b[i] += y * x.powi(i as i32);
        }
    }
    let c = solve_linear(&a, &b)?;
    let r2 = r2_of(pairs, |x| {
        c.iter()
            .enumerate()
            .map(|(i, ci)| ci * x.powi(i as i32))
            .sum()
    });
    Ok((c, r2))
}

/// Exponential fit y = a e^(b x) (JS `expFit`). Returns (a, b, r^2).
pub fn fit_exponential(xs: &[f64], ys: &[f64]) -> Result<(f64, f64, f64), String> {
    if xs.len() != ys.len() {
        return Err("dimension mismatch".to_string());
    }
    let pairs: Vec<(f64, f64)> = xs.iter().cloned().zip(ys.iter().cloned()).collect();
    exp_fit(&pairs)
}

pub fn exp_fit(pairs: &[(f64, f64)]) -> Result<(f64, f64, f64), String> {
    let lp: Vec<(f64, f64)> = pairs
        .iter()
        .filter(|p| p.1 > 0.0)
        .map(|p| (p.0, p.1.ln()))
        .collect();
    if lp.len() < 2 {
        return Err("need ≥2 points with y>0".to_string());
    }
    let (m, b, _) = linear_regression(&lp)?;
    let (a, bb) = (b.exp(), m);
    let r2 = r2_of(pairs, |x| a * (bb * x).exp());
    Ok((a, bb, r2))
}

/// Power fit y = a x^b (JS `powerFit`). Returns (a, b, r^2).
pub fn fit_power(xs: &[f64], ys: &[f64]) -> Result<(f64, f64, f64), String> {
    if xs.len() != ys.len() {
        return Err("dimension mismatch".to_string());
    }
    let pairs: Vec<(f64, f64)> = xs.iter().cloned().zip(ys.iter().cloned()).collect();
    power_fit(&pairs)
}

pub fn power_fit(pairs: &[(f64, f64)]) -> Result<(f64, f64, f64), String> {
    let lp: Vec<(f64, f64)> = pairs
        .iter()
        .filter(|p| p.0 > 0.0 && p.1 > 0.0)
        .map(|p| (p.0.ln(), p.1.ln()))
        .collect();
    if lp.len() < 2 {
        return Err("need ≥2 points with x>0,y>0".to_string());
    }
    let (m, b, _) = linear_regression(&lp)?;
    let (a, bb) = (b.exp(), m);
    let r2 = r2_of(pairs, |x| a * x.powf(bb));
    Ok((a, bb, r2))
}

/// Best rational approximation with denominator <= max_den (JS `toFraction`
/// continued-fraction convergents), as an exact Rational.
pub fn fraction_approx(x: f64, max_den: i128) -> Result<Rational, String> {
    finite(x, "value")?;
    if max_den < 1 {
        return Err("max_den must be positive".to_string());
    }
    let neg = x < 0.0;
    let x = x.abs();
    let (mut h1, mut h2) = (1.0f64, 0.0f64);
    let (mut k1, mut k2) = (0.0f64, 1.0f64);
    let mut b = x;
    let (mut bh, mut bk) = (x.round(), 1.0f64);
    for _ in 0..64 {
        let a = b.floor();
        let h = a * h1 + h2;
        let k = a * k1 + k2;
        if k > max_den as f64 || !b.is_finite() {
            break;
        }
        bh = h;
        bk = k;
        if (x - h / k).abs() < 1e-12 {
            break;
        }
        h2 = h1;
        h1 = h;
        k2 = k1;
        k1 = k;
        b = 1.0 / (b - a);
    }
    let num = bh as i128;
    Ok(Rational {
        num: if neg { -num } else { num },
        den: bk as i128,
    })
}

/// Continued fraction expansion: (terms, convergents) (JS `contFrac`).
pub fn continued_fraction(x: f64, max_terms: usize) -> Result<(Vec<i128>, Vec<f64>), String> {
    finite(x, "value")?;
    let max_terms = if max_terms == 0 { 20 } else { max_terms };
    let mut terms: Vec<i128> = Vec::new();
    let mut v = x;
    for _ in 0..max_terms {
        let a = (v + 1e-12).floor();
        terms.push(a as i128);
        let f = v - a;
        if f < 1e-12 {
            break;
        }
        v = 1.0 / f;
        if !v.is_finite() {
            break;
        }
    }
    let mut conv = Vec::new();
    let (mut pn2, mut pn1) = (0.0f64, 1.0f64);
    let (mut qn2, mut qn1) = (1.0f64, 0.0f64);
    for a in &terms {
        let pn = *a as f64 * pn1 + pn2;
        let qn = *a as f64 * qn1 + qn2;
        conv.push(pn / qn);
        pn2 = pn1;
        pn1 = pn;
        qn2 = qn1;
        qn1 = qn;
    }
    Ok((terms, conv))
}

/* ================= Complex numbers ================= */

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }
    pub fn add(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }
    pub fn sub(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }
    pub fn mul(self, o: Complex) -> Complex {
        Complex::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    pub fn div(self, o: Complex) -> Result<Complex, String> {
        let d = o.re * o.re + o.im * o.im;
        if d == 0.0 {
            return Err("complex division by zero".to_string());
        }
        Ok(Complex::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        ))
    }
    pub fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
    pub fn conj(self) -> Complex {
        Complex::new(self.re, -self.im)
    }
    /// Magnitude (JS `cMag`).
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    /// Argument in radians, (-pi, pi] (JS `cArg`).
    pub fn arg(self) -> f64 {
        // Normalize -0.0 imaginary part so principal-branch log/sqrt of a
        // negative real give +pi (JS atan2(-0, -x) = -pi is a quirk).
        let im = if self.im == 0.0 { 0.0 } else { self.im };
        im.atan2(self.re)
    }
    /// Integer power by squaring (JS `cPow`).
    pub fn pow(self, n: i32) -> Result<Complex, String> {
        if n == 0 {
            return Ok(Complex::new(1.0, 0.0));
        }
        let neg = n < 0;
        let mut n = (n as i64).unsigned_abs();
        let mut r = Complex::new(1.0, 0.0);
        let mut base = self;
        while n > 0 {
            if n % 2 == 1 {
                r = r.mul(base);
            }
            base = base.mul(base);
            n /= 2;
        }
        if neg {
            Complex::new(1.0, 0.0).div(r)
        } else {
            Ok(r)
        }
    }
    pub fn exp(self) -> Complex {
        let e = self.re.exp();
        Complex::new(e * self.im.cos(), e * self.im.sin())
    }
    pub fn sin(self) -> Complex {
        Complex::new(
            self.re.sin() * self.im.cosh(),
            self.re.cos() * self.im.sinh(),
        )
    }
    pub fn cos(self) -> Complex {
        Complex::new(
            self.re.cos() * self.im.cosh(),
            -self.re.sin() * self.im.sinh(),
        )
    }
    pub fn tan(self) -> Result<Complex, String> {
        self.sin().div(self.cos())
    }
    /// Principal logarithm (JS `cLog`).
    pub fn log(self) -> Complex {
        Complex::new(self.abs().ln(), self.arg())
    }
    /// Principal square root (JS `cSqrt`).
    pub fn sqrt(self) -> Complex {
        let r = self.abs().sqrt();
        let th = self.arg() / 2.0;
        Complex::new(r * th.cos(), r * th.sin())
    }
    /// Complex power a^b = exp(b log a), principal branch (JS `cPowC`).
    pub fn pow_complex(self, b: Complex) -> Result<Complex, String> {
        if self.re == 0.0 && self.im == 0.0 {
            if b.re == 0.0 && b.im == 0.0 {
                return Err("0^0 undefined".to_string());
            }
            return Ok(Complex::new(0.0, 0.0));
        }
        Ok(b.mul(self.log()).exp())
    }
}

/// Parse "a+bi", "a-bi", "a", "bi", "-bi", "i", "-i" (JS `cParse`).
pub fn parse_complex(s: &str) -> Result<Complex, String> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if s.is_empty() {
        return Err("empty complex input".to_string());
    }
    let num = |x: &str| -> Result<f64, String> {
        // JS parseFloat accepts a numeric prefix; require full parse here
        // except a bare sign, handled by callers.
        x.parse::<f64>()
            .map_err(|_| format!("bad complex: {s}"))
    };
    let (re, im) = if let Some(body) = s.strip_suffix('i') {
        // last + or - that is not an exponent sign
        let bytes = body.as_bytes();
        let mut k: Option<usize> = None;
        for i in 0..bytes.len() {
            if (bytes[i] == b'+' || bytes[i] == b'-')
                && !(i > 0 && (bytes[i - 1] == b'e' || bytes[i - 1] == b'E'))
            {
                k = Some(i);
            }
        }
        match k {
            Some(k) if k > 0 => {
                let re = num(&body[..k])?;
                let ims = &body[k..];
                let im = match ims {
                    "+" | "" => 1.0,
                    "-" => -1.0,
                    _ => num(ims)?,
                };
                (re, im)
            }
            Some(_) => {
                let im = match body {
                    "+" | "" => 1.0,
                    "-" => -1.0,
                    _ => num(body)?,
                };
                (0.0, im)
            }
            None => (0.0, if body.is_empty() { 1.0 } else { num(body)? }),
        }
    } else {
        (num(&s)?, 0.0)
    };
    if !(re + im).is_finite() {
        return Err(format!("bad complex: {s}"));
    }
    Ok(Complex::new(re, im))
}

/// JS `cStr`: 10 significant digits by default.
pub fn format_complex(c: Complex, prec: usize) -> String {
    if c.im.abs() < 1e-12 {
        return trim_sig(c.re, prec);
    }
    if c.re.abs() < 1e-12 {
        return format!("{}i", trim_sig(c.im, prec));
    }
    format!(
        "{}{}{}i",
        trim_sig(c.re, prec),
        if c.im >= 0.0 { "+" } else { "" },
        trim_sig(c.im, prec)
    )
}

impl std::fmt::Display for Complex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", format_complex(*self, 10))
    }
}

/// Complex expression evaluator (JS `cEvaluate`): + - * / ^ (right-assoc),
/// parentheses, constants pi/e/i, variable z, functions exp sin cos tan
/// log/ln sqrt abs conj re im.
pub fn eval_complex(expr: &str) -> Result<Complex, String> {
    eval_complex_with_z(expr, Complex::new(0.0, 0.0))
}

pub fn eval_complex_with_z(expr: &str, z: Complex) -> Result<Complex, String> {
    struct P<'a> {
        s: &'a [u8],
        pos: usize,
        z: Complex,
    }
    impl<'a> P<'a> {
        fn err(&self, m: &str) -> String {
            format!("complex: {m}")
        }
        fn peek(&self) -> Option<u8> {
            self.s.get(self.pos).copied()
        }
        fn skip(&mut self) {
            while matches!(self.peek(), Some(c) if (c as char).is_whitespace()) {
                self.pos += 1;
            }
        }
        fn expr(&mut self) -> Result<Complex, String> {
            let mut v = self.term()?;
            loop {
                self.skip();
                match self.peek() {
                    Some(b'+') => {
                        self.pos += 1;
                        v = v.add(self.term()?);
                    }
                    Some(b'-') => {
                        self.pos += 1;
                        v = v.sub(self.term()?);
                    }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn term(&mut self) -> Result<Complex, String> {
            let mut v = self.factor()?;
            loop {
                self.skip();
                match self.peek() {
                    Some(b'*') => {
                        self.pos += 1;
                        v = v.mul(self.factor()?);
                    }
                    Some(b'/') => {
                        self.pos += 1;
                        v = v.div(self.factor()?)?;
                    }
                    _ => break,
                }
            }
            Ok(v)
        }
        fn factor(&mut self) -> Result<Complex, String> {
            let v = self.unary()?;
            self.skip();
            if self.peek() == Some(b'^') {
                self.pos += 1;
                let e = self.factor()?;
                return v.pow_complex(e);
            }
            Ok(v)
        }
        fn unary(&mut self) -> Result<Complex, String> {
            self.skip();
            match self.peek() {
                Some(b'-') => {
                    self.pos += 1;
                    Ok(self.unary()?.neg())
                }
                Some(b'+') => {
                    self.pos += 1;
                    self.unary()
                }
                _ => self.prim(),
            }
        }
        fn prim(&mut self) -> Result<Complex, String> {
            self.skip();
            let c = self.peek().ok_or_else(|| self.err("unexpected end"))?;
            if c == b'(' {
                self.pos += 1;
                let v = self.expr()?;
                self.skip();
                if self.peek() != Some(b')') {
                    return Err(self.err("expected )"));
                }
                self.pos += 1;
                return Ok(v);
            }
            if c.is_ascii_digit() || c == b'.' {
                let rest = std::str::from_utf8(&self.s[self.pos..]).unwrap_or("");
                let (v, used) = scan_number(rest)
                    .ok_or_else(|| self.err(&format!("expected number at {}", self.pos)))?;
                self.pos += used;
                return Ok(Complex::new(v, 0.0));
            }
            if c.is_ascii_alphabetic() {
                let start = self.pos;
                while matches!(self.peek(), Some(c) if c.is_ascii_alphabetic()) {
                    self.pos += 1;
                }
                let id = std::str::from_utf8(&self.s[start..self.pos])
                    .unwrap_or("")
                    .to_ascii_lowercase();
                match id.as_str() {
                    "z" => return Ok(self.z),
                    "i" => return Ok(Complex::new(0.0, 1.0)),
                    "pi" => return Ok(Complex::new(PI, 0.0)),
                    "e" => return Ok(Complex::new(std::f64::consts::E, 0.0)),
                    _ => {}
                }
                self.skip();
                if self.peek() != Some(b'(') {
                    return Err(self.err(&format!("expected ( after {id}")));
                }
                self.pos += 1;
                let a = self.expr()?;
                self.skip();
                if self.peek() != Some(b')') {
                    return Err(self.err("expected )"));
                }
                self.pos += 1;
                return match id.as_str() {
                    "exp" => Ok(a.exp()),
                    "sin" => Ok(a.sin()),
                    "cos" => Ok(a.cos()),
                    "tan" => a.tan(),
                    "log" | "ln" => Ok(a.log()),
                    "sqrt" => Ok(a.sqrt()),
                    "abs" => Ok(Complex::new(a.abs(), 0.0)),
                    "conj" => Ok(a.conj()),
                    "re" => Ok(Complex::new(a.re, 0.0)),
                    "im" => Ok(Complex::new(a.im, 0.0)),
                    _ => Err(self.err(&format!("unknown function {id}"))),
                };
            }
            Err(self.err(&format!("unexpected {}", c as char)))
        }
    }
    let mut p = P {
        s: expr.as_bytes(),
        pos: 0,
        z,
    };
    let v = p.expr()?;
    p.skip();
    if p.pos < p.s.len() {
        return Err("complex: trailing input".to_string());
    }
    Ok(v)
}

/* ================= Financial (TVM) ================= */

/// Time-value-of-money inputs, end-of-period payments (JS `tvmSolve`).
/// `rate` is percent per period (JS `iy`); sign convention: outflows
/// negative, inflows positive.
#[derive(Debug, Clone, Copy)]
pub struct Tvm {
    pub pv: f64,
    pub fv: f64,
    pub pmt: f64,
    pub rate: f64,
    pub nper: f64,
}

/// Solve for one field ("pv" | "fv" | "pmt" | "rate"/"iy" | "nper"/"n");
/// the field being solved for is ignored in `t`.
pub fn tvm_solve(t: Tvm, solve_for: &str) -> Result<f64, String> {
    let m = match solve_for.trim().to_ascii_lowercase().as_str() {
        "pv" => "pv",
        "fv" => "fv",
        "pmt" => "pmt",
        "rate" | "iy" | "i" => "iy",
        "nper" | "n" => "n",
        other => return Err(format!("unknown TVM field: {other}")),
    };
    let (n, iy, pv, pmt, fv) = (t.nper, t.rate, t.pv, t.pmt, t.fv);
    for (name, v) in [("n", n), ("iy", iy), ("pv", pv), ("pmt", pmt), ("fv", fv)] {
        if name != m && !v.is_finite() {
            return Err("bad input".to_string());
        }
    }
    if m != "n" && !(n > 0.0) {
        return Err("n must be positive".to_string());
    }
    let i = iy / 100.0;
    let fvn = |ii: f64, nn: f64| -> f64 {
        let gg = (1.0 + ii).powf(nn);
        if ii.abs() < 1e-12 {
            -pv - pmt * nn
        } else {
            -pv * gg - pmt * (gg - 1.0) / ii
        }
    };
    match m {
        "fv" => Ok(fvn(i, n)),
        "pv" => {
            let g = (1.0 + i).powf(n);
            if i.abs() < 1e-12 {
                Ok(-fv - pmt * n)
            } else {
                Ok(-fv / g - pmt * (g - 1.0) / (i * g))
            }
        }
        "pmt" => {
            let g = (1.0 + i).powf(n);
            if i.abs() < 1e-12 {
                Ok(-(pv + fv) / n)
            } else {
                Ok(-(pv * g + fv) * i / (g - 1.0))
            }
        }
        "n" => {
            let f = |nn: f64| fvn(i, nn) - fv;
            if f(0.0).abs() < 1e-9 {
                return Ok(0.0);
            }
            let (mut lo, mut hi) = (0.0f64, 1.0f64);
            while f(lo) * f(hi) > 0.0 && hi < 1e6 {
                hi *= 2.0;
            }
            if hi >= 1e6 {
                return Err("no solution found".to_string());
            }
            for _ in 0..200 {
                let mid = (lo + hi) / 2.0;
                let fm = f(mid);
                if fm.abs() < 1e-9 {
                    return Ok(mid);
                }
                if f(lo) * fm <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            Ok((lo + hi) / 2.0)
        }
        "iy" => {
            let mut r = 0.05f64;
            for _ in 0..100 {
                let h = 1e-7;
                let fr = fvn(r, n) - fv;
                if fr.abs() < 1e-9 {
                    return Ok(r * 100.0);
                }
                let dr = (fvn(r + h, n) - fvn(r - h, n)) / (2.0 * h);
                if !dr.is_finite() || dr.abs() < 1e-12 {
                    return Err("no solution found".to_string());
                }
                let nr = r - fr / dr;
                if !nr.is_finite() {
                    return Err("no solution found".to_string());
                }
                if (nr - r).abs() < 1e-12 {
                    return Ok(nr * 100.0);
                }
                r = nr;
            }
            Err("no solution found".to_string())
        }
        _ => unreachable!(),
    }
}

/* ================= Distributions ================= */

/// Error function, Abramowitz–Stegun 7.1.26 (JS `erf`, |eps| <= 1.5e-7).
pub fn erf(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    s * y
}

pub fn normal_pdf(x: f64, mu: f64, sd: f64) -> Result<f64, String> {
    if sd <= 0.0 {
        return Err("sd must be positive".to_string());
    }
    let z = (x - mu) / sd;
    Ok((-z * z / 2.0).exp() / (sd * (2.0 * PI).sqrt()))
}

pub fn normal_cdf(x: f64, mu: f64, sd: f64) -> Result<f64, String> {
    if sd <= 0.0 {
        return Err("sd must be positive".to_string());
    }
    Ok(0.5 * (1.0 + erf((x - mu) / (sd * std::f64::consts::SQRT_2))))
}

/// Binomial coefficient C(n, k) as f64, rounded (JS `binomCoeff`).
pub fn binomial_coeff(n: u64, k: u64) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut r = 1.0f64;
    for i in 1..=k {
        r = r * (n - k + i) as f64 / i as f64;
    }
    r.round()
}

pub fn binomial_pmf(n: u64, k: u64, p: f64) -> Result<f64, String> {
    if !(0.0..=1.0).contains(&p) {
        return Err("p must be in [0,1]".to_string());
    }
    if k > n {
        return Ok(0.0);
    }
    Ok(binomial_coeff(n, k) * p.powi(k as i32) * (1.0 - p).powi((n - k) as i32))
}

pub fn binomial_cdf(n: u64, k: u64, p: f64) -> Result<f64, String> {
    let mut s = 0.0;
    for j in 0..=k.min(n) {
        s += binomial_pmf(n, j, p)?;
    }
    Ok(s)
}

pub fn poisson_pmf(lambda: f64, k: u64) -> Result<f64, String> {
    if lambda <= 0.0 {
        return Err("lambda must be positive".to_string());
    }
    let mut r = (-lambda).exp();
    for j in 1..=k {
        r *= lambda / j as f64;
    }
    Ok(r)
}

/* ================= Vectors ================= */

pub fn vec_dot(a: &[f64], b: &[f64]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err("dimension mismatch".to_string());
    }
    Ok(a.iter().zip(b).map(|(x, y)| x * y).sum())
}

pub fn vec_cross(a: &[f64], b: &[f64]) -> Result<[f64; 3], String> {
    if a.len() != 3 || b.len() != 3 {
        return Err("cross product needs 3D vectors".to_string());
    }
    Ok([
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ])
}

pub fn vec_mag(a: &[f64]) -> Result<f64, String> {
    Ok(vec_dot(a, a)?.sqrt())
}

/// Angle between vectors, radians (JS `vAngle`).
pub fn vec_angle(a: &[f64], b: &[f64]) -> Result<f64, String> {
    let m = vec_mag(a)? * vec_mag(b)?;
    if m == 0.0 {
        return Err("zero vector".to_string());
    }
    let c = (vec_dot(a, b)? / m).clamp(-1.0, 1.0);
    Ok(c.acos())
}

/* ================= Dates (proleptic Gregorian) ================= */

/// Julian day number (JS `jdn`).
pub fn julian_day_number(y: i64, m: i64, d: i64) -> Result<i64, String> {
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err("bad date".to_string());
    }
    let a = (14 - m) / 12;
    let y = y + 4800 - a;
    let m = m + 12 * a - 3;
    Ok(d + (153 * m + 2) / 5 + 365 * y + y / 4 - y / 100 + y / 400 - 32045)
}

/// Inverse of `julian_day_number`: (year, month, day) (JS `fromJdn`).
pub fn from_julian_day_number(j: i64) -> (i64, i64, i64) {
    let a = j + 32044;
    let b = (4 * a + 3) / 146097;
    let c = a - 146097 * b / 4;
    let d = (4 * c + 3) / 1461;
    let e = c - 1461 * d / 4;
    let m = (5 * e + 2) / 153;
    (
        100 * b + d - 4800 + m / 10,
        m + 3 - 12 * (m / 10),
        e - (153 * m + 2) / 5 + 1,
    )
}

/// Signed days from date1 to date2 (JS `daysBetween`).
pub fn days_between(d1: (i64, i64, i64), d2: (i64, i64, i64)) -> Result<i64, String> {
    Ok(julian_day_number(d2.0, d2.1, d2.2)? - julian_day_number(d1.0, d1.1, d1.2)?)
}

/// Date plus n days (JS `addDays`).
pub fn add_days(date: (i64, i64, i64), n: i64) -> Result<(i64, i64, i64), String> {
    Ok(from_julian_day_number(
        julian_day_number(date.0, date.1, date.2)? + n,
    ))
}

/// Weekday name for a Gregorian date (derived from the JDN; the JS engine
/// exposes jdn/fromJdn/daysBetween/addDays but no weekday helper).
pub fn weekday(y: i64, m: i64, d: i64) -> Result<&'static str, String> {
    // JDN 2451545 = 2000-01-01, a Saturday; 2451545 mod 7 = 5.
    let r = julian_day_number(y, m, d)?.rem_euclid(7);
    Ok(match r {
        0 => "Monday",
        1 => "Tuesday",
        2 => "Wednesday",
        3 => "Thursday",
        4 => "Friday",
        5 => "Saturday",
        _ => "Sunday",
    })
}

/* ================= Triangle solver ================= */

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TriangleSolution {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    /// Angles in degrees, opposite sides a, b, c respectively.
    pub angle_a: f64,
    pub angle_b: f64,
    pub angle_c: f64,
    pub area: f64,
}

/// Three sides (JS `triSSS`).
pub fn triangle_sss(a: f64, b: f64, c: f64) -> Result<TriangleSolution, String> {
    for x in [a, b, c] {
        if !(x > 0.0) {
            return Err("sides must be positive".to_string());
        }
    }
    if a + b <= c || a + c <= b || b + c <= a {
        return Err("triangle inequality violated".to_string());
    }
    let ang = |op: f64, s1: f64, s2: f64| {
        ((s1 * s1 + s2 * s2 - op * op) / (2.0 * s1 * s2))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    };
    let angle_a = ang(a, b, c);
    let angle_b = ang(b, a, c);
    let angle_c = 180.0 - angle_a - angle_b;
    let s = (a + b + c) / 2.0;
    Ok(TriangleSolution {
        a,
        b,
        c,
        angle_a,
        angle_b,
        angle_c,
        area: (s * (s - a) * (s - b) * (s - c)).sqrt(),
    })
}

/// Two sides and the included angle C in degrees (JS `triSAS`).
pub fn triangle_sas(a: f64, angle_c_deg: f64, b: f64) -> Result<TriangleSolution, String> {
    if !(a > 0.0 && b > 0.0) {
        return Err("sides must be positive".to_string());
    }
    if !(angle_c_deg > 0.0 && angle_c_deg < 180.0) {
        return Err("angle must be in (0,180)".to_string());
    }
    let c_rad = angle_c_deg.to_radians();
    let c = (a * a + b * b - 2.0 * a * b * c_rad.cos()).sqrt();
    triangle_sss(a, b, c)
}

/// Two angles (degrees) and the included side c (JS `triASA`).
pub fn triangle_asa(angle_a_deg: f64, c: f64, angle_b_deg: f64) -> Result<TriangleSolution, String> {
    if !(angle_a_deg > 0.0 && angle_b_deg > 0.0 && angle_a_deg + angle_b_deg < 180.0) {
        return Err("angles must be positive and sum < 180".to_string());
    }
    if !(c > 0.0) {
        return Err("side must be positive".to_string());
    }
    let a_rad = angle_a_deg.to_radians();
    let b_rad = angle_b_deg.to_radians();
    let c_rad = PI - a_rad - b_rad;
    let a = c * a_rad.sin() / c_rad.sin();
    let b = c * b_rad.sin() / c_rad.sin();
    let mut r = triangle_sss(a, b, c)?;
    r.angle_a = angle_a_deg;
    r.angle_b = angle_b_deg;
    r.angle_c = 180.0 - angle_a_deg - angle_b_deg;
    Ok(r)
}

/* ================= Polynomial roots (Durand–Kerner) ================= */

/// All roots of a polynomial, coefficients highest degree first
/// (JS `polyRoots`, degree 1..=20), sorted by real then imaginary part.
pub fn poly_roots(coeffs: &[f64]) -> Result<Vec<Complex>, String> {
    if coeffs.len() < 2 {
        return Err("need at least degree 1".to_string());
    }
    let n = coeffs.len() - 1;
    if n > 20 {
        return Err("degree too high (max 20)".to_string());
    }
    if coeffs[0] == 0.0 {
        return Err("leading coefficient is zero".to_string());
    }
    for c in coeffs {
        finite(*c, "coefficient")?;
    }
    let a: Vec<f64> = coeffs.iter().map(|c| c / coeffs[0]).collect();
    let peval = |z: Complex| -> Complex {
        let mut r = Complex::new(0.0, 0.0);
        for co in &a {
            r = r.mul(z).add(Complex::new(*co, 0.0));
        }
        r
    };
    let base = Complex::new(0.4, 0.9);
    let mut roots = Vec::with_capacity(n);
    let mut p = Complex::new(1.0, 0.0);
    for _ in 0..n {
        p = p.mul(base);
        roots.push(p);
    }
    for _ in 0..200 {
        let mut maxd = 0.0f64;
        for j in 0..n {
            let num = peval(roots[j]);
            let mut den = Complex::new(1.0, 0.0);
            for k in 0..n {
                if k != j {
                    den = den.mul(roots[j].sub(roots[k]));
                }
            }
            if den.abs() < 1e-300 {
                den = Complex::new(1e-300, 0.0);
            }
            let delta = num.div(den)?;
            roots[j] = roots[j].sub(delta);
            maxd = maxd.max(delta.abs());
        }
        if maxd < 1e-12 {
            break;
        }
    }
    roots.sort_by(|x, y| {
        x.re.partial_cmp(&y.re)
            .unwrap()
            .then(x.im.partial_cmp(&y.im).unwrap())
    });
    Ok(roots)
}

/* ================= Nonlinear system solver (Newton 2x2) ================= */

/// Solve f(x,y)=0, g(x,y)=0 from (x0, y0) (JS `newtonSystem`).
/// Returns (x, y, iterations, converged).
pub fn newton_system(
    f: impl Fn(f64, f64) -> f64,
    g: impl Fn(f64, f64) -> f64,
    x0: f64,
    y0: f64,
) -> Result<(f64, f64, usize, bool), String> {
    let (mut x, mut y) = (x0, y0);
    let h = 1e-7;
    for it in 0..100 {
        let fv = f(x, y);
        let gv = g(x, y);
        if fv.hypot(gv) < 1e-12 {
            return Ok((x, y, it, true));
        }
        let fx = (f(x + h, y) - fv) / h;
        let fy = (f(x, y + h) - fv) / h;
        let gx = (g(x + h, y) - gv) / h;
        let gy = (g(x, y + h) - gv) / h;
        let det = fx * gy - fy * gx;
        if det.abs() < 1e-300 {
            return Err("singular Jacobian".to_string());
        }
        let dx = (-fv * gy + fy * gv) / det;
        let dy = (-fx * gv + fv * gx) / det;
        x += dx;
        y += dy;
        if !x.is_finite() || !y.is_finite() {
            return Err("diverged".to_string());
        }
    }
    Ok((x, y, 100, f(x, y).hypot(g(x, y)) < 1e-9))
}

/* ================= Symbolic Laplace transforms (rule table) ================= */

/// Laplace transform of a sum of terms in t via the JS rule table
/// (`laplaceStr`): 1, t, t^2..t^4, exp(at), sin(at), cos(at), sinh(t),
/// cosh(t), with optional constant multiples. Returns a string in s.
pub fn laplace_transform(src: &str) -> Result<String, String> {
    let s: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    if s.is_empty() {
        return Err("empty".to_string());
    }
    // split top-level sum
    let mut terms: Vec<String> = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        if c == '(' {
            depth += 1;
        }
        if c == ')' {
            depth -= 1;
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
    for t in &terms {
        let (neg, t) = match t.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, t.as_str()),
        };
        // constant multiple: ^([0-9.]+)\*(.+)$
        let (coef, body) = match t.split_once('*') {
            Some((c, rest))
                if !c.is_empty()
                    && c.chars().all(|ch| ch.is_ascii_digit() || ch == '.')
                    && c.parse::<f64>().is_ok() =>
            {
                (Some(c), rest)
            }
            _ => (None, t),
        };
        let l = laplace_term(body).ok_or_else(|| {
            format!("no rule for: {body} (try 1, t, t^n, exp(at), sin(at), cos(at), sinh, cosh)")
        })?;
        let res = match coef {
            Some("1") | None => l,
            Some(c) => format!("{c}*({l})"),
        };
        out.push(if neg { format!("-{res}") } else { res });
    }
    Ok(out.join(" + ").replace("+ -", "- "))
}

fn laplace_term(t: &str) -> Option<String> {
    // coefficient inside exp/sin/cos: (-?\d*\.?\d*)\*t ; empty means 1
    let coef_of = |inner: &str| -> Option<String> {
        let c = inner.strip_suffix("*t")?;
        if c.is_empty() || c == "-" {
            return Some(if c == "-" { "-1".into() } else { "1".into() });
        }
        let ok = c
            .chars()
            .enumerate()
            .all(|(i, ch)| ch.is_ascii_digit() || ch == '.' || (i == 0 && ch == '-'));
        if ok && c.parse::<f64>().is_ok() {
            Some(c.to_string())
        } else {
            None
        }
    };
    match t {
        "1" => return Some("1/s".into()),
        "t" => return Some("1/s^2".into()),
        "t^2" => return Some("2/s^3".into()),
        "t^3" => return Some("6/s^4".into()),
        "t^4" => return Some("24/s^5".into()),
        "exp(t)" => return Some("1/(s-1)".into()),
        "sin(t)" => return Some("1/(s^2+1)".into()),
        "cos(t)" => return Some("s/(s^2+1)".into()),
        "sinh(t)" => return Some("1/(s^2-1)".into()),
        "cosh(t)" => return Some("s/(s^2-1)".into()),
        _ => {}
    }
    if let Some(inner) = t.strip_prefix("exp(").and_then(|x| x.strip_suffix(')')) {
        let a = coef_of(inner)?;
        return Some(format!("1/(s-{a})"));
    }
    if let Some(inner) = t.strip_prefix("sin(").and_then(|x| x.strip_suffix(')')) {
        let a = coef_of(inner)?;
        return Some(format!("{a}/(s^2+{a}^2)"));
    }
    if let Some(inner) = t.strip_prefix("cos(").and_then(|x| x.strip_suffix(')')) {
        let a = coef_of(inner)?;
        return Some(format!("s/(s^2+{a}^2)"));
    }
    None
}

/* ================= Inequality solver ================= */

/// Solve a x^2 + b x + c `op` 0 for op in <, <=, >, >=; interval string
/// (JS `solveIneq`).
pub fn solve_inequality(a: f64, b: f64, c: f64, op: &str) -> Result<String, String> {
    finite(a + b + c, "coefficients")?;
    if !matches!(op, "<" | "<=" | ">" | ">=") {
        return Err(format!("unknown operator: {op}"));
    }
    fn fmt(x: f64) -> String {
        trim_sig(x, 8)
    }
    fn iv(lo: f64, hi: f64, lo_c: bool, hi_c: bool) -> String {
        let l = if lo == f64::NEG_INFINITY {
            "(-∞".to_string()
        } else {
            format!("{}{}", if lo_c { "[" } else { "(" }, fmt(lo))
        };
        let r = if hi == f64::INFINITY {
            "∞)".to_string()
        } else {
            format!("{}{}", fmt(hi), if hi_c { "]" } else { ")" })
        };
        format!("{l}, {r}")
    }
    let le = op.starts_with('<');
    let eq = op.len() == 2;
    if a.abs() < 1e-15 {
        // linear: b x + c
        if b.abs() < 1e-15 {
            // JS quirk preserved: constant case tests c < 0 for '<' side
            // (and c >= 0 counts as holding for '>'), ignoring eq strictness.
            let t = c < 0.0;
            let holds = if le { t } else { !t };
            return Ok(if holds {
                "(-∞, ∞)".into()
            } else {
                "∅ (no solution)".into()
            });
        }
        let r0 = -c / b;
        let is_le = if b < 0.0 { !le } else { le };
        return Ok(if is_le {
            iv(f64::NEG_INFINITY, r0, false, eq)
        } else {
            iv(r0, f64::INFINITY, eq, false)
        });
    }
    let disc = b * b - 4.0 * a * c;
    if disc < -1e-12 {
        let holds = if le { a < 0.0 } else { a > 0.0 };
        return Ok(if holds {
            "(-∞, ∞)".into()
        } else {
            "∅ (no solution)".into()
        });
    }
    let (mut r1, mut r2);
    if disc.abs() < 1e-12 {
        r1 = -b / (2.0 * a);
        r2 = r1;
    } else {
        let s = disc.sqrt();
        r1 = (-b - s) / (2.0 * a);
        r2 = (-b + s) / (2.0 * a);
        if r1 > r2 {
            std::mem::swap(&mut r1, &mut r2);
        }
    }
    let up = a > 0.0;
    if (r1 - r2).abs() < 1e-12 {
        if eq && ((le && up) || (!le && !up)) {
            return Ok(format!("{{{}}}", fmt(r1)));
        }
        let h = (le && !up) || (!le && up);
        return Ok(if h {
            format!("(-∞, ∞) \\ {{{}}}", fmt(r1))
        } else {
            "∅ (no solution)".into()
        });
    }
    if le == up {
        Ok(iv(r1, r2, eq, eq))
    } else {
        Ok(format!(
            "{} ∪ {}",
            iv(f64::NEG_INFINITY, r1, false, eq),
            iv(r2, f64::INFINITY, eq, false)
        ))
    }
}

/* ================= DFT ================= */

/// Discrete Fourier transform (JS `dft`, max 4096 points). Magnitude/phase
/// are `Complex::abs` / `Complex::arg` of each bin.
pub fn dft(xs: &[f64]) -> Result<Vec<Complex>, String> {
    let n = xs.len();
    if n == 0 {
        return Err("empty".to_string());
    }
    if n > 4096 {
        return Err("too many points (max 4096)".to_string());
    }
    for x in xs {
        finite(*x, "sample")?;
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let (mut re, mut im) = (0.0, 0.0);
        for (idx, x) in xs.iter().enumerate() {
            let ang = -2.0 * PI * k as f64 * idx as f64 / n as f64;
            re += x * ang.cos();
            im += x * ang.sin();
        }
        out.push(Complex::new(re, im));
    }
    Ok(out)
}

/* ================= Eigenvalues (2x2) ================= */

/// Eigenvalues of a 2x2 matrix (JS `eigen2`).
pub fn eigen2(m: [[f64; 2]; 2]) -> Result<[Complex; 2], String> {
    for row in m {
        for x in row {
            finite(x, "matrix entry")?;
        }
    }
    let tr = m[0][0] + m[1][1];
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let disc = tr * tr - 4.0 * det;
    if disc >= 0.0 {
        let s = disc.sqrt();
        Ok([
            Complex::new((tr + s) / 2.0, 0.0),
            Complex::new((tr - s) / 2.0, 0.0),
        ])
    } else {
        let s = (-disc).sqrt();
        Ok([
            Complex::new(tr / 2.0, s / 2.0),
            Complex::new(tr / 2.0, -s / 2.0),
        ])
    }
}
/* ================= Elements ================= */

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Element {
    pub n: u32,
    pub sym: &'static str,
    pub name: &'static str,
    pub mass: f64,
    pub group: u32,
    pub period: u32,
    pub cat: &'static str,
}

/// The 118-element table, verbatim from JS `ELEMENTS`
/// (number, symbol, name, atomic mass, group, period, category).
pub static ELEMENTS: &[Element] = &[
    Element { n: 1, sym: "H", name: "Hydrogen", mass: 1.008, group: 1, period: 1, cat: "nonmetal" },
    Element { n: 2, sym: "He", name: "Helium", mass: 4.003, group: 18, period: 1, cat: "noble" },
    Element { n: 3, sym: "Li", name: "Lithium", mass: 6.94, group: 1, period: 2, cat: "alkali" },
    Element { n: 4, sym: "Be", name: "Beryllium", mass: 9.012, group: 2, period: 2, cat: "alkaline" },
    Element { n: 5, sym: "B", name: "Boron", mass: 10.81, group: 13, period: 2, cat: "metalloid" },
    Element { n: 6, sym: "C", name: "Carbon", mass: 12.011, group: 14, period: 2, cat: "nonmetal" },
    Element { n: 7, sym: "N", name: "Nitrogen", mass: 14.007, group: 15, period: 2, cat: "nonmetal" },
    Element { n: 8, sym: "O", name: "Oxygen", mass: 15.999, group: 16, period: 2, cat: "nonmetal" },
    Element { n: 9, sym: "F", name: "Fluorine", mass: 18.998, group: 17, period: 2, cat: "halogen" },
    Element { n: 10, sym: "Ne", name: "Neon", mass: 20.18, group: 18, period: 2, cat: "noble" },
    Element { n: 11, sym: "Na", name: "Sodium", mass: 22.99, group: 1, period: 3, cat: "alkali" },
    Element { n: 12, sym: "Mg", name: "Magnesium", mass: 24.305, group: 2, period: 3, cat: "alkaline" },
    Element { n: 13, sym: "Al", name: "Aluminium", mass: 26.982, group: 13, period: 3, cat: "metal" },
    Element { n: 14, sym: "Si", name: "Silicon", mass: 28.085, group: 14, period: 3, cat: "metalloid" },
    Element { n: 15, sym: "P", name: "Phosphorus", mass: 30.974, group: 15, period: 3, cat: "nonmetal" },
    Element { n: 16, sym: "S", name: "Sulfur", mass: 32.06, group: 16, period: 3, cat: "nonmetal" },
    Element { n: 17, sym: "Cl", name: "Chlorine", mass: 35.45, group: 17, period: 3, cat: "halogen" },
    Element { n: 18, sym: "Ar", name: "Argon", mass: 39.948, group: 18, period: 3, cat: "noble" },
    Element { n: 19, sym: "K", name: "Potassium", mass: 39.098, group: 1, period: 4, cat: "alkali" },
    Element { n: 20, sym: "Ca", name: "Calcium", mass: 40.078, group: 2, period: 4, cat: "alkaline" },
    Element { n: 21, sym: "Sc", name: "Scandium", mass: 44.956, group: 3, period: 4, cat: "transition" },
    Element { n: 22, sym: "Ti", name: "Titanium", mass: 47.867, group: 4, period: 4, cat: "transition" },
    Element { n: 23, sym: "V", name: "Vanadium", mass: 50.942, group: 5, period: 4, cat: "transition" },
    Element { n: 24, sym: "Cr", name: "Chromium", mass: 51.996, group: 6, period: 4, cat: "transition" },
    Element { n: 25, sym: "Mn", name: "Manganese", mass: 54.938, group: 7, period: 4, cat: "transition" },
    Element { n: 26, sym: "Fe", name: "Iron", mass: 55.845, group: 8, period: 4, cat: "transition" },
    Element { n: 27, sym: "Co", name: "Cobalt", mass: 58.933, group: 9, period: 4, cat: "transition" },
    Element { n: 28, sym: "Ni", name: "Nickel", mass: 58.693, group: 10, period: 4, cat: "transition" },
    Element { n: 29, sym: "Cu", name: "Copper", mass: 63.546, group: 11, period: 4, cat: "transition" },
    Element { n: 30, sym: "Zn", name: "Zinc", mass: 65.38, group: 12, period: 4, cat: "transition" },
    Element { n: 31, sym: "Ga", name: "Gallium", mass: 69.723, group: 13, period: 4, cat: "metal" },
    Element { n: 32, sym: "Ge", name: "Germanium", mass: 72.63, group: 14, period: 4, cat: "metalloid" },
    Element { n: 33, sym: "As", name: "Arsenic", mass: 74.922, group: 15, period: 4, cat: "metalloid" },
    Element { n: 34, sym: "Se", name: "Selenium", mass: 78.971, group: 16, period: 4, cat: "nonmetal" },
    Element { n: 35, sym: "Br", name: "Bromine", mass: 79.904, group: 17, period: 4, cat: "halogen" },
    Element { n: 36, sym: "Kr", name: "Krypton", mass: 83.798, group: 18, period: 4, cat: "noble" },
    Element { n: 37, sym: "Rb", name: "Rubidium", mass: 85.468, group: 1, period: 5, cat: "alkali" },
    Element { n: 38, sym: "Sr", name: "Strontium", mass: 87.62, group: 2, period: 5, cat: "alkaline" },
    Element { n: 39, sym: "Y", name: "Yttrium", mass: 88.906, group: 3, period: 5, cat: "transition" },
    Element { n: 40, sym: "Zr", name: "Zirconium", mass: 91.224, group: 4, period: 5, cat: "transition" },
    Element { n: 41, sym: "Nb", name: "Niobium", mass: 92.906, group: 5, period: 5, cat: "transition" },
    Element { n: 42, sym: "Mo", name: "Molybdenum", mass: 95.95, group: 6, period: 5, cat: "transition" },
    Element { n: 43, sym: "Tc", name: "Technetium", mass: 98.0, group: 7, period: 5, cat: "transition" },
    Element { n: 44, sym: "Ru", name: "Ruthenium", mass: 101.07, group: 8, period: 5, cat: "transition" },
    Element { n: 45, sym: "Rh", name: "Rhodium", mass: 102.91, group: 9, period: 5, cat: "transition" },
    Element { n: 46, sym: "Pd", name: "Palladium", mass: 106.42, group: 10, period: 5, cat: "transition" },
    Element { n: 47, sym: "Ag", name: "Silver", mass: 107.87, group: 11, period: 5, cat: "transition" },
    Element { n: 48, sym: "Cd", name: "Cadmium", mass: 112.41, group: 12, period: 5, cat: "transition" },
    Element { n: 49, sym: "In", name: "Indium", mass: 114.82, group: 13, period: 5, cat: "metal" },
    Element { n: 50, sym: "Sn", name: "Tin", mass: 118.71, group: 14, period: 5, cat: "metal" },
    Element { n: 51, sym: "Sb", name: "Antimony", mass: 121.76, group: 15, period: 5, cat: "metalloid" },
    Element { n: 52, sym: "Te", name: "Tellurium", mass: 127.6, group: 16, period: 5, cat: "metalloid" },
    Element { n: 53, sym: "I", name: "Iodine", mass: 126.9, group: 17, period: 5, cat: "halogen" },
    Element { n: 54, sym: "Xe", name: "Xenon", mass: 131.29, group: 18, period: 5, cat: "noble" },
    Element { n: 55, sym: "Cs", name: "Caesium", mass: 132.91, group: 1, period: 6, cat: "alkali" },
    Element { n: 56, sym: "Ba", name: "Barium", mass: 137.33, group: 2, period: 6, cat: "alkaline" },
    Element { n: 57, sym: "La", name: "Lanthanum", mass: 138.91, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 58, sym: "Ce", name: "Cerium", mass: 140.12, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 59, sym: "Pr", name: "Praseodymium", mass: 140.91, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 60, sym: "Nd", name: "Neodymium", mass: 144.24, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 61, sym: "Pm", name: "Promethium", mass: 145.0, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 62, sym: "Sm", name: "Samarium", mass: 150.36, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 63, sym: "Eu", name: "Europium", mass: 151.96, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 64, sym: "Gd", name: "Gadolinium", mass: 157.25, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 65, sym: "Tb", name: "Terbium", mass: 158.93, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 66, sym: "Dy", name: "Dysprosium", mass: 162.5, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 67, sym: "Ho", name: "Holmium", mass: 164.93, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 68, sym: "Er", name: "Erbium", mass: 167.26, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 69, sym: "Tm", name: "Thulium", mass: 168.93, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 70, sym: "Yb", name: "Ytterbium", mass: 173.05, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 71, sym: "Lu", name: "Lutetium", mass: 174.97, group: 3, period: 6, cat: "lanthanide" },
    Element { n: 72, sym: "Hf", name: "Hafnium", mass: 178.49, group: 4, period: 6, cat: "transition" },
    Element { n: 73, sym: "Ta", name: "Tantalum", mass: 180.95, group: 5, period: 6, cat: "transition" },
    Element { n: 74, sym: "W", name: "Tungsten", mass: 183.84, group: 6, period: 6, cat: "transition" },
    Element { n: 75, sym: "Re", name: "Rhenium", mass: 186.21, group: 7, period: 6, cat: "transition" },
    Element { n: 76, sym: "Os", name: "Osmium", mass: 190.23, group: 8, period: 6, cat: "transition" },
    Element { n: 77, sym: "Ir", name: "Iridium", mass: 192.22, group: 9, period: 6, cat: "transition" },
    Element { n: 78, sym: "Pt", name: "Platinum", mass: 195.08, group: 10, period: 6, cat: "transition" },
    Element { n: 79, sym: "Au", name: "Gold", mass: 196.97, group: 11, period: 6, cat: "transition" },
    Element { n: 80, sym: "Hg", name: "Mercury", mass: 200.59, group: 12, period: 6, cat: "transition" },
    Element { n: 81, sym: "Tl", name: "Thallium", mass: 204.38, group: 13, period: 6, cat: "metal" },
    Element { n: 82, sym: "Pb", name: "Lead", mass: 207.2, group: 14, period: 6, cat: "metal" },
    Element { n: 83, sym: "Bi", name: "Bismuth", mass: 208.98, group: 15, period: 6, cat: "metal" },
    Element { n: 84, sym: "Po", name: "Polonium", mass: 209.0, group: 16, period: 6, cat: "metalloid" },
    Element { n: 85, sym: "At", name: "Astatine", mass: 210.0, group: 17, period: 6, cat: "halogen" },
    Element { n: 86, sym: "Rn", name: "Radon", mass: 222.0, group: 18, period: 6, cat: "noble" },
    Element { n: 87, sym: "Fr", name: "Francium", mass: 223.0, group: 1, period: 7, cat: "alkali" },
    Element { n: 88, sym: "Ra", name: "Radium", mass: 226.0, group: 2, period: 7, cat: "alkaline" },
    Element { n: 89, sym: "Ac", name: "Actinium", mass: 227.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 90, sym: "Th", name: "Thorium", mass: 232.04, group: 3, period: 7, cat: "actinide" },
    Element { n: 91, sym: "Pa", name: "Protactinium", mass: 231.04, group: 3, period: 7, cat: "actinide" },
    Element { n: 92, sym: "U", name: "Uranium", mass: 238.03, group: 3, period: 7, cat: "actinide" },
    Element { n: 93, sym: "Np", name: "Neptunium", mass: 237.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 94, sym: "Pu", name: "Plutonium", mass: 244.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 95, sym: "Am", name: "Americium", mass: 243.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 96, sym: "Cm", name: "Curium", mass: 247.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 97, sym: "Bk", name: "Berkelium", mass: 247.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 98, sym: "Cf", name: "Californium", mass: 251.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 99, sym: "Es", name: "Einsteinium", mass: 252.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 100, sym: "Fm", name: "Fermium", mass: 257.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 101, sym: "Md", name: "Mendelevium", mass: 258.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 102, sym: "No", name: "Nobelium", mass: 259.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 103, sym: "Lr", name: "Lawrencium", mass: 266.0, group: 3, period: 7, cat: "actinide" },
    Element { n: 104, sym: "Rf", name: "Rutherfordium", mass: 267.0, group: 4, period: 7, cat: "transition" },
    Element { n: 105, sym: "Db", name: "Dubnium", mass: 268.0, group: 5, period: 7, cat: "transition" },
    Element { n: 106, sym: "Sg", name: "Seaborgium", mass: 269.0, group: 6, period: 7, cat: "transition" },
    Element { n: 107, sym: "Bh", name: "Bohrium", mass: 270.0, group: 7, period: 7, cat: "transition" },
    Element { n: 108, sym: "Hs", name: "Hassium", mass: 277.0, group: 8, period: 7, cat: "transition" },
    Element { n: 109, sym: "Mt", name: "Meitnerium", mass: 278.0, group: 9, period: 7, cat: "transition" },
    Element { n: 110, sym: "Ds", name: "Darmstadtium", mass: 281.0, group: 10, period: 7, cat: "transition" },
    Element { n: 111, sym: "Rg", name: "Roentgenium", mass: 282.0, group: 11, period: 7, cat: "transition" },
    Element { n: 112, sym: "Cn", name: "Copernicium", mass: 285.0, group: 12, period: 7, cat: "transition" },
    Element { n: 113, sym: "Nh", name: "Nihonium", mass: 286.0, group: 13, period: 7, cat: "metal" },
    Element { n: 114, sym: "Fl", name: "Flerovium", mass: 289.0, group: 14, period: 7, cat: "metal" },
    Element { n: 115, sym: "Mc", name: "Moscovium", mass: 290.0, group: 15, period: 7, cat: "metal" },
    Element { n: 116, sym: "Lv", name: "Livermorium", mass: 293.0, group: 16, period: 7, cat: "metal" },
    Element { n: 117, sym: "Ts", name: "Tennessine", mass: 294.0, group: 17, period: 7, cat: "halogen" },
    Element { n: 118, sym: "Og", name: "Oganesson", mass: 294.0, group: 18, period: 7, cat: "noble" },
];

/* ================= Constants ================= */

/// Physical constants library, verbatim JS `CONSTANTS_LIB`:
/// (symbol, name, value, unit).
pub static CONSTANTS_LIB: &[(&str, &str, f64, &str)] = &[
    ("c", "speed of light", 299792458.0, "m/s"),
    ("h", "Planck constant", 6.62607015e-34, "J·s"),
    ("ħ", "reduced Planck", 1.054571817e-34, "J·s"),
    ("G", "gravitational constant", 6.6743e-11, "m³/kg·s²"),
    ("e", "elementary charge", 1.602176634e-19, "C"),
    ("mₑ", "electron mass", 9.1093837015e-31, "kg"),
    ("mₚ", "proton mass", 1.67262192369e-27, "kg"),
    ("Nₐ", "Avogadro constant", 6.02214076e23, "1/mol"),
    ("k", "Boltzmann constant", 1.380649e-23, "J/K"),
    ("R", "gas constant", 8.314462618, "J/mol·K"),
    ("ε₀", "vacuum permittivity", 8.8541878128e-12, "F/m"),
    ("μ₀", "vacuum permeability", 1.25663706212e-6, "N/A²"),
    ("α", "fine-structure const", 7.2973525693e-3, ""),
    ("σ", "Stefan–Boltzmann", 5.670374419e-8, "W/m²K⁴"),
    ("g", "standard gravity", 9.80665, "m/s²"),
    ("φ", "golden ratio", 1.618033988749895, ""),
    ("mₙ", "neutron mass", 1.67492749804e-27, "kg"),
    ("u", "atomic mass unit", 1.6605390666e-27, "kg"),
    ("R∞", "Rydberg constant", 10973731.56816, "1/m"),
    ("a₀", "Bohr radius", 5.29177210903e-11, "m"),
    ("b", "Wien's constant", 2.897771955e-3, "m·K"),
    ("kₑ", "Coulomb constant", 8.9875517923e9, "N·m²/C²"),
    ("Φ₀", "flux quantum", 2.067833848e-15, "Wb"),
    ("μ_B", "Bohr magneton", 9.2740100783e-24, "J/T"),
    ("eV", "electron volt", 1.602176634e-19, "J"),
    ("ly", "light year", 9.4607304725808e15, "m"),
    ("au", "astronomical unit", 149597870700.0, "m"),
    ("pc", "parsec", 3.08567758149137e16, "m"),
];


/// Look up an element by atomic number, symbol, or name (JS `elementInfo`).
pub fn element_lookup(q: &str) -> Result<Element, String> {
    let q = q.trim().to_ascii_lowercase();
    if !q.is_empty() && q.chars().all(|c| c.is_ascii_digit()) {
        let n: usize = q.parse().map_err(|_| format!("unknown element: {q}"))?;
        if n >= 1 && n <= ELEMENTS.len() {
            return Ok(ELEMENTS[n - 1]);
        }
        return Err(format!("unknown element: {q}"));
    }
    for el in ELEMENTS {
        if el.sym.to_ascii_lowercase() == q || el.name.to_ascii_lowercase() == q {
            return Ok(*el);
        }
    }
    Err(format!("unknown element: {q}"))
}

/// JS `elementStr` formatting of an element.
pub fn element_str(e: &Element) -> String {
    format!(
        "{} ({}), Z={}, mass={} u, group {}, period {}, {}",
        e.name,
        e.sym,
        e.n,
        trim_sig(e.mass, 10),
        e.group,
        e.period,
        e.cat
    )
}

/// Element info string by symbol/name/number.
pub fn element_info(symbol: &str) -> Result<String, String> {
    Ok(element_str(&element_lookup(symbol)?))
}

/// Molar mass of a compound formula like "H2O" or "C6H12O6" (g/mol),
/// from the NL-query molar-mass pattern in JS.
pub fn molar_mass(formula: &str) -> Result<f64, String> {
    let formula: String = formula.chars().filter(|c| !c.is_whitespace()).collect();
    let chars: Vec<char> = formula.chars().collect();
    if chars.is_empty() || !chars[0].is_ascii_uppercase() {
        return Err("bad formula".to_string());
    }
    let mut total = 0.0;
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_uppercase() {
            return Err("bad formula".to_string());
        }
        let mut sym = String::new();
        sym.push(chars[i]);
        i += 1;
        if i < chars.len() && chars[i].is_ascii_lowercase() {
            sym.push(chars[i]);
            i += 1;
        }
        let mut count = String::new();
        while i < chars.len() && chars[i].is_ascii_digit() {
            count.push(chars[i]);
            i += 1;
        }
        let el = element_lookup(&sym)?;
        let n: f64 = if count.is_empty() {
            1.0
        } else {
            count.parse().map_err(|_| "bad formula".to_string())?
        };
        total += el.mass * n;
    }
    Ok(total)
}

/// Look up a physical constant by symbol or name.
pub fn constant_info(q: &str) -> Result<(&'static str, &'static str, f64, &'static str), String> {
    let q = q.trim();
    for c in CONSTANTS_LIB {
        if c.0 == q || c.1.eq_ignore_ascii_case(q) {
            return Ok(*c);
        }
    }
    Err(format!("unknown constant: {q}"))
}

/* ================= Truth tables ================= */

#[derive(Debug, Clone)]
enum BoolAst {
    Var(char),
    Not(Box<BoolAst>),
    And(Box<BoolAst>, Box<BoolAst>),
    Or(Box<BoolAst>, Box<BoolAst>),
    Xor(Box<BoolAst>, Box<BoolAst>),
}

fn bool_eval(ast: &BoolAst, env: &[(char, bool)]) -> bool {
    match ast {
        BoolAst::Var(v) => env.iter().find(|(c, _)| c == v).map(|(_, b)| *b).unwrap_or(false),
        BoolAst::Not(x) => !bool_eval(x, env),
        BoolAst::And(l, r) => bool_eval(l, env) && bool_eval(r, env),
        BoolAst::Or(l, r) => bool_eval(l, env) || bool_eval(r, env),
        BoolAst::Xor(l, r) => bool_eval(l, env) != bool_eval(r, env),
    }
}

/// Truth table rows (JS `truthTable`): variables in order of first
/// appearance (max 6), operators ! & ^ | with precedence ! > & > ^ > |.
/// Returns (vars, rows) where each row is the variable values plus result.
pub fn truth_table_rows(src: &str) -> Result<(Vec<char>, Vec<Vec<u8>>), String> {
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Tok {
        Var(char),
        Op(char),
    }
    let mut toks = Vec::new();
    for c in src.chars() {
        if c.is_whitespace() {
            continue;
        }
        if c.is_ascii_alphabetic() {
            toks.push(Tok::Var(c.to_ascii_uppercase()));
        } else if "!&|^()".contains(c) {
            toks.push(Tok::Op(c));
        } else {
            return Err(format!("bad character: {c}"));
        }
    }
    let mut vars: Vec<char> = Vec::new();
    for t in &toks {
        if let Tok::Var(v) = t {
            if !vars.contains(v) {
                vars.push(*v);
            }
        }
    }
    if vars.is_empty() {
        return Err("no variables".to_string());
    }
    if vars.len() > 6 {
        return Err("too many variables (max 6)".to_string());
    }
    struct P {
        toks: Vec<Tok>,
        p: usize,
    }
    impl P {
        fn pk(&self) -> Option<Tok> {
            self.toks.get(self.p).copied()
        }
        fn nx(&mut self) -> Option<Tok> {
            let t = self.pk();
            if t.is_some() {
                self.p += 1;
            }
            t
        }
        fn e_or(&mut self) -> Result<BoolAst, String> {
            let mut v = self.e_xor()?;
            while self.pk() == Some(Tok::Op('|')) {
                self.nx();
                let r = self.e_xor()?;
                v = BoolAst::Or(Box::new(v), Box::new(r));
            }
            Ok(v)
        }
        fn e_xor(&mut self) -> Result<BoolAst, String> {
            let mut v = self.e_and()?;
            while self.pk() == Some(Tok::Op('^')) {
                self.nx();
                let r = self.e_and()?;
                v = BoolAst::Xor(Box::new(v), Box::new(r));
            }
            Ok(v)
        }
        fn e_and(&mut self) -> Result<BoolAst, String> {
            let mut v = self.e_not()?;
            while self.pk() == Some(Tok::Op('&')) {
                self.nx();
                let r = self.e_not()?;
                v = BoolAst::And(Box::new(v), Box::new(r));
            }
            Ok(v)
        }
        fn e_not(&mut self) -> Result<BoolAst, String> {
            if self.pk() == Some(Tok::Op('!')) {
                self.nx();
                return Ok(BoolAst::Not(Box::new(self.e_not()?)));
            }
            self.e_prim()
        }
        fn e_prim(&mut self) -> Result<BoolAst, String> {
            match self.nx() {
                None => Err("unexpected end".to_string()),
                Some(Tok::Var(v)) => Ok(BoolAst::Var(v)),
                Some(Tok::Op('(')) => {
                    let v = self.e_or()?;
                    if self.nx() != Some(Tok::Op(')')) {
                        return Err("expected )".to_string());
                    }
                    Ok(v)
                }
                _ => Err("unexpected token".to_string()),
            }
        }
    }
    let mut parser = P { toks, p: 0 };
    let ast = parser.e_or()?;
    if parser.p < parser.toks.len() {
        return Err("trailing input".to_string());
    }
    let n = vars.len();
    let mut rows = Vec::new();
    for k in 0..(1usize << n) {
        let mut env: Vec<(char, bool)> = Vec::new();
        let mut row: Vec<u8> = Vec::new();
        for (j, v) in vars.iter().enumerate() {
            let val = (k & (1 << (n - 1 - j))) != 0;
            env.push((*v, val));
            row.push(if val { 1 } else { 0 });
        }
        row.push(if bool_eval(&ast, &env) { 1 } else { 0 });
        rows.push(row);
    }
    Ok((vars, rows))
}

/// Truth table as a formatted text table.
pub fn truth_table(expr: &str) -> Result<String, String> {
    let (vars, rows) = truth_table_rows(expr)?;
    let mut out = String::new();
    let header: Vec<String> = vars.iter().map(|v| v.to_string()).collect();
    out.push_str(&format!("{} | result\n", header.join(" ")));
    for row in &rows {
        let cells: Vec<String> = row[..row.len() - 1].iter().map(|b| b.to_string()).collect();
        out.push_str(&format!("{} | {}\n", cells.join(" "), row[row.len() - 1]));
    }
    Ok(out.trim_end().to_string())
}

/* ================= Natural language queries ================= */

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
        "thousand" => 1000.0,
        "million" => 1000000.0,
        _ => return None,
    })
}

/// Convert number words to digits: "twenty one" -> "21",
/// "one hundred five" -> "105"; also plus/minus/times/divided by/
/// multiplied by (JS `wordsToNumbers`).
pub fn words_to_numbers(s: &str) -> String {
    // tokenize into words / whitespace / operator chars, keeping separators
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_kind = 0u8; // 1 word, 2 space
    for c in s.chars() {
        if "+-*/^()".contains(c) {
            if !cur.is_empty() {
                toks.push(std::mem::take(&mut cur));
                cur_kind = 0;
            }
            toks.push(c.to_string());
        } else if c.is_whitespace() {
            if cur_kind == 1 {
                toks.push(std::mem::take(&mut cur));
            }
            cur_kind = 2;
            cur.push(c);
        } else {
            if cur_kind == 2 {
                toks.push(std::mem::take(&mut cur));
            }
            cur_kind = 1;
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    let is_space = |t: &str| t.chars().all(|c| c.is_whitespace());
    let word_parts = |t: &str| -> Vec<String> {
        t.to_ascii_lowercase()
            .replace('-', " ")
            .split_whitespace()
            .map(|p| p.to_string())
            .collect()
    };
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let w0 = toks[i].trim().to_ascii_lowercase();
        if numword(&w0).is_some() {
            // parse a number-word run starting at i
            let (mut total, mut cur_val) = (0.0f64, 0.0f64);
            let mut j = i;
            while j < toks.len() {
                let t = &toks[j];
                if is_space(t) {
                    let mut k = j + 1;
                    while k < toks.len() && is_space(&toks[k]) {
                        k += 1;
                    }
                    if k >= toks.len() {
                        break;
                    }
                    let parts = word_parts(&toks[k]);
                    if parts.is_empty() || numword(&parts[0]).is_none() {
                        break;
                    }
                    j = k;
                    continue;
                }
                let parts = word_parts(t);
                if parts.is_empty() || parts.iter().any(|p| numword(p).is_none()) {
                    break;
                }
                for p in &parts {
                    let v = numword(p).unwrap();
                    if v == 100.0 {
                        cur_val = if cur_val == 0.0 { 1.0 } else { cur_val } * 100.0;
                    } else if v >= 1000.0 {
                        cur_val = if cur_val == 0.0 { 1.0 } else { cur_val } * v;
                        total += cur_val;
                        cur_val = 0.0;
                    } else {
                        cur_val += v;
                    }
                }
                j += 1;
            }
            let val = total + cur_val;
            out.push(trim_sig(val, 15));
            i = j;
        } else {
            out.push(toks[i].clone());
            i += 1;
        }
    }
    out.join("")
        .replace("divided by", "/")
        .replace("multiplied by", "*")
        .replace("plus", "+")
        .replace("minus", "-")
        .replace("times", "*")
}

fn gcd_i128(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// Substitute a standalone variable letter with (value) for eval_expression.
fn subst_var(expr: &str, var: char, value: f64) -> String {
    let chars: Vec<char> = expr.chars().collect();
    let mut out = String::new();
    for (i, c) in chars.iter().enumerate() {
        let prev_ok = i == 0 || !chars[i - 1].is_ascii_alphanumeric();
        let next_ok = i + 1 >= chars.len() || !chars[i + 1].is_ascii_alphanumeric();
        if *c == var && prev_ok && next_ok {
            out.push_str(&format!("({value:.17e})"));
        } else {
            out.push(*c);
        }
    }
    out
}

fn eval_str(expr: &str) -> Result<f64, String> {
    Ok(eval_expression(expr)?.value)
}

fn fmt_eval(expr: &str) -> Result<String, String> {
    Ok(format_calc_value_full(&eval_expression(expr)?))
}

fn fmt_f64(v: f64) -> String {
    trim_sig(v, 12)
}

/// Pattern-based natural-language math (JS `nlAsk`). Symbolic
/// derivative/integral/expand need the DiffEngine (not part of
/// tools-engine.js) and fail closed here, as in JS when DE is absent.
/// "plot X" returns the JS answer text; there is no plot object to return.
pub fn nl_ask(q: &str) -> Result<String, String> {
    let s = q.trim();
    if s.is_empty() {
        return Err("empty query".to_string());
    }
    let s = words_to_numbers(s);
    // strip leading question framing
    let mut s = s.trim().to_string();
    for prefix in ["what is", "calculate", "compute", "evaluate", "how much is"] {
        if s.to_ascii_lowercase().starts_with(prefix) {
            let rest = s[prefix.len()..].trim_start().to_string();
            // only strip when followed by whitespace in the original
            if s.len() > prefix.len() && s.as_bytes()[prefix.len()].is_ascii_whitespace() {
                s = rest;
            }
            break;
        }
    }
    if s.ends_with('?') {
        s.pop();
    }
    let low = s.to_ascii_lowercase();
    let low = low.trim().to_string();

    // integrate X from A to B (numeric definite)
    if let Some(rest) = strip_any_prefix(&low, &["integrate ", "integral of ", "compute the integral of "]) {
        if let Some((fstr, bounds)) = rest.split_once(" from ") {
            if let Some((a_str, b_str)) = bounds.split_once(" to ") {
                let a = eval_str(a_str.trim())?;
                let b = eval_str(b_str.trim())?;
                let fstr = fstr.trim().to_string();
                let r = numeric_integral(
                    |x| eval_str(&subst_var(&fstr, 'x', x)).unwrap_or(f64::NAN),
                    a,
                    b,
                )?;
                return Ok(format!("∫[{a},{b}] {fstr} dx = {}", fmt_f64(r)));
            }
        }
        return Err("symbolic engine unavailable".to_string());
    }
    if strip_any_prefix(&low, &["antiderivative of "]).is_some() {
        return Err("symbolic engine unavailable".to_string());
    }
    // derivative of X (symbolic in JS via DiffEngine)
    if strip_any_prefix(&low, &["derivative of ", "differentiate ", "d/dx of ", "derive "]).is_some() {
        return Err("symbolic engine unavailable".to_string());
    }
    // solve X = Y (numeric root on X-Y)
    if let Some(rest) = strip_any_prefix(&low, &["solve ", "find x for ", "find x where "]) {
        if let Some((lhs, rhs)) = rest.split_once('=') {
            let expr = format!("({})-({})", lhs.trim(), rhs.trim());
            let f = |x: f64| eval_str(&subst_var(&expr, 'x', x)).unwrap_or(f64::NAN);
            let mut b0 = -10.0;
            while b0 < 10.0 {
                if let Ok(r) = find_root_bisection(f, b0, b0 + 2.0) {
                    if r.is_finite() {
                        return Ok(format!(
                            "x = {}  (verify: LHS−RHS = {})",
                            fmt_f64(r),
                            fmt_f64(f(r))
                        ));
                    }
                }
                b0 += 2.0;
            }
            return Err("no root found in [-10,10] (try a narrower question)".to_string());
        }
    }
    // factor N
    if let Some(rest) = strip_any_prefix(
        &low,
        &["factor ", "factorize ", "prime factors of ", "prime factorization of "],
    ) {
        if let Ok(n) = rest.trim().parse::<i128>() {
            let fac = prime_factors(n.abs())?;
            let parts: Vec<String> = fac.iter().map(|f| f.to_string()).collect();
            return Ok(format!("{n} = {}", parts.join(" × ")));
        }
    }
    // is N prime / N prime
    {
        let t = low
            .strip_prefix("is ")
            .unwrap_or(&low)
            .trim_end_matches('?')
            .trim();
        for suffix in [" a prime number", " prime"] {
            if let Some(num) = t.strip_suffix(suffix) {
                if let Ok(p) = num.trim().parse::<i128>() {
                    return Ok(format!(
                        "{p}{}",
                        if is_prime(p) { " is prime ✓" } else { " is not prime" }
                    ));
                }
            }
        }
    }
    // gcd / lcm
    for (names, is_gcd) in [
        (vec!["gcd", "greatest common divisor"], true),
        (vec!["lcm", "least common multiple"], false),
    ] {
        for name in names {
            if let Some(rest) = low.strip_prefix(name) {
                let rest = rest.strip_prefix(" of").unwrap_or(rest).trim();
                let nums: Vec<&str> = rest.split_whitespace().filter(|w| *w != "and").collect();
                if nums.len() == 2 {
                    if let (Ok(a), Ok(b)) =
                        (nums[0].parse::<i128>(), nums[1].parse::<i128>())
                    {
                        let g = gcd_i128(a, b);
                        let v = if is_gcd {
                            g
                        } else if g == 0 {
                            0
                        } else {
                            (a / g * b).abs()
                        };
                        return Ok(format!(
                            "{}({a},{b}) = {v}",
                            if is_gcd { "gcd" } else { "lcm" }
                        ));
                    }
                }
            }
        }
    }
    // plot X
    if let Some(rest) = strip_any_prefix(&low, &["plot ", "graph "]) {
        return Ok(format!("plotting {}", rest.trim()));
    }
    // convert X unit to unit
    {
        let t = low.strip_prefix("convert ").unwrap_or(&low).trim();
        if let Some((left, target)) = t.split_once(" to ").or_else(|| t.split_once(" in ")) {
            let left = left.trim();
            let target = target.trim();
            if let Some((val, used)) = scan_number(left) {
                let unit = left[used..].trim();
                if !unit.is_empty()
                    && unit
                        .chars()
                        .all(|c| c.is_ascii_alphabetic() || c == '/' || c == '^')
                    && target
                        .chars()
                        .all(|c| c.is_ascii_alphabetic() || c == '/' || c == '^')
                {
                    let r = unit_calc(&format!("{val}{unit}"))?;
                    let shown = format_unit(&Quantity {
                        value: r.value,
                        dim: r.dim,
                        unit: target.to_string(),
                    });
                    return Ok(format!("{val} {unit} = {shown}"));
                }
            }
        }
    }
    // X percent of Y
    {
        let t = low.trim();
        let pct = t
            .split_once("% of ")
            .or_else(|| t.split_once(" percent of "));
        if let Some((num, rest)) = pct {
            if let Ok(p) = num.trim().parse::<f64>() {
                let v = fmt_eval(&format!("{p}/100*({})", rest.trim()))?;
                return Ok(format!("{p}% of {} = {v}", rest.trim()));
            }
        }
    }
    // average/mean of list
    if let Some(rest) = strip_any_prefix(&low, &["average of ", "mean of "]) {
        let nums: Vec<f64> = rest
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|w| !w.is_empty())
            .filter_map(|w| w.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .collect();
        if nums.is_empty() {
            return Err("no numbers found".to_string());
        }
        let avg = stats_mean(&nums)?;
        return Ok(format!("mean = {}  (n={})", fmt_f64(avg), nums.len()));
    }
    // standard deviation
    if let Some(rest) = strip_any_prefix(
        &low,
        &["standard deviation of ", "std dev of ", "stddev of "],
    ) {
        let nums: Vec<f64> = rest
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|w| !w.is_empty())
            .filter_map(|w| w.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .collect();
        if nums.len() < 2 {
            return Err("need ≥2 numbers".to_string());
        }
        let sd = stats_std_sample(&nums)?;
        return Ok(format!("σ = {}  (sample, n={})", fmt_f64(sd), nums.len()));
    }
    // expand (symbolic in JS via DiffEngine)
    if low.starts_with("expand ") {
        return Err("expand unavailable".to_string());
    }
    // laplace of X
    if let Some(rest) = strip_any_prefix(&low, &["laplace of ", "laplace ", "l{"]) {
        let lf = rest.trim().trim_end_matches('}').trim();
        let lf = lf.strip_prefix("of ").unwrap_or(lf).trim();
        return Ok(format!("L{{{lf}}} = {}", laplace_transform(lf)?));
    }
    // limit of X as x approaches A
    if let Some((expr, point)) = low.split_once(" as x ") {
        let expr = expr
            .strip_prefix("limit of ")
            .unwrap_or(expr)
            .trim()
            .to_string();
        let point = point
            .strip_prefix("approaches ")
            .or_else(|| point.strip_prefix("-> "))
            .or_else(|| point.strip_prefix("→ "))
            .unwrap_or(point)
            .trim();
        let a = eval_str(point)?;
        let lv = numeric_limit(
            |x| eval_str(&subst_var(&expr, 'x', x)).unwrap_or(f64::NAN),
            a,
        )?;
        return Ok(format!("lim(x→{point}) {expr} = {}", fmt_f64(lv)));
    }
    // sum from A to B of EXPR (variable k)
    {
        let t = low.strip_prefix("sum ").unwrap_or(&low).trim();
        if let Some(rest) = t.strip_prefix("from ") {
            if let Some((a_str, rest2)) = rest.split_once(" to ") {
                if let Some((b_str, expr)) = rest2.split_once(" of ") {
                    let a = eval_str(a_str.trim())?.round() as i64;
                    let b = eval_str(b_str.trim())?.round() as i64;
                    let expr = expr.trim().to_string();
                    let total = sigma_sum(
                        |k| eval_str(&subst_var(&expr, 'k', k as f64)).unwrap_or(f64::NAN),
                        a,
                        b,
                    )?;
                    return Ok(format!(
                        "Σ[{},{}] {expr} = {}",
                        a_str.trim(),
                        b_str.trim(),
                        fmt_f64(total)
                    ));
                }
            }
        }
    }
    // Nth prime
    {
        let t = low
            .strip_prefix("what is the ")
            .unwrap_or(&low)
            .trim_end_matches('?')
            .trim();
        if let Some(num) = t.strip_suffix(" prime") {
            let num = num.trim();
            for suf in ["st", "nd", "rd", "th"] {
                if let Some(digits) = num.strip_suffix(suf) {
                    if let Ok(n) = digits.parse::<u64>() {
                        return Ok(format!("p({n}) = {}", nth_prime(n)?));
                    }
                }
            }
        }
    }
    // X in binary/hex/octal
    if let Some((num, base_name)) = low.split_once(" in ") {
        let base = match base_name.trim() {
            "binary" => Some(2),
            "hex" | "hexadecimal" => Some(16),
            "octal" => Some(8),
            _ => None,
        };
        if let (Some(base), Ok(nv)) = (base, num.trim().parse::<i128>()) {
            return Ok(format!(
                "{} = {} ({})",
                num.trim(),
                to_base(nv, base)?,
                base_name.trim()
            ));
        }
    }
    // sqrt of X, X squared, X cubed
    if let Some(rest) = strip_any_prefix(&low, &["square root of ", "sqrt of "]) {
        let rest = rest.trim();
        return Ok(format!("√({rest}) = {}", fmt_eval(&format!("sqrt({rest})"))?));
    }
    if let Some(rest) = low.strip_suffix(" squared") {
        let rest = rest.trim();
        return Ok(format!("({rest})² = {}", fmt_eval(&format!("({rest})^2"))?));
    }
    if let Some(rest) = low.strip_suffix(" cubed") {
        let rest = rest.trim();
        return Ok(format!("({rest})³ = {}", fmt_eval(&format!("({rest})^3"))?));
    }
    // trig of
    for fname in ["sin", "cos", "tan"] {
        if let Some(rest) = low.strip_prefix(&format!("{fname} of ")) {
            let rest = rest.trim();
            return Ok(format!(
                "{fname}({rest}) = {}",
                fmt_eval(&format!("{fname}({rest})"))?
            ));
        }
    }
    // element lookup
    {
        let t = low.strip_prefix("element ").unwrap_or(&low).trim();
        if let Some(rest) = strip_any_prefix(t, &["atomic mass of ", "mass of "]) {
            let e = element_lookup(rest.trim())?;
            return Ok(format!("{} atomic mass = {} u", e.name, trim_sig(e.mass, 10)));
        }
        if low.starts_with("element ") {
            return Ok(element_info(t)?);
        }
    }
    // molar mass of compound like H2O (original case)
    if low.starts_with("molar mass of ") {
        let formula = s["molar mass of ".len()..].trim();
        let total = molar_mass(formula)?;
        return Ok(format!("M({formula}) = {total:.3} g/mol"));
    }
    // fallback: raw expression
    if let Ok(v) = eval_expression(&s) {
        if v.value.is_finite() {
            return Ok(format!("{s} = {}", format_calc_value_full(&v)));
        }
    }
    Err("I don't understand yet. Try: 'integrate x^2 from 0 to 1', 'derivative of sin(x)', 'solve x^2=4', 'factor 360', 'is 97 prime', 'plot sin(x)'".to_string())
}

fn strip_any_prefix<'a>(s: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    for p in prefixes {
        if let Some(rest) = s.strip_prefix(p) {
            return Some(rest);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn unit_length_mass_time() {
        assert!(approx(convert_unit(1.0, "km", "m").unwrap(), 1000.0, 1e-9));
        assert!(approx(convert_unit(1.0, "mi", "km").unwrap(), 1.609344, 1e-9));
        assert!(approx(convert_unit(1.0, "lb", "kg").unwrap(), 0.45359237, 1e-12));
        assert!(approx(convert_unit(2.0, "h", "min").unwrap(), 120.0, 1e-9));
        assert!(approx(convert_unit(1.0, "GB", "MB").unwrap(), 1024.0, 1e-9));
        assert!(approx(convert_unit(180.0, "deg", "rad").unwrap(), PI, 1e-9));
        assert!(approx(convert_unit(60.0, "mph", "km/h").unwrap(), 96.56064, 1e-6));
        assert!(approx(convert_unit(1.0, "acre", "m²").unwrap(), 4046.8564224, 1e-6));
        assert!(approx(convert_unit(1.0, "gal", "L").unwrap(), 3.785411784, 1e-9));
        assert!(approx(convert_unit(1.0, "atm", "kPa").unwrap(), 101.325, 1e-9));
        assert!(approx(convert_unit(1.0, "kWh", "J").unwrap(), 3_600_000.0, 1e-6));
    }

    #[test]
    fn unit_temperature_offsets() {
        assert!(approx(convert_unit(100.0, "C", "F").unwrap(), 212.0, 1e-9));
        assert!(approx(convert_unit(32.0, "F", "C").unwrap(), 0.0, 1e-9));
        assert!(approx(convert_unit(0.0, "C", "K").unwrap(), 273.15, 1e-9));
        assert!(approx(convert_unit(-40.0, "C", "F").unwrap(), -40.0, 1e-9));
        assert!(approx(convert_unit(491.67, "R", "C").unwrap(), 0.0, 1e-9));
        assert!(approx(convert_unit(671.67, "R", "F").unwrap(), 212.0, 1e-9));
    }

    #[test]
    fn unit_errors_fail_closed() {
        assert!(convert_unit(1.0, "km", "kg").is_err());
        assert!(convert_unit(1.0, "furlong", "m").is_err());
        assert!(convert_unit(1.0, "C", "m").is_err());
        assert_eq!(unit_dimension("km").unwrap(), "Length");
        assert_eq!(unit_dimension("F").unwrap(), "Temperature");
        assert!(unit_dimension("parsec").is_err());
        assert_eq!(unit_categories().len(), 11);
        assert_eq!(units_in("Temperature").unwrap(), vec!["C", "F", "K", "R"]);
    }

    #[test]
    fn unit_expression_dimensional() {
        // 3 km / 2 h = 0.41666... m/s (JS scaler: km/h only at >= 10 m/s)
        let (v, u) = eval_unit_expression("3 km / 2 h").unwrap();
        assert!(approx(v, 3000.0 / 7200.0, 1e-12));
        assert_eq!(u, "m/s");
        let (v, u) = eval_unit_expression("36 km / 1 hr").unwrap();
        assert!(approx(v, 36.0, 1e-9));
        assert_eq!(u, "km/h");
        // force: 2kg * 9.8m/s^2 = 19.6 N
        let (v, u) = eval_unit_expression("2kg * 9.8m/s^2").unwrap();
        assert!(approx(v, 19.6, 1e-9));
        assert_eq!(u, "N");
        // addition same dimension: 1 km + 500 m = 1.5 km
        let (v, u) = eval_unit_expression("1km + 500m").unwrap();
        assert!(approx(v, 1.5, 1e-12));
        assert_eq!(u, "km");
        assert!(eval_unit_expression("1km + 1kg").is_err());
        assert!(eval_unit_expression("5 furlongs").is_err());
        assert_eq!(format_unit(&unit_calc("1500m").unwrap()), "1.5 km");
    }

    #[test]
    fn unit_calc_multibyte_parse_error_no_panic() {
        // Regression: error preview sliced &rest[..10] by bytes and
        // panicked mid-char on multibyte input (runner panic
        // calc_tools.rs:614 "end byte boundary").
        for src in ["\u{221a}\u{221a}\u{221a}\u{221a}2", "\u{3c0}\u{3c0}\u{3c0}\u{3c0}\u{3c0}\u{3c0}",
                    "3 km + \u{221a}\u{221a}\u{221a}\u{221a}", "\u{1f600}\u{1f600}\u{1f600}"] {
            let err = unit_calc(src).unwrap_err();
            assert!(err.starts_with("parse error at: "), "{src:?} -> {err}");
        }
    }

    #[test]
    fn programmer_bases() {
        assert_eq!(to_base(255, 16).unwrap(), "FF");
        assert_eq!(to_base(10, 2).unwrap(), "1010");
        assert_eq!(to_base(-10, 2).unwrap(), "-1010");
        assert_eq!(to_base(0, 8).unwrap(), "0");
        assert_eq!(from_base("FF", 16).unwrap(), 255);
        assert_eq!(from_base("1010", 2).unwrap(), 10);
        assert_eq!(from_base("-ff", 16).unwrap(), -255);
        assert_eq!(from_base("1_0000", 2).unwrap(), 16);
        assert!(from_base("2", 2).is_err());
        assert!(to_base(10, 17).is_err());
    }

    #[test]
    fn programmer_bitwise_and_width() {
        assert_eq!(bitwise("and", 0b1100, 0b1010).unwrap(), 0b1000);
        assert_eq!(bitwise("or", 0b1100, 0b1010).unwrap(), 0b1110);
        assert_eq!(bitwise("xor", 0b1100, 0b1010).unwrap(), 0b0110);
        assert_eq!(bitwise("not", 0, 0).unwrap(), -1);
        assert_eq!(bitwise("shl", 1, 10).unwrap(), 1024);
        assert_eq!(bitwise("shr", -16, 2).unwrap(), -4);
        assert!(bitwise("nand", 1, 1).is_err());
        // 8-bit wrap: NOT 0 = 255, -1 signed = -1, 0xFF fmt
        assert_eq!(prog_op("NOT", 0, 0, 8).unwrap(), 255);
        assert_eq!(prog_op("<<", 1, 8, 8).unwrap(), 0);
        assert_eq!(prog_op(">>", -16, 2, 8).unwrap(), 252); // arithmetic: -4 & 0xFF
        assert_eq!(signed_prog(255, 8).unwrap(), -1);
        assert_eq!(signed_prog(127, 8).unwrap(), 127);
        assert_eq!(fmt_prog(-1, 16, 8).unwrap(), "FF");
    }

    #[test]
    fn matrix_ops() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        let b = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
        assert_eq!(
            matrix_add(&a, &b).unwrap(),
            vec![vec![6.0, 8.0], vec![10.0, 12.0]]
        );
        assert_eq!(
            matrix_sub(&b, &a).unwrap(),
            vec![vec![4.0, 4.0], vec![4.0, 4.0]]
        );
        assert_eq!(
            matrix_mul(&a, &b).unwrap(),
            vec![vec![19.0, 22.0], vec![43.0, 50.0]]
        );
        assert_eq!(
            matrix_transpose(&a).unwrap(),
            vec![vec![1.0, 3.0], vec![2.0, 4.0]]
        );
        assert!(matrix_add(&a, &vec![vec![1.0]]).is_err());
        assert!(matrix_mul(&a, &vec![vec![1.0, 2.0, 3.0]]).is_err());
    }

    #[test]
    fn matrix_det_inv_solve() {
        let a = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
        assert!(approx(matrix_determinant(&a).unwrap(), -2.0, 1e-12));
        let inv = matrix_inverse(&a).unwrap();
        assert!(approx(inv[0][0], -2.0, 1e-12));
        assert!(approx(inv[0][1], 1.0, 1e-12));
        assert!(approx(inv[1][0], 1.5, 1e-12));
        assert!(approx(inv[1][1], -0.5, 1e-12));
        let singular = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
        assert_eq!(matrix_determinant(&singular).unwrap(), 0.0);
        assert!(matrix_inverse(&singular).is_err());
        // 2x + y = 5, x + 3y = 10 -> x=1, y=3
        let x = solve_linear(&vec![vec![2.0, 1.0], vec![1.0, 3.0]], &[5.0, 10.0]).unwrap();
        assert!(approx(x[0], 1.0, 1e-12) && approx(x[1], 3.0, 1e-12));
        // 3x3 det known: [[2,0,1],[1,3,2],[0,1,1]] det = 2*(3-2)+1*(1-0)=3
        let m3 = vec![
            vec![2.0, 0.0, 1.0],
            vec![1.0, 3.0, 2.0],
            vec![0.0, 1.0, 1.0],
        ];
        assert!(approx(matrix_determinant(&m3).unwrap(), 3.0, 1e-12));
    }

    #[test]
    fn stats_basics() {
        let xs = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert_eq!(stats_sum(&xs).unwrap(), 40.0);
        assert_eq!(stats_mean(&xs).unwrap(), 5.0);
        assert_eq!(stats_median(&xs).unwrap(), 4.5);
        assert_eq!(stats_mode(&xs).unwrap(), vec![4.0]);
        assert_eq!(stats_min(&xs).unwrap(), 2.0);
        assert_eq!(stats_max(&xs).unwrap(), 9.0);
        // classic example: population variance 4, std 2
        assert!(approx(stats_variance_population(&xs).unwrap(), 4.0, 1e-12));
        assert!(approx(stats_std_population(&xs).unwrap(), 2.0, 1e-12));
        assert!(approx(
            stats_variance_sample(&xs).unwrap(),
            32.0 / 7.0,
            1e-12
        ));
        assert_eq!(stats_mode(&[1.0, 2.0, 3.0]).unwrap(), Vec::<f64>::new());
        assert_eq!(parse_list("1, 2;3 4").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(parse_list("1, x").is_err());
        assert!(stats_mean(&[]).is_err());
    }

    #[test]
    fn regression_and_fits() {
        let pairs = [(1.0, 2.0), (2.0, 4.0), (3.0, 6.0), (4.0, 8.0)];
        let (m, b, r2) = linear_regression(&pairs).unwrap();
        assert!(approx(m, 2.0, 1e-12) && approx(b, 0.0, 1e-12) && approx(r2, 1.0, 1e-12));
        // y = x^2 + 1
        let (c, r2) = fit_polynomial(&[0.0, 1.0, 2.0, 3.0], &[1.0, 2.0, 5.0, 10.0], 2).unwrap();
        assert!(approx(c[0], 1.0, 1e-9) && approx(c[1], 0.0, 1e-9) && approx(c[2], 1.0, 1e-9));
        assert!(approx(r2, 1.0, 1e-9));
        // y = 3 e^(0.5 x)
        let xs: [f64; 3] = [0.0, 1.0, 2.0];
        let ys: Vec<f64> = xs.iter().map(|x| 3.0 * (0.5 * x).exp()).collect();
        let (a, b, r2) = fit_exponential(&xs, &ys).unwrap();
        assert!(approx(a, 3.0, 1e-9) && approx(b, 0.5, 1e-9) && approx(r2, 1.0, 1e-9));
        // y = 2 x^3
        let (a, b, _) = fit_power(&[1.0, 2.0, 3.0], &[2.0, 16.0, 54.0]).unwrap();
        assert!(approx(a, 2.0, 1e-9) && approx(b, 3.0, 1e-9));
    }

    #[test]
    fn quadratic_and_linear_solvers() {
        let roots = solve_quadratic(1.0, -5.0, 6.0).unwrap();
        assert!(approx(roots[0].0, 3.0, 1e-12) && approx(roots[1].0, 2.0, 1e-12));
        let roots = solve_quadratic(1.0, 0.0, 1.0).unwrap();
        assert!(approx(roots[0].0, 0.0, 1e-12) && approx(roots[0].1, 1.0, 1e-12));
        assert!(approx(roots[1].1, -1.0, 1e-12));
        assert_eq!(solve_quadratic(1.0, -2.0, 1.0).unwrap().len(), 1);
        assert!(solve_quadratic(0.0, 1.0, 1.0).is_err());
        assert!(approx(solve_linear_eq(2.0, 3.0, 7.0).unwrap(), 2.0, 1e-12));
        let (x, y) = solve_lin2(2.0, 1.0, 5.0, 1.0, 3.0, 10.0).unwrap();
        assert!(approx(x, 1.0, 1e-12) && approx(y, 3.0, 1e-12));
        // x+y+z=6, x-y+z=2, x+y-z=0 -> x=1,y=2,z=3
        let (x, y, z) = solve_lin3(1.0, 1.0, 1.0, 6.0, 1.0, -1.0, 1.0, 2.0, 1.0, 1.0, -1.0, 0.0)
            .unwrap();
        assert!(approx(x, 1.0, 1e-12) && approx(y, 2.0, 1e-12) && approx(z, 3.0, 1e-12));
    }

    #[test]
    fn numeric_methods() {
        assert!(approx(
            numeric_derivative(|x| x * x, 3.0).unwrap(),
            6.0,
            1e-6
        ));
        assert!(approx(
            numeric_integral(|x| x * x, 0.0, 1.0).unwrap(),
            1.0 / 3.0,
            1e-10
        ));
        assert!(approx(
            numeric_integral(|x| x.sin(), 0.0, PI).unwrap(),
            2.0,
            1e-10
        ));
        assert!(approx(
            numeric_integral(|x| x, 1.0, 0.0).unwrap(),
            -0.5,
            1e-12
        ));
        let root = find_root_bisection(|x| x * x - 2.0, 0.0, 2.0).unwrap();
        assert!(approx(root, 2.0f64.sqrt(), 1e-12));
        assert!(find_root_bisection(|x| x * x + 1.0, -1.0, 1.0).is_err());
        let root = numeric_root(|x| x.cos() - x, 0.5).unwrap();
        assert!(approx(root, 0.7390851332151607, 1e-10));
        assert_eq!(sigma_sum(|n| n as f64, 1, 100).unwrap(), 5050.0);
        assert!(approx(
            numeric_limit(|x| x.sin() / x, 0.0).unwrap(),
            1.0,
            1e-6
        ));
        assert!(numeric_limit(|x| 1.0 / x, 0.0).is_err());
        assert!(approx(
            double_integral(|x, y| x * y, 0.0, 1.0, 0.0, 1.0).unwrap(),
            0.25,
            1e-9
        ));
    }

    #[test]
    fn rk4_exponential() {
        let pts = rk4(|_, y| y, 0.0, 1.0, 1.0, 200).unwrap();
        assert_eq!(pts.len(), 201);
        assert!(approx(pts[200].1, std::f64::consts::E, 1e-9));
        assert!(rk4(|_, y| y, 0.0, 1.0, 1.0, 10001).is_err());
    }

    #[test]
    fn number_theory() {
        assert_eq!(mod_pow(2, 10, 1000).unwrap(), 24);
        assert_eq!(mod_pow(3, 0, 7).unwrap(), 1);
        assert_eq!(mod_pow(-2, 3, 5).unwrap(), 2); // -8 mod 5
        assert!(is_prime(97));
        assert!(!is_prime(91));
        assert!(is_prime(2) && !is_prime(1) && !is_prime(-7));
        assert!(is_prime(2_147_483_647)); // Mersenne prime 2^31-1
        assert!(!is_prime(561)); // Carmichael number
        assert_eq!(prime_factors(360).unwrap(), vec![2, 2, 2, 3, 3, 5]);
        assert_eq!(prime_factors(97).unwrap(), vec![97]);
        assert!(prime_factors(1).is_err());
        assert_eq!(mod_inv(3, 11).unwrap(), 4);
        assert!(mod_inv(2, 4).is_err());
        assert_eq!(totient(36).unwrap(), 12);
        assert_eq!(totient(97).unwrap(), 96);
        assert_eq!(nth_prime(1).unwrap(), 2);
        assert_eq!(nth_prime(100).unwrap(), 541);
        assert_eq!(nth_prime(1000).unwrap(), 7919);
        assert_eq!(prime_pi(100).unwrap(), 25);
        assert_eq!(prime_pi(1000).unwrap(), 168);
    }

    #[test]
    fn fractions_and_continued() {
        let r = fraction_approx(PI, 1000).unwrap();
        assert_eq!((r.num, r.den), (355, 113));
        let r = fraction_approx(0.75, 100).unwrap();
        assert_eq!((r.num, r.den), (3, 4));
        let r = fraction_approx(-1.5, 100).unwrap();
        assert_eq!((r.num, r.den), (-3, 2));
        let (terms, conv) = continued_fraction(PI, 5).unwrap();
        assert_eq!(terms, vec![3, 7, 15, 1, 292]);
        assert!(approx(conv[1], 22.0 / 7.0, 1e-12));
        assert!(approx(conv[3], 355.0 / 113.0, 1e-12));
    }

    #[test]
    fn complex_arithmetic() {
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, 4.0);
        assert_eq!(a.add(b), Complex::new(4.0, 6.0));
        assert_eq!(a.mul(b), Complex::new(-5.0, 10.0));
        let q = Complex::new(1.0, 1.0).div(Complex::new(1.0, -1.0)).unwrap();
        assert!(approx(q.re, 0.0, 1e-12) && approx(q.im, 1.0, 1e-12));
        assert!(a.div(Complex::new(0.0, 0.0)).is_err());
        assert!(approx(Complex::new(3.0, 4.0).abs(), 5.0, 1e-12));
        assert!(approx(Complex::new(0.0, 1.0).arg(), PI / 2.0, 1e-12));
        // i^4 = 1, (1+i)^2 = 2i
        assert_eq!(
            Complex::new(0.0, 1.0).pow(4).unwrap(),
            Complex::new(1.0, 0.0)
        );
        let sq = Complex::new(1.0, 1.0).pow(2).unwrap();
        assert!(approx(sq.re, 0.0, 1e-12) && approx(sq.im, 2.0, 1e-12));
        assert_eq!(parse_complex("3+4i").unwrap(), Complex::new(3.0, 4.0));
        assert_eq!(parse_complex("-i").unwrap(), Complex::new(0.0, -1.0));
        assert_eq!(parse_complex("2.5").unwrap(), Complex::new(2.5, 0.0));
        assert_eq!(format_complex(Complex::new(3.0, -4.0), 10), "3-4i");
    }

    #[test]
    fn complex_evaluator() {
        let v = eval_complex("(1+i)*(1-i)").unwrap();
        assert!(approx(v.re, 2.0, 1e-12) && approx(v.im, 0.0, 1e-12));
        let v = eval_complex("exp(i*pi)").unwrap(); // Euler identity
        assert!(approx(v.re, -1.0, 1e-12) && approx(v.im, 0.0, 1e-12));
        let v = eval_complex("sqrt(-4)").unwrap();
        assert!(approx(v.re, 0.0, 1e-12) && approx(v.im, 2.0, 1e-12));
        let v = eval_complex("i^2").unwrap();
        assert!(approx(v.re, -1.0, 1e-12));
        let v = eval_complex_with_z("z^2+1", Complex::new(0.0, 1.0)).unwrap();
        assert!(approx(v.re, 0.0, 1e-12) && approx(v.im, 0.0, 1e-12));
        let v = eval_complex("conj(3+4*i)").unwrap();
        assert_eq!(v, Complex::new(3.0, -4.0));
        assert!(eval_complex("1/0").is_err());
        assert!(eval_complex("foo(1)").is_err());
        assert!(eval_complex("1+").is_err());
    }

    #[test]
    fn tvm_known_cases() {
        // PV -1000 at 10% for 5 years -> FV 1610.51
        let t = Tvm { pv: -1000.0, fv: 0.0, pmt: 0.0, rate: 10.0, nper: 5.0 };
        assert!(approx(tvm_solve(t, "fv").unwrap(), 1610.51, 1e-9));
        // solve back for pv
        let t = Tvm { pv: 0.0, fv: 1610.51, pmt: 0.0, rate: 10.0, nper: 5.0 };
        assert!(approx(tvm_solve(t, "pv").unwrap(), -1000.0, 1e-9));
        // solve rate
        let t = Tvm { pv: -1000.0, fv: 1610.51, pmt: 0.0, rate: 0.0, nper: 5.0 };
        assert!(approx(tvm_solve(t, "rate").unwrap(), 10.0, 1e-9));
        // solve nper
        let t = Tvm { pv: -1000.0, fv: 1610.51, pmt: 0.0, rate: 10.0, nper: 0.0 };
        assert!(approx(tvm_solve(t, "nper").unwrap(), 5.0, 1e-9));
        // annuity: PV -10000, 5%, 10 periods -> pmt = 1295.0457...
        let t = Tvm { pv: -10000.0, fv: 0.0, pmt: 0.0, rate: 5.0, nper: 10.0 };
        assert!(approx(tvm_solve(t, "pmt").unwrap(), 1295.0457496545662, 1e-9));
        // zero rate
        let t = Tvm { pv: -1200.0, fv: 0.0, pmt: 100.0, rate: 0.0, nper: 12.0 };
        assert!(approx(tvm_solve(t, "fv").unwrap(), 0.0, 1e-12));
        assert!(tvm_solve(t, "bogus").is_err());
    }

    #[test]
    fn distributions_known_values() {
        assert!(approx(erf(0.0), 0.0, 1e-12));
        assert!(approx(erf(1.0), 0.8427007929497149, 2e-7));
        assert!(approx(erf(-1.0), -0.8427007929497149, 2e-7));
        assert!(approx(
            normal_pdf(0.0, 0.0, 1.0).unwrap(),
            0.3989422804014327,
            1e-12
        ));
        assert!(approx(normal_cdf(0.0, 0.0, 1.0).unwrap(), 0.5, 1e-9));
        assert!(approx(
            normal_cdf(1.0, 0.0, 1.0).unwrap(),
            0.8413447460685429,
            2e-7
        ));
        assert!(normal_cdf(0.0, 0.0, 0.0).is_err());
        assert!(approx(binomial_pmf(10, 3, 0.5).unwrap(), 0.1171875, 1e-12));
        assert!(approx(binomial_cdf(10, 10, 0.5).unwrap(), 1.0, 1e-12));
        assert!(approx(
            binomial_cdf(10, 3, 0.5).unwrap(),
            0.171875,
            1e-12
        ));
        assert!(approx(
            poisson_pmf(2.0, 3).unwrap(),
            0.1804470443154836,
            1e-12
        ));
        assert!(binomial_pmf(10, 3, 1.5).is_err());
    }

    #[test]
    fn vectors() {
        assert_eq!(vec_dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0);
        assert_eq!(
            vec_cross(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]).unwrap(),
            [0.0, 0.0, 1.0]
        );
        assert!(approx(vec_mag(&[3.0, 4.0]).unwrap(), 5.0, 1e-12));
        assert!(approx(
            vec_angle(&[1.0, 0.0], &[0.0, 1.0]).unwrap(),
            PI / 2.0,
            1e-12
        ));
        assert!(vec_cross(&[1.0, 2.0], &[3.0, 4.0]).is_err());
    }

    #[test]
    fn dates_jdn() {
        assert_eq!(julian_day_number(2000, 1, 1).unwrap(), 2451545);
        assert_eq!(julian_day_number(1970, 1, 1).unwrap(), 2440588);
        assert_eq!(from_julian_day_number(2451545), (2000, 1, 1));
        assert_eq!(days_between((2026, 1, 1), (2027, 1, 1)).unwrap(), 365);
        assert_eq!(days_between((2024, 1, 1), (2025, 1, 1)).unwrap(), 366); // leap
        assert_eq!(add_days((2026, 12, 25), 7).unwrap(), (2027, 1, 1));
        assert_eq!(weekday(2000, 1, 1).unwrap(), "Saturday");
        assert_eq!(weekday(2026, 12, 25).unwrap(), "Friday");
        assert!(julian_day_number(2026, 13, 1).is_err());
    }

    #[test]
    fn triangles() {
        let t = triangle_sss(3.0, 4.0, 5.0).unwrap();
        assert!(approx(t.angle_c, 90.0, 1e-9));
        assert!(approx(t.area, 6.0, 1e-12));
        assert!(triangle_sss(1.0, 1.0, 5.0).is_err());
        let t = triangle_sas(3.0, 90.0, 4.0).unwrap();
        assert!(approx(t.c, 5.0, 1e-12));
        let t = triangle_asa(45.0, 10.0, 45.0).unwrap();
        assert!(approx(t.angle_c, 90.0, 1e-12));
        assert!(approx(t.a, 10.0 / 2.0f64.sqrt(), 1e-9));
    }

    #[test]
    fn poly_roots_and_eigen() {
        // x^2 - 1 = (x-1)(x+1)
        let roots = poly_roots(&[1.0, 0.0, -1.0]).unwrap();
        assert!(approx(roots[0].re, -1.0, 1e-9) && approx(roots[1].re, 1.0, 1e-9));
        // x^3 - 6x^2 + 11x - 6 = (x-1)(x-2)(x-3)
        let roots = poly_roots(&[1.0, -6.0, 11.0, -6.0]).unwrap();
        for (r, expect) in roots.iter().zip([1.0, 2.0, 3.0]) {
            assert!(approx(r.re, expect, 1e-9) && r.im.abs() < 1e-9);
        }
        let e = eigen2([[2.0, 1.0], [1.0, 2.0]]).unwrap();
        assert!(approx(e[0].re, 3.0, 1e-12) && approx(e[1].re, 1.0, 1e-12));
        let e = eigen2([[0.0, -1.0], [1.0, 0.0]]).unwrap(); // rotation: +-i
        assert!(approx(e[0].im, 1.0, 1e-12) && approx(e[1].im, -1.0, 1e-12));
    }

    #[test]
    fn newton_system_circle_line() {
        // x^2 + y^2 = 25, x - y = 1 -> (4, 3) from (3, 2)
        let (x, y, _, converged) = newton_system(
            |x, y| x * x + y * y - 25.0,
            |x, y| x - y - 1.0,
            3.0,
            2.0,
        )
        .unwrap();
        assert!(converged);
        assert!(approx(x, 4.0, 1e-9) && approx(y, 3.0, 1e-9));
    }

    #[test]
    fn laplace_rules() {
        assert_eq!(laplace_transform("1").unwrap(), "1/s");
        assert_eq!(laplace_transform("t^2").unwrap(), "2/s^3");
        assert_eq!(laplace_transform("exp(2*t)").unwrap(), "1/(s-2)");
        assert_eq!(laplace_transform("sin(3*t)").unwrap(), "3/(s^2+3^2)");
        assert_eq!(laplace_transform("cos(t)").unwrap(), "s/(s^2+1)");
        assert_eq!(
            laplace_transform("2*t + sin(t)").unwrap(),
            "2*(1/s^2) + 1/(s^2+1)"
        );
        assert!(laplace_transform("sqrt(t)").is_err());
    }

    #[test]
    fn inequality_solver() {
        // x^2 - 5x + 6 < 0 -> (2, 3)
        assert_eq!(solve_inequality(1.0, -5.0, 6.0, "<").unwrap(), "(2, 3)");
        assert_eq!(
            solve_inequality(1.0, -5.0, 6.0, ">=").unwrap(),
            "(-∞, 2] ∪ [3, ∞)"
        );
        // 2x - 4 > 0 -> (2, ∞)
        assert_eq!(solve_inequality(0.0, 2.0, -4.0, ">").unwrap(), "(2, ∞)");
        // x^2 + 1 > 0 always
        assert_eq!(solve_inequality(1.0, 0.0, 1.0, ">").unwrap(), "(-∞, ∞)");
        assert!(solve_inequality(1.0, 0.0, 0.0, "!=").is_err());
    }

    #[test]
    fn dft_known() {
        // constant signal: all energy in bin 0
        let bins = dft(&[1.0, 1.0, 1.0, 1.0]).unwrap();
        assert!(approx(bins[0].re, 4.0, 1e-12));
        assert!(bins[1].abs() < 1e-12 && bins[2].abs() < 1e-12);
        // impulse: flat spectrum
        let bins = dft(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        for b in &bins {
            assert!(approx(b.abs(), 1.0, 1e-12));
        }
        assert!(dft(&[]).is_err());
    }

    #[test]
    fn truth_tables() {
        let (vars, rows) = truth_table_rows("A & B").unwrap();
        assert_eq!(vars, vec!['A', 'B']);
        assert_eq!(
            rows,
            vec![vec![0, 0, 0], vec![0, 1, 0], vec![1, 0, 0], vec![1, 1, 1]]
        );
        // precedence: !A | B & C == (!A) | (B & C)
        let (_, rows) = truth_table_rows("!A | B & C").unwrap();
        assert_eq!(rows[0], vec![0, 0, 0, 1]);
        assert_eq!(rows[7], vec![1, 1, 1, 1]);
        assert_eq!(rows[4], vec![1, 0, 0, 0]);
        // xor
        let (_, rows) = truth_table_rows("A ^ B").unwrap();
        assert_eq!(rows[1][2], 1);
        assert_eq!(rows[3][2], 0);
        assert!(truth_table_rows("A &").is_err());
        assert!(truth_table("A | B").unwrap().contains("result"));
    }

    #[test]
    fn elements_and_constants() {
        assert_eq!(ELEMENTS.len(), 118);
        let fe = element_lookup("Fe").unwrap();
        assert_eq!(fe.n, 26);
        assert_eq!(fe.name, "Iron");
        assert!(approx(fe.mass, 55.845, 1e-12));
        assert_eq!(element_lookup("gold").unwrap().sym, "Au");
        assert_eq!(element_lookup("1").unwrap().sym, "H");
        assert!(element_lookup("Xx").is_err());
        assert!(element_info("O").unwrap().contains("Oxygen (O), Z=8"));
        // H2O: 2*1.008 + 15.999 = 18.015
        assert!(approx(molar_mass("H2O").unwrap(), 18.015, 1e-9));
        // C6H12O6: 6*12.011 + 12*1.008 + 6*15.999 = 180.156
        assert!(approx(molar_mass("C6H12O6").unwrap(), 180.156, 1e-9));
        let c = constant_info("c").unwrap();
        assert_eq!(c.2, 299792458.0);
        assert_eq!(CONSTANTS_LIB.len(), 28);
    }

    #[test]
    fn words_and_nl() {
        assert_eq!(words_to_numbers("twenty one"), "21");
        assert_eq!(words_to_numbers("one hundred five"), "105");
        assert_eq!(nl_ask("factor 360").unwrap(), "360 = 2 × 2 × 2 × 3 × 3 × 5");
        assert_eq!(nl_ask("is 97 prime").unwrap(), "97 is prime ✓");
        assert_eq!(nl_ask("is 91 prime?").unwrap(), "91 is not prime");
        assert_eq!(nl_ask("gcd of 12 and 18").unwrap(), "gcd(12,18) = 6");
        assert_eq!(nl_ask("100th prime").unwrap(), "p(100) = 541");
        assert_eq!(nl_ask("255 in hex").unwrap(), "255 = FF (hex)");
        assert!(nl_ask("element Fe").unwrap().contains("Iron"));
        assert!(nl_ask("molar mass of H2O").unwrap().contains("18.015"));
        assert!(nl_ask("average of 1, 2, 3, 4").unwrap().contains("mean = 2.5"));
        assert!(nl_ask("laplace of sin(t)").unwrap().contains("1/(s^2+1)"));
        assert!(nl_ask("derivative of sin(x)").is_err()); // symbolic: DiffEngine, not ported
    }
}
