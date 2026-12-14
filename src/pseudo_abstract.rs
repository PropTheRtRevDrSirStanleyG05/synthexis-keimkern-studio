//! Sound interval abstract interpretation for small integer expressions.
//!
//! The analyzer accepts caller-supplied integer ranges and one expression. It
//! over-approximates possible values and reports possible division by zero or
//! i64 overflow; it never claims that unmodeled source code is safe. Unsupported
//! syntax, unknown variables, and resource-limit violations decline upward.
use std::collections::{BTreeSet, HashMap};

const MAX_QUERY_BYTES: usize = 8192;
const MAX_VARIABLES: usize = 32;
const MAX_EXPR_CHARS: usize = 1024;
const MAX_EXPR_NODES: usize = 512;
const MAX_NESTING: usize = 128;
const I64_MIN: i128 = i64::MIN as i128;
const I64_MAX: i128 = i64::MAX as i128;

#[derive(Clone, Debug, PartialEq)]
pub struct AbstractAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &["integer-interval-abstract-interpretation"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Interval {
    low: i128,
    high: i128,
}

impl Interval {
    fn new(low: i128, high: i128) -> Option<Self> {
        (low <= high).then_some(Self { low, high })
    }

    fn contains_zero(self) -> bool {
        self.low <= 0 && self.high >= 0
    }
}

#[derive(Clone, Debug)]
enum Expr {
    Constant(i128),
    Variable(String),
    Negate(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
    Subtract(Box<Expr>, Box<Expr>),
    Multiply(Box<Expr>, Box<Expr>),
    Divide(Box<Expr>, Box<Expr>),
}

struct Parser<'a> {
    chars: Vec<char>,
    position: usize,
    nodes: usize,
    _source: &'a str,
}

impl<'a> Parser<'a> {
    fn new(source: &'a str) -> Option<Self> {
        (source.chars().count() <= MAX_EXPR_CHARS).then(|| Self {
            chars: source.chars().collect(),
            position: 0,
            nodes: 0,
            _source: source,
        })
    }

    fn skip_space(&mut self) {
        while self
            .chars
            .get(self.position)
            .is_some_and(|char| char.is_whitespace())
        {
            self.position += 1;
        }
    }

    fn eat(&mut self, expected: char) -> bool {
        self.skip_space();
        if self.chars.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn node(&mut self, expr: Expr) -> Option<Expr> {
        self.nodes += 1;
        (self.nodes <= MAX_EXPR_NODES).then_some(expr)
    }

    fn parse(mut self) -> Option<Expr> {
        let expr = self.parse_additive(0)?;
        self.skip_space();
        (self.position == self.chars.len()).then_some(expr)
    }

    fn parse_additive(&mut self, nesting: usize) -> Option<Expr> {
        if nesting > MAX_NESTING {
            return None;
        }
        let mut left = self.parse_multiplicative(nesting)?;
        loop {
            if self.eat('+') {
                let right = self.parse_multiplicative(nesting)?;
                left = self.node(Expr::Add(Box::new(left), Box::new(right)))?;
            } else if self.eat('-') {
                let right = self.parse_multiplicative(nesting)?;
                left = self.node(Expr::Subtract(Box::new(left), Box::new(right)))?;
            } else {
                return Some(left);
            }
        }
    }

    fn parse_multiplicative(&mut self, nesting: usize) -> Option<Expr> {
        let mut left = self.parse_unary(nesting)?;
        loop {
            if self.eat('*') {
                let right = self.parse_unary(nesting)?;
                left = self.node(Expr::Multiply(Box::new(left), Box::new(right)))?;
            } else if self.eat('/') {
                let right = self.parse_unary(nesting)?;
                left = self.node(Expr::Divide(Box::new(left), Box::new(right)))?;
            } else {
                return Some(left);
            }
        }
    }

    fn parse_unary(&mut self, nesting: usize) -> Option<Expr> {
        if nesting > MAX_NESTING {
            return None;
        }
        if self.eat('-') {
            let inner = self.parse_unary(nesting + 1)?;
            return self.node(Expr::Negate(Box::new(inner)));
        }
        if self.eat('+') {
            return self.parse_unary(nesting + 1);
        }
        self.parse_primary(nesting)
    }

    fn parse_primary(&mut self, nesting: usize) -> Option<Expr> {
        if nesting > MAX_NESTING {
            return None;
        }
        self.skip_space();
        if self.eat('(') {
            let expr = self.parse_additive(nesting + 1)?;
            if !self.eat(')') {
                return None;
            }
            return Some(expr);
        }
        self.skip_space();
        let start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|char| char.is_ascii_digit())
        {
            self.position += 1;
        }
        if self.position > start {
            let value = self.chars[start..self.position]
                .iter()
                .collect::<String>()
                .parse::<i128>()
                .ok()?;
            if value > I64_MAX {
                return None;
            }
            return self.node(Expr::Constant(value));
        }
        let start = self.position;
        while self
            .chars
            .get(self.position)
            .is_some_and(|char| char.is_ascii_alphanumeric() || *char == '_')
        {
            self.position += 1;
        }
        if self.position == start {
            return None;
        }
        let name = self.chars[start..self.position]
            .iter()
            .collect::<String>()
            .to_ascii_lowercase();
        Some(self.node(Expr::Variable(name))?)
    }
}

fn parse_domain(value: &str) -> Option<Interval> {
    if let Some((low, high)) = value.split_once("..") {
        let low = low.trim().parse::<i64>().ok()? as i128;
        let high = high.trim().parse::<i64>().ok()? as i128;
        Interval::new(low, high)
    } else {
        let value = value.parse::<i64>().ok()? as i128;
        Interval::new(value, value)
    }
}

fn add_range(left: Interval, right: Interval) -> Option<(i128, i128)> {
    Some((
        left.low.checked_add(right.low)?,
        left.high.checked_add(right.high)?,
    ))
}

fn subtract_range(left: Interval, right: Interval) -> Option<(i128, i128)> {
    Some((
        left.low.checked_sub(right.high)?,
        left.high.checked_sub(right.low)?,
    ))
}

fn multiply_range(left: Interval, right: Interval) -> Option<(i128, i128)> {
    let values = [
        left.low.checked_mul(right.low)?,
        left.low.checked_mul(right.high)?,
        left.high.checked_mul(right.low)?,
        left.high.checked_mul(right.high)?,
    ];
    Some((*values.iter().min()?, *values.iter().max()?))
}

fn quotient_range(left: Interval, right: Interval) -> Option<(i128, i128)> {
    let mut numerators = vec![left.low, left.high];
    if left.contains_zero() {
        numerators.push(0);
    }
    let mut denominators = vec![right.low, right.high];
    if right.low <= -1 && right.high >= -1 {
        denominators.push(-1);
    }
    if right.low <= 1 && right.high >= 1 {
        denominators.push(1);
    }
    denominators.retain(|value| *value != 0);
    if denominators.is_empty() {
        return None;
    }
    let mut values = Vec::with_capacity(numerators.len() * denominators.len());
    for numerator in numerators {
        for denominator in &denominators {
            values.push(numerator.checked_div(*denominator)?);
        }
    }
    Some((*values.iter().min()?, *values.iter().max()?))
}

fn evaluate(
    expr: &Expr,
    variables: &HashMap<String, Interval>,
    findings: &mut BTreeSet<&'static str>,
) -> Option<Interval> {
    let range = match expr {
        Expr::Constant(value) => (*value, *value),
        Expr::Variable(name) => {
            return variables.get(name).copied();
        }
        Expr::Negate(inner) => {
            let value = evaluate(inner, variables, findings)?;
            (value.high.checked_neg()?, value.low.checked_neg()?)
        }
        Expr::Add(left, right) => add_range(
            evaluate(left, variables, findings)?,
            evaluate(right, variables, findings)?,
        )?,
        Expr::Subtract(left, right) => subtract_range(
            evaluate(left, variables, findings)?,
            evaluate(right, variables, findings)?,
        )?,
        Expr::Multiply(left, right) => multiply_range(
            evaluate(left, variables, findings)?,
            evaluate(right, variables, findings)?,
        )?,
        Expr::Divide(left, right) => {
            let numerator = evaluate(left, variables, findings)?;
            let denominator = evaluate(right, variables, findings)?;
            if denominator.contains_zero() {
                if denominator.low == 0 && denominator.high == 0 {
                    findings.insert("definite division by zero");
                    return None;
                }
                findings.insert("possible division by zero");
            }
            if numerator.low <= I64_MIN
                && numerator.high >= I64_MIN
                && denominator.low <= -1
                && denominator.high >= -1
            {
                findings.insert("possible i64 overflow");
            }
            quotient_range(numerator, denominator)?
        }
    };
    if range.0 < I64_MIN || range.1 > I64_MAX {
        findings.insert("possible i64 overflow");
        return None;
    }
    Interval::new(range.0, range.1)
}

fn variables_are_declared(expr: &Expr, variables: &HashMap<String, Interval>) -> bool {
    match expr {
        Expr::Constant(_) => true,
        Expr::Variable(name) => variables.contains_key(name),
        Expr::Negate(inner) => variables_are_declared(inner, variables),
        Expr::Add(left, right)
        | Expr::Subtract(left, right)
        | Expr::Multiply(left, right)
        | Expr::Divide(left, right) => {
            variables_are_declared(left, variables) && variables_are_declared(right, variables)
        }
    }
}

/// Analyze `expr` over explicit integer intervals.
///
/// Example: `abstract: x=-4..7; divisor=0..2; expr=(x+1)/divisor`.
/// Variables may be declared as a single integer or `low..high`; expression
/// syntax is integer constants, variables, parentheses, unary signs, and
/// `+`, `-`, `*`, `/` with standard precedence. Division uses truncation toward
/// zero, as Rust integer division does.
pub fn analyze(payload: &str) -> Option<AbstractAnswer> {
    if payload.len() > MAX_QUERY_BYTES {
        return None;
    }
    let mut variables = HashMap::new();
    let mut expression_text = None;
    for part in payload.split(';') {
        let (key, value) = part.trim().split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if key == "expr" {
            if expression_text.replace(value).is_some() {
                return None;
            }
        } else {
            if key.is_empty()
                || key.len() > 48
                || !key
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
                || variables.insert(key, parse_domain(value)?).is_some()
                || variables.len() > MAX_VARIABLES
            {
                return None;
            }
        }
    }
    let expression_text = expression_text?;
    let expression = Parser::new(expression_text)?.parse()?;
    if !variables_are_declared(&expression, &variables) {
        return None;
    }
    let mut findings = BTreeSet::new();
    let range = evaluate(&expression, &variables, &mut findings);
    let result = match range {
        Some(range) => format!("[{}, {}]", range.low, range.high),
        None => "unknown".to_string(),
    };
    let finding_text = if findings.is_empty() {
        "none detected by interval analysis".to_string()
    } else {
        findings.into_iter().collect::<Vec<_>>().join("; ")
    };
    Some(AbstractAnswer {
        text: format!("abstract interval: {result}; findings: {finding_text}"),
        confidence: 0.99,
        mechanism: MECHANISMS[0],
    })
}

/// Explicit-prefix dispatcher for the abstract interpreter.
pub fn answer(query: &str) -> Option<AbstractAnswer> {
    if query.len() > MAX_QUERY_BYTES {
        return None;
    }
    let (prefix, payload) = query.trim().split_once(':')?;
    (prefix.trim().eq_ignore_ascii_case("abstract")).then(|| analyze(payload.trim()))?
}

pub fn resident_bytes() -> usize {
    4096 + MECHANISMS.iter().map(|name| name.len() + 16).sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_arithmetic_respects_precedence_and_variable_ranges() {
        let result = answer("abstract: x=-2..3; y=4..5; expr=x*2+y").unwrap();
        assert_eq!(result.mechanism, "integer-interval-abstract-interpretation");
        assert!(
            result.text.contains("abstract interval: [0, 11]"),
            "{}",
            result.text
        );
        assert!(result.text.contains("none detected"));
    }

    #[test]
    fn division_by_zero_is_reported_as_possible_or_definite() {
        let possible = answer("abstract: n=-4..7; d=0..2; expr=n/d").unwrap();
        assert!(possible.text.contains("possible division by zero"));
        assert!(possible.text.contains("abstract interval: [-4, 7]"));
        let definite = answer("abstract: d=0; expr=1/d").unwrap();
        assert!(definite.text.contains("definite division by zero"));
        assert!(definite.text.contains("abstract interval: unknown"));
    }

    #[test]
    fn possible_overflow_is_not_reported_as_a_proven_safe_range() {
        let result =
            answer("abstract: x=9223372036854775800..9223372036854775807; expr=x+8").unwrap();
        assert!(result.text.contains("possible i64 overflow"));
        assert!(result.text.contains("interval: unknown"));
        let division = answer("abstract: x=-9223372036854775808; expr=x/-1").unwrap();
        assert!(division.text.contains("possible i64 overflow"));
    }

    #[test]
    fn malformed_unknown_and_over_budget_inputs_decline() {
        assert!(answer("abstract: x=3..1; expr=x").is_none());
        assert!(answer("abstract: x=1; expr=y+1").is_none());
        assert!(answer("abstract: x=1; expr=(x+1").is_none());
        assert!(answer("abstract: x=1; expr=x; expr=x").is_none());
        assert!(answer(&format!("abstract: {}", "x".repeat(MAX_QUERY_BYTES))).is_none());
        assert!(answer("explain abstract interpretation").is_none());
    }
}
