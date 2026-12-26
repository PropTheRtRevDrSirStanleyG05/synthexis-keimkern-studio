//! Symbolic single-variable calculus, ported from the STANBEYOND Labs
//! Calculator engine `diff-engine.js` (463 lines): tokenizer -> AST ->
//! differentiation / pattern integration / expansion / Taylor -> simplifier
//! -> stringifier. Std-only and self-contained; no dependency on `crate::calc`.
//!
//! # Grammar (exactly the JS grammar, plus the `log2` note below)
//! - Variable: `x` only (identifiers are case-insensitive, so `SIN(X)` works).
//! - Constants: decimal numbers (`3`, `3.5`, `.5`, `1.`), `pi`, `e`.
//!   No scientific notation (`1e3` is an error, as in JS: `1`, `e`, `3`).
//! - Operators: `+ - * / ^`, parentheses, unary `+`/`-`, and the unicode
//!   aliases `×` `÷` `−`. `^` is right-associative and binds tighter than
//!   unary minus on its left (`-x^2` is `-(x^2)`); `x^-2` parses.
//! - Functions (one argument, parentheses required): `sin cos tan asin acos
//!   atan sqrt cbrt ln log log2 exp abs`. `log` is base 10, `ln` natural.
//! - No implicit multiplication (`2x`, `2(x+1)` are errors), no factorial
//!   (`x!` is an error), no other variables. Anything unrecognised is `Err`.
//!
//! # Supported vs `Err` (fail-closed; nothing is guessed)
//! - [`differentiate`] / [`differentiate_steps`]: every grammar form above.
//!   Sum/difference/product/quotient/chain rules; power rule for numeric
//!   exponents, exponential rule for numeric bases (`2^x`), general
//!   `u^v` rule otherwise (`x^x`, and note `x^-2` takes the general rule
//!   because `-2` is a negation node, not a numeric literal — JS behaviour);
//!   all 13 functions. `abs` differentiates to `x/abs(x)` (undefined at 0).
//! - [`integrate`]: only the JS pattern rules — constants, `x`, sums,
//!   differences, negation, constant multiples, `x^n` (including `x^-1`),
//!   `(a*x+b)^n` for `n != -1`, by-parts `x*sin(x)` / `x*cos(x)` /
//!   `x*exp(x)`, `sin/cos/tan/exp` of a linear argument `a*x+b`, `ln(x)`,
//!   `c/x`, `c/x^n` for `n != 1`, `a^x` for numeric `a`, `1/(1+x^2)` ->
//!   `atan(x)`, `1/sqrt(1-x^2)` -> `asin(x)`. Everything else is `Err`,
//!   e.g. `sin(x^2)`, `x*ln(x)`, `1/(x+1)`, `(x+1)^-1`, `sqrt(x)`,
//!   `asin(x)`. Antiderivatives follow the JS ASTs literally: `1/x`
//!   integrates to `ln(x)` (not `ln|x|`), `tan(x)` to `-ln(cos(x))`.
//!   The result has ` + C` appended, matching the calculator UI convention
//!   (the JS engine returns the bare antiderivative; its callers append
//!   ` + C`). So `integrate("x^2") == "x^3/3 + C"`.
//! - [`expand`]: distributes products over sums/differences (FOIL) and
//!   expands `(sum)^n` for integer `n` in `2..=4` only. `(x+1)^5`, `x^2`,
//!   `-(x+1)` and division are left structurally as-is (arguments of
//!   functions/divisions are expanded recursively). Expansion does not
//!   collect like terms (see simplifier), so `(x+1)^2` expands to the JS
//!   string `x*x + x + x + 1`.
//! - [`taylor`]: `terms` is the number of terms returned (JS `order` is
//!   `terms - 1`); valid range `1..=13` (JS order `0..=12`). Coefficients
//!   are successive derivatives evaluated at `center`, divided by `k!`;
//!   `Err` if any derivative is non-finite at the center. Formatting is the
//!   JS `taylorStr` format, including `(x-0)` at center 0 and skipping
//!   coefficients with magnitude `< 1e-12`.
//! - [`eval_symbolic_at`]: numeric evaluation of the parsed expression
//!   (the JS engine took this as an injected `evalFn`). `Err` on parse
//!   failure, non-finite `x`, or a non-finite result (division by zero,
//!   `sqrt` of a negative, `ln` of a non-positive, overflow, ...).
//! - [`definite_integral`]: antiderivative difference when [`integrate`]'s
//!   rules apply and both endpoint values and sampled interior integrand
//!   values are finite; otherwise adaptive Simpson numeric integration
//!   (target tolerance ~1e-10, recursion depth 20). `Err` if the integrand
//!   is non-finite at a sampled point or the bounds are non-finite. A
//!   singularity strictly between sample points can be missed — that is a
//!   documented limitation, not a silently claimed exact result.
//!
//! # Simplifier (the JS rule set, no more)
//! Bottom-up, repeated to a fixpoint (max 12 passes): constant folding for
//! `+ - * / ^` and negation; identities `0+a`, `a+0`, `a-0`, `0-a -> -a`,
//! `a-a -> 0`, `a+a -> 2*a`, `0*a`, `1*a`, `a*1`, `-1*a -> -a`, `a*-1 -> -a`,
//! `0/a -> 0`, `a/1`, `a/a -> 1`, `a^0`, `a^1`, `0^a -> 0`, `1^a -> 1`,
//! `-(-a) -> a`. There is deliberately no like-term collection beyond
//! `a+a`, no coefficient merging (`x*2` stays `x*2`), no cancellation
//! beyond `a/a`, and no trig identities — output strings match the JS
//! engine's, quirks included (e.g. `d/dx x^x` is `x^x*(ln(x) + x*1/x)`).
//!
//! # Formatting
//! JS stringifier: `a + b`, `a - b`, `a*b`, `a/b`, `a^b`, `-a`, `f(a)`,
//! with parentheses by precedence (add/sub 1, mul/div 2, pow 3, atoms 4).
//! Numbers print with 12 significant digits (Taylor coefficients: 10),
//! trailing zeros trimmed, JS `Number#toString` fixed/exponential choice
//! (fixed for `1e-6 <= |v| < 1e21`). Non-finite folded constants print as
//! `Infinity` / `-Infinity` / `NaN`, as in JS.
//!
//! # Deviations from the JS source (all documented, none silent)
//! - `log2(x)` parses here. In JS the tokenizer reads letters only, so the
//!   `log2` entry in its function table and its differentiation rule were
//!   unreachable (`log2(x)` threw `expected "("`). The rule is ported and
//!   made reachable; every other tokenization behaviour is unchanged.
//! - Resource guards the JS lacked, all failing closed with `Err`: input
//!   length, parser nesting, AST depth/node count, a node budget for
//!   differentiation (general `u^v` nesting otherwise blows up
//!   exponentially), and an expansion budget. Limits are far above any
//!   hand-typed calculator expression.
//! - [`eval_symbolic_at`] and [`definite_integral`] are the API additions
//!   the JS left to its host (injected evaluator / "try numeric ∫ instead").

use std::f64::consts::{E, PI};

const MAX_INPUT_CHARS: usize = 100_000;
const MAX_PARSE_DEPTH: usize = 128;
const MAX_AST_DEPTH: usize = 256;
const MAX_AST_NODES: usize = 100_000;
const DIFF_NODE_BUDGET: usize = 100_000;
const EXPAND_BUDGET: usize = 8_192;
const MAX_EXPANDED_DEPTH: usize = 1_024;

// ---------------------------------------------------------------- AST

#[derive(Clone, Debug)]
enum Node {
    Num(f64),
    X,
    Add(Box<Node>, Box<Node>),
    Sub(Box<Node>, Box<Node>),
    Mul(Box<Node>, Box<Node>),
    Div(Box<Node>, Box<Node>),
    Pow(Box<Node>, Box<Node>),
    Neg(Box<Node>),
    Fn(&'static str, Box<Node>),
}

fn num(v: f64) -> Node {
    Node::Num(v)
}
fn var() -> Node {
    Node::X
}
fn add(l: Node, r: Node) -> Node {
    Node::Add(Box::new(l), Box::new(r))
}
fn sub(l: Node, r: Node) -> Node {
    Node::Sub(Box::new(l), Box::new(r))
}
fn mul(l: Node, r: Node) -> Node {
    Node::Mul(Box::new(l), Box::new(r))
}
fn div(l: Node, r: Node) -> Node {
    Node::Div(Box::new(l), Box::new(r))
}
fn pow(l: Node, r: Node) -> Node {
    Node::Pow(Box::new(l), Box::new(r))
}
fn neg(x: Node) -> Node {
    Node::Neg(Box::new(x))
}
fn func(f: &'static str, x: Node) -> Node {
    Node::Fn(f, Box::new(x))
}

fn is_num(n: &Node, v: Option<f64>) -> bool {
    match n {
        Node::Num(x) => v.map_or(true, |want| *x == want),
        _ => false,
    }
}
fn num_val(n: &Node) -> Option<f64> {
    match n {
        Node::Num(x) => Some(*x),
        _ => None,
    }
}

/// Structural equality as JS `JSON.stringify(a) === JSON.stringify(b)`:
/// `-0` equals `0`, and `NaN` equals `NaN` (both stringify to `null`).
fn same(a: &Node, b: &Node) -> bool {
    match (a, b) {
        (Node::Num(x), Node::Num(y)) => x == y || (x.is_nan() && y.is_nan()),
        (Node::X, Node::X) => true,
        (Node::Add(l1, r1), Node::Add(l2, r2))
        | (Node::Sub(l1, r1), Node::Sub(l2, r2))
        | (Node::Mul(l1, r1), Node::Mul(l2, r2))
        | (Node::Div(l1, r1), Node::Div(l2, r2))
        | (Node::Pow(l1, r1), Node::Pow(l2, r2)) => same(l1, l2) && same(r1, r2),
        (Node::Neg(x), Node::Neg(y)) => same(x, y),
        (Node::Fn(f, x), Node::Fn(g, y)) => f == g && same(x, y),
        _ => false,
    }
}

/// Iterative node count, stopping early once `limit` is exceeded.
fn node_count_limited(n: &Node, limit: usize) -> usize {
    let mut count = 0usize;
    let mut stack: Vec<&Node> = vec![n];
    while let Some(cur) = stack.pop() {
        count += 1;
        if count > limit {
            return count;
        }
        match cur {
            Node::Add(l, r)
            | Node::Sub(l, r)
            | Node::Mul(l, r)
            | Node::Div(l, r)
            | Node::Pow(l, r) => {
                stack.push(l);
                stack.push(r);
            }
            Node::Neg(x) | Node::Fn(_, x) => stack.push(x),
            Node::Num(_) | Node::X => {}
        }
    }
    count
}

/// Iterative (depth, count) measurement for the input guards.
fn measure(n: &Node) -> (usize, usize) {
    let mut max_depth = 0usize;
    let mut count = 0usize;
    let mut stack: Vec<(&Node, usize)> = vec![(n, 1)];
    while let Some((cur, d)) = stack.pop() {
        count += 1;
        if d > max_depth {
            max_depth = d;
        }
        match cur {
            Node::Add(l, r)
            | Node::Sub(l, r)
            | Node::Mul(l, r)
            | Node::Div(l, r)
            | Node::Pow(l, r) => {
                stack.push((l, d + 1));
                stack.push((r, d + 1));
            }
            Node::Neg(x) | Node::Fn(_, x) => stack.push((x, d + 1)),
            Node::Num(_) | Node::X => {}
        }
    }
    (max_depth, count)
}

// ---------------------------------------------------------------- tokenizer

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    X,
    Fn(&'static str),
    Op(char),
}

const FN1: [&str; 13] = [
    "sin", "cos", "tan", "asin", "acos", "atan", "sqrt", "cbrt", "ln", "log", "log2", "exp", "abs",
];

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if c == ' ' || c == '\t' {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
            let start = i;
            let mut dot = false;
            while i < n && (chars[i].is_ascii_digit() || (chars[i] == '.' && !dot)) {
                if chars[i] == '.' {
                    dot = true;
                }
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            let v: f64 = text.parse().map_err(|_| format!("bad number: {}", text))?;
            toks.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() {
            let start = i;
            while i < n && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let w: String = chars[start..i]
                .iter()
                .collect::<String>()
                .to_ascii_lowercase();
            if w == "x" {
                toks.push(Tok::X);
                continue;
            }
            if w == "pi" {
                toks.push(Tok::Num(PI));
                continue;
            }
            if w == "e" {
                toks.push(Tok::Num(E));
                continue;
            }
            // Deviation from JS (documented in the header): its letters-only
            // tokenizer made `log2` unreachable; consume the `2` here so the
            // ported log2 differentiation rule can actually fire.
            if w == "log" && i < n && chars[i] == '2' {
                i += 1;
                toks.push(Tok::Fn("log2"));
                continue;
            }
            if let Some(f) = FN1.iter().find(|f| **f == w) {
                toks.push(Tok::Fn(f));
                continue;
            }
            return Err(format!(
                "unknown identifier: {} (only x allowed as variable)",
                w
            ));
        }
        if "+-*/^!(),".contains(c) {
            toks.push(Tok::Op(c));
            i += 1;
            continue;
        }
        match c {
            '×' => toks.push(Tok::Op('*')),
            '÷' => toks.push(Tok::Op('/')),
            '−' => toks.push(Tok::Op('-')),
            _ => return Err(format!("unexpected character: {}", c)),
        }
        i += 1;
    }
    Ok(toks)
}

// ---------------------------------------------------------------- parser

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }
    fn expect_op(&mut self, v: char) -> Result<(), String> {
        match self.next() {
            Some(Tok::Op(c)) if c == v => Ok(()),
            _ => Err(format!("expected \"{}\"", v)),
        }
    }
    fn at_op(&self, a: char, b: char) -> Option<char> {
        match self.peek() {
            Some(Tok::Op(c)) if *c == a || *c == b => Some(*c),
            _ => None,
        }
    }

    fn expr(&mut self, depth: usize) -> Result<Node, String> {
        let mut v = self.term(depth)?;
        while let Some(o) = self.at_op('+', '-') {
            self.pos += 1;
            let r = self.term(depth)?;
            v = if o == '+' { add(v, r) } else { sub(v, r) };
        }
        Ok(v)
    }
    fn term(&mut self, depth: usize) -> Result<Node, String> {
        let mut v = self.unary(depth)?;
        while let Some(o) = self.at_op('*', '/') {
            self.pos += 1;
            let r = self.unary(depth)?;
            v = if o == '*' { mul(v, r) } else { div(v, r) };
        }
        Ok(v)
    }
    fn unary(&mut self, depth: usize) -> Result<Node, String> {
        if depth > MAX_PARSE_DEPTH {
            return Err("expression nested too deeply".to_string());
        }
        if let Some(o) = self.at_op('+', '-') {
            self.pos += 1;
            let v = self.unary(depth + 1)?;
            return Ok(if o == '-' { neg(v) } else { v });
        }
        self.power(depth)
    }
    fn power(&mut self, depth: usize) -> Result<Node, String> {
        let v = self.prim(depth)?;
        if self.at_op('^', '^').is_some() {
            self.pos += 1;
            let r = self.unary(depth + 1)?;
            return Ok(pow(v, r));
        }
        Ok(v)
    }
    fn prim(&mut self, depth: usize) -> Result<Node, String> {
        if depth > MAX_PARSE_DEPTH {
            return Err("expression nested too deeply".to_string());
        }
        match self.next() {
            None => Err("unexpected end".to_string()),
            Some(Tok::Num(v)) => Ok(num(v)),
            Some(Tok::X) => Ok(var()),
            Some(Tok::Fn(f)) => {
                self.expect_op('(')?;
                let v = self.expr(depth + 1)?;
                self.expect_op(')')?;
                Ok(func(f, v))
            }
            Some(Tok::Op('(')) => {
                let v = self.expr(depth + 1)?;
                self.expect_op(')')?;
                Ok(v)
            }
            Some(_) => Err("unexpected token".to_string()),
        }
    }
}

fn parse_expr(src: &str) -> Result<Node, String> {
    if src.trim().is_empty() {
        return Err("empty expression".to_string());
    }
    if src.chars().count() > MAX_INPUT_CHARS {
        return Err("expression too long".to_string());
    }
    let toks = tokenize(src)?;
    let mut parser = Parser { toks, pos: 0 };
    let ast = parser.expr(0)?;
    if parser.pos < parser.toks.len() {
        return Err("unexpected trailing input".to_string());
    }
    let (depth, count) = measure(&ast);
    if depth > MAX_AST_DEPTH || count > MAX_AST_NODES {
        return Err("expression too large".to_string());
    }
    Ok(ast)
}

// ---------------------------------------------------------------- simplifier

/// One bottom-up simplification pass (the JS `simplify`); callers repeat it
/// to a fixpoint via [`simplify_fixpoint`].
fn simplify_once(n: Node) -> Node {
    match n {
        Node::Add(l, r) => {
            let (l, r) = (simplify_once(*l), simplify_once(*r));
            if is_num(&l, Some(0.0)) {
                return r;
            }
            if is_num(&r, Some(0.0)) {
                return l;
            }
            if let (Some(a), Some(b)) = (num_val(&l), num_val(&r)) {
                return num(a + b);
            }
            if same(&l, &r) {
                return mul(num(2.0), l);
            }
            add(l, r)
        }
        Node::Sub(l, r) => {
            let (l, r) = (simplify_once(*l), simplify_once(*r));
            if is_num(&r, Some(0.0)) {
                return l;
            }
            if is_num(&l, Some(0.0)) {
                return neg(r);
            }
            if let (Some(a), Some(b)) = (num_val(&l), num_val(&r)) {
                return num(a - b);
            }
            if same(&l, &r) {
                return num(0.0);
            }
            sub(l, r)
        }
        Node::Mul(l, r) => {
            let (l, r) = (simplify_once(*l), simplify_once(*r));
            if is_num(&l, Some(0.0)) || is_num(&r, Some(0.0)) {
                return num(0.0);
            }
            if is_num(&l, Some(1.0)) {
                return r;
            }
            if is_num(&r, Some(1.0)) {
                return l;
            }
            if let (Some(a), Some(b)) = (num_val(&l), num_val(&r)) {
                return num(a * b);
            }
            if is_num(&l, Some(-1.0)) {
                return neg(r);
            }
            if is_num(&r, Some(-1.0)) {
                return neg(l);
            }
            mul(l, r)
        }
        Node::Div(l, r) => {
            let (l, r) = (simplify_once(*l), simplify_once(*r));
            if is_num(&l, Some(0.0)) {
                return num(0.0);
            }
            if is_num(&r, Some(1.0)) {
                return l;
            }
            if let (Some(a), Some(b)) = (num_val(&l), num_val(&r)) {
                return num(a / b);
            }
            if same(&l, &r) {
                return num(1.0);
            }
            div(l, r)
        }
        Node::Pow(l, r) => {
            let (l, r) = (simplify_once(*l), simplify_once(*r));
            if is_num(&r, Some(0.0)) {
                return num(1.0);
            }
            if is_num(&r, Some(1.0)) {
                return l;
            }
            if is_num(&l, Some(0.0)) {
                return num(0.0);
            }
            if is_num(&l, Some(1.0)) {
                return num(1.0);
            }
            if let (Some(a), Some(b)) = (num_val(&l), num_val(&r)) {
                return num(a.powf(b));
            }
            pow(l, r)
        }
        Node::Neg(x) => {
            let x = simplify_once(*x);
            if let Some(a) = num_val(&x) {
                return num(-a);
            }
            if let Node::Neg(inner) = x {
                return *inner;
            }
            neg(x)
        }
        Node::Fn(f, x) => func(f, simplify_once(*x)),
        leaf => leaf,
    }
}

/// Repeat [`simplify_once`] to a fixpoint, at most 12 passes (JS loop).
fn simplify_fixpoint(mut n: Node) -> Node {
    for _ in 0..12 {
        let before = n.clone();
        n = simplify_once(n);
        if same(&n, &before) {
            break;
        }
    }
    n
}

// ---------------------------------------------------------------- stringifier

fn node_prec(n: &Node) -> u8 {
    match n {
        Node::Add(..) | Node::Sub(..) => 1,
        Node::Mul(..) | Node::Div(..) => 2,
        Node::Pow(..) => 3,
        Node::Neg(_) | Node::Fn(..) | Node::Num(_) | Node::X => 4,
    }
}

/// JS `String(parseFloat(v.toPrecision(prec)))`: `prec` significant digits,
/// trailing zeros trimmed, fixed notation for `1e-6 <= |v| < 1e21`,
/// exponential (`1.5e-7`, `1e+21`) outside that range.
fn js_num(v: f64, prec: usize) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let sign = if v < 0.0 { "-" } else { "" };
    // Rust's lower-exp format gives prec significant digits: "d.ddddde<exp>".
    let sci = format!("{:.*e}", prec - 1, v.abs());
    let (mantissa, exp_str) = sci.split_once('e').expect("exp format has e");
    let exp: i32 = exp_str.parse().expect("exp format exponent parses");
    let mut digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    let body = if (-6..21).contains(&exp) {
        let len = digits.len() as i32;
        if exp >= len - 1 {
            // Integer with trailing zeros, no decimal point.
            let mut s = digits.clone();
            for _ in 0..(exp - (len - 1)) {
                s.push('0');
            }
            s
        } else if exp >= 0 {
            let cut = (exp + 1) as usize;
            format!("{}.{}", &digits[..cut], &digits[cut..])
        } else {
            let mut s = String::from("0.");
            for _ in 0..(-exp - 1) {
                s.push('0');
            }
            s.push_str(&digits);
            s
        }
    } else if digits.len() == 1 {
        format!(
            "{}e{}{}",
            digits,
            if exp >= 0 { "+" } else { "-" },
            exp.abs()
        )
    } else {
        format!(
            "{}.{}e{}{}",
            &digits[..1],
            &digits[1..],
            if exp >= 0 { "+" } else { "-" },
            exp.abs()
        )
    };
    format!("{}{}", sign, body)
}

/// The JS `str(n, parentPrec)`.
fn str_node(n: &Node, parent_prec: u8) -> String {
    let s = match n {
        Node::Num(v) => js_num(*v, 12),
        Node::X => "x".to_string(),
        Node::Add(l, r) => format!("{} + {}", str_node(l, 1), str_node(r, 1)),
        Node::Sub(l, r) => format!("{} - {}", str_node(l, 1), str_node(r, 2)),
        Node::Mul(l, r) => format!("{}*{}", str_node(l, 2), str_node(r, 2)),
        Node::Div(l, r) => format!("{}/{}", str_node(l, 2), str_node(r, 3)),
        Node::Pow(l, r) => format!("{}^{}", str_node(l, 3), str_node(r, 4)),
        Node::Neg(x) => format!("-{}", str_node(x, 3)),
        Node::Fn(f, x) => format!("{}({})", f, str_node(x, 0)),
    };
    if node_prec(n) < parent_prec {
        format!("({})", s)
    } else {
        s
    }
}

// ---------------------------------------------------------------- differentiation

type Steps = Vec<(String, String)>;

fn say(steps: &mut Option<&mut Steps>, rule: &str, nd: &Node) {
    if let Some(st) = steps.as_deref_mut() {
        st.push((rule.to_string(), str_node(nd, 0)));
    }
}

fn spend(budget: &mut usize, amount: usize) -> Result<(), String> {
    if amount > *budget {
        return Err("expression too large to differentiate".to_string());
    }
    *budget -= amount;
    Ok(())
}

/// Clone a subtree, charging its size against the differentiation budget so
/// nested general powers (`x^x^x^...`) fail closed instead of blowing up.
fn clone_counted(n: &Node, budget: &mut usize) -> Result<Node, String> {
    let count = node_count_limited(n, *budget + 1);
    spend(budget, count)?;
    Ok(n.clone())
}

/// The JS `diff(nd, ST)`, including its step-recording order: sum/product/
/// quotient rules are announced before recursing, power/function rules
/// after recursing into their operands, and the general `u^v` branch
/// announces no rule.
fn diff(nd: &Node, steps: &mut Option<&mut Steps>, budget: &mut usize) -> Result<Node, String> {
    spend(budget, 1)?;
    match nd {
        Node::Num(_) => Ok(num(0.0)),
        Node::X => Ok(num(1.0)),
        Node::Add(l, r) => {
            say(steps, "Sum rule", nd);
            Ok(add(diff(l, steps, budget)?, diff(r, steps, budget)?))
        }
        Node::Sub(l, r) => {
            say(steps, "Difference rule", nd);
            Ok(sub(diff(l, steps, budget)?, diff(r, steps, budget)?))
        }
        Node::Neg(x) => {
            say(steps, "Constant multiple", nd);
            Ok(neg(diff(x, steps, budget)?))
        }
        Node::Mul(l, r) => {
            say(steps, "Product rule", nd);
            let dl = diff(l, steps, budget)?;
            let dr = diff(r, steps, budget)?;
            Ok(add(
                mul(dl, clone_counted(r, budget)?),
                mul(clone_counted(l, budget)?, dr),
            ))
        }
        Node::Div(l, r) => {
            say(steps, "Quotient rule", nd);
            let dl = diff(l, steps, budget)?;
            let dr = diff(r, steps, budget)?;
            Ok(div(
                sub(
                    mul(dl, clone_counted(r, budget)?),
                    mul(clone_counted(l, budget)?, dr),
                ),
                pow(clone_counted(r, budget)?, num(2.0)),
            ))
        }
        Node::Pow(l, r) => {
            let dl = diff(l, steps, budget)?;
            let dr = diff(r, steps, budget)?;
            if let Some(n) = num_val(r) {
                say(steps, "Power rule + chain rule", nd);
                // n*u^(n-1)*du
                Ok(mul(
                    mul(num(n), pow(clone_counted(l, budget)?, num(n - 1.0))),
                    dl,
                ))
            } else if is_num(l, None) {
                say(steps, "Exponential rule", nd);
                // a^v*ln(a)*dv
                Ok(mul(
                    mul(
                        clone_counted(nd, budget)?,
                        func("ln", clone_counted(l, budget)?),
                    ),
                    dr,
                ))
            } else {
                // general: u^v * (dv*ln(u) + v*du/u)
                Ok(mul(
                    clone_counted(nd, budget)?,
                    add(
                        mul(dr, func("ln", clone_counted(l, budget)?)),
                        mul(
                            clone_counted(r, budget)?,
                            div(dl, clone_counted(l, budget)?),
                        ),
                    ),
                ))
            }
        }
        Node::Fn(f, x) => {
            let dx = diff(x, steps, budget)?;
            say(steps, &format!("Chain rule on {}", f), nd);
            let xc = |budget: &mut usize| clone_counted(x, budget);
            let chain = |inner: Node, dx: Node| mul(inner, dx);
            match *f {
                "sin" => {
                    say(steps, "Standard form: sin(ax+b)", nd);
                    Ok(chain(func("cos", xc(budget)?), dx))
                }
                "cos" => {
                    say(steps, "Standard form: cos(ax+b)", nd);
                    Ok(neg(chain(func("sin", xc(budget)?), dx)))
                }
                "tan" => {
                    say(steps, "Standard form: tan(ax+b)", nd);
                    Ok(chain(
                        add(num(1.0), pow(func("tan", xc(budget)?), num(2.0))),
                        dx,
                    ))
                }
                "asin" => Ok(chain(
                    div(
                        num(1.0),
                        func("sqrt", sub(num(1.0), pow(xc(budget)?, num(2.0)))),
                    ),
                    dx,
                )),
                "acos" => Ok(neg(chain(
                    div(
                        num(1.0),
                        func("sqrt", sub(num(1.0), pow(xc(budget)?, num(2.0)))),
                    ),
                    dx,
                ))),
                "atan" => Ok(chain(
                    div(num(1.0), add(num(1.0), pow(xc(budget)?, num(2.0)))),
                    dx,
                )),
                "exp" => {
                    say(steps, "Standard form: exp(ax+b)", nd);
                    Ok(chain(func("exp", xc(budget)?), dx))
                }
                "ln" => Ok(div(dx, xc(budget)?)),
                "log" => Ok(div(dx, mul(xc(budget)?, func("ln", num(10.0))))),
                "log2" => Ok(div(dx, mul(xc(budget)?, func("ln", num(2.0))))),
                "sqrt" => Ok(div(dx, mul(num(2.0), func("sqrt", xc(budget)?)))),
                "cbrt" => Ok(div(
                    dx,
                    mul(num(3.0), pow(func("cbrt", xc(budget)?), num(2.0))),
                )),
                "abs" => Ok(mul(div(xc(budget)?, func("abs", xc(budget)?)), dx)),
                other => Err(format!("cannot differentiate {}", other)),
            }
        }
    }
}

fn diff_simplified(ast: &Node, steps: &mut Option<&mut Steps>) -> Result<Node, String> {
    let mut budget = DIFF_NODE_BUDGET;
    let d = diff(ast, steps, &mut budget)?;
    Ok(simplify_fixpoint(d))
}

// ---------------------------------------------------------------- integration

/// `Some((a, b))` iff `nd == a*x + b` with `a != 0` (JS `linearParts`).
fn linear_parts(nd: &Node) -> Option<(f64, f64)> {
    fn coeff(n: &Node) -> Option<(f64, f64)> {
        match n {
            Node::X => Some((1.0, 0.0)),
            Node::Num(v) => Some((0.0, *v)),
            Node::Neg(x) if matches!(**x, Node::X) => Some((-1.0, 0.0)),
            Node::Mul(l, r) if is_num(l, None) && matches!(**r, Node::X) => {
                Some((num_val(l)?, 0.0))
            }
            Node::Mul(l, r) if is_num(r, None) && matches!(**l, Node::X) => {
                Some((num_val(r)?, 0.0))
            }
            Node::Add(l, r) => {
                let (la, lb) = coeff(l)?;
                let (ra, rb) = coeff(r)?;
                Some((la + ra, lb + rb))
            }
            Node::Sub(l, r) => {
                let (la, lb) = coeff(l)?;
                let (ra, rb) = coeff(r)?;
                Some((la - ra, lb - rb))
            }
            _ => None,
        }
    }
    let (a, b) = coeff(nd)?;
    if a != 0.0 {
        Some((a, b))
    } else {
        None
    }
}

/// The JS pattern-based `integrate`: returns an antiderivative AST or
/// `Err` when no rule matches. Rule order mirrors the JS exactly.
fn integrate_node(nd: Node) -> Result<Node, String> {
    let nd = simplify_once(nd);
    match &nd {
        Node::Num(_) => return Ok(mul(nd.clone(), var())),
        Node::X => return Ok(div(pow(var(), num(2.0)), num(2.0))),
        Node::Add(l, r) => {
            return Ok(add(
                integrate_node((**l).clone())?,
                integrate_node((**r).clone())?,
            ))
        }
        Node::Sub(l, r) => {
            return Ok(sub(
                integrate_node((**l).clone())?,
                integrate_node((**r).clone())?,
            ))
        }
        Node::Neg(x) => return Ok(neg(integrate_node((**x).clone())?)),
        Node::Mul(l, r) if is_num(l, None) => {
            return Ok(mul((**l).clone(), integrate_node((**r).clone())?))
        }
        Node::Mul(l, r) if is_num(r, None) => {
            return Ok(mul((**r).clone(), integrate_node((**l).clone())?))
        }
        _ => {}
    }
    // x^n (including x^-1 -> ln(x))
    if let Node::Pow(l, r) = &nd {
        if matches!(**l, Node::X) {
            if let Some(n) = num_val(r) {
                if (n + 1.0).abs() < 1e-12 {
                    return Ok(func("ln", var()));
                }
                return Ok(div(pow(var(), num(n + 1.0)), num(n + 1.0)));
            }
        }
        // (ax+b)^n, n != -1: linear substitution
        if let Some(n) = num_val(r) {
            if let Some((a, _)) = linear_parts(l) {
                if (n + 1.0).abs() > 1e-12 {
                    return Ok(div(pow((**l).clone(), num(n + 1.0)), num(a * (n + 1.0))));
                }
            }
        }
    }
    // By-parts patterns: x*sin(x), x*cos(x), x*exp(x)
    if let Node::Mul(l, r) = &nd {
        let fn_node = match (&**l, &**r) {
            (Node::X, Node::Fn(..)) => Some(&**r),
            (Node::Fn(..), Node::X) => Some(&**l),
            _ => None,
        };
        if let Some(Node::Fn(f, fx)) = fn_node {
            if matches!(**fx, Node::X) {
                match *f {
                    "sin" => {
                        return Ok(add(neg(mul(var(), func("cos", var()))), func("sin", var())))
                    }
                    "cos" => return Ok(add(mul(var(), func("sin", var())), func("cos", var()))),
                    "exp" => return Ok(mul(sub(var(), num(1.0)), func("exp", var()))),
                    _ => {}
                }
            }
        }
    }
    // f(g(x)) with linear g: trig / exp; plus ln(x) by parts
    if let Node::Fn(f, x) = &nd {
        if let Some((a, _)) = linear_parts(x) {
            let xc = (**x).clone();
            match *f {
                "sin" => return Ok(div(neg(func("cos", xc)), num(a))),
                "cos" => return Ok(div(func("sin", xc), num(a))),
                "tan" => return Ok(div(neg(func("ln", func("cos", xc))), num(a))),
                "exp" => return Ok(div(func("exp", xc), num(a))),
                _ => {}
            }
        }
        if *f == "ln" && matches!(**x, Node::X) {
            return Ok(sub(mul(var(), func("ln", var())), var()));
        }
    }
    // c/x and c/x^n (n != 1)
    if let Node::Div(l, r) = &nd {
        if let Some(c) = num_val(l) {
            if matches!(**r, Node::X) {
                return Ok(mul(num(c), func("ln", var())));
            }
            if let Node::Pow(pl, pr) = &**r {
                if matches!(**pl, Node::X) {
                    if let Some(n) = num_val(pr) {
                        if (n - 1.0).abs() > 1e-12 {
                            let nn = 1.0 - n;
                            return Ok(div(mul(num(c), pow(var(), num(nn))), num(nn)));
                        }
                    }
                }
            }
        }
    }
    // a^x for numeric a
    if let Node::Pow(l, r) = &nd {
        if is_num(l, None) && matches!(**r, Node::X) {
            return Ok(div(nd.clone(), func("ln", (**l).clone())));
        }
    }
    // 1/(1+x^2) -> atan(x); 1/sqrt(1-x^2) -> asin(x)
    if let Node::Div(l, r) = &nd {
        if is_num(l, Some(1.0)) {
            let d = simplify_once((**r).clone());
            if let Node::Add(dl, dr) = &d {
                if is_num(dl, Some(1.0)) {
                    if let Node::Pow(pl, pr) = &**dr {
                        if matches!(**pl, Node::X) && is_num(pr, Some(2.0)) {
                            return Ok(func("atan", var()));
                        }
                    }
                }
            }
            if let Node::Fn("sqrt", sx) = &d {
                let sx = simplify_once((**sx).clone());
                if let Node::Sub(sl, sr) = &sx {
                    if is_num(sl, Some(1.0)) {
                        if let Node::Pow(pl, pr) = &**sr {
                            if matches!(**pl, Node::X) && is_num(pr, Some(2.0)) {
                                return Ok(func("asin", var()));
                            }
                        }
                    }
                }
            }
        }
    }
    Err("cannot integrate this form (try numeric definite_integral instead)".to_string())
}

fn antiderivative(ast: &Node) -> Result<Node, String> {
    let f = integrate_node(ast.clone())?;
    Ok(simplify_fixpoint(f))
}

// ---------------------------------------------------------------- expansion

fn is_add_or_sub(n: &Node) -> bool {
    matches!(n, Node::Add(..) | Node::Sub(..))
}

/// Flatten a sum/difference into signed terms (JS `terms` inside expand):
/// `a - b` becomes `[a, -b]`; the subtrahend is not flattened further.
fn expand_terms(x: &Node, out: &mut Vec<Node>) {
    match x {
        Node::Add(l, r) => {
            expand_terms(l, out);
            expand_terms(r, out);
        }
        Node::Sub(l, r) => {
            expand_terms(l, out);
            out.push(neg((**r).clone()));
        }
        other => out.push(other.clone()),
    }
}

/// The JS `expand` inside `expandStr`, with a budget guard: each node
/// visit and each distributed product term spends one unit.
fn expand_node(n: &Node, budget: &mut usize, depth: usize) -> Result<Node, String> {
    if *budget == 0 || depth > 512 {
        return Err("expansion too large".to_string());
    }
    *budget -= 1;
    match n {
        Node::Num(_) | Node::X => Ok(n.clone()),
        Node::Neg(x) => Ok(neg(expand_node(x, budget, depth + 1)?)),
        Node::Fn(f, x) => Ok(func(f, expand_node(x, budget, depth + 1)?)),
        Node::Add(l, r) => Ok(add(
            expand_node(l, budget, depth + 1)?,
            expand_node(r, budget, depth + 1)?,
        )),
        Node::Sub(l, r) => Ok(sub(
            expand_node(l, budget, depth + 1)?,
            expand_node(r, budget, depth + 1)?,
        )),
        Node::Div(l, r) => Ok(div(
            expand_node(l, budget, depth + 1)?,
            expand_node(r, budget, depth + 1)?,
        )),
        Node::Mul(l, r) => {
            let l = expand_node(l, budget, depth + 1)?;
            let r = expand_node(r, budget, depth + 1)?;
            let mut lt = Vec::new();
            let mut rt = Vec::new();
            expand_terms(&l, &mut lt);
            expand_terms(&r, &mut rt);
            if lt.len() == 1 && rt.len() == 1 {
                return Ok(mul(lt.pop().unwrap(), rt.pop().unwrap()));
            }
            let mut acc: Option<Node> = None;
            for a in &lt {
                for b in &rt {
                    if *budget == 0 {
                        return Err("expansion too large".to_string());
                    }
                    *budget -= 1;
                    let p = mul(a.clone(), b.clone());
                    acc = Some(match acc {
                        Some(prev) => add(prev, p),
                        None => p,
                    });
                }
            }
            Ok(acc.expect("term lists are non-empty"))
        }
        Node::Pow(l, r) => {
            let base = expand_node(l, budget, depth + 1)?;
            if let Some(n) = num_val(r) {
                if n.fract() == 0.0 && (2.0..=4.0).contains(&n) && is_add_or_sub(&base) {
                    let mut res = base.clone();
                    for _ in 1..(n as usize) {
                        res = expand_node(&mul(res, base.clone()), budget, depth + 1)?;
                    }
                    return Ok(res);
                }
            }
            Ok(pow(base, (**r).clone()))
        }
    }
}

// ---------------------------------------------------------------- evaluation

fn eval_node(n: &Node, x: f64) -> f64 {
    match n {
        Node::Num(v) => *v,
        Node::X => x,
        Node::Add(l, r) => eval_node(l, x) + eval_node(r, x),
        Node::Sub(l, r) => eval_node(l, x) - eval_node(r, x),
        Node::Mul(l, r) => eval_node(l, x) * eval_node(r, x),
        Node::Div(l, r) => eval_node(l, x) / eval_node(r, x),
        Node::Pow(l, r) => eval_node(l, x).powf(eval_node(r, x)),
        Node::Neg(v) => -eval_node(v, x),
        Node::Fn(f, v) => {
            let a = eval_node(v, x);
            match *f {
                "sin" => a.sin(),
                "cos" => a.cos(),
                "tan" => a.tan(),
                "asin" => a.asin(),
                "acos" => a.acos(),
                "atan" => a.atan(),
                "sqrt" => a.sqrt(),
                "cbrt" => a.cbrt(),
                "ln" => a.ln(),
                "log" => a.log10(),
                "log2" => a.log2(),
                "exp" => a.exp(),
                "abs" => a.abs(),
                _ => f64::NAN,
            }
        }
    }
}

// ---------------------------------------------------------------- public API

/// Differentiate `expr` with respect to `x`, simplified, in JS formatting.
/// Supports every grammar form (see module header).
pub fn differentiate(expr: &str) -> Result<String, String> {
    let ast = parse_expr(expr)?;
    let d = diff_simplified(&ast, &mut None)?;
    Ok(str_node(&d, 0))
}

/// Step lines for differentiating `expr`, formatted `"<rule>: <expr>"` in
/// the JS recording order, ending with `"Simplify: <result>"`.
pub fn differentiate_steps(expr: &str) -> Result<Vec<String>, String> {
    let ast = parse_expr(expr)?;
    let mut steps: Steps = Vec::new();
    let d = diff_simplified(&ast, &mut Some(&mut steps))?;
    steps.push(("Simplify".to_string(), str_node(&d, 0)));
    Ok(steps
        .into_iter()
        .map(|(rule, e)| format!("{}: {}", rule, e))
        .collect())
}

/// Indefinite integral of `expr`, with the calculator's ` + C` convention.
/// Only the pattern forms listed in the module header; otherwise `Err`.
pub fn integrate(expr: &str) -> Result<String, String> {
    let ast = parse_expr(expr)?;
    let f = antiderivative(&ast)?;
    Ok(format!("{} + C", str_node(&f, 0)))
}

/// Expand products/powers of sums into a sum of product terms (JS
/// `expandStr`; `(sum)^n` only for integer `n` in `2..=4`, no like-term
/// collection).
pub fn expand(expr: &str) -> Result<String, String> {
    let ast = parse_expr(expr)?;
    let mut budget = EXPAND_BUDGET;
    let e = expand_node(&ast, &mut budget, 0)?;
    if measure(&e).0 > MAX_EXPANDED_DEPTH {
        // Avoid recursive drop of a pathologically deep sum chain.
        std::mem::forget(e);
        return Err("expansion too large".to_string());
    }
    Ok(str_node(&simplify_fixpoint(e), 0))
}

/// Taylor polynomial of `expr` about `center` with `terms` terms
/// (`1..=13`; JS order is `terms - 1`), in JS `taylorStr` formatting.
pub fn taylor(expr: &str, center: f64, terms: usize) -> Result<String, String> {
    let ast = parse_expr(expr)?;
    if !(1..=13).contains(&terms) {
        return Err("terms must be 1..=13 (Taylor order 0..=12)".to_string());
    }
    if !center.is_finite() {
        return Err("bad center".to_string());
    }
    let mut coeffs = Vec::with_capacity(terms);
    let mut current = ast;
    let mut fact = 1.0f64;
    for k in 0..terms {
        if measure(&current).0 > 512 {
            return Err("derivative too large for Taylor expansion".to_string());
        }
        if k > 0 {
            current = diff_simplified(&current, &mut None)?;
            fact *= k as f64;
        }
        let v = eval_node(&current, center);
        if !v.is_finite() {
            return Err(format!("derivative not finite at center (order {})", k));
        }
        coeffs.push(v / fact);
    }
    Ok(taylor_str(&coeffs, center))
}

/// The JS `taylorStr`: skip near-zero coefficients, 10-significant-digit
/// numbers, `(x-a)` factors even when `a` is 0.
fn taylor_str(coeffs: &[f64], a: f64) -> String {
    let f = |x: f64| js_num(x, 10);
    let mut parts: Vec<String> = Vec::new();
    for (k, &c) in coeffs.iter().enumerate() {
        if c.abs() < 1e-12 {
            continue;
        }
        let mut term = f(c.abs());
        let shifted = if a >= 0.0 {
            format!("(x-{})", f(a))
        } else {
            format!("(x+{})", f(-a))
        };
        if k == 1 {
            term = format!("{}*{}", term, shifted);
        } else if k > 1 {
            term = format!("{}*{}^{}", term, shifted, k);
        }
        let prefix = if c < 0.0 {
            "- "
        } else if !parts.is_empty() {
            "+ "
        } else {
            ""
        };
        parts.push(format!("{}{}", prefix, term));
    }
    if parts.is_empty() {
        "0".to_string()
    } else {
        parts.join(" ")
    }
}

/// Numerically evaluate the parsed expression at `x`. `Err` on parse
/// failure, non-finite `x`, or a non-finite result.
pub fn eval_symbolic_at(expr: &str, x: f64) -> Result<f64, String> {
    let ast = parse_expr(expr)?;
    if !x.is_finite() {
        return Err("bad x".to_string());
    }
    let v = eval_node(&ast, x);
    if !v.is_finite() {
        return Err(format!("expression is not finite at x = {}", js_num(x, 12)));
    }
    Ok(v)
}

/// Definite integral of `expr` from `a` to `b`: antiderivative difference
/// when a pattern rule applies (with finite endpoint/interior checks),
/// otherwise adaptive Simpson numeric integration. `Err` on non-finite
/// bounds or a non-finite integrand at a sampled point.
pub fn definite_integral(expr: &str, a: f64, b: f64) -> Result<f64, String> {
    let ast = parse_expr(expr)?;
    if !a.is_finite() || !b.is_finite() {
        return Err("bad integration bounds".to_string());
    }
    if a == b {
        return Ok(0.0);
    }
    if let Ok(f) = antiderivative(&ast) {
        let (fa, fb) = (eval_node(&f, a), eval_node(&f, b));
        // Sample the interior: an antiderivative that is finite at the
        // endpoints can still hide a singularity in between (1/x^2 on
        // [-1, 1] would otherwise "integrate" to -2).
        let interior_finite = (1..32).all(|i| {
            let t = a + (b - a) * (i as f64) / 32.0;
            eval_node(&ast, t).is_finite()
        });
        if fa.is_finite() && fb.is_finite() && interior_finite {
            return Ok(fb - fa);
        }
    }
    adaptive_simpson(&ast, a, b)
}

fn adaptive_simpson(ast: &Node, a: f64, b: f64) -> Result<f64, String> {
    fn sample(ast: &Node, x: f64) -> Result<f64, String> {
        let v = eval_node(ast, x);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(format!("integrand is not finite at x = {}", js_num(x, 12)))
        }
    }
    fn simpson(fa: f64, fm: f64, fb: f64, a: f64, b: f64) -> f64 {
        (b - a) / 6.0 * (fa + 4.0 * fm + fb)
    }
    #[allow(clippy::too_many_arguments)]
    fn adapt(
        ast: &Node,
        a: f64,
        b: f64,
        eps: f64,
        whole: f64,
        fa: f64,
        fm: f64,
        fb: f64,
        depth: usize,
    ) -> Result<f64, String> {
        let m = 0.5 * (a + b);
        let lm = 0.5 * (a + m);
        let rm = 0.5 * (m + b);
        let flm = sample(ast, lm)?;
        let frm = sample(ast, rm)?;
        let left = simpson(fa, flm, fm, a, m);
        let right = simpson(fm, frm, fb, m, b);
        let delta = left + right - whole;
        if depth == 0 || delta.abs() <= 15.0 * eps {
            return Ok(left + right + delta / 15.0);
        }
        Ok(adapt(ast, a, m, eps / 2.0, left, fa, flm, fm, depth - 1)?
            + adapt(ast, m, b, eps / 2.0, right, fm, frm, fb, depth - 1)?)
    }
    let m = 0.5 * (a + b);
    let (fa, fm, fb) = (sample(ast, a)?, sample(ast, m)?, sample(ast, b)?);
    let whole = simpson(fa, fm, fb, a, b);
    let eps = 1e-10 * (1.0 + whole.abs());
    let result = adapt(ast, a, b, eps, whole, fa, fm, fb, 20)?;
    if result.is_finite() {
        Ok(result)
    } else {
        Err("numeric integration did not produce a finite result".to_string())
    }
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol,
            "got {}, want {} (tol {})",
            got,
            want,
            tol
        );
    }

    #[test]
    fn diff_power_rule() {
        assert_eq!(differentiate("x^3").unwrap(), "3*x^2");
        assert_eq!(differentiate("x").unwrap(), "1");
        assert_eq!(differentiate("5").unwrap(), "0");
        assert_eq!(differentiate("x^2+3*x+5").unwrap(), "2*x + 3");
    }

    #[test]
    fn diff_product_rule() {
        assert_eq!(differentiate("x*sin(x)").unwrap(), "sin(x) + x*cos(x)");
        assert_eq!(differentiate("x*x").unwrap(), "2*x");
    }

    #[test]
    fn diff_chain_rule() {
        // JS string, quirks included: no parentheses around 2*x.
        assert_eq!(differentiate("sin(x^2)").unwrap(), "cos(x^2)*2*x");
        assert_eq!(differentiate("cos(2*x+1)").unwrap(), "-(sin(2*x + 1)*2)");
    }

    #[test]
    fn diff_quotient_rule() {
        assert_eq!(
            differentiate("(x+1)/(x-1)").unwrap(),
            "(x - 1 - (x + 1))/(x - 1)^2"
        );
        assert_eq!(differentiate("1/x").unwrap(), "-1/x^2");
        assert_eq!(differentiate("x/x").unwrap(), "0");
    }

    #[test]
    fn diff_exp_and_logs() {
        assert_eq!(differentiate("exp(x)").unwrap(), "exp(x)");
        assert_eq!(differentiate("ln(x)").unwrap(), "1/x");
        assert_eq!(differentiate("log(x)").unwrap(), "1/(x*ln(10))");
        // log2's rule existed in JS but was unreachable; here it fires.
        assert_eq!(differentiate("log2(x)").unwrap(), "1/(x*ln(2))");
    }

    #[test]
    fn diff_trig_roots_abs_inverse() {
        assert_eq!(differentiate("tan(x)").unwrap(), "1 + tan(x)^2");
        assert_eq!(differentiate("sqrt(x)").unwrap(), "1/(2*sqrt(x))");
        assert_eq!(differentiate("abs(x)").unwrap(), "x/abs(x)");
        assert_eq!(differentiate("asin(x)").unwrap(), "1/sqrt(1 - x^2)");
        assert_eq!(differentiate("atan(x)").unwrap(), "1/(1 + x^2)");
        assert_eq!(differentiate("cbrt(x)").unwrap(), "1/(3*cbrt(x)^2)");
    }

    #[test]
    fn diff_exponential_and_general_power() {
        assert_eq!(differentiate("2^x").unwrap(), "2^x*ln(2)");
        assert_eq!(differentiate("x^x").unwrap(), "x^x*(ln(x) + x*1/x)");
        // -2 is a negation node, not a numeric exponent: general rule (JS).
        assert_eq!(differentiate("x^-2").unwrap(), "x^-2*-2*1/x");
        assert_eq!(differentiate("-x^2").unwrap(), "-(2*x)");
    }

    #[test]
    fn diff_constants_and_case_and_unicode() {
        assert_eq!(differentiate("pi*x").unwrap(), "3.14159265359");
        assert_eq!(differentiate("SIN(X)").unwrap(), "cos(x)");
        assert_eq!(differentiate("x×x").unwrap(), "2*x");
    }

    #[test]
    fn integrate_power_and_constants() {
        assert_eq!(integrate("x^2").unwrap(), "x^3/3 + C");
        assert_eq!(integrate("x").unwrap(), "x^2/2 + C");
        assert_eq!(integrate("5").unwrap(), "5*x + C");
        assert_eq!(integrate("x^2+3*x").unwrap(), "x^3/3 + 3*x^2/2 + C");
        assert_eq!(integrate("(2*x+1)^3").unwrap(), "(2*x + 1)^4/8 + C");
    }

    #[test]
    fn integrate_trig_and_exp_linear() {
        assert_eq!(integrate("cos(x)").unwrap(), "sin(x) + C");
        assert_eq!(integrate("sin(x)").unwrap(), "-cos(x) + C");
        assert_eq!(integrate("sin(3*x)").unwrap(), "-cos(3*x)/3 + C");
        assert_eq!(integrate("tan(x)").unwrap(), "-ln(cos(x)) + C");
        assert_eq!(integrate("exp(2*x)").unwrap(), "exp(2*x)/2 + C");
        assert_eq!(integrate("2^x").unwrap(), "2^x/ln(2) + C");
    }

    #[test]
    fn integrate_reciprocals() {
        assert_eq!(integrate("1/x").unwrap(), "ln(x) + C");
        assert_eq!(integrate("x^-1").unwrap(), "ln(x) + C");
        assert_eq!(integrate("3/x^2").unwrap(), "3*x^-1/-1 + C");
    }

    #[test]
    fn integrate_by_parts_and_standard_forms() {
        assert_eq!(integrate("x*sin(x)").unwrap(), "-(x*cos(x)) + sin(x) + C");
        assert_eq!(integrate("x*cos(x)").unwrap(), "x*sin(x) + cos(x) + C");
        assert_eq!(integrate("x*exp(x)").unwrap(), "(x - 1)*exp(x) + C");
        assert_eq!(integrate("ln(x)").unwrap(), "x*ln(x) - x + C");
        assert_eq!(integrate("1/(1+x^2)").unwrap(), "atan(x) + C");
        assert_eq!(integrate("1/sqrt(1-x^2)").unwrap(), "asin(x) + C");
    }

    #[test]
    fn integrate_unsupported_is_err() {
        for expr in [
            "sin(x^2)", "x*ln(x)", "1/(x+1)", "(x+1)^-1", "sqrt(x)", "asin(x)",
        ] {
            assert!(integrate(expr).is_err(), "expected Err for {}", expr);
        }
    }

    #[test]
    fn expand_products_and_powers() {
        // JS expansion: distributed, like terms not collected.
        assert_eq!(expand("(x+1)^2").unwrap(), "x*x + x + x + 1");
        assert_eq!(expand("(x+1)*(x+2)").unwrap(), "x*x + x*2 + x + 2");
        assert_eq!(expand("(x-1)^2").unwrap(), "x*x + -x + -x + 1");
        assert_eq!(expand("2*(x+1)").unwrap(), "2*x + 2");
        assert_eq!(
            expand("(x+1)^3").unwrap(),
            "x*x*x + x*x + x*x + x + x*x + x + x + 1"
        );
    }

    #[test]
    fn expand_leaves_other_forms() {
        assert_eq!(expand("(x+1)^5").unwrap(), "(x + 1)^5");
        assert_eq!(expand("x^2").unwrap(), "x^2");
        assert_eq!(expand("-(x+1)").unwrap(), "-(x + 1)");
    }

    #[test]
    fn taylor_exp_and_sin() {
        assert_eq!(
            taylor("exp(x)", 0.0, 4).unwrap(),
            "1 + 1*(x-0) + 0.5*(x-0)^2 + 0.1666666667*(x-0)^3"
        );
        assert_eq!(
            taylor("sin(x)", 0.0, 5).unwrap(),
            "1*(x-0) - 0.1666666667*(x-0)^3"
        );
    }

    #[test]
    fn taylor_nonzero_center() {
        assert_eq!(
            taylor("exp(x)", 1.0, 2).unwrap(),
            "2.718281828 + 2.718281828*(x-1)"
        );
        assert_eq!(taylor("x^2", -1.0, 3).unwrap(), "1 - 2*(x+1) + 1*(x+1)^2");
    }

    #[test]
    fn taylor_validation() {
        assert!(taylor("exp(x)", 0.0, 0).is_err());
        assert!(taylor("exp(x)", 0.0, 14).is_err());
        assert!(taylor("exp(x)", f64::NAN, 3).is_err());
        // ln and its derivatives are not finite at 0.
        assert!(taylor("ln(x)", 0.0, 3).is_err());
    }

    #[test]
    fn steps_product_rule_exact() {
        assert_eq!(
            differentiate_steps("x*sin(x)").unwrap(),
            vec![
                "Product rule: x*sin(x)".to_string(),
                "Chain rule on sin: sin(x)".to_string(),
                "Standard form: sin(ax+b): sin(x)".to_string(),
                "Simplify: sin(x) + x*cos(x)".to_string(),
            ]
        );
    }

    #[test]
    fn steps_chain_and_power_nonempty() {
        let steps = differentiate_steps("sin(x^2)").unwrap();
        assert_eq!(
            steps,
            vec![
                "Power rule + chain rule: x^2".to_string(),
                "Chain rule on sin: sin(x^2)".to_string(),
                "Standard form: sin(ax+b): sin(x^2)".to_string(),
                "Simplify: cos(x^2)*2*x".to_string(),
            ]
        );
        let steps = differentiate_steps("x^3").unwrap();
        assert_eq!(steps.last().unwrap(), "Simplify: 3*x^2");
    }

    #[test]
    fn definite_integral_via_antiderivative() {
        approx(
            definite_integral("x^2", 0.0, 1.0).unwrap(),
            1.0 / 3.0,
            1e-12,
        );
        approx(definite_integral("sin(x)", 0.0, PI).unwrap(), 2.0, 1e-12);
        approx(
            definite_integral("x^2", 1.0, 0.0).unwrap(),
            -1.0 / 3.0,
            1e-12,
        );
        approx(definite_integral("x^2", 2.0, 2.0).unwrap(), 0.0, 0.0);
    }

    #[test]
    fn definite_integral_numeric_fallback() {
        // No pattern rule for sin(x^2); adaptive Simpson (Fresnel-type value).
        approx(
            definite_integral("sin(x^2)", 0.0, 1.0).unwrap(),
            0.3102683017233811,
            1e-9,
        );
        // ln(x) antiderivative is NaN on a negative interval; numeric path.
        approx(
            definite_integral("1/x", -2.0, -1.0).unwrap(),
            (0.5f64).ln(),
            1e-9,
        );
    }

    #[test]
    fn definite_integral_singularity_is_err() {
        // Antiderivative -1/x is finite at both endpoints but the integral
        // diverges; the interior sample check must catch it.
        assert!(definite_integral("1/x^2", -1.0, 1.0).is_err());
        assert!(definite_integral("1/x", -1.0, 1.0).is_err());
        assert!(definite_integral("x", 0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn eval_symbolic_values() {
        approx(eval_symbolic_at("x^2+3*x+1", 2.0).unwrap(), 11.0, 1e-12);
        approx(eval_symbolic_at("sin(pi/2)", 99.0).unwrap(), 1.0, 1e-12);
        approx(eval_symbolic_at("log2(x)", 8.0).unwrap(), 3.0, 1e-12);
        approx(eval_symbolic_at("6÷2+5−2", 0.0).unwrap(), 6.0, 1e-12);
        approx(eval_symbolic_at("e", 0.0).unwrap(), E, 1e-15);
    }

    #[test]
    fn eval_non_finite_is_err() {
        assert!(eval_symbolic_at("1/x", 0.0).is_err());
        assert!(eval_symbolic_at("sqrt(x)", -1.0).is_err());
        assert!(eval_symbolic_at("ln(x)", 0.0).is_err());
        assert!(eval_symbolic_at("x", f64::NAN).is_err());
    }

    #[test]
    fn parse_errors_are_err() {
        for expr in [
            "", "   ", "x +", "y+1", "2x", "2(x+1)", "x!", "foo(x)", "sin x", "((x)", "x)", "1e3",
            "x^^2", "()", "sin()", "x $ 2",
        ] {
            assert!(differentiate(expr).is_err(), "expected Err for {:?}", expr);
            assert!(eval_symbolic_at(expr, 1.0).is_err());
        }
    }

    #[test]
    fn derivative_matches_numeric_derivative() {
        // Cross-check the symbolic derivative against central differences,
        // the same verification style the JS engine's tests used.
        for (expr, x) in [
            ("x^3-2*x", 1.7),
            ("sin(x^2)", 0.9),
            ("x*exp(x)", 1.3),
            ("(x+1)/(x-1)", 2.5),
            ("ln(x^2+1)", 0.4),
            ("tan(x)", 0.6),
        ] {
            let d = differentiate(expr).unwrap();
            let symbolic = eval_symbolic_at(&d, x).unwrap();
            let h = 1e-6;
            let numeric = (eval_symbolic_at(expr, x + h).unwrap()
                - eval_symbolic_at(expr, x - h).unwrap())
                / (2.0 * h);
            approx(symbolic, numeric, 1e-5);
        }
    }

    #[test]
    fn antiderivative_differentiates_back() {
        for expr in [
            "x^2",
            "cos(x)",
            "exp(2*x)",
            "x*sin(x)",
            "ln(x)",
            "1/(1+x^2)",
        ] {
            let f = integrate(expr).unwrap();
            let bare = f.strip_suffix(" + C").unwrap();
            let back = differentiate(bare).unwrap();
            for x in [0.3, 1.1, 2.0] {
                approx(
                    eval_symbolic_at(&back, x).unwrap(),
                    eval_symbolic_at(expr, x).unwrap(),
                    1e-9,
                );
            }
        }
    }

    #[test]
    fn resource_guards_fail_closed() {
        // Deep nesting and exponential-blowup shapes error instead of
        // overflowing the stack or hanging.
        let deep = format!("{}x{}", "(".repeat(600), ")".repeat(600));
        assert!(differentiate(&deep).is_err());
        // Balanced product tree: derivative size grows as n log n in the
        // input size and must trip the node budget, not hang.
        let mut tree = "x".to_string();
        for _ in 0..15 {
            tree = format!("({0}*{0})", tree);
        }
        assert!(differentiate(&tree).is_err());
        let big_expand = "((x+1)^4+(x+2)^4+(x+3)^4+(x+4)^4)^4";
        assert!(expand(big_expand).is_err());
    }
}
