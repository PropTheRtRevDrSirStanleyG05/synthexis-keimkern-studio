//! More pseudo-AI symbolic mechanisms (standalone, no crate deps).
//!
//! Stanley (2026-12-12): pseudo-AI everywhere — every feasible
//! training-free AI mechanism that can answer *before* generated AI,
//! including deterministic solvers and stochastic inference/search. This
//! module is the second symbolic batch, companion to `pseudo_ai.rs`: exact
//! methods answer only when supported by proof or verification; randomized
//! search returns only verified candidates and otherwise declines (fail-upward).
//! Mechanisms:
//!   FSM dialogue scripts (stateful support + onboarding sessions)
//!   regex synthesis from positive/negative examples (verified with
//!     a built-in backtracking regex matcher)
//!   program enumeration synthesis (smallest exact expression)
//!   SAT (Tseitin CNF + DPLL), WalkSAT-style randomized SAT local search,
//!     and SMT-lite difference logic (Bellman-Ford negative-cycle check)
//!   minimax + alpha-beta tic-tac-toe
//!   expert systems (forward chaining, cited rules; computer
//!     troubleshooting + home repair, never medical diagnosis)
//!   IFTTT workflow rules over a fact payload
//!   SQL template generation validated against a declared schema
//!   music theory (chords, scales, intervals, transposition)
//!   chemistry (molar mass, equation balancing via integer nullspace)
//! Everything is bounded: oversized inputs decline instead of running.
//! Resident bytes are reported honestly; builtins are code+small tables.

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct MoreAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}
fn ans(text: String, confidence: f32, mechanism: &'static str) -> Option<MoreAnswer> {
    Some(MoreAnswer {
        text,
        confidence,
        mechanism,
    })
}
pub const MECHANISMS: &[&str] = &[
    "fsm-dialogue",
    "regex-synthesis",
    "program-synthesis",
    "sat-smt",
    "walksat-local-search",
    "minimax-tictactoe",
    "expert-system",
    "workflow-rules",
    "sql-template",
    "music-theory",
    "chemistry",
];
const MAX_QUERY: usize = 4096;

fn norm(q: &str) -> String {
    q.trim()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['?', '.'])
        .to_string()
}
/// Strip a leading ASCII keyword (case-insensitive) plus an optional
/// ':' / whitespace separator. Returns None if the keyword is absent or
/// is only a prefix of a longer word.
fn strip_word<'a>(q: &'a str, word: &str) -> Option<&'a str> {
    let t = q.trim_start();
    let head = t.get(..word.len())?;
    if !head.eq_ignore_ascii_case(word) {
        return None;
    }
    let rest = &t[word.len()..];
    if rest
        .chars()
        .next()
        .map_or(false, |c| c.is_alphanumeric() || c == '_')
    {
        return None;
    }
    Some(rest.trim_start_matches([':', ' ', '\t']))
}
fn has_word(q: &str, word: &str) -> bool {
    strip_word(q, word).is_some()
}

// ================= FSM dialogue scripts =================
// Table-driven finite-state dialogue: each state lists keyword
// transitions (first match wins), a fallback reprompt that holds the
// state, and terminal state "done" which closes the session.
struct FsmTrans {
    keys: &'static [&'static str],
    next: &'static str,
    reply: &'static str,
}
struct FsmState {
    name: &'static str,
    fallback: &'static str,
    trans: &'static [FsmTrans],
}
struct FsmScript {
    name: &'static str,
    greeting: &'static str,
    states: &'static [FsmState],
}
const fn tr(keys: &'static [&'static str], next: &'static str, reply: &'static str) -> FsmTrans {
    FsmTrans { keys, next, reply }
}

static SUPPORT: FsmScript = FsmScript {
    name: "support",
    greeting: "Hi, this is support. Is it a late order, damage, a refund/return, account login, or billing?",
    states: &[
        FsmState { name: "start",
            fallback: "I can help with a late order, damage, refund/return, account login, or billing. Which is it?",
            trans: &[
                tr(&["broken", "damaged", "cracked", "defective", "shattered"], "damaged",
                   "Sorry it arrived damaged. Can you describe the damage (cracked, dented, leaking), or share a photo?"),
                tr(&["refund", "return", "money back"], "refund",
                   "I can help with a return. Is the item unused and within 30 days?"),
                tr(&["password", "login", "log in", "locked out"], "account",
                   "Let's fix your account access. Have you tried the password reset link?"),
                tr(&["billing", "charged", "charge", "invoice"], "billing",
                   "I can check billing. Is the charge duplicated, or unrecognized?"),
                tr(&["human", "agent", "real person"], "done",
                   "Connecting you to a human agent now. Reference: support handoff."),
                tr(&["late", "delay", "shipping", "order", "package", "delivery", "tracking"], "order_late",
                   "Sorry your order is late. What is your order number, or how many days late is it?"),
            ] },
        FsmState { name: "order_late",
            fallback: "Please share the order number (digits), or say 'cancel' if you want a refund instead.",
            trans: &[
                tr(&["cancel"], "refund",
                   "Understood. Is the item (when it arrives) going to be returned unused, within 30 days?"),
                tr(&["don't know", "dont know", "no number", "lost it"], "order_lookup",
                   "No problem, I can look it up by email. Is the delivery address still correct?"),
                tr(&["<digit>"], "order_lookup",
                   "Thanks. The order is in transit but the carrier scan is delayed. Is the delivery address still correct?"),
            ] },
        FsmState { name: "order_lookup",
            fallback: "Is the delivery address still correct? Please answer yes or no.",
            trans: &[
                tr(&["yes", "correct", "confirm", "same"], "done",
                   "Address confirmed. I've flagged the shipment for priority carrier follow-up; you'll get an update within 24 hours."),
                tr(&["no", "wrong", "changed", "moved"], "done",
                   "I've noted the address needs updating; a human will confirm the new address before rerouting."),
            ] },
        FsmState { name: "damaged",
            fallback: "Please describe the damage (cracked, dented, leaking), or say 'no photo'.",
            trans: &[
                tr(&["photo", "cracked", "broken", "shattered", "dented", "leaking", "scratched"], "done",
                   "Thanks, that qualifies for a free replacement or refund. I've opened a damage claim."),
                tr(&["no photo", "can't", "cant", "no"], "done",
                   "No photo needed; I've opened a damage claim based on your description."),
            ] },
        FsmState { name: "refund",
            fallback: "Is the item unused and within 30 days? Please answer yes or no.",
            trans: &[
                tr(&["yes", "unused", "within", "unopened"], "done",
                   "Great, you're eligible for a full refund. A prepaid return label is on its way."),
                tr(&["no", "used", "opened", "over 30", "too late"], "done",
                   "Thanks. It may still qualify for store credit; a human will review the return."),
            ] },
        FsmState { name: "account",
            fallback: "Have you tried the password reset link? Please answer yes or no.",
            trans: &[
                tr(&["yes", "tried", "reset", "didn't work", "didnt work"], "done",
                   "If the reset link didn't work, I've escalated to account recovery; watch for a new link (check spam)."),
                tr(&["no", "not yet"], "done",
                   "Please use 'Forgot password' on the sign-in page; the reset link expires in 1 hour."),
            ] },
        FsmState { name: "billing",
            fallback: "Is the charge duplicated, or unrecognized?",
            trans: &[
                tr(&["duplicate", "twice", "double", "two times"], "done",
                   "A duplicate charge will be refunded to the original payment method within 5 business days."),
                tr(&["unrecognized", "unknown", "fraud", "not mine", "didn't"], "done",
                   "I've flagged the charge for fraud review and frozen further billing until you confirm."),
            ] },
        FsmState { name: "done",
            fallback: "This session is complete. Say 'fsm support' to start again.", trans: &[] },
    ],
};

static ONBOARDING: FsmScript = FsmScript {
    name: "onboarding",
    greeting: "Welcome aboard! What should I call you? (Say: my name is ...)",
    states: &[
        FsmState { name: "start",
            fallback: "What should I call you? Say 'my name is ...'.",
            trans: &[
                tr(&["my name is", "i am", "i'm", "call me", "name's"], "ask_goal",
                   "Nice to meet you. What is your main goal: learn, build, or work?"),
            ] },
        FsmState { name: "ask_goal",
            fallback: "What is your main goal: learn, build, or work?",
            trans: &[
                tr(&["learn", "study", "course"], "ask_experience",
                   "Learning it is. How much experience do you have: beginner, intermediate, or advanced?"),
                tr(&["build", "create", "make", "project"], "ask_experience",
                   "Building it is. How much experience do you have: beginner, intermediate, or advanced?"),
                tr(&["work", "job", "career", "team"], "ask_experience",
                   "Work it is. How much experience do you have: beginner, intermediate, or advanced?"),
            ] },
        FsmState { name: "ask_experience",
            fallback: "How much experience: beginner, intermediate, or advanced?",
            trans: &[
                tr(&["beginner", "new", "none", "starting"], "ask_notify",
                   "Noted, beginner path. Do you want email notifications? Yes or no."),
                tr(&["intermediate", "some", "medium"], "ask_notify",
                   "Noted, intermediate path. Do you want email notifications? Yes or no."),
                tr(&["advanced", "expert", "years", "senior"], "ask_notify",
                   "Noted, advanced path. Do you want email notifications? Yes or no."),
            ] },
        FsmState { name: "ask_notify",
            fallback: "Do you want email notifications? Please answer yes or no.",
            trans: &[
                tr(&["yes", "sure", "ok"], "done",
                   "You're all set: notifications on. Welcome aboard!"),
                tr(&["no", "never", "off"], "done",
                   "You're all set: notifications off. Welcome aboard!"),
            ] },
        FsmState { name: "done",
            fallback: "Onboarding is complete. Say 'fsm onboarding' to run it again.", trans: &[] },
    ],
};

/// Stateful FSM dialogue. "fsm support: my order is late" starts the
/// support script and feeds the payload as the first input; bare
/// follow-ups continue the session; "fsm reset" / "fsm status" manage it.
pub fn fsm_dialogue(engine: &mut SymbolicEngine, q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "fsm").unwrap_or(q.trim());
    let low = norm(payload);
    if low == "reset" {
        engine.script = None;
        engine.state = "start";
        engine.turns = 0;
        return ans("FSM session reset.".into(), 1.0, "fsm-dialogue");
    }
    if low == "status" {
        let s = match engine.script {
            Some(sc) => format!(
                "FSM session: {}/{} ({} turns)",
                sc.name, engine.state, engine.turns
            ),
            None => "FSM session: none active. Say 'fsm support' or 'fsm onboarding'.".into(),
        };
        return ans(s, 1.0, "fsm-dialogue");
    }
    for script in [&SUPPORT, &ONBOARDING] {
        if let Some(rest) = strip_word(payload, script.name) {
            engine.script = Some(script);
            engine.state = "start";
            engine.turns = 0;
            let rest = rest.trim();
            if rest.is_empty() || ["hi", "hello", "hey", "start"].contains(&norm(rest).as_str()) {
                return ans(
                    format!("{}\n[state: {}/start]", script.greeting, script.name),
                    1.0,
                    "fsm-dialogue",
                );
            }
            return fsm_step(engine, rest, true);
        }
    }
    // Bare follow-up: only when a transition actually matches.
    // Otherwise decline (session preserved) so an active FSM never
    // hijacks unrelated cascade queries.
    if engine.script.is_some() {
        // Short bare replies ("banana", "yes please") get the
        // fallback reprompt; longer unrelated queries decline.
        let short = payload.split_whitespace().count() <= 3;
        return fsm_step(engine, payload, short);
    }
    None // no active session and no script named: decline
}

fn fsm_step(engine: &mut SymbolicEngine, input: &str, allow_fallback: bool) -> Option<MoreAnswer> {
    let script = engine.script?;
    engine.turns += 1;
    if engine.turns > 100 {
        engine.script = None;
        engine.state = "start";
        engine.turns = 0;
        return ans(
            "FSM session exceeded 100 turns and was reset.".into(),
            1.0,
            "fsm-dialogue",
        );
    }
    let state = script.states.iter().find(|s| s.name == engine.state)?;
    let low = norm(input);
    for t in state.trans {
        let hit = t.keys.iter().any(|k| match *k {
            "<digit>" => input.chars().any(|c| c.is_ascii_digit()),
            "<any>" => !low.is_empty(),
            k => low.contains(k),
        });
        if hit {
            let next = t.next;
            if next == "done" {
                engine.script = None;
                engine.state = "done";
            } else {
                engine.state = next;
            }
            return ans(
                format!("{}\n[state: {}/{}]", t.reply, script.name, next),
                1.0,
                "fsm-dialogue",
            );
        }
    }
    if !allow_fallback {
        engine.turns = engine.turns.saturating_sub(1);
        return None;
    }
    ans(
        format!(
            "{}\n[state: {}/{}]",
            state.fallback, script.name, state.name
        ),
        0.6,
        "fsm-dialogue",
    )
}

// ================= regex synthesis =================
// Candidate patterns are enumerated simplest-first and each is
// *verified* against every example with the matcher below, so a
// returned pattern is exact on the given positives/negatives.
#[derive(Clone, Debug)]
enum Atom {
    Ch(char),
    Any,
    Class {
        neg: bool,
        ranges: Vec<(char, char)>,
        kinds: Vec<char>,
    },
    Group(Box<Alt>),
}
#[derive(Clone, Debug)]
struct Rep {
    atom: Atom,
    min: usize,
    max: Option<usize>,
}
#[derive(Clone, Debug)]
struct Alt(Vec<Vec<Rep>>);

struct RxParser {
    cs: Vec<char>,
    i: usize,
}
impl RxParser {
    fn peek(&self) -> Option<char> {
        self.cs.get(self.i).copied()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() {
            self.i += 1;
        }
        c
    }
    fn alt(&mut self) -> Option<Alt> {
        let mut branches = vec![self.concat()?];
        while self.peek() == Some('|') {
            self.i += 1;
            branches.push(self.concat()?);
        }
        Some(Alt(branches))
    }
    fn concat(&mut self) -> Option<Vec<Rep>> {
        let mut out = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            out.push(self.rep()?);
            if out.len() > 128 {
                return None;
            }
        }
        Some(out)
    }
    fn rep(&mut self) -> Option<Rep> {
        let atom = self.atom()?;
        let (min, max) = match self.peek() {
            Some('*') => {
                self.i += 1;
                (0, None)
            }
            Some('+') => {
                self.i += 1;
                (1, None)
            }
            Some('?') => {
                self.i += 1;
                (0, Some(1))
            }
            Some('{') => {
                let save = self.i;
                self.i += 1;
                let mut a = String::new();
                while self.peek().map_or(false, |c| c.is_ascii_digit()) {
                    a.push(self.bump()?);
                }
                let lo: usize = a.parse().ok()?;
                let hi = if self.peek() == Some(',') {
                    self.i += 1;
                    let mut b = String::new();
                    while self.peek().map_or(false, |c| c.is_ascii_digit()) {
                        b.push(self.bump()?);
                    }
                    if b.is_empty() {
                        None
                    } else {
                        Some(b.parse().ok()?)
                    }
                } else {
                    Some(lo)
                };
                if self.bump() != Some('}') || lo > 1000 || hi.map_or(false, |h| h < lo || h > 1000)
                {
                    self.i = save;
                    (1, Some(1)) // literal '{' handled as atom next round? no: decline
                } else {
                    (lo, hi)
                }
            }
            _ => (1, Some(1)),
        };
        if self.peek() == Some('?') {
            self.i += 1;
        } // lazy marker: same language
        Some(Rep { atom, min, max })
    }
    fn atom(&mut self) -> Option<Atom> {
        match self.bump()? {
            '.' => Some(Atom::Any),
            '^' | '$' => Some(Atom::Group(Box::new(Alt(vec![vec![]])))), // anchors: full-match anyway
            '(' => {
                if self.peek() == Some('?') {
                    // (?:...) non-capturing
                    self.i += 1;
                    if self.bump() != Some(':') {
                        return None;
                    }
                }
                let inner = self.alt()?;
                if self.bump() != Some(')') {
                    return None;
                }
                Some(Atom::Group(Box::new(inner)))
            }
            '[' => self.class(),
            '\\' => match self.bump()? {
                k @ ('d' | 'w' | 's' | 'D' | 'W' | 'S') => Some(Atom::Class {
                    neg: false,
                    ranges: vec![],
                    kinds: vec![k],
                }),
                'n' => Some(Atom::Ch('\n')),
                't' => Some(Atom::Ch('\t')),
                'r' => Some(Atom::Ch('\r')),
                c => Some(Atom::Ch(c)),
            },
            c => Some(Atom::Ch(c)),
        }
    }
    fn class(&mut self) -> Option<Atom> {
        let neg = if self.peek() == Some('^') {
            self.i += 1;
            true
        } else {
            false
        };
        let (mut ranges, mut kinds) = (Vec::new(), Vec::new());
        let mut first = true;
        loop {
            let c = self.bump()?;
            if c == ']' && !first {
                break;
            }
            first = false;
            if c == '\\' {
                match self.bump()? {
                    k @ ('d' | 'w' | 's' | 'D' | 'W' | 'S') => {
                        kinds.push(k);
                        continue;
                    }
                    e => {
                        if self.peek() == Some('-')
                            && self.cs.get(self.i + 1).map_or(false, |&n| n != ']')
                        {
                            self.i += 1;
                            let hi = self.bump()?;
                            ranges.push((e, hi));
                        } else {
                            ranges.push((e, e));
                        }
                        continue;
                    }
                }
            }
            if self.peek() == Some('-') && self.cs.get(self.i + 1).map_or(false, |&n| n != ']') {
                self.i += 1;
                let mut hi = self.bump()?;
                if hi == '\\' {
                    hi = self.bump()?;
                }
                ranges.push((c, hi));
            } else {
                ranges.push((c, c));
            }
            if ranges.len() + kinds.len() > 64 {
                return None;
            }
        }
        Some(Atom::Class { neg, ranges, kinds })
    }
}

fn kind_hit(k: char, c: char) -> bool {
    let base = match k.to_ascii_lowercase() {
        'd' => c.is_ascii_digit(),
        'w' => c.is_alphanumeric() || c == '_',
        's' => c.is_whitespace(),
        _ => false,
    };
    if k.is_ascii_uppercase() {
        !base
    } else {
        base
    }
}
type Cont<'a> = &'a dyn Fn(&mut usize, usize) -> bool;
fn m_alt(a: &Alt, s: &[char], pos: usize, budget: &mut usize, cont: Cont) -> bool {
    a.0.iter().any(|seq| m_seq(seq, 0, s, pos, budget, cont))
}
fn m_seq(seq: &[Rep], idx: usize, s: &[char], pos: usize, budget: &mut usize, cont: Cont) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    if idx == seq.len() {
        return cont(budget, pos);
    }
    m_rep(&seq[idx], 0, s, pos, budget, &|b, next| {
        m_seq(seq, idx + 1, s, next, b, cont)
    })
}
fn m_rep(r: &Rep, count: usize, s: &[char], pos: usize, budget: &mut usize, cont: Cont) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    // greedy: try one more first, then stop (existence is order-free)
    if r.max.map_or(true, |m| count < m) {
        let more = m_atom(&r.atom, s, pos, budget, &|b, next| {
            if next == pos {
                // empty match: cannot progress; satisfied iff min met
                if count + 1 >= r.min {
                    cont(b, next)
                } else {
                    false
                }
            } else {
                m_rep(r, count + 1, s, next, b, cont)
            }
        });
        if more {
            return true;
        }
    }
    count >= r.min && cont(budget, pos)
}
fn m_atom(a: &Atom, s: &[char], pos: usize, budget: &mut usize, cont: Cont) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    match a {
        Atom::Ch(c) => s.get(pos) == Some(c) && cont(budget, pos + 1),
        Atom::Any => pos < s.len() && cont(budget, pos + 1),
        Atom::Class { neg, ranges, kinds } => match s.get(pos) {
            Some(&c) => {
                let hit = ranges.iter().any(|(lo, hi)| *lo <= c && c <= *hi)
                    || kinds.iter().any(|k| kind_hit(*k, c));
                hit != *neg && cont(budget, pos + 1)
            }
            None => false,
        },
        Atom::Group(inner) => m_alt(inner, s, pos, budget, cont),
    }
}
/// Full-string match with the built-in regex subset (literals, `.`,
/// classes, `\d\w\s` + negations, `* + ? {n} {n,m}`, groups, `|`, `^$`).
pub fn regex_full_match(pattern: &str, text: &str) -> bool {
    if pattern.chars().count() > 512 || text.chars().count() > 512 {
        return false;
    }
    let mut p = RxParser {
        cs: pattern.chars().collect(),
        i: 0,
    };
    let Some(ast) = p.alt() else { return false };
    if p.i != p.cs.len() {
        return false;
    }
    let s: Vec<char> = text.chars().collect();
    let mut budget = 200_000usize;
    m_alt(&ast, &s, 0, &mut budget, &|_, pos| pos == s.len())
}

fn rx_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if ".+*?()|[]{}^$#&-~\\".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RunKind {
    Lower,
    Upper,
    Digit,
    Space,
    Lit(char),
}
fn runs_of(s: &str) -> Vec<(RunKind, usize)> {
    let mut out: Vec<(RunKind, usize)> = Vec::new();
    for c in s.chars() {
        let k = if c.is_ascii_lowercase() {
            RunKind::Lower
        } else if c.is_ascii_uppercase() {
            RunKind::Upper
        } else if c.is_ascii_digit() {
            RunKind::Digit
        } else if c.is_whitespace() {
            RunKind::Space
        } else {
            RunKind::Lit(c)
        };
        match out.last_mut() {
            Some((lk, n)) if *lk == k => *n += 1,
            _ => out.push((k, 1)),
        }
    }
    out
}

/// "regex from: abc123, def456 not: abc, 123" -> verified pattern.
pub fn regex_synthesis(q: &str) -> Option<MoreAnswer> {
    let mut payload = strip_word(q, "regex").unwrap_or(q.trim());
    if let Some(rest) = strip_word(payload, "from") {
        payload = rest;
    }
    let low = payload.to_lowercase();
    let (pos_part, neg_part) = [" not:", " negatives:", " reject:", " not "]
        .iter()
        .filter_map(|sep| low.find(sep).map(|i| (i, sep.len())))
        .min_by_key(|(i, _)| *i)
        .map(|(i, l)| (&payload[..i], &payload[i + l..]))
        .unwrap_or((payload, ""));
    let parse_list = |s: &str| -> Vec<String> {
        s.split(',')
            .map(|x| x.trim().trim_matches(['"', '\'']).to_string())
            .filter(|x| !x.is_empty())
            .collect()
    };
    let pos = parse_list(pos_part);
    let neg = parse_list(neg_part);
    if pos.is_empty() || pos.len() > 16 || neg.len() > 16 {
        return None;
    }
    if pos.iter().chain(&neg).any(|s| s.chars().count() > 64) {
        return None;
    }
    if pos.iter().any(|p| neg.contains(p)) {
        return None;
    } // contradictory examples

    let mut candidates: Vec<String> = Vec::new();
    // 1) shared run-class structure, several quantifier/class styles
    let all_runs: Vec<Vec<(RunKind, usize)>> = pos.iter().map(|p| runs_of(p)).collect();
    let sig = |r: &Vec<(RunKind, usize)>| r.iter().map(|(k, _)| *k).collect::<Vec<_>>();
    if all_runs.iter().all(|r| sig(r) == sig(&all_runs[0])) {
        let width = all_runs[0].len();
        let lens: Vec<(usize, usize)> = (0..width)
            .map(|j| {
                let ls: Vec<usize> = all_runs.iter().map(|r| r[j].1).collect();
                (*ls.iter().min().unwrap(), *ls.iter().max().unwrap())
            })
            .collect();
        for style in 0..6 {
            let mut pat = String::new();
            for (j, (kind, _)) in all_runs[0].iter().enumerate() {
                let (lo, hi) = lens[j];
                let base = match (kind, style) {
                    (RunKind::Lower, 1) | (RunKind::Upper, 1) | (RunKind::Digit, 1) => "\\w".into(),
                    (RunKind::Lower, _) => "[a-z]".into(),
                    (RunKind::Upper, _) => "[A-Z]".into(),
                    (RunKind::Digit, 4) => "\\d".into(),
                    (RunKind::Digit, _) => "[0-9]".into(),
                    (RunKind::Space, _) => "\\s".into(),
                    (RunKind::Lit(c), _) => rx_escape(&c.to_string()),
                };
                pat.push_str(&base);
                pat.push_str(&match style {
                    0 | 1 => {
                        if lo == hi {
                            if lo == 1 {
                                String::new()
                            } else {
                                format!("{{{}}}", lo)
                            }
                        } else {
                            format!("{{{},{}}}", lo, hi)
                        }
                    }
                    2 => {
                        if lo == 1 && hi == 1 {
                            String::new()
                        } else {
                            format!("{{{},{}}}", lo, hi)
                        }
                    }
                    3 | 4 => "+".into(),
                    _ => "*".into(),
                });
            }
            candidates.push(pat);
        }
    }
    // 2) common prefix/suffix around .*
    let (mut pre, mut suf) = (pos[0].clone(), pos[0].clone());
    for p in &pos[1..] {
        while !p.starts_with(&pre) {
            pre.pop();
        }
        while !p.ends_with(&suf) {
            suf.remove(0);
        }
    }
    if !pre.is_empty() || !suf.is_empty() {
        let shortest = pos.iter().map(|p| p.chars().count()).min().unwrap();
        if pre.chars().count() + suf.chars().count() <= shortest {
            candidates.push(format!("{}.*{}", rx_escape(&pre), rx_escape(&suf)));
        }
    }
    // 3) exact literal / alternation (always separates unless contradictory)
    if pos.len() == 1 {
        candidates.push(rx_escape(&pos[0]));
    }
    candidates.push(format!(
        "({})",
        pos.iter()
            .map(|p| rx_escape(p))
            .collect::<Vec<_>>()
            .join("|")
    ));

    let mut seen = HashSet::new();
    for cand in candidates {
        if !seen.insert(cand.clone()) {
            continue;
        }
        if pos.iter().all(|p| regex_full_match(&cand, p))
            && neg.iter().all(|n| !regex_full_match(&cand, n))
        {
            return ans(
                format!(
                    "pattern: ^{}$\nverified: {} positive(s) match, {} negative(s) rejected",
                    cand,
                    pos.len(),
                    neg.len()
                ),
                1.0,
                "regex-synthesis",
            );
        }
    }
    None
}

// ================= program enumeration synthesis =================
// Enumerates expressions over x with + - * and constants by increasing
// size (depth <= 3), pruning by observational equivalence (one
// expression kept per output vector), and returns the smallest exact
// fit. Deterministic order: size, then * before + before -.
#[derive(Clone, Debug)]
enum Expr {
    X,
    C(i64),
    Bin(char, Box<Expr>, Box<Expr>),
}
fn expr_print(e: &Expr, parent_prec: u8) -> String {
    match e {
        Expr::X => "x".into(),
        Expr::C(c) => {
            if *c < 0 && parent_prec > 0 {
                format!("({})", c)
            } else {
                format!("{}", c)
            }
        }
        Expr::Bin(op, l, r) => {
            // canonical: constant factor first (x*2 prints as 2*x)
            let (l, r) = if *op == '*' && matches!(**r, Expr::C(_)) && !matches!(**l, Expr::C(_)) {
                (r, l)
            } else {
                (l, r)
            };
            let prec = if *op == '*' { 2 } else { 1 };
            let ls = expr_print(l, prec);
            let rs = expr_print(r, if *op == '-' { prec + 1 } else { prec });
            let s = format!("{}{}{}", ls, op, rs);
            if prec < parent_prec {
                format!("({})", s)
            } else {
                s
            }
        }
    }
}

/// "program: 1->3, 2->5, 3->7" -> f(x) = 2*x+1
pub fn program_synthesis(q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "program").unwrap_or(q.trim());
    let mut pairs: Vec<(i64, i64)> = Vec::new();
    for part in payload.split([',', ';']) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (a, b) = part.split_once("->").or_else(|| part.split_once("=>"))?;
        let x: i64 = a.trim().parse().ok()?;
        let y: i64 = b.trim().parse().ok()?;
        if x.abs() > 1_000_000 || y.abs() > 1_000_000 {
            return None;
        }
        if let Some(&(_, py)) = pairs.iter().find(|(px, _)| *px == x) {
            if py != y {
                return None;
            } // contradictory examples
            continue;
        }
        pairs.push((x, y));
    }
    if pairs.is_empty() || pairs.len() > 12 {
        return None;
    }
    let target: Vec<i128> = pairs.iter().map(|(_, y)| *y as i128).collect();

    // constant pool: small constants + values derived from the examples
    let mut consts: Vec<i64> = vec![0, 1, 2, 3, -1];
    for (x, y) in &pairs {
        for v in [*x, *y, y - x] {
            if v.abs() <= 1000 {
                consts.push(v);
            }
        }
    }
    consts.sort_by_key(|v| (v.abs(), *v));
    consts.dedup();
    consts.truncate(13);

    #[derive(Clone)]
    struct Cand {
        e: Expr,
        out: Vec<i128>,
        depth: u8,
    }
    let eval_leaf = |e: &Expr| -> Vec<i128> {
        pairs
            .iter()
            .map(|(x, _)| match e {
                Expr::X => *x as i128,
                Expr::C(c) => *c as i128,
                _ => 0,
            })
            .collect()
    };
    let mut levels: HashMap<usize, Vec<Cand>> = HashMap::new();
    let mut seen: HashSet<Vec<i128>> = HashSet::new();
    let mut leaves = Vec::new();
    for e in std::iter::once(Expr::X).chain(consts.iter().map(|c| Expr::C(*c))) {
        let out = eval_leaf(&e);
        if out == target {
            return ans(
                format!(
                    "f(x) = {}\nverified on {} example(s)",
                    expr_print(&e, 0),
                    pairs.len()
                ),
                1.0,
                "program-synthesis",
            );
        }
        if seen.insert(out.clone()) {
            leaves.push(Cand { e, out, depth: 0 });
        }
    }
    levels.insert(1, leaves);
    let mut budget: usize = 3_000_000;
    for size in [3usize, 5, 7] {
        let partitions: &[(usize, usize)] = match size {
            3 => &[(1, 1)],
            5 => &[(3, 1), (1, 3)],
            _ => &[(5, 1), (3, 3), (1, 5)],
        };
        let mut level: Vec<Cand> = Vec::new();
        for &(ls, rs) in partitions {
            let (lefts, rights) = (levels.get(&ls)?.clone(), levels.get(&rs)?.clone());
            for op in ['*', '+', '-'] {
                for l in &lefts {
                    for r in &rights {
                        if budget == 0 {
                            return None;
                        } // bounded: decline
                        budget -= 1;
                        let depth = l.depth.max(r.depth) + 1;
                        if depth > 3 {
                            continue;
                        }
                        let mut out = Vec::with_capacity(pairs.len());
                        let mut ok = true;
                        for i in 0..pairs.len() {
                            let v = match op {
                                '*' => l.out[i].checked_mul(r.out[i]),
                                '+' => l.out[i].checked_add(r.out[i]),
                                _ => l.out[i].checked_sub(r.out[i]),
                            };
                            match v {
                                Some(v) if v.abs() <= 1_000_000_000_000_000 => out.push(v),
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            continue;
                        }
                        let e = Expr::Bin(op, Box::new(l.e.clone()), Box::new(r.e.clone()));
                        if out == target {
                            return ans(
                                format!(
                                    "f(x) = {}\nverified on {} example(s)",
                                    expr_print(&e, 0),
                                    pairs.len()
                                ),
                                1.0,
                                "program-synthesis",
                            );
                        }
                        if seen.insert(out.clone()) {
                            level.push(Cand { e, out, depth });
                        }
                    }
                }
            }
        }
        levels.insert(size, level);
    }
    None // no expression of size <= 7 / depth <= 3 fits exactly
}

// ================= SAT (DPLL) + SMT-lite (difference logic) =================
#[derive(Clone, Debug)]
enum Formula {
    Var(String),
    Const(bool),
    Not(Box<Formula>),
    And(Box<Formula>, Box<Formula>),
    Or(Box<Formula>, Box<Formula>),
}
fn formula_eval(f: &Formula, assign: &HashMap<String, bool>) -> bool {
    match f {
        Formula::Var(v) => assign.get(v).copied().unwrap_or(false),
        Formula::Const(b) => *b,
        Formula::Not(a) => !formula_eval(a, assign),
        Formula::And(a, b) => formula_eval(a, assign) && formula_eval(b, assign),
        Formula::Or(a, b) => formula_eval(a, assign) || formula_eval(b, assign),
    }
}
#[derive(Clone, Debug, PartialEq)]
enum SatTok {
    Id(String),
    And,
    Or,
    Not,
    LP,
    RP,
}
fn sat_lex(s: &str) -> Option<Vec<SatTok>> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '(' {
            out.push(SatTok::LP);
            i += 1;
        } else if c == ')' {
            out.push(SatTok::RP);
            i += 1;
        } else if c == '!' || c == '~' {
            out.push(SatTok::Not);
            i += 1;
        } else if c == '&' {
            if cs.get(i + 1) == Some(&'&') {
                i += 1;
            }
            out.push(SatTok::And);
            i += 1;
        } else if c == '|' {
            if cs.get(i + 1) == Some(&'|') {
                i += 1;
            }
            out.push(SatTok::Or);
            i += 1;
        } else if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                i += 1;
            }
            let w: String = cs[st..i].iter().collect();
            out.push(match w.to_lowercase().as_str() {
                "and" => SatTok::And,
                "or" => SatTok::Or,
                "not" => SatTok::Not,
                _ => SatTok::Id(w),
            });
        } else {
            return None;
        }
        if out.len() > 512 {
            return None;
        }
    }
    Some(out)
}
struct SatParser {
    t: Vec<SatTok>,
    i: usize,
    nodes: usize,
}
impl SatParser {
    fn peek(&self) -> Option<&SatTok> {
        self.t.get(self.i)
    }
    fn or(&mut self) -> Option<Formula> {
        let mut l = self.and()?;
        while self.peek() == Some(&SatTok::Or) {
            self.i += 1;
            let r = self.and()?;
            self.nodes += 1;
            if self.nodes > 256 {
                return None;
            }
            l = Formula::Or(Box::new(l), Box::new(r));
        }
        Some(l)
    }
    fn and(&mut self) -> Option<Formula> {
        let mut l = self.unary()?;
        while self.peek() == Some(&SatTok::And) {
            self.i += 1;
            let r = self.unary()?;
            self.nodes += 1;
            if self.nodes > 256 {
                return None;
            }
            l = Formula::And(Box::new(l), Box::new(r));
        }
        Some(l)
    }
    fn unary(&mut self) -> Option<Formula> {
        if self.peek() == Some(&SatTok::Not) {
            self.i += 1;
            self.nodes += 1;
            if self.nodes > 256 {
                return None;
            }
            return Some(Formula::Not(Box::new(self.unary()?)));
        }
        self.atom()
    }
    fn atom(&mut self) -> Option<Formula> {
        match self.peek()?.clone() {
            SatTok::LP => {
                self.i += 1;
                let f = self.or()?;
                if self.peek() != Some(&SatTok::RP) {
                    return None;
                }
                self.i += 1;
                Some(f)
            }
            SatTok::Id(w) => {
                self.i += 1;
                self.nodes += 1;
                Some(match w.to_lowercase().as_str() {
                    "true" => Formula::Const(true),
                    "false" => Formula::Const(false),
                    _ => Formula::Var(w),
                })
            }
            _ => None,
        }
    }
}
struct Tseitin {
    clauses: Vec<Vec<i32>>,
    ids: HashMap<String, i32>,
    next: i32,
}
impl Tseitin {
    fn var_id(&mut self, name: &str) -> i32 {
        if let Some(id) = self.ids.get(name) {
            return *id;
        }
        self.next += 1;
        self.ids.insert(name.to_string(), self.next);
        self.next
    }
    fn fresh(&mut self) -> i32 {
        self.next += 1;
        self.next
    }
    /// Returns the literal standing for the subformula.
    fn encode(&mut self, f: &Formula) -> i32 {
        match f {
            Formula::Var(v) => self.var_id(v),
            Formula::Const(b) => {
                let g = self.fresh();
                self.clauses.push(vec![if *b { g } else { -g }]);
                g
            }
            Formula::Not(a) => -self.encode(a),
            Formula::And(a, b) => {
                let (la, lb) = (self.encode(a), self.encode(b));
                let g = self.fresh();
                self.clauses.push(vec![-g, la]);
                self.clauses.push(vec![-g, lb]);
                self.clauses.push(vec![g, -la, -lb]);
                g
            }
            Formula::Or(a, b) => {
                let (la, lb) = (self.encode(a), self.encode(b));
                let g = self.fresh();
                self.clauses.push(vec![-la, g]);
                self.clauses.push(vec![-lb, g]);
                self.clauses.push(vec![la, lb, -g]);
                g
            }
        }
    }
}
/// DPLL with unit propagation over CNF; assignment indexed by var-1.
fn dpll(clauses: &[Vec<i32>], assign: &mut Vec<Option<bool>>) -> bool {
    loop {
        let mut changed = false;
        let mut all_sat = true;
        for clause in clauses {
            let mut unassigned: Vec<i32> = Vec::new();
            let mut sat = false;
            for &lit in clause {
                match assign[(lit.abs() - 1) as usize] {
                    Some(v) if v == (lit > 0) => {
                        sat = true;
                        break;
                    }
                    None => unassigned.push(lit),
                    _ => {}
                }
            }
            if sat {
                continue;
            }
            all_sat = false;
            if unassigned.is_empty() {
                return false;
            } // conflict
            if unassigned.len() == 1 {
                let lit = unassigned[0];
                assign[(lit.abs() - 1) as usize] = Some(lit > 0);
                changed = true;
            }
        }
        if all_sat {
            return true;
        }
        if !changed {
            break;
        }
    }
    // branch on the first unassigned variable in an unsatisfied clause
    let branch = clauses
        .iter()
        .flat_map(|c| c.iter())
        .copied()
        .find(|lit| assign[(lit.abs() - 1) as usize].is_none());
    let Some(lit) = branch else { return true };
    for val in [true, false] {
        let mut trial = assign.clone();
        trial[(lit.abs() - 1) as usize] = Some(val);
        if dpll(clauses, &mut trial) {
            *assign = trial;
            return true;
        }
    }
    false
}

/// "sat: (a or b) and (not a)" -> sat assignment, or "unsat".
pub fn sat_solve(q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "sat").unwrap_or(q.trim());
    if payload.len() > 1024 {
        return None;
    }
    let toks = sat_lex(payload)?;
    let mut p = SatParser {
        t: toks,
        i: 0,
        nodes: 0,
    };
    let formula = p.or()?;
    if p.i != p.t.len() {
        return None;
    }
    let mut tz = Tseitin {
        clauses: Vec::new(),
        ids: HashMap::new(),
        next: 0,
    };
    let root = tz.encode(&formula);
    tz.clauses.push(vec![root]);
    if tz.ids.len() > 20 {
        return None;
    } // bounded
    let mut assign = vec![None; tz.next as usize];
    if !dpll(&tz.clauses, &mut assign) {
        return ans("unsat".into(), 1.0, "sat-smt");
    }
    let mut vars: Vec<(&String, &i32)> = tz.ids.iter().collect();
    vars.sort();
    let model: HashMap<String, bool> = vars
        .iter()
        .map(|(name, id)| {
            (
                name.to_string(),
                assign[(**id - 1) as usize].unwrap_or(false),
            )
        })
        .collect();
    if !formula_eval(&formula, &model) {
        return None;
    } // never report a bad model
    if vars.is_empty() {
        return ans("sat: (no variables)".into(), 1.0, "sat-smt");
    }
    let listing = vars
        .iter()
        .map(|(name, _)| format!("{}={}", name, model[*name]))
        .collect::<Vec<_>>()
        .join(", ");
    ans(format!("sat: {}", listing), 1.0, "sat-smt")
}

const MAX_WALKSAT_STEPS: usize = 50_000;
const MAX_WALKSAT_RESTARTS: usize = 16;
const MAX_WALKSAT_LITERAL_CHECKS: usize = 2_000_000;

struct WalkSatRng(u64);
impl WalkSatRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn index(&mut self, len: usize) -> usize {
        (self.next_u64() % len.max(1) as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn clause_satisfied_bounded(
    clause: &[i32],
    assignment: &[bool],
    checks_left: &mut usize,
) -> Option<bool> {
    for &literal in clause {
        if *checks_left == 0 {
            return None;
        }
        *checks_left -= 1;
        let variable = literal.unsigned_abs().checked_sub(1)? as usize;
        let value = *assignment.get(variable)?;
        if value == (literal > 0) {
            return Some(true);
        }
    }
    Some(false)
}

fn unsatisfied_clauses(
    clauses: &[Vec<i32>],
    assignment: &[bool],
    checks_left: &mut usize,
) -> Option<Vec<usize>> {
    clauses
        .iter()
        .enumerate()
        .filter_map(|(index, clause)| {
            match clause_satisfied_bounded(clause, assignment, checks_left) {
                Some(true) => None,
                Some(false) => Some(Some(index)),
                None => Some(None),
            }
        })
        .collect()
}

/// Bounded WalkSAT-style local search over the existing propositional syntax.
///
/// Format: `walksat: (a or b) and (not a); steps=1000; restarts=8; noise=0.35; seed=42`.
/// Only verified satisfying assignments are returned; exhausting the budget
/// declines and never claims that a formula is unsatisfiable.
pub fn walksat_solve(q: &str) -> Option<MoreAnswer> {
    if q.len() > MAX_QUERY {
        return None;
    }
    let input = strip_word(q, "walksat")?;
    let mut parts = input.split(';');
    let formula_text = parts.next()?.trim();
    if formula_text.is_empty() {
        return None;
    }

    let (mut steps, mut restarts, mut noise, mut explicit_seed) =
        (1_000usize, 8usize, 0.35f64, None);
    let mut seen_options = HashSet::new();
    for option in parts {
        let (key, value) = option.trim().split_once('=')?;
        let key = key.trim().to_ascii_lowercase();
        let value = value.trim();
        if !seen_options.insert(key.clone()) {
            return None;
        }
        match key.as_str() {
            "steps" => steps = value.parse().ok()?,
            "restarts" => restarts = value.parse().ok()?,
            "noise" => noise = value.parse().ok()?,
            "seed" => explicit_seed = Some(value.parse::<u64>().ok()?),
            _ => return None,
        }
    }
    if !(1..=MAX_WALKSAT_STEPS).contains(&steps)
        || !(1..=MAX_WALKSAT_RESTARTS).contains(&restarts)
        || !noise.is_finite()
        || !(0.0..=1.0).contains(&noise)
    {
        return None;
    }

    let tokens = sat_lex(formula_text)?;
    let mut parser = SatParser {
        t: tokens,
        i: 0,
        nodes: 0,
    };
    let formula = parser.or()?;
    if parser.i != parser.t.len() {
        return None;
    }
    let mut encoding = Tseitin {
        clauses: Vec::new(),
        ids: HashMap::new(),
        next: 0,
    };
    let root = encoding.encode(&formula);
    encoding.clauses.push(vec![root]);
    if encoding.ids.len() > 20 || encoding.clauses.len() > 2_048 || encoding.next <= 0 {
        return None;
    }

    let seed = explicit_seed.unwrap_or_else(|| {
        let mut fingerprint = 0xcbf2_9ce4_8422_2325u64;
        for byte in formula_text.bytes() {
            fingerprint ^= u64::from(byte);
            fingerprint = fingerprint.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0);
        fingerprint ^ clock.rotate_left(17)
    });
    let mut rng = WalkSatRng::new(seed);
    let mut checks_left = MAX_WALKSAT_LITERAL_CHECKS;
    let mut flips = 0usize;

    for _ in 0..restarts {
        let mut assignment = (0..encoding.next as usize)
            .map(|_| rng.next_u64() & 1 != 0)
            .collect::<Vec<_>>();
        for flip in 0..=steps {
            let unsatisfied =
                unsatisfied_clauses(&encoding.clauses, &assignment, &mut checks_left)?;
            if unsatisfied.is_empty() {
                let model = encoding
                    .ids
                    .iter()
                    .map(|(name, &id)| (name.clone(), assignment[(id - 1) as usize]))
                    .collect::<HashMap<_, _>>();
                if !formula_eval(&formula, &model) {
                    return None;
                }
                let mut variables = encoding.ids.iter().collect::<Vec<_>>();
                variables.sort_by(|(left, _), (right, _)| left.cmp(right));
                let listing = if variables.is_empty() {
                    "(no variables)".to_string()
                } else {
                    variables
                        .iter()
                        .map(|(name, _)| format!("{name}={}", model[*name]))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                return ans(
                    format!("sat: {listing} (WalkSAT-style; flips={flips}; seed={seed})"),
                    1.0,
                    "walksat-local-search",
                );
            }
            if flip == steps {
                break;
            }

            let clause = &encoding.clauses[unsatisfied[rng.index(unsatisfied.len())]];
            let mut variables = clause
                .iter()
                .map(|literal| literal.unsigned_abs().checked_sub(1).map(|id| id as usize))
                .collect::<Option<Vec<_>>>()?;
            variables.sort_unstable();
            variables.dedup();
            if variables.is_empty() {
                return None;
            }
            let variable = if rng.unit() < noise {
                variables[rng.index(variables.len())]
            } else {
                let mut best_score = usize::MAX;
                let mut best_variables = Vec::new();
                for variable in variables {
                    assignment[variable] = !assignment[variable];
                    let score =
                        unsatisfied_clauses(&encoding.clauses, &assignment, &mut checks_left)?
                            .len();
                    assignment[variable] = !assignment[variable];
                    if score < best_score {
                        best_score = score;
                        best_variables.clear();
                        best_variables.push(variable);
                    } else if score == best_score {
                        best_variables.push(variable);
                    }
                }
                best_variables[rng.index(best_variables.len())]
            };
            assignment[variable] = !assignment[variable];
            flips += 1;
        }
    }
    None
}

/// Parse a linear side into (var coefficients, constant).
fn parse_linear(s: &str) -> Option<(HashMap<String, i64>, i64)> {
    let mut coeffs: HashMap<String, i64> = HashMap::new();
    let mut constant: i64 = 0;
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut sign: i64 = 1;
    let mut terms = 0;
    while i < cs.len() {
        while i < cs.len() && cs[i].is_whitespace() {
            i += 1;
        }
        if i >= cs.len() {
            break;
        }
        if cs[i] == '+' || cs[i] == '-' {
            sign = if cs[i] == '-' { -1 } else { 1 };
            i += 1;
            while i < cs.len() && cs[i].is_whitespace() {
                i += 1;
            }
            if i >= cs.len() {
                return None;
            }
        }
        // optional numeric coefficient / constant
        let st = i;
        while i < cs.len() && cs[i].is_ascii_digit() {
            i += 1;
        }
        let num: Option<i64> = if i > st {
            Some(cs[st..i].iter().collect::<String>().parse().ok()?)
        } else {
            None
        };
        while i < cs.len() && cs[i].is_whitespace() {
            i += 1;
        }
        if i < cs.len() && cs[i] == '*' {
            i += 1;
            while i < cs.len() && cs[i].is_whitespace() {
                i += 1;
            }
        }
        if i < cs.len() && (cs[i].is_alphabetic() || cs[i] == '_') {
            let st = i;
            while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                i += 1;
            }
            let var: String = cs[st..i].iter().collect();
            *coeffs.entry(var).or_insert(0) += sign * num.unwrap_or(1);
        } else if let Some(n) = num {
            constant += sign * n;
        } else {
            return None;
        }
        terms += 1;
        if terms > 16 {
            return None;
        }
        sign = 1;
    }
    if terms == 0 {
        return None;
    }
    Some((coeffs, constant))
}

/// "smt: x - y <= 3, y - x <= -5" -> difference logic via Bellman-Ford.
pub fn smt_solve(q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "smt").unwrap_or(q.trim());
    if payload.len() > 2048 {
        return None;
    }
    // normalized constraints: x - y <= c  (None variable = zero constant)
    let mut cons: Vec<(Option<String>, Option<String>, i64)> = Vec::new();
    let mut var_set: HashSet<String> = HashSet::new();
    for seg in payload.split([',', ';']) {
        for seg in seg.split(" and ") {
            let seg = seg.trim();
            if seg.is_empty() {
                continue;
            }
            let (op, at) = ["<=", ">=", "==", "!=", "<", ">", "="]
                .iter()
                .filter_map(|op| seg.find(op).map(|i| (*op, i)))
                .min_by_key(|(_, i)| *i)?;
            if op == "!=" {
                return None;
            } // disjunction: not difference logic
            let (lc, lk) = parse_linear(&seg[..at])?;
            let (rc, rk) = parse_linear(&seg[at + op.len()..])?;
            let mut coeffs = lc;
            for (v, c) in rc {
                *coeffs.entry(v).or_insert(0) -= c;
            }
            coeffs.retain(|_, c| *c != 0);
            let constant = lk - rk; // sum(coeff*var) + constant OP 0
            for v in coeffs.keys() {
                var_set.insert(v.clone());
            }
            // each direction becomes x - y <= bound
            let dirs: Vec<(i64, i64)> = match op {
                // (coeff multiplier, bound adjust)
                "<=" => vec![(1, 0)],
                "<" => vec![(1, -1)],
                ">=" => vec![(-1, 0)],
                ">" => vec![(-1, -1)],
                _ => vec![(1, 0), (-1, 0)], // == or =
            };
            for (mul, adj) in dirs {
                // mul*(sum + constant) <= adj  =>  sum' <= adj - mul*constant
                let bound = adj - mul * constant;
                if bound.abs() > 1_000_000_000 {
                    return None;
                }
                let terms: Vec<(&String, i64)> = coeffs.iter().map(|(v, c)| (v, mul * c)).collect();
                match terms.len() {
                    0 => {
                        if 0 > bound {
                            return ans("unsat".into(), 1.0, "sat-smt");
                        }
                    }
                    1 => {
                        let (v, c) = terms[0];
                        if c == 1 {
                            cons.push((Some(v.clone()), None, bound));
                        } else if c == -1 {
                            cons.push((None, Some(v.clone()), bound));
                        } else {
                            return None;
                        } // not a difference constraint
                    }
                    2 => {
                        let (a, b) = (terms[0], terms[1]);
                        if a.1 == 1 && b.1 == -1 {
                            cons.push((Some(a.0.clone()), Some(b.0.clone()), bound));
                        } else if a.1 == -1 && b.1 == 1 {
                            cons.push((Some(b.0.clone()), Some(a.0.clone()), bound));
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            if cons.len() > 128 {
                return None;
            }
        }
    }
    if cons.is_empty() || var_set.len() > 32 {
        return None;
    }
    let mut vars: Vec<String> = var_set.into_iter().collect();
    vars.sort();
    let idx = |v: &Option<String>| -> usize {
        match v {
            None => vars.len(),
            Some(name) => vars.iter().position(|x| x == name).unwrap(),
        }
    };
    // edge y -> x weight c encodes x - y <= c; dist = assignment.
    // All-zero init = virtual source; a relaxation on pass n proves a
    // negative cycle, i.e. unsatisfiability.
    let n = vars.len() + 1;
    let mut dist = vec![0i64; n];
    for pass in 0..n {
        let mut relaxed = false;
        for (x, y, c) in &cons {
            let (xi, yi) = (idx(x), idx(y));
            if dist[xi] > dist[yi] + c {
                if pass == n - 1 {
                    return ans(
                        "unsat: negative cycle in difference constraints".into(),
                        1.0,
                        "sat-smt",
                    );
                }
                dist[xi] = dist[yi] + c;
                relaxed = true;
            }
        }
        if !relaxed {
            break;
        }
    }
    let zero = dist[vars.len()];
    let value = |v: &Option<String>| -> i64 {
        match v {
            None => 0,
            Some(name) => dist[idx(&Some(name.clone()))] - zero,
        }
    };
    if cons.iter().any(|(x, y, c)| value(x) - value(y) > *c) {
        return None;
    }
    let listing = vars
        .iter()
        .map(|v| format!("{}={}", v, value(&Some(v.clone()))))
        .collect::<Vec<_>>()
        .join(", ");
    ans(format!("sat: {}", listing), 1.0, "sat-smt")
}

/// Dispatcher: "smt: ..." goes to difference logic, else SAT.
pub fn sat_smt(q: &str) -> Option<MoreAnswer> {
    if has_word(q, "smt") {
        smt_solve(q)
    } else {
        sat_solve(q)
    }
}

// ================= minimax tic-tac-toe (alpha-beta) =================
fn ttt_winner(b: &[char; 9]) -> Option<char> {
    const LINES: [[usize; 3]; 8] = [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [0, 3, 6],
        [1, 4, 7],
        [2, 5, 8],
        [0, 4, 8],
        [2, 4, 6],
    ];
    for line in LINES {
        let c = b[line[0]];
        if c != '.' && c == b[line[1]] && c == b[line[2]] {
            return Some(c);
        }
    }
    None
}
fn ttt_both_win(b: &[char; 9]) -> bool {
    const LINES: [[usize; 3]; 8] = [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [0, 3, 6],
        [1, 4, 7],
        [2, 5, 8],
        [0, 4, 8],
        [2, 4, 6],
    ];
    let wins = |p: char| LINES.iter().any(|l| l.iter().all(|&i| b[i] == p));
    wins('X') && wins('O')
}
/// Score from X's perspective; faster wins / slower losses preferred.
fn ttt_search(b: &mut [char; 9], turn: char, depth: i32, mut alpha: i32, mut beta: i32) -> i32 {
    match ttt_winner(b) {
        Some('X') => return 10 - depth,
        Some('O') => return depth - 10,
        _ => {}
    }
    if !b.contains(&'.') {
        return 0;
    }
    let next = if turn == 'X' { 'O' } else { 'X' };
    if turn == 'X' {
        let mut best = i32::MIN;
        for i in 0..9 {
            if b[i] != '.' {
                continue;
            }
            b[i] = 'X';
            best = best.max(ttt_search(b, next, depth + 1, alpha, beta));
            b[i] = '.';
            alpha = alpha.max(best);
            if alpha >= beta {
                break;
            } // beta cutoff
        }
        best
    } else {
        let mut best = i32::MAX;
        for i in 0..9 {
            if b[i] != '.' {
                continue;
            }
            b[i] = 'O';
            best = best.min(ttt_search(b, next, depth + 1, alpha, beta));
            b[i] = '.';
            beta = beta.min(best);
            if alpha >= beta {
                break;
            } // alpha cutoff
        }
        best
    }
}

/// "tictactoe: XX.O....." -> best move (positions 1-9) + outcome.
pub fn minimax_tictactoe(q: &str) -> Option<MoreAnswer> {
    let mut payload = q.trim();
    for w in ["tictactoe", "tic-tac-toe", "tic tac toe"] {
        if let Some(rest) = strip_word(payload, w) {
            payload = rest;
            break;
        }
    }
    let board_str = payload.split_whitespace().next()?;
    let chars: Vec<char> = board_str.chars().collect();
    if chars.len() != 9 {
        return None;
    }
    let mut board = ['.'; 9];
    for (i, c) in chars.iter().enumerate() {
        board[i] = match c {
            'X' | 'x' => 'X',
            'O' | 'o' => 'O',
            '.' | '-' | '_' => '.',
            _ => return None,
        };
    }
    if ttt_both_win(&board) {
        return None;
    }
    let (nx, no) = (
        board.iter().filter(|&&c| c == 'X').count(),
        board.iter().filter(|&&c| c == 'O').count(),
    );
    if nx != no && nx != no + 1 {
        return None;
    } // unreachable position
    if let Some(w) = ttt_winner(&board) {
        if (w == 'X' && nx != no + 1) || (w == 'O' && nx != no) {
            return None;
        }
        return ans(format!("terminal: {} wins", w), 1.0, "minimax-tictactoe");
    }
    if !board.contains(&'.') {
        return ans("terminal: draw".into(), 1.0, "minimax-tictactoe");
    }
    let low = payload.to_lowercase();
    let turn = if low.contains("o to move") {
        'O'
    } else if low.contains("x to move") {
        'X'
    } else if nx == no {
        'X'
    } else {
        'O'
    };
    let next = if turn == 'X' { 'O' } else { 'X' };
    let (mut best_move, mut best_score) =
        (usize::MAX, if turn == 'X' { i32::MIN } else { i32::MAX });
    for i in 0..9 {
        if board[i] != '.' {
            continue;
        }
        board[i] = turn;
        let score = ttt_search(&mut board, next, 1, i32::MIN, i32::MAX);
        board[i] = '.';
        let better = if turn == 'X' {
            score > best_score
        } else {
            score < best_score
        };
        if better {
            best_score = score;
            best_move = i;
        }
    }
    let outcome = if best_score > 0 {
        "X wins"
    } else if best_score < 0 {
        "O wins"
    } else {
        "draw"
    };
    ans(
        format!(
            "best move: position {} (row {}, col {}) for {}; outcome with optimal play: {}",
            best_move + 1,
            best_move / 3 + 1,
            best_move % 3 + 1,
            turn,
            outcome
        ),
        1.0,
        "minimax-tictactoe",
    )
}

// ================= expert systems (forward chaining) =================
// Symptom phrases become facts; rules fire to a fixpoint, conclusions
// becoming new facts for chained rules. Every conclusion cites the
// fired rules. Domains: computer troubleshooting + home repair only —
// medical questions decline, unknown problems decline.
struct ExpertRule {
    id: &'static str,
    premises: &'static [&'static str],
    conclusion_tag: &'static str,
    conclusion: &'static str,
    advice: &'static str,
    priority: u8,
}
const fn rule(
    id: &'static str,
    premises: &'static [&'static str],
    tag: &'static str,
    conclusion: &'static str,
    advice: &'static str,
    priority: u8,
) -> ExpertRule {
    ExpertRule {
        id,
        premises,
        conclusion_tag: tag,
        conclusion,
        advice,
        priority,
    }
}
static SYMPTOMS: &[(&str, &str)] = &[
    // computer
    ("won't turn on", "no_power"),
    ("wont turn on", "no_power"),
    ("doesn't turn on", "no_power"),
    ("not turning on", "no_power"),
    ("no power", "no_power"),
    ("won't start", "no_power"),
    ("completely dead", "no_power"),
    ("no lights", "no_lights"),
    ("no light", "no_lights"),
    ("no led", "no_lights"),
    ("lights on", "lights_on"),
    ("led on", "lights_on"),
    ("lights are on", "lights_on"),
    ("fans spin", "fans_spin"),
    ("fan spins", "fans_spin"),
    ("fans running", "fans_spin"),
    ("no display", "no_display"),
    ("black screen", "no_display"),
    ("blank screen", "no_display"),
    ("no signal", "no_display"),
    ("very slow", "slow"),
    ("running slow", "slow"),
    ("so slow", "slow"),
    ("laggy", "slow"),
    ("disk full", "disk_full"),
    ("storage full", "disk_full"),
    ("out of space", "disk_full"),
    ("overheating", "overheating"),
    ("gets hot", "overheating"),
    ("very hot", "overheating"),
    ("fan loud", "loud_fan"),
    ("loud fan", "loud_fan"),
    ("fans loud", "loud_fan"),
    ("shuts down under load", "shutdown_load"),
    ("shutdown when gaming", "shutdown_load"),
    ("turns off when gaming", "shutdown_load"),
    ("shuts off when gaming", "shutdown_load"),
    ("wifi drops", "wifi_drops"),
    ("wi-fi drops", "wifi_drops"),
    ("wifi disconnects", "wifi_drops"),
    ("internet drops", "wifi_drops"),
    ("blue screen", "blue_screen"),
    ("bsod", "blue_screen"),
    ("clicking noise", "clicking"),
    ("clicking sound", "clicking"),
    ("clicks repeatedly", "clicking"),
    ("not charging", "battery_no_charge"),
    ("won't charge", "battery_no_charge"),
    ("wont charge", "battery_no_charge"),
    ("outlet dead", "outlet_dead"),
    ("outlet doesn't work", "outlet_dead"),
    ("gfci", "outlet_dead"),
    // home repair
    ("leak under sink", "leak_sink"),
    ("leaking under sink", "leak_sink"),
    ("under the sink", "leak_sink"),
    ("sink leaks", "leak_sink"),
    ("toilet running", "toilet_running"),
    ("toilet keeps running", "toilet_running"),
    ("running toilet", "toilet_running"),
    ("breaker trips", "breaker_trips"),
    ("breaker keeps tripping", "breaker_trips"),
    ("trips the breaker", "breaker_trips"),
    ("breaker tripped", "breaker_tripped"),
    ("no hot water", "no_hot_water"),
    ("water not hot", "no_hot_water"),
    ("pilot out", "pilot_out"),
    ("pilot light out", "pilot_out"),
    ("pilot won't stay", "pilot_out"),
    ("smell gas", "gas_smell"),
    ("gas smell", "gas_smell"),
    ("rotten egg", "gas_smell"),
    ("faucet drip", "faucet_drip"),
    ("dripping faucet", "faucet_drip"),
    ("tap drips", "faucet_drip"),
    ("door won't latch", "door_latch"),
    ("door wont latch", "door_latch"),
    ("won't latch", "door_latch"),
    ("doesn't latch", "door_latch"),
    ("damp wall", "damp_wall"),
    ("wet wall", "damp_wall"),
    ("musty", "damp_wall"),
    ("mold", "damp_wall"),
    ("mould", "damp_wall"),
    ("space heater", "heavy_load"),
    ("hair dryer", "heavy_load"),
    ("microwave", "heavy_load"),
];
static EXPERT_RULES: &[ExpertRule] = &[
    // computer troubleshooting
    rule("R1", &["no_power", "no_lights"], "power_fault",
         "likely mains power / power-supply fault (no power reaches the board)",
         "Try a known-good outlet and cable, check the PSU switch and fuse; if still dead, the PSU likely needs replacement.", 50),
    rule("R2", &["power_fault", "outlet_dead"], "circuit_fault",
         "the fault is upstream: dead outlet / tripped breaker or GFCI, not the computer",
         "Reset the GFCI and check the breaker panel before replacing any computer parts.", 70),
    rule("R3", &["fans_spin", "no_display"], "display_fault",
         "machine POSTs partially: likely RAM seating, GPU, or display path fault",
         "Reseat RAM sticks one at a time, reseat the GPU, and try the motherboard's video output.", 50),
    rule("R4", &["lights_on", "no_display"], "display_fault",
         "power is present but no display: likely display cable, GPU, or RAM fault",
         "Swap the display cable/input, reseat RAM, and test with integrated graphics if available.", 45),
    rule("R5", &["slow", "disk_full"], "storage_pressure",
         "slowness is likely storage pressure from a nearly full disk",
         "Free at least 15% of the disk, empty trash/downloads, then re-check speed.", 50),
    rule("R6", &["overheating", "shutdown_load"], "cooling_fault",
         "thermal shutdown under load: cooling system cannot shed heat",
         "Clean dust from fans/heatsinks, verify all fans spin, and consider fresh thermal paste.", 60),
    rule("R7", &["loud_fan", "overheating"], "cooling_fault",
         "fans at full speed yet hot: blocked airflow or dried thermal paste",
         "Clear vents, clean filters/fans, and check CPU/GPU temperatures under load.", 50),
    rule("R8", &["wifi_drops"], "wifi_fault",
         "likely Wi-Fi driver, router, or interference problem",
         "Update the Wi-Fi driver, reboot the router, try 5 GHz, and test wired to isolate.", 40),
    rule("R9", &["blue_screen"], "driver_or_ram_fault",
         "blue screens usually mean a faulty driver or unstable RAM",
         "Note the stop code, update/roll back recent drivers, and run a memory test.", 40),
    rule("R10", &["clicking", "slow"], "failing_drive",
         "clicking plus slowness is the classic signature of a failing hard drive",
         "Back up important data immediately, then replace the drive (an SSD is the usual upgrade).", 65),
    rule("R11", &["battery_no_charge"], "charge_fault",
         "likely charger, charge port, or worn-out battery",
         "Try a known-good charger, inspect the port for debris/damage, and check battery health in settings.", 45),
    // home repair
    rule("H1", &["gas_smell"], "gas_emergency",
         "possible gas leak: treat as an emergency",
         "Leave the building now, do not flip switches, and call the gas utility / emergency line from outside.", 100),
    rule("H2", &["leak_sink"], "sink_leak",
         "likely a loose trap joint or worn slip-joint washer under the sink",
         "Close the shutoff valves, dry everything, tighten trap nuts hand-tight plus a quarter turn, replace cracked washers.", 50),
    rule("H3", &["toilet_running"], "toilet_fault",
         "a running toilet is usually a worn flapper or a fill valve set too high",
         "Check the flapper seal for warping/debris and lower the fill level below the overflow tube.", 50),
    rule("H4", &["breaker_trips", "heavy_load"], "circuit_overload",
         "the circuit is overloaded by a high-draw appliance",
         "Move the heater/dryer/microwave to another circuit; a 15 A circuit trips around 1800 W total.", 60),
    rule("H5", &["breaker_trips"], "circuit_fault_home",
         "repeated breaker trips mean overload or a short in something on that circuit",
         "Unplug everything on the circuit, reset, and reconnect one item at a time to find the culprit.", 45),
    rule("H6", &["no_hot_water", "pilot_out"], "water_heater_fault",
         "pilot is out, so the water heater cannot fire",
         "Relight the pilot per the label instructions; if it will not stay lit, the thermocouple likely needs replacement.", 55),
    rule("H7", &["faucet_drip"], "faucet_fault",
         "a dripping faucet is usually a worn cartridge or seat washer",
         "Shut off water to the faucet, then replace the cartridge or washer matching the model.", 45),
    rule("H8", &["door_latch"], "door_alignment",
         "the latch bolt is missing the strike plate: hinge sag or plate misalignment",
         "Tighten hinge screws (use one long screw into the stud), then shift/file the strike plate to align.", 45),
    rule("H9", &["damp_wall"], "moisture_source",
         "damp/musty wall means an active moisture source feeding mold",
         "Find and fix the water source first (leak, condensation, grading), dry the cavity, then clean/replace affected material.", 55),
];

/// "expert: computer won't turn on, no lights" -> conclusion + citations.
pub fn expert_system(q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "expert").unwrap_or(q.trim());
    let low = norm(payload);
    // never medical diagnosis
    if [
        "pain",
        "fever",
        "headache",
        "doctor",
        "diagnosis",
        "diagnose",
        "symptom",
        "cough",
        "blood pressure",
        "dizzy",
        "rash",
        "infection",
    ]
    .iter()
    .any(|w| low.contains(w))
    {
        return None;
    }
    let mut facts: HashSet<&str> = HashSet::new();
    for (phrase, tag) in SYMPTOMS {
        if low.contains(phrase) {
            facts.insert(tag);
        }
    }
    if facts.is_empty() {
        return None;
    }
    // forward chaining to a fixpoint
    let mut fired: Vec<&ExpertRule> = Vec::new();
    loop {
        let mut progress = false;
        for r in EXPERT_RULES {
            if fired.iter().any(|f| f.id == r.id) {
                continue;
            }
            if r.premises.iter().all(|p| facts.contains(p)) {
                fired.push(r);
                facts.insert(r.conclusion_tag);
                progress = true;
            }
        }
        if !progress {
            break;
        }
    }
    if fired.is_empty() {
        return None;
    } // unknown problem: decline
    let primary = fired
        .iter()
        .max_by_key(|r| (r.priority, r.premises.len()))
        .unwrap();
    let citations = fired
        .iter()
        .map(|r| {
            format!(
                "[{}] {} -> {}",
                r.id,
                r.premises.join(" + "),
                r.conclusion_tag
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let confidence = if primary.id == "H1" { 1.0 } else { 0.85 };
    ans(
        format!(
            "conclusion: {}\nadvice: {}\nfired rules: {}",
            primary.conclusion, primary.advice, citations
        ),
        confidence,
        "expert-system",
    )
}

// ================= workflow IFTTT rules =================
#[derive(Clone, Debug, PartialEq)]
enum FactValue {
    Num(f64),
    Bool(bool),
    Str(String),
}
impl FactValue {
    fn parse(s: &str) -> FactValue {
        let t = s.trim().trim_matches(['"', '\'']);
        match t.to_lowercase().as_str() {
            "true" => FactValue::Bool(true),
            "false" => FactValue::Bool(false),
            _ => t
                .parse::<f64>()
                .map(FactValue::Num)
                .unwrap_or_else(|_| FactValue::Str(t.to_string())),
        }
    }
    fn show(&self) -> String {
        match self {
            FactValue::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{}", n)
                }
            }
            FactValue::Bool(b) => b.to_string(),
            FactValue::Str(s) => s.clone(),
        }
    }
    fn truthy(&self) -> bool {
        match self {
            FactValue::Num(n) => *n != 0.0,
            FactValue::Bool(b) => *b,
            FactValue::Str(s) => !s.is_empty() && s != "false" && s != "off" && s != "no",
        }
    }
}
fn fact_compare(lhs: &FactValue, op: &str, rhs: &FactValue) -> bool {
    match (lhs, rhs) {
        (FactValue::Num(a), FactValue::Num(b)) => match op {
            ">" => a > b,
            ">=" => a >= b,
            "<" => a < b,
            "<=" => a <= b,
            "=" | "==" => a == b,
            "!=" => a != b,
            _ => false,
        },
        _ => match op {
            "=" | "==" => lhs.show().eq_ignore_ascii_case(&rhs.show()),
            "!=" => !lhs.show().eq_ignore_ascii_case(&rhs.show()),
            _ => false,
        },
    }
}

/// "workflow: if temp > 30 then fan on; temp=35" -> actions fired.
/// Rules may set facts ("then fan=on"), chaining into later rules;
/// each rule fires at most once, so evaluation always terminates.
pub fn workflow_rules(q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "workflow").unwrap_or(q.trim());
    let mut facts: Vec<(String, FactValue)> = Vec::new();
    let mut rules: Vec<(String, String)> = Vec::new(); // (condition, action)
    let set_fact = |facts: &mut Vec<(String, FactValue)>, name: &str, val: FactValue| {
        if let Some(slot) = facts.iter_mut().find(|(n, _)| n == name) {
            slot.1 = val;
        } else {
            facts.push((name.to_string(), val));
        }
    };
    for seg in payload.split(';') {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        if let Some(rest) = strip_word(seg, "if") {
            let low = rest.to_lowercase();
            let at = low.find(" then ")?;
            rules.push((
                rest[..at].trim().to_string(),
                rest[at + 6..].trim().to_string(),
            ));
            if rules.len() > 32 {
                return None;
            }
        } else if let Some((name, val)) = seg.split_once('=') {
            let name = name.trim().to_lowercase();
            if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                return None;
            }
            set_fact(&mut facts, &name, FactValue::parse(val));
            if facts.len() > 64 {
                return None;
            }
        } else {
            return None;
        }
    }
    if rules.is_empty() {
        return None;
    }

    let eval_cond =
        |cond: &str, facts: &[(String, FactValue)], unknown: &mut Vec<String>| -> bool {
            // or of ands; each atom: fact [op value]
            cond.split(" or ").any(|group| {
                group.split(" and ").all(|atom| {
                    let atom = atom.trim();
                    let (name, op, val) = [">=", "<=", "==", "!=", ">", "<", "="]
                        .iter()
                        .filter_map(|op| atom.find(op).map(|i| (*op, i)))
                        .min_by_key(|(_, i)| *i)
                        .map(|(op, i)| {
                            (
                                atom[..i].trim().to_lowercase(),
                                op,
                                Some(FactValue::parse(&atom[i + op.len()..])),
                            )
                        })
                        .unwrap_or_else(|| (atom.to_lowercase(), "", None));
                    match facts.iter().find(|(n, _)| *n == name) {
                        Some((_, v)) => match (&val, op) {
                            (Some(rhs), op) => fact_compare(v, op, rhs),
                            (None, _) => v.truthy(),
                        },
                        None => {
                            if !unknown.contains(&name) {
                                unknown.push(name);
                            }
                            false
                        }
                    }
                })
            })
        };

    let mut fired: Vec<String> = Vec::new();
    let mut done = vec![false; rules.len()];
    let mut unknown: Vec<String> = Vec::new();
    for _round in 0..=rules.len() {
        let mut progress = false;
        for (i, (cond, action)) in rules.iter().enumerate() {
            if done[i] {
                continue;
            }
            if eval_cond(cond, &facts, &mut unknown) {
                done[i] = true;
                progress = true;
                // assignment action sets a fact for later rules
                if let Some((name, val)) = action.split_once('=') {
                    let name = name.trim().to_lowercase();
                    if !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_') {
                        let v = FactValue::parse(val);
                        fired.push(format!("set {}={}", name, v.show()));
                        set_fact(&mut facts, &name, v);
                        continue;
                    }
                }
                fired.push(action.clone());
            }
        }
        if !progress {
            break;
        }
    }
    let not_fired: Vec<String> = rules
        .iter()
        .enumerate()
        .filter(|(i, _)| !done[*i])
        .map(|(_, (c, a))| format!("if {} then {}", c, a))
        .collect();
    let mut text = format!(
        "fired: {}",
        if fired.is_empty() {
            "none".into()
        } else {
            fired.join(", ")
        }
    );
    if !not_fired.is_empty() {
        text.push_str(&format!("\nnot fired: {}", not_fired.join("; ")));
    }
    if !unknown.is_empty() {
        text.push_str(&format!("\nunknown facts: {}", unknown.join(", ")));
    }
    text.push_str(&format!(
        "\nfacts: {}",
        facts
            .iter()
            .map(|(n, v)| format!("{}={}", n, v.show()))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    ans(text, 1.0, "workflow-rules")
}

// ================= SQL template generation =================
#[derive(Clone, Debug, PartialEq)]
enum SqlTok {
    Word(String),
    Num(String),
    Str(String),
    Op(String),
    Comma,
    Star,
    LP,
    RP,
}
fn sql_lex(s: &str) -> Option<Vec<SqlTok>> {
    let cs: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if c.is_whitespace() || c == ';' {
            i += 1;
        } else if c == ',' {
            out.push(SqlTok::Comma);
            i += 1;
        } else if c == '*' {
            out.push(SqlTok::Star);
            i += 1;
        } else if c == '(' {
            out.push(SqlTok::LP);
            i += 1;
        } else if c == ')' {
            out.push(SqlTok::RP);
            i += 1;
        } else if c == '\'' || c == '"' {
            let st = i;
            i += 1;
            while i < cs.len() && cs[i] != c {
                i += 1;
            }
            if i >= cs.len() {
                return None;
            }
            out.push(SqlTok::Str(cs[st + 1..i].iter().collect()));
            i += 1;
        } else if c.is_ascii_digit()
            || (c == '-' && cs.get(i + 1).map_or(false, |n| n.is_ascii_digit()))
        {
            let st = i;
            i += 1;
            while i < cs.len() && (cs[i].is_ascii_digit() || cs[i] == '.') {
                i += 1;
            }
            out.push(SqlTok::Num(cs[st..i].iter().collect()));
        } else if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                i += 1;
            }
            out.push(SqlTok::Word(cs[st..i].iter().collect()));
        } else if "><=!".contains(c) {
            let two: String = cs[i..(i + 2).min(cs.len())].iter().collect();
            if ["<=", ">=", "<>", "!="].contains(&two.as_str()) {
                out.push(SqlTok::Op(two));
                i += 2;
            } else if c != '!' {
                out.push(SqlTok::Op(c.to_string()));
                i += 1;
            } else {
                return None;
            }
        } else {
            return None;
        }
        if out.len() > 256 {
            return None;
        }
    }
    Some(out)
}

/// "sql users(name,age,city): list name,age where age>30 order age desc
/// limit 5" -> SELECT ...; columns validated against the schema.
pub fn sql_template(q: &str) -> Option<MoreAnswer> {
    let payload = strip_word(q, "sql").unwrap_or(q.trim());
    let (schema_part, query_part) = payload.split_once(':')?;
    let schema_part = schema_part.trim();
    let lp = schema_part.find('(')?;
    let table = schema_part[..lp].trim();
    if table.is_empty() || !table.chars().all(|c| c.is_alphanumeric() || c == '_') {
        return None;
    }
    let cols_part = schema_part[lp + 1..].trim_end().strip_suffix(')')?;
    let schema: Vec<String> = cols_part
        .split(',')
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();
    if schema.is_empty()
        || schema.len() > 64
        || schema
            .iter()
            .any(|c| !c.chars().all(|ch| ch.is_alphanumeric() || ch == '_'))
    {
        return None;
    }
    // resolve a column name to its schema spelling, or decline
    let col = |name: &str| -> Option<String> {
        schema
            .iter()
            .find(|c| c.eq_ignore_ascii_case(name))
            .cloned()
    };
    let toks = sql_lex(query_part)?;
    let mut i = 0usize;
    let word = |toks: &Vec<SqlTok>, i: usize| -> Option<String> {
        match toks.get(i) {
            Some(SqlTok::Word(w)) => Some(w.to_lowercase()),
            _ => None,
        }
    };

    let verb = word(&toks, i)?;
    i += 1;
    let select: String;
    let mut group_col: Option<String> = None;
    match verb.as_str() {
        "list" | "select" | "show" | "get" => {
            let distinct = if word(&toks, i).as_deref() == Some("distinct") {
                i += 1;
                "DISTINCT "
            } else {
                ""
            };
            if toks.get(i) == Some(&SqlTok::Star) {
                i += 1;
                select = format!("{}*", distinct);
            } else {
                let mut cols = Vec::new();
                loop {
                    let w = word(&toks, i)?;
                    cols.push(col(&w)?);
                    i += 1;
                    if toks.get(i) == Some(&SqlTok::Comma) {
                        i += 1;
                    } else {
                        break;
                    }
                }
                select = format!("{}{}", distinct, cols.join(", "));
            }
        }
        "count" | "avg" | "sum" | "min" | "max" => {
            let func = verb.to_uppercase();
            if toks.get(i) == Some(&SqlTok::LP) {
                i += 1;
            }
            let arg = if toks.get(i) == Some(&SqlTok::Star) {
                if verb != "count" {
                    return None;
                }
                i += 1;
                "*".to_string()
            } else if let Some(w) = word(&toks, i) {
                if w == "by" && verb == "count" {
                    "*".to_string() // "count by city"
                } else {
                    i += 1;
                    col(&w)?
                }
            } else if verb == "count" {
                "*".to_string()
            } else {
                return None;
            };
            if toks.get(i) == Some(&SqlTok::RP) {
                i += 1;
            }
            select = format!("{}({})", func, arg);
        }
        _ => return None,
    }
    // optional "from <table>" (must match the declared schema table)
    if word(&toks, i).as_deref() == Some("from") {
        i += 1;
        if word(&toks, i)?.as_str() != table.to_lowercase() {
            return None;
        }
        i += 1;
    }
    let mut sql = format!("SELECT {} FROM {}", select, table);
    // WHERE
    if word(&toks, i).as_deref() == Some("where") {
        i += 1;
        let mut conds = Vec::new();
        loop {
            let c = col(&word(&toks, i)?)?;
            i += 1;
            let op = match toks.get(i) {
                Some(SqlTok::Op(o)) => o.clone(),
                _ => return None,
            };
            i += 1;
            let value = match toks.get(i) {
                Some(SqlTok::Num(n)) => n.clone(),
                Some(SqlTok::Str(s)) => format!("'{}'", s.replace('\'', "''")),
                Some(SqlTok::Word(w)) => match w.to_lowercase().as_str() {
                    "true" => "TRUE".into(),
                    "false" => "FALSE".into(),
                    "null" => "NULL".into(),
                    _ => format!("'{}'", w.replace('\'', "''")),
                },
                _ => return None,
            };
            i += 1;
            conds.push((c, op, value));
            match word(&toks, i).as_deref() {
                Some("and") => {
                    i += 1;
                    conds.push(("AND".into(), String::new(), String::new()));
                }
                Some("or") => {
                    i += 1;
                    conds.push(("OR".into(), String::new(), String::new()));
                }
                _ => break,
            }
            if conds.len() > 32 {
                return None;
            }
        }
        let rendered: Vec<String> = conds
            .iter()
            .map(|(c, op, v)| {
                if op.is_empty() {
                    c.clone()
                } else {
                    format!("{} {} {}", c, op, v)
                }
            })
            .collect();
        sql.push_str(&format!(" WHERE {}", rendered.join(" ")));
    }
    // GROUP BY (also the "count by city" shorthand)
    if word(&toks, i).as_deref() == Some("group") {
        i += 1;
        if word(&toks, i).as_deref() == Some("by") {
            i += 1;
        }
        group_col = Some(col(&word(&toks, i)?)?);
        i += 1;
    } else if word(&toks, i).as_deref() == Some("by") {
        i += 1;
        group_col = Some(col(&word(&toks, i)?)?);
        i += 1;
    }
    if let Some(g) = &group_col {
        // grouped aggregate: put the group column in the SELECT list
        if !select.to_lowercase().contains(&g.to_lowercase()) {
            sql = sql.replacen("SELECT ", &format!("SELECT {}, ", g), 1);
        }
        sql.push_str(&format!(" GROUP BY {}", g));
    }
    // ORDER BY
    if word(&toks, i).as_deref() == Some("order") {
        i += 1;
        if word(&toks, i).as_deref() == Some("by") {
            i += 1;
        }
        let c = col(&word(&toks, i)?)?;
        i += 1;
        let dir = match word(&toks, i).as_deref() {
            Some("desc") => {
                i += 1;
                " DESC"
            }
            Some("asc") => {
                i += 1;
                " ASC"
            }
            _ => "",
        };
        sql.push_str(&format!(" ORDER BY {}{}", c, dir));
    }
    // LIMIT
    if word(&toks, i).as_deref() == Some("limit") {
        i += 1;
        let n: u64 = match toks.get(i) {
            Some(SqlTok::Num(n)) => n.parse().ok()?,
            _ => return None,
        };
        if n == 0 || n > 10_000 {
            return None;
        }
        i += 1;
        sql.push_str(&format!(" LIMIT {}", n));
    }
    if i != toks.len() {
        return None;
    } // trailing junk: decline
    ans(format!("{};", sql), 1.0, "sql-template")
}

// ================= music theory =================
// Notes are spelled, not just pitch-classed: each interval carries a
// letter-step so Cmaj7 = C E G B and D dorian = D E F G A B C exactly.
const LETTERS: [char; 7] = ['C', 'D', 'E', 'F', 'G', 'A', 'B'];
const LETTER_PC: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
/// Parse "F#", "Bb", "C4" -> (letter index, pitch class, octave).
fn parse_note(s: &str) -> Option<(usize, i32, Option<i32>)> {
    let mut cs = s.chars();
    let letter = cs.next()?.to_ascii_uppercase();
    let li = LETTERS.iter().position(|&l| l == letter)?;
    let mut acc = 0i32;
    let mut rest: String = cs.collect();
    loop {
        if let Some(r) = rest.strip_prefix('#') {
            acc += 1;
            rest = r.to_string();
        } else if let Some(r) = rest.strip_prefix('b') {
            acc -= 1;
            rest = r.to_string();
        } else {
            break;
        }
        if acc.abs() > 2 {
            return None;
        }
    }
    let octave = if rest.is_empty() {
        None
    } else {
        Some(rest.parse::<i32>().ok().filter(|o| (-1..=9).contains(o))?)
    };
    Some((li, (LETTER_PC[li] + acc).rem_euclid(12), octave))
}
fn spell(root_li: usize, root_pc: i32, semis: i32, letter_steps: usize) -> Option<String> {
    let li = (root_li + letter_steps) % 7;
    let target = (root_pc + semis).rem_euclid(12);
    let mut diff = (target - LETTER_PC[li]).rem_euclid(12);
    if diff > 6 {
        diff -= 12;
    }
    let acc = match diff {
        -2 => "bb",
        -1 => "b",
        0 => "",
        1 => "#",
        2 => "##",
        _ => return None,
    };
    Some(format!("{}{}", LETTERS[li], acc))
}
static CHORDS: &[(&str, &[(i32, usize)])] = &[
    ("", &[(0, 0), (4, 2), (7, 4)]),
    ("maj", &[(0, 0), (4, 2), (7, 4)]),
    ("m", &[(0, 0), (3, 2), (7, 4)]),
    ("min", &[(0, 0), (3, 2), (7, 4)]),
    ("7", &[(0, 0), (4, 2), (7, 4), (10, 6)]),
    ("maj7", &[(0, 0), (4, 2), (7, 4), (11, 6)]),
    ("m7", &[(0, 0), (3, 2), (7, 4), (10, 6)]),
    ("mmaj7", &[(0, 0), (3, 2), (7, 4), (11, 6)]),
    ("m7b5", &[(0, 0), (3, 2), (6, 4), (10, 6)]),
    ("dim", &[(0, 0), (3, 2), (6, 4)]),
    ("dim7", &[(0, 0), (3, 2), (6, 4), (9, 6)]),
    ("aug", &[(0, 0), (4, 2), (8, 4)]),
    ("sus2", &[(0, 0), (2, 1), (7, 4)]),
    ("sus4", &[(0, 0), (5, 3), (7, 4)]),
    ("sus", &[(0, 0), (5, 3), (7, 4)]),
    ("6", &[(0, 0), (4, 2), (7, 4), (9, 5)]),
    ("m6", &[(0, 0), (3, 2), (7, 4), (9, 5)]),
    ("add9", &[(0, 0), (4, 2), (7, 4), (14, 8)]),
    ("9", &[(0, 0), (4, 2), (7, 4), (10, 6), (14, 8)]),
    ("maj9", &[(0, 0), (4, 2), (7, 4), (11, 6), (14, 8)]),
    ("m9", &[(0, 0), (3, 2), (7, 4), (10, 6), (14, 8)]),
    ("5", &[(0, 0), (7, 4)]),
];
static SCALES: &[(&str, &[(i32, usize)])] = &[
    (
        "major",
        &[(0, 0), (2, 1), (4, 2), (5, 3), (7, 4), (9, 5), (11, 6)],
    ),
    (
        "ionian",
        &[(0, 0), (2, 1), (4, 2), (5, 3), (7, 4), (9, 5), (11, 6)],
    ),
    (
        "natural minor",
        &[(0, 0), (2, 1), (3, 2), (5, 3), (7, 4), (8, 5), (10, 6)],
    ),
    (
        "minor",
        &[(0, 0), (2, 1), (3, 2), (5, 3), (7, 4), (8, 5), (10, 6)],
    ),
    (
        "aeolian",
        &[(0, 0), (2, 1), (3, 2), (5, 3), (7, 4), (8, 5), (10, 6)],
    ),
    (
        "dorian",
        &[(0, 0), (2, 1), (3, 2), (5, 3), (7, 4), (9, 5), (10, 6)],
    ),
    (
        "phrygian",
        &[(0, 0), (1, 1), (3, 2), (5, 3), (7, 4), (8, 5), (10, 6)],
    ),
    (
        "lydian",
        &[(0, 0), (2, 1), (4, 2), (6, 3), (7, 4), (9, 5), (11, 6)],
    ),
    (
        "mixolydian",
        &[(0, 0), (2, 1), (4, 2), (5, 3), (7, 4), (9, 5), (10, 6)],
    ),
    (
        "locrian",
        &[(0, 0), (1, 1), (3, 2), (5, 3), (6, 4), (8, 5), (10, 6)],
    ),
    (
        "harmonic minor",
        &[(0, 0), (2, 1), (3, 2), (5, 3), (7, 4), (8, 5), (11, 6)],
    ),
    (
        "melodic minor",
        &[(0, 0), (2, 1), (3, 2), (5, 3), (7, 4), (9, 5), (11, 6)],
    ),
    (
        "major pentatonic",
        &[(0, 0), (2, 1), (4, 2), (7, 4), (9, 5)],
    ),
    (
        "minor pentatonic",
        &[(0, 0), (3, 2), (5, 3), (7, 4), (10, 6)],
    ),
    ("blues", &[(0, 0), (3, 2), (5, 3), (6, 4), (7, 4), (10, 6)]),
    (
        "whole tone",
        &[(0, 0), (2, 1), (4, 2), (6, 3), (8, 4), (10, 5)],
    ),
    (
        "chromatic",
        &[
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 1),
            (4, 2),
            (5, 3),
            (6, 3),
            (7, 4),
            (8, 4),
            (9, 5),
            (10, 5),
            (11, 6),
        ],
    ),
];
fn split_root(s: &str) -> Option<(usize, i32, String, &str)> {
    // root = letter + accidentals; remainder is quality/mode text
    let mut end = 1;
    let bytes = s.as_bytes();
    while end < s.len() && (bytes[end] == b'#' || bytes[end] == b'b') {
        end += 1;
    }
    let (li, pc, _) = parse_note(&s[..end])?;
    let root_name = spell(li, pc, 0, 0)?;
    Some((li, pc, root_name, s[end..].trim()))
}

/// "chord Cmaj7" / "scale D dorian" / "interval C to G" /
/// "transpose C E G up 2" — exact notes and intervals.
pub fn music_theory(q: &str) -> Option<MoreAnswer> {
    let t = q.trim();
    if let Some(rest) = strip_word(t, "chord") {
        let token = rest.split_whitespace().next()?;
        let (li, pc, root, quality) = split_root(token)?;
        let (_, intervals) = CHORDS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(quality))?;
        let notes: Option<Vec<String>> = intervals
            .iter()
            .map(|(semi, steps)| spell(li, pc, *semi, *steps))
            .collect();
        let semis: Vec<String> = intervals.iter().map(|(s, _)| s.to_string()).collect();
        return ans(
            format!(
                "{}{}: {} (semitones from root: {})",
                root,
                quality,
                notes?.join(" "),
                semis.join(" ")
            ),
            1.0,
            "music-theory",
        );
    }
    if let Some(rest) = strip_word(t, "scale") {
        let mut parts = rest.splitn(2, char::is_whitespace);
        let root_tok = parts.next()?;
        let mode = norm(parts.next()?);
        let (li, pc, root, extra) = split_root(root_tok)?;
        if !extra.is_empty() {
            return None;
        }
        let (_, intervals) = SCALES.iter().find(|(name, _)| *name == mode)?;
        let notes: Option<Vec<String>> = intervals
            .iter()
            .map(|(semi, steps)| spell(li, pc, *semi, *steps))
            .collect();
        return ans(
            format!("{} {}: {}", root, mode, notes?.join(" ")),
            1.0,
            "music-theory",
        );
    }
    if let Some(rest) = strip_word(t, "interval") {
        let (a, b) = rest
            .split_once(" to ")
            .or_else(|| rest.split_once(" -> "))?;
        let (la, pa, oa) = parse_note(a.trim())?;
        let (lb, pb, ob) = parse_note(b.trim())?;
        let (semis, number, direction) = match (oa, ob) {
            (Some(x), Some(y)) => {
                let midi_a = (x + 1) * 12 + pa;
                let midi_b = (y + 1) * 12 + pb;
                let letter_a = x * 7 + la as i32;
                let letter_b = y * 7 + lb as i32;
                (
                    (midi_b - midi_a).abs(),
                    (letter_b - letter_a).abs() + 1,
                    if midi_b < midi_a { " descending" } else { "" },
                )
            }
            _ => (
                (pb - pa).rem_euclid(12),
                ((lb as i32 - la as i32).rem_euclid(7)) + 1,
                "",
            ),
        };
        // quality from the simple (within-octave) number
        let octaves = (number - 1) / 7;
        let simple = (number - 1) % 7 + 1;
        let simple_semis = semis - 12 * octaves;
        let (base, perfect) = match simple {
            1 => (0, true),
            2 => (2, false),
            3 => (4, false),
            4 => (5, true),
            5 => (7, true),
            6 => (9, false),
            7 => (11, false),
            _ => return None,
        };
        let quality = match (perfect, simple_semis - base) {
            (true, 0) => "perfect",
            (true, 1) => "augmented",
            (true, -1) => "diminished",
            (false, 0) => "major",
            (false, -1) => "minor",
            (false, -2) => "diminished",
            (false, 1) => "augmented",
            _ => return None,
        };
        let number_name = match number {
            1 => "unison",
            2 => "second",
            3 => "third",
            4 => "fourth",
            5 => "fifth",
            6 => "sixth",
            7 => "seventh",
            8 => "octave",
            9 => "ninth",
            10 => "tenth",
            11 => "eleventh",
            12 => "twelfth",
            13 => "thirteenth",
            14 => "fourteenth",
            15 => "double octave",
            _ => return None,
        };
        return ans(
            format!(
                "{} to {}: {} {}{} ({} semitones)",
                a.trim(),
                b.trim(),
                quality,
                number_name,
                direction,
                semis
            ),
            1.0,
            "music-theory",
        );
    }
    if let Some(rest) = strip_word(t, "transpose") {
        let toks: Vec<&str> = rest.split_whitespace().collect();
        let kw = toks
            .iter()
            .position(|w| ["up", "down", "by"].contains(&w.to_lowercase().as_str()))?;
        if kw == 0 || kw + 1 >= toks.len() || kw > 32 {
            return None;
        }
        let amount: i32 = toks[kw + 1].parse().ok()?;
        if amount.abs() > 24 {
            return None;
        }
        let shift = if toks[kw].eq_ignore_ascii_case("down") {
            -amount.abs()
        } else {
            amount
        };
        let use_flats = toks[..kw].iter().any(|n| n.contains('b') && n.len() > 1);
        const SHARP: [&str; 12] = [
            "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
        ];
        const FLAT: [&str; 12] = [
            "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
        ];
        let mut out = Vec::new();
        for n in &toks[..kw] {
            let (_, pc, octave) = parse_note(n)?;
            match octave {
                Some(o) => {
                    let midi = (o + 1) * 12 + pc + shift;
                    if !(0..=127).contains(&midi) {
                        return None;
                    }
                    let name = if use_flats {
                        FLAT[(midi % 12) as usize]
                    } else {
                        SHARP[(midi % 12) as usize]
                    };
                    out.push(format!("{}{}", name, midi / 12 - 1));
                }
                None => {
                    let npc = (pc + shift).rem_euclid(12) as usize;
                    out.push(if use_flats { FLAT[npc] } else { SHARP[npc] }.to_string());
                }
            }
        }
        return ans(
            format!(
                "transposed {} {} semitone(s): {}",
                if shift < 0 { "down" } else { "up" },
                shift.abs(),
                out.join(" ")
            ),
            1.0,
            "music-theory",
        );
    }
    None
}

// ================= chemistry =================
// (symbol, name, standard atomic weight)
static ELEMENTS: &[(&str, &str, f64)] = &[
    ("H", "hydrogen", 1.008),
    ("He", "helium", 4.003),
    ("Li", "lithium", 6.94),
    ("Be", "beryllium", 9.012),
    ("B", "boron", 10.81),
    ("C", "carbon", 12.011),
    ("N", "nitrogen", 14.007),
    ("O", "oxygen", 15.999),
    ("F", "fluorine", 18.998),
    ("Ne", "neon", 20.180),
    ("Na", "sodium", 22.990),
    ("Mg", "magnesium", 24.305),
    ("Al", "aluminium", 26.982),
    ("Si", "silicon", 28.085),
    ("P", "phosphorus", 30.974),
    ("S", "sulfur", 32.06),
    ("Cl", "chlorine", 35.45),
    ("Ar", "argon", 39.948),
    ("K", "potassium", 39.098),
    ("Ca", "calcium", 40.078),
    ("Cr", "chromium", 51.996),
    ("Mn", "manganese", 54.938),
    ("Fe", "iron", 55.845),
    ("Co", "cobalt", 58.933),
    ("Ni", "nickel", 58.693),
    ("Cu", "copper", 63.546),
    ("Zn", "zinc", 65.38),
    ("Br", "bromine", 79.904),
    ("Ag", "silver", 107.868),
    ("I", "iodine", 126.904),
    ("Ba", "barium", 137.327),
    ("Au", "gold", 196.967),
    ("Hg", "mercury", 200.592),
    ("Pb", "lead", 207.2),
];
fn element_mass(sym: &str) -> Option<f64> {
    ELEMENTS
        .iter()
        .find(|(s, _, _)| *s == sym)
        .map(|(_, _, m)| *m)
}
struct FormulaParser {
    cs: Vec<char>,
    i: usize,
}
impl FormulaParser {
    fn peek(&self) -> Option<char> {
        self.cs.get(self.i).copied()
    }
    fn count(&mut self) -> Option<i64> {
        let st = self.i;
        while self.peek().map_or(false, |c| c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.i == st {
            return Some(1);
        }
        let n: i64 = self.cs[st..self.i]
            .iter()
            .collect::<String>()
            .parse()
            .ok()?;
        if n == 0 || n > 1000 {
            return None;
        }
        Some(n)
    }
    /// Parse a sequence until ')' / '.' / end. Returns ordered counts.
    fn seq(&mut self, depth: usize) -> Option<Vec<(String, i64)>> {
        if depth > 4 {
            return None;
        }
        let mut out: Vec<(String, i64)> = Vec::new();
        let add = |out: &mut Vec<(String, i64)>, sym: String, n: i64| {
            if let Some(slot) = out.iter_mut().find(|(s, _)| *s == sym) {
                slot.1 += n;
            } else {
                out.push((sym, n));
            }
        };
        loop {
            match self.peek() {
                None | Some(')') | Some('.') => break,
                Some('(') => {
                    self.i += 1;
                    let inner = self.seq(depth + 1)?;
                    if self.peek() != Some(')') {
                        return None;
                    }
                    self.i += 1;
                    let mult = self.count()?;
                    for (sym, n) in inner {
                        add(&mut out, sym, n.checked_mul(mult)?);
                    }
                }
                Some(c) if c.is_ascii_uppercase() => {
                    self.i += 1;
                    let mut sym = c.to_string();
                    if self.peek().map_or(false, |n| n.is_ascii_lowercase()) {
                        sym.push(self.cs[self.i]);
                        self.i += 1;
                    }
                    element_mass(&sym)?; // unknown element: decline
                    let n = self.count()?;
                    add(&mut out, sym, n);
                }
                _ => return None,
            }
            if out.iter().map(|(_, n)| *n).sum::<i64>() > 10_000 {
                return None;
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }
}
fn parse_formula(s: &str) -> Option<Vec<(String, i64)>> {
    let s = s.trim();
    if s.is_empty() || s.chars().count() > 64 {
        return None;
    }
    let mut p = FormulaParser {
        cs: s.chars().collect(),
        i: 0,
    };
    let mut out = p.seq(0)?;
    while p.peek() == Some('.') {
        // hydrate: CuSO4.5H2O
        p.i += 1;
        let mult = p.count()?;
        for (sym, n) in p.seq(0)? {
            let n = n.checked_mul(mult)?;
            if let Some(slot) = out.iter_mut().find(|(x, _)| *x == sym) {
                slot.1 += n;
            } else {
                out.push((sym, n));
            }
        }
    }
    if p.i != p.cs.len() {
        return None;
    }
    Some(out)
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Frac {
    n: i128,
    d: i128,
}
fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    if a == 0 {
        1
    } else {
        a
    }
}
impl Frac {
    fn new(n: i128, d: i128) -> Frac {
        if n == 0 {
            return Frac { n: 0, d: 1 };
        }
        let g = gcd_i128(n, d);
        let (n, d) = (n / g, d / g);
        if d < 0 {
            Frac { n: -n, d: -d }
        } else {
            Frac { n, d }
        }
    }
    fn from(v: i64) -> Frac {
        Frac { n: v as i128, d: 1 }
    }
    fn sub(self, o: Frac) -> Frac {
        Frac::new(self.n * o.d - o.n * self.d, self.d * o.d)
    }
    fn mul(self, o: Frac) -> Frac {
        Frac::new(self.n * o.n, self.d * o.d)
    }
    fn div(self, o: Frac) -> Frac {
        Frac::new(self.n * o.d, self.d * o.n)
    }
    fn is_zero(self) -> bool {
        self.n == 0
    }
}

/// Balance by exact rational RREF: the coefficient vector is the
/// (unique) integer nullspace vector of the element x species matrix.
fn balance_equation(lhs: &[String], rhs: &[String]) -> Option<Vec<i64>> {
    let species: Vec<&String> = lhs.iter().chain(rhs.iter()).collect();
    if species.len() < 2 || species.len() > 12 {
        return None;
    }
    let mut elements: Vec<String> = Vec::new();
    let mut counts: Vec<Vec<(String, i64)>> = Vec::new();
    for sp in &species {
        // ignore any leading coefficient the user wrote; we recompute it
        let formula = sp.trim_start_matches(|c: char| c.is_ascii_digit());
        let parsed = parse_formula(formula)?;
        for (sym, _) in &parsed {
            if !elements.contains(sym) {
                elements.push(sym.clone());
            }
        }
        counts.push(parsed);
    }
    if elements.len() > 16 {
        return None;
    }
    let (rows, cols) = (elements.len(), species.len());
    let mut a: Vec<Vec<Frac>> = (0..rows)
        .map(|r| {
            (0..cols)
                .map(|c| {
                    let n = counts[c]
                        .iter()
                        .find(|(s, _)| *s == elements[r])
                        .map(|(_, n)| *n)
                        .unwrap_or(0);
                    Frac::from(if c < lhs.len() { n } else { -n })
                })
                .collect()
        })
        .collect();
    // reduced row echelon form over the rationals
    let mut pivot_cols: Vec<usize> = Vec::new();
    let mut r = 0usize;
    for c in 0..cols {
        if r >= rows {
            break;
        }
        let Some(piv) = (r..rows).find(|&row| !a[row][c].is_zero()) else {
            continue;
        };
        a.swap(r, piv);
        let pv = a[r][c];
        for j in 0..cols {
            a[r][j] = a[r][j].div(pv);
        }
        for row in 0..rows {
            if row != r && !a[row][c].is_zero() {
                let factor = a[row][c];
                for j in 0..cols {
                    let sub = factor.mul(a[r][j]);
                    a[row][j] = a[row][j].sub(sub);
                }
            }
        }
        pivot_cols.push(c);
        r += 1;
    }
    let free: Vec<usize> = (0..cols).filter(|c| !pivot_cols.contains(c)).collect();
    if free.len() != 1 {
        return None;
    } // unbalanceable or underdetermined
    let f = free[0];
    let mut x = vec![Frac::from(0); cols];
    x[f] = Frac::from(1);
    for (row, &pc) in pivot_cols.iter().enumerate() {
        x[pc] = Frac::from(0).sub(a[row][f]);
    }
    // scale to smallest integers
    let lcm = x
        .iter()
        .fold(1i128, |acc, v| acc / gcd_i128(acc, v.d) * v.d);
    let mut coeffs: Vec<i128> = x.iter().map(|v| v.n * (lcm / v.d)).collect();
    if coeffs.iter().all(|c| *c < 0) {
        coeffs.iter_mut().for_each(|c| *c = -*c);
    }
    if coeffs.iter().any(|c| *c <= 0) {
        return None;
    } // species would vanish
    let g = coeffs.iter().fold(0i128, |acc, c| gcd_i128(acc, *c));
    let coeffs: Vec<i64> = coeffs.iter().map(|c| (c / g) as i64).collect();
    // verify atom balance exactly before answering
    for el in &elements {
        let total: i64 = counts
            .iter()
            .enumerate()
            .map(|(c, parsed)| {
                let n = parsed
                    .iter()
                    .find(|(s, _)| s == el)
                    .map(|(_, n)| *n)
                    .unwrap_or(0);
                coeffs[c] * if c < lhs.len() { n } else { -n }
            })
            .sum();
        if total != 0 {
            return None;
        }
    }
    Some(coeffs)
}

/// "molar mass H2O" / "balance: H2 + O2 -> H2O".
pub fn chemistry(q: &str) -> Option<MoreAnswer> {
    let t = q.trim();
    if let Some(rest) = strip_word(t, "balance") {
        let (lhs_s, rhs_s) = rest
            .split_once("->")
            .or_else(|| rest.split_once("=>"))
            .or_else(|| rest.split_once('='))?;
        let side = |s: &str| -> Vec<String> {
            s.split('+')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        };
        let (lhs, rhs) = (side(lhs_s), side(rhs_s));
        if lhs.is_empty() || rhs.is_empty() {
            return None;
        }
        let coeffs = balance_equation(&lhs, &rhs)?;
        let render = |species: &[String], cs: &[i64]| -> String {
            species
                .iter()
                .zip(cs)
                .map(|(sp, c)| {
                    let formula = sp.trim_start_matches(|ch: char| ch.is_ascii_digit());
                    if *c == 1 {
                        formula.to_string()
                    } else {
                        format!("{} {}", c, formula)
                    }
                })
                .collect::<Vec<_>>()
                .join(" + ")
        };
        return ans(
            format!(
                "{} -> {}",
                render(&lhs, &coeffs[..lhs.len()]),
                render(&rhs, &coeffs[lhs.len()..])
            ),
            1.0,
            "chemistry",
        );
    }
    let formula = if t.to_lowercase().starts_with("molar mass") {
        t["molar mass".len()..].trim_start_matches([':', ' '])
    } else if let Some(rest) = strip_word(t, "molar") {
        strip_word(rest, "mass").unwrap_or(rest)
    } else {
        return None;
    };
    let formula = formula.split_whitespace().next()?;
    let counts = parse_formula(formula)?;
    let mut total = 0.0;
    let mut parts = Vec::new();
    for (sym, n) in &counts {
        let mass = element_mass(sym)?;
        total += mass * *n as f64;
        parts.push(format!(
            "{} {} x {:.3} = {:.3}",
            sym,
            n,
            mass,
            mass * *n as f64
        ));
    }
    ans(
        format!("{}: {:.2} g/mol ({})", formula, total, parts.join("; ")),
        1.0,
        "chemistry",
    )
}

// ================= engine =================
pub struct SymbolicEngine {
    script: Option<&'static FsmScript>,
    state: &'static str,
    turns: u32,
}
impl Default for SymbolicEngine {
    fn default() -> Self {
        Self::new()
    }
}
impl Clone for SymbolicEngine {
    fn clone(&self) -> Self {
        SymbolicEngine {
            script: self.script,
            state: self.state,
            turns: self.turns,
        }
    }
}
impl std::fmt::Debug for SymbolicEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SymbolicEngine")
            .field("script", &self.script.map(|s| s.name))
            .field("state", &self.state)
            .field("turns", &self.turns)
            .finish()
    }
}
impl SymbolicEngine {
    pub fn new() -> Self {
        SymbolicEngine {
            script: None,
            state: "start",
            turns: 0,
        }
    }
    pub fn resident_bytes(&self) -> usize {
        // code/tables estimate for builtins + honest static-table bytes
        let mut bytes = 4096 + std::mem::size_of::<Self>();
        bytes += MECHANISMS.iter().map(|m| m.len() + 16).sum::<usize>();
        for script in [&SUPPORT, &ONBOARDING] {
            bytes += script.name.len() + script.greeting.len();
            for st in script.states {
                bytes += st.name.len() + st.fallback.len() + 32;
                for t in st.trans {
                    bytes += t.next.len()
                        + t.reply.len()
                        + 32
                        + t.keys.iter().map(|k| k.len() + 16).sum::<usize>();
                }
            }
        }
        bytes += SYMPTOMS
            .iter()
            .map(|(p, t)| p.len() + t.len() + 32)
            .sum::<usize>();
        bytes += EXPERT_RULES
            .iter()
            .map(|r| {
                r.id.len()
                    + r.conclusion_tag.len()
                    + r.conclusion.len()
                    + r.advice.len()
                    + r.premises.iter().map(|p| p.len() + 16).sum::<usize>()
                    + 48
            })
            .sum::<usize>();
        bytes += ELEMENTS
            .iter()
            .map(|(s, n, _)| s.len() + n.len() + 24)
            .sum::<usize>();
        bytes += CHORDS
            .iter()
            .map(|(n, iv)| n.len() + iv.len() * 8 + 16)
            .sum::<usize>();
        bytes += SCALES
            .iter()
            .map(|(n, iv)| n.len() + iv.len() * 8 + 16)
            .sum::<usize>();
        bytes
    }
    pub fn answer(&mut self, q: &str) -> Option<MoreAnswer> {
        if q.len() > MAX_QUERY || q.trim().is_empty() {
            return None;
        }
        let t = q.trim();
        if has_word(t, "fsm") {
            return fsm_dialogue(self, t);
        }
        if has_word(t, "regex") {
            return regex_synthesis(t);
        }
        if has_word(t, "program") {
            return program_synthesis(t);
        }
        if has_word(t, "walksat") {
            return walksat_solve(t);
        }
        if has_word(t, "sat") || has_word(t, "smt") {
            return sat_smt(t);
        }
        if has_word(t, "tictactoe") || has_word(t, "tic-tac-toe") || has_word(t, "tic") {
            return minimax_tictactoe(t);
        }
        if has_word(t, "expert") {
            return expert_system(t);
        }
        if has_word(t, "workflow") {
            return workflow_rules(t);
        }
        if has_word(t, "sql") {
            return sql_template(t);
        }
        if has_word(t, "chord")
            || has_word(t, "scale")
            || has_word(t, "interval")
            || has_word(t, "transpose")
        {
            return music_theory(t);
        }
        if has_word(t, "balance") || t.to_lowercase().starts_with("molar mass") {
            return chemistry(t);
        }
        // Bare follow-up inside an active FSM session. Payload
        // shapes ("anomalies: 1,1,50") belong to other mechanisms
        // and must never be swallowed as dialogue replies.
        if self.script.is_some() && !t.contains(':') {
            return fsm_dialogue(self, t);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsm_support_session() {
        let mut e = SymbolicEngine::new();
        let a = e.answer("fsm support: my order is late").unwrap();
        assert_eq!(a.mechanism, "fsm-dialogue");
        assert!(a.text.contains("[state: support/order_late]"), "{}", a.text);
        assert_eq!(a.confidence, 1.0);
        // fallback reprompt holds the state at lower confidence
        let a = e.answer("banana").unwrap();
        assert!(a.text.contains("[state: support/order_late]"), "{}", a.text);
        assert!(a.confidence < 1.0);
        let a = e.answer("order 12345").unwrap();
        assert!(
            a.text.contains("[state: support/order_lookup]"),
            "{}",
            a.text
        );
        let a = e.answer("yes").unwrap();
        assert!(a.text.contains("[state: support/done]"), "{}", a.text);
        // session closed: bare follow-up now declines
        assert!(e.answer("yes").is_none());
    }

    #[test]
    fn fsm_onboarding_and_reset() {
        let mut e = SymbolicEngine::new();
        let a = e.answer("fsm onboarding").unwrap();
        assert!(a.text.contains("[state: onboarding/start]"), "{}", a.text);
        assert!(e
            .answer("my name is Sam")
            .unwrap()
            .text
            .contains("ask_goal"));
        assert!(e
            .answer("build things")
            .unwrap()
            .text
            .contains("ask_experience"));
        let a = e.answer("fsm status").unwrap();
        assert!(a.text.contains("onboarding/ask_experience"), "{}", a.text);
        let a = e.answer("fsm reset").unwrap();
        assert!(a.text.contains("reset"), "{}", a.text);
        assert!(e.answer("beginner").is_none());
        // full run to done
        e.answer("fsm onboarding: my name is Sam").unwrap();
        e.answer("learn").unwrap();
        e.answer("beginner").unwrap();
        let a = e.answer("no").unwrap();
        assert!(a.text.contains("[state: onboarding/done]"), "{}", a.text);
    }

    #[test]
    fn regex_synthesis_verified() {
        let a = regex_synthesis("regex from: abc123, def456 not: abc, 123").unwrap();
        assert_eq!(a.mechanism, "regex-synthesis");
        assert!(a.text.contains("^[a-z]{3}[0-9]{3}$"), "{}", a.text);
        assert_eq!(a.confidence, 1.0);
        // variable-length runs generalize with a range quantifier
        let a = regex_synthesis("regex from: ab1, abc12 not: ab, 12").unwrap();
        assert!(a.text.contains("[a-z]{2,3}[0-9]{1,2}"), "{}", a.text);
        // negatives that fit the class pattern force the exact literal
        let a = regex_synthesis("regex from: abc123 not: abc124").unwrap();
        assert!(a.text.contains("^abc123$"), "{}", a.text);
        // ...and the exact alternation for several positives
        let a = regex_synthesis("regex from: abc123, xyz999 not: def456").unwrap();
        assert!(a.text.contains("(abc123|xyz999)"), "{}", a.text);
        // contradictory examples decline
        assert!(regex_synthesis("regex from: abc not: abc").is_none());
        assert!(regex_synthesis("regex from:").is_none());
    }

    #[test]
    fn regex_matcher_subset() {
        assert!(regex_full_match("^[a-z]+[0-9]*$", "abc123"));
        assert!(!regex_full_match("^[a-z]+[0-9]*$", "123abc"));
        assert!(regex_full_match("(ab|cd)+", "abcdab"));
        assert!(regex_full_match("\\d{2,3}", "42"));
        assert!(!regex_full_match("\\d{2,3}", "4"));
        assert!(regex_full_match("[^0-9]+", "abc"));
        assert!(!regex_full_match("[^0-9]+", "ab1"));
    }

    #[test]
    fn program_synthesis_smallest_exact() {
        let a = program_synthesis("program: 1->3, 2->5, 3->7").unwrap();
        assert_eq!(a.mechanism, "program-synthesis");
        assert!(a.text.contains("f(x) = 2*x+1"), "{}", a.text);
        let a = program_synthesis("program: 1->2, 2->5, 3->10, 4->17").unwrap();
        assert!(a.text.contains("x*x+1"), "{}", a.text);
        let a = program_synthesis("program: 0->5, 1->5, 2->5").unwrap();
        assert!(a.text.contains("f(x) = 5"), "{}", a.text);
        // contradictory + oversized decline
        assert!(program_synthesis("program: 1->2, 1->3").is_none());
        let many = (0..13)
            .map(|i| format!("{}->{}", i, i))
            .collect::<Vec<_>>()
            .join(", ");
        assert!(program_synthesis(&format!("program: {}", many)).is_none());
    }

    #[test]
    fn sat_dpll() {
        let a = sat_solve("sat: (a or b) and (not a)").unwrap();
        assert!(
            a.text.contains("a=false") && a.text.contains("b=true"),
            "{}",
            a.text
        );
        let a = sat_solve("sat: (a or b) and (not a) and (not b)").unwrap();
        assert_eq!(a.text, "unsat");
        let a = sat_solve("sat: (x and y) or (not x and z)").unwrap();
        assert!(a.text.starts_with("sat:"), "{}", a.text);
        assert!(sat_solve("sat: (a or").is_none());
        assert!(sat_solve("sat: a and b or").is_none());
    }

    #[test]
    fn walksat_finds_and_verifies_models_without_unsat_claims() {
        let a = walksat_solve(
            "walksat: (a or b) and (not a); steps=100; restarts=4; noise=0.35; seed=7",
        )
        .unwrap();
        assert_eq!(a.mechanism, "walksat-local-search");
        assert!(
            a.text.contains("a=false") && a.text.contains("b=true"),
            "{}",
            a.text
        );
        assert!(a.text.contains("WalkSAT-style"), "{}", a.text);

        // A heuristic search must not turn a budget miss into a proof of UNSAT.
        assert!(walksat_solve("walksat: a and (not a); steps=1; restarts=1; seed=7").is_none());
        assert!(walksat_solve("walksat: a; steps=0").is_none());
        assert!(walksat_solve("walksat: a; noise=2").is_none());
        assert!(walksat_solve("walksat: a; seed=1; seed=2").is_none());
    }

    #[test]
    fn smt_difference_logic() {
        let a = smt_solve("smt: x - y <= 3, y - x <= -5").unwrap();
        assert!(a.text.starts_with("unsat"), "{}", a.text);
        let a = smt_solve("smt: x - y <= 3, y <= 2, x >= 4").unwrap();
        assert!(a.text.starts_with("sat:"), "{}", a.text);
        // verify the reported model satisfies every constraint
        let get = |name: &str| -> i64 {
            a.text
                .split(", ")
                .find_map(|kv| {
                    kv.trim_start_matches("sat: ")
                        .split_once('=')
                        .filter(|(k, _)| *k == name)
                        .and_then(|(_, v)| v.parse().ok())
                })
                .unwrap()
        };
        let (x, y) = (get("x"), get("y"));
        assert!(x - y <= 3 && y <= 2 && x >= 4, "x={} y={}", x, y);
        // non-difference constraints decline
        assert!(smt_solve("smt: 2*x <= 4").is_none());
        assert!(smt_solve("smt: x + y <= 4").is_none());
    }

    #[test]
    fn tictactoe_minimax() {
        let a = minimax_tictactoe("tictactoe: XX.O.....").unwrap();
        assert!(a.text.contains("position 3"), "{}", a.text);
        assert!(a.text.contains("X wins"), "{}", a.text);
        // O must block X's threat
        let a = minimax_tictactoe("tictactoe: XX..O....").unwrap();
        assert!(
            a.text.contains("position 3") && a.text.contains("for O"),
            "{}",
            a.text
        );
        // empty board: optimal play draws
        let a = minimax_tictactoe("tictactoe: .........").unwrap();
        assert!(a.text.contains("draw"), "{}", a.text);
        // terminal evaluation
        let a = minimax_tictactoe("tictactoe: XXXOO....").unwrap();
        assert_eq!(a.text, "terminal: X wins");
        let a = minimax_tictactoe("tictactoe: XOXXOOOXX").unwrap();
        assert_eq!(a.text, "terminal: draw");
        // unreachable / malformed decline
        assert!(minimax_tictactoe("tictactoe: XXX......").is_none());
        assert!(minimax_tictactoe("tictactoe: XX").is_none());
    }

    #[test]
    fn expert_system_cited() {
        let a = expert_system("expert: computer won't turn on, no lights").unwrap();
        assert_eq!(a.mechanism, "expert-system");
        assert!(a.text.contains("[R1]"), "{}", a.text);
        assert!(a.text.contains("power-supply"), "{}", a.text);
        // chained rule: power_fault + outlet_dead -> circuit conclusion
        let a = expert_system("expert: computer won't turn on, no lights, outlet dead").unwrap();
        assert!(
            a.text.contains("[R1]") && a.text.contains("[R2]"),
            "{}",
            a.text
        );
        assert!(a.text.contains("upstream"), "{}", a.text);
        // home repair + safety rule
        let a = expert_system("expert: toilet keeps running").unwrap();
        assert!(
            a.text.contains("[H3]") && a.text.contains("flapper"),
            "{}",
            a.text
        );
        let a = expert_system("expert: I smell gas near the stove").unwrap();
        assert!(a.text.contains("[H1]") && a.confidence == 1.0, "{}", a.text);
        // unknown and medical decline
        assert!(expert_system("expert: my keyboard is purple").is_none());
        assert!(expert_system("expert: I have a fever and headache").is_none());
    }

    #[test]
    fn workflow_rules_fire() {
        let a = workflow_rules("workflow: if temp > 30 then fan on; temp=35").unwrap();
        assert!(a.text.contains("fired: fan on"), "{}", a.text);
        let a = workflow_rules(
            "workflow: if temp > 30 then fan=on; if fan == on then alert; \
             if humidity > 80 then dehumidifier on; temp=35; humidity=40",
        )
        .unwrap();
        assert!(
            a.text.contains("set fan=on") && a.text.contains("alert"),
            "{}",
            a.text
        );
        assert!(a.text.contains("not fired"), "{}", a.text);
        assert!(a.text.contains("fan=on"), "{}", a.text);
        // unknown fact: rule does not fire, fact is reported
        let a = workflow_rules("workflow: if pressure > 5 then valve open").unwrap();
        assert!(a.text.contains("fired: none"), "{}", a.text);
        assert!(a.text.contains("unknown facts: pressure"), "{}", a.text);
        assert!(workflow_rules("workflow: temp=35").is_none());
    }

    #[test]
    fn sql_template_generation() {
        let a = sql_template(
            "sql users(name,age,city): list name,age where age>30 order age desc limit 5",
        )
        .unwrap();
        assert_eq!(
            a.text,
            "SELECT name, age FROM users WHERE age > 30 ORDER BY age DESC LIMIT 5;"
        );
        let a = sql_template("sql users(name,age,city): count by city").unwrap();
        assert_eq!(a.text, "SELECT city, COUNT(*) FROM users GROUP BY city;");
        let a = sql_template("sql users(name,age,city): avg age where city=London").unwrap();
        assert_eq!(a.text, "SELECT AVG(age) FROM users WHERE city = 'London';");
        let a = sql_template("sql users(name,age): list * where age>=18 and age<65").unwrap();
        assert_eq!(a.text, "SELECT * FROM users WHERE age >= 18 AND age < 65;");
        // unknown column / trailing junk decline
        assert!(sql_template("sql users(name,age): list salary").is_none());
        assert!(sql_template("sql users(name,age): list name where salary>1").is_none());
        assert!(sql_template("sql users(name,age): list name banana").is_none());
    }

    #[test]
    fn music_theory_exact() {
        let a = music_theory("chord Cmaj7").unwrap();
        assert!(a.text.contains("C E G B"), "{}", a.text);
        let a = music_theory("chord F#m7b5").unwrap();
        assert!(a.text.contains("F# A C E"), "{}", a.text);
        let a = music_theory("scale D dorian").unwrap();
        assert!(a.text.contains("D E F G A B C"), "{}", a.text);
        let a = music_theory("scale Bb major").unwrap();
        assert!(a.text.contains("Bb C D Eb F G A"), "{}", a.text);
        let a = music_theory("interval C to G").unwrap();
        assert!(
            a.text.contains("perfect fifth") && a.text.contains("7 semitones"),
            "{}",
            a.text
        );
        let a = music_theory("interval C4 to Eb4").unwrap();
        assert!(a.text.contains("minor third"), "{}", a.text);
        let a = music_theory("transpose C E G up 2").unwrap();
        assert!(a.text.contains("D F# A"), "{}", a.text);
        let a = music_theory("transpose C4 E4 down 1").unwrap();
        assert!(a.text.contains("B3 D#4"), "{}", a.text);
        assert!(music_theory("chord Cxyz").is_none());
        assert!(music_theory("scale D banana").is_none());
    }

    #[test]
    fn chemistry_molar_mass_and_balance() {
        let a = chemistry("molar mass H2O").unwrap();
        assert!(a.text.contains("18.02 g/mol"), "{}", a.text);
        let a = chemistry("molar mass Ca(OH)2").unwrap();
        assert!(a.text.contains("74.09 g/mol"), "{}", a.text);
        let a = chemistry("molar mass CuSO4.5H2O").unwrap();
        assert!(a.text.contains("249.68 g/mol"), "{}", a.text);
        let a = chemistry("balance: H2 + O2 -> H2O").unwrap();
        assert_eq!(a.text, "2 H2 + O2 -> 2 H2O");
        let a = chemistry("balance: CH4 + O2 -> CO2 + H2O").unwrap();
        assert_eq!(a.text, "CH4 + 2 O2 -> CO2 + 2 H2O");
        let a = chemistry("balance: Fe + O2 -> Fe2O3").unwrap();
        assert_eq!(a.text, "4 Fe + 3 O2 -> 2 Fe2O3");
        // unbalanceable / unknown element decline
        assert!(chemistry("balance: H2 -> H2O").is_none());
        assert!(chemistry("balance: CH4 + O2 -> CO2").is_none());
        assert!(chemistry("molar mass Xx2").is_none());
    }

    #[test]
    fn engine_routing_and_bounds() {
        let mut e = SymbolicEngine::new();
        assert_eq!(MECHANISMS.len(), 11);
        for (q, mech) in [
            ("regex from: ab12, cd34 not: ab", "regex-synthesis"),
            ("program: 1->3, 2->5, 3->7", "program-synthesis"),
            (
                "walksat: (a or b) and (not a); seed=4",
                "walksat-local-search",
            ),
            ("sat: a or b", "sat-smt"),
            ("smt: x <= 3", "sat-smt"),
            ("tictactoe: XX.O.....", "minimax-tictactoe"),
            ("expert: dripping faucet", "expert-system"),
            (
                "workflow: if temp > 30 then fan on; temp=35",
                "workflow-rules",
            ),
            ("sql users(name,age): list name", "sql-template"),
            ("chord Cmaj7", "music-theory"),
            ("molar mass H2O", "chemistry"),
            ("balance: H2 + O2 -> H2O", "chemistry"),
        ] {
            let a = e.answer(q).unwrap_or_else(|| panic!("declined: {}", q));
            assert_eq!(a.mechanism, mech, "{}", q);
            assert!(MECHANISMS.contains(&a.mechanism));
        }
        // oversized and unrecognized decline
        assert!(e.answer(&"x".repeat(MAX_QUERY + 1)).is_none());
        assert!(e.answer("what is the meaning of life").is_none());
        assert!(e.answer("").is_none());
        let resident = e.resident_bytes();
        eprintln!("resident_bytes = {}", resident);
        assert!(resident > 4096 && resident < 64 * 1024, "{}", resident);
    }
}
