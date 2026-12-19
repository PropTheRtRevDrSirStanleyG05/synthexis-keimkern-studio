//! General-purpose Python code-body synthesis from a function name,
//! a natural-language description, and argument names.
//!
//! This is a second, broader template bank complementing the original
//! `code_body` in `pseudo_structured.rs`. It contains only generic,
//! hand-written programming templates (strings, lists, dicts, math,
//! geometry, validation, parsing, sorting/searching, dynamic
//! programming, and graph-lite tasks). There is no benchmark data, no
//! training data, and no lookup of specific problems: matching is by
//! generic task vocabulary in the name/description only, and anything
//! not recognised conservatively returns `None` rather than guessing.
//!
//! Conventions (matching the existing caller):
//! - The returned string is a Python function *body* with relative
//!   indentation: the first line starts at column 0 and nested lines
//!   carry their extra 4-space levels. The caller indents every line
//!   by 4 spaces under the `def` header.
//! - Templates are written internally with `{a}`/`{b}`/`{c}`/`{d}` for
//!   the 1st..4th arguments and `{name}` for the function name (for
//!   recursion), but those placeholders are always substituted before
//!   returning: callers only ever see the actual argument names.
//! - Where argument *names* reveal a swapped role order (e.g.
//!   `(target, nums)` instead of `(nums, target)`), the roles are
//!   swapped to match. Otherwise the conventional order documented
//!   per template is assumed.
//! - A template only fires when enough arguments are present, the
//!   function/argument names are valid Python identifiers, and the
//!   description does not ask for something the template would
//!   violate (in-place mutation, print-only output, file/network IO,
//!   or an explicit "without using ..." prohibition the template
//!   would break). Otherwise the result is `None`.
//! - Generated bodies target Python 3.9+ and may use only the
//!   standard library (`math`, `re`, `collections`, ...), imported
//!   inside the body so the snippet is self-contained. Bodies do not
//!   mutate their inputs unless the task explicitly says "in place"
//!   for the two supported cases (sort / reverse).

/// Python keywords that cannot be used as identifiers.
const PY_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield",
];

fn is_py_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !PY_KEYWORDS.contains(&s)
}

/// Strip a raw argument spec (`*args`, `x: int`, `y=3`, `self`) down to
/// the bare identifier, or `None` if what remains is not usable.
fn clean_arg(raw: &str) -> Option<String> {
    let s = raw.trim().trim_start_matches('*').trim();
    let s = s.split(':').next().unwrap_or("");
    let s = s.split('=').next().unwrap_or("").trim();
    if is_py_ident(s) {
        Some(s.to_string())
    } else {
        None
    }
}

/// Lowercase, turn every non-alphanumeric run into one space, and pad
/// with spaces so phrase matching is whole-word only.
fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push(' ');
    let mut last_space = true;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.extend(c.to_lowercase());
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    if !out.ends_with(' ') {
        out.push(' ');
    }
    out
}

/// Synthesize a Python function body for a generic task.
///
/// `name` is the function name, `desc` a natural-language description
/// of the task (may be empty if the name itself is descriptive, e.g.
/// `count_vowels`), and `args` the argument names in order. Returns
/// `None` when no template confidently matches.
pub fn code_body2(name: &str, desc: &str, args: &[String]) -> Option<String> {
    if !is_py_ident(name) {
        return None;
    }
    let mut clean_args: Vec<String> = Vec::new();
    for raw in args {
        let a = clean_arg(raw)?;
        if a == "self" || a == "cls" {
            continue;
        }
        if clean_args.contains(&a) {
            return None; // duplicate parameter names: not valid Python
        }
        clean_args.push(a);
    }

    let d = normalize(&format!("{name} {desc}"));
    let tokens: Vec<&str> = d.split_whitespace().collect();
    let has = |phrase: &str| d.contains(&normalize(phrase));
    let any = |phrases: &[&str]| phrases.iter().any(|p| has(p));
    let all = |phrases: &[&str]| phrases.iter().all(|p| has(p));
    // Token-prefix match, for word families: pre("sort") hits
    // sort/sorts/sorting/sorted but not "resort" or "assortment".
    let pre = |stem: &str| tokens.iter().any(|t| t.starts_with(stem));

    let arg = |i: usize| clean_args.get(i).cloned().unwrap_or_default();
    // Substitute placeholders. `names` overrides the positional
    // {a}/{b}/{c}/{d} mapping (used for role-swapped arguments);
    // `need` is the minimum argument count for the template.
    let finish = |tmpl: &str, need: usize, names: &[String]| -> Option<String> {
        if clean_args.len() < need {
            return None;
        }
        let pick = |i: usize, fallback: &str| -> String {
            names
                .get(i)
                .cloned()
                .or_else(|| clean_args.get(i).cloned())
                .unwrap_or_else(|| fallback.to_string())
        };
        Some(
            tmpl.replace("{name}", name)
                .replace("{a}", &pick(0, "x"))
                .replace("{b}", &pick(1, "y"))
                .replace("{c}", &pick(2, "z"))
                .replace("{d}", &pick(3, "w")),
        )
    };
    // Decide the (role-a, role-b) argument names for a two-argument
    // template, swapping when the first argument's name clearly
    // belongs to role b (e.g. `target` before `nums`).
    let swap2 = |a_keys: &[&str], b_keys: &[&str]| -> (String, String) {
        let (x, y) = (arg(0), arg(1));
        let hits = |s: &str, keys: &[&str]| {
            let l = s.to_lowercase();
            keys.iter().any(|k| l.contains(k))
        };
        if clean_args.len() >= 2 && hits(&x, b_keys) && !hits(&x, a_keys) && !hits(&y, b_keys) {
            (y, x)
        } else {
            (x, y)
        }
    };
    let _ = &all; // used by later rule groups

    macro_rules! go {
        ($cond:expr, $need:expr, $tmpl:expr) => {
            if $cond {
                return finish($tmpl, $need, &[]);
            }
        };
    }

    // ---- global guards: tasks a pure return-value template cannot do
    if any(&[
        "read from file", "write to file", "read a file", "write a file",
        "open the file", "user input", "standard input", "from stdin",
        "http request", "api request", "fetch from url", "database query",
        "plot the", "draw a", "graphical user", "tkinter", "pygame",
    ]) {
        return None;
    }
    // Print-only tasks: a body that returns a value would be wrong.
    if any(&["print the", "prints the", "print out", "print each"])
        && !has("return")
    {
        return None;
    }
    // Explicit prohibitions ("without using sort", "do not use
    // built-in ...") are only honoured by the hand-rolled algorithm
    // templates; everything else conservatively declines.
    if any(&["without using", "without built", "do not use", "without the built"])
        && !any(&[
            "bubble", "insertion sort", "selection sort", "merge sort",
            "quick sort", "quicksort", "binary search", "factorial",
            "fibonacci", "prime",
        ])
    {
        return None;
    }
    // In-place mutation is only supported for sort / reverse.
    if any(&["in place", "inplace"]) {
        go!(pre("sort") && !has("descending") && !has("reverse"), 1,
            "{a}.sort()\nreturn {a}");
        go!(pre("sort"), 1, "{a}.sort(reverse=True)\nreturn {a}");
        go!(pre("revers"), 1, "{a}.reverse()\nreturn {a}");
        return None;
    }

    // ================= dynamic programming =================
    go!(any(&["edit distance", "levenshtein"]), 2, r#"import functools
@functools.lru_cache(maxsize=None)
def _go(_i, _j):
    if _i == 0:
        return _j
    if _j == 0:
        return _i
    _cost = 0 if {a}[_i - 1] == {b}[_j - 1] else 1
    return min(_go(_i - 1, _j) + 1, _go(_i, _j - 1) + 1, _go(_i - 1, _j - 1) + _cost)
return _go(len({a}), len({b}))"#);

    if any(&["longest common subsequence", "lcs"]) {
        if has("length") || has("long") && has("how") {
            return finish(r#"_dp = [0] * (len({b}) + 1)
for _x in {a}:
    _prev = 0
    for _j, _y in enumerate({b}, 1):
        _cur = _dp[_j]
        _dp[_j] = _prev + 1 if _x == _y else max(_dp[_j], _dp[_j - 1])
        _prev = _cur
return _dp[-1]"#, 2, &[]);
        }
        return finish(r#"_m, _n = len({a}), len({b})
_dp = [[0] * (_n + 1) for _ in range(_m + 1)]
for _i in range(_m):
    for _j in range(_n):
        _dp[_i + 1][_j + 1] = _dp[_i][_j] + 1 if {a}[_i] == {b}[_j] else max(_dp[_i][_j + 1], _dp[_i + 1][_j])
_i, _j, _out = _m, _n, []
while _i > 0 and _j > 0:
    if {a}[_i - 1] == {b}[_j - 1]:
        _out.append({a}[_i - 1])
        _i, _j = _i - 1, _j - 1
    elif _dp[_i - 1][_j] >= _dp[_i][_j - 1]:
        _i -= 1
    else:
        _j -= 1
_out.reverse()
return ''.join(_out) if isinstance({a}, str) else _out"#, 2, &[]);
    }
    if has("longest common substring") {
        if has("length") {
            return finish(r#"_best = 0
_dp = [0] * (len({b}) + 1)
for _x in {a}:
    for _j in range(len({b}), 0, -1):
        _dp[_j] = _dp[_j - 1] + 1 if _x == {b}[_j - 1] else 0
        _best = max(_best, _dp[_j])
return _best"#, 2, &[]);
        }
        return finish(r#"_best, _end = 0, 0
_dp = [0] * (len({b}) + 1)
for _i, _x in enumerate({a}, 1):
    for _j in range(len({b}), 0, -1):
        _dp[_j] = _dp[_j - 1] + 1 if _x == {b}[_j - 1] else 0
        if _dp[_j] > _best:
            _best, _end = _dp[_j], _i
return {a}[_end - _best:_end]"#, 2, &[]);
    }
    if any(&["longest palindromic substring", "longest palindrome substring",
             "longest palindromic"]) && !has("subsequence") {
        let body = r#"_s = str({a})
_best = ''
for _c in range(len(_s)):
    for _lo, _hi in ((_c, _c), (_c, _c + 1)):
        while _lo >= 0 and _hi < len(_s) and _s[_lo] == _s[_hi]:
            if _hi - _lo + 1 > len(_best):
                _best = _s[_lo:_hi + 1]
            _lo, _hi = _lo - 1, _hi + 1
return _best"#;
        if has("length") {
            return finish(&format!("{body}\n").replace("return _best", "return len(_best)"), 1, &[]);
        }
        return finish(body, 1, &[]);
    }
    go!(has("longest palindromic subsequence"), 1, r#"_s = str({a})
_n = len(_s)
if _n == 0:
    return 0
_dp = [1] * _n
for _i in range(_n - 2, -1, -1):
    _prev = 0
    for _j in range(_i + 1, _n):
        _cur = _dp[_j]
        _dp[_j] = _prev + 2 if _s[_i] == _s[_j] else max(_dp[_j], _dp[_j - 1])
        _prev = _cur
return _dp[_n - 1]"#);

    if any(&["coin change", "fewest coins", "minimum coins", "min coins",
             "number of ways to make change", "ways to make change"]) {
        let (coins, amount) = swap2(
            &["coin", "denom"],
            &["amount", "target", "total", "sum", "money", "value"],
        );
        if any(&["ways", "combinations"]) {
            return finish(r#"_dp = [0] * ({b} + 1)
_dp[0] = 1
for _c in {a}:
    for _x in range(_c, {b} + 1):
        _dp[_x] += _dp[_x - _c]
return _dp[{b}]"#, 2, &[coins, amount]);
        }
        return finish(r#"if {b} < 0:
    return -1
_dp = [0] + [float('inf')] * {b}
for _x in range(1, {b} + 1):
    for _c in {a}:
        if 0 < _c <= _x:
            _dp[_x] = min(_dp[_x], _dp[_x - _c] + 1)
return _dp[{b}] if _dp[{b}] != float('inf') else -1"#, 2, &[coins, amount]);
    }
    if any(&["knapsack", "knap sack"]) {
        // Locate the capacity argument by name; the other two are
        // weights/values in order (or by name when recognisable).
        let cap_idx = clean_args
            .iter()
            .position(|s| {
                let l = s.to_lowercase();
                l.contains("cap") || l.contains("max_weight") || l.contains("limit")
            })
            .unwrap_or(2);
        let rest: Vec<String> = clean_args
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != cap_idx)
            .map(|(_, s)| s.clone())
            .collect();
        if rest.len() < 2 || clean_args.len() < 3 {
            return None;
        }
        let (mut w, mut v) = (rest[0].clone(), rest[1].clone());
        if w.to_lowercase().contains("value") || v.to_lowercase().contains("weight") {
            std::mem::swap(&mut w, &mut v);
        }
        let cap = arg(cap_idx);
        if has("unbounded") {
            return finish(r#"_dp = [0] * ({c} + 1)
for _x in range({c} + 1):
    for _w, _v in zip({a}, {b}):
        if _w <= _x:
            _dp[_x] = max(_dp[_x], _dp[_x - _w] + _v)
return _dp[{c}]"#, 3, &[w, v, cap]);
        }
        return finish(r#"_dp = [0] * ({c} + 1)
for _w, _v in zip({a}, {b}):
    for _x in range({c}, _w - 1, -1):
        _dp[_x] = max(_dp[_x], _dp[_x - _w] + _v)
return _dp[{c}]"#, 3, &[w, v, cap]);
    }
    if any(&["subset sum", "subset with sum", "subset that sums"]) {
        let (nums, target) = swap2(&["num", "arr", "list", "set"], &["target", "sum", "goal"]);
        return finish(r#"_possible = {0}
for _v in {a}:
    _possible |= {_s + _v for _s in list(_possible)}
return {b} in _possible"#, 2, &[nums, target]);
    }
    go!(any(&["partition equal", "equal subset", "partition into two subsets",
              "can partition"]), 1, r#"_total = sum({a})
if _total % 2:
    return False
_possible = {0}
for _v in {a}:
    _possible |= {_s + _v for _s in list(_possible) if _s + _v <= _total // 2}
return _total // 2 in _possible"#);
    go!(any(&["climbing stairs", "climb stairs", "ways to climb"]), 1, r#"_a, _b = 1, 1
for _ in range({a}):
    _a, _b = _b, _a + _b
return _a"#);
    go!(any(&["house robber", "rob houses", "non adjacent maximum",
              "maximum sum of non adjacent", "max sum non adjacent"])
        && !has("circular"), 1, r#"_prev = _cur = 0
for _v in {a}:
    _prev, _cur = _cur, max(_cur, _prev + _v)
return _cur"#);
    go!(any(&["house robber", "rob houses"]) && has("circular"), 1, r#"def _rob(_nums):
    _prev = _cur = 0
    for _v in _nums:
        _prev, _cur = _cur, max(_cur, _prev + _v)
    return _cur
if len({a}) <= 1:
    return {a}[0] if {a} else 0
return max(_rob({a}[:-1]), _rob({a}[1:]))"#);
    if any(&["word break", "segment into words", "segmented into words"]) {
        let (s, words) = swap2(&["str", "text", "s"], &["word", "dict", "vocab"]);
        return finish(r#"_words = set({b})
_dp = [True] + [False] * len({a})
for _i in range(1, len({a}) + 1):
    _dp[_i] = any(_dp[_j] and {a}[_j:_i] in _words for _j in range(_i))
return _dp[-1]"#, 2, &[s, words]);
    }
    go!(any(&["decode ways", "number of decodings", "ways to decode"]), 1, r#"_s = str({a})
if not _s or _s[0] == '0':
    return 0
_prev, _cur = 1, 1
for _i in range(1, len(_s)):
    _next = 0
    if _s[_i] != '0':
        _next += _cur
    if 10 <= int(_s[_i - 1:_i + 1]) <= 26:
        _next += _prev
    _prev, _cur = _cur, _next
return _cur"#);
    if any(&["unique paths", "number of paths in a grid", "grid paths"]) {
        if has("obstacle") {
            return finish(r#"if not {a} or not {a}[0] or {a}[0][0]:
    return 0
_dp = [0] * len({a}[0])
_dp[0] = 1
for _row in {a}:
    for _j, _cell in enumerate(_row):
        if _cell:
            _dp[_j] = 0
        elif _j:
            _dp[_j] += _dp[_j - 1]
return _dp[-1]"#, 1, &[]);
        }
        return finish("import math\nreturn math.comb({a} + {b} - 2, {a} - 1)", 2, &[]);
    }
    go!(any(&["minimum path sum", "min path sum"]) && !has("triangle"), 1, r#"if not {a} or not {a}[0]:
    return 0
_dp = list({a}[0])
for _j in range(1, len(_dp)):
    _dp[_j] += _dp[_j - 1]
for _row in {a}[1:]:
    _dp[0] += _row[0]
    for _j in range(1, len(_row)):
        _dp[_j] = _row[_j] + min(_dp[_j], _dp[_j - 1])
return _dp[-1]"#);
    go!(has("triangle") && any(&["minimum path", "min path", "minimum total"]), 1, r#"_dp = list({a}[-1]) if {a} else []
for _row in reversed({a}[:-1]):
    for _j, _v in enumerate(_row):
        _dp[_j] = _v + min(_dp[_j], _dp[_j + 1])
return _dp[0] if _dp else 0"#);
    if any(&["longest increasing subsequence", "lis"]) && !has("substring") {
        if has("length") || any(&["how long", "size of"]) {
            return finish(r#"import bisect
_tails = []
for _v in {a}:
    _i = bisect.bisect_left(_tails, _v)
    if _i == len(_tails):
        _tails.append(_v)
    else:
        _tails[_i] = _v
return len(_tails)"#, 1, &[]);
        }
        return finish(r#"if not {a}:
    return []
_len = [1] * len({a})
_parent = [-1] * len({a})
for _i in range(len({a})):
    for _j in range(_i):
        if {a}[_j] < {a}[_i] and _len[_j] + 1 > _len[_i]:
            _len[_i] = _len[_j] + 1
            _parent[_i] = _j
_i = max(range(len({a})), key=lambda _k: _len[_k])
_out = []
while _i != -1:
    _out.append({a}[_i])
    _i = _parent[_i]
return _out[::-1]"#, 1, &[]);
    }
    go!(any(&["longest contiguous increasing", "longest increasing subarray",
              "longest increasing run"]), 1, r#"if not {a}:
    return 0
_best = _cur = 1
for _i in range(1, len({a})):
    _cur = _cur + 1 if {a}[_i] > {a}[_i - 1] else 1
    _best = max(_best, _cur)
return _best"#);
    if any(&["maximum subarray", "max subarray", "largest sum contiguous",
             "maximum sum subarray", "kadane"]) {
        if any(&["return the subarray", "subarray itself", "which subarray"]) {
            return finish(r#"if not {a}:
    return []
_best = _cur = {a}[0]
_start = _best_lo = _best_hi = 0
for _i in range(1, len({a})):
    if _cur < 0:
        _cur, _start = {a}[_i], _i
    else:
        _cur += {a}[_i]
    if _cur > _best:
        _best, _best_lo, _best_hi = _cur, _start, _i
return list({a}[_best_lo:_best_hi + 1])"#, 1, &[]);
        }
        return finish(r#"if not {a}:
    return 0
_best = _cur = {a}[0]
for _v in {a}[1:]:
    _cur = max(_v, _cur + _v)
    _best = max(_best, _cur)
return _best"#, 1, &[]);
    }
    go!(any(&["maximum product subarray", "max product subarray"]), 1, r#"if not {a}:
    return 0
_best = _hi = _lo = {a}[0]
for _v in {a}[1:]:
    _hi, _lo = max(_v, _hi * _v, _lo * _v), min(_v, _hi * _v, _lo * _v)
    _best = max(_best, _hi)
return _best"#);
    go!(any(&["jump game", "can jump", "reach the end", "can reach"]) && !has("minimum")
        && !has("fewest"), 1, r#"_reach = 0
for _i, _v in enumerate({a}):
    if _i > _reach:
        return False
    _reach = max(_reach, _i + _v)
return True"#);
    go!(any(&["minimum jumps", "fewest jumps", "min jumps", "minimum number of jumps"]), 1, r#"if len({a}) <= 1:
    return 0
_jumps = _end = _far = 0
for _i in range(len({a}) - 1):
    _far = max(_far, _i + {a}[_i])
    if _i == _end:
        _jumps += 1
        _end = _far
        if _end >= len({a}) - 1:
            break
return _jumps"#);
    if any(&["max profit", "maximum profit", "best time to buy", "stock profit"]) {
        if any(&["multiple transaction", "many transaction", "unlimited transaction",
                 "as many as"]) {
            return finish("return sum(max(0, {a}[_i] - {a}[_i - 1]) for _i in range(1, len({a})))", 1, &[]);
        }
        return finish(r#"_best = 0
_low = None
for _p in {a}:
    _low = _p if _low is None else min(_low, _p)
    _best = max(_best, _p - _low)
return _best"#, 1, &[]);
    }
    go!(any(&["trapping rain", "trap rain water", "rain water trapped"]), 1, r#"_lo, _hi = 0, len({a}) - 1
_lmax = _rmax = _water = 0
while _lo < _hi:
    if {a}[_lo] < {a}[_hi]:
        _lmax = max(_lmax, {a}[_lo])
        _water += _lmax - {a}[_lo]
        _lo += 1
    else:
        _rmax = max(_rmax, {a}[_hi])
        _water += _rmax - {a}[_hi]
        _hi -= 1
return _water"#);
    go!(any(&["container with most water", "most water container",
              "max area container"]), 1, r#"_lo, _hi, _best = 0, len({a}) - 1, 0
while _lo < _hi:
    _best = max(_best, min({a}[_lo], {a}[_hi]) * (_hi - _lo))
    if {a}[_lo] < {a}[_hi]:
        _lo += 1
    else:
        _hi -= 1
return _best"#);

    // ================= graph-lite =================
    // Convention: a graph is an adjacency dict {node: [neighbours]};
    // "edges" tasks take a list of (u, v) pairs instead.
    if any(&["adjacency list", "build graph", "graph from edges"]) {
        let directed = if has("undirected") { "False" } else if has("directed") { "True" } else { "False" };
        if clean_args.len() >= 2 && any(&["number of nodes", "n nodes", "nodes and edges"]) {
            return finish(&format!(r#"_graph = {{_i: [] for _i in range({{a}})}}
for _u, _v in {{b}}:
    _graph.setdefault(_u, []).append(_v)
    if not {directed}:
        _graph.setdefault(_v, []).append(_u)
return _graph"#), 2, &[]);
        }
        return finish(&format!(r#"_graph = {{}}
for _u, _v in {{a}}:
    _graph.setdefault(_u, []).append(_v)
    _graph.setdefault(_v, _graph.get(_v, []))
    if not {directed}:
        _graph[_v].append(_u)
return _graph"#), 1, &[]);
    }
    if any(&["breadth first", "bfs"]) {
        let (graph, start) = swap2(&["graph", "adj"], &["start", "source", "root", "begin"]);
        return finish(r#"from collections import deque
_order = []
_queue = deque([{b}])
_seen_set = {{b}}
while _queue:
    _node = _queue.popleft()
    _order.append(_node)
    for _next in {a}.get(_node, []):
        if _next not in _seen_set:
            _seen_set.add(_next)
            _queue.append(_next)
return _order"#, 2, &[graph, start]);
    }
    if any(&["depth first", "dfs"]) {
        let (graph, start) = swap2(&["graph", "adj"], &["start", "source", "root", "begin"]);
        if pre("recurs") {
            return finish(r#"_order = []
_seen = set()
def _visit(_node):
    _seen.add(_node)
    _order.append(_node)
    for _next in {a}.get(_node, []):
        if _next not in _seen:
            _visit(_next)
_visit({b})
return _order"#, 2, &[graph, start]);
        }
        return finish(r#"_order = []
_seen = set()
_stack = [{b}]
while _stack:
    _node = _stack.pop()
    if _node in _seen:
        continue
    _seen.add(_node)
    _order.append(_node)
    _stack.extend(reversed(list({a}.get(_node, []))))
return _order"#, 2, &[graph, start]);
    }
    if any(&["shortest path", "shortest route"]) && !has("weighted")
        && !has("dijkstra") {
        if any(&["distance", "how many edges", "number of edges", "hops", "length of"]) {
            return finish(r#"from collections import deque
_dist = {{b}: 0}
_queue = deque([{b}])
while _queue:
    _node = _queue.popleft()
    if _node == {c}:
        return _dist[_node]
    for _next in {a}.get(_node, []):
        if _next not in _dist:
            _dist[_next] = _dist[_node] + 1
            _queue.append(_next)
return -1"#, 3, &[]);
        }
        return finish(r#"from collections import deque
_parent = {{b}: None}
_queue = deque([{b}])
while _queue:
    _node = _queue.popleft()
    if _node == {c}:
        break
    for _next in {a}.get(_node, []):
        if _next not in _parent:
            _parent[_next] = _node
            _queue.append(_next)
if {c} not in _parent:
    return []
_path = []
_node = {c}
while _node is not None:
    _path.append(_node)
    _node = _parent[_node]
return _path[::-1]"#, 3, &[]);
    }
    go!(has("dijkstra") || (has("shortest path") && has("weighted")), 3, r#"import heapq
_dist = {{b}: 0}
_parent = {{b}: None}
_heap = [(0, {b})]
while _heap:
    _d, _node = heapq.heappop(_heap)
    if _d > _dist.get(_node, float('inf')):
        continue
    if _node == {c}:
        break
    for _next, _w in {a}.get(_node, []):
        _nd = _d + _w
        if _nd < _dist.get(_next, float('inf')):
            _dist[_next] = _nd
            _parent[_next] = _node
            heapq.heappush(_heap, (_nd, _next))
if {c} not in _dist:
    return []
_path = []
_node = {c}
while _node is not None:
    _path.append(_node)
    _node = _parent[_node]
return _path[::-1]"#);
    if any(&["connected components", "number of components", "count components",
             "how many components"]) {
        let body = r#"_seen = set()
_components = []
for _start in {a}:
    if _start in _seen:
        continue
    _comp = []
    _stack = [_start]
    _seen.add(_start)
    while _stack:
        _node = _stack.pop()
        _comp.append(_node)
        for _next in {a}.get(_node, []):
            if _next not in _seen:
                _seen.add(_next)
                _stack.append(_next)
    _components.append(_comp)
return _components"#;
        if any(&["number", "count", "how many"]) {
            return finish(&body.replace("return _components", "return len(_components)"), 1, &[]);
        }
        return finish(body, 1, &[]);
    }
    if any(&["has cycle", "detect cycle", "contains cycle", "cycle in"]) {
        if has("directed") {
            return finish(r#"_state = {}
def _visit(_node):
    _state[_node] = 1
    for _next in {a}.get(_node, []):
        if _state.get(_next, 0) == 1:
            return True
        if _state.get(_next, 0) == 0 and _visit(_next):
            return True
    _state[_node] = 2
    return False
return any(_state.get(_n, 0) == 0 and _visit(_n) for _n in list({a}))"#, 1, &[]);
        }
        return finish(r#"_seen = set()
def _visit(_node, _parent):
    _seen.add(_node)
    for _next in {a}.get(_node, []):
        if _next not in _seen:
            if _visit(_next, _node):
                return True
        elif _next != _parent:
            return True
    return False
return any(_n not in _seen and _visit(_n, None) for _n in list({a}))"#, 1, &[]);
    }
    go!(any(&["topological sort", "topological order", "topo sort"]), 1, r#"from collections import deque
_indeg = {_n: 0 for _n in {a}}
for _node in {a}:
    for _next in {a}.get(_node, []):
        _indeg[_next] = _indeg.get(_next, 0) + 1
_queue = deque([_n for _n, _d in _indeg.items() if _d == 0])
_order = []
while _queue:
    _node = _queue.popleft()
    _order.append(_node)
    for _next in {a}.get(_node, []):
        _indeg[_next] -= 1
        if _indeg[_next] == 0:
            _queue.append(_next)
return _order if len(_order) == len(_indeg) else []"#);
    go!(any(&["is connected", "graph connected", "fully connected"]), 1, r#"if not {a}:
    return True
_start = next(iter({a}))
_seen = {_start}
_stack = [_start]
while _stack:
    _node = _stack.pop()
    for _next in {a}.get(_node, []):
        if _next not in _seen:
            _seen.add(_next)
            _stack.append(_next)
return len(_seen) == len({a})"#);
    go!(any(&["has path", "path exists", "reachable", "can reach node"]), 3, r#"_seen = {{b}}
_stack = [{b}]
while _stack:
    _node = _stack.pop()
    if _node == {c}:
        return True
    for _next in {a}.get(_node, []):
        if _next not in _seen:
            _seen.add(_next)
            _stack.append(_next)
return False"#);
    go!(any(&["reverse graph", "transpose graph", "reversed graph"]), 1, r#"_out = {_n: [] for _n in {a}}
for _node, _neighbours in {a}.items():
    for _next in _neighbours:
        _out.setdefault(_next, []).append(_node)
return _out"#);
    if any(&["degree of each", "node degrees", "degree of every", "degrees of"]) {
        return finish("return {_n: len({a}.get(_n, [])) for _n in {a}}", 1, &[]);
    }
    go!(any(&["in degree", "indegree", "in degrees"]), 1, r#"_indeg = {_n: 0 for _n in {a}}
for _node in {a}:
    for _next in {a}.get(_node, []):
        _indeg[_next] = _indeg.get(_next, 0) + 1
return _indeg"#);
    go!(any(&["number of edges", "count edges", "how many edges"]) && has("graph"), 1,
        "return sum(len(_v) for _v in {a}.values()) // 2");
    go!(any(&["neighbours of", "neighbors of", "adjacent nodes"]), 2,
        "return list({a}.get({b}, []))");

    // ================= matrices =================
    go!(has("spiral"), 1, r#"_m = [list(_row) for _row in {a}]
_out = []
while _m:
    _out.extend(_m.pop(0))
    if _m and _m[0]:
        _out.extend(_row.pop() for _row in _m)
    if _m:
        _out.extend(reversed(_m.pop()))
    if _m and _m[0]:
        _out.extend(_row.pop(0) for _row in reversed(_m))
return _out"#);
    go!(any(&["rotate matrix", "rotate the matrix"]) && any(&["counter", "anti clockwise", "left"]), 1,
        "return [list(_row) for _row in zip(*{a})][::-1]");
    go!(any(&["rotate matrix", "rotate the matrix", "rotate 90"]), 1,
        "return [list(_row) for _row in zip(*reversed({a}))]");
    go!(has("transpose"), 1, "return [list(_row) for _row in zip(*{a})]");
    go!(any(&["row sums", "sum of each row", "sum each row"]), 1,
        "return [sum(_row) for _row in {a}]");
    go!(any(&["column sums", "sum of each column", "sum each column"]), 1,
        "return [sum(_col) for _col in zip(*{a})] if {a} else []");
    go!(any(&["row maximum", "maximum of each row", "max of each row"]), 1,
        "return [max(_row) for _row in {a}]");
    go!(any(&["column maximum", "maximum of each column", "max of each column"]), 1,
        "return [max(_col) for _col in zip(*{a})] if {a} else []");
    if any(&["diagonal sum", "sum of diagonal", "sum of diagonals"]) {
        if any(&["both", "anti", "secondary"]) && has("both") {
            return finish(r#"_n = len({a})
return sum({a}[_i][_i] + {a}[_i][_n - 1 - _i] for _i in range(_n)) - ({a}[_n // 2][_n // 2] if _n % 2 else 0)"#, 1, &[]);
        }
        if any(&["anti", "secondary"]) {
            return finish("return sum({a}[_i][len({a}) - 1 - _i] for _i in range(len({a})))", 1, &[]);
        }
        return finish("return sum({a}[_i][_i] for _i in range(len({a})))", 1, &[]);
    }
    go!(has("trace") && has("matrix"), 1,
        "return sum({a}[_i][_i] for _i in range(len({a})))");
    go!(any(&["main diagonal", "primary diagonal"]) && !has("sum"), 1,
        "return [{a}[_i][_i] for _i in range(len({a}))]");
    go!(any(&["anti diagonal", "secondary diagonal"]) && !has("sum"), 1,
        "return [{a}[_i][len({a}) - 1 - _i] for _i in range(len({a}))]");
    go!(any(&["matrix multiplication", "multiply matrices", "multiply two matrices",
              "matrix product"]), 2, r#"return [[sum(_x * _y for _x, _y in zip(_row, _col)) for _col in zip(*{b})] for _row in {a}]"#);
    go!(any(&["add matrices", "matrix addition", "add two matrices"]), 2,
        "return [[_x + _y for _x, _y in zip(_ra, _rb)] for _ra, _rb in zip({a}, {b})]");
    go!(any(&["subtract matrices", "matrix subtraction"]), 2,
        "return [[_x - _y for _x, _y in zip(_ra, _rb)] for _ra, _rb in zip({a}, {b})]");
    go!(any(&["scalar multiply", "multiply matrix by", "scale matrix"]), 2,
        "return [[_v * {b} for _v in _row] for _row in {a}]");
    go!(any(&["is symmetric", "symmetric matrix"]), 1,
        "return all(len(_row) == len({a}) for _row in {a}) and all({a}[_i][_j] == {a}[_j][_i] for _i in range(len({a})) for _j in range(len({a})))");
    go!(any(&["is square matrix", "square matrix"]), 1,
        "return all(len(_row) == len({a}) for _row in {a})");
    go!(has("identity matrix"), 1,
        "return [[1 if _i == _j else 0 for _j in range({a})] for _i in range({a})]");
    go!(any(&["zero matrix", "matrix of zeros", "zeros matrix"]), 2,
        "return [[0] * {b} for _ in range({a})]");
    go!(has("determinant"), 1, r#"_m = [list(_row) for _row in {a}]
_n = len(_m)
if _n == 0:
    return 1
if any(len(_row) != _n for _row in _m):
    return 0
_sign, _prev = 1, 1
for _k in range(_n - 1):
    if _m[_k][_k] == 0:
        _swap = next((_i for _i in range(_k + 1, _n) if _m[_i][_k] != 0), None)
        if _swap is None:
            return 0
        _m[_k], _m[_swap] = _m[_swap], _m[_k]
        _sign = -_sign
    for _i in range(_k + 1, _n):
        for _j in range(_k + 1, _n):
            _m[_i][_j] = (_m[_i][_j] * _m[_k][_k] - _m[_i][_k] * _m[_k][_j]) // _prev
    _prev = _m[_k][_k]
return _sign * _m[_n - 1][_n - 1]"#);
    go!(any(&["inverse matrix", "matrix inverse", "invert matrix"]), 1, r#"_n = len({a})
_m = [list(map(float, _row)) + [1.0 if _i == _j else 0.0 for _j in range(_n)] for _i, _row in enumerate({a})]
for _col in range(_n):
    _pivot = max(range(_col, _n), key=lambda _r: abs(_m[_r][_col]))
    if abs(_m[_pivot][_col]) < 1e-12:
        return None
    _m[_col], _m[_pivot] = _m[_pivot], _m[_col]
    _div = _m[_col][_col]
    _m[_col] = [_v / _div for _v in _m[_col]]
    for _r in range(_n):
        if _r != _col and _m[_r][_col]:
            _factor = _m[_r][_col]
            _m[_r] = [_v - _factor * _p for _v, _p in zip(_m[_r], _m[_col])]
return [_row[_n:] for _row in _m]"#);
    go!(any(&["search in matrix", "search matrix", "find in matrix",
              "search a 2d matrix", "search 2d"]), 2, r#"if not {a} or not {a}[0]:
    return False
_row, _col = 0, len({a}[0]) - 1
while _row < len({a}) and _col >= 0:
    if {a}[_row][_col] == {b}:
        return True
    if {a}[_row][_col] > {b}:
        _col -= 1
    else:
        _row += 1
return False"#);
    go!(has("reshape"), 3, r#"_flat = [_v for _row in {a} for _v in _row]
if len(_flat) != {b} * {c}:
    return [list(_row) for _row in {a}]
return [_flat[_i * {c}:(_i + 1) * {c}] for _i in range({b})]"#);
    go!(any(&["sort matrix rows", "sort rows"]) && has("sum"), 1,
        "return sorted((list(_row) for _row in {a}), key=sum)");
    go!(any(&["sort each row", "sort every row"]), 1,
        "return [sorted(_row) for _row in {a}]");
    go!(any(&["sum of matrix", "sum of all elements in matrix",
              "sum matrix elements", "total of matrix"]), 1,
        "return sum(sum(_row) for _row in {a})");
    go!(any(&["maximum in matrix", "largest in matrix", "max element in matrix",
              "maximum element of matrix"]), 1,
        "return max(max(_row) for _row in {a})");
    go!(any(&["count zeros in matrix", "zeros in matrix"]), 1,
        "return sum(_v == 0 for _row in {a} for _v in _row)");
    go!(any(&["flatten matrix", "flatten the matrix"]), 1,
        "return [_v for _row in {a} for _v in _row]");

    // ================= parsing / extraction =================
    go!(any(&["extract emails", "find emails", "email addresses in",
              "extract email"]), 1,
        "import re\nreturn re.findall(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}', str({a}))");
    go!(any(&["extract urls", "find urls", "urls in", "extract links"]), 1,
        "import re\nreturn re.findall(r'https?://[^\\s<>\"\\']+', str({a}))");
    go!(any(&["extract hashtags", "find hashtags", "hashtags in"]), 1,
        "import re\nreturn re.findall(r'#[A-Za-z0-9_]+', str({a}))");
    go!(any(&["extract mentions", "find mentions", "mentions in"]), 1,
        "import re\nreturn re.findall(r'@[A-Za-z0-9_]+', str({a}))");
    go!(any(&["extract numbers", "find numbers", "numbers in string",
              "numbers from string"]) && any(&["float", "decimal"]), 1,
        "import re\nreturn [float(_x) for _x in re.findall(r'-?\\d+(?:\\.\\d+)?', str({a}))]");
    go!(any(&["extract numbers", "find numbers", "numbers in string",
              "numbers from string", "parse integers", "integers in string",
              "parse ints"]), 1,
        "import re\nreturn [int(_x) for _x in re.findall(r'-?\\d+', str({a}))]");
    go!(any(&["extract words", "find words", "words in string"]), 1,
        "import re\nreturn re.findall(r\"[A-Za-z']+\", str({a}))");
    if any(&["parse csv", "csv line", "csv row", "csv string"]) {
        if any(&["lines", "rows", "multiple", "whole"]) {
            return finish("import csv, io\nreturn list(csv.reader(io.StringIO(str({a}))))", 1, &[]);
        }
        return finish("import csv, io\nreturn next(csv.reader(io.StringIO(str({a}))), [])", 1, &[]);
    }
    go!(any(&["key value pairs", "key value string", "parse key value"]), 1, r#"_out = {}
for _pair in str({a}).replace(';', ',').replace('\n', ',').split(','):
    _pair = _pair.strip()
    if not _pair:
        continue
    _sep = '=' if '=' in _pair else ':'
    if _sep in _pair:
        _k, _v = _pair.split(_sep, 1)
        _out[_k.strip()] = _v.strip()
return _out"#);
    go!(any(&["query string", "parse query", "url parameters", "query parameters"]), 1, r#"from urllib.parse import parse_qs
_parsed = parse_qs(str({a}).lstrip('?'))
return {_k: _v[0] if len(_v) == 1 else _v for _k, _v in _parsed.items()}"#);
    go!(any(&["parse json", "json string to", "loads json", "from json"]), 1,
        "import json\nreturn json.loads({a})");
    go!(any(&["to json", "dumps json", "as json", "convert to json"])
        && !has("parse"), 1,
        "import json\nreturn json.dumps({a}, indent=2, default=str)" );
    go!(any(&["parse url", "url parts", "url components", "parts of url"]), 1, r#"from urllib.parse import urlparse
_p = urlparse(str({a}))
return {'scheme': _p.scheme, 'netloc': _p.netloc, 'path': _p.path, 'query': _p.query, 'fragment': _p.fragment}"#);
    go!(any(&["roman to int", "roman numeral to", "parse roman",
              "roman to integer", "convert roman"]), 1, r#"_values = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
_total, _prev = 0, 0
for _ch in reversed(str({a}).upper()):
    _v = _values.get(_ch, 0)
    _total += -_v if _v < _prev else _v
    _prev = max(_prev, _v)
return _total"#);
    go!(any(&["int to roman", "integer to roman", "to roman numeral",
              "convert to roman"]), 1, r#"_table = [(1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'), (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'), (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]
_n, _out = {a}, ''
for _v, _sym in _table:
    while _n >= _v:
        _out += _sym
        _n -= _v
return _out"#);
    go!(any(&["parse boolean", "string to bool", "to boolean"]), 1,
        "return str({a}).strip().lower() in ('true', '1', 'yes', 'y', 'on', 't')");
    go!(any(&["parse duration", "duration to seconds", "duration string"]), 1, r#"import re
_total = 0
for _num, _unit in re.findall(r'(\d+(?:\.\d+)?)\s*([hms])', str({a}).lower()):
    _total += float(_num) * {'h': 3600, 'm': 60, 's': 1}[_unit]
return int(_total)"#);
    go!(any(&["parse version", "version tuple", "semantic version"]), 1,
        "return tuple(int(_p) if _p.isdigit() else 0 for _p in str({a}).lstrip('v').split('.'))");
    go!(any(&["compare versions", "version compare", "newer version"]), 2, r#"def _parts(_v):
    return tuple(int(_p) if _p.isdigit() else 0 for _p in str(_v).lstrip('v').split('.'))
_x, _y = _parts({a}), _parts({b})
_n = max(len(_x), len(_y))
_x += (0,) * (_n - len(_x))
_y += (0,) * (_n - len(_y))
return (_x > _y) - (_x < _y)"#);
    go!(any(&["split lines", "lines of", "into lines"]), 1,
        "return str({a}).splitlines()");
    go!(any(&["remove comments", "strip comments"]), 1,
        "return '\\n'.join(_line.split('#', 1)[0].rstrip() for _line in str({a}).splitlines())");

    // ---- dates / times
    go!(any(&["is leap year", "leap year"]), 1,
        "return {a} % 4 == 0 and ({a} % 100 != 0 or {a} % 400 == 0)");
    if any(&["days in month", "number of days in"]) {
        if clean_args.len() >= 2 {
            return finish("import calendar\nreturn calendar.monthrange({b}, {a})[1]", 2, &[]);
        }
        return finish("import calendar\nreturn calendar.monthrange(2001, {a})[1] if {a} != 2 else 28", 1, &[]);
    }
    go!(any(&["days between", "difference between dates", "date difference"]), 2, r#"from datetime import date
def _to_date(_v):
    return _v if isinstance(_v, date) else date.fromisoformat(str(_v)[:10])
return abs((_to_date({b}) - _to_date({a})).days)"#);
    go!(any(&["add days", "days after", "date plus days"]), 2, r#"from datetime import date, timedelta
_base = {a} if isinstance({a}, date) else date.fromisoformat(str({a})[:10])
return (_base + timedelta(days={b})).isoformat()"#);
    go!(any(&["weekday name", "day of week", "day name", "what day"]), 1, r#"from datetime import date
_d = {a} if isinstance({a}, date) else date.fromisoformat(str({a})[:10])
return _d.strftime('%A')"#);
    go!(any(&["is weekend", "weekend day"]), 1, r#"from datetime import date
_d = {a} if isinstance({a}, date) else date.fromisoformat(str({a})[:10])
return _d.weekday() >= 5"#);
    go!(any(&["parse date", "iso date to", "date components"]), 1, r#"from datetime import date
_d = date.fromisoformat(str({a})[:10])
return (_d.year, _d.month, _d.day)"#);
    go!(any(&["is valid date", "valid date"]), 1, r#"from datetime import date
try:
    date.fromisoformat(str({a})[:10])
    return True
except (ValueError, TypeError):
    return False"#);
    if any(&["seconds to hours", "seconds to hms", "format seconds",
             "seconds to time", "convert seconds"]) {
        if any(&["string", "format", "hh"]) {
            return finish(r#"_s = int({a})
return f'{_s // 3600:02d}:{_s % 3600 // 60:02d}:{_s % 60:02d}'"#, 1, &[]);
        }
        return finish("return ({a} // 3600, {a} % 3600 // 60, {a} % 60)", 1, &[]);
    }
    go!(any(&["time to seconds", "hms to seconds", "hours minutes seconds to"]), 3,
        "return {a} * 3600 + {b} * 60 + {c}");
    go!(any(&["minutes to hours", "convert minutes"]), 1, "return {a} / 60");
    go!(any(&["hours to minutes", "convert hours to minutes"]), 1, "return {a} * 60");
    go!(any(&["hours to seconds"]), 1, "return {a} * 3600");

    // ================= validation =================
    go!(any(&["valid email", "is email", "email address valid", "validate email", "email validation"]), 1,
        "import re\nreturn bool(re.fullmatch(r'[^@\\s]+@[^@\\s]+\\.[^@\\s]+', str({a}).strip()))");
    go!(any(&["valid url", "is url", "validate url", "url validation"]), 1, r#"from urllib.parse import urlparse
_p = urlparse(str({a}).strip())
return _p.scheme in ('http', 'https', 'ftp') and bool(_p.netloc) and '.' in _p.netloc"#);
    go!(any(&["valid ipv4", "ipv4 address", "is ipv4"]), 1, r#"import ipaddress
try:
    return isinstance(ipaddress.ip_address(str({a}).strip()), ipaddress.IPv4Address)
except ValueError:
    return False"#);
    go!(any(&["valid ipv6", "ipv6 address", "is ipv6"]), 1, r#"import ipaddress
try:
    return isinstance(ipaddress.ip_address(str({a}).strip()), ipaddress.IPv6Address)
except ValueError:
    return False"#);
    go!(any(&["valid ip", "ip address valid", "is ip address"]), 1, r#"import ipaddress
try:
    ipaddress.ip_address(str({a}).strip())
    return True
except ValueError:
    return False"#);
    go!(any(&["hex color", "valid color code", "colour code"]), 1,
        "import re\nreturn bool(re.fullmatch(r'#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})', str({a}).strip()))");
    go!(any(&["valid phone", "phone number valid", "is phone", "validate phone", "phone validation"]), 1, r#"import re
_digits = re.sub(r'[\s\-()]', '', str({a}).strip())
return bool(re.fullmatch(r'\+?\d{7,15}', _digits))"#);
    go!(any(&["luhn", "credit card", "card number valid"]), 1, r#"import re
_digits = re.sub(r'[\s-]', '', str({a}))
if not _digits.isdigit() or not 12 <= len(_digits) <= 19:
    return False
_total, _alt = 0, False
for _ch in reversed(_digits):
    _v = int(_ch)
    if _alt:
        _v = _v * 2 - 9 if _v * 2 > 9 else _v * 2
    _total += _v
    _alt = not _alt
return _total % 10 == 0"#);
    go!(any(&["isbn 10", "isbn10"]), 1, r#"import re
_digits = re.sub(r'[\s-]', '', str({a})).upper()
if len(_digits) != 10:
    return False
_total = 0
for _i, _ch in enumerate(_digits):
    _v = 10 if _ch == 'X' else int(_ch) if _ch.isdigit() else -1
    if _v < 0:
        return False
    _total += (10 - _i) * _v
return _total % 11 == 0"#);
    go!(any(&["isbn 13", "isbn13", "valid isbn"]), 1, r#"import re
_digits = re.sub(r'[\s-]', '', str({a}))
if len(_digits) != 13 or not _digits.isdigit():
    return False
_total = sum(int(_ch) * (1 if _i % 2 == 0 else 3) for _i, _ch in enumerate(_digits))
return _total % 10 == 0"#);
    go!(any(&["valid uuid", "is uuid", "validate uuid", "uuid validation"]), 1, r#"import uuid
try:
    uuid.UUID(str({a}).strip())
    return True
except (ValueError, AttributeError, TypeError):
    return False"#);
    if any(&["strong password", "valid password", "password strength",
             "secure password"]) {
        let special = if any(&["special", "symbol", "punctuation"]) {
            "\n    and any(not _c.isalnum() for _c in _s)"
        } else {
            ""
        };
        return finish(&format!(r#"_s = str({{a}})
return (len(_s) >= 8
    and any(_c.isupper() for _c in _s)
    and any(_c.islower() for _c in _s)
    and any(_c.isdigit() for _c in _s){special})"#), 1, &[]);
    }
    go!(any(&["valid username", "username valid"]), 1,
        "import re\nreturn bool(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{2,29}', str({a})))");
    go!(any(&["balanced brackets", "balanced parentheses", "valid brackets",
              "brackets balanced", "matching brackets"]), 1, r#"_pairs = {')': '(', ']': '[', '}': '{'}
_stack = []
for _ch in str({a}):
    if _ch in '([{':
        _stack.append(_ch)
    elif _ch in _pairs:
        if not _stack or _stack.pop() != _pairs[_ch]:
            return False
return not _stack"#);
    go!(any(&["valid parentheses", "parentheses valid"]), 1, r#"_depth = 0
for _ch in str({a}):
    if _ch == '(':
        _depth += 1
    elif _ch == ')':
        _depth -= 1
        if _depth < 0:
            return False
return _depth == 0"#);
    go!(any(&["is integer string", "integer string", "string is integer",
              "represents an integer"]), 1, r#"import re
return bool(re.fullmatch(r'[+-]?\d+', str({a}).strip()))"#);
    go!(any(&["is float string", "float string", "is number string",
              "numeric string", "represents a number"]), 1, r#"try:
    float(str({a}).strip())
    return True
except (ValueError, TypeError):
    return False"#);
    go!(any(&["valid json", "is json"]), 1, r#"import json
try:
    json.loads({a})
    return True
except (ValueError, TypeError):
    return False"#);
    go!(any(&["valid triangle", "triangle valid", "can form triangle",
              "form a triangle"]), 3,
        "return {a} + {b} > {c} and {a} + {c} > {b} and {b} + {c} > {a}");
    go!(any(&["right triangle", "right angled triangle", "pythagorean triple"]), 3, r#"_x, _y, _z = sorted([{a}, {b}, {c}])
return _x * _x + _y * _y == _z * _z"#);
    go!(any(&["valid password length", "at least 8 characters"]), 1,
        "return len(str({a})) >= 8");

    // ================= geometry =================
    go!(has("circle") && has("area"), 1, "import math\nreturn math.pi * {a} ** 2");
    go!(has("circle") && any(&["circumference", "perimeter"]), 1,
        "import math\nreturn 2 * math.pi * {a}");
    go!(has("circle") && has("diameter"), 1, "return 2 * {a}");
    go!(has("sphere") && has("volume"), 1,
        "import math\nreturn 4 / 3 * math.pi * {a} ** 3");
    go!(has("sphere") && any(&["surface", "area"]), 1,
        "import math\nreturn 4 * math.pi * {a} ** 2");
    go!(has("cylinder") && has("volume"), 2,
        "import math\nreturn math.pi * {a} ** 2 * {b}");
    go!(has("cylinder") && any(&["surface", "area"]), 2,
        "import math\nreturn 2 * math.pi * {a} * ({a} + {b})");
    go!(has("cone") && has("volume"), 2,
        "import math\nreturn math.pi * {a} ** 2 * {b} / 3");
    go!(has("cube") && has("volume"), 1, "return {a} ** 3");
    go!(has("cube") && any(&["surface", "area"]), 1, "return 6 * {a} ** 2");
    go!(any(&["cuboid", "rectangular prism", "box volume"]), 3, "return {a} * {b} * {c}");
    go!(has("pyramid") && has("volume") && clean_args.len() >= 3, 3,
        "return {a} * {b} * {c} / 3");
    go!(has("pyramid") && has("volume"), 2, "return {a} * {b} / 3");
    go!(has("ellipse") && has("area"), 2, "import math\nreturn math.pi * {a} * {b}");
    go!(has("rectangle") && has("area"), 2, "return {a} * {b}");
    go!(has("rectangle") && has("perimeter"), 2, "return 2 * ({a} + {b})");
    go!(has("square") && has("area") && !has("square root"), 1, "return {a} ** 2");
    go!(has("square") && has("perimeter"), 1, "return 4 * {a}");
    go!(has("trapezoid") || has("trapezium"), 3, "return ({a} + {b}) * {c} / 2");
    go!(has("parallelogram") && has("area"), 2, "return {a} * {b}");
    go!(has("rhombus") && has("area"), 2, "return {a} * {b} / 2");
    if has("triangle") && has("area") {
        if clean_args.len() >= 3 || any(&["sides", "heron", "three sides"]) {
            return finish(r#"import math
_s = ({a} + {b} + {c}) / 2
_area_sq = _s * (_s - {a}) * (_s - {b}) * (_s - {c})
return math.sqrt(_area_sq) if _area_sq > 0 else 0.0"#, 3, &[]);
        }
        return finish("return {a} * {b} / 2", 2, &[]);
    }
    go!(has("triangle") && has("perimeter"), 3, "return {a} + {b} + {c}");
    go!(has("hypotenuse"), 2, "import math\nreturn math.hypot({a}, {b})");
    if any(&["distance between points", "distance between two points",
             "euclidean distance", "point distance"]) {
        if clean_args.len() >= 4 {
            return finish("import math\nreturn math.hypot({c} - {a}, {d} - {b})", 4, &[]);
        }
        return finish("import math\nreturn math.dist({a}, {b})", 2, &[]);
    }
    if has("midpoint") {
        if clean_args.len() >= 4 {
            return finish("return (({a} + {c}) / 2, ({b} + {d}) / 2)", 4, &[]);
        }
        return finish("return tuple((_x + _y) / 2 for _x, _y in zip({a}, {b}))", 2, &[]);
    }
    if has("slope") {
        if clean_args.len() >= 4 {
            return finish("return ({d} - {b}) / ({c} - {a}) if {c} != {a} else float('inf')", 4, &[]);
        }
        return finish("return ({b}[1] - {a}[1]) / ({b}[0] - {a}[0]) if {b}[0] != {a}[0] else float('inf')", 2, &[]);
    }
    go!(any(&["polygon area", "area of polygon", "shoelace"]), 1, r#"_total = 0
_n = len({a})
for _i in range(_n):
    _x1, _y1 = {a}[_i]
    _x2, _y2 = {a}[(_i + 1) % _n]
    _total += _x1 * _y2 - _x2 * _y1
return abs(_total) / 2"#);
    go!(has("centroid"), 1, r#"if not {a}:
    return (0.0, 0.0)
return (sum(_p[0] for _p in {a}) / len({a}), sum(_p[1] for _p in {a}) / len({a}))"#);
    go!(any(&["point in circle", "inside circle", "within circle"]), 3, r#"import math
return math.dist({a}, {b}) <= {c}"#);
    go!(any(&["point in rectangle", "inside rectangle"]), 3,
        "return min({b}[0], {c}[0]) <= {a}[0] <= max({b}[0], {c}[0]) and min({b}[1], {c}[1]) <= {a}[1] <= max({b}[1], {c}[1])");
    go!(any(&["angle between vectors", "angle between"]), 2, r#"import math
_dot = sum(_x * _y for _x, _y in zip({a}, {b}))
_norms = math.sqrt(sum(_x * _x for _x in {a})) * math.sqrt(sum(_y * _y for _y in {b}))
if _norms == 0:
    return 0.0
return math.degrees(math.acos(max(-1.0, min(1.0, _dot / _norms))))"#);
    go!(has("dot product"), 2, "return sum(_x * _y for _x, _y in zip({a}, {b}))");
    go!(has("cross product"), 2, r#"if len({a}) == 2 and len({b}) == 2:
    return {a}[0] * {b}[1] - {a}[1] * {b}[0]
return ({a}[1] * {b}[2] - {a}[2] * {b}[1], {a}[2] * {b}[0] - {a}[0] * {b}[2], {a}[0] * {b}[1] - {a}[1] * {b}[0])"#);
    go!(any(&["vector magnitude", "magnitude of vector", "vector length",
              "norm of vector"]), 1,
        "import math\nreturn math.sqrt(sum(_x * _x for _x in {a}))");
    go!(any(&["normalize vector", "unit vector"]), 1, r#"import math
_norm = math.sqrt(sum(_x * _x for _x in {a}))
return tuple(_x / _norm for _x in {a}) if _norm else tuple(0.0 for _x in {a})"#);
    go!(any(&["add vectors", "vector addition"]), 2,
        "return tuple(_x + _y for _x, _y in zip({a}, {b}))");
    go!(any(&["subtract vectors", "vector subtraction"]), 2,
        "return tuple(_x - _y for _x, _y in zip({a}, {b}))");

    // ================= conversions / finance / physics =================
    go!(any(&["celsius to fahrenheit", "c to f", "centigrade to fahrenheit"]), 1,
        "return {a} * 9 / 5 + 32");
    go!(any(&["fahrenheit to celsius", "f to c"]), 1, "return ({a} - 32) * 5 / 9");
    go!(any(&["celsius to kelvin", "c to k"]), 1, "return {a} + 273.15");
    go!(any(&["kelvin to celsius", "k to c"]), 1, "return {a} - 273.15");
    go!(any(&["fahrenheit to kelvin", "f to k"]), 1,
        "return ({a} - 32) * 5 / 9 + 273.15");
    go!(any(&["km to miles", "kilometers to miles", "kilometres to miles"]), 1,
        "return {a} * 0.621371192237334");
    go!(any(&["miles to km", "miles to kilometers", "miles to kilometres"]), 1,
        "return {a} * 1.609344");
    go!(any(&["meters to feet", "metres to feet", "m to ft"]), 1,
        "return {a} * 3.280839895013123");
    go!(any(&["feet to meters", "feet to metres", "ft to m"]), 1,
        "return {a} * 0.3048");
    go!(any(&["inches to cm", "inches to centimeters", "inches to centimetres"]), 1,
        "return {a} * 2.54");
    go!(any(&["cm to inches", "centimeters to inches", "centimetres to inches"]), 1,
        "return {a} / 2.54");
    go!(any(&["kg to pounds", "kilograms to pounds", "kg to lb", "kg to lbs"]), 1,
        "return {a} * 2.2046226218487757");
    go!(any(&["pounds to kg", "lb to kg", "lbs to kg"]), 1,
        "return {a} * 0.45359237");
    go!(any(&["degrees to radians", "deg to rad"]), 1,
        "import math\nreturn math.radians({a})");
    go!(any(&["radians to degrees", "rad to deg"]), 1,
        "import math\nreturn math.degrees({a})");
    go!(any(&["liters to gallons", "litres to gallons"]), 1,
        "return {a} * 0.26417205235814845");
    go!(any(&["gallons to liters", "gallons to litres"]), 1,
        "return {a} * 3.785411784");
    go!(any(&["mph to kmh", "mph to km h", "miles per hour to kilometers"]), 1,
        "return {a} * 1.609344");
    go!(any(&["kmh to mph", "km h to mph"]), 1, "return {a} / 1.609344");

    if any(&["simple interest"]) {
        if has("percent") {
            return finish("return {a} * {b} * {c} / 100", 3, &[]);
        }
        return finish("return {a} * {b} * {c}", 3, &[]);
    }
    if any(&["compound interest", "compound amount"]) {
        if has("percent") {
            return finish("return {a} * (1 + {b} / 100) ** {c} - {a}", 3, &[]);
        }
        return finish("return {a} * (1 + {b}) ** {c} - {a}", 3, &[]);
    }
    go!(any(&["discount price", "price after discount", "sale price",
              "discounted price"]), 2, "return {a} * (1 - {b} / 100)");
    go!(any(&["discount amount", "amount of discount"]), 2, "return {a} * {b} / 100");
    go!(any(&["tip amount", "calculate tip", "tip total"]) && !has("total"), 2,
        "return {a} * {b} / 100");
    go!(any(&["total with tip", "bill with tip", "tip total"]), 2,
        "return {a} * (1 + {b} / 100)");
    go!(any(&["split bill", "split the bill", "per person"]), 2,
        "return {a} / {b} if {b} else 0");
    go!(any(&["tax amount", "sales tax"]), 2, "return {a} * {b} / 100");
    go!(any(&["total with tax", "price with tax"]), 2, "return {a} * (1 + {b} / 100)");
    go!(any(&["percent change", "percentage change", "percent increase",
              "percent decrease", "percentage increase"]), 2,
        "return ({b} - {a}) / {a} * 100 if {a} else 0");
    go!(any(&["percentage of", "percent of", "what percent"]), 2,
        "return {a} / {b} * 100 if {b} else 0");
    go!(any(&["bmi category", "bmi classification"]), 2, r#"_bmi = {a} / {b} ** 2
if _bmi < 18.5:
    return 'Underweight'
if _bmi < 25:
    return 'Normal'
if _bmi < 30:
    return 'Overweight'
return 'Obese'"#);
    go!(any(&["body mass index", "bmi"]), 2, "return {a} / {b} ** 2");
    go!(any(&["kinetic energy"]), 2, "return 0.5 * {a} * {b} ** 2");
    go!(any(&["potential energy"]), 2, "return {a} * 9.8 * {b}");
    go!(any(&["force"]) && any(&["mass", "acceleration", "newton"]), 2,
        "return {a} * {b}");
    go!(has("density"), 2, "return {a} / {b} if {b} else 0");
    go!(has("pressure") && any(&["force", "area"]), 2, "return {a} / {b} if {b} else 0");
    go!(any(&["voltage"]) && any(&["current", "resistance", "ohm"]), 2, "return {a} * {b}");
    go!(any(&["average speed", "calculate speed", "speed from"]), 2,
        "return {a} / {b} if {b} else 0");
    go!(any(&["distance travelled", "distance traveled"]) && has("speed"), 2,
        "return {a} * {b}");

    // ================= strings =================
    go!(any(&["caesar", "shift cipher"]) || (has("shift") && has("letters")), 2, r#"_out = []
for _ch in str({a}):
    if _ch.isalpha():
        _base = 'A' if _ch.isupper() else 'a'
        _out.append(chr((ord(_ch) - ord(_base) + {b}) % 26 + ord(_base)))
    else:
        _out.append(_ch)
return ''.join(_out)"#);
    go!(has("rot13") || has("rot 13"), 1,
        "import codecs\nreturn codecs.decode(str({a}), 'rot_13')");
    go!(any(&["run length encoding", "run length encode", "compress string",
              "string compression"]), 1, r#"_s = str({a})
if not _s:
    return ''
_out, _count = [], 1
for _i in range(1, len(_s)):
    if _s[_i] == _s[_i - 1]:
        _count += 1
    else:
        _out.append(_s[_i - 1] + str(_count))
        _count = 1
_out.append(_s[-1] + str(_count))
return ''.join(_out)"#);
    go!(any(&["run length decoding", "run length decode", "decompress string"]), 1, r#"import re
return ''.join(_ch * int(_n) for _ch, _n in re.findall(r'(.)(\d+)', str({a})))"#);
    go!(any(&["camel to snake", "camelcase to snake", "camel case to snake"]), 1, r#"import re
_s = re.sub(r'(.)([A-Z][a-z]+)', r'\1_\2', str({a}))
return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', _s).lower()"#);
    go!(any(&["snake to camel", "snake case to camel"]), 1, r#"_parts = str({a}).split('_')
return _parts[0].lower() + ''.join(_p.title() for _p in _parts[1:]) if _parts else ''"#);
    go!(any(&["snake to pascal", "to pascal case", "pascal case"]), 1,
        "return ''.join(_p.title() for _p in str({a}).replace('-', '_').split('_') if _p)");
    go!(any(&["to kebab", "kebab case"]), 1, r#"import re
_s = re.sub(r'([a-z0-9])([A-Z])', r'\1-\2', str({a}).replace('_', ' '))
return '-'.join(_s.lower().split())"#);
    go!(any(&["slugify", "url slug", "make slug"]), 1, r#"import re
return re.sub(r'[^a-z0-9]+', '-', str({a}).lower()).strip('-')"#);
    go!(any(&["acronym", "initials of", "initial letters"]), 1,
        "return ''.join(_w[0].upper() for _w in str({a}).split() if _w and _w[0].isalpha())");
    go!(any(&["hamming distance"]), 2,
        "return sum(_x != _y for _x, _y in zip(str({a}), str({b}))) + abs(len(str({a})) - len(str({b})))");
    go!(any(&["jaccard"]), 2, r#"_x, _y = set({a}), set({b})
return len(_x & _y) / len(_x | _y) if _x | _y else 1.0"#);
    go!(any(&["common prefix", "longest common prefix"]), 1, r#"import os
return os.path.commonprefix([str(_s) for _s in {a}]) if {a} else ''"#);
    go!(any(&["common suffix", "longest common suffix"]), 1, r#"import os
_rev = [str(_s)[::-1] for _s in {a}]
return os.path.commonprefix(_rev)[::-1] if _rev else ''"#);
    go!(any(&["is subsequence", "subsequence of"]), 2, r#"_it = iter(str({b}))
return all(_ch in _it for _ch in str({a}))"#);
    go!(any(&["first non repeating", "first nonrepeating", "first unique character",
              "first non repeated"]), 1, r#"from collections import Counter
_counts = Counter(str({a}))
for _ch in str({a}):
    if _counts[_ch] == 1:
        return _ch
return ''"#);
    go!(any(&["first repeating", "first repeated character"]), 1, r#"_seen = set()
for _ch in str({a}):
    if _ch in _seen:
        return _ch
    _seen.add(_ch)
return ''"#);
    go!(any(&["most common character", "most frequent character",
              "commonest character"]), 1, r#"from collections import Counter
return Counter(str({a})).most_common(1)[0][0] if {a} else ''"#);
    go!(any(&["character frequency", "frequency of characters",
              "count each character", "char frequency"]), 1,
        "from collections import Counter\nreturn dict(Counter(str({a})))");
    go!(any(&["word frequency", "frequency of words", "count each word",
              "word frequencies"]), 1, r#"from collections import Counter
return dict(Counter(str({a}).lower().split()))"#);
    go!(any(&["most common word", "most frequent word"]), 1, r#"from collections import Counter
_words = str({a}).lower().split()
return Counter(_words).most_common(1)[0][0] if _words else ''"#);
    go!(has("anagram"), 2, r#"import re
_clean = lambda _s: sorted(re.sub(r'[^a-z0-9]', '', str(_s).lower()))
return _clean({a}) == _clean({b})"#);
    go!(has("pangram"), 1,
        "return set('abcdefghijklmnopqrstuvwxyz') <= set(str({a}).lower())");
    go!(has("isogram"), 1, r#"_letters = [c for c in str({a}).lower() if c.isalpha()]
return len(_letters) == len(set(_letters))"#);
    if pre("palindrom") {
        if any(&["ignore", "alphanumeric", "punctuation", "spaces", "case"]) {
            return finish(r#"import re
_s = re.sub(r'[^a-z0-9]', '', str({a}).lower())
return _s == _s[::-1]"#, 1, &[]);
        }
        if any(&["number", "integer", "numeric"]) {
            return finish("_s = str(abs({a}))\nreturn _s == _s[::-1]", 1, &[]);
        }
        return finish("_s = str({a})\nreturn _s == _s[::-1]", 1, &[]);
    }
    go!(any(&["reverse words", "words reversed", "reverse word order",
              "reverse the words"]), 1,
        "return ' '.join(str({a}).split()[::-1])");
    go!(any(&["reverse each word", "reverse every word"]), 1,
        "return ' '.join(_w[::-1] for _w in str({a}).split())");
    go!(any(&["count vowels", "number of vowels", "how many vowels"]), 1,
        "return sum(1 for _c in str({a}).lower() if _c in 'aeiou')");
    go!(any(&["count consonants", "number of consonants"]), 1,
        "return sum(1 for _c in str({a}).lower() if _c.isalpha() and _c not in 'aeiou')");
    go!(any(&["count words", "number of words", "how many words", "word count"]), 1,
        "return len(str({a}).split())");
    go!(any(&["count sentences", "number of sentences"]), 1, r#"import re
return len([_s for _s in re.split(r'[.!?]+', str({a})) if _s.strip()])"#);
    go!(any(&["count digits", "number of digits", "how many digits"]), 1,
        "return sum(1 for _c in str({a}) if _c.isdigit())");
    go!(any(&["count letters", "number of letters", "alphabetic characters"]), 1,
        "return sum(1 for _c in str({a}) if _c.isalpha())");
    go!(any(&["count uppercase", "uppercase letters", "capital letters count"]), 1,
        "return sum(1 for _c in str({a}) if _c.isupper())");
    go!(any(&["count lowercase", "lowercase letters count"]), 1,
        "return sum(1 for _c in str({a}) if _c.islower())");
    go!(any(&["count spaces", "number of spaces", "how many spaces"]), 1,
        "return str({a}).count(' ')");
    go!(any(&["count occurrences", "occurrences of", "how many times"])
        && any(&["substring", "string", "character", "char", "word"]), 2,
        "return str({a}).count(str({b}))");
    go!(any(&["remove vowels", "strip vowels", "without vowels"]), 1,
        "return ''.join(_c for _c in str({a}) if _c.lower() not in 'aeiou')");
    go!(any(&["remove spaces", "strip spaces", "without spaces",
              "remove all spaces", "remove whitespace"]), 1,
        "return ''.join(str({a}).split())");
    go!(any(&["remove punctuation", "strip punctuation"]), 1, r#"import string
return str({a}).translate(str.maketrans('', '', string.punctuation))"#);
    go!(any(&["remove digits", "strip digits", "without digits"]), 1,
        "return ''.join(_c for _c in str({a}) if not _c.isdigit())");
    go!(any(&["keep digits", "only digits", "digits only", "extract digits"]), 1,
        "return ''.join(_c for _c in str({a}) if _c.isdigit())");
    go!(any(&["remove duplicate characters", "unique characters",
              "deduplicate characters", "distinct characters"]), 1, r#"_seen, _out = set(), []
for _c in str({a}):
    if _c not in _seen:
        _seen.add(_c)
        _out.append(_c)
return ''.join(_out)"#);
    go!(any(&["remove consecutive duplicates", "collapse duplicates",
              "remove repeated characters"]), 1, r#"_out = []
for _c in str({a}):
    if not _out or _out[-1] != _c:
        _out.append(_c)
return ''.join(_out)"#);
    go!(any(&["duplicate each character", "double each character",
              "repeat each character"]), 1,
        "return ''.join(_c * 2 for _c in str({a}))");
    go!(any(&["alternating case", "alternate case"]), 1,
        "return ''.join(_c.upper() if _i % 2 == 0 else _c.lower() for _i, _c in enumerate(str({a})))");
    go!(any(&["swap case", "flip case", "invert case"]), 1, "return str({a}).swapcase()");
    go!(any(&["title case", "capitalize each word", "capitalise each word"]), 1,
        "return ' '.join(_w[:1].upper() + _w[1:].lower() for _w in str({a}).split())");
    go!(any(&["sentence case", "capitalize first letter",
              "capitalise first letter"]), 1,
        "_s = str({a})\nreturn _s[:1].upper() + _s[1:] if _s else _s");
    go!(any(&["longest word", "largest word"]), 1, r#"_words = str({a}).split() if isinstance({a}, str) else list({a})
return max(_words, key=len) if _words else ''"#);
    go!(any(&["shortest word", "smallest word"]), 1, r#"_words = str({a}).split() if isinstance({a}, str) else list({a})
return min(_words, key=len) if _words else ''"#);
    go!(any(&["words longer than", "words with length greater",
              "filter words by length"]), 2,
        "_words = {a}.split() if isinstance({a}, str) else list({a})\nreturn [_w for _w in _words if len(_w) > {b}]");
    go!(any(&["last word"]), 1, r#"_words = str({a}).split()
return _words[-1] if _words else ''"#);
    go!(any(&["first word"]), 1, r#"_words = str({a}).split()
return _words[0] if _words else ''"#);
    go!(any(&["length of last word", "last word length"]), 1, r#"_words = str({a}).split()
return len(_words[-1]) if _words else 0"#);
    go!(any(&["sort characters", "sorted characters", "sort letters"]), 1,
        "return ''.join(sorted(str({a})))");
    go!(any(&["sort words"]) && any(&["length", "longest"])
        && any(&["sentence", "string", "text"]), 1,
        "return sorted(str({a}).split(), key=len)");
    go!(any(&["sort words", "words alphabetically", "alphabetical order"]), 1, r#"_words = {a}.split() if isinstance({a}, str) else list({a})
return sorted(_words)"#);
    go!(any(&["starts with", "startswith", "has prefix"]), 2,
        "return str({a}).startswith(str({b}))");
    go!(any(&["ends with", "endswith", "has suffix"]), 2,
        "return str({a}).endswith(str({b}))");
    go!(any(&["contains substring", "substring in", "string contains"]), 2,
        "return str({b}) in str({a})");
    go!(any(&["index of substring", "find substring", "position of substring"]), 2,
        "return str({a}).find(str({b}))");
    go!(any(&["replace all", "replace substring", "replace occurrences"]), 3,
        "return str({a}).replace(str({b}), str({c}))");
    go!(any(&["remove substring", "delete substring"]), 2,
        "return str({a}).replace(str({b}), '')");
    go!(any(&["remove character at", "delete character at", "remove nth character"]), 2,
        "_s = str({a})\nreturn _s[:{b}] + _s[{b} + 1:]");
    if any(&["repeat string", "string repeated", "repeat the string"]) {
        let (s, n) = swap2(&["str", "text", "word"], &["count", "times", "repeat"]);
        return finish("return str({a}) * {b}", 2, &[s, n]);
    }
    go!(any(&["is uppercase", "all uppercase", "string uppercase"]), 1,
        "return str({a}).isupper()");
    go!(any(&["is lowercase", "all lowercase", "string lowercase"]), 1,
        "return str({a}).islower()");
    go!(any(&["is alphabetic", "all letters", "only letters", "is alpha"]), 1,
        "return str({a}).isalpha()");
    go!(any(&["is alphanumeric", "alphanumeric string"]), 1,
        "return str({a}).isalnum()");
    go!(any(&["is digit", "all digits", "only digits check"]), 1,
        "return str({a}).isdigit()");
    go!(any(&["strip whitespace", "trim string", "trim whitespace",
              "strip string"]), 1, "return str({a}).strip()");
    go!(any(&["split into words", "split string", "split by space",
              "words of"]), 1, "return str({a}).split()");
    if any(&["split by", "split on", "split using"]) && clean_args.len() >= 2 {
        return finish("return str({a}).split(str({b}))", 2, &[]);
    }
    if any(&["join with", "join strings with", "join using"]) {
        let (items, sep) = swap2(&["list", "words", "strings", "items"],
                                 &["sep", "separator", "delimiter"]);
        return finish("return str({b}).join(str(_x) for _x in {a})", 2, &[items, sep]);
    }
    go!(any(&["join strings", "concatenate strings", "join list",
              "concatenate list", "join words"]), 1,
        "return ''.join(str(_x) for _x in {a})");
    go!(any(&["center string", "centre string", "pad string"]), 2,
        "return str({a}).center({b})");
    go!(pre("recurs") && has("reverse"), 1,
        "_s = str({a})\nreturn _s if len(_s) <= 1 else {name}(_s[1:]) + _s[0]");
    go!(any(&["reverse string", "string reversed", "reverse the string",
              "reversed string"]), 1, "return str({a})[::-1]");

    // ================= lists / sets / dicts =================
    if any(&["two sum", "pair sum", "pair that sums", "two numbers sum",
             "indices that add", "pair adds up"]) {
        let (nums, target) = swap2(&["num", "arr", "list", "items"],
                                   &["target", "goal", "sum"]);
        if any(&["exist", "whether", "check", "is there", "can"]) && !has("indices")
            && !has("index") {
            return finish(r#"_seen = set()
for _v in {a}:
    if {b} - _v in _seen:
        return True
    _seen.add(_v)
return False"#, 2, &[nums, target]);
        }
        return finish(r#"_seen = {}
for _i, _v in enumerate({a}):
    if {b} - _v in _seen:
        return [_seen[{b} - _v], _i]
    _seen[_v] = _i
return []"#, 2, &[nums, target]);
    }
    go!(any(&["three sum", "triplets sum", "triplets that sum"]), 1, r#"_nums = sorted({a})
_out = []
for _i in range(len(_nums) - 2):
    if _i and _nums[_i] == _nums[_i - 1]:
        continue
    _lo, _hi = _i + 1, len(_nums) - 1
    while _lo < _hi:
        _total = _nums[_i] + _nums[_lo] + _nums[_hi]
        if _total == 0:
            _out.append([_nums[_i], _nums[_lo], _nums[_hi]])
            _lo, _hi = _lo + 1, _hi - 1
            while _lo < _hi and _nums[_lo] == _nums[_lo - 1]:
                _lo += 1
            while _lo < _hi and _nums[_hi] == _nums[_hi + 1]:
                _hi -= 1
        elif _total < 0:
            _lo += 1
        else:
            _hi -= 1
return _out"#);
    go!(any(&["majority element", "majority vote"]), 1, r#"_candidate, _count = None, 0
for _v in {a}:
    if _count == 0:
        _candidate, _count = _v, 1
    elif _v == _candidate:
        _count += 1
    else:
        _count -= 1
return _candidate if list({a}).count(_candidate) > len({a}) // 2 else None"#);
    go!(any(&["single number", "element appearing once", "appears once",
              "only once while others twice", "unique element others twice"]), 1, r#"_result = 0
for _v in {a}:
    _result ^= _v
return _result"#);
    // Missing-number convention is ambiguous (0..n vs 1..n+1); the
    // presence of 0 in the data disambiguates all but the missing-0
    // case, which is indistinguishable from 1-based input.
    go!(any(&["missing number", "missing element", "find missing"]), 1, r#"if 0 in {a}:
    return len({a}) * (len({a}) + 1) // 2 - sum({a})
return (len({a}) + 1) * (len({a}) + 2) // 2 - sum({a})"#);
    go!(any(&["find duplicates", "duplicate elements", "duplicates in list",
              "repeated elements"]), 1, r#"from collections import Counter
return sorted(_v for _v, _c in Counter({a}).items() if _c > 1)"#);
    go!(any(&["has duplicates", "contains duplicates", "any duplicates",
              "duplicate exists"]), 1, "return len(set({a})) != len(list({a}))");
    go!(any(&["most common element", "most frequent element", "mode of list",
              "commonest element"]), 1, r#"from collections import Counter
return Counter({a}).most_common(1)[0][0] if {a} else None"#);
    go!(any(&["least common element", "least frequent element"]), 1, r#"from collections import Counter
return Counter({a}).most_common()[-1][0] if {a} else None"#);
    go!(any(&["frequency count", "count frequencies", "element frequencies",
              "frequency of elements", "count each element", "occurrences of each"]), 1,
        "from collections import Counter\nreturn dict(Counter({a}))");
    if any(&["chunk", "batches of", "groups of", "split into chunks",
             "divide into groups"]) && !has("string") {
        let (items, size) = swap2(&["list", "arr", "items", "nums"],
                                  &["size", "chunk", "batch", "n", "k"]);
        return finish("return [list({a}[_i:_i + {b}]) for _i in range(0, len({a}), {b})] if {b} > 0 else []",
                      2, &[items, size]);
    }
    if any(&["rotate list", "rotate array", "circular shift", "rotate left",
             "rotate right", "rotation of list"]) {
        let (items, k) = swap2(&["list", "arr", "nums", "items"], &["k", "shift", "steps", "positions"]);
        if has("right") {
            return finish(r#"if not {a}:
    return []
_k = {b} % len({a})
return list({a}[-_k:]) + list({a}[:-_k]) if _k else list({a})"#, 2, &[items, k]);
        }
        return finish(r#"if not {a}:
    return []
_k = {b} % len({a})
return list({a}[_k:]) + list({a}[:_k])"#, 2, &[items, k]);
    }
    go!(any(&["flatten deeply", "deep flatten", "fully flatten",
              "flatten nested"]), 1, r#"_out = []
def _walk(_items):
    for _v in _items:
        if isinstance(_v, (list, tuple)):
            _walk(_v)
        else:
            _out.append(_v)
_walk({a})
return _out"#);
    go!(pre("flatten"), 1, r#"_out = []
for _v in {a}:
    if isinstance(_v, (list, tuple)):
        _out.extend(_v)
    else:
        _out.append(_v)
return _out"#);
    go!(any(&["cumulative sum", "running total", "prefix sums",
              "cumulative sums"]), 1, r#"_out, _total = [], 0
for _v in {a}:
    _total += _v
    _out.append(_total)
return _out"#);
    go!(any(&["cumulative product", "running product"]), 1, r#"_out, _total = [], 1
for _v in {a}:
    _total *= _v
    _out.append(_total)
return _out"#);
    go!(any(&["cumulative maximum", "running maximum", "cumulative max"]), 1, r#"_out, _best = [], None
for _v in {a}:
    _best = _v if _best is None else max(_best, _v)
    _out.append(_best)
return _out"#);
    go!(any(&["cumulative minimum", "running minimum", "cumulative min"]), 1, r#"_out, _best = [], None
for _v in {a}:
    _best = _v if _best is None else min(_best, _v)
    _out.append(_best)
return _out"#);
    go!(any(&["adjacent differences", "differences between consecutive",
              "consecutive differences", "pairwise differences"]), 1,
        "return [{a}[_i + 1] - {a}[_i] for _i in range(len({a}) - 1)]");
    go!(any(&["adjacent sums", "pairwise sums", "sums of consecutive"]), 1,
        "return [{a}[_i] + {a}[_i + 1] for _i in range(len({a}) - 1)]");
    if any(&["moving average", "sliding window average", "window average"]) {
        let (nums, k) = swap2(&["num", "arr", "list", "values"], &["window", "size", "k", "n"]);
        return finish("return [sum({a}[_i:_i + {b}]) / {b} for _i in range(len({a}) - {b} + 1)] if {b} > 0 else []",
                      2, &[nums, k]);
    }
    if any(&["sliding window maximum", "window maximum", "maximum of each window",
             "max in each window"]) {
        let (nums, k) = swap2(&["num", "arr", "list", "values"], &["window", "size", "k", "n"]);
        return finish("return [max({a}[_i:_i + {b}]) for _i in range(len({a}) - {b} + 1)] if {b} > 0 else []",
                      2, &[nums, k]);
    }
    if any(&["window sums", "sliding window sum", "sum of each window"]) {
        let (nums, k) = swap2(&["num", "arr", "list", "values"], &["window", "size", "k", "n"]);
        return finish("return [sum({a}[_i:_i + {b}]) for _i in range(len({a}) - {b} + 1)] if {b} > 0 else []",
                      2, &[nums, k]);
    }
    go!(any(&["merge sorted", "merge two sorted", "merged sorted"]), 2, r#"_i = _j = 0
_out = []
while _i < len({a}) and _j < len({b}):
    if {a}[_i] <= {b}[_j]:
        _out.append({a}[_i])
        _i += 1
    else:
        _out.append({b}[_j])
        _j += 1
return _out + list({a}[_i:]) + list({b}[_j:])"#);
    go!(any(&["interleave", "interleaving"]), 2, r#"_out = []
for _x, _y in zip({a}, {b}):
    _out.extend([_x, _y])
_out.extend(list({a}[len({b}):]) or list({b}[len({a}):]))
return _out"#);
    go!(any(&["elementwise addition", "add lists elementwise",
              "element wise addition", "add two lists"]), 2,
        "return [_x + _y for _x, _y in zip({a}, {b})]");
    go!(any(&["elementwise subtraction", "subtract lists"]), 2,
        "return [_x - _y for _x, _y in zip({a}, {b})]");
    go!(any(&["elementwise multiplication", "multiply lists elementwise"]), 2,
        "return [_x * _y for _x, _y in zip({a}, {b})]");
    go!(any(&["partition even odd", "separate even and odd",
              "split even odd"]), 1,
        "return ([_v for _v in {a} if _v % 2 == 0], [_v for _v in {a} if _v % 2])");
    go!(any(&["even numbers", "filter even", "only even"]), 1,
        "return [_v for _v in {a} if _v % 2 == 0]");
    go!(any(&["odd numbers", "filter odd", "only odd"]), 1,
        "return [_v for _v in {a} if _v % 2]");
    go!(any(&["positive numbers", "filter positive", "only positive"]), 1,
        "return [_v for _v in {a} if _v > 0]");
    go!(any(&["negative numbers", "filter negative", "only negative"]), 1,
        "return [_v for _v in {a} if _v < 0]");
    go!(any(&["non negative", "nonnegative numbers"]), 1,
        "return [_v for _v in {a} if _v >= 0]");
    if any(&["greater than", "above threshold", "exceeding"]) && has("filter")
        || any(&["filter greater", "values greater than", "elements greater than"]) {
        let (items, limit) = swap2(&["list", "arr", "nums", "values"],
                                   &["threshold", "limit", "value", "min"]);
        return finish("return [_v for _v in {a} if _v > {b}]", 2, &[items, limit]);
    }
    if any(&["less than", "below threshold"]) && has("filter")
        || any(&["filter less", "values less than", "elements less than"]) {
        let (items, limit) = swap2(&["list", "arr", "nums", "values"],
                                   &["threshold", "limit", "value", "max"]);
        return finish("return [_v for _v in {a} if _v < {b}]", 2, &[items, limit]);
    }
    go!(any(&["divisible by"]) && any(&["filter", "numbers", "elements", "list"]), 2,
        "return [_v for _v in {a} if _v % {b} == 0]");
    go!(any(&["squares of", "square each", "squared list", "list of squares"]), 1,
        "return [_v * _v for _v in {a}]");
    go!(any(&["cubes of", "cube each", "list of cubes"]), 1,
        "return [_v ** 3 for _v in {a}]");
    go!(any(&["absolute values", "abs of each", "absolute value of each"]), 1,
        "return [abs(_v) for _v in {a}]");
    go!(any(&["scale list", "multiply each element", "multiply list by"]), 2,
        "return [_v * {b} for _v in {a}]");
    go!(any(&["normalize list", "min max normalize", "minmax"]), 1, r#"if not {a}:
    return []
_lo, _hi = min({a}), max({a})
return [(_v - _lo) / (_hi - _lo) if _hi != _lo else 0.0 for _v in {a}]"#);
    go!(any(&["clamp list", "clamp values", "clamp each"]), 3,
        "return [max({b}, min({c}, _v)) for _v in {a}]");
    go!(any(&["round each", "round list", "rounded values"]), 1,
        "return [round(_v) for _v in {a}]");
    go!(any(&["is sorted", "sorted ascending check", "check sorted",
              "in ascending order"]), 1,
        "return all({a}[_i] <= {a}[_i + 1] for _i in range(len({a}) - 1))");
    go!(any(&["strictly increasing"]), 1,
        "return all({a}[_i] < {a}[_i + 1] for _i in range(len({a}) - 1))");
    go!(any(&["strictly decreasing"]), 1,
        "return all({a}[_i] > {a}[_i + 1] for _i in range(len({a}) - 1))");
    go!(any(&["is descending", "descending order check"]), 1,
        "return all({a}[_i] >= {a}[_i + 1] for _i in range(len({a}) - 1))");
    go!(any(&["all positive", "every positive"]), 1, "return all(_v > 0 for _v in {a})");
    go!(any(&["any positive", "some positive"]), 1, "return any(_v > 0 for _v in {a})");
    go!(any(&["all even"]), 1, "return all(_v % 2 == 0 for _v in {a})");
    go!(any(&["any even"]), 1, "return any(_v % 2 == 0 for _v in {a})");
    go!(any(&["remove all occurrences", "remove every occurrence"]), 2,
        "return [_v for _v in {a} if _v != {b}]");
    go!(any(&["remove element", "delete element", "remove value"]), 2, r#"_out = list({a})
if {b} in _out:
    _out.remove({b})
return _out"#);
    go!(any(&["count occurrences in list", "occurrences in list",
              "how many times does", "count of element"]), 2,
        "return list({a}).count({b})");
    go!(any(&["first element", "head of list"]), 1,
        "return {a}[0] if {a} else None");
    go!(any(&["last element", "final element"]), 1,
        "return {a}[-1] if {a} else None");
    if any(&["first n", "take first", "first elements"]) {
        let (items, n) = swap2(&["list", "arr", "items", "nums"], &["n", "count", "k"]);
        return finish("return list({a}[:{b}])", 2, &[items, n]);
    }
    if any(&["last n", "take last", "last elements"]) {
        let (items, n) = swap2(&["list", "arr", "items", "nums"], &["n", "count", "k"]);
        return finish("return list({a}[-{b}:]) if {b} > 0 else []", 2, &[items, n]);
    }
    go!(any(&["inversions", "inversion count", "count inversions"]), 1, r#"_count = 0
for _i in range(len({a})):
    for _j in range(_i + 1, len({a})):
        if {a}[_i] > {a}[_j]:
            _count += 1
return _count"#);
    go!(any(&["closest pair", "minimum difference pair", "smallest difference",
              "min difference between"]), 1, r#"_s = sorted({a})
return min(_s[_i + 1] - _s[_i] for _i in range(len(_s) - 1)) if len(_s) > 1 else 0"#);
    go!(any(&["maximum difference", "max difference", "largest difference"]), 1,
        "return max({a}) - min({a}) if {a} else 0");
    go!(any(&["range of list", "range of values", "spread of"]), 1,
        "return max({a}) - min({a}) if {a} else 0");
    go!(any(&["closest to target", "closest value", "nearest value"]), 2,
        "return min({a}, key=lambda _v: abs(_v - {b})) if {a} else None");
    go!(any(&["sum of pairs", "all pairs", "pairs of elements"]), 1,
        "return [({a}[_i], {a}[_j]) for _i in range(len({a})) for _j in range(_i + 1, len({a}))]");
    go!(any(&["zip lists", "pair up", "pairs from two lists"]), 2,
        "return list(zip({a}, {b}))");
    go!(any(&["unzip", "transpose pairs"]), 1,
        "return tuple(list(_col) for _col in zip(*{a})) if {a} else ((), ())");
    go!(any(&["shuffle list", "shuffled list", "random order"]), 1, r#"import random
_out = list({a})
random.shuffle(_out)
return _out"#);
    go!(any(&["random choice", "pick random", "random element"]), 1,
        "import random\nreturn random.choice(list({a})) if {a} else None");
    go!(any(&["sample of", "random sample"]), 2,
        "import random\nreturn random.sample(list({a}), min({b}, len({a})))");

    // ---- set operations (sorted list unless a set is asked for)
    if any(&["intersection", "common elements", "elements in both"]) {
        if has("set") && !has("sorted") {
            return finish("return set({a}) & set({b})", 2, &[]);
        }
        return finish(r#"_result = set({a}) & set({b})
try:
    return sorted(_result)
except TypeError:
    return list(_result)"#, 2, &[]);
    }
    if any(&["union of", "set union", "elements in either", "union"]) {
        if has("set") && !has("sorted") {
            return finish("return set({a}) | set({b})", 2, &[]);
        }
        return finish(r#"_result = set({a}) | set({b})
try:
    return sorted(_result)
except TypeError:
    return list(_result)"#, 2, &[]);
    }
    if any(&["symmetric difference", "in either but not both"]) {
        if has("set") && !has("sorted") {
            return finish("return set({a}) ^ set({b})", 2, &[]);
        }
        return finish(r#"_result = set({a}) ^ set({b})
try:
    return sorted(_result)
except TypeError:
    return list(_result)"#, 2, &[]);
    }
    if any(&["set difference", "difference of sets", "elements only in first",
             "in first but not second", "not in second list"]) {
        if has("set") && !has("sorted") {
            return finish("return set({a}) - set({b})", 2, &[]);
        }
        return finish(r#"_result = set({a}) - set({b})
try:
    return sorted(_result)
except TypeError:
    return list(_result)"#, 2, &[]);
    }
    go!(any(&["is subset", "subset of"]), 2, "return set({a}) <= set({b})");
    go!(any(&["is superset", "superset of"]), 2, "return set({a}) >= set({b})");
    go!(any(&["disjoint", "no common elements"]), 2,
        "return set({a}).isdisjoint(set({b}))");
    go!(any(&["remove duplicates", "deduplicate", "unique elements",
              "distinct elements", "unique values"]) && any(&["sorted", "sort"]), 1,
        "return sorted(set({a}))");
    go!(any(&["remove duplicates", "deduplicate", "unique elements",
              "distinct elements", "unique values", "without duplicates"]), 1, r#"_seen, _out = set(), []
for _v in {a}:
    if _v not in _seen:
        _seen.add(_v)
        _out.append(_v)
return _out"#);
    go!(any(&["count distinct", "count unique", "number of distinct",
              "distinct count", "unique count"]), 1, "return len(set({a}))");

    // ---- dict operations
    go!(any(&["merge dictionaries", "merge dicts", "combine dictionaries",
              "merge two dict"]), 2, "return {**{a}, **{b}}");
    go!(any(&["invert dictionary", "invert dict", "swap keys and values",
              "reverse dictionary"]), 1, "return {_v: _k for _k, _v in {a}.items()}");
    go!(any(&["sort dictionary by value", "sort dict by value",
              "sorted by value"]), 1,
        "return dict(sorted({a}.items(), key=lambda _kv: _kv[1]))");
    go!(any(&["sort dictionary by key", "sort dict by key", "sorted by key"]), 1,
        "return dict(sorted({a}.items(), key=lambda _kv: _kv[0]))");
    go!(any(&["key with maximum value", "key with max value",
              "max key by value", "largest value key"]), 1,
        "return max({a}, key=lambda _k: {a}[_k]) if {a} else None");
    go!(any(&["key with minimum value", "key with min value",
              "min key by value", "smallest value key"]), 1,
        "return min({a}, key=lambda _k: {a}[_k]) if {a} else None");
    go!(any(&["sum of values", "sum dict values", "total of values"]), 1,
        "return sum({a}.values())");
    go!(any(&["average of values", "mean of values"]), 1,
        "return sum({a}.values()) / len({a}) if {a} else 0");
    go!(any(&["keys of", "dictionary keys", "dict keys", "list of keys"]), 1,
        "return list({a}.keys())");
    go!(any(&["values of", "dictionary values", "dict values",
              "list of values"]), 1, "return list({a}.values())");
    go!(any(&["remove key", "delete key"]), 2, r#"_out = dict({a})
_out.pop({b}, None)
return _out"#);
    go!(any(&["filter dictionary", "filter dict"]) && any(&["greater", "above"]), 2,
        "return {_k: _v for _k, _v in {a}.items() if _v > {b}}");
    go!(any(&["filter dictionary", "filter dict"]) && any(&["less", "below"]), 2,
        "return {_k: _v for _k, _v in {a}.items() if _v < {b}}");
    go!(any(&["remove none values", "drop none", "remove empty values"]), 1,
        "return {_k: _v for _k, _v in {a}.items() if _v is not None}");
    go!(any(&["group by length", "grouped by length"]) || (pre("group") && has("length")), 1, r#"_out = {}
for _v in {a}:
    _out.setdefault(len(_v), []).append(_v)
return _out"#);
    go!(any(&["group by first letter", "grouped by first letter",
              "group by initial"]) || (pre("group") && has("first letter")), 1, r#"_out = {}
for _v in {a}:
    if _v:
        _out.setdefault(str(_v)[0].lower(), []).append(_v)
return _out"#);
    go!(any(&["group by parity", "group even odd"]), 1, r#"_out = {'even': [], 'odd': []}
for _v in {a}:
    _out['even' if _v % 2 == 0 else 'odd'].append(_v)
return _out"#);
    go!(any(&["group by", "grouped by"]) && clean_args.len() >= 2, 2, r#"_out = {}
for _v in {a}:
    _out.setdefault({b}(_v), []).append(_v)
return _out"#);
    go!(any(&["dictionary from lists", "dict from lists", "zip to dict",
              "keys and values to dict"]), 2, "return dict(zip({a}, {b}))");
    go!(any(&["get with default", "safe get"]), 3, "return {a}.get({b}, {c})");

    // ================= math =================
    go!(any(&["sum of digits", "digit sum", "sum digits"]), 1,
        "return sum(int(_c) for _c in str(abs({a})))");
    go!(any(&["product of digits", "digit product", "multiply digits"]), 1, r#"_result = 1
for _c in str(abs({a})):
    _result *= int(_c)
return _result"#);
    go!(any(&["reverse number", "reverse digits", "reversed number"]), 1, r#"_sign = -1 if {a} < 0 else 1
return _sign * int(str(abs({a}))[:: -1])"#);
    go!(any(&["count digits of number", "number of digits in number",
              "digits in number"]), 1, "return len(str(abs({a})))");
    go!(any(&["digital root"]), 1, r#"_n = abs({a})
while _n >= 10:
    _n = sum(int(_c) for _c in str(_n))
return _n"#);
    go!(any(&["armstrong", "narcissistic"]), 1, r#"_digits = str(abs({a}))
return sum(int(_c) ** len(_digits) for _c in _digits) == {a}"#);
    go!(any(&["happy number", "is happy"]), 1, r#"_seen = set()
_n = {a}
while _n != 1 and _n not in _seen:
    _seen.add(_n)
    _n = sum(int(_c) ** 2 for _c in str(_n))
return _n == 1"#);
    go!(any(&["perfect number", "is perfect"]), 1,
        "return {a} > 1 and sum(_i for _i in range(1, {a}) if {a} % _i == 0) == {a}");
    go!(any(&["abundant number"]), 1,
        "return {a} > 1 and sum(_i for _i in range(1, {a}) if {a} % _i == 0) > {a}");
    go!(any(&["deficient number"]), 1,
        "return {a} > 1 and sum(_i for _i in range(1, {a}) if {a} % _i == 0) < {a}");
    go!(any(&["prime factors", "factorize", "factorise", "prime factorization"]), 1, r#"_out, _n, _d = [], abs({a}), 2
while _d * _d <= _n:
    while _n % _d == 0:
        _out.append(_d)
        _n //= _d
    _d += 1 if _d == 2 else 2
if _n > 1:
    _out.append(_n)
return _out"#);
    go!(any(&["all divisors", "divisors of", "factors of", "all factors"]), 1, r#"_out = []
for _i in range(1, int(abs({a}) ** 0.5) + 1):
    if {a} % _i == 0:
        _out.append(_i)
        if _i != abs({a}) // _i:
            _out.append(abs({a}) // _i)
return sorted(_out)"#);
    go!(any(&["count divisors", "number of divisors", "how many divisors"]), 1,
        "return sum(1 for _i in range(1, abs({a}) + 1) if {a} % _i == 0) if {a} else 0");
    go!(any(&["sum of divisors", "divisor sum"]), 1,
        "return sum(_i for _i in range(1, abs({a}) + 1) if {a} % _i == 0) if {a} else 0");
    go!(any(&["primes up to", "prime numbers up to", "list of primes",
              "primes below", "generate primes"]), 1, r#"if {a} < 2:
    return []
_sieve = [True] * ({a} + 1)
_sieve[0] = _sieve[1] = False
for _i in range(2, int({a} ** 0.5) + 1):
    if _sieve[_i]:
        for _j in range(_i * _i, {a} + 1, _i):
            _sieve[_j] = False
return [_i for _i, _ok in enumerate(_sieve) if _ok]"#);
    go!(any(&["count primes", "number of primes", "how many primes"]), 1, r#"if {a} < 2:
    return 0
_sieve = [True] * ({a} + 1)
_sieve[0] = _sieve[1] = False
for _i in range(2, int({a} ** 0.5) + 1):
    if _sieve[_i]:
        for _j in range(_i * _i, {a} + 1, _i):
            _sieve[_j] = False
return sum(_sieve)"#);
    go!(any(&["nth prime", "n th prime"]), 1, r#"def _is_prime(_n):
    return _n > 1 and all(_n % _i for _i in range(2, int(_n ** 0.5) + 1))
_count, _candidate = 0, 1
while _count < {a}:
    _candidate += 1
    if _is_prime(_candidate):
        _count += 1
return _candidate"#);
    go!(any(&["next prime", "prime after"]), 1, r#"_n = {a} + 1
while not (_n > 1 and all(_n % _i for _i in range(2, int(_n ** 0.5) + 1))):
    _n += 1
return _n"#);
    go!(any(&["is prime", "prime number check", "check prime", "prime or not"]), 1,
        "return {a} > 1 and all({a} % _i for _i in range(2, int({a} ** 0.5) + 1))");
    go!(any(&["is composite", "composite number"]), 1,
        "return {a} > 1 and any({a} % _i == 0 for _i in range(2, int({a} ** 0.5) + 1))");
    go!(any(&["greatest common divisor", "gcd"]) && any(&["list", "array", "all"]), 1,
        "import math\nreturn math.gcd(*{a}) if {a} else 0");
    go!(any(&["greatest common divisor", "gcd", "highest common factor", "hcf"]), 2,
        "import math\nreturn math.gcd({a}, {b})");
    go!(any(&["least common multiple", "lcm"]) && any(&["list", "array", "all"]), 1,
        "import math\nreturn math.lcm(*{a}) if {a} else 0");
    go!(any(&["least common multiple", "lcm"]), 2,
        "import math\nreturn math.lcm({a}, {b})");
    go!(any(&["trailing zeros"]) && has("factorial"), 1, r#"_count, _power = 0, 5
while _power <= {a}:
    _count += {a} // _power
    _power *= 5
return _count"#);
    go!(pre("recurs") && has("factorial"), 1,
        "return 1 if {a} <= 1 else {a} * {name}({a} - 1)");
    go!(has("factorial"), 1, r#"_result = 1
for _i in range(2, {a} + 1):
    _result *= _i
return _result"#);
    if any(&["fibonacci", "fib"]) {
        if any(&["list", "sequence", "series", "first", "generate"]) {
            return finish(r#"_out, _x, _y = [], 0, 1
for _ in range({a}):
    _out.append(_x)
    _x, _y = _y, _x + _y
return _out"#, 1, &[]);
        }
        if pre("recurs") {
            return finish("return {a} if {a} < 2 else {name}({a} - 1) + {name}({a} - 2)", 1, &[]);
        }
        return finish(r#"_x, _y = 0, 1
for _ in range({a}):
    _x, _y = _y, _x + _y
return _x"#, 1, &[]);
    }
    go!(has("collatz") && any(&["steps", "how many", "length", "number of"]), 1, r#"_steps, _n = 0, {a}
while _n != 1:
    _n = _n // 2 if _n % 2 == 0 else 3 * _n + 1
    _steps += 1
return _steps"#);
    go!(any(&["collatz sequence", "collatz"]), 1, r#"_out, _n = [{a}], {a}
while _n != 1:
    _n = _n // 2 if _n % 2 == 0 else 3 * _n + 1
    _out.append(_n)
return _out"#);
    go!(any(&["binomial coefficient", "n choose k", "combinations count",
              "number of combinations"]), 2,
        "import math\nreturn math.comb({a}, {b})");
    go!(any(&["permutations count", "number of permutations", "n permute"]), 2,
        "import math\nreturn math.perm({a}, {b})");
    go!(any(&["sum of first", "sum 1 to", "sum from 1", "triangular number"]), 1,
        "return {a} * ({a} + 1) // 2");
    go!(any(&["sum of squares of first", "sum of squares up to"]), 1,
        "return {a} * ({a} + 1) * (2 * {a} + 1) // 6");
    go!(any(&["arithmetic series", "arithmetic progression sum"]), 3,
        "return {c} * (2 * {a} + ({c} - 1) * {b}) // 2 if isinstance({a}, int) and isinstance({b}, int) else {c} * (2 * {a} + ({c} - 1) * {b}) / 2");
    go!(any(&["geometric series", "geometric progression sum"]), 3,
        "return {a} * {c} if {b} == 1 else {a} * ({b} ** {c} - 1) / ({b} - 1)");
    go!(any(&["to binary", "binary representation", "decimal to binary"]), 1,
        "return bin({a})[2:] if {a} >= 0 else '-' + bin(-{a})[2:]");
    go!(any(&["binary to decimal", "binary to int", "from binary"]), 1,
        "return int(str({a}), 2)");
    go!(any(&["to hexadecimal", "to hex", "decimal to hex"]), 1,
        "return hex({a})[2:] if {a} >= 0 else '-' + hex(-{a})[2:]");
    go!(any(&["hex to decimal", "hexadecimal to decimal", "from hex"]), 1,
        "return int(str({a}), 16)");
    go!(any(&["to octal", "decimal to octal"]), 1,
        "return oct({a})[2:] if {a} >= 0 else '-' + oct(-{a})[2:]");
    go!(any(&["count set bits", "set bits", "popcount", "number of 1 bits",
              "binary ones"]), 1, "return bin(abs({a})).count('1')");
    go!(any(&["power of two", "power of 2"]), 1,
        "return {a} > 0 and ({a} & ({a} - 1)) == 0");
    go!(any(&["power of three", "power of 3"]), 1, r#"if {a} <= 0:
    return False
while {a} % 3 == 0:
    {a} //= 3
return {a} == 1"#);
    go!(any(&["is perfect square", "perfect square", "square number"]), 1,
        "import math\n_root = math.isqrt({a}) if {a} >= 0 else -1\nreturn _root * _root == {a}");
    go!(any(&["is perfect cube", "perfect cube"]), 1, r#"_root = round(abs({a}) ** (1 / 3))
return any(_r ** 3 == {a} for _r in (_root - 1, _root, _root + 1))"#);
    go!(any(&["integer square root", "floor square root", "isqrt"]), 1,
        "import math\nreturn math.isqrt({a})");
    go!(any(&["quadratic roots", "roots of quadratic", "solve quadratic"]), 3, r#"import cmath, math
_disc = {b} ** 2 - 4 * {a} * {c}
if {a} == 0:
    return (-{c} / {b},) if {b} else ()
if _disc >= 0:
    _root = math.sqrt(_disc)
    return ((-{b} + _root) / (2 * {a}), (-{b} - _root) / (2 * {a}))
_root = cmath.sqrt(_disc)
return ((-{b} + _root) / (2 * {a}), (-{b} - _root) / (2 * {a}))"#);
    go!(has("discriminant"), 3, "return {b} ** 2 - 4 * {a} * {c}");
    go!(any(&["variance"]) && has("sample"), 1,
        "import statistics\nreturn statistics.variance({a}) if len({a}) > 1 else 0");
    go!(has("variance"), 1,
        "import statistics\nreturn statistics.pvariance({a}) if {a} else 0");
    go!(any(&["standard deviation", "stddev", "std dev"]) && has("sample"), 1,
        "import statistics\nreturn statistics.stdev({a}) if len({a}) > 1 else 0");
    go!(any(&["standard deviation", "stddev", "std dev"]), 1,
        "import statistics\nreturn statistics.pstdev({a}) if {a} else 0");
    go!(has("median"), 1, "import statistics\nreturn statistics.median({a}) if {a} else 0");
    go!(has("mode") && !has("most common"), 1,
        "import statistics\nreturn statistics.mode({a}) if {a} else None");
    go!(any(&["z scores", "zscores", "standardize list", "standardise list"]), 1, r#"import statistics
if not {a}:
    return []
_mean = statistics.fmean({a})
_sd = statistics.pstdev({a})
return [(_v - _mean) / _sd if _sd else 0.0 for _v in {a}]"#);
    go!(any(&["clamp value", "clamp number", "clamp between"]), 3,
        "return max({b}, min({c}, {a}))");
    go!(any(&["sign of", "signum"]), 1, "return ({a} > 0) - ({a} < 0)");
    go!(any(&["round to", "rounded to"]) && any(&["decimal", "places"]), 2,
        "return round({a}, {b})");
    go!(any(&["floor division", "integer division"]), 2, "return {a} // {b}");
    go!(has("floor") && !has("square"), 1, "import math\nreturn math.floor({a})");
    go!(has("ceiling") || has("ceil"), 1, "import math\nreturn math.ceil({a})");
    go!(any(&["log base", "logarithm base"]), 2,
        "import math\nreturn math.log({a}, {b})");
    go!(any(&["natural log", "ln of", "logarithm of"]), 1,
        "import math\nreturn math.log({a})");
    go!(any(&["square root", "sqrt"]), 1, "import math\nreturn math.sqrt({a})");
    go!(any(&["cube root", "cbrt"]), 1,
        "return {a} ** (1 / 3) if {a} >= 0 else -((-{a}) ** (1 / 3))");
    go!(pre("recurs") && any(&["power", "exponent"]), 2,
        "return 1 if {b} == 0 else {a} * {name}({a}, {b} - 1)");
    go!(any(&["raise to power", "to the power", "power of", "exponent"]), 2,
        "return {a} ** {b}");
    go!(any(&["is even", "even number check", "check even"]), 1, "return {a} % 2 == 0");
    go!(any(&["is odd", "odd number check", "check odd"]), 1, "return {a} % 2 != 0");
    go!(any(&["is divisible", "divisible check"]), 2, "return {a} % {b} == 0");
    go!(any(&["is multiple", "multiple of"]), 2, "return {b} != 0 and {a} % {b} == 0");
    go!(any(&["is positive", "positive check"]), 1, "return {a} > 0");
    go!(any(&["is negative", "negative check"]), 1, "return {a} < 0");
    go!(any(&["fizzbuzz list", "fizz buzz list", "fizzbuzz up to",
              "fizz buzz up to"]), 1,
        "return ['FizzBuzz' if _i % 15 == 0 else 'Fizz' if _i % 3 == 0 else 'Buzz' if _i % 5 == 0 else str(_i) for _i in range(1, {a} + 1)]");
    go!(pre("fizz"), 1,
        "return 'FizzBuzz' if {a} % 15 == 0 else 'Fizz' if {a} % 3 == 0 else 'Buzz' if {a} % 5 == 0 else str({a})");
    go!(any(&["letter grade", "grade from score", "grade for score", "calculate grade", "assign grade",
              "score to grade"]), 1, r#"if {a} >= 90:
    return 'A'
if {a} >= 80:
    return 'B'
if {a} >= 70:
    return 'C'
if {a} >= 60:
    return 'D'
return 'F'"#);
    go!(any(&["random integer", "random number between", "random int"]), 2,
        "import random\nreturn random.randint({a}, {b})");
    go!(any(&["swap values", "swap two", "swap numbers"]), 2, "return ({b}, {a})");
    go!(any(&["larger of two", "greater of two", "max of two",
              "maximum of two"]), 2, "return max({a}, {b})");
    go!(any(&["smaller of two", "lesser of two", "min of two",
              "minimum of two"]), 2, "return min({a}, {b})");
    go!(any(&["average of two", "mean of two"]), 2, "return ({a} + {b}) / 2");
    go!(any(&["sum of two", "add two numbers", "add numbers"]), 2, "return {a} + {b}");
    go!(any(&["difference of two", "subtract two numbers",
              "subtract numbers"]), 2, "return {a} - {b}");
    go!(any(&["product of two", "multiply two numbers",
              "multiply numbers"]), 2, "return {a} * {b}");
    go!(any(&["divide two numbers", "quotient of"]), 2,
        "return {a} / {b} if {b} else 0");
    go!(any(&["remainder of", "modulo of", "mod of"]), 2, "return {a} % {b}");

    // ================= sorting / searching =================
    go!(any(&["bubble sort", "bubblesort"]), 1, r#"_out = list({a})
for _i in range(len(_out)):
    _swapped = False
    for _j in range(len(_out) - 1 - _i):
        if _out[_j] > _out[_j + 1]:
            _out[_j], _out[_j + 1] = _out[_j + 1], _out[_j]
            _swapped = True
    if not _swapped:
        break
return _out"#);
    go!(any(&["insertion sort"]), 1, r#"_out = list({a})
for _i in range(1, len(_out)):
    _key, _j = _out[_i], _i - 1
    while _j >= 0 and _out[_j] > _key:
        _out[_j + 1] = _out[_j]
        _j -= 1
    _out[_j + 1] = _key
return _out"#);
    go!(any(&["selection sort"]), 1, r#"_out = list({a})
for _i in range(len(_out)):
    _min = min(range(_i, len(_out)), key=lambda _j: _out[_j])
    _out[_i], _out[_min] = _out[_min], _out[_i]
return _out"#);
    go!(any(&["merge sort", "mergesort"]), 1, r#"if len({a}) <= 1:
    return list({a})
_mid = len({a}) // 2
_left, _right = {name}({a}[:_mid]), {name}({a}[_mid:])
_out = []
while _left and _right:
    _out.append(_left.pop(0) if _left[0] <= _right[0] else _right.pop(0))
return _out + _left + _right"#);
    go!(any(&["quick sort", "quicksort"]), 1, r#"if len({a}) <= 1:
    return list({a})
_pivot = {a}[len({a}) // 2]
return {name}([_v for _v in {a} if _v < _pivot]) + [_v for _v in {a} if _v == _pivot] + {name}([_v for _v in {a} if _v > _pivot])"#);
    go!(any(&["heap sort", "heapsort"]), 1,
        "import heapq\n_heap = list({a})\nheapq.heapify(_heap)\nreturn [heapq.heappop(_heap) for _ in range(len(_heap))]");
    go!(any(&["counting sort"]), 1, r#"if not {a}:
    return []
_lo, _hi = min({a}), max({a})
_counts = [0] * (_hi - _lo + 1)
for _v in {a}:
    _counts[_v - _lo] += 1
return [_v + _lo for _v, _c in enumerate(_counts) for _ in range(_c)]"#);
    if any(&["binary search", "bisect search"]) {
        let (items, target) = swap2(&["arr", "list", "nums", "sorted"],
                                    &["target", "value", "key", "x"]);
        if pre("recurs") {
            return finish(r#"def _search(_lo, _hi):
    if _lo > _hi:
        return -1
    _mid = (_lo + _hi) // 2
    if {a}[_mid] == {b}:
        return _mid
    return _search(_lo, _mid - 1) if {a}[_mid] > {b} else _search(_mid + 1, _hi)
return _search(0, len({a}) - 1)"#, 2, &[items, target]);
        }
        return finish(r#"_lo, _hi = 0, len({a}) - 1
while _lo <= _hi:
    _mid = (_lo + _hi) // 2
    if {a}[_mid] == {b}:
        return _mid
    if {a}[_mid] < {b}:
        _lo = _mid + 1
    else:
        _hi = _mid - 1
return -1"#, 2, &[items, target]);
    }
    go!(any(&["first occurrence", "first position of", "leftmost"]), 2, r#"import bisect
_i = bisect.bisect_left({a}, {b})
return _i if _i < len({a}) and {a}[_i] == {b} else -1"#);
    go!(any(&["last occurrence", "last position of", "rightmost"]), 2, r#"import bisect
_i = bisect.bisect_right({a}, {b}) - 1
return _i if _i >= 0 and {a}[_i] == {b} else -1"#);
    go!(any(&["insertion point", "insert position", "lower bound",
              "where to insert"]), 2, "import bisect\nreturn bisect.bisect_left({a}, {b})");
    go!(has("upper bound"), 2, "import bisect\nreturn bisect.bisect_right({a}, {b})");
    go!(any(&["count in sorted", "occurrences in sorted"]), 2, r#"import bisect
return bisect.bisect_right({a}, {b}) - bisect.bisect_left({a}, {b})"#);
    go!(any(&["linear search", "sequential search"]), 2, r#"for _i, _v in enumerate({a}):
    if _v == {b}:
        return _i
return -1"#);
    go!(any(&["index of element", "find index", "position of element",
              "index of value"]), 2, r#"for _i, _v in enumerate({a}):
    if _v == {b}:
        return _i
return -1"#);
    go!(any(&["search rotated", "rotated sorted search",
              "search in rotated"]), 2, r#"_lo, _hi = 0, len({a}) - 1
while _lo <= _hi:
    _mid = (_lo + _hi) // 2
    if {a}[_mid] == {b}:
        return _mid
    if {a}[_lo] <= {a}[_mid]:
        if {a}[_lo] <= {b} < {a}[_mid]:
            _hi = _mid - 1
        else:
            _lo = _mid + 1
    elif {a}[_mid] < {b} <= {a}[_hi]:
        _lo = _mid + 1
    else:
        _hi = _mid - 1
return -1"#);
    go!(any(&["minimum in rotated", "min in rotated", "rotation pivot",
              "find pivot"]), 1, r#"_lo, _hi = 0, len({a}) - 1
while _lo < _hi:
    _mid = (_lo + _hi) // 2
    if {a}[_mid] > {a}[_hi]:
        _lo = _mid + 1
    else:
        _hi = _mid
return {a}[_lo] if {a} else None"#);
    go!(any(&["peak element", "find peak", "a peak"]), 1, r#"_lo, _hi = 0, len({a}) - 1
while _lo < _hi:
    _mid = (_lo + _hi) // 2
    if {a}[_mid] < {a}[_mid + 1]:
        _lo = _mid + 1
    else:
        _hi = _mid
return _lo"#);
    if any(&["kth largest", "k th largest"]) {
        let (items, k) = swap2(&["arr", "list", "nums"], &["k"]);
        return finish("return sorted({a}, reverse=True)[{b} - 1]", 2, &[items, k]);
    }
    if any(&["kth smallest", "k th smallest"]) {
        let (items, k) = swap2(&["arr", "list", "nums"], &["k"]);
        return finish("return sorted({a})[{b} - 1]", 2, &[items, k]);
    }
    if any(&["top k", "k largest", "largest k"]) {
        let (items, k) = swap2(&["arr", "list", "nums"], &["k", "count", "n"]);
        return finish("import heapq\nreturn heapq.nlargest({b}, {a})", 2, &[items, k]);
    }
    if any(&["bottom k", "k smallest", "smallest k"]) {
        let (items, k) = swap2(&["arr", "list", "nums"], &["k", "count", "n"]);
        return finish("import heapq\nreturn heapq.nsmallest({b}, {a})", 2, &[items, k]);
    }
    go!(any(&["second largest", "second maximum", "second biggest"]), 1, r#"_unique = sorted(set({a}))
return _unique[-2] if len(_unique) > 1 else (_unique[-1] if _unique else None)"#);
    go!(any(&["second smallest", "second minimum"]), 1, r#"_unique = sorted(set({a}))
return _unique[1] if len(_unique) > 1 else (_unique[0] if _unique else None)"#);
    go!(any(&["sort by length", "sorted by length", "length order"]) || (pre("sort") && has("length")), 1,
        "return sorted({a}, key=len)");
    go!(any(&["sort by absolute", "sorted by absolute", "absolute value order"]), 1,
        "return sorted({a}, key=abs)");
    go!(any(&["sort by second", "sorted by second", "second element order"]), 1,
        "return sorted({a}, key=lambda _x: _x[1])");
    go!(any(&["sort by first", "sorted by first", "first element order"]), 1,
        "return sorted({a}, key=lambda _x: _x[0])");
    go!(any(&["sort tuples", "sort pairs"]), 1, "return sorted({a})");
    go!(any(&["case insensitive sort", "sort ignoring case"]), 1,
        "return sorted({a}, key=lambda _s: str(_s).lower())");
    go!(any(&["sort descending", "descending order", "reverse sorted",
              "sorted descending", "largest to smallest"]), 1,
        "return sorted({a}, reverse=True)");
    go!(any(&["sort ascending", "ascending order", "sorted list",
              "sort list", "sort array", "sort numbers", "sort elements"]), 1,
        "return sorted({a})");
    go!(pre("sort") && any(&["list", "array", "numbers", "elements", "values"]), 1,
        "return sorted({a})");

    // ================= generic fallbacks (conservative) =================
    go!(any(&["sum of squares", "sum squares"]) && any(&["list", "array", "numbers", "elements"]), 1,
        "return sum(_v * _v for _v in {a})");
    go!(any(&["sum and product", "sum product"]), 1,
        "import math\nreturn (sum({a}), math.prod({a}) if {a} else 0)");
    go!(pre("recurs") && any(&["sum of list", "sum list"]), 1,
        "return 0 if not {a} else {a}[0] + {name}({a}[1:])");
    go!(any(&["sum of list", "sum list", "total of list", "sum of numbers",
              "sum of elements", "sum of array", "list sum", "array sum"]), 1,
        "return sum({a})");
    go!(any(&["product of list", "product of numbers", "product of elements",
              "list product", "multiply all", "product of array", "product list"]), 1,
        "import math\nreturn math.prod({a}) if {a} else 0");
    go!(any(&["average of list", "mean of list", "average of numbers",
              "mean of numbers", "list average", "average value", "average list", "mean list"]), 1,
        "return sum({a}) / len({a}) if {a} else 0");
    go!(any(&["maximum element", "largest element", "maximum value",
              "largest number", "max element", "biggest element",
              "maximum in list", "largest in list", "max value", "largest value"]), 1,
        "return max({a}) if {a} else None");
    go!(any(&["minimum element", "smallest element", "minimum value",
              "smallest number", "min element", "minimum in list",
              "smallest in list", "min value", "smallest value"]), 1, "return min({a}) if {a} else None");
    go!(any(&["maximum and minimum", "max and min", "largest and smallest"]), 1,
        "return (max({a}), min({a})) if {a} else (None, None)");
    go!(any(&["reverse list", "reverse array", "reversed list",
              "reverse the list", "list reversed"]), 1,
        "return list(reversed({a}))");
    go!(any(&["length of list", "length of string", "number of elements",
              "count elements", "size of list", "how many elements",
              "length of array"]), 1, "return len({a})");
    go!(any(&["contains element", "element exists", "is in list",
              "check membership", "contains value"]), 2, "return {b} in {a}");
    go!(any(&["to uppercase", "uppercase string", "upper case",
              "convert to upper"]), 1, "return str({a}).upper()");
    go!(any(&["to lowercase", "lowercase string", "lower case",
              "convert to lower"]), 1, "return str({a}).lower()");
    go!(any(&["absolute difference", "abs difference"]), 2, "return abs({a} - {b})");
    go!(any(&["absolute value", "abs value"]), 1, "return abs({a})");
    go!(any(&["square of", "squared value", "square number value"]), 1,
        "return {a} ** 2");
    go!(any(&["cube of", "cubed value"]), 1, "return {a} ** 3");
    go!(any(&["identity", "return itself", "return the input"]), 1, "return {a}");

    None
}

#[cfg(test)]
mod tests {
    use super::code_body2;

    fn body(name: &str, desc: &str, args: &[&str]) -> String {
        let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        code_body2(name, desc, &owned)
            .unwrap_or_else(|| panic!("expected a body for {name}: {desc}"))
    }

    fn none(name: &str, desc: &str, args: &[&str]) {
        let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        assert_eq!(code_body2(name, desc, &owned), None, "{name}: {desc}");
    }

    #[test]
    fn dp_and_graph_templates() {
        assert!(body("edit_distance", "Levenshtein edit distance", &["a", "b"]).contains("lru_cache"));
        assert!(body("lcs_len", "length of longest common subsequence", &["a", "b"]).contains("_dp"));
        assert!(body("lps", "longest palindromic substring", &["s"]).contains("_best"));
        assert!(body("coin_change", "minimum coins to make the amount", &["coins", "amount"]).contains("float('inf')"));
        assert!(body("coin_ways", "number of ways to make change", &["coins", "amount"]).contains("_dp[0] = 1"));
        assert!(body("knapsack", "0/1 knapsack maximum value", &["weights", "values", "capacity"]).contains("zip(weights, values)"));
        assert!(body("subset_sum", "subset sum exists", &["nums", "target"]).contains("target in _possible"));
        assert!(body("climb", "climbing stairs ways", &["n"]).contains("_a, _b = _b"));
        assert!(body("rob", "house robber maximum", &["nums"]).contains("max(_cur, _prev + _v)"));
        assert!(body("word_break", "word break segmentation", &["s", "words"]).contains("set(words)"));
        assert!(body("max_sub", "maximum subarray sum", &["nums"]).contains("_best"));
        assert!(body("jump", "jump game can reach the end", &["nums"]).contains("_reach"));
        assert!(body("trap", "trapping rain water", &["height"]).contains("_water"));
        assert!(body("bfs", "breadth first traversal", &["graph", "start"]).contains("deque"));
        assert!(body("dfs", "depth first traversal", &["graph", "start"]).contains("_stack"));
        assert!(body("path", "shortest path in unweighted graph", &["graph", "start", "end"]).contains("_parent"));
        assert!(body("components", "number of connected components", &["graph"]).contains("len(_components)"));
        assert!(body("topo", "topological sort of a graph", &["graph"]).contains("_indeg"));
        assert!(body("cycle", "detect cycle in directed graph", &["graph"]).contains("_state"));
    }

    #[test]
    fn matrix_templates() {
        assert!(body("spiral", "spiral order traversal of matrix", &["matrix"]).contains("_out.extend"));
        assert!(body("transpose", "transpose the matrix", &["matrix"]).contains("zip(*matrix)"));
        assert!(body("rotate", "rotate matrix 90 degrees clockwise", &["matrix"]).contains("reversed(matrix)"));
        assert!(body("row_sums", "sum of each row", &["matrix"]).contains("sum(_row)"));
        assert!(body("matmul", "matrix multiplication", &["a", "b"]).contains("zip(_row, _col)"));
        assert!(body("identity", "identity matrix of size n", &["n"]).contains("_i == _j"));
        assert!(body("det", "determinant of a matrix", &["matrix"]).contains("_sign"));
        assert!(body("diag", "diagonal sum of matrix", &["matrix"]).contains("matrix[_i][_i]"));
    }

    #[test]
    fn parsing_validation_geometry() {
        assert!(body("emails", "extract emails from text", &["text"]).contains("findall"));
        assert!(body("parse_csv", "parse a csv line", &["line"]).contains("csv.reader"));
        assert!(body("roman", "roman numeral to integer", &["s"]).contains("_values"));
        assert!(body("to_roman", "convert integer to roman numeral", &["n"]).contains("'CM'"));
        assert!(body("is_email", "check valid email address", &["s"]).contains("fullmatch"));
        assert!(body("luhn", "luhn check for credit card", &["number"]).contains("_total % 10"));
        assert!(body("balanced", "balanced brackets check", &["s"]).contains("_pairs"));
        assert!(body("password", "strong password check", &["s"]).contains("isupper"));
        assert!(body("circle_area", "area of a circle", &["radius"]).contains("math.pi * radius"));
        assert!(body("tri", "area of triangle given three sides", &["a", "b", "c"]).contains("math.sqrt"));
        assert!(body("dist", "distance between points", &["x1", "y1", "x2", "y2"]).contains("math.hypot(x2 - x1"));
        assert!(body("poly", "polygon area via shoelace", &["points"]).contains("abs(_total) / 2"));
        assert!(body("conv", "celsius to fahrenheit", &["c"]).contains("9 / 5 + 32"));
        assert!(body("interest", "simple interest with percent rate", &["principal", "rate", "time"]).contains("/ 100"));
        assert!(body("bmi", "body mass index", &["weight", "height"]).contains("weight / height"));
        assert!(body("leap", "is leap year", &["year"]).contains("% 400"));
        assert!(body("days", "days between two dates", &["start", "end"]).contains("fromisoformat"));
        assert!(body("hms", "format seconds as hh:mm:ss string", &["seconds"]).contains("3600"));
    }

    #[test]
    fn string_templates() {
        assert!(body("caesar", "caesar cipher shift letters", &["text", "shift"]).contains("% 26"));
        assert!(body("anagram", "check anagram", &["a", "b"]).contains("_clean"));
        assert!(body("pal", "palindrome ignoring punctuation and case", &["s"]).contains("re.sub"));
        assert!(body("rev_words", "reverse words in a sentence", &["s"]).contains("split()[::-1]"));
        assert!(body("count_vowels", "", &["s"]).contains("'aeiou'"));
        assert!(body("slugify", "", &["title"]).contains("re.sub"));
        assert!(body("camel", "camel case to snake case", &["s"]).contains("_\\2"));
        assert!(body("common_char", "most common character", &["s"]).contains("Counter"));
        assert!(body("longest", "longest word in a sentence", &["s"]).contains("max(_words, key=len)"));
        assert!(body("rle", "run length encoding", &["s"]).contains("_count"));
        assert!(body("acronym", "acronym of a phrase", &["phrase"]).contains("upper()"));
        assert!(body("freq", "word frequency count", &["text"]).contains("Counter"));
    }

    #[test]
    fn list_dict_set_templates() {
        assert!(body("two_sum", "two sum indices", &["nums", "target"]).contains("target - _v"));
        assert!(body("majority", "majority element", &["nums"]).contains("_candidate"));
        assert!(body("missing", "find the missing number", &["nums"]).contains("sum(nums)"));
        assert!(body("chunk", "split into chunks of a given size", &["items", "size"]).contains("range(0, len(items), size)"));
        assert!(body("rotate", "rotate list right by k", &["items", "k"]).contains("items[-_k:]"));
        assert!(body("flatten", "flatten deeply nested list", &["items"]).contains("_walk"));
        assert!(body("prefix", "cumulative sum of list", &["nums"]).contains("_total += _v"));
        assert!(body("merge", "merge two sorted lists", &["a", "b"]).contains("_out.append"));
        assert!(body("evens", "filter even numbers", &["nums"]).contains("_v % 2 == 0"));
        assert!(body("common", "intersection of two lists", &["a", "b"]).contains("set(a) & set(b)"));
        assert!(body("uniq", "remove duplicates preserving order", &["items"]).contains("_seen"));
        assert!(body("uniq_sorted", "remove duplicates and return sorted", &["items"]).contains("sorted(set(items))"));
        assert!(body("merge_dicts", "merge two dictionaries", &["a", "b"]).contains("**a"));
        assert!(body("invert", "invert dictionary keys and values", &["d"]).contains("_v: _k"));
        assert!(body("by_len", "group words by length", &["words"]).contains("setdefault(len(_v)"));
        assert!(body("sort_dict", "sort dict by value", &["d"]).contains("_kv[1]"));
        assert!(body("freq", "frequency count of elements", &["items"]).contains("Counter(items)"));
    }

    #[test]
    fn math_sort_search_templates() {
        assert!(body("digit_sum", "sum of digits", &["n"]).contains("str(abs(n))"));
        assert!(body("factors", "prime factors of a number", &["n"]).contains("_out.append(_d)"));
        assert!(body("primes", "primes up to n", &["n"]).contains("_sieve"));
        assert!(body("is_prime", "", &["n"]).contains("n > 1"));
        assert!(body("gcd", "greatest common divisor", &["a", "b"]).contains("math.gcd(a, b)"));
        assert!(body("fact", "recursive factorial", &["n"]).contains("fact(n - 1)"));
        assert!(body("fib_list", "fibonacci sequence list", &["n"]).contains("_out.append(_x)"));
        assert!(body("collatz_steps", "collatz number of steps", &["n"]).contains("_steps += 1"));
        assert!(body("from_bin", "binary to decimal", &["s"]).contains("int(str(s), 2)"));
        assert!(body("roots", "quadratic roots", &["a", "b", "c"]).contains("_disc"));
        assert!(body("var", "sample variance", &["data"]).contains("statistics.variance"));
        assert!(body("var_pop", "population variance", &["data"]).contains("pvariance"));
        assert!(body("fizzbuzz", "", &["n"]).contains("FizzBuzz"));
        assert!(body("grade", "letter grade from score", &["score"]).contains("'A'"));
        assert!(body("bubble_sort", "", &["items"]).contains("_swapped"));
        assert!(body("merge_sort", "", &["items"]).contains("merge_sort(items[:_mid])"));
        assert!(body("binary_search", "", &["arr", "target"]).contains("_mid"));
        assert!(body("kth", "kth largest element", &["nums", "k"]).contains("reverse=True"));
        assert!(body("second", "second largest element", &["nums"]).contains("_unique[-2]"));
        assert!(body("desc", "sort descending", &["nums"]).contains("reverse=True"));
        assert!(body("by_len", "sort strings by length", &["words"]).contains("key=len"));
        assert!(body("sum_list", "", &["nums"]).contains("return sum(nums)"));
        assert!(body("max_value", "", &["nums"]).contains("max(nums)"));
        assert!(body("reverse_list", "", &["items"]).contains("reversed(items)"));
    }

    #[test]
    fn substitution_and_conventions() {
        // Actual argument names are substituted; no placeholders remain.
        let b = body("two_sum", "two sum", &["items", "goal"]);
        assert!(b.contains("enumerate(items)"));
        assert!(!b.contains("{a}") && !b.contains("{b}") && !b.contains("{name}"));
        // Role-swapped arguments are detected from their names.
        let swapped = body("two_sum", "two sum", &["target", "nums"]);
        assert!(swapped.contains("enumerate(nums)"), "{swapped}");
        assert!(swapped.contains("target - _v"), "{swapped}");
        // Relative indentation: first line at column 0, nesting at 4.
        let bubble = body("bubble_sort", "", &["xs"]);
        assert!(bubble.starts_with("_out = list(xs)"));
        assert!(bubble.contains("\n    _swapped = False"));
        // Annotations, defaults and `self` are cleaned off.
        assert!(body("two_sum", "two sum", &["nums: list", "target=0"]).contains("enumerate(nums)"));
        assert!(body("is_palindrome", "", &["self", "s"]).contains("str(s)"));
    }

    #[test]
    fn conservative_none() {
        none("frobnicate", "frobnicate the widget thoroughly", &["x"]);
        none("solve", "do the thing with the stuff", &["x"]);
        none("process", "", &["x"]);
        none("sort", "", &["x"]); // direction/container unspecified
        none("count", "", &["x"]); // count of what?
        none("show_sum", "print the sum of the list", &["nums"]);
        none("dedupe", "remove duplicates in place", &["items"]);
        none("sort_list", "sort the list without using built-in sort", &["items"]);
        none("read_it", "read from file and count lines", &["path"]);
        none("binary_search", "binary search", &["arr"]); // missing target
        none("gcd", "greatest common divisor", &["a"]); // missing second number
        none("123abc", "sum of list", &["nums"]); // invalid function name
        none("sum_list", "sum of list", &["class"]); // keyword argument
        none("two_sum", "two sum", &["nums", "nums"]); // duplicate parameters
        none("make_gui", "draw a graphical user interface window", &["title"]);
    }
}
