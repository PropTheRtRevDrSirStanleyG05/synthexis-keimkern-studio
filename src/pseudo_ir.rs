// Pseudo-AI IR round (Stanley 2026-12-12, Google-chat items,
// pre-release): mechanisms that were missing, not duplicates of
// PPM/HDC/BM25/SAT/genetic/MCTS/HTN already in tree.
//
//  1. mmap FM-index / suffix retrieval (BWT backward search,
//     sampled-SA locate, zero-copy view over mmap'd bytes)
//  2. Random Indexing HDC semantics (sparse ternary index
//     vectors, context accumulation, cosine nearest)
//  3. E-graph equality saturation (union-find e-classes,
//     rewrite saturation, cheapest extraction) for code/expr
//     simplification
//  4. CEGIS sketch synthesis (hole enumeration +
//     counterexample-guided refinement against an oracle)
//  5. ATN structured IR parsing (augmented transition network
//     with registers -> Ir::Call)
//  6. AIML/ChatScript pattern engine (wildcards, that/topic,
//     <srai> redirect, <star/> substitution)
//  7. Case-based reasoning frames (weighted retrieval,
//     slot adaptation, retain)
//  8. Experience cache (HDC prompt hypervector -> verified IR)
//  9. Compact IR seeded-fallback protocol (prefix-opcode IR
//     encoding + checksummed packet for the seeded expert)
// 10. Gate1/2/3 confidence cascade scoring (exact -> pseudo
//     -> seeded, calibrated score, fail upward)
//
// Everything fail-upward: decline (None) rather than guess.
// Execution never happens here; sandbox/MCP own execution.
use std::collections::{HashMap, HashSet};

// ---------- small utilities ----------
pub fn hash64(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn toks(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .collect()
}

// ---------- IR ----------
#[derive(Clone, Debug, PartialEq)]
pub enum Ir {
    Int(i64),
    Var(String),
    Hole(usize),
    Bin(char, Box<Ir>, Box<Ir>),
    Call(String, Vec<Ir>),
    Str(String),
}
impl Ir {
    pub fn cost(&self) -> usize {
        match self {
            Ir::Int(_) | Ir::Var(_) | Ir::Hole(_) | Ir::Str(_) => 1,
            Ir::Bin(_, a, b) => 1 + a.cost() + b.cost(),
            Ir::Call(_, args) => 2 + args.iter().map(|a| a.cost()).sum::<usize>(),
        }
    }
    pub fn eval(&self, env: &HashMap<String, i64>) -> Option<i64> {
        match self {
            Ir::Int(v) => Some(*v),
            Ir::Var(n) => env.get(n).copied(),
            Ir::Hole(_) | Ir::Str(_) => None,
            Ir::Bin(op, a, b) => {
                let (x, y) = (a.eval(env)?, b.eval(env)?);
                match op {
                    '+' => x.checked_add(y),
                    '-' => x.checked_sub(y),
                    '*' => x.checked_mul(y),
                    '/' => {
                        if y != 0 && x % y == 0 {
                            Some(x / y)
                        } else {
                            None
                        }
                    }
                    '%' => {
                        if y != 0 {
                            Some(x % y)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            Ir::Call(_, _) => None,
        }
    }
    pub fn subst_holes(&self, vals: &[i64]) -> Ir {
        match self {
            Ir::Hole(i) => Ir::Int(*vals.get(*i).unwrap_or(&0)),
            Ir::Bin(op, a, b) => Ir::Bin(
                *op,
                Box::new(a.subst_holes(vals)),
                Box::new(b.subst_holes(vals)),
            ),
            Ir::Call(n, args) => Ir::Call(
                n.clone(),
                args.iter().map(|a| a.subst_holes(vals)).collect(),
            ),
            other => other.clone(),
        }
    }
    pub fn holes(&self) -> usize {
        match self {
            Ir::Hole(i) => i + 1,
            Ir::Bin(_, a, b) => a.holes().max(b.holes()),
            Ir::Call(_, args) => args.iter().map(|a| a.holes()).max().unwrap_or(0),
            _ => 0,
        }
    }
}
impl std::fmt::Display for Ir {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Ir::Int(v) => write!(f, "{}", v),
            Ir::Var(n) => write!(f, "{}", n),
            Ir::Hole(i) => write!(f, "?{}", i),
            Ir::Str(s) => write!(f, "{:?}", s),
            Ir::Bin(op, a, b) => write!(f, "({} {} {})", a, op, b),
            Ir::Call(n, args) => {
                write!(f, "{}(", n)?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
        }
    }
}
/// Recursive-descent expr parser: + - * / %, parens, calls,
/// vars, ints, ? / ?n holes, "strings".
pub fn parse_ir(s: &str) -> Option<Ir> {
    let b: Vec<char> = s.chars().collect();
    let mut p = Parser {
        b: &b,
        i: 0,
        holes: 0,
    };
    let e = p.expr()?;
    p.ws();
    if p.i == p.b.len() {
        Some(e)
    } else {
        None
    }
}
struct Parser<'a> {
    b: &'a [char],
    i: usize,
    holes: usize,
}
impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<char> {
        self.ws();
        self.b.get(self.i).copied()
    }
    fn expr(&mut self) -> Option<Ir> {
        let mut lhs = self.term()?;
        loop {
            match self.peek() {
                Some(op @ ('+' | '-')) => {
                    self.i += 1;
                    let rhs = self.term()?;
                    lhs = Ir::Bin(op, Box::new(lhs), Box::new(rhs));
                }
                _ => return Some(lhs),
            }
        }
    }
    fn term(&mut self) -> Option<Ir> {
        let mut lhs = self.atom()?;
        loop {
            match self.peek() {
                Some(op @ ('*' | '/' | '%')) => {
                    self.i += 1;
                    let rhs = self.atom()?;
                    lhs = Ir::Bin(op, Box::new(lhs), Box::new(rhs));
                }
                _ => return Some(lhs),
            }
        }
    }
    fn atom(&mut self) -> Option<Ir> {
        match self.peek()? {
            '(' => {
                self.i += 1;
                let e = self.expr()?;
                if self.peek() == Some(')') {
                    self.i += 1;
                    Some(e)
                } else {
                    None
                }
            }
            '-' => {
                self.i += 1;
                let e = self.atom()?;
                Some(Ir::Bin('-', Box::new(Ir::Int(0)), Box::new(e)))
            }
            '?' => {
                self.i += 1;
                let start = self.i;
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                if start < self.i {
                    let n: String = self.b[start..self.i].iter().collect();
                    Some(Ir::Hole(n.parse().ok()?))
                } else {
                    let h = self.holes;
                    self.holes += 1;
                    Some(Ir::Hole(h))
                }
            }
            '"' => {
                self.i += 1;
                let start = self.i;
                while self.i < self.b.len() && self.b[self.i] != '"' {
                    self.i += 1;
                }
                if self.i >= self.b.len() {
                    return None;
                }
                let s: String = self.b[start..self.i].iter().collect();
                self.i += 1;
                Some(Ir::Str(s))
            }
            c if c.is_ascii_digit() => {
                let start = self.i;
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
                let n: String = self.b[start..self.i].iter().collect();
                Some(Ir::Int(n.parse().ok()?))
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = self.i;
                while self.i < self.b.len()
                    && (self.b[self.i].is_alphanumeric() || self.b[self.i] == '_')
                {
                    self.i += 1;
                }
                let name: String = self.b[start..self.i].iter().collect();
                if self.peek() == Some('(') {
                    self.i += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(')') {
                        loop {
                            args.push(self.expr()?);
                            if self.peek() == Some(',') {
                                self.i += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if self.peek() == Some(')') {
                        self.i += 1;
                        Some(Ir::Call(name, args))
                    } else {
                        None
                    }
                } else {
                    Some(Ir::Var(name))
                }
            }
            _ => None,
        }
    }
}

// ---------- 1. FM-index (mmap-friendly) ----------
/// FM-index over byte text: BWT + C table + Occ checkpoints +
/// sampled suffix array. Serialized form is a flat byte blob;
/// `FmView` borrows it zero-copy, so a caller can mmap the
/// file and search without loading (resident = page cache).
/// `open_mmap` does a real mmap on unix, read fallback else.
#[derive(Clone, Debug)]
pub struct FmIndex {
    blob: Vec<u8>,
}
const FM_MAGIC: &[u8; 8] = b"KEIMFM1\0";
const OCC_STEP: usize = 128;
const SA_STEP: usize = 16;
impl FmIndex {
    pub fn build(text: &[u8]) -> FmIndex {
        // Append sentinel 0 (text must not contain 0; strip if so).
        let mut t: Vec<u8> = text.iter().copied().filter(|&c| c != 0).collect();
        t.push(0);
        let n = t.len();
        let mut sa: Vec<usize> = (0..n).collect();
        sa.sort_by(|&a, &b| t[a..].cmp(&t[b..]));
        let bwt: Vec<u8> = sa
            .iter()
            .map(|&i| if i == 0 { 0 } else { t[i - 1] })
            .collect();
        let mut alpha: Vec<u8> = t.clone();
        alpha.sort_unstable();
        alpha.dedup();
        let aidx = |c: u8| alpha.iter().position(|&x| x == c).unwrap();
        // C[c] = # chars in t smaller than c
        let mut counts = vec![0u32; alpha.len()];
        for &c in &t {
            counts[aidx(c)] += 1;
        }
        let mut ctab = vec![0u32; alpha.len()];
        let mut acc = 0u32;
        for i in 0..alpha.len() {
            ctab[i] = acc;
            acc += counts[i];
        }
        // Occ checkpoints: (n/OCC_STEP + 1) x alpha
        let nchk = n / OCC_STEP + 1;
        let mut occ = vec![0u32; nchk * alpha.len()];
        let mut run = vec![0u32; alpha.len()];
        for i in 0..n {
            if i % OCC_STEP == 0 {
                occ[(i / OCC_STEP) * alpha.len()..(i / OCC_STEP + 1) * alpha.len()]
                    .copy_from_slice(&run);
            }
            run[aidx(bwt[i])] += 1;
        }
        if n % OCC_STEP == 0 && nchk > n / OCC_STEP {
            occ[(n / OCC_STEP) * alpha.len()..].copy_from_slice(&run);
        }
        let sampled: Vec<(u32, u32)> = sa
            .iter()
            .enumerate()
            .filter(|(_, &pos)| pos % SA_STEP == 0)
            .map(|(row, &pos)| (row as u32, pos as u32))
            .collect();
        let mut blob = Vec::new();
        blob.extend_from_slice(FM_MAGIC);
        macro_rules! put {
            ($v:expr) => {
                blob.extend_from_slice(&($v as u32).to_le_bytes())
            };
        }
        put!(n);
        put!(alpha.len());
        blob.extend_from_slice(&alpha);
        for &v in &ctab {
            put!(v);
        }
        put!(nchk);
        for &v in &occ {
            put!(v);
        }
        blob.extend_from_slice(&bwt);
        put!(sampled.len());
        for (r, p) in &sampled {
            put!(*r);
            put!(*p);
        }
        FmIndex { blob }
    }
    pub fn view(&self) -> FmView<'_> {
        FmView::parse(&self.blob).expect("own blob")
    }
    pub fn bytes(&self) -> &[u8] {
        &self.blob
    }
    pub fn resident_bytes(&self) -> usize {
        self.blob.len()
    }
}
pub struct FmView<'a> {
    n: usize,
    alpha: &'a [u8],
    ctab: Vec<u32>,
    nchk: usize,
    occ: &'a [u8],
    bwt: &'a [u8],
    sampled: HashMap<u32, u32>,
}
impl<'a> FmView<'a> {
    pub fn parse(blob: &'a [u8]) -> Option<FmView<'a>> {
        if blob.len() < 16 || &blob[..8] != FM_MAGIC {
            return None;
        }
        let rd = |o: usize| -> Option<u32> {
            blob.get(o..o + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        };
        let n = rd(8)? as usize;
        let alen = rd(12)? as usize;
        let mut o = 16;
        let alpha = blob.get(o..o + alen)?;
        o += alen;
        let mut ctab = Vec::with_capacity(alen);
        for _ in 0..alen {
            ctab.push(rd(o)?);
            o += 4;
        }
        let nchk = rd(o)? as usize;
        o += 4;
        let occ_len = nchk.checked_mul(alen)?.checked_mul(4)?;
        let occ = blob.get(o..o + occ_len)?;
        o += occ_len;
        let bwt = blob.get(o..o + n)?;
        o += n;
        let nsamp = rd(o)? as usize;
        o += 4;
        let mut sampled = HashMap::new();
        for _ in 0..nsamp {
            let (r, p) = (rd(o)?, rd(o + 4)?);
            o += 8;
            sampled.insert(r, p);
        }
        Some(FmView {
            n,
            alpha,
            ctab,
            nchk,
            occ,
            bwt,
            sampled,
        })
    }
    fn aidx(&self, c: u8) -> Option<usize> {
        self.alpha.iter().position(|&x| x == c)
    }
    fn occ_rank(&self, c: u8, mut i: usize) -> usize {
        // # occurrences of c in bwt[..i]
        let ai = match self.aidx(c) {
            Some(v) => v,
            None => return 0,
        };
        let chk = (i / OCC_STEP).min(self.nchk - 1);
        let base_o = (chk * self.alpha.len() + ai) * 4;
        let mut rank =
            u32::from_le_bytes(self.occ[base_o..base_o + 4].try_into().unwrap()) as usize;
        let mut j = chk * OCC_STEP;
        if i > self.n {
            i = self.n;
        }
        while j < i {
            if self.bwt[j] == c {
                rank += 1;
            }
            j += 1;
        }
        rank
    }
    fn range(&self, pat: &[u8]) -> Option<(usize, usize)> {
        if pat.is_empty() || pat.contains(&0) {
            return None;
        }
        let (mut lo, mut hi) = (0usize, self.n);
        for &c in pat.iter().rev() {
            let ai = self.aidx(c)?;
            let base = self.ctab[ai] as usize;
            lo = base + self.occ_rank(c, lo);
            hi = base + self.occ_rank(c, hi);
            if lo >= hi {
                return Some((lo, lo));
            }
        }
        Some((lo, hi))
    }
    pub fn count(&self, pat: &[u8]) -> usize {
        self.range(pat).map(|(lo, hi)| hi - lo).unwrap_or(0)
    }
    fn lf(&self, row: usize) -> usize {
        let c = self.bwt[row];
        let ai = self.aidx(c).unwrap_or(0);
        self.ctab[ai] as usize + self.occ_rank(c, row)
    }
    pub fn locate(&self, pat: &[u8], limit: usize) -> Vec<usize> {
        let (lo, hi) = match self.range(pat) {
            Some(r) => r,
            None => return vec![],
        };
        let mut out = Vec::new();
        for row in lo..hi.min(lo + limit) {
            let (mut r, mut steps) = (row, 0usize);
            loop {
                if let Some(&pos) = self.sampled.get(&(r as u32)) {
                    out.push(pos as usize + steps);
                    break;
                }
                r = self.lf(r);
                steps += 1;
                if steps > self.n {
                    break;
                }
            }
        }
        out.sort_unstable();
        out
    }
}
/// Real mmap on unix (no extra dep); owned-read fallback.
pub struct MappedFile {
    ptr: *mut u8,
    len: usize,
    owned: Vec<u8>,
}
impl MappedFile {
    pub fn open(path: &str) -> Option<MappedFile> {
        #[cfg(unix)]
        unsafe {
            extern "C" {
                fn open(p: *const std::ffi::c_char, flags: i32, ...) -> i32;
                fn mmap(
                    a: *mut u8,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    off: i64,
                ) -> *mut u8;
                fn close(fd: i32) -> i32;
            }
            let meta = std::fs::metadata(path).ok()?;
            let len = meta.len() as usize;
            if len == 0 {
                return None;
            }
            let cpath = std::ffi::CString::new(path).ok()?;
            let fd = open(cpath.as_ptr(), 0);
            if fd < 0 {
                return None;
            }
            // PROT_READ=1, MAP_PRIVATE=2
            let ptr = mmap(std::ptr::null_mut(), len, 1, 2, fd, 0);
            close(fd);
            if ptr.is_null() || ptr as isize == -1 {
                return None;
            }
            return Some(MappedFile {
                ptr,
                len,
                owned: Vec::new(),
            });
        }
        #[allow(unreachable_code)]
        std::fs::read(path).ok().map(|owned| {
            let len = owned.len();
            MappedFile {
                ptr: std::ptr::null_mut(),
                len,
                owned,
            }
        })
    }
    pub fn as_slice(&self) -> &[u8] {
        if self.ptr.is_null() {
            &self.owned
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}
impl Drop for MappedFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.ptr.is_null() {
            extern "C" {
                fn munmap(a: *mut u8, len: usize) -> i32;
            }
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

// ---------- 2. Random Indexing HDC semantics ----------
/// Sparse ternary index vector per word (seeded, regenerable);
/// semantic vector = sum of context index vectors. Similarity
/// and nearest neighbours without any trained embedding table:
/// resident = vocabulary x dim f32 only for seen words.
#[derive(Clone, Debug)]
pub struct RandomIndexing {
    pub dim: usize,
    pub sem: HashMap<String, Vec<f32>>,
}
impl RandomIndexing {
    pub fn new(dim: usize) -> Self {
        RandomIndexing {
            dim,
            sem: HashMap::new(),
        }
    }
    pub fn index_vec(&self, word: &str) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(8);
        let mut h = hash64(word);
        for _ in 0..8 {
            h = splitmix(h);
            out.push((
                (h as usize) % self.dim,
                if h >> 63 == 1 { 1.0 } else { -1.0 },
            ));
        }
        out
    }
    pub fn train(&mut self, text: &str, window: usize) {
        let ws = toks(text);
        for (i, w) in ws.iter().enumerate() {
            let lo = i.saturating_sub(window);
            let hi = (i + window + 1).min(ws.len());
            let mut adds: Vec<(usize, f32)> = Vec::new();
            for (j, ctx) in ws.iter().enumerate().take(hi).skip(lo) {
                if j != i {
                    adds.extend(self.index_vec(ctx));
                }
            }
            let dim = self.dim;
            let entry = self.sem.entry(w.clone()).or_insert_with(|| vec![0.0; dim]);
            for (d, v) in adds {
                entry[d] += v;
            }
        }
    }
    pub fn similarity(&self, a: &str, b: &str) -> Option<f32> {
        let (x, y) = (self.sem.get(a)?, self.sem.get(b)?);
        let (mut dot, mut nx, mut ny) = (0f32, 0f32, 0f32);
        for i in 0..self.dim {
            dot += x[i] * y[i];
            nx += x[i] * x[i];
            ny += y[i] * y[i];
        }
        if nx == 0.0 || ny == 0.0 {
            None
        } else {
            Some(dot / (nx.sqrt() * ny.sqrt()))
        }
    }
    pub fn nearest(&self, word: &str, k: usize) -> Vec<(String, f32)> {
        let mut scored: Vec<(String, f32)> = self
            .sem
            .keys()
            .filter(|w| w.as_str() != word)
            .filter_map(|w| self.similarity(word, w).map(|s| (w.clone(), s)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }
    pub fn resident_bytes(&self) -> usize {
        self.sem.len() * (self.dim * 4 + 24)
    }
}

// ---------- 3. E-graph equality saturation ----------
/// Union-find e-classes over IR nodes. Rewrite rules saturate
/// equivalences (const fold, identities, commutativity,
/// distributivity-lite, a+a=2a); extraction picks cheapest.
/// Sound for integer arithmetic identities used; division
/// rewrites only where exactness is preserved structurally.
pub struct EGraph {
    parent: Vec<usize>,
    nodes: Vec<Ir>,
    memo: HashMap<String, usize>,
}
impl EGraph {
    pub fn new() -> Self {
        EGraph {
            parent: vec![],
            nodes: vec![],
            memo: HashMap::new(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }
    fn find_ro(&self, mut x: usize) -> usize {
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }
    pub fn add(&mut self, e: &Ir) -> usize {
        // Identity first: re-adding a known node must return its
        // class even if children now extract cheaper (else the
        // original root is orphaned from its equivalences).
        if let Some(&id) = self.memo.get(&e.to_string()) {
            return self.find(id);
        }
        // Canonicalize children first so congruence shares classes.
        let canon = match e {
            Ir::Bin(op, a, b) => {
                let (ia, ib) = (self.add(a), self.add(b));
                let (ra, rb) = (self.extract(ia), self.extract(ib));
                Ir::Bin(*op, Box::new(ra), Box::new(rb))
            }
            Ir::Call(n, args) => Ir::Call(
                n.clone(),
                args.iter()
                    .map(|a| {
                        let i = self.add(a);
                        self.extract(i)
                    })
                    .collect(),
            ),
            other => other.clone(),
        };
        let key = canon.to_string();
        if let Some(&id) = self.memo.get(&key) {
            return self.find(id);
        }
        let id = self.nodes.len();
        self.nodes.push(canon);
        self.parent.push(id);
        self.memo.insert(key, id);
        id
    }
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        self.parent[rb] = ra;
        true
    }
    fn members(&self, root: usize) -> Vec<usize> {
        (0..self.nodes.len())
            .filter(|&i| self.find_ro(i) == root)
            .collect()
    }
    pub fn extract(&self, id: usize) -> Ir {
        let root = self.find_ro(id);
        self.members(root)
            .into_iter()
            .map(|i| self.nodes[i].clone())
            .min_by_key(|e| e.cost())
            .unwrap_or(Ir::Int(0))
    }
    fn rewrites(e: &Ir) -> Vec<Ir> {
        let mut out = Vec::new();
        if let Ir::Bin(op, a, b) = e {
            let (a, b) = ((**a).clone(), (**b).clone());
            // Constant folding (exact only).
            if let (Ir::Int(x), Ir::Int(y)) = (&a, &b) {
                if let Some(v) = e.eval(&HashMap::new()) {
                    let _ = (x, y);
                    out.push(Ir::Int(v));
                }
            }
            match op {
                '+' => {
                    if b == Ir::Int(0) {
                        out.push(a.clone());
                    }
                    if a == Ir::Int(0) {
                        out.push(b.clone());
                    }
                    if a == b {
                        out.push(Ir::Bin('*', Box::new(Ir::Int(2)), Box::new(a.clone())));
                    }
                    out.push(Ir::Bin('+', Box::new(b.clone()), Box::new(a.clone())));
                    // (x + c1) + c2 -> x + (c1+c2)
                    if let (Ir::Bin('+', x, c1), Ir::Int(c2)) = (&a, &b) {
                        if let Ir::Int(c1v) = **c1 {
                            out.push(Ir::Bin('+', x.clone(), Box::new(Ir::Int(c1v + c2))));
                        }
                    }
                }
                '-' => {
                    if b == Ir::Int(0) {
                        out.push(a.clone());
                    }
                    if a == b {
                        out.push(Ir::Int(0));
                    }
                }
                '*' => {
                    if b == Ir::Int(1) {
                        out.push(a.clone());
                    }
                    if a == Ir::Int(1) {
                        out.push(b.clone());
                    }
                    if b == Ir::Int(0) || a == Ir::Int(0) {
                        out.push(Ir::Int(0));
                    }
                    out.push(Ir::Bin('*', Box::new(b.clone()), Box::new(a.clone())));
                    // c1 * (c2 * x) -> (c1*c2) * x ; distribute c*(x+y)
                    if let (Ir::Int(c1), Ir::Bin('*', c2e, x)) = (&a, &b) {
                        if let Ir::Int(c2) = **c2e {
                            out.push(Ir::Bin('*', Box::new(Ir::Int(c1 * c2)), x.clone()));
                        }
                    }
                    if let (Ir::Int(c), Ir::Bin('+', x, y)) = (&a, &b) {
                        out.push(Ir::Bin(
                            '+',
                            Box::new(Ir::Bin('*', Box::new(Ir::Int(*c)), x.clone())),
                            Box::new(Ir::Bin('*', Box::new(Ir::Int(*c)), y.clone())),
                        ));
                    }
                    if let (Ir::Bin('+', x, y), Ir::Int(c)) = (&a, &b) {
                        out.push(Ir::Bin(
                            '+',
                            Box::new(Ir::Bin('*', x.clone(), Box::new(Ir::Int(*c)))),
                            Box::new(Ir::Bin('*', y.clone(), Box::new(Ir::Int(*c)))),
                        ));
                    }
                }
                '/' => {
                    if b == Ir::Int(1) {
                        out.push(a.clone());
                    }
                    if a == Ir::Int(0) {
                        out.push(Ir::Int(0));
                    }
                }
                _ => {}
            }
        }
        out
    }
    /// Saturate up to `rounds`; returns (cheapest, class size).
    pub fn simplify(&mut self, e: &Ir, rounds: usize) -> (Ir, usize) {
        let root_id = self.add(e);
        for _ in 0..rounds {
            let snapshot: Vec<Ir> = self.nodes.clone();
            let mut changed = false;
            for node in &snapshot {
                // Rewrite node and each subterm position (top +
                // immediate children via re-adding variants).
                for variant in Self::rewrites(node) {
                    let a = self.add(node);
                    let b = self.add(&variant);
                    if self.union(a, b) {
                        changed = true;
                    }
                }
                if let Ir::Bin(op, a, b) = node {
                    for va in Self::rewrites(a) {
                        let v = Ir::Bin(*op, Box::new(va), b.clone());
                        let (x, y) = (self.add(node), self.add(&v));
                        if self.union(x, y) {
                            changed = true;
                        }
                    }
                    for vb in Self::rewrites(b) {
                        let v = Ir::Bin(*op, a.clone(), Box::new(vb));
                        let (x, y) = (self.add(node), self.add(&v));
                        if self.union(x, y) {
                            changed = true;
                        }
                    }
                }
            }
            if !changed || self.nodes.len() > 4000 {
                break;
            }
        }
        let root = self.find(root_id);
        (self.extract(root), self.members(root).len())
    }
}
pub fn simplify_expr(s: &str) -> Option<(String, usize)> {
    let e = parse_ir(s)?;
    let mut g = EGraph::new();
    let (best, class) = g.simplify(&e, 6);
    Some((best.to_string(), class))
}

// ---------- 4. CEGIS sketch synthesis ----------
/// Sketch = IR with ? holes (integer constants). Enumerate
/// hole assignments fitting examples; if an oracle is given,
/// probe it and add counterexamples until the candidate
/// agrees on the probe set (counterexample-guided loop).
pub struct CegisResult {
    pub expr: Ir,
    pub iterations: usize,
    pub counterexamples: usize,
}

const MAX_CEGIS_QUERY_BYTES: usize = 512;
const MAX_CEGIS_EXAMPLES: usize = 64;

/// Parse and solve the explicit bounded `cegis:` query shape used by both the
/// IR engine and in-loop response conditioning. This has no external oracle;
/// it only fits caller-provided examples.
pub fn answer_cegis_query(query: &str) -> Option<(String, f32)> {
    if query.len() > MAX_CEGIS_QUERY_BYTES {
        return None;
    }
    let lower = query.trim().to_lowercase();
    let rest = lower.strip_prefix("cegis:")?;
    let (sketch_text, examples_text) = rest.split_once(';')?;
    let sketch = parse_ir(sketch_text.trim())?;
    if sketch.holes() > 3 || examples_text.split(',').count() > MAX_CEGIS_EXAMPLES {
        return None;
    }
    let mut examples = Vec::new();
    let mut vars = Vec::<String>::new();
    for part in examples_text.split(',') {
        let (lhs, rhs) = part.split_once("->")?;
        let mut env = HashMap::new();
        for assignment in lhs.split_whitespace() {
            let (name, value) = assignment.split_once('=')?;
            let name = name.trim().to_string();
            if !vars.contains(&name) {
                vars.push(name.clone());
            }
            env.insert(name, value.trim().parse().ok()?);
        }
        examples.push((env, rhs.trim().parse().ok()?));
    }
    if vars.len() > 8 {
        return None;
    }
    let var_refs = vars.iter().map(String::as_str).collect::<Vec<_>>();
    let result = cegis(&sketch, &examples, None, &var_refs)?;
    Some((
        format!("synthesized {} ({} iterations)", result.expr, result.iterations),
        0.96,
    ))
}

pub fn cegis(
    sketch: &Ir,
    examples: &[(HashMap<String, i64>, i64)],
    oracle: Option<&dyn Fn(&HashMap<String, i64>) -> Option<i64>>,
    vars: &[&str],
) -> Option<CegisResult> {
    let nholes = sketch.holes();
    if nholes > 3 {
        return None;
    }
    let candidates: Vec<i64> = (-4..=12).collect();
    let mut examples: Vec<(HashMap<String, i64>, i64)> = examples.to_vec();
    let mut counterexamples = 0usize;
    for iter in 1..=64usize {
        // Enumerate assignments fitting all examples.
        let mut found: Option<Vec<i64>> = None;
        let total = candidates.len().pow(nholes as u32);
        'outer: for mut code in 0..total {
            let mut vals = Vec::with_capacity(nholes);
            for _ in 0..nholes {
                vals.push(candidates[code % candidates.len()]);
                code /= candidates.len();
            }
            let cand = sketch.subst_holes(&vals);
            if examples
                .iter()
                .all(|(env, want)| cand.eval(env) == Some(*want))
            {
                found = Some(vals);
                break 'outer;
            }
        }
        let vals = found?;
        let cand = sketch.subst_holes(&vals);
        let Some(oracle) = oracle else {
            return Some(CegisResult {
                expr: cand,
                iterations: iter,
                counterexamples,
            });
        };
        // Probe oracle; first disagreement is a counterexample.
        let mut disagreed = None;
        for probe in -3i64..=6 {
            let mut env = HashMap::new();
            for (i, v) in vars.iter().enumerate() {
                env.insert(v.to_string(), probe + i as i64);
            }
            if let (Some(want), got) = (oracle(&env), cand.eval(&env)) {
                if got != Some(want) {
                    disagreed = Some((env, want));
                    break;
                }
            }
        }
        match disagreed {
            None => {
                return Some(CegisResult {
                    expr: cand,
                    iterations: iter,
                    counterexamples,
                })
            }
            Some(ce) => {
                examples.push(ce);
                counterexamples += 1;
            }
        }
    }
    None
}

// ---------- 5. ATN structured IR parsing ----------
/// Augmented transition network: states + arcs (word / class /
/// any) with register-setting actions. Backtracking parse of a
/// command into Ir::Call(verb, register args). Grammar is data,
/// so new command shapes are arcs, not code.
#[derive(Clone, Debug)]
pub enum ArcKind {
    Word(String),
    Class(String),
    Any,
    End,
}
#[derive(Clone, Debug)]
pub struct Arc {
    pub from: usize,
    pub to: usize,
    pub kind: ArcKind,
    pub register: Option<String>,
}
#[derive(Clone, Debug)]
pub struct Atn {
    pub arcs: Vec<Arc>,
    pub start: usize,
    pub accept: HashSet<usize>,
}
fn word_class(w: &str) -> Vec<&'static str> {
    let mut out = vec![];
    if w.parse::<i64>().is_ok() {
        out.push("number");
    }
    if [
        "today",
        "tomorrow",
        "tonight",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    .contains(&w)
    {
        out.push("when");
    }
    if w.contains('@') {
        out.push("email");
    }
    if w.starts_with("http") {
        out.push("url");
    }
    out
}
impl Atn {
    pub fn builtin() -> Atn {
        let mut arcs = Vec::new();
        let mut add = |from: usize, to: usize, kind: ArcKind, reg: Option<&str>| {
            arcs.push(Arc {
                from,
                to,
                kind,
                register: reg.map(|s| s.to_string()),
            });
        };
        // remind me to <task...> <when>
        add(0, 1, ArcKind::Word("remind".into()), Some("verb"));
        add(1, 2, ArcKind::Word("me".into()), None);
        add(2, 3, ArcKind::Word("to".into()), None);
        add(3, 3, ArcKind::Any, Some("task"));
        add(3, 4, ArcKind::Class("when".into()), Some("when"));
        // search/find/look up <query...>
        add(0, 5, ArcKind::Word("search".into()), Some("verb"));
        add(0, 5, ArcKind::Word("find".into()), Some("verb"));
        add(5, 6, ArcKind::Word("for".into()), None);
        add(5, 6, ArcKind::Any, Some("query"));
        add(6, 6, ArcKind::Any, Some("query"));
        // send <thing...> to <email>
        add(0, 7, ArcKind::Word("send".into()), Some("verb"));
        add(7, 7, ArcKind::Any, Some("thing"));
        add(7, 8, ArcKind::Word("to".into()), None);
        add(8, 9, ArcKind::Class("email".into()), Some("to"));
        // open <url>
        add(0, 10, ArcKind::Word("open".into()), Some("verb"));
        add(10, 11, ArcKind::Class("url".into()), Some("url"));
        Atn {
            arcs,
            start: 0,
            accept: [4, 6, 9, 11].into_iter().collect(),
        }
    }
    pub fn parse(&self, input: &str) -> Option<Ir> {
        let words: Vec<String> = input
            .to_lowercase()
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| ".,!?".contains(c)).to_string())
            .collect();
        fn go(
            atn: &Atn,
            state: usize,
            pos: usize,
            words: &[String],
            regs: &mut Vec<(String, String)>,
        ) -> bool {
            if pos == words.len() {
                return atn.accept.contains(&state);
            }
            // Prefer specific arcs over Any (longest-structure bias).
            let mut arcs: Vec<&Arc> = atn.arcs.iter().filter(|a| a.from == state).collect();
            arcs.sort_by_key(|a| match a.kind {
                ArcKind::Word(_) => 0,
                ArcKind::Class(_) => 1,
                ArcKind::Any => 2,
                ArcKind::End => 3,
            });
            for arc in arcs {
                let w = &words[pos];
                let ok = match &arc.kind {
                    ArcKind::Word(x) => x == w,
                    ArcKind::Class(c) => word_class(w).contains(&c.as_str()),
                    ArcKind::Any => true,
                    ArcKind::End => false,
                };
                if !ok {
                    continue;
                }
                let pushed = arc.register.as_ref().map(|r| {
                    regs.push((r.clone(), w.clone()));
                });
                if go(atn, arc.to, pos + 1, words, regs) {
                    return true;
                }
                if pushed.is_some() {
                    regs.pop();
                }
            }
            false
        }
        let mut regs = Vec::new();
        if !go(self, self.start, 0, &words, &mut regs) {
            return None;
        }
        let verb = regs
            .iter()
            .find(|(k, _)| k == "verb")
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| "command".into());
        // Merge repeated registers (task/query/thing) into phrases.
        let mut order: Vec<String> = Vec::new();
        let mut merged: HashMap<String, Vec<String>> = HashMap::new();
        for (k, v) in regs {
            if k == "verb" {
                continue;
            }
            if !merged.contains_key(&k) {
                order.push(k.clone());
            }
            merged.entry(k).or_default().push(v);
        }
        let args = order
            .iter()
            .map(|k| {
                let phrase = merged[k].join(" ");
                Ir::Call(k.clone(), vec![Ir::Str(phrase)])
            })
            .collect();
        Some(Ir::Call(verb, args))
    }
}

// ---------- 6. AIML / ChatScript pattern engine ----------
#[derive(Clone, Debug)]
pub struct AimlCategory {
    pub pattern: String,      // tokens, * and _ wildcards
    pub that: Option<String>, // previous bot utterance contains
    pub topic: Option<String>,
    pub template: String, // <star/>, <srai>X</srai>
}
#[derive(Clone, Debug)]
pub struct AimlEngine {
    pub categories: Vec<AimlCategory>,
    pub topic: Option<String>,
}
impl AimlEngine {
    pub fn with_builtins() -> AimlEngine {
        let cat = |p: &str, t: &str| AimlCategory {
            pattern: p.into(),
            that: None,
            topic: None,
            template: t.into(),
        };
        AimlEngine {
            topic: None,
            categories: vec![
                cat("hello", "Hello. How can I help?"),
                cat("hi", "Hi there."),
                cat("my name is *", "Nice to meet you, <star/>."),
                cat(
                    "what is my name",
                    "You told me earlier in this session, if at all.",
                ),
                cat(
                    "who are you",
                    "I am Orion-Synthexis, a hybrid pseudo-AI / seeded-AI engine.",
                ),
                cat("i like *", "What do you like about <star/>?"),
                cat(
                    "do you like *",
                    "I do not have preferences, but <star/> sounds interesting.",
                ),
                cat("bye", "Goodbye."),
                cat("goodbye", "<srai>bye</srai>"),
                cat("thanks", "You are welcome."),
                cat("thank you", "<srai>thanks</srai>"),
            ],
        }
    }
    fn match_pattern(pat: &[String], input: &[String]) -> Option<(Vec<String>, i32)> {
        // Recursive wildcard match; score: exact 3, _ 2, * 1 per token.
        fn rec(pat: &[String], inp: &[String], stars: &mut Vec<String>, score: i32) -> Option<i32> {
            if pat.is_empty() {
                return if inp.is_empty() { Some(score) } else { None };
            }
            match pat[0].as_str() {
                "*" | "_" => {
                    let bonus = if pat[0] == "_" { 2 } else { 1 };
                    for take in 1..=inp.len() {
                        stars.push(inp[..take].join(" "));
                        if let Some(s) = rec(&pat[1..], &inp[take..], stars, score + bonus) {
                            return Some(s);
                        }
                        stars.pop();
                    }
                    None
                }
                w => {
                    if !inp.is_empty() && inp[0] == w {
                        rec(&pat[1..], &inp[1..], stars, score + 3)
                    } else {
                        None
                    }
                }
            }
        }
        let mut stars = Vec::new();
        rec(pat, input, &mut stars, 0).map(|s| (stars, s))
    }
    pub fn respond(&self, input: &str, that: Option<&str>) -> Option<String> {
        self.respond_depth(input, that, 0)
    }
    fn respond_depth(&self, input: &str, that: Option<&str>, depth: usize) -> Option<String> {
        if depth > 8 {
            return None;
        }
        let inp = toks(input);
        let mut best: Option<(i32, &AimlCategory, Vec<String>)> = None;
        for c in &self.categories {
            if let Some(t) = &c.topic {
                if self.topic.as_deref() != Some(t.as_str()) {
                    continue;
                }
            }
            if let Some(th) = &c.that {
                match that {
                    Some(prev) if prev.to_lowercase().contains(th) => {}
                    _ => continue,
                }
            }
            let pat: Vec<String> = c
                .pattern
                .split_whitespace()
                .map(|s| s.to_string())
                .collect();
            if let Some((stars, score)) = Self::match_pattern(&pat, &inp) {
                let score = score
                    + if c.that.is_some() { 5 } else { 0 }
                    + if c.topic.is_some() { 5 } else { 0 };
                if best.as_ref().map(|(s, _, _)| score > *s).unwrap_or(true) {
                    best = Some((score, c, stars));
                }
            }
        }
        let (_, cat, stars) = best?;
        let mut out = cat.template.clone();
        if let Some(start) = out.find("<srai>") {
            if let Some(end) = out.find("</srai>") {
                let inner = out[start + 6..end].to_string();
                let inner =
                    inner.replace("<star/>", stars.first().map(|s| s.as_str()).unwrap_or(""));
                return self.respond_depth(&inner, that, depth + 1);
            }
        }
        for (i, star) in stars.iter().enumerate() {
            out = out.replace(&format!("<star{} />", i + 1), star);
        }
        out = out.replace("<star/>", stars.first().map(|s| s.as_str()).unwrap_or(""));
        Some(out)
    }
    pub fn resident_bytes(&self) -> usize {
        self.categories
            .iter()
            .map(|c| c.pattern.len() + c.template.len() + 48)
            .sum()
    }
}

// ---------- 7. Case-based reasoning frames ----------
#[derive(Clone, Debug)]
pub struct Case {
    pub problem: HashMap<String, String>,
    pub solution: String, // may contain {field} slots
    pub outcome: f32,     // 0..1 success
}
#[derive(Clone, Debug)]
pub struct CaseBase {
    pub cases: Vec<Case>,
    pub weights: HashMap<String, f32>,
}
impl CaseBase {
    pub fn new() -> Self {
        CaseBase {
            cases: vec![],
            weights: HashMap::new(),
        }
    }
    fn similarity(&self, a: &HashMap<String, String>, b: &HashMap<String, String>) -> f32 {
        let keys: HashSet<&String> = a.keys().chain(b.keys()).collect();
        if keys.is_empty() {
            return 0.0;
        }
        let (mut hit, mut total) = (0f32, 0f32);
        for k in keys {
            let w = self.weights.get(k).copied().unwrap_or(1.0);
            total += w;
            if a.get(k).is_some() && a.get(k) == b.get(k) {
                hit += w;
            }
        }
        hit / total
    }
    /// Retrieve most similar successful case, adapt {slots}
    /// from the new problem. Declines below similarity floor.
    pub fn solve(&self, problem: &HashMap<String, String>) -> Option<(String, f32)> {
        let mut best: Option<(f32, &Case)> = None;
        for c in &self.cases {
            let s = self.similarity(problem, &c.problem) * (0.5 + 0.5 * c.outcome.clamp(0.0, 1.0));
            if best.as_ref().map(|(bs, _)| s > *bs).unwrap_or(true) {
                best = Some((s, c));
            }
        }
        let (sim, case) = best?;
        if sim < 0.4 {
            return None;
        }
        let mut out = case.solution.clone();
        for (k, v) in problem {
            out = out.replace(&format!("{{{}}}", k), v);
        }
        Some((out, sim))
    }
    pub fn retain(&mut self, case: Case) {
        // Dedupe identical problem frames, keep better outcome.
        if let Some(existing) = self.cases.iter_mut().find(|c| c.problem == case.problem) {
            if case.outcome > existing.outcome {
                *existing = case;
            }
            return;
        }
        self.cases.push(case);
        if self.cases.len() > 512 {
            self.cases.remove(0);
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.cases
            .iter()
            .map(|c| {
                c.solution.len()
                    + c.problem
                        .iter()
                        .map(|(k, v)| k.len() + v.len())
                        .sum::<usize>()
                    + 32
            })
            .sum()
    }
}

// ---------- 8. Experience cache (HDC prompt -> verified IR) ----------
pub const HV_BITS: usize = 1024;
pub fn prompt_hv(prompt: &str) -> [u64; HV_BITS / 64] {
    // Bundle token hypervectors by majority vote.
    let mut counts = [0i32; HV_BITS];
    for (pos, w) in toks(prompt).iter().enumerate() {
        let mut h = hash64(w) ^ (pos as u64).wrapping_mul(0x9e3779b97f4a7c15);
        for chunk in 0..HV_BITS / 64 {
            h = splitmix(h ^ chunk as u64);
            for bit in 0..64 {
                if (h >> bit) & 1 == 1 {
                    counts[chunk * 64 + bit] += 1;
                } else {
                    counts[chunk * 64 + bit] -= 1;
                }
            }
        }
    }
    let mut hv = [0u64; HV_BITS / 64];
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            hv[i / 64] |= 1u64 << (i % 64);
        }
    }
    hv
}
#[derive(Clone, Debug)]
pub struct ExperienceCache {
    pub entries: Vec<([u64; HV_BITS / 64], String)>, // hv, verified IR text
}
impl ExperienceCache {
    pub fn new() -> Self {
        ExperienceCache { entries: vec![] }
    }
    /// Only verified IR is retained (verifier-gated learning).
    pub fn retain_verified(&mut self, prompt: &str, ir: &str, verified: bool) -> bool {
        if !verified || parse_ir(ir).is_none() {
            return false;
        }
        let hv = prompt_hv(prompt);
        if let Some(e) = self.entries.iter_mut().find(|(h, _)| *h == hv) {
            e.1 = ir.to_string();
            return true;
        }
        self.entries.push((hv, ir.to_string()));
        if self.entries.len() > 1024 {
            self.entries.remove(0);
        }
        true
    }
    pub fn lookup(&self, prompt: &str) -> Option<(String, f32)> {
        let hv = prompt_hv(prompt);
        let mut best: Option<(f32, &String)> = None;
        for (h, ir) in &self.entries {
            let dist: u32 = h
                .iter()
                .zip(hv.iter())
                .map(|(a, b)| (a ^ b).count_ones())
                .sum();
            let sim = 1.0 - dist as f32 / HV_BITS as f32;
            if best.as_ref().map(|(bs, _)| sim > *bs).unwrap_or(true) {
                best = Some((sim, ir));
            }
        }
        let (sim, ir) = best?;
        if sim >= 0.80 {
            Some((ir.clone(), sim))
        } else {
            None
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.entries.len() * (HV_BITS / 8 + 48)
    }
}

// ---------- 9. Compact IR + seeded fallback protocol ----------
/// Prefix-opcode encoding: far smaller than text IR, so the
/// seeded expert receives/produces minimal tokens/bytes.
pub fn encode_ir(e: &Ir, out: &mut Vec<u8>) {
    match e {
        Ir::Int(v) => {
            out.push(0x01);
            let mut z = ((*v << 1) ^ (*v >> 63)) as u64;
            loop {
                let b = (z & 0x7f) as u8;
                z >>= 7;
                if z == 0 {
                    out.push(b);
                    break;
                }
                out.push(b | 0x80);
            }
        }
        Ir::Var(n) => {
            out.push(0x02);
            out.push(n.len() as u8);
            out.extend_from_slice(n.as_bytes());
        }
        Ir::Hole(i) => {
            out.push(0x03);
            out.push(*i as u8);
        }
        Ir::Str(s) => {
            out.push(0x04);
            out.extend_from_slice(&(s.len() as u16).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        Ir::Bin(op, a, b) => {
            out.push(0x10 + (*op as u8 % 16));
            out.push(*op as u8);
            encode_ir(a, out);
            encode_ir(b, out);
        }
        Ir::Call(n, args) => {
            out.push(0x20);
            out.push(n.len() as u8);
            out.extend_from_slice(n.as_bytes());
            out.push(args.len() as u8);
            for a in args {
                encode_ir(a, out);
            }
        }
    }
}
pub fn decode_ir(bytes: &[u8]) -> Option<Ir> {
    fn dec(b: &[u8], i: &mut usize) -> Option<Ir> {
        let tag = *b.get(*i)?;
        *i += 1;
        match tag {
            0x01 => {
                let mut z: u64 = 0;
                let mut shift = 0;
                loop {
                    let byte = *b.get(*i)?;
                    *i += 1;
                    z |= ((byte & 0x7f) as u64) << shift;
                    if byte & 0x80 == 0 {
                        break;
                    }
                    shift += 7;
                    if shift > 63 {
                        return None;
                    }
                }
                Some(Ir::Int(((z >> 1) as i64) ^ -((z & 1) as i64)))
            }
            0x02 => {
                let len = *b.get(*i)? as usize;
                *i += 1;
                let s = std::str::from_utf8(b.get(*i..*i + len)?).ok()?;
                *i += len;
                Some(Ir::Var(s.to_string()))
            }
            0x03 => {
                let v = *b.get(*i)?;
                *i += 1;
                Some(Ir::Hole(v as usize))
            }
            0x04 => {
                let len = u16::from_le_bytes(b.get(*i..*i + 2)?.try_into().ok()?) as usize;
                *i += 2;
                let s = std::str::from_utf8(b.get(*i..*i + len)?).ok()?;
                *i += len;
                Some(Ir::Str(s.to_string()))
            }
            0x20 => {
                let len = *b.get(*i)? as usize;
                *i += 1;
                let n = std::str::from_utf8(b.get(*i..*i + len)?).ok()?.to_string();
                *i += len;
                let argc = *b.get(*i)? as usize;
                *i += 1;
                let mut args = Vec::new();
                for _ in 0..argc {
                    args.push(dec(b, i)?);
                }
                Some(Ir::Call(n, args))
            }
            t if (0x10..0x20).contains(&t) => {
                let op = *b.get(*i)? as char;
                *i += 1;
                let a = dec(b, i)?;
                let bb = dec(b, i)?;
                Some(Ir::Bin(op, Box::new(a), Box::new(bb)))
            }
            _ => None,
        }
    }
    let mut i = 0;
    let e = dec(bytes, &mut i)?;
    if i == bytes.len() {
        Some(e)
    } else {
        None
    }
}
fn checksum(bytes: &[u8]) -> u32 {
    let mut h = 0x811c9dc5u32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}
/// Seeded-fallback packet: KEIMIR1 | gate | len | compact IR
/// payload | checksum. Pseudo emits this when Gate3 fires;
/// seeded expert replies with the same packet shape carrying
/// the completed IR, which pseudo verifies before serving.
pub fn fallback_packet(ir: &Ir, gate_score: f32) -> Vec<u8> {
    let mut payload = Vec::new();
    encode_ir(ir, &mut payload);
    let mut out = Vec::new();
    out.extend_from_slice(b"KEIMIR1\0");
    out.push((gate_score.clamp(0.0, 1.0) * 255.0) as u8);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    out.extend_from_slice(&checksum(&payload).to_le_bytes());
    out
}
pub fn parse_fallback_packet(bytes: &[u8]) -> Option<(Ir, f32)> {
    if bytes.len() < 17 || &bytes[..8] != b"KEIMIR1\0" {
        return None;
    }
    let gate = bytes[8] as f32 / 255.0;
    let len = u32::from_le_bytes(bytes[9..13].try_into().ok()?) as usize;
    let payload = bytes.get(13..13 + len)?;
    let sum = u32::from_le_bytes(bytes.get(13 + len..17 + len)?.try_into().ok()?);
    if sum != checksum(payload) {
        return None;
    }
    Some((decode_ir(payload)?, gate))
}

// ---------- 10. Gate1/2/3 confidence cascade ----------
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    Exact,
    Pseudo,
    Seeded,
}
#[derive(Clone, Copy, Debug)]
pub struct GateSignals {
    pub exact_conf: f32,  // cache/rules hit confidence
    pub pseudo_conf: f32, // best pseudo mechanism confidence
    pub coverage: f32,    // fraction of request covered
    pub novelty: f32,     // JEPA energy / unfamiliarity 0..1
    pub verifier: f32,    // deterministic verifier score
}
#[derive(Clone, Copy, Debug)]
pub struct GateDecision {
    pub gate: Gate,
    pub score: f32,
    pub serve: bool,
}
pub fn gate_decide(s: &GateSignals) -> GateDecision {
    if s.exact_conf >= 0.98 {
        return GateDecision {
            gate: Gate::Exact,
            score: s.exact_conf,
            serve: true,
        };
    }
    let score = 0.55 * s.pseudo_conf + 0.30 * s.coverage + 0.15 * s.verifier - 0.20 * s.novelty;
    if s.pseudo_conf >= 0.80 && score >= 0.72 {
        GateDecision {
            gate: Gate::Pseudo,
            score,
            serve: true,
        }
    } else {
        // Gate3: seeded expert via compact-IR fallback packet.
        GateDecision {
            gate: Gate::Seeded,
            score,
            serve: false,
        }
    }
}
#[derive(Default, Clone, Debug)]
pub struct GateStats {
    pub exact: usize,
    pub pseudo: usize,
    pub seeded: usize,
}
impl GateStats {
    pub fn record(&mut self, d: &GateDecision) {
        match d.gate {
            Gate::Exact => self.exact += 1,
            Gate::Pseudo => self.pseudo += 1,
            Gate::Seeded => self.seeded += 1,
        }
    }
    pub fn expert_wake_rate(&self) -> f32 {
        let total = self.exact + self.pseudo + self.seeded;
        if total == 0 {
            0.0
        } else {
            self.seeded as f32 / total as f32
        }
    }
}

// ---------- engine dispatch (cascade Tier::Pseudo) ----------
/// Stateful holder: FM corpus, Random Indexing, AIML, CBR,
/// experience cache, gate stats. Explicit shapes only
/// (anti-hijack), except AIML exact-ish patterns and ATN
/// command shapes which are unambiguous.
#[derive(Clone, Debug)]
pub struct IrEngine {
    pub fm: Option<FmIndex>,
    pub ri: RandomIndexing,
    pub aiml: AimlEngine,
    pub cases: CaseBase,
    pub experience: ExperienceCache,
    pub atn: Atn,
    pub gates: GateStats,
    pub last_that: Option<String>,
}
impl IrEngine {
    pub fn new() -> IrEngine {
        IrEngine {
            fm: None,
            ri: RandomIndexing::new(512),
            aiml: AimlEngine::with_builtins(),
            cases: CaseBase::new(),
            experience: ExperienceCache::new(),
            atn: Atn::builtin(),
            gates: GateStats::default(),
            last_that: None,
        }
    }
    pub fn resident_bytes(&self) -> usize {
        self.fm.as_ref().map(|f| f.resident_bytes()).unwrap_or(0)
            + self.ri.resident_bytes()
            + self.aiml.resident_bytes()
            + self.cases.resident_bytes()
            + self.experience.resident_bytes()
            + 1024
    }
    pub fn answer(&mut self, q: &str) -> Option<(String, f32)> {
        let ql = q.trim();
        let lower = ql.to_lowercase();
        // Experience cache: verified IR for near-identical prompt.
        if let Some(rest) = lower.strip_prefix("experience:") {
            return self
                .experience
                .lookup(rest.trim())
                .map(|(ir, sim)| (format!("verified IR (sim {:.2}): {}", sim, ir), 0.95));
        }
        if let Some(rest) = ql
            .strip_prefix("simplify:")
            .or_else(|| ql.strip_prefix("simplify "))
        {
            let (best, class) = simplify_expr(rest.trim())?;
            return Some((format!("{} (e-graph class {})", best, class), 0.97));
        }
        if lower.starts_with("cegis:") {
            return answer_cegis_query(ql);
        }
        if let Some(rest) = lower.strip_prefix("atn:") {
            let ir = self.atn.parse(rest.trim())?;
            return Some((format!("IR: {}", ir), 0.95));
        }
        if let Some(rest) = lower.strip_prefix("aiml:") {
            let out = self.aiml.respond(rest.trim(), self.last_that.as_deref())?;
            self.last_that = Some(out.clone());
            return Some((out, 0.9));
        }
        if let Some(rest) = lower.strip_prefix("similar:") {
            let word = rest.trim();
            let near = self.ri.nearest(word, 5);
            if near.is_empty() {
                return None;
            }
            let list: Vec<String> = near
                .iter()
                .map(|(w, s)| format!("{} ({:.2})", w, s))
                .collect();
            return Some((format!("similar to {}: {}", word, list.join(", ")), 0.85));
        }
        if let Some(rest) = lower.strip_prefix("fm count:") {
            // fm count: PATTERN in TEXT  (builds index on the fly)
            let (pat, text) = rest.split_once(" in ")?;
            let idx = FmIndex::build(text.trim().as_bytes());
            let view = idx.view();
            let n = view.count(pat.trim().as_bytes());
            let locs = view.locate(pat.trim().as_bytes(), 16);
            return Some((format!("{} occurrence(s) at {:?}", n, locs), 0.99));
        }
        if let Some(rest) = ql.strip_prefix("ir:") {
            let e = parse_ir(rest.trim())?;
            let mut bytes = Vec::new();
            encode_ir(&e, &mut bytes);
            let packet = fallback_packet(&e, 0.5);
            return Some((
                format!(
                    "compact IR {} bytes (text {}), fallback packet {} bytes",
                    bytes.len(),
                    rest.trim().len(),
                    packet.len()
                ),
                0.97,
            ));
        }
        if let Some(rest) = lower.strip_prefix("gate:") {
            // gate: exact=0 pseudo=0.9 coverage=1 novelty=0.1 verifier=1
            let mut s = GateSignals {
                exact_conf: 0.0,
                pseudo_conf: 0.0,
                coverage: 0.0,
                novelty: 0.0,
                verifier: 0.0,
            };
            for part in rest.split_whitespace() {
                let (k, v) = part.split_once('=')?;
                let v: f32 = v.parse().ok()?;
                match k {
                    "exact" => s.exact_conf = v,
                    "pseudo" => s.pseudo_conf = v,
                    "coverage" => s.coverage = v,
                    "novelty" => s.novelty = v,
                    "verifier" => s.verifier = v,
                    _ => return None,
                }
            }
            let d = gate_decide(&s);
            self.gates.record(&d);
            return Some((
                format!("gate {:?} score {:.2} serve {}", d.gate, d.score, d.serve),
                0.99,
            ));
        }
        if let Some(rest) = lower.strip_prefix("case:") {
            // case: lang=rust,error=borrow  (retrieval over retained)
            let mut problem = HashMap::new();
            for part in rest.split(',') {
                let (k, v) = part.split_once('=')?;
                problem.insert(k.trim().to_string(), v.trim().to_string());
            }
            let (sol, sim) = self.cases.solve(&problem)?;
            return Some((format!("{} (case sim {:.2})", sol, sim), 0.88));
        }
        None
    }
}
impl Default for IrEngine {
    fn default() -> Self {
        Self::new()
    }
}
pub fn resident_bytes() -> usize {
    1024
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fm_count_locate_serialize() {
        let text = b"the quick brown fox jumps over the lazy dog; the fox runs";
        let idx = FmIndex::build(text);
        let view = idx.view();
        assert_eq!(view.count(b"the"), 3);
        assert_eq!(view.count(b"fox"), 2);
        assert_eq!(view.count(b"zebra"), 0);
        let locs = view.locate(b"fox", 10);
        assert_eq!(locs.len(), 2);
        for &p in &locs {
            assert_eq!(&text[p..p + 3], b"fox");
        }
        // Zero-copy view over the serialized blob (mmap shape).
        let view2 = FmView::parse(idx.bytes()).unwrap();
        assert_eq!(view2.count(b"the"), 3);
    }
    #[test]
    fn random_indexing_semantics() {
        let mut ri = RandomIndexing::new(512);
        for _ in 0..6 {
            ri.train("the cat sat on the mat and the dog sat on the rug", 2);
            ri.train("cats and dogs are common pets at home", 2);
            ri.train("quantum physics studies particles and waves", 2);
        }
        let sim_pets = ri.similarity("cat", "dog").unwrap();
        let sim_far = ri.similarity("cat", "quantum").unwrap_or(0.0);
        assert!(sim_pets > sim_far, "{} vs {}", sim_pets, sim_far);
        assert!(!ri.nearest("cat", 3).is_empty());
    }
    #[test]
    fn egraph_simplifies() {
        assert_eq!(simplify_expr("x + 0").unwrap().0, "x");
        assert_eq!(simplify_expr("x * 1 + 0").unwrap().0, "x");
        assert_eq!(simplify_expr("2 * 3 + x * 0").unwrap().0, "6");
        assert_eq!(simplify_expr("(x + 2) + 3").unwrap().0, "(x + 5)");
        let (best, class) = simplify_expr("x + x").unwrap();
        assert!(best == "(2 * x)" || best == "(x + x)");
        assert!(class >= 2);
        // Soundness spot-check vs evaluation.
        let e = parse_ir("3 * (x + 4) + 0").unwrap();
        let mut g = EGraph::new();
        let (best, _) = g.simplify(&e, 6);
        for x in -3..4 {
            let env: HashMap<String, i64> = [("x".into(), x)].into_iter().collect();
            assert_eq!(e.eval(&env), best.eval(&env));
        }
    }
    #[test]
    fn cegis_with_counterexamples() {
        let sketch = parse_ir("x * ? + ?").unwrap();
        let env = |x: i64| -> HashMap<String, i64> { [("x".to_string(), x)].into_iter().collect() };
        // Weak examples admit wrong candidates; oracle refutes.
        let examples = vec![(env(0), 2)];
        let oracle = |e: &HashMap<String, i64>| Some(3 * e["x"] + 2);
        let r = cegis(&sketch, &examples, Some(&oracle), &["x"]).unwrap();
        assert!(r.counterexamples >= 1);
        for x in -3..7 {
            assert_eq!(r.expr.eval(&env(x)), Some(3 * x + 2));
        }
    }
    #[test]
    fn atn_parses_commands() {
        let atn = Atn::builtin();
        let ir = atn.parse("remind me to call mom tomorrow").unwrap();
        assert_eq!(
            ir.to_string(),
            "remind(task(\"call mom\"), when(\"tomorrow\"))"
        );
        let ir = atn.parse("search for rust egraph").unwrap();
        assert!(ir.to_string().contains("query(\"rust egraph\")"));
        let ir = atn.parse("send report to a@b.com").unwrap();
        assert!(ir.to_string().contains("to(\"a@b.com\")"));
        assert!(atn.parse("flibberty gibbet").is_none());
    }
    #[test]
    fn aiml_patterns_srai_star() {
        let e = AimlEngine::with_builtins();
        assert_eq!(e.respond("hello", None).unwrap(), "Hello. How can I help?");
        assert_eq!(
            e.respond("my name is Stanley", None).unwrap(),
            "Nice to meet you, stanley."
        );
        assert_eq!(e.respond("goodbye", None).unwrap(), "Goodbye.");
        assert_eq!(
            e.respond("i like rust", None).unwrap(),
            "What do you like about rust?"
        );
        assert!(e.respond("quantum chromodynamics please", None).is_none());
    }
    #[test]
    fn cbr_retrieve_adapt_retain() {
        let mut cb = CaseBase::new();
        cb.retain(Case {
            problem: [
                ("lang".into(), "rust".into()),
                ("error".into(), "borrow".into()),
            ]
            .into_iter()
            .collect(),
            solution: "clone the {thing} or restructure borrows in {lang}".into(),
            outcome: 0.9,
        });
        let problem: HashMap<String, String> = [
            ("lang".into(), "rust".into()),
            ("error".into(), "borrow".into()),
            ("thing".into(), "vector".into()),
        ]
        .into_iter()
        .collect();
        let (sol, sim) = cb.solve(&problem).unwrap();
        assert!(sol.contains("clone the vector"));
        assert!(sim >= 0.4);
        let far: HashMap<String, String> = [("lang".into(), "cobol".into())].into_iter().collect();
        assert!(cb.solve(&far).is_none());
    }
    #[test]
    fn experience_cache_verified_only() {
        let mut cache = ExperienceCache::new();
        assert!(!cache.retain_verified("sort a list", "sort(xs)", false));
        assert!(cache.retain_verified("sort a list", "sort(xs)", true));
        let (ir, sim) = cache.lookup("sort a list").unwrap();
        assert_eq!(ir, "sort(xs)");
        assert!(sim > 0.99);
        assert!(cache.lookup("quantum field theory lecture notes").is_none());
    }
    #[test]
    fn compact_ir_roundtrip_packet() {
        let e = parse_ir("add(x * 3, 42)").unwrap();
        let mut bytes = Vec::new();
        encode_ir(&e, &mut bytes);
        assert_eq!(decode_ir(&bytes).unwrap(), e);
        assert!(bytes.len() < e.to_string().len());
        let packet = fallback_packet(&e, 0.42);
        let (back, gate) = parse_fallback_packet(&packet).unwrap();
        assert_eq!(back, e);
        assert!((gate - 0.42).abs() < 0.01);
        let mut corrupt = packet.clone();
        let last = corrupt.len() - 5;
        corrupt[last] ^= 0xff;
        assert!(parse_fallback_packet(&corrupt).is_none());
    }
    #[test]
    fn gates_decide_and_stats() {
        let exact = gate_decide(&GateSignals {
            exact_conf: 1.0,
            pseudo_conf: 0.0,
            coverage: 0.0,
            novelty: 0.0,
            verifier: 0.0,
        });
        assert_eq!(exact.gate, Gate::Exact);
        let pseudo = gate_decide(&GateSignals {
            exact_conf: 0.0,
            pseudo_conf: 0.95,
            coverage: 1.0,
            novelty: 0.1,
            verifier: 1.0,
        });
        assert_eq!(pseudo.gate, Gate::Pseudo);
        assert!(pseudo.serve);
        let seeded = gate_decide(&GateSignals {
            exact_conf: 0.0,
            pseudo_conf: 0.4,
            coverage: 0.3,
            novelty: 0.9,
            verifier: 0.0,
        });
        assert_eq!(seeded.gate, Gate::Seeded);
        assert!(!seeded.serve);
        let mut stats = GateStats::default();
        stats.record(&exact);
        stats.record(&pseudo);
        stats.record(&seeded);
        assert!((stats.expert_wake_rate() - 1.0 / 3.0).abs() < 0.01);
    }
    #[test]
    fn engine_dispatch_shapes() {
        let mut e = IrEngine::new();
        assert!(e.answer("simplify: x * 1 + 0").unwrap().0.starts_with('x'));
        assert!(e.answer("atn: remind me to ship it tomorrow").is_some());
        assert!(e.answer("aiml: hello").is_some());
        assert!(e
            .answer("fm count: fox in the fox and the fox")
            .unwrap()
            .0
            .starts_with('2'));
        assert!(e
            .answer("cegis: x * ? + ? ; x=1->5, x=2->8")
            .unwrap()
            .0
            .contains("synthesized"));
        assert!(e
            .answer("gate: pseudo=0.95 coverage=1 novelty=0 verifier=1")
            .unwrap()
            .0
            .contains("Pseudo"));
        assert!(e.answer("unrelated open ended question here").is_none());
    }
}
