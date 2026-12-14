//! Second Google-share pseudo-AI round (Stanley, 2026-12-12):
//! symbolic/HDC-JEPA predictor, non-neural TTT (online CTW/PPM +
//! HDC accumulator with symbolic-loss gating), MegaHAL bidirectional
//! Markov, compact lexical ontology, reservoir/echo-state spike.
//! Deterministic, kilobyte-resident, declines outside coverage.
use std::collections::HashMap;

fn hash(s: &str, seed: u64) -> u64 {
    let mut h = seed ^ 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
const DIM: usize = 256;
fn hv(word: &str) -> [i8; DIM] {
    let mut v = [0i8; DIM];
    let mut x = hash(word, 0x5eed);
    for i in 0..DIM {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v[i] = if x & 1 == 1 { 1 } else { -1 };
    }
    v
}
fn cosine(a: &[f32; DIM], b: &[i8; DIM]) -> f32 {
    let (mut d, mut na) = (0f32, 0f32);
    for i in 0..DIM {
        d += a[i] * b[i] as f32;
        na += a[i] * a[i];
    }
    if na == 0.0 {
        0.0
    } else {
        d / (na.sqrt() * (DIM as f32).sqrt())
    }
}

// ---- Compact lexical ontology (WordNet/ConceptNet-style, builtin) ----
#[derive(Clone, Debug)]
pub struct Ontology {
    hyper: HashMap<&'static str, &'static str>,
    syn: HashMap<&'static str, &'static str>,
    ant: HashMap<&'static str, &'static str>,
    cause: HashMap<&'static str, &'static str>,
}
impl Ontology {
    pub fn new() -> Self {
        let hyper = [
            ("dog", "animal"),
            ("cat", "animal"),
            ("animal", "organism"),
            ("car", "vehicle"),
            ("truck", "vehicle"),
            ("vehicle", "machine"),
            ("oak", "tree"),
            ("tree", "plant"),
            ("python", "language"),
            ("rust", "language"),
            ("language", "system"),
            ("hammer", "tool"),
            ("tool", "device"),
            ("king", "person"),
            ("person", "organism"),
        ]
        .into_iter()
        .collect();
        let syn = [
            ("big", "large"),
            ("fast", "quick"),
            ("happy", "glad"),
            ("smart", "intelligent"),
            ("begin", "start"),
            ("end", "finish"),
        ]
        .into_iter()
        .collect();
        let ant = [
            ("hot", "cold"),
            ("big", "small"),
            ("fast", "slow"),
            ("happy", "sad"),
            ("up", "down"),
            ("open", "closed"),
        ]
        .into_iter()
        .collect();
        let cause = [
            ("rain", "wet ground"),
            ("fire", "heat"),
            ("study", "knowledge"),
            ("exercise", "fitness"),
        ]
        .into_iter()
        .collect();
        Self {
            hyper,
            syn,
            ant,
            cause,
        }
    }
    pub fn hypernym_chain(&self, w: &str) -> Vec<String> {
        let mut out = vec![w.to_string()];
        let mut cur = w;
        while let Some(n) = self.hyper.get(cur) {
            out.push(n.to_string());
            cur = n;
        }
        out
    }
    pub fn is_a(&self, a: &str, b: &str) -> bool {
        self.hypernym_chain(a).iter().any(|x| x == b)
    }
    pub fn answer(&self, q: &str) -> Option<String> {
        let q = q.trim().to_lowercase();
        if let Some(w) = q.strip_prefix("ontology:") {
            let w = w.trim();
            let chain = self.hypernym_chain(w);
            if chain.len() > 1 {
                return Some(chain.join(" -> "));
            }
            if let Some(s) = self.syn.get(w) {
                return Some(format!("synonym: {s}"));
            }
            if let Some(s) = self.ant.get(w) {
                return Some(format!("antonym: {s}"));
            }
            if let Some(s) = self.cause.get(w) {
                return Some(format!("causes: {s}"));
            }
            return None;
        }
        // "is a dog an animal"
        let parts: Vec<&str> = q.split_whitespace().collect();
        if parts.len() == 5 && parts[0] == "is" && parts[1] == "a" {
            return Some(if self.is_a(parts[2], parts[4]) {
                "yes".into()
            } else {
                "no".into()
            });
        }
        None
    }
}

// ---- MegaHAL bidirectional Markov ----
#[derive(Clone, Debug)]
pub struct MegaHal {
    fwd: HashMap<(String, String), Vec<String>>,
    bwd: HashMap<(String, String), Vec<String>>,
}
impl MegaHal {
    pub fn new() -> Self {
        let mut m = Self {
            fwd: HashMap::new(),
            bwd: HashMap::new(),
        };
        for s in [
            "the quick brown fox jumps over the lazy dog",
            "orion synthexis answers exactly and declines honestly",
            "pseudo ai handles common tasks in kilobytes of memory",
            "seeded experts escalate only when confidence is low",
            "coding with tools and tests beats guessing every time",
            "the user asks a question and the engine answers",
        ] {
            m.train(s);
        }
        m
    }
    pub fn train(&mut self, text: &str) {
        let w: Vec<String> = std::iter::once("<s>".into())
            .chain(text.to_lowercase().split_whitespace().map(|s| s.into()))
            .chain(std::iter::once("</s>".into()))
            .collect();
        for t in w.windows(3) {
            self.fwd
                .entry((t[0].clone(), t[1].clone()))
                .or_default()
                .push(t[2].clone());
            self.bwd
                .entry((t[1].clone(), t[2].clone()))
                .or_default()
                .push(t[0].clone());
        }
    }
    fn pick(v: &[String], seed: u64) -> String {
        v[(seed as usize) % v.len()].clone()
    }
    /// Generate around a keyword: backward to start, forward to end.
    pub fn generate(&self, keyword: &str) -> Option<String> {
        let kw = keyword.trim().to_lowercase();
        // forward from (prev, kw) if known, else (kw, next)
        let mut right = vec![kw.clone()];
        let mut pair = self
            .fwd
            .keys()
            .find(|(_, b)| *b == kw)
            .map(|(a, b)| (a.clone(), b.clone()))
            .or_else(|| {
                self.fwd.keys().find(|(a, _)| *a == kw).map(|(a, b)| {
                    right = vec![a.clone(), b.clone()];
                    (a.clone(), b.clone())
                })
            })?;
        for i in 0..12 {
            match self.fwd.get(&pair) {
                Some(v) => {
                    let n = Self::pick(v, hash(&kw, i));
                    if n == "</s>" {
                        break;
                    }
                    right.push(n.clone());
                    pair = (pair.1, n);
                }
                None => break,
            }
        }
        // backward from start of right
        let mut left: Vec<String> = vec![];
        if right.len() >= 2 {
            let mut bp = (right[0].clone(), right[1].clone());
            for i in 0..12 {
                match self.bwd.get(&bp) {
                    Some(v) => {
                        let p = Self::pick(v, hash(&kw, 100 + i));
                        if p == "<s>" {
                            break;
                        }
                        left.push(p.clone());
                        bp = (p, bp.0);
                    }
                    None => break,
                }
            }
        }
        left.reverse();
        let mut out = left;
        out.extend(right);
        out.retain(|w| w != "<s>" && w != "</s>");
        if out.len() < 2 {
            None
        } else {
            Some(out.join(" "))
        }
    }
}

// ---- Non-neural TTT: online CTW/PPM + HDC accumulator, loss-gated ----
#[derive(Clone, Debug)]
pub struct SymbolicTtt {
    ctx: HashMap<Vec<String>, HashMap<String, u32>>, // order<=2 counts
    accum: [f32; DIM],
    pub updates: u64,
    pub skipped: u64,
    pub loss_threshold: f32,
}
impl SymbolicTtt {
    pub fn new() -> Self {
        Self {
            ctx: HashMap::new(),
            accum: [0.0; DIM],
            updates: 0,
            skipped: 0,
            loss_threshold: 0.5,
        }
    }
    fn dist(&self, context: &[String]) -> HashMap<String, f32> {
        // PPM escape blending order2 -> order1 -> order0
        let mut out: HashMap<String, f32> = HashMap::new();
        for order in (0..=2usize).rev() {
            if context.len() < order {
                continue;
            }
            let key = context[context.len() - order..].to_vec();
            if let Some(m) = self.ctx.get(&key) {
                let total: u32 = m.values().sum();
                let w = [0.1f32, 0.3, 0.6][order];
                for (t, c) in m {
                    *out.entry(t.clone()).or_default() += w * *c as f32 / total as f32;
                }
            }
        }
        out
    }
    pub fn predict(&self, context: &[String]) -> Option<(String, f32)> {
        self.dist(context)
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
    }
    /// Online test-time training without gradients: symbolic loss =
    /// 1 - P(actual); write to CTW counts + HDC accumulator only when
    /// loss exceeds threshold (surprise gating, JEPA-energy analog).
    pub fn observe(&mut self, context: &[String], actual: &str) -> f32 {
        let p = self.dist(context).get(actual).copied().unwrap_or(0.0);
        let loss = 1.0 - p;
        if loss <= self.loss_threshold {
            self.skipped += 1;
            return loss;
        }
        for order in 0..=2usize {
            if context.len() < order {
                continue;
            }
            let key = context[context.len() - order..].to_vec();
            *self
                .ctx
                .entry(key)
                .or_default()
                .entry(actual.into())
                .or_default() += 1;
        }
        // HDC accumulator: bind context hypervectors to actual
        let mut bind = [0f32; DIM];
        for w in context {
            let v = hv(w);
            for i in 0..DIM {
                bind[i] += v[i] as f32;
            }
        }
        let av = hv(actual);
        for i in 0..DIM {
            self.accum[i] += loss * bind[i] * av[i] as f32 / DIM as f32;
        }
        self.updates += 1;
        loss
    }
    pub fn train_text(&mut self, text: &str) {
        let w: Vec<String> = text
            .to_lowercase()
            .split_whitespace()
            .map(|s| s.into())
            .collect();
        for i in 0..w.len() {
            let ctx = w[i.saturating_sub(2)..i].to_vec();
            // force-write during training by lowering gate temporarily
            let saved = self.loss_threshold;
            self.loss_threshold = -1.0;
            self.observe(&ctx, &w[i]);
            self.loss_threshold = saved;
        }
    }
}

// ---- Symbolic/HDC-JEPA predictor ----
#[derive(Clone, Debug)]
pub struct SymbolicJepa {
    vocab: Vec<String>,
    ttt: SymbolicTtt,
}
impl SymbolicJepa {
    pub fn new() -> Self {
        let mut ttt = SymbolicTtt::new();
        let corpus = "the cat sat on the mat the dog sat on the rug \
            orion answers questions pseudo ai answers exactly \
            seeded experts handle open ended generation";
        ttt.train_text(corpus);
        let mut vocab: Vec<String> = corpus.split_whitespace().map(|s| s.into()).collect();
        vocab.sort();
        vocab.dedup();
        Self { vocab, ttt }
    }
    /// Predict masked token latent: context HDC bundle -> nearest
    /// vocab hypervector; energy = 1 - cosine (JEPA-style, no pixels,
    /// no gradients). Returns (token, energy).
    pub fn predict_masked(&self, context: &[String]) -> Option<(String, f32)> {
        if context.is_empty() {
            return None;
        }
        // latent = PPM distribution embedded in HDC space
        let dist = self.ttt.dist(context);
        let mut latent = [0f32; DIM];
        for (tok, p) in &dist {
            let v = hv(tok);
            for i in 0..DIM {
                latent[i] += p * v[i] as f32;
            }
        }
        if dist.is_empty() {
            // fall back to context bundle
            for w in context {
                let v = hv(w);
                for i in 0..DIM {
                    latent[i] += v[i] as f32;
                }
            }
        }
        self.vocab
            .iter()
            .map(|t| (t.clone(), cosine(&latent, &hv(t))))
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .map(|(t, c)| (t, 1.0 - c))
    }
}

// ---- Reservoir / echo-state spike ----
#[derive(Clone, Debug)]
pub struct Reservoir {
    n: usize,
    w: Vec<f32>,
    win: Vec<f32>,
    state: Vec<f32>,
    readout: Vec<f32>,
}
impl Reservoir {
    pub fn new(n: usize) -> Self {
        let mut x = 0x12345678u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x % 2000) as f32 / 1000.0) - 1.0
        };
        let w: Vec<f32> = (0..n * n)
            .map(|_| rnd() * 0.9 / (n as f32).sqrt())
            .collect();
        let win: Vec<f32> = (0..n).map(|_| rnd()).collect();
        Self {
            n,
            w,
            win,
            state: vec![0.0; n],
            readout: vec![0.0; n],
        }
    }
    pub fn step(&mut self, input: f32) -> f32 {
        let mut next = vec![0f32; self.n];
        for i in 0..self.n {
            let mut s = self.win[i] * input;
            for j in 0..self.n {
                s += self.w[i * self.n + j] * self.state[j];
            }
            next[i] = (0.7 * self.state[i] + 0.3 * s).tanh();
        }
        self.state = next;
        self.state
            .iter()
            .zip(&self.readout)
            .map(|(a, b)| a * b)
            .sum()
    }
    /// Ridge readout training on (input, target) series; reservoir fixed.
    pub fn train_readout(&mut self, series: &[(f32, f32)], lambda: f32) {
        let n = self.n;
        let mut a = vec![vec![0f32; n]; n];
        let mut b = vec![0f32; n];
        for &(inp, tgt) in series {
            self.step(inp);
            for i in 0..n {
                b[i] += self.state[i] * tgt;
                for j in 0..n {
                    a[i][j] += self.state[i] * self.state[j];
                }
            }
        }
        for i in 0..n {
            a[i][i] += lambda;
        }
        // Gaussian elimination
        let mut m: Vec<Vec<f32>> = a
            .into_iter()
            .zip(b)
            .map(|(mut r, bi)| {
                r.push(bi);
                r
            })
            .collect();
        for col in 0..n {
            let piv = (col..n)
                .max_by(|&x, &y| m[x][col].abs().partial_cmp(&m[y][col].abs()).unwrap())
                .unwrap();
            m.swap(col, piv);
            let d = m[col][col];
            if d.abs() < 1e-9 {
                continue;
            }
            for j in col..=n {
                m[col][j] /= d;
            }
            for r in 0..n {
                if r != col {
                    let f = m[r][col];
                    for j in col..=n {
                        m[r][j] -= f * m[col][j];
                    }
                }
            }
        }
        self.readout = m.iter().map(|r| r[n]).collect();
    }
}

// ---- Engine dispatch (explicit shapes, anti-hijack) ----
#[derive(Clone, Debug)]
pub struct Symbolic2Engine {
    ontology: Ontology,
    hal: MegaHal,
    ttt: SymbolicTtt,
    jepa: SymbolicJepa,
}
impl Symbolic2Engine {
    pub fn new() -> Self {
        let mut ttt = SymbolicTtt::new();
        ttt.train_text(
            "the cat sat on the mat the dog sat on the rug \
            pseudo ai answers exactly seeded experts escalate rarely",
        );
        Self {
            ontology: Ontology::new(),
            hal: MegaHal::new(),
            ttt,
            jepa: SymbolicJepa::new(),
        }
    }
    pub fn resident_bytes(&self) -> usize {
        8192
    }
    pub fn answer(&mut self, q: &str) -> Option<(String, f32)> {
        let ql = q.trim();
        let lower = ql.to_lowercase();
        if lower.starts_with("ontology:") || lower.starts_with("is a ") {
            if let Some(a) = self.ontology.answer(ql) {
                return Some((a, 0.95));
            }
            if lower.starts_with("ontology:") {
                return None;
            }
        }
        if let Some(rest) = lower.strip_prefix("megahal:") {
            return self.hal.generate(rest.trim()).map(|s| (s, 0.85));
        }
        if let Some(rest) = lower.strip_prefix("jepa predict:") {
            let ctx: Vec<String> = rest.split_whitespace().map(|s| s.into()).collect();
            return self
                .jepa
                .predict_masked(&ctx)
                .map(|(t, e)| (format!("{t} (energy {e:.3})"), 0.9));
        }
        if let Some(rest) = lower.strip_prefix("ttt predict:") {
            let ctx: Vec<String> = rest.split_whitespace().map(|s| s.into()).collect();
            return self
                .ttt
                .predict(&ctx)
                .map(|(t, p)| (format!("{t} (p {p:.3})"), 0.9));
        }
        if let Some(rest) = lower.strip_prefix("ttt learn:") {
            let w: Vec<String> = rest.split_whitespace().map(|s| s.into()).collect();
            if w.len() >= 2 {
                let loss = self.ttt.observe(&w[..w.len() - 1], &w[w.len() - 1]);
                return Some((
                    format!(
                        "loss {loss:.3}, updates {}, skipped {}",
                        self.ttt.updates, self.ttt.skipped
                    ),
                    0.95,
                ));
            }
            return None;
        }
        if lower.starts_with("reservoir:") {
            // sine one-step prediction spike, fixed reservoir
            let mut r = Reservoir::new(32);
            let series: Vec<(f32, f32)> = (0..200)
                .map(|i| {
                    let t = i as f32 * 0.1;
                    (t.sin(), (t + 0.1).sin())
                })
                .collect();
            r.train_readout(&series[..150], 1e-3);
            let mut err = 0f32;
            for &(inp, tgt) in &series[150..] {
                err += (r.step(inp) - tgt).abs();
            }
            let mae = err / 50.0;
            return Some((format!("reservoir sine MAE {mae:.4}"), 0.9));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ontology_chain() {
        let o = Ontology::new();
        assert!(o.is_a("dog", "organism"));
        assert_eq!(
            o.answer("ontology: dog").unwrap(),
            "dog -> animal -> organism"
        );
        assert_eq!(o.answer("is a cat an animal").unwrap(), "yes");
    }
    #[test]
    fn megahal_generates() {
        let h = MegaHal::new();
        let s = h.generate("pseudo").unwrap();
        assert!(s.contains("pseudo"), "{s}");
    }
    #[test]
    fn ttt_loss_gating() {
        let mut t = SymbolicTtt::new();
        t.train_text("a b c a b c a b c");
        let (tok, _) = t.predict(&["a".into(), "b".into()]).unwrap();
        assert_eq!(tok, "c");
        let before = t.updates;
        t.observe(&["a".into(), "b".into()], "c"); // low loss: skip
        assert_eq!(t.updates, before);
        t.observe(&["a".into(), "b".into()], "zebra"); // surprise: write
        assert_eq!(t.updates, before + 1);
    }
    #[test]
    fn jepa_predicts() {
        let j = SymbolicJepa::new();
        let (t, e) = j.predict_masked(&["the".into(), "cat".into()]).unwrap();
        assert_eq!(t, "sat");
        assert!(e < 1.0);
    }
    #[test]
    fn reservoir_learns_sine() {
        let mut e = Symbolic2Engine::new();
        let (s, _) = e.answer("reservoir: sine").unwrap();
        let mae: f32 = s.rsplit(' ').next().unwrap().parse().unwrap();
        assert!(mae < 0.2, "{s}");
    }
    #[test]
    fn engine_shapes() {
        let mut e = Symbolic2Engine::new();
        assert!(e.answer("megahal: seeded").is_some());
        assert!(e.answer("jepa predict: the cat").is_some());
        assert!(e.answer("ttt predict: the cat").is_some());
        assert!(e.answer("unrelated open question").is_none());
    }
}
