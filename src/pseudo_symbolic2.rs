//! Second Google-share pseudo-AI round (Stanley, 2026-12-12):
//! symbolic/HDC-JEPA predictor, non-neural TTT (online CTW/PPM +
//! HDC accumulator with symbolic-loss gating), MegaHAL bidirectional
//! Markov, compact lexical ontology, reservoir/echo-state spike.
//! Deterministic, explicitly bounded local mechanisms; no broad language-quality claim.
use serde::{Deserialize, Serialize};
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

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.hyper.capacity() + self.syn.capacity() + self.ant.capacity() + self.cause.capacity())
                * std::mem::size_of::<(&'static str, &'static str)>()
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
            "optional model routes are used only when confidence is low",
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

    fn resident_bytes(&self) -> usize {
        let estimate = |map: &HashMap<(String, String), Vec<String>>| {
            map.capacity() * std::mem::size_of::<((String, String), Vec<String>)>()
                + map
                    .iter()
                    .map(|((first, second), next)| {
                        first.capacity()
                            + second.capacity()
                            + next.capacity() * std::mem::size_of::<String>()
                            + next.iter().map(String::capacity).sum::<usize>()
                    })
                    .sum::<usize>()
        };
        std::mem::size_of::<Self>() + estimate(&self.fwd) + estimate(&self.bwd)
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
const MAX_TTT_CONTEXTS: usize = 256;
const MAX_TTT_NEXT_TOKENS: usize = 16;
const MAX_TTT_TOKEN_CHARS: usize = 32;
const MAX_TTT_TRAIN_TOKENS: usize = 512;
const MAX_SYMBOLIC2_QUERY_CHARS: usize = 16_384;
const MAX_SYMBOLIC2_AUX_STATE_BYTES: usize = 1024 * 1024;
const MAX_LEARNED_TEACHER_RECORD_IDS: usize = 512;

fn bounded_ttt_token(token: &str) -> String {
    token
        .to_lowercase()
        .chars()
        .take(MAX_TTT_TOKEN_CHARS)
        .collect()
}

fn bounded_ttt_context(context: &[String]) -> Vec<String> {
    context
        .iter()
        .rev()
        .take(2)
        .map(|token| bounded_ttt_token(token))
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect()
}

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
        // PPM escape blending order2 -> order1 -> order0. Token count and
        // width are bounded at this boundary, including prediction callers.
        let bounded_context = bounded_ttt_context(context);
        let context = bounded_context.as_slice();
        let mut out: HashMap<String, f32> = HashMap::new();
        for order in (0..=2usize).rev() {
            if context.len() < order {
                continue;
            }
            let key = context[context.len() - order..].to_vec();
            if let Some(m) = self.ctx.get(&key) {
                let total: u64 = m.values().map(|count| u64::from(*count)).sum();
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
        let context = bounded_ttt_context(context);
        let actual = bounded_ttt_token(actual);
        if actual.is_empty() {
            self.skipped = self.skipped.saturating_add(1);
            return 1.0;
        }
        let p = self.dist(&context).get(&actual).copied().unwrap_or(0.0);
        let loss = 1.0 - p;
        if loss <= self.loss_threshold {
            self.skipped = self.skipped.saturating_add(1);
            return loss;
        }
        for order in 0..=2usize {
            if context.len() < order {
                continue;
            }
            let key = context[context.len() - order..].to_vec();
            if !self.ctx.contains_key(&key) && self.ctx.len() >= MAX_TTT_CONTEXTS {
                if let Some(victim) = self.ctx.keys().min().cloned() {
                    self.ctx.remove(&victim);
                }
            }
            let bucket = self.ctx.entry(key).or_default();
            if !bucket.contains_key(&actual) && bucket.len() >= MAX_TTT_NEXT_TOKENS {
                if let Some(victim) = bucket
                    .iter()
                    .min_by(|(left_token, left_count), (right_token, right_count)| {
                        left_count.cmp(right_count).then_with(|| left_token.cmp(right_token))
                    })
                    .map(|(token, _)| token.clone())
                {
                    bucket.remove(&victim);
                }
            }
            let count = bucket.entry(actual.clone()).or_default();
            *count = count.saturating_add(1);
        }
        // HDC accumulator: bind context hypervectors to actual.
        let mut bind = [0f32; DIM];
        for word in &context {
            let vector = hv(word);
            for i in 0..DIM {
                bind[i] += vector[i] as f32;
            }
        }
        let actual_vector = hv(&actual);
        for i in 0..DIM {
            self.accum[i] = (self.accum[i]
                + loss * bind[i] * actual_vector[i] as f32 / DIM as f32)
                .clamp(-64.0, 64.0);
        }
        self.updates = self.updates.saturating_add(1);
        loss
    }
    pub fn train_text(&mut self, text: &str) {
        let w: Vec<String> = text
            .split_whitespace()
            .take(MAX_TTT_TRAIN_TOKENS)
            .map(bounded_ttt_token)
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

    pub fn resident_bytes(&self) -> usize {
        let mut bytes = std::mem::size_of::<Self>()
            + self.ctx.capacity()
                * std::mem::size_of::<(Vec<String>, HashMap<String, u32>)>();
        for (context, next) in &self.ctx {
            bytes = bytes.saturating_add(
                context.capacity() * std::mem::size_of::<String>()
                    + next.capacity() * std::mem::size_of::<(String, u32)>(),
            );
            for token in context {
                bytes = bytes.saturating_add(token.capacity());
            }
            for token in next.keys() {
                bytes = bytes.saturating_add(token.capacity());
            }
        }
        bytes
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
            optional external models provide evidence for open-ended requests";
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
        let bounded_context = bounded_ttt_context(context);
        let context = bounded_context.as_slice();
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

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.vocab.capacity() * std::mem::size_of::<String>()
            + self.vocab.iter().map(String::capacity).sum::<usize>()
            + self.ttt.resident_bytes()
    }
}

// ---- Reservoir / echo-state spike ----
const RESERVOIR_FAN_IN: usize = 3;
const RESERVOIR_FORGETTING: f32 = 0.99;
const RESERVOIR_RIDGE: f32 = 1.0e-2;
const MAX_RESERVOIR_WIDTH: usize = 128;
const MAX_RESERVOIR_STATE_BYTES: usize = 256 * 1024;
const VERIFIED_SURPRISE_STREAK: usize = 4;
const VERIFIED_SURPRISE_THRESHOLD: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct Reservoir {
    n: usize,
    // Three fixed recurrent edges per unit. Coordinates/weights are
    // deterministic and deliberately not generated from a PRNG: Tier 1's
    // no-seeded-weight boundary takes precedence over the prompt's random
    // reservoir wording.
    source: Vec<usize>,
    w: Vec<f32>,
    win: Vec<f32>,
    state: Vec<f32>,
    readout: Vec<f32>,
    // Full covariance for online RLS: O(n^2) f32, bounded by n <= 128.
    covariance: Vec<f32>,
    verified_surprise_streak: usize,
}
impl Reservoir {
    pub fn new(n: usize) -> Self {
        assert!(
            n > 0 && n <= MAX_RESERVOIR_WIDTH,
            "reservoir width out of bounds"
        );
        let mut source = Vec::with_capacity(n * RESERVOIR_FAN_IN);
        let mut w = Vec::with_capacity(n * RESERVOIR_FAN_IN);
        let offsets = [1usize, (n / 3).max(1), (2 * n / 3).max(1)];
        let taps = [0.55f32, -0.30, 0.15];
        for i in 0..n {
            for tap in 0..RESERVOIR_FAN_IN {
                source.push((i + offsets[tap]) % n);
                // Fixed, row-varying sign pattern; no generated weights.
                let sign = if (i * (tap + 3) + tap) % 5 < 2 { -1.0 } else { 1.0 };
                w.push(taps[tap] * sign);
            }
        }
        let win: Vec<f32> = (0..n)
            .map(|i| {
                let centered = ((i * 17 + 5) % 31) as f32 - 15.0;
                centered / 15.0
            })
            .collect();
        let mut reservoir = Self {
            n,
            source,
            w,
            win,
            state: vec![0.0; n],
            readout: vec![0.0; n],
            covariance: vec![0.0; n * n],
            verified_surprise_streak: 0,
        };
        reservoir.reset_rls();
        reservoir
    }

    fn reset_rls(&mut self) {
        self.readout.fill(0.0);
        self.covariance.fill(0.0);
        let precision = 1.0 / RESERVOIR_RIDGE;
        for i in 0..self.n {
            self.covariance[i * self.n + i] = precision;
        }
    }

    fn advance(&mut self, input: f32) {
        let mut next = vec![0.0f32; self.n];
        for i in 0..self.n {
            let mut drive = self.win[i] * input;
            let edge = i * RESERVOIR_FAN_IN;
            for tap in 0..RESERVOIR_FAN_IN {
                drive += self.w[edge + tap] * self.state[self.source[edge + tap]];
            }
            next[i] = (0.7 * self.state[i] + 0.3 * drive).tanh();
        }
        self.state = next;
    }

    pub fn step(&mut self, input: f32) -> f32 {
        self.advance(input);
        self.state.iter().zip(&self.readout).map(|(x, w)| x * w).sum()
    }

    /// One online RLS update using the current reservoir feature vector.
    /// The covariance starts at I / ridge and decays with lambda=0.99.
    pub fn learn_one(&mut self, input: f32, target: f32) -> f32 {
        self.advance(input);
        let prediction: f32 = self
            .state
            .iter()
            .zip(&self.readout)
            .map(|(x, w)| x * w)
            .sum();
        let mut px = vec![0.0f32; self.n];
        for (i, px_i) in px.iter_mut().enumerate() {
            let row = &self.covariance[i * self.n..(i + 1) * self.n];
            *px_i = row.iter().zip(&self.state).map(|(p, x)| p * x).sum();
        }
        let denom = RESERVOIR_FORGETTING
            + self
                .state
                .iter()
                .zip(&px)
                .map(|(x, p)| x * p)
                .sum::<f32>();
        let denom = denom.max(1.0e-6);
        let gain: Vec<f32> = px.iter().map(|p| p / denom).collect();
        let error = target - prediction;
        for i in 0..self.n {
            self.readout[i] += gain[i] * error;
        }
        for i in 0..self.n {
            for j in 0..self.n {
                let idx = i * self.n + j;
                self.covariance[idx] =
                    (self.covariance[idx] - gain[i] * px[j]) / RESERVOIR_FORGETTING;
            }
        }
        // Roundoff can introduce slight asymmetry; restore the covariance's
        // symmetric invariant before the next update.
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                let avg = 0.5 * (self.covariance[i * self.n + j]
                    + self.covariance[j * self.n + i]);
                self.covariance[i * self.n + j] = avg;
                self.covariance[j * self.n + i] = avg;
            }
        }
        prediction
    }

    /// Feed one verifier-approved example into the online learner. Persistent
    /// squared prediction error across four such records widens the state
    /// into a disjoint coordinate block; unverified examples must not call
    /// this method. Returns true iff capacity grew on this example.
    pub fn observe_verified(&mut self, input: f32, target: f32) -> bool {
        let prediction = self.learn_one(input, target);
        let surprise = (target - prediction).powi(2);
        if surprise.is_finite() && surprise > VERIFIED_SURPRISE_THRESHOLD {
            self.verified_surprise_streak = self.verified_surprise_streak.saturating_add(1);
        } else {
            self.verified_surprise_streak = 0;
        }
        if self.verified_surprise_streak >= VERIFIED_SURPRISE_STREAK {
            self.verified_surprise_streak = 0;
            self.grow_disjoint()
        } else {
            false
        }
    }

    fn grow_disjoint(&mut self) -> bool {
        if self.n >= MAX_RESERVOIR_WIDTH {
            return false;
        }
        let old_n = self.n;
        let new_n = (old_n * 2).min(MAX_RESERVOIR_WIDTH);
        let block = new_n - old_n;
        let offsets = [1usize, (block / 3).max(1), (2 * block / 3).max(1)];
        let taps = [0.55f32, -0.30, 0.15];
        for i in old_n..new_n {
            let local = i - old_n;
            for tap in 0..RESERVOIR_FAN_IN {
                // Expanded units connect only to the newly added subspace.
                self.source.push(old_n + (local + offsets[tap]) % block);
                let sign = if (i * (tap + 3) + tap) % 5 < 2 { -1.0 } else { 1.0 };
                self.w.push(taps[tap] * sign);
            }
            let centered = ((i * 17 + 5) % 31) as f32 - 15.0;
            self.win.push(centered / 15.0);
        }

        let mut state = self.state.clone();
        state.resize(new_n, 0.0);
        self.state = state;
        self.readout.resize(new_n, 0.0);
        let mut covariance = vec![0.0f32; new_n * new_n];
        for i in 0..old_n {
            covariance[i * new_n..i * new_n + old_n]
                .copy_from_slice(&self.covariance[i * old_n..(i + 1) * old_n]);
        }
        let precision = 1.0 / RESERVOIR_RIDGE;
        for i in old_n..new_n {
            covariance[i * new_n + i] = precision;
        }
        self.covariance = covariance;
        self.n = new_n;
        true
    }

    /// Online RLS training over an ordered (input, target) stream. Recurrent
    /// state and the readout covariance are reset at the start of the stream.
    pub fn train_readout(&mut self, series: &[(f32, f32)]) {
        self.state.fill(0.0);
        self.verified_surprise_streak = 0;
        self.reset_rls();
        for &(input, target) in series {
            self.learn_one(input, target);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RLSRSV1\0");
        out.extend_from_slice(&(self.n as u32).to_le_bytes());
        out.extend_from_slice(&(self.verified_surprise_streak as u32).to_le_bytes());
        for &source in &self.source {
            out.extend_from_slice(&(source as u32).to_le_bytes());
        }
        for values in [&self.w, &self.win, &self.state, &self.readout, &self.covariance] {
            for &value in values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        let crc = crate::agent_memory::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_RESERVOIR_STATE_BYTES {
            return Err("reservoir state over byte cap".into());
        }
        if bytes.len() < 8 + 8 + 4 {
            return Err("reservoir state too short".into());
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        let want = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crate::agent_memory::crc32(body) != want {
            return Err("reservoir state checksum mismatch".into());
        }
        struct Reader<'a> {
            bytes: &'a [u8],
            pos: usize,
        }
        impl Reader<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                let end = self
                    .pos
                    .checked_add(n)
                    .filter(|&end| end <= self.bytes.len())
                    .ok_or("reservoir state truncated")?;
                let slice = &self.bytes[self.pos..end];
                self.pos = end;
                Ok(slice)
            }
            fn u32(&mut self) -> Result<u32, String> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
                (0..n)
                    .map(|_| {
                        let value = f32::from_le_bytes(self.take(4)?.try_into().unwrap());
                        if value.is_finite() {
                            Ok(value)
                        } else {
                            Err("reservoir state non-finite value".into())
                        }
                    })
                    .collect()
            }
        }
        let mut r = Reader { bytes: body, pos: 0 };
        if r.take(8)? != b"RLSRSV1\0" {
            return Err("reservoir state bad magic".into());
        }
        let n = r.u32()? as usize;
        if n == 0 || n > MAX_RESERVOIR_WIDTH {
            return Err("reservoir state width out of bounds".into());
        }
        let streak = r.u32()? as usize;
        if streak >= VERIFIED_SURPRISE_STREAK {
            return Err("reservoir state surprise streak out of bounds".into());
        }
        let source = (0..n * RESERVOIR_FAN_IN)
            .map(|_| r.u32().map(|value| value as usize))
            .collect::<Result<Vec<_>, _>>()?;
        if source.iter().any(|&index| index >= n) {
            return Err("reservoir state source index out of bounds".into());
        }
        let w = r.f32s(n * RESERVOIR_FAN_IN)?;
        let win = r.f32s(n)?;
        let state = r.f32s(n)?;
        let readout = r.f32s(n)?;
        let covariance = r.f32s(n * n)?;
        if r.pos != body.len() {
            return Err("reservoir state trailing bytes".into());
        }
        let mut reservoir = Reservoir::new(n);
        reservoir.source = source;
        reservoir.w = w;
        reservoir.win = win;
        reservoir.state = state;
        reservoir.readout = readout;
        reservoir.covariance = covariance;
        reservoir.verified_surprise_streak = streak;
        Ok(reservoir)
    }

    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.source.capacity() * std::mem::size_of::<usize>()
            + (self.w.capacity()
                + self.win.capacity()
                + self.state.capacity()
                + self.readout.capacity()
                + self.covariance.capacity())
                * std::mem::size_of::<f32>()
    }
}

// ---- Closed-form multi-horizon liquid cell (CfC-style) ----
const LIQUID_WIDTH: usize = 8;
const LIQUID_HORIZONS: [f32; 3] = [0.25, 1.0, 4.0];

#[derive(Clone, Debug)]
pub struct CfcCell {
    input_weights: Vec<f32>,
    recurrent_weights: Vec<f32>,
    tau_input_weights: Vec<f32>,
    tau_recurrent_weights: Vec<f32>,
    bias: Vec<f32>,
    tau_bias: Vec<f32>,
    states: [[f32; LIQUID_WIDTH]; LIQUID_HORIZONS.len()],
}
impl CfcCell {
    pub fn new() -> Self {
        // Dense, fixed small coefficients: Tier 1 must not initialize neural
        // weights from a seeded PRNG. Fixed dense coefficients, not a
        // trained liquid network.
        let coeff = |i: usize, scale: f32| (((i * 13 + 7) % 17) as f32 - 8.0) * scale / 8.0;
        Self {
            input_weights: (0..LIQUID_WIDTH * LIQUID_WIDTH)
                .map(|i| coeff(i, 0.12))
                .collect(),
            recurrent_weights: (0..LIQUID_WIDTH * LIQUID_WIDTH)
                .map(|i| coeff(i + 5, 0.08))
                .collect(),
            tau_input_weights: (0..LIQUID_WIDTH * LIQUID_WIDTH)
                .map(|i| coeff(i + 9, 0.16))
                .collect(),
            tau_recurrent_weights: (0..LIQUID_WIDTH * LIQUID_WIDTH)
                .map(|i| coeff(i + 3, 0.06))
                .collect(),
            bias: vec![0.0; LIQUID_WIDTH],
            tau_bias: vec![0.5; LIQUID_WIDTH],
            states: [[0.0; LIQUID_WIDTH]; LIQUID_HORIZONS.len()],
        }
    }

    /// Closed-form CfC update at several time horizons; no ODE solver.
    pub fn step(&mut self, input: &[f32; LIQUID_WIDTH], dt: f32) -> [f32; LIQUID_HORIZONS.len()] {
        let dt = dt.clamp(1.0e-4, 10.0);
        for (horizon_index, horizon) in LIQUID_HORIZONS.iter().enumerate() {
            let previous = self.states[horizon_index];
            let mut next = previous;
            for unit in 0..LIQUID_WIDTH {
                let row = unit * LIQUID_WIDTH;
                let drive: f32 = self.input_weights[row..row + LIQUID_WIDTH]
                    .iter()
                    .zip(input.iter())
                    .map(|(w, x)| *w * *x)
                    .sum::<f32>()
                    + self.recurrent_weights[row..row + LIQUID_WIDTH]
                        .iter()
                        .zip(previous.iter())
                        .map(|(w, x)| *w * *x)
                        .sum::<f32>()
                    + self.bias[unit];
                let tau_raw: f32 = self.tau_input_weights[row..row + LIQUID_WIDTH]
                    .iter()
                    .zip(input.iter())
                    .map(|(w, x)| *w * *x)
                    .sum::<f32>()
                    + self.tau_recurrent_weights[row..row + LIQUID_WIDTH]
                        .iter()
                        .zip(previous.iter())
                        .map(|(w, x)| *w * *x)
                        .sum::<f32>()
                    + self.tau_bias[unit];
                let tau = (if tau_raw > 20.0 {
                    tau_raw
                } else {
                    tau_raw.exp().ln_1p()
                })
                .clamp(0.05, 100.0);
                let alpha = (-dt * *horizon / tau).exp();
                let candidate = drive.tanh();
                next[unit] = alpha * previous[unit] + (1.0 - alpha) * candidate;
            }
            self.states[horizon_index] = next;
        }
        let rms = |state: &[f32; LIQUID_WIDTH]| {
            (state.iter().map(|x| x * x).sum::<f32>() / LIQUID_WIDTH as f32).sqrt()
        };
        [rms(&self.states[0]), rms(&self.states[1]), rms(&self.states[2])]
    }

    /// Modest bounded multiplier for the symbolic surprise gate. The fast vs
    /// slow state contrast is a local control heuristic, not a calibrated
    /// uncertainty estimate.
    pub fn surprise_threshold_scale(&self) -> f32 {
        let rms = |state: &[f32; LIQUID_WIDTH]| {
            (state.iter().map(|x| x * x).sum::<f32>() / LIQUID_WIDTH as f32).sqrt()
        };
        (1.0 + 0.2 * (rms(&self.states[2]) - rms(&self.states[0]))).clamp(0.8, 1.2)
    }

    pub fn observe_text(&mut self, text: &str) {
        self.observe_text_modulated(text, &[1.0; LIQUID_WIDTH]);
    }

    fn observe_text_modulated(
        &mut self,
        text: &str,
        feature_gains: &[f32; LIQUID_WIDTH],
    ) {
        for token in text.split_whitespace().take(256) {
            let mut features = [0.0f32; LIQUID_WIDTH];
            let mut count = [0usize; LIQUID_WIDTH];
            for (i, byte) in token.bytes().take(64).enumerate() {
                let slot = i % LIQUID_WIDTH;
                features[slot] += (byte as f32 - 127.5) / 127.5;
                count[slot] += 1;
            }
            for i in 0..LIQUID_WIDTH {
                if count[i] > 0 {
                    let gain = feature_gains[i].clamp(0.875, 1.25);
                    features[i] = features[i] / count[i] as f32 * gain;
                }
            }
            self.step(&features, 1.0);
        }
    }

    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.input_weights.capacity()
                + self.recurrent_weights.capacity()
                + self.tau_input_weights.capacity()
                + self.tau_recurrent_weights.capacity()
                + self.bias.capacity()
                + self.tau_bias.capacity())
                * std::mem::size_of::<f32>()
    }
}

const DEQ_WIDTH: usize = LIQUID_WIDTH * 2;
const DEQ_SYMBOLIC_LANES: usize = 2;
const DEQ_CFC_LANES_PER_HORIZON: usize = (DEQ_WIDTH - DEQ_SYMBOLIC_LANES) / 2;
const DEQ_MIN_ITERATIONS: u8 = 4;
const DEQ_MAX_ITERATIONS: u8 = 32;
const MAX_SURFACE_TEXT_CHARS: usize = 8192;
const MAX_SURFACE_RESPONSE_BYTES: usize = 32 * 1024;
const MAX_DEQ_SOLVER_MICROCALL_BYTES: usize = 256;
const PSEUDO_SURFACE_LEADS: [&str; 6] = [
    "Here’s the key idea: ",
    "A simple way to put it: ",
    "In practical terms: ",
    "The short version is this: ",
    "One useful way to see it: ",
    "Put another way: ",
];

fn specialist_route_weights(query: &str) -> [f32; 3] {
    let intent = crate::natural_intent::route(query).map(|route| route.intent);
    let mix = crate::pseudo_hypernet::generate_expert_mix(query, intent);
    [mix.symbolic, mix.ml_data, mix.media]
}

fn specialist_route_weights_with_mechanism(query: &str, mechanism: &str) -> [f32; 3] {
    let mut weights = specialist_route_weights(query);
    let route = mechanism.to_ascii_lowercase();
    let specialist_index = if ["media", "image", "video", "audio", "music", "ocr"]
        .iter()
        .any(|cue| route.contains(cue))
    {
        Some(2)
    } else if ["ml", "data", "classif", "cluster", "forecast", "regression", "bayes"]
        .iter()
        .any(|cue| route.contains(cue))
    {
        Some(1)
    } else if ["symbolic", "csp", "formal", "equality", "solver", "ontology"]
        .iter()
        .any(|cue| route.contains(cue))
    {
        Some(0)
    } else {
        None
    };
    if let Some(index) = specialist_index {
        for weight in &mut weights {
            *weight *= 0.75;
        }
        weights[index] += 0.25;
    }
    weights
}

fn specialist_lane_gain(index: usize, route_weights: &[f32; 3]) -> f32 {
    // Equal routing weights are neutral (gain 1); recognized task cues
    // adjust each lane by at most 25% without changing its sign.
    0.875 + 0.375 * route_weights[index % route_weights.len()]
}

fn modulate_deq_input(input: &mut [f32; DEQ_WIDTH], route_weights: &[f32; 3]) {
    for (index, value) in input.iter_mut().enumerate() {
        *value *= specialist_lane_gain(index, route_weights);
    }
}

fn specialist_feature_gains(query: &str) -> [f32; LIQUID_WIDTH] {
    let route_weights = specialist_route_weights(query);
    std::array::from_fn(|index| specialist_lane_gain(index, &route_weights))
}

fn symbolic_token_hint(token: &str, probability: f32, latent_feedback: f32) -> f32 {
    let hash = token
        .bytes()
        .take(MAX_TTT_TOKEN_CHARS)
        .fold(0x811c_9dc5u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
        });
    let confidence = if probability.is_finite() {
        probability.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let bits = hash as u16;
    let lexical = (bits as f32 / u16::MAX as f32 * 2.0 - 1.0) * 0.05 * confidence;
    lexical + latent_feedback.clamp(-1.0, 1.0) * 0.01
}

fn interleaved_ttt_ontology_hint(
    ttt: &SymbolicTtt,
    ontology: &Ontology,
    context: &[String],
    ontology_query: Option<&str>,
    latent_feedback: f32,
) -> f32 {
    let token_hint = ttt
        .predict(context)
        .map(|(token, probability)| symbolic_token_hint(&token, probability, latent_feedback))
        .unwrap_or(0.0);
    let ontology_hint = ontology_query
        .and_then(|query| ontology.answer(query))
        .map(|answer| symbolic_token_hint(&answer, 1.0, latent_feedback))
        .unwrap_or(0.0);
    (token_hint + ontology_hint).clamp(-0.06, 0.06)
}

fn bounded_solver_microcall_query<'a>(query: &'a str, iteration: usize) -> Option<&'a str> {
    let trimmed = query.trim_start();
    let explicit_solver = [
        "csp:",
        "equal:",
        "strips:",
        "modelcheck:",
        "bayes:",
        "abstract:",
        "cfg:",
        "dfa:",
        "petri:",
        "petri-deadlocks:",
        "linear:",
        "maxflow:",
        "mst:",
        "simplify:",
        "cegis:",
        "atn:",
    ]
        .iter()
        .any(|prefix| {
            trimmed
                .get(..prefix.len())
                .map_or(false, |head| head.eq_ignore_ascii_case(prefix))
        });
    (iteration == 0 && query.len() <= MAX_DEQ_SOLVER_MICROCALL_BYTES && explicit_solver)
        .then_some(query)
}

fn solver_microcall_hint(query: &str, iteration: usize, latent_feedback: f32) -> f32 {
    let Some(query) = bounded_solver_microcall_query(query, iteration) else {
        return 0.0;
    };
    let Some((prefix, _)) = query.trim().split_once(':') else {
        return 0.0;
    };
    let prefix = prefix.trim().to_ascii_lowercase();
    let answer = match prefix.as_str() {
        "csp" => crate::pseudo_csp::answer(query).map(|answer| (answer.text, answer.confidence)),
        "equal" => crate::pseudo_equality::answer(query)
            .map(|answer| (answer.text, answer.confidence)),
        "strips" | "modelcheck" => crate::pseudo_formal::answer(query)
            .map(|answer| (answer.text, answer.confidence)),
        "bayes" => crate::pseudo_bayes::answer(query)
            .map(|answer| (answer.text, answer.confidence)),
        "abstract" => crate::pseudo_abstract::answer(query)
            .map(|answer| (answer.text, answer.confidence)),
        "simplify" => query
            .trim()
            .split_once(':')
            .and_then(|(_, expression)| crate::pseudo_ir::simplify_expr(expression.trim()))
            .map(|(result, class)| (format!("{result} (e-graph class {class})"), 0.97)),
        "cegis" => crate::pseudo_ir::answer_cegis_query(query),
        "atn" => query
            .trim()
            .split_once(':')
            .and_then(|(_, input)| crate::pseudo_ir::Atn::builtin().parse(input.trim()))
            .map(|ir| (format!("IR: {ir}"), 0.95)),
        "cfg" | "dfa" | "petri" | "petri-deadlocks" | "linear" | "maxflow" | "mst" => {
            crate::pseudo_foundations::answer(query)
                .map(|answer| (answer.text, answer.confidence))
        }
        _ => None,
    };
    answer
        .map(|(text, confidence)| symbolic_token_hint(&text, confidence, latent_feedback))
        .unwrap_or(0.0)
}

fn forward_forward_contrastive_hint(positive: f32, negative: f32) -> f32 {
    if !positive.is_finite() || !negative.is_finite() {
        return 0.0;
    }
    let positive = positive.clamp(0.0, 1.0e6);
    let negative = negative.clamp(0.0, 1.0e6);
    (0.05 * (positive - negative) / (1.0 + positive + negative)).clamp(-0.05, 0.05)
}

fn looks_like_markdown_structure(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
    let marked = lines
        .iter()
        .filter(|line| {
            line.starts_with('#') || line.starts_with('|')
                || line.starts_with("- ")
                || line.starts_with("* ")
                || line.starts_with("+ ")
                || line
                    .split_once('.')
                    .is_some_and(|(number, rest)| {
                        !number.is_empty()
                            && number.chars().all(|character| character.is_ascii_digit())
                            && rest.starts_with(' ')
                    })
        })
        .count();
    marked >= 2 && marked * 2 >= lines.len()
}

fn has_discourse_opening(text: &str) -> bool {
    let lower = text.trim_start().to_ascii_lowercase();
    [
        "yes,", "yes.", "no,", "no.", "the answer is ", "to answer that,",
        "in short,", "in summary,", "for example,", "for instance,", "because ",
        "first,", "second,", "well,", "actually,", "however,", "here is ",
        "here's ",
    ]
    .iter()
    .any(|opening| lower.starts_with(*opening))
}

pub fn is_naturalizable_response(text: &str, mechanism: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() > MAX_SURFACE_RESPONSE_BYTES {
        return false;
    }
    let mechanism = mechanism.to_ascii_lowercase();
    let non_prose_payload = trimmed.chars().all(|character| !character.is_alphabetic());
    let looks_like_code = trimmed.lines().any(|line| {
        let line = line.trim_start();
        [
            "fn ", "pub ", "use ", "let ", "const ", "function ", "def ", "class ",
            "import ", "export ", "impl ", "struct ", "enum ", "trait ", "mod ",
            "#include", "SELECT ", "CREATE ", "<html", "</",
        ]
        .iter()
        .any(|marker| line.starts_with(marker))
            || line.contains("=>")
    });
    let letter_choice = trimmed.len() > 2
        && trimmed.as_bytes()[0].is_ascii_uppercase() && trimmed.as_bytes()[1] == b'.';
    if letter_choice
        || trimmed.chars().count() < 120
        || trimmed.split_whitespace().count() < 18
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.contains('`')
        || non_prose_payload
        || looks_like_code
        || looks_like_markdown_structure(trimmed)
        || ["code", "json", "tool", "citation", "math", "template"]
            .iter()
            .any(|kind| mechanism.contains(kind))
    {
        return false;
    }
    serde_json::from_str::<serde_json::Value>(trimmed).is_err()
}

#[derive(Clone, Debug)]
struct DenseDeq {
    recurrent_weights: [f32; DEQ_WIDTH * DEQ_WIDTH],
    input_weights: [f32; DEQ_WIDTH * DEQ_WIDTH],
    iterations: u8,
}

impl DenseDeq {
    fn new() -> Self {
        let recurrent_weights = std::array::from_fn(|index| {
            let row = index / DEQ_WIDTH;
            let column = index % DEQ_WIDTH;
            (((row * 7 + column * 11) % 13) as f32 - 6.0) * 0.002
        });
        let input_weights = std::array::from_fn(|index| {
            let row = index / DEQ_WIDTH;
            let column = index % DEQ_WIDTH;
            (((row * 5 + column * 3 + 2) % 11) as f32 - 5.0) * 0.012
        });
        Self {
            recurrent_weights,
            input_weights,
            iterations: DEQ_MIN_ITERATIONS,
        }
    }

    fn set_iterations(&mut self, iterations: u8) -> Result<(), String> {
        if !(DEQ_MIN_ITERATIONS..=DEQ_MAX_ITERATIONS).contains(&iterations) {
            return Err(format!(
                "DEQ iterations must be within {DEQ_MIN_ITERATIONS}..={DEQ_MAX_ITERATIONS}"
            ));
        }
        self.iterations = iterations;
        Ok(())
    }

    fn solve(&self, input: &[f32; DEQ_WIDTH]) -> ([f32; DEQ_WIDTH], f32) {
        self.solve_with_microcall(input, |_, _| None)
    }

    fn solve_with_microcall<F>(
        &self,
        input: &[f32; DEQ_WIDTH],
        mut symbolic_microcall: F,
    ) -> ([f32; DEQ_WIDTH], f32)
    where
        F: FnMut(usize, &[f32; DEQ_WIDTH]) -> Option<[f32; DEQ_SYMBOLIC_LANES]>,
    {
        let mut state = [0.0f32; DEQ_WIDTH];
        let mut residual = 0.0f32;
        for iteration in 0..self.iterations {
            let mut step_input = *input;
            if let Some(hint) = symbolic_microcall(iteration as usize, &state) {
                step_input[DEQ_WIDTH - DEQ_SYMBOLIC_LANES..].copy_from_slice(&hint);
            }
            let mut next = [0.0f32; DEQ_WIDTH];
            residual = 0.0;
            for row in 0..DEQ_WIDTH {
                let offset = row * DEQ_WIDTH;
                let recurrent = self.recurrent_weights[offset..offset + DEQ_WIDTH]
                    .iter()
                    .zip(state.iter())
                    .map(|(weight, value)| *weight * *value)
                    .sum::<f32>();
                let injected = self.input_weights[offset..offset + DEQ_WIDTH]
                    .iter()
                    .zip(step_input.iter())
                    .map(|(weight, value)| *weight * *value)
                    .sum::<f32>();
                let proposal = (recurrent + injected).tanh();
                next[row] = 0.5 * state[row] + 0.5 * proposal;
                residual = residual.max((next[row] - state[row]).abs());
            }
            state = next;
        }
        (state, residual)
    }

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

const FF_WIDTH: usize = 16;
const FF_LAYERS: usize = 2;
const FF_MARGIN: f32 = 0.25;
const FF_LEARNING_RATE: f32 = 0.003;
const FF_MAX_TEACHER_POSITIONS: usize = 64;
const FF_MAX_TEACHER_CANDIDATES: usize = 4;
const FF_MAX_TEACHER_PIECE_BYTES: usize = 64;

#[derive(Clone, Debug)]
struct LocalForwardForward {
    weights: [Vec<f32>; FF_LAYERS],
    biases: [Vec<f32>; FF_LAYERS],
    positive_updates: u64,
    negative_updates: u64,
}

#[derive(Clone, Serialize, Deserialize)]
struct ForwardForwardState {
    weights: [Vec<f32>; FF_LAYERS],
    biases: [Vec<f32>; FF_LAYERS],
    positive_updates: u64,
    negative_updates: u64,
}

impl LocalForwardForward {
    fn new() -> Self {
        let weights: [Vec<f32>; FF_LAYERS] = std::array::from_fn(|layer| {
            (0..FF_WIDTH * FF_WIDTH)
                .map(|index| {
                    let row = index / FF_WIDTH;
                    let column = index % FF_WIDTH;
                    (((row * 11 + column * 7 + layer * 5) % 17) as f32 - 8.0) * 0.012
                })
                .collect()
        });
        Self {
            weights,
            biases: std::array::from_fn(|_| vec![0.05; FF_WIDTH]),
            positive_updates: 0,
            negative_updates: 0,
        }
    }

    fn from_state(state: ForwardForwardState) -> Result<Self, String> {
        if state
            .weights
            .iter()
            .any(|layer| layer.len() != FF_WIDTH * FF_WIDTH)
            || state.biases.iter().any(|layer| layer.len() != FF_WIDTH)
            || state
                .weights
                .iter()
                .chain(state.biases.iter())
                .flatten()
                .any(|weight| !weight.is_finite() || weight.abs() > 2.0)
        {
            return Err("symbolic2 auxiliary state has invalid Forward-Forward weights".into());
        }
        Ok(Self {
            weights: state.weights,
            biases: state.biases,
            positive_updates: state.positive_updates,
            negative_updates: state.negative_updates,
        })
    }

    fn state(&self) -> ForwardForwardState {
        ForwardForwardState {
            weights: self.weights.clone(),
            biases: self.biases.clone(),
            positive_updates: self.positive_updates,
            negative_updates: self.negative_updates,
        }
    }

    fn has_verified_updates(&self) -> bool {
        self.positive_updates > 0 && self.negative_updates > 0
    }

    fn goodness(&self, input: &[f32; FF_WIDTH]) -> f32 {
        let mut activation = *input;
        for layer in 0..FF_LAYERS {
            let mut next = [0.0f32; FF_WIDTH];
            for (unit, output) in next.iter_mut().enumerate() {
                let row = unit * FF_WIDTH;
                *output = (self.biases[layer][unit]
                    + self.weights[layer][row..row + FF_WIDTH]
                        .iter()
                        .zip(activation.iter())
                        .map(|(weight, feature)| *weight * *feature)
                        .sum::<f32>())
                .max(0.0);
            }
            activation = next;
        }
        activation.iter().map(|value| value * value).sum::<f32>() / FF_WIDTH as f32
    }

    fn features(bytes: &[u8]) -> [f32; FF_WIDTH] {
        let mut features = [0.0f32; FF_WIDTH];
        let mut counts = [0usize; FF_WIDTH];
        for (index, byte) in bytes.iter().take(256).copied().enumerate() {
            let slot = (index + byte as usize) % FF_WIDTH;
            features[slot] += (byte as f32 - 127.5) / 127.5;
            counts[slot] += 1;
        }
        for slot in 0..FF_WIDTH {
            if counts[slot] > 0 {
                features[slot] /= counts[slot] as f32;
            }
        }
        features
    }

    fn update_sample(&mut self, input: &[f32; FF_WIDTH], positive: bool, strength: f32) {
        let strength = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if strength == 0.0 {
            return;
        }
        let mut activation = *input;
        let direction = if positive { 1.0 } else { -1.0 };
        for layer in 0..FF_LAYERS {
            let mut next = [0.0f32; FF_WIDTH];
            for (unit, output) in next.iter_mut().enumerate() {
                let row = unit * FF_WIDTH;
                let value = self.biases[layer][unit]
                    + self.weights[layer][row..row + FF_WIDTH]
                        .iter()
                        .zip(activation.iter())
                        .map(|(weight, feature)| *weight * *feature)
                        .sum::<f32>();
                *output = value.max(0.0);
            }
            let goodness = next.iter().map(|value| value * value).sum::<f32>() / FF_WIDTH as f32;
            let gate = if positive {
                1.0 / (1.0 + (goodness - FF_MARGIN).exp())
            } else {
                1.0 / (1.0 + (FF_MARGIN - goodness).exp())
            };
            let scale = direction * FF_LEARNING_RATE * strength * gate / FF_WIDTH as f32;
            for (unit, hidden) in next.iter().enumerate() {
                let row = unit * FF_WIDTH;
                for (column, feature) in activation.iter().enumerate() {
                    let index = row + column;
                    self.weights[layer][index] =
                        (self.weights[layer][index] + scale * *hidden * *feature).clamp(-2.0, 2.0);
                }
                self.biases[layer][unit] =
                    (self.biases[layer][unit] + scale * *hidden).clamp(-2.0, 2.0);
            }
            activation = next;
        }
        if positive {
            self.positive_updates = self.positive_updates.saturating_add(1);
        } else {
            self.negative_updates = self.negative_updates.saturating_add(1);
        }
    }

    fn learn_pair(&mut self, query: &str, answer: &str) {
        let positive = query
            .trim()
            .bytes()
            .take(128)
            .chain(std::iter::once(b' '))
            .chain(answer.trim().bytes().take(127))
            .collect::<Vec<_>>();
        let original_answer: Vec<u8> = answer.trim().bytes().take(127).collect();
        let mut corrupted_answer = original_answer.clone();
        corrupted_answer.reverse();
        if corrupted_answer == original_answer {
            if let Some(last) = corrupted_answer.last_mut() {
                *last ^= 1;
            }
        }
        let negative = query
            .trim()
            .bytes()
            .take(128)
            .chain(std::iter::once(b' '))
            .chain(corrupted_answer)
            .collect::<Vec<_>>();
        let positive_features = Self::features(&positive);
        let negative_features = Self::features(&negative);
        self.update_sample(&positive_features, true, 1.0);
        self.update_sample(&negative_features, false, 1.0);
    }

    fn learn_soft_candidates(
        &mut self,
        query: &str,
        topk: &[Vec<(String, f32)>],
    ) -> usize {
        let prompt: Vec<u8> = query.trim().bytes().take(64).collect();
        let mut prefix = Vec::new();
        let mut updates = 0usize;
        for candidates in topk.iter().take(FF_MAX_TEACHER_POSITIONS) {
            for (piece, probability) in candidates.iter().take(FF_MAX_TEACHER_CANDIDATES) {
                if !probability.is_finite()
                    || !(0.0..=1.0).contains(probability)
                    || piece.is_empty()
                    || piece.len() > FF_MAX_TEACHER_PIECE_BYTES
                {
                    continue;
                }
                let mut sample = prompt.clone();
                sample.push(b' ');
                sample.extend(prefix.iter().take(127).copied());
                let remaining = 256usize.saturating_sub(sample.len());
                sample.extend(piece.bytes().take(remaining));
                let features = Self::features(&sample);
                self.update_sample(&features, true, *probability);
                if *probability > 0.0 {
                    updates += 1;
                }
            }
            if let Some((greedy_piece, probability)) = candidates.first() {
                if probability.is_finite()
                    && (0.0..=1.0).contains(probability)
                    && greedy_piece.len() <= FF_MAX_TEACHER_PIECE_BYTES
                {
                    prefix.extend(greedy_piece.bytes().take(127usize.saturating_sub(prefix.len())));
                }
            }
        }
        updates
    }

    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self
                .weights
                .iter()
                .chain(self.biases.iter())
                .map(|values| values.capacity() * std::mem::size_of::<f32>())
                .sum::<usize>()
    }
}

#[derive(Serialize, Deserialize)]
struct Symbolic2AuxSnapshot {
    version: u32,
    ttt_contexts: Vec<(Vec<String>, Vec<(String, u32)>)>,
    ttt_accum: Vec<f32>,
    ttt_updates: u64,
    ttt_skipped: u64,
    ttt_loss_threshold: f32,
    cfc_states: Vec<Vec<f32>>,
    #[serde(default)]
    teacher_record_ids: Vec<u64>,
    #[serde(default)]
    forward_forward: Option<ForwardForwardState>,
    #[serde(default)]
    deq_iterations: Option<u8>,
}

// ---- Engine dispatch (explicit shapes, anti-hijack) ----
#[derive(Clone, Debug)]
pub struct Symbolic2Engine {
    ontology: Ontology,
    hal: MegaHal,
    ttt: SymbolicTtt,
    jepa: SymbolicJepa,
    liquid: CfcCell,
    reservoir: Reservoir,
    learned_teacher_record_ids: Vec<u64>,
    forward_forward: LocalForwardForward,
    deq: DenseDeq,
}
impl Symbolic2Engine {
    pub fn new() -> Self {
        let mut ttt = SymbolicTtt::new();
        ttt.train_text(
            "the cat sat on the mat the dog sat on the rug \
            pseudo ai composes final answers and escalates only when needed",
        );
        Self {
            ontology: Ontology::new(),
            hal: MegaHal::new(),
            ttt,
            jepa: SymbolicJepa::new(),
            liquid: CfcCell::new(),
            reservoir: Reservoir::new(32),
            learned_teacher_record_ids: Vec::new(),
            forward_forward: LocalForwardForward::new(),
            deq: DenseDeq::new(),
        }
    }
    pub fn resident_bytes(&self) -> usize {
        8192 + self.ontology.resident_bytes()
            + self.hal.resident_bytes()
            + self.ttt.resident_bytes()
            + self.jepa.resident_bytes()
            + self.liquid.resident_bytes()
            + self.reservoir.resident_bytes()
            + self.learned_teacher_record_ids.capacity() * std::mem::size_of::<u64>()
            + self.forward_forward.resident_bytes()
            + self.deq.resident_bytes()
    }

    pub fn set_deq_iterations(&mut self, iterations: u8) -> Result<(), String> {
        self.deq.set_iterations(iterations)
    }

    pub fn deq_iterations(&self) -> u8 {
        self.deq.iterations
    }

    /// Apply the shared application-level DEQ budget when configured.
    /// Absence leaves the current setting unchanged; invalid values are rejected.
    pub fn configure_deq_from_env(&mut self) -> Result<(), String> {
        match std::env::var("KEIMKERN_PSEUDO_DEQ_STEPS") {
            Ok(raw) => {
                let steps = raw
                    .parse::<u8>()
                    .map_err(|error| format!("invalid KEIMKERN_PSEUDO_DEQ_STEPS {raw:?}: {error}"))?;
                self.set_deq_iterations(steps)
            }
            Err(std::env::VarError::NotPresent) => Ok(()),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err("KEIMKERN_PSEUDO_DEQ_STEPS is not valid Unicode".into())
            }
        }
    }

    /// Run each Pseudo-AI query/response through a fresh CfC state and a
    /// bounded damped DEQ solve; the result selects only a surface-style cue.
    /// It never alters answer facts or structured solver payloads.
    pub fn response_style_index(&self, query: &str, response: &str) -> usize {
        self.response_style_index_with_mechanism(query, response, "")
    }

    /// Include the selected specialist/mechanism label alongside the bounded
    /// query and response features so the shared selector sees route context.
    pub fn response_style_index_with_mechanism(
        &self,
        query: &str,
        response: &str,
        mechanism: &str,
    ) -> usize {
        let bounded_query: String = query.chars().take(MAX_SURFACE_TEXT_CHARS).collect();
        let bounded_response: String = response.chars().take(MAX_SURFACE_TEXT_CHARS).collect();
        let bounded_mechanism: String = mechanism.chars().take(MAX_SURFACE_TEXT_CHARS).collect();
        let route_weights =
            specialist_route_weights_with_mechanism(&bounded_query, &bounded_mechanism);
        let feature_gains =
            std::array::from_fn(|index| specialist_lane_gain(index, &route_weights));
        let mut cfc = self.liquid.clone();
        cfc.states = [[0.0; LIQUID_WIDTH]; LIQUID_HORIZONS.len()];
        cfc.observe_text_modulated(&bounded_query, &feature_gains);
        cfc.observe_text_modulated(&bounded_response, &feature_gains);
        cfc.observe_text_modulated(&bounded_mechanism, &feature_gains);
        let mut deq_input = [0.0f32; DEQ_WIDTH];
        let cfc_lanes = DEQ_CFC_LANES_PER_HORIZON;
        deq_input[..cfc_lanes].copy_from_slice(&cfc.states[0][..cfc_lanes]);
        deq_input[cfc_lanes..2 * cfc_lanes]
            .copy_from_slice(&cfc.states[2][..cfc_lanes]);
        modulate_deq_input(&mut deq_input, &route_weights);
        let mut trailing_tokens = bounded_response
            .split_whitespace()
            .rev()
            .take(2)
            .collect::<Vec<_>>();
        trailing_tokens.reverse();
        let symbolic_context = trailing_tokens
            .into_iter()
            .map(|token| {
                token
                    .trim_matches(|character: char| !character.is_alphanumeric())
                    .to_ascii_lowercase()
            })
            .filter(|token| !token.is_empty())
            .collect::<Vec<_>>();
        let symbolic_context = bounded_ttt_context(&symbolic_context);
        let mut ff_bytes = Vec::with_capacity(256);
        ff_bytes.extend(bounded_query.bytes().take(128));
        ff_bytes.push(b' ');
        let response_start = ff_bytes.len();
        ff_bytes.extend(bounded_response.bytes().take(127));
        let mut negative_ff_bytes = ff_bytes.clone();
        negative_ff_bytes[response_start..].reverse();
        let positive_features = LocalForwardForward::features(&ff_bytes);
        let negative_features = LocalForwardForward::features(&negative_ff_bytes);
        let ff_hint = if self.forward_forward.has_verified_updates() {
            let positive_goodness = self.forward_forward.goodness(&positive_features);
            let negative_goodness = self.forward_forward.goodness(&negative_features);
            forward_forward_contrastive_hint(positive_goodness, negative_goodness)
        } else {
            0.0
        };
        let lower_query = bounded_query.trim_start().to_ascii_lowercase();
        let ontology_query = if lower_query.starts_with("ontology:") || lower_query.starts_with("is a ") {
            Some(bounded_query.chars().take(512).collect::<String>())
        } else {
            None
        };
        let ttt = &self.ttt;
        let ontology = &self.ontology;
        let (equilibrium, residual) = self.deq.solve_with_microcall(&deq_input, |iteration, latent_state| {
            let token_hint = interleaved_ttt_ontology_hint(
                ttt,
                ontology,
                &symbolic_context,
                ontology_query.as_deref(),
                latent_state[0],
            );
            let solver_hint = solver_microcall_hint(&bounded_query, iteration, latent_state[1]);
            Some([(token_hint + solver_hint).clamp(-0.06, 0.06), ff_hint])
        });
        let mut selector = 0u64;
        for value in equilibrium {
            let quantized = (value * 1_000_000.0).round() as i64;
            selector = selector.wrapping_mul(31).wrapping_add(quantized as u64);
        }
        selector = selector.wrapping_add((residual * 1_000_000.0) as u64);
        selector = selector.wrapping_add((cfc.surprise_threshold_scale() * 10_000.0) as u64);
        (selector % PSEUDO_SURFACE_LEADS.len() as u64) as usize
    }

    /// Shared surface conditioning for Pseudo-AI consumers. CfC and DEQ process
    /// every call; only long natural prose gets a brief, non-factual lead-in.
    pub fn condition_response(&self, query: &str, response: &str, mechanism: &str) -> String {
        let style = self.response_style_index_with_mechanism(query, response, mechanism);
        if !is_naturalizable_response(response, mechanism)
            || has_discourse_opening(response)
            || PSEUDO_SURFACE_LEADS
                .iter()
                .any(|lead| response.trim_start().starts_with(lead))
        {
            return response.to_string();
        }
        format!("{}{}", PSEUDO_SURFACE_LEADS[style], response.trim_start())
    }

    pub fn reservoir_state_bytes(&self) -> Vec<u8> {
        self.reservoir.to_bytes()
    }

    pub fn learned_teacher_record_count(&self) -> usize {
        self.learned_teacher_record_ids.len()
    }

    pub fn restore_reservoir_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.reservoir = Reservoir::from_bytes(bytes)?;
        Ok(())
    }

    /// Persist bounded symbolic TTT counts and CfC horizon state separately
    /// from the independently versioned RLS reservoir snapshot.
    pub fn auxiliary_state_bytes(&self) -> Result<Vec<u8>, String> {
        let mut ttt_contexts = self
            .ttt
            .ctx
            .iter()
            .map(|(context, next)| {
                let mut next: Vec<(String, u32)> =
                    next.iter().map(|(token, count)| (token.clone(), *count)).collect();
                next.sort_by(|left, right| left.0.cmp(&right.0));
                (context.clone(), next)
            })
            .collect::<Vec<_>>();
        ttt_contexts.sort_by(|left, right| left.0.cmp(&right.0));
        let snapshot = Symbolic2AuxSnapshot {
            version: 1,
            ttt_contexts,
            ttt_accum: self.ttt.accum.to_vec(),
            ttt_updates: self.ttt.updates,
            ttt_skipped: self.ttt.skipped,
            ttt_loss_threshold: self.ttt.loss_threshold,
            cfc_states: self.liquid.states.iter().map(|state| state.to_vec()).collect(),
            teacher_record_ids: self.learned_teacher_record_ids.clone(),
            forward_forward: Some(self.forward_forward.state()),
            deq_iterations: Some(self.deq.iterations),
        };
        let payload = serde_json::to_vec(&snapshot)
            .map_err(|error| format!("serialize symbolic2 auxiliary state: {error}"))?;
        if payload.len().saturating_add(16) > MAX_SYMBOLIC2_AUX_STATE_BYTES {
            return Err("symbolic2 auxiliary state exceeds its 1 MiB cap".into());
        }
        let mut out = Vec::with_capacity(payload.len() + 16);
        out.extend_from_slice(b"S2AUX1\0\0");
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&payload);
        let crc = crate::agent_memory::crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    pub fn restore_auxiliary_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() > MAX_SYMBOLIC2_AUX_STATE_BYTES || bytes.len() < 16 {
            return Err("symbolic2 auxiliary state size is invalid".into());
        }
        if &bytes[..8] != b"S2AUX1\0\0" {
            return Err("symbolic2 auxiliary state has bad magic".into());
        }
        let payload_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let payload_end = 12usize
            .checked_add(payload_len)
            .filter(|end| end.checked_add(4) == Some(bytes.len()))
            .ok_or("symbolic2 auxiliary state length mismatch")?;
        let expected_crc = u32::from_le_bytes(bytes[payload_end..].try_into().unwrap());
        if crate::agent_memory::crc32(&bytes[..payload_end]) != expected_crc {
            return Err("symbolic2 auxiliary state checksum mismatch".into());
        }
        let snapshot: Symbolic2AuxSnapshot = serde_json::from_slice(&bytes[12..payload_end])
            .map_err(|error| format!("parse symbolic2 auxiliary state: {error}"))?;
        if snapshot.version != 1
            || snapshot.ttt_contexts.len() > MAX_TTT_CONTEXTS
            || snapshot.teacher_record_ids.len() > MAX_LEARNED_TEACHER_RECORD_IDS
            || snapshot.ttt_accum.len() != DIM
            || !snapshot.ttt_loss_threshold.is_finite()
            || !(-1.0..=2.0).contains(&snapshot.ttt_loss_threshold)
            || snapshot
                .ttt_accum
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 64.0)
            || snapshot.cfc_states.len() != LIQUID_HORIZONS.len()
            || snapshot.cfc_states.iter().any(|state| {
                state.len() != LIQUID_WIDTH
                    || state
                        .iter()
                        .any(|value| !value.is_finite() || value.abs() > 1.0001)
            })
        {
            return Err("symbolic2 auxiliary state has invalid dimensions or values".into());
        }
        let forward_forward = snapshot
            .forward_forward
            .clone()
            .map(LocalForwardForward::from_state)
            .transpose()?
            .unwrap_or_else(|| self.forward_forward.clone());
        let mut deq = self.deq.clone();
        if let Some(iterations) = snapshot.deq_iterations {
            deq.set_iterations(iterations)?;
        }
        let mut unique_teacher_ids = std::collections::HashSet::with_capacity(
            snapshot.teacher_record_ids.len(),
        );
        if snapshot
            .teacher_record_ids
            .iter()
            .any(|record_id| !unique_teacher_ids.insert(*record_id))
        {
            return Err("symbolic2 auxiliary state has duplicate teacher record IDs".into());
        }
        let teacher_record_ids = snapshot.teacher_record_ids;
        let mut contexts = HashMap::with_capacity(snapshot.ttt_contexts.len());
        for (context, next) in snapshot.ttt_contexts {
            if context.len() > 2
                || context.iter().any(|token| {
                    token.is_empty() || token.chars().count() > MAX_TTT_TOKEN_CHARS
                })
                || next.is_empty()
                || next.len() > MAX_TTT_NEXT_TOKENS
                || next.iter().any(|(token, count)| {
                    token.is_empty()
                        || token.chars().count() > MAX_TTT_TOKEN_CHARS
                        || *count == 0
                })
            {
                return Err("symbolic2 auxiliary state has invalid TTT entries".into());
            }
            let mut next_map = HashMap::with_capacity(next.len());
            for (token, count) in next {
                if next_map.insert(token, count).is_some() {
                    return Err("symbolic2 auxiliary state has duplicate TTT tokens".into());
                }
            }
            if contexts.insert(context, next_map).is_some() {
                return Err("symbolic2 auxiliary state has duplicate contexts".into());
            }
        }
        let mut accum = [0.0f32; DIM];
        accum.copy_from_slice(&snapshot.ttt_accum);
        let mut cfc_states = [[0.0f32; LIQUID_WIDTH]; LIQUID_HORIZONS.len()];
        for (destination, source) in cfc_states.iter_mut().zip(snapshot.cfc_states) {
            destination.copy_from_slice(&source);
        }
        self.ttt.ctx = contexts;
        self.ttt.accum = accum;
        self.ttt.updates = snapshot.ttt_updates;
        self.ttt.skipped = snapshot.ttt_skipped;
        self.ttt.loss_threshold = snapshot.ttt_loss_threshold;
        self.liquid.states = cfc_states;
        self.learned_teacher_record_ids = teacher_record_ids;
        self.forward_forward = forward_forward;
        self.deq = deq;
        Ok(())
    }

    /// Apply one teacher example and exactly one verified anchor example.
    /// The bounded record key is snapshotted so API restarts do not replay the
    /// same teacher row repeatedly. Caller owns both verification decisions.
    pub fn learn_verified_teacher_pair(
        &mut self,
        query: &str,
        answer: &str,
        anchor_query: &str,
        anchor_answer: &str,
    ) -> bool {
        self.learn_verified_teacher_pair_with_topk(
            query,
            answer,
            anchor_query,
            anchor_answer,
            &[],
        )
    }

    pub fn learn_verified_teacher_pair_with_topk(
        &mut self,
        query: &str,
        answer: &str,
        anchor_query: &str,
        anchor_answer: &str,
        teacher_topk: &[Vec<(String, f32)>],
    ) -> bool {
        if self.learned_teacher_record_ids.len() >= MAX_LEARNED_TEACHER_RECORD_IDS
            || query.trim().is_empty()
            || answer.trim().is_empty()
            || anchor_query.trim().is_empty()
            || anchor_answer.trim().is_empty()
            || query.len() > MAX_SYMBOLIC2_QUERY_CHARS
            || answer.len() > MAX_SYMBOLIC2_QUERY_CHARS
            || anchor_query.len() > MAX_SYMBOLIC2_QUERY_CHARS
            || anchor_answer.len() > MAX_SYMBOLIC2_QUERY_CHARS
        {
            return false;
        }
        let identity = format!("{}\0{}", query.trim(), answer.trim());
        let record_id = hash(&identity, 0x5445_4143_4845_5231);
        if self.learned_teacher_record_ids.contains(&record_id) {
            return false;
        }
        self.learn_verified_text(query, answer);
        self.forward_forward
            .learn_soft_candidates(query, teacher_topk);
        self.learn_verified_text(anchor_query, anchor_answer);
        self.learned_teacher_record_ids.push(record_id);
        true
    }

    /// Train the online Tier 1 readout only from a verifier-accepted example.
    /// This is a bounded byte-next-step feature learner, not semantic
    /// distillation; caller owns the verification decision.
    pub fn learn_verified_text(&mut self, query: &str, answer: &str) -> usize {
        let bytes: Vec<u8> = query
            .trim()
            .bytes()
            .take(128)
            .chain(std::iter::once(b'\n'))
            .chain(answer.trim().bytes().take(127))
            .collect();
        if bytes.len() < 2 {
            return 0;
        }
        self.forward_forward.learn_pair(query, answer);
        let mut widened = 0;
        for pair in bytes.windows(2) {
            let input = pair[0] as f32 / 127.5 - 1.0;
            let target = pair[1] as f32 / 127.5 - 1.0;
            widened += self.reservoir.observe_verified(input, target) as usize;
        }
        widened
    }

    pub fn answer(&mut self, q: &str) -> Option<(String, f32)> {
        let ql: String = q.chars().take(MAX_SYMBOLIC2_QUERY_CHARS).collect();
        let lower = ql.to_lowercase();
        if lower.starts_with("ontology:") || lower.starts_with("is a ") {
            if let Some(a) = self.ontology.answer(&ql) {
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
            let ctx: Vec<String> = rest
                .split_whitespace()
                .take(MAX_TTT_TRAIN_TOKENS)
                .map(bounded_ttt_token)
                .collect();
            return self
                .jepa
                .predict_masked(&ctx)
                .map(|(t, e)| (format!("{t} (energy {e:.3})"), 0.9));
        }
        if let Some(rest) = lower.strip_prefix("ttt predict:") {
            let ctx: Vec<String> = rest
                .split_whitespace()
                .take(MAX_TTT_TRAIN_TOKENS)
                .map(bounded_ttt_token)
                .collect();
            return self
                .ttt
                .predict(&ctx)
                .map(|(t, p)| (format!("{t} (p {p:.3})"), 0.9));
        }
        if let Some(rest) = lower.strip_prefix("ttt learn:") {
            self.liquid.observe_text(rest);
            let threshold = self.ttt.loss_threshold;
            self.ttt.loss_threshold = threshold * self.liquid.surprise_threshold_scale();
            let w: Vec<String> = rest
                .split_whitespace()
                .take(MAX_TTT_TRAIN_TOKENS)
                .map(bounded_ttt_token)
                .collect();
            if w.len() >= 2 {
                let loss = self.ttt.observe(&w[..w.len() - 1], &w[w.len() - 1]);
                self.ttt.loss_threshold = threshold;
                return Some((
                    format!(
                        "loss {loss:.3}, updates {}, skipped {}",
                        self.ttt.updates, self.ttt.skipped
                    ),
                    0.95,
                ));
            }
            self.ttt.loss_threshold = threshold;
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
            r.train_readout(&series[..150]);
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
    fn symbolic_ttt_retains_strict_context_token_and_resident_bounds() {
        let mut ttt = SymbolicTtt::new();
        ttt.loss_threshold = -1.0;
        for index in 0..2_000 {
            let long = format!("context-{index}-{}", "x".repeat(100));
            let context = vec![long.clone(), long.clone(), long.clone()];
            let target = format!("target-{index}-{}", "y".repeat(100));
            ttt.observe(&context, &target);
        }
        assert!(ttt.ctx.len() <= MAX_TTT_CONTEXTS);
        assert!(ttt.ctx.values().all(|next| next.len() <= MAX_TTT_NEXT_TOKENS));
        assert!(ttt.ctx.iter().all(|(context, next)| {
            context.len() <= 2
                && context.iter().all(|token| token.chars().count() <= MAX_TTT_TOKEN_CHARS)
                && next.keys().all(|token| token.chars().count() <= MAX_TTT_TOKEN_CHARS)
        }));
        assert!(ttt.resident_bytes() < 4 * 1024 * 1024);
    }

    #[test]
    fn forward_forward_deq_hint_requires_verified_positive_and_negative_updates() {
        let mut forward_forward = LocalForwardForward::new();
        assert!(!forward_forward.has_verified_updates());
        forward_forward.learn_pair(
            "verified query about a system",
            "verified answer with the supporting facts",
        );
        assert!(forward_forward.positive_updates > 0);
        assert!(forward_forward.negative_updates > 0);
        assert!(forward_forward.has_verified_updates());
    }

    #[test]
    fn symbolic_ttt_and_cfc_auxiliary_state_roundtrips_and_checksums() {
        let mut source = Symbolic2Engine::new();
        assert!(source.answer("ttt learn: the quiet fox leaps").is_some());
        let initial_readout = source.reservoir.readout.clone();
        let initial_ff_weights = source.forward_forward.weights.clone();
        let topk = vec![vec![("7".to_string(), 0.8), ("8".to_string(), 0.2)]];
        assert!(source.learn_verified_teacher_pair_with_topk(
            "What is 3 plus 4?",
            "7",
            "gcd 48 36",
            "12",
            &topk,
        ));
        assert_ne!(source.reservoir.readout, initial_readout);
        assert_ne!(source.forward_forward.weights, initial_ff_weights);
        assert_eq!(source.forward_forward.positive_updates, 4);
        assert_eq!(source.forward_forward.negative_updates, 2);
        assert!(!source.learn_verified_teacher_pair(
            "What is 3 plus 4?",
            "7",
            "gcd 48 36",
            "12",
        ));
        source.set_deq_iterations(12).expect("configure DEQ steps");
        assert!(source.response_style_index("explain this simply", "A bounded test response.") < 6);
        let snapshot = source.auxiliary_state_bytes().expect("serialize symbolic state");
        assert!(snapshot.len() <= MAX_SYMBOLIC2_AUX_STATE_BYTES);

        let mut restored = Symbolic2Engine::new();
        restored
            .restore_auxiliary_state(&snapshot)
            .expect("restore symbolic state");
        assert_eq!(restored.ttt.ctx, source.ttt.ctx);
        assert_eq!(restored.ttt.accum, source.ttt.accum);
        assert_eq!(restored.ttt.updates, source.ttt.updates);
        assert_eq!(
            restored.learned_teacher_record_ids,
            source.learned_teacher_record_ids
        );
        assert!(!restored.learn_verified_teacher_pair(
            "What is 3 plus 4?",
            "7",
            "gcd 48 36",
            "12",
        ));
        assert_eq!(restored.liquid.states, source.liquid.states);
        assert_eq!(restored.deq_iterations(), 12);
        assert_eq!(restored.forward_forward.weights, source.forward_forward.weights);
        assert_eq!(restored.forward_forward.biases, source.forward_forward.biases);
        assert_eq!(
            restored.forward_forward.positive_updates,
            source.forward_forward.positive_updates
        );
        assert_eq!(
            restored.forward_forward.negative_updates,
            source.forward_forward.negative_updates
        );
        assert_eq!(
            source.answer("ttt learn: the bright fox leaps"),
            restored.answer("ttt learn: the bright fox leaps")
        );

        let mut corrupt = snapshot;
        let middle = corrupt.len() / 2;
        corrupt[middle] ^= 0x20;
        assert!(restored.restore_auxiliary_state(&corrupt).is_err());
    }

    #[test]
    fn surface_conditioner_preserves_exact_payloads_and_avoids_duplicate_leads() {
        let engine = Symbolic2Engine::new();
        assert_eq!(engine.condition_response("2+2", "4", "symbolic-math"), "4");
        let json = "{\"result\":\"a long but still structured value\"}";
        assert_eq!(engine.condition_response("query", json, "json-schema"), json);
        let bullets = "- The first item explains the system and the reason it matters for the current result.\n- The second item describes the next step and what evidence supports it.";
        assert!(looks_like_markdown_structure(bullets));
        assert_eq!(
            engine.condition_response("query", bullets, "bm25"),
            bullets
        );

        let prose = "A useful explanation connects the situation to its constraints. It gives the reader a direct way to understand the result without changing the underlying facts. ".repeat(2);
        let answer_first = format!("Yes, {}", prose.repeat(2));
        assert!(is_naturalizable_response(&answer_first, "bm25"));
        assert_eq!(
            engine.condition_response("explain this simply", &answer_first, "bm25"),
            answer_first
        );

        let conditioned = engine.condition_response("explain this simply", &prose, "bm25");
        assert_ne!(conditioned, prose);
        assert!(conditioned.ends_with(prose.trim_start()));
        assert_eq!(
            engine.condition_response("explain this simply", &conditioned, "bm25"),
            conditioned
        );
    }

    #[test]
    fn specialist_mix_uses_confident_natural_intent_when_available() {
        let query = "classify this: outlook is overcast and humidity is high";
        let route = crate::natural_intent::route(query).expect("fixture should route confidently");
        let expected = crate::pseudo_hypernet::generate_expert_mix(query, Some(route.intent));
        assert_eq!(
            specialist_route_weights(query),
            [expected.symbolic, expected.ml_data, expected.media]
        );
        let query_only = specialist_route_weights("explain this simply");
        let symbolic =
            specialist_route_weights_with_mechanism("explain this simply", "finite-domain-csp");
        let ml =
            specialist_route_weights_with_mechanism("explain this simply", "linear-regression");
        let media =
            specialist_route_weights_with_mechanism("explain this simply", "image-template-match");
        assert!(symbolic[0] > query_only[0]);
        assert!(ml[1] > query_only[1]);
        assert!(media[2] > query_only[2]);
        for weights in [symbolic, ml, media] {
            let gains: [f32; LIQUID_WIDTH] =
                std::array::from_fn(|index| specialist_lane_gain(index, &weights));
            assert!(gains.iter().all(|gain| (0.875..=1.25).contains(gain)));
        }
    }

    #[test]
    fn specialist_hypernetwork_modulation_is_bounded_and_neutral_without_cues() {
        let neutral_weights = specialist_route_weights("an unrelated question");
        let neutral_gains = specialist_feature_gains("an unrelated question");
        assert!(neutral_gains.iter().all(|gain| (*gain - 1.0).abs() < 1.0e-6));
        let mut neutral = [1.0f32; DEQ_WIDTH];
        modulate_deq_input(&mut neutral, &neutral_weights);
        assert!(neutral.iter().all(|value| (*value - 1.0).abs() < 1.0e-6));

        let routed_weights = specialist_route_weights("classify this dataset and image");
        let routed_gains = specialist_feature_gains("classify this dataset and image");
        assert!(routed_gains
            .iter()
            .all(|gain| (0.875..=1.25).contains(gain)));
        assert!(routed_gains
            .iter()
            .any(|gain| (*gain - 1.0).abs() > 1.0e-4));
        let text = "classify the dataset and image";
        let mut plain_cfc = CfcCell::new();
        plain_cfc.observe_text(text);
        let mut routed_cfc = CfcCell::new();
        routed_cfc.observe_text_modulated(text, &routed_gains);
        assert_ne!(plain_cfc.states, routed_cfc.states);

        let mut routed = [1.0f32; DEQ_WIDTH];
        modulate_deq_input(&mut routed, &routed_weights);
        assert!(routed.iter().all(|value| (0.875..=1.25).contains(value)));
    }

    #[test]
    fn interleaved_microcall_uses_bounded_ontology_solver_shapes() {
        let engine = Symbolic2Engine::new();
        let query = "ontology: dog";
        assert!(engine.ontology.answer(query).is_some());
        let hint = interleaved_ttt_ontology_hint(
            &engine.ttt,
            &engine.ontology,
            &["dog".into(), "animal".into()],
            Some(query),
            0.5,
        );
        assert!(hint.is_finite() && (-0.06..=0.06).contains(&hint));
        let ttt_only = interleaved_ttt_ontology_hint(
            &engine.ttt,
            &engine.ontology,
            &["dog".into(), "animal".into()],
            None,
            0.5,
        );
        assert!(ttt_only.is_finite() && (-0.06..=0.06).contains(&ttt_only));
    }

    #[test]
    fn deq_solver_microcalls_are_single_iteration_and_size_bounded() {
        let csp_query = "csp: A: red|green; B: red|green; A!=B";
        assert!(crate::pseudo_csp::answer(csp_query).is_some());
        assert_eq!(bounded_solver_microcall_query(csp_query, 0), Some(csp_query));
        assert_eq!(bounded_solver_microcall_query(csp_query, 1), None);
        let csp_hint = solver_microcall_hint(csp_query, 0, 0.25);
        assert!(csp_hint.is_finite() && csp_hint.abs() <= 0.06);
        assert_eq!(solver_microcall_hint(csp_query, 1, 0.25), 0.0);

        let equality_query = "equal: equations=a=b|b=c; query=a=c";
        assert!(crate::pseudo_equality::answer(equality_query).is_some());
        assert!(solver_microcall_hint(equality_query, 0, -0.25).abs() <= 0.06);

        let formal_query = "strips: init=at_a; goal=at_b; actions=move/at_a/at_b/-";
        assert!(crate::pseudo_formal::answer(formal_query).is_some());
        assert!(solver_microcall_hint(formal_query, 0, 0.1).abs() <= 0.06);

        let bayes_query = "bayes: node X: no|yes\nprior X: no=0.8,yes=0.2\nquery: X";
        assert!(crate::pseudo_bayes::answer(bayes_query).is_some());
        assert!(solver_microcall_hint(bayes_query, 0, -0.1).abs() <= 0.06);

        let abstract_query = "abstract: x=-2..3; y=4..5; expr=x*2+y";
        assert!(crate::pseudo_abstract::answer(abstract_query).is_some());
        assert!(solver_microcall_hint(abstract_query, 0, 0.2).abs() <= 0.06);

        let linear_query = "linear: a=1,1|1,-1; b=3,1";
        assert!(crate::pseudo_foundations::answer(linear_query).is_some());
        assert!(solver_microcall_hint(linear_query, 0, -0.2).abs() <= 0.06);

        let ir_query = "simplify: x * 1 + 0";
        assert_eq!(crate::pseudo_ir::simplify_expr("x * 1 + 0").unwrap().0, "x");
        assert!(solver_microcall_hint(ir_query, 0, 0.3).abs() <= 0.06);

        let cegis_query = "cegis: x * ? + ? ; x=1->5, x=2->8, x=3->11";
        assert!(crate::pseudo_ir::answer_cegis_query(cegis_query).is_some());
        assert!(solver_microcall_hint(cegis_query, 0, -0.3).abs() <= 0.06);

        let atn_query = "atn: remind me to ship it tomorrow";
        assert!(crate::pseudo_ir::Atn::builtin().parse("remind me to ship it tomorrow").is_some());
        assert!(solver_microcall_hint(atn_query, 0, 0.4).abs() <= 0.06);
        let oversized = format!("{csp_query} {}", "x".repeat(MAX_DEQ_SOLVER_MICROCALL_BYTES));
        assert_eq!(bounded_solver_microcall_query(&oversized, 0), None);
    }

    #[test]
    fn dense_deq_interleaves_bounded_symbolic_microcalls_in_reserved_lanes() {
        let encoded_hint = symbolic_token_hint("quiet", 1.0, 0.0);
        assert!(encoded_hint.is_finite() && encoded_hint.abs() <= 0.05);
        let feedback_hint = symbolic_token_hint("quiet", 1.0, 1.0);
        assert!(feedback_hint.is_finite() && feedback_hint.abs() <= 0.06);
        let positive_hint = forward_forward_contrastive_hint(1.0, 0.0);
        assert!((0.0..=0.05).contains(&positive_hint));
        let negative_hint = forward_forward_contrastive_hint(0.0, 1.0);
        assert!((-0.05..=0.0).contains(&negative_hint));
        assert_eq!(forward_forward_contrastive_hint(f32::NAN, 1.0), 0.0);
        let deq = DenseDeq::new();
        let input = [0.0f32; DEQ_WIDTH];
        let (without_hint, _) = deq.solve(&input);
        let calls = std::cell::Cell::new(0usize);
        let observed_latent = std::cell::RefCell::new(Vec::new());
        let (with_hint, _) = deq.solve_with_microcall(&input, |_, latent| {
            calls.set(calls.get() + 1);
            observed_latent.borrow_mut().push(latent[0]);
            Some([0.05 + 0.01 * latent[0].clamp(-1.0, 1.0), 0.05])
        });
        assert_eq!(calls.get(), deq.iterations as usize);
        assert_eq!(observed_latent.borrow().first().copied(), Some(0.0));
        assert!(observed_latent.borrow().iter().skip(1).any(|value| value.abs() > 0.0));
        assert_ne!(with_hint, without_hint);
        assert!(with_hint.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn dense_deq_is_damped_bounded_and_configurable() {
        let mut deq = DenseDeq::new();
        let mut input = [0.0f32; DEQ_WIDTH];
        input.fill(0.7);
        let (state_four, residual_four) = deq.solve(&input);
        assert!(state_four.iter().all(|value| value.is_finite()));
        assert!(residual_four.is_finite());
        assert!(deq.set_iterations(3).is_err());
        assert!(deq.set_iterations(33).is_err());
        deq.set_iterations(DEQ_MAX_ITERATIONS).unwrap();
        let (state_thirty_two, residual_thirty_two) = deq.solve(&input);
        assert!(state_thirty_two.iter().all(|value| value.is_finite()));
        assert!(residual_thirty_two <= residual_four);
        assert!(deq.resident_bytes() <= std::mem::size_of::<DenseDeq>());
    }

    #[test]
    fn local_forward_forward_state_rejects_bad_dimensions() {
        assert_eq!(
            LocalForwardForward::new().weights,
            LocalForwardForward::new().weights
        );
        let mut state = LocalForwardForward::new().state();
        state.weights[0].pop();
        assert!(LocalForwardForward::from_state(state).is_err());

        let mut non_finite = LocalForwardForward::new().state();
        non_finite.biases[1][3] = f32::NAN;
        assert!(LocalForwardForward::from_state(non_finite).is_err());
    }

    #[test]
    fn jepa_predicts() {
        let j = SymbolicJepa::new();
        let (t, e) = j.predict_masked(&["the".into(), "cat".into()]).unwrap();
        assert_eq!(t, "sat");
        assert!(e < 1.0);
    }
    #[test]
    fn cfc_uses_input_dependent_timescales_and_tracks_multiple_horizons() {
        let mut cell = CfcCell::new();
        let mut input = [0.0f32; LIQUID_WIDTH];
        input.fill(0.75);
        let energy = cell.step(&input, 1.0);
        assert!(energy.iter().all(|x| x.is_finite()));
        assert!(energy[0] < energy[2], "horizons should produce distinct states: {energy:?}");
        let scale = cell.surprise_threshold_scale();
        assert!((0.8..=1.2).contains(&scale));
        let before = cell.states;
        input.fill(-0.5);
        cell.step(&input, 0.5);
        assert_ne!(cell.states, before, "input changes should alter liquid state");
        assert!(cell.resident_bytes() < 4 * 1024);
    }

    #[test]
    fn symbolic2_engine_resident_accounting_includes_bounded_modules() {
        let engine = Symbolic2Engine::new();
        assert!(engine.ttt.resident_bytes() > std::mem::size_of::<SymbolicTtt>());
        assert!(engine.jepa.resident_bytes() > std::mem::size_of::<SymbolicJepa>());
        assert!(engine.hal.resident_bytes() > std::mem::size_of::<MegaHal>());
        assert!(engine.resident_bytes() < 512 * 1024);
    }

    #[test]
    fn reservoir_learns_sine() {
        let mut e = Symbolic2Engine::new();
        let (s, _) = e.answer("reservoir: sine").unwrap();
        let mae: f32 = s.rsplit(' ').next().unwrap().parse().unwrap();
        assert!(mae < 0.2, "{s}");
    }

    #[test]
    fn reservoir_rls_is_online_deterministic_and_memory_bounded() {
        let mut a = Reservoir::new(32);
        let b = Reservoir::new(32);
        assert_eq!(a.w, b.w);
        assert_eq!(a.win, b.win);
        assert_eq!(a.source, b.source);
        assert_eq!(a.resident_bytes(), b.resident_bytes());
        assert!(
            a.resident_bytes() < 8 * 1024,
            "{} bytes",
            a.resident_bytes()
        );

        let initial = a.readout.clone();
        let _ = a.learn_one(0.25, 0.75);
        assert_ne!(a.readout, initial, "RLS should update after one sample");
        assert!(a.covariance.iter().all(|x| x.is_finite()));
        assert!(a.readout.iter().all(|x| x.is_finite()));
        assert!(std::panic::catch_unwind(|| Reservoir::new(MAX_RESERVOIR_WIDTH + 1)).is_err());
    }

    #[test]
    fn reservoir_state_round_trip_preserves_next_update_and_rejects_corruption() {
        let mut source = Reservoir::new(8);
        for i in 0..24 {
            source.observe_verified(i as f32 * 0.03, (i as f32 * 0.07).sin());
        }
        let bytes = source.to_bytes();
        let mut restored = Reservoir::from_bytes(&bytes).expect("restore RLS state");
        assert_eq!(restored.n, source.n);
        assert_eq!(restored.source, source.source);
        assert_eq!(restored.w, source.w);
        assert_eq!(restored.readout, source.readout);
        assert_eq!(restored.covariance, source.covariance);
        assert_eq!(restored.state, source.state);
        source.observe_verified(0.2, -0.4);
        restored.observe_verified(0.2, -0.4);
        assert_eq!(restored.readout, source.readout);
        assert_eq!(restored.covariance, source.covariance);

        let mut corrupt = bytes.clone();
        corrupt[12] ^= 1;
        assert!(Reservoir::from_bytes(&corrupt).is_err());
        assert!(Reservoir::from_bytes(&bytes[..bytes.len() - 2]).is_err());
        assert!(Reservoir::from_bytes(&vec![0; MAX_RESERVOIR_STATE_BYTES + 1]).is_err());
    }

    #[test]
    fn verified_surprise_widens_only_into_disjoint_bounded_coordinates() {
        let mut r = Reservoir::new(8);
        r.advance(0.4);
        let old_n = r.n;
        let old_source = r.source.clone();
        let old_w = r.w.clone();
        let old_win = r.win.clone();
        let old_state = r.state.clone();
        let old_covariance = r.covariance.clone();
        assert!(r.grow_disjoint());
        assert_eq!(r.n, old_n * 2);
        assert_eq!(&r.source[..old_source.len()], old_source.as_slice());
        assert_eq!(&r.w[..old_w.len()], old_w.as_slice());
        assert_eq!(&r.win[..old_win.len()], old_win.as_slice());
        assert_eq!(&r.state[..old_n], old_state.as_slice());
        for i in 0..old_n {
            assert_eq!(
                &r.covariance[i * r.n..i * r.n + old_n],
                &old_covariance[i * old_n..(i + 1) * old_n]
            );
        }
        for i in old_n..r.n {
            let row = i * RESERVOIR_FAN_IN;
            assert!(r.source[row..row + RESERVOIR_FAN_IN]
                .iter()
                .all(|&j| (old_n..r.n).contains(&j)));
        }

        let mut gated = Reservoir::new(4);
        let mut grew = false;
        for i in 0..VERIFIED_SURPRISE_STREAK {
            grew |= gated.observe_verified(0.2, if i % 2 == 0 { 10.0 } else { -10.0 });
        }
        assert!(grew, "persistent verified surprise should widen capacity");
        assert_eq!(gated.n, 8);
        assert!(gated.n <= MAX_RESERVOIR_WIDTH);
    }
    #[test]
    fn engine_shapes() {
        let mut e = Symbolic2Engine::new();
        assert!(e.answer("megahal: pseudo").is_some());
        assert!(e.answer("jepa predict: the cat").is_some());
        assert!(e.answer("ttt predict: the cat").is_some());
        let threshold = e.ttt.loss_threshold;
        let initial_liquid = e.liquid.states;
        assert!(e.answer("ttt learn: the fox leaps").is_some());
        assert_eq!(e.ttt.loss_threshold, threshold);
        assert_ne!(e.liquid.states, initial_liquid);
        assert!((0.8..=1.2).contains(&e.liquid.surprise_threshold_scale()));
        let initial_readout = e.reservoir.readout.clone();
        e.learn_verified_text("question", "verified response");
        assert_ne!(e.reservoir.readout, initial_readout);
        assert!(e.reservoir.n <= MAX_RESERVOIR_WIDTH);
        let snapshot = e.reservoir_state_bytes();
        let mut restored = Symbolic2Engine::new();
        restored
            .restore_reservoir_state(&snapshot)
            .expect("restore API reservoir state");
        assert_eq!(restored.reservoir.readout, e.reservoir.readout);
        assert!(e.answer("unrelated open question").is_none());
    }
}
