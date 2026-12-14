//! More pseudo-AI classical-ML tiers (standalone, no crate deps).
//!
//! Stanley (2026-12-12): pseudo-AI everywhere — every feasible
//! deterministic / classical-ML mechanism that can answer *before*
//! generated AI, keeping reliance on Orion-Synthexis low. Companion to
//! `pseudo_ai.rs`, same conventions: each mechanism answers only when it
//! can do so exactly or above a confidence bar; otherwise it declines
//! (`None`, fail-upward) and the cascade escalates. All algorithms are
//! real (no stubs), deterministic (seeded xorshift where randomness is
//! used), and bounded — oversized inputs decline instead of grinding.
//! Mechanisms:
//!   anomaly detection (median/MAD modified z-score, IQR fallback)
//!   forecasting (Holt exponential smoothing + linear trend)
//!   collaborative filtering (user-user cosine, weighted prediction)
//!   language identification (char-trigram profiles en/es/fr/de/pt)
//!   LDA topic modelling (collapsed Gibbs sampling)
//!   k-means clustering (farthest-point init, Lloyd's algorithm)
//!   PCA (covariance + power iteration)
//!   PageRank + BFS shortest path on a directed graph
//!   PPM next-char prediction (order-2, escape to lower orders)
//!   genetic programming (evolved expression over x, exact fit preferred)
//! Resident bytes are reported honestly; builtins are code+small tables.
//!
//! Query formats (explicit prefixes; anything else declines):
//!   "anomalies: 1,1,1,50,1,1"
//!   "forecast: 1,2,3,4,5 next 2"
//!   "recommend: ratings alice:book1=5,book2=3 bob:book1=4,book3=5 \
//!    carol:book2=4,book3=2 for alice"
//!   "language: bonjour le monde merci beaucoup"
//!   "topics 2: cats dogs pets | stocks bonds market | ..."
//!   "kmeans 2: 0,0 0,1 10,10 10,11"
//!   "pca: 1,2 2,4 3,6 4,8"
//!   "pagerank: a->b b->c c->a c->b"
//!   "shortest path a to c: a->b b->c"
//!   "ppm: abababab"
//!   "evolve: 1->3, 2->5, 3->7, 4->9"

use std::collections::{HashMap, HashSet, VecDeque};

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
    "anomaly-detection",
    "forecasting",
    "collaborative-filtering",
    "language-id",
    "lda-topics",
    "kmeans",
    "pca",
    "pagerank-graph",
    "ppm-prediction",
    "genetic-programming",
];

/// Honest resident estimate: code/tables allowance (as in pseudo_ai.rs)
/// plus the builtin corpora / language samples actually held.
pub fn resident_bytes() -> usize {
    4096 // code/tables estimate for builtins
        + LANG_SAMPLES.iter().map(|(_, _, s)| s.len() + 32).sum::<usize>()
        + MECHANISMS.iter().map(|s| s.len() + 16).sum::<usize>()
}

// ================= shared helpers =================
const MAX_QUERY: usize = 8192;

fn fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return format!("{}", v);
    }
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{:.6}", v)
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}
fn words(q: &str) -> Vec<String> {
    q.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}
fn parse_num_list(s: &str, max: usize) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        let v: f64 = tok.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        out.push(v);
        if out.len() > max {
            return None;
        }
    }
    Some(out)
}
fn parse_points(s: &str, max: usize) -> Option<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for tok in s.split_whitespace() {
        let p = parse_num_list(tok.trim_matches(','), 16)?;
        if p.is_empty() {
            return None;
        }
        out.push(p);
        if out.len() > max {
            return None;
        }
    }
    Some(out)
}
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
fn median_sorted(s: &[f64]) -> f64 {
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}
fn quantile_sorted(s: &[f64], p: f64) -> f64 {
    if s.len() == 1 {
        return s[0];
    }
    let pos = p * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

/// Deterministic xorshift64* — same seed, same answer, every run.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as i64
    }
}

// ================= 1. anomaly detection =================
/// Median/MAD modified z-score (|z| > 3.5), falling back to IQR fences
/// when MAD is zero, and to "differs from the median" when both are zero
/// (e.g. 1,1,1,50,1,1). Indices are 0-based.
pub fn anomalies(values: &[f64]) -> Option<MoreAnswer> {
    if values.len() < 4 || values.len() > 1000 || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = median_sorted(&sorted);
    let mut devs: Vec<f64> = values.iter().map(|v| (v - med).abs()).collect();
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = median_sorted(&devs);
    let q1 = quantile_sorted(&sorted, 0.25);
    let q3 = quantile_sorted(&sorted, 0.75);
    let iqr = q3 - q1;
    let mu = mean(values);
    let var = values.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / values.len() as f64;
    let std = var.sqrt();
    let (method, is_out): (&str, Box<dyn Fn(f64) -> bool>) = if mad > 1e-12 {
        (
            "modified z-score (MAD), |z|>3.5",
            Box::new(move |v| (0.6745 * (v - med) / mad).abs() > 3.5),
        )
    } else if iqr > 1e-12 {
        (
            "IQR fences (MAD=0)",
            Box::new(move |v| v < q1 - 1.5 * iqr || v > q3 + 1.5 * iqr),
        )
    } else {
        (
            "differs from median (MAD=IQR=0)",
            Box::new(move |v| (v - med).abs() > 1e-12),
        )
    };
    let hits: Vec<String> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| is_out(**v))
        .map(|(i, v)| {
            let z = if std > 1e-12 {
                format!(", z={:.2}", (v - mu) / std)
            } else {
                String::new()
            };
            format!("index {}: {}{}", i, fmt_num(*v), z)
        })
        .collect();
    let stats = format!(
        "median={}, MAD={}, mean={}, std={:.4}, n={}, method={}",
        fmt_num(med),
        fmt_num(mad),
        fmt_num(mu),
        std,
        values.len(),
        method
    );
    if hits.is_empty() {
        ans(
            format!("no anomalies ({})", stats),
            0.90,
            "anomaly-detection",
        )
    } else {
        ans(
            format!("anomalies at {} ({})", hits.join("; "), stats),
            0.92,
            "anomaly-detection",
        )
    }
}

// ================= 2. forecasting =================
/// Holt's linear-trend exponential smoothing, alpha/beta chosen by grid
/// search on one-step-ahead SSE; OLS linear trend reported alongside.
pub fn forecast(values: &[f64], horizon: usize) -> Option<MoreAnswer> {
    if values.len() < 3
        || values.len() > 1000
        || horizon == 0
        || horizon > 52
        || values.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let n = values.len();
    let mut best: Option<(f64, f64, f64, f64, f64)> = None; // sse,level,trend,a,b
    for ai in 1..=9 {
        for bi in 1..=10 {
            let (alpha, beta) = (ai as f64 * 0.1, bi as f64 * 0.05);
            let (mut level, mut trend) = (values[0], values[1] - values[0]);
            let mut sse = 0.0;
            for t in 1..n {
                let err = values[t] - (level + trend);
                sse += err * err;
                let new_level = alpha * values[t] + (1.0 - alpha) * (level + trend);
                trend = beta * (new_level - level) + (1.0 - beta) * trend;
                level = new_level;
            }
            if best.map_or(true, |(bs, ..)| sse < bs - 1e-12) {
                best = Some((sse, level, trend, alpha, beta));
            }
        }
    }
    let (sse, level, trend, alpha, beta) = best?;
    // OLS slope for the linear-trend cross-check
    let (mx, my) = ((n - 1) as f64 / 2.0, mean(values));
    let slope = (0..n)
        .map(|t| (t as f64 - mx) * (values[t] - my))
        .sum::<f64>()
        / (0..n).map(|t| (t as f64 - mx).powi(2)).sum::<f64>();
    let next: Vec<String> = (1..=horizon)
        .map(|h| fmt_num(level + h as f64 * trend))
        .collect();
    let rmse = (sse / (n - 1) as f64).sqrt();
    let scale = (values.iter().map(|v| (v - my).powi(2)).sum::<f64>() / n as f64)
        .sqrt()
        .max(1e-9);
    let conf = (0.95 - 0.10 * (rmse / scale).min(1.0)) as f32;
    ans(
        format!(
            "forecast next {}: {} (Holt exp smoothing alpha={}, beta={}, \
                 linear trend slope={}/step, one-step RMSE={})",
            horizon,
            next.join(", "),
            fmt_num(alpha),
            fmt_num(beta),
            fmt_num(slope),
            fmt_num(rmse)
        ),
        conf.clamp(0.85, 0.95),
        "forecasting",
    )
}

// ================= 3. collaborative filtering =================
/// Payload: "ratings alice:book1=5,book2=3 bob:book1=4,book3=5 for alice"
/// (the leading "ratings" is optional). User-user cosine over co-rated
/// items; prediction is the similarity-weighted average of neighbours'
/// ratings, clamped to the observed rating range.
pub fn recommend(payload: &str) -> Option<MoreAnswer> {
    let lower = payload.trim().to_lowercase();
    let (left, target) = lower.rsplit_once(" for ")?;
    let target = target.trim();
    let left = left
        .trim()
        .strip_prefix("ratings")
        .unwrap_or(left.trim())
        .trim();
    let mut users: Vec<(String, HashMap<String, f64>)> = Vec::new();
    let mut items: HashSet<String> = HashSet::new();
    let (mut rmin, mut rmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for chunk in left.split_whitespace() {
        let (user, rest) = chunk.split_once(':')?;
        if user.is_empty() || users.len() >= 200 {
            return None;
        }
        let mut ratings = HashMap::new();
        for pair in rest.split(',').filter(|s| !s.is_empty()) {
            let (item, r) = pair.split_once('=')?;
            let r: f64 = r.parse().ok()?;
            if !r.is_finite() || item.is_empty() {
                return None;
            }
            rmin = rmin.min(r);
            rmax = rmax.max(r);
            items.insert(item.to_string());
            ratings.insert(item.to_string(), r);
        }
        if ratings.is_empty() || items.len() > 1000 {
            return None;
        }
        users.push((user.to_string(), ratings));
    }
    let (_, mine) = users.iter().find(|(u, _)| u == target)?;
    let mut preds: Vec<(String, f64, usize)> = Vec::new();
    for item in items.iter().filter(|i| !mine.contains_key(*i)) {
        let (mut num, mut den, mut neighbours) = (0.0, 0.0, 0usize);
        for (user, ratings) in &users {
            if user == target {
                continue;
            }
            let Some(&their) = ratings.get(item) else {
                continue;
            };
            // cosine over co-rated items only
            let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
            for (i, &a) in mine.iter() {
                if let Some(&b) = ratings.get(i) {
                    dot += a * b;
                    na += a * a;
                    nb += b * b;
                }
            }
            if na <= 0.0 || nb <= 0.0 {
                continue;
            }
            let sim = dot / (na.sqrt() * nb.sqrt());
            if sim <= 0.0 {
                continue;
            }
            num += sim * their;
            den += sim;
            neighbours += 1;
        }
        if den > 0.0 {
            preds.push((item.clone(), (num / den).clamp(rmin, rmax), neighbours));
        }
    }
    if preds.is_empty() {
        return None;
    }
    preds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let max_neighbours = preds.iter().map(|p| p.2).max().unwrap_or(0);
    let conf = (0.85 + 0.02 * max_neighbours.min(3) as f32).min(0.92);
    let list: Vec<String> = preds
        .iter()
        .map(|(i, p, nb)| {
            format!(
                "{}={:.2} ({} neighbour{})",
                i,
                p,
                nb,
                if *nb == 1 { "" } else { "s" }
            )
        })
        .collect();
    ans(
        format!("recommendations for {}: {}", target, list.join(", ")),
        conf,
        "collaborative-filtering",
    )
}

// ================= 4. language identification =================
const LANG_SAMPLES: &[(&str, &str, &str)] = &[
    (
        "en",
        "English",
        "the quick brown fox jumps over the lazy dog and the people of the \
      world have been saying that this is the way things should be done \
      when you want to know what is happening in the morning and the \
      evening with your friends and family at home thank you very much",
    ),
    (
        "es",
        "Spanish",
        "hola gracias por todo el mundo es muy grande y las personas de la \
      casa tienen que ir a la escuela en la manana con los amigos porque \
      nosotros queremos saber lo que pasa en el pueblo y en la ciudad \
      muchas gracias por su ayuda hasta luego",
    ),
    (
        "fr",
        "French",
        "bonjour le monde merci beaucoup les gens de la maison vont a \
      lecole dans le matin avec les amis parce que nous voulons savoir \
      ce qui se passe dans le village et dans la ville je vous remercie \
      pour votre aide au revoir et bonne journee a tous",
    ),
    (
        "de",
        "German",
        "guten tag und vielen dank die welt ist sehr gross und die leute \
      im haus muessen am morgen zur schule gehen mit ihren freunden weil \
      wir wissen wollen was in dem dorf und in der stadt geschieht ich \
      danke ihnen fuer ihre hilfe auf wiedersehen",
    ),
    (
        "pt",
        "Portuguese",
        "ola obrigado por tudo o mundo e muito grande e as pessoas da casa \
      tem que ir para a escola de manha com os amigos porque nos \
      queremos saber o que acontece na aldeia e na cidade muito \
      obrigado pela sua ajuda ate logo",
    ),
];
fn trigram_profile(text: &str) -> HashMap<String, f64> {
    let norm: String = text
        .to_lowercase()
        .chars()
        .map(|c| if c.is_alphabetic() { c } else { ' ' })
        .collect();
    let padded: Vec<char> = format!(
        "  {} ",
        norm.split_whitespace().collect::<Vec<_>>().join(" ")
    )
    .chars()
    .collect();
    let mut prof = HashMap::new();
    for w in padded.windows(3) {
        *prof.entry(w.iter().collect::<String>()).or_insert(0.0) += 1.0;
    }
    prof
}
/// Char-trigram cosine against builtin en/es/fr/de/pt profiles.
/// Declines on short text, weak best match, or a thin margin.
pub fn identify_language(text: &str) -> Option<MoreAnswer> {
    if text.len() > 4096 || text.chars().filter(|c| c.is_alphabetic()).count() < 12 {
        return None;
    }
    let prof = trigram_profile(text);
    if prof.is_empty() {
        return None;
    }
    let norm_a = prof.values().map(|v| v * v).sum::<f64>().sqrt();
    let mut scored: Vec<(&str, &str, f64)> = LANG_SAMPLES
        .iter()
        .map(|(code, name, sample)| {
            let sp = trigram_profile(sample);
            let dot: f64 = prof
                .iter()
                .map(|(k, v)| v * sp.get(k).copied().unwrap_or(0.0))
                .sum();
            let norm_b = sp.values().map(|v| v * v).sum::<f64>().sqrt();
            (*code, *name, dot / (norm_a * norm_b))
        })
        .collect();
    scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
    let (code, name, best) = scored[0];
    let (runner, second) = (scored[1].1, scored[1].2);
    let margin = best - second;
    if best < 0.08 || margin < 0.015 {
        return None;
    }
    let conf = 0.85 + 0.10 * (margin * 4.0).min(1.0) as f32;
    ans(
        format!(
            "{} ({}) (char-trigram cosine={:.3}, margin over {}={:.3})",
            name, code, best, runner, margin
        ),
        conf,
        "language-id",
    )
}

// ================= 5. LDA topics (collapsed Gibbs) =================
/// Latent Dirichlet allocation by collapsed Gibbs sampling
/// (alpha=0.5, beta=0.05, 8 deterministic restarts x 200 sweeps,
/// seeded xorshift; best log-likelihood run wins, empty topics rejected).
pub fn lda_topics(docs: &[&str], k: usize) -> Option<MoreAnswer> {
    if k == 0 || k > 8 || docs.len() < 2 || docs.len() > 100 {
        return None;
    }
    let doc_words: Vec<Vec<String>> = docs
        .iter()
        .map(|d| words(d).into_iter().filter(|w| w.len() >= 2).collect())
        .collect();
    if doc_words.iter().any(|d| d.is_empty()) {
        return None;
    }
    let total_tokens: usize = doc_words.iter().map(|d| d.len()).sum();
    if total_tokens > 2000 {
        return None;
    }
    let mut vocab: Vec<String> = doc_words
        .iter()
        .flatten()
        .cloned()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    vocab.sort();
    if vocab.len() < k || vocab.len() > 500 {
        return None;
    }
    let wid: HashMap<&str, usize> = vocab
        .iter()
        .enumerate()
        .map(|(i, w)| (w.as_str(), i))
        .collect();
    let docs_idx: Vec<Vec<usize>> = doc_words
        .iter()
        .map(|d| d.iter().map(|w| wid[w.as_str()]).collect())
        .collect();
    let (alpha, beta, v) = (0.5f64, 0.05f64, vocab.len() as f64);
    // Collapsed Gibbs can collapse onto one topic on tiny corpora, so
    // run deterministic restarts (first doc-seeded, rest seeded-random)
    // and keep the best log-likelihood run with no empty topic.
    let mut best_run: Option<(f64, Vec<Vec<usize>>, Vec<Vec<usize>>)> = None;
    for restart in 0..8u64 {
        let mut rng = Rng::new(0x4C44415F47494242 ^ restart.wrapping_mul(0x9E3779B9));
        let mut z: Vec<Vec<usize>> = docs_idx
            .iter()
            .enumerate()
            .map(|(d, doc)| {
                doc.iter()
                    .map(|_| if restart == 0 { d % k } else { rng.below(k) })
                    .collect()
            })
            .collect();
        let mut ndk = vec![vec![0usize; k]; docs.len()];
        let mut nkw = vec![vec![0usize; vocab.len()]; k];
        let mut nk = vec![0usize; k];
        for (d, doc) in docs_idx.iter().enumerate() {
            for (i, &w) in doc.iter().enumerate() {
                let t = z[d][i];
                ndk[d][t] += 1;
                nkw[t][w] += 1;
                nk[t] += 1;
            }
        }
        for _ in 0..200 {
            for d in 0..docs_idx.len() {
                for i in 0..docs_idx[d].len() {
                    let (w, old) = (docs_idx[d][i], z[d][i]);
                    ndk[d][old] -= 1;
                    nkw[old][w] -= 1;
                    nk[old] -= 1;
                    let probs: Vec<f64> = (0..k)
                        .map(|t| {
                            (ndk[d][t] as f64 + alpha) * (nkw[t][w] as f64 + beta)
                                / (nk[t] as f64 + v * beta)
                        })
                        .collect();
                    let sum: f64 = probs.iter().sum();
                    let mut r = rng.f64() * sum;
                    let mut new_t = k - 1;
                    for (t, p) in probs.iter().enumerate() {
                        r -= p;
                        if r <= 0.0 {
                            new_t = t;
                            break;
                        }
                    }
                    z[d][i] = new_t;
                    ndk[d][new_t] += 1;
                    nkw[new_t][w] += 1;
                    nk[new_t] += 1;
                }
            }
        }
        if nk.iter().any(|&c| c == 0) {
            continue;
        } // collapsed run
          // log-likelihood under theta/phi point estimates
        let mut ll = 0.0;
        for (d, doc) in docs_idx.iter().enumerate() {
            for &w in doc {
                let pw: f64 = (0..k)
                    .map(|t| {
                        let theta =
                            (ndk[d][t] as f64 + alpha) / (doc.len() as f64 + k as f64 * alpha);
                        let phi = (nkw[t][w] as f64 + beta) / (nk[t] as f64 + v * beta);
                        theta * phi
                    })
                    .sum();
                ll += pw.max(1e-300).ln();
            }
        }
        if best_run.as_ref().map_or(true, |(bl, ..)| ll > *bl) {
            best_run = Some((ll, ndk, nkw));
        }
    }
    let (_, ndk, nkw) = best_run?;
    // top words per topic; order topics by top word for stable output
    let mut topics: Vec<(Vec<String>, usize)> = (0..k)
        .map(|t| {
            let mut ws: Vec<(usize, &String)> = nkw[t]
                .iter()
                .enumerate()
                .filter(|(_, &c)| c > 0)
                .map(|(w, &c)| (c, &vocab[w]))
                .collect();
            ws.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
            (ws.iter().take(5).map(|(_, w)| (*w).clone()).collect(), t)
        })
        .collect();
    topics.sort_by(|a, b| a.0.first().cmp(&b.0.first()));
    let remap: HashMap<usize, usize> = topics
        .iter()
        .enumerate()
        .map(|(new, (_, old))| (*old, new))
        .collect();
    let doc_topics: Vec<String> = (0..docs.len())
        .map(|d| {
            let best = (0..k).max_by_key(|&t| ndk[d][t]).unwrap();
            remap[&best].to_string()
        })
        .collect();
    let parts: Vec<String> = topics
        .iter()
        .enumerate()
        .map(|(i, (ws, _))| format!("topic {}: {}", i, ws.join(", ")))
        .collect();
    ans(
        format!(
            "{} (doc topics: {}; LDA collapsed Gibbs, {} docs, {} words)",
            parts.join("; "),
            doc_topics.join(","),
            docs.len(),
            vocab.len()
        ),
        0.88,
        "lda-topics",
    )
}

// ================= 6. k-means =================
/// Farthest-point initialisation (deterministic) + Lloyd's algorithm.
/// Clusters are reported sorted by centroid, members by input index.
pub fn kmeans(points: &[Vec<f64>], k: usize) -> Option<MoreAnswer> {
    if points.is_empty() || points.len() > 500 || k == 0 || k > 10 || k > points.len() {
        return None;
    }
    let dim = points[0].len();
    if dim == 0
        || dim > 8
        || points
            .iter()
            .any(|p| p.len() != dim || p.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let dist2 = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    let centre: Vec<f64> = (0..dim)
        .map(|d| mean(&points.iter().map(|p| p[d]).collect::<Vec<_>>()))
        .collect();
    let first = (0..points.len())
        .min_by(|&a, &b| {
            dist2(&points[a], &centre)
                .partial_cmp(&dist2(&points[b], &centre))
                .unwrap()
        })
        .unwrap();
    let mut centroids = vec![points[first].clone()];
    while centroids.len() < k {
        let next = (0..points.len())
            .max_by(|&a, &b| {
                let da = centroids
                    .iter()
                    .map(|c| dist2(&points[a], c))
                    .fold(f64::INFINITY, f64::min);
                let db = centroids
                    .iter()
                    .map(|c| dist2(&points[b], c))
                    .fold(f64::INFINITY, f64::min);
                da.partial_cmp(&db).unwrap()
            })
            .unwrap();
        centroids.push(points[next].clone());
    }
    let mut assign = vec![0usize; points.len()];
    for _ in 0..100 {
        let mut changed = false;
        for (i, p) in points.iter().enumerate() {
            let best = (0..k)
                .min_by(|&a, &b| {
                    dist2(p, &centroids[a])
                        .partial_cmp(&dist2(p, &centroids[b]))
                        .unwrap()
                })
                .unwrap();
            if best != assign[i] {
                assign[i] = best;
                changed = true;
            }
        }
        for c in 0..k {
            let members: Vec<&Vec<f64>> = points
                .iter()
                .zip(&assign)
                .filter(|(_, &a)| a == c)
                .map(|(p, _)| p)
                .collect();
            if members.is_empty() {
                // re-seed an empty cluster at the worst-served point
                let worst = (0..points.len())
                    .max_by(|&a, &b| {
                        dist2(&points[a], &centroids[assign[a]])
                            .partial_cmp(&dist2(&points[b], &centroids[assign[b]]))
                            .unwrap()
                    })
                    .unwrap();
                centroids[c] = points[worst].clone();
                changed = true;
            } else {
                centroids[c] = (0..dim)
                    .map(|d| mean(&members.iter().map(|p| p[d]).collect::<Vec<_>>()))
                    .collect();
            }
        }
        if !changed {
            break;
        }
    }
    let inertia: f64 = points
        .iter()
        .zip(&assign)
        .map(|(p, &a)| dist2(p, &centroids[a]))
        .sum();
    let mut clusters: Vec<(Vec<f64>, Vec<usize>)> = (0..k)
        .map(|c| {
            (
                centroids[c].clone(),
                (0..points.len()).filter(|&i| assign[i] == c).collect(),
            )
        })
        .collect();
    clusters.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let parts: Vec<String> = clusters
        .iter()
        .enumerate()
        .map(|(i, (c, m))| {
            format!(
                "cluster {}: centroid ({}), members [{}]",
                i,
                c.iter().map(|v| fmt_num(*v)).collect::<Vec<_>>().join(", "),
                m.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect();
    ans(
        format!("{} (inertia={})", parts.join("; "), fmt_num(inertia)),
        if k == 1 { 0.95 } else { 0.92 },
        "kmeans",
    )
}

// ================= 7. PCA =================
/// First principal component by power iteration on the covariance
/// matrix (several deterministic starts, best Rayleigh quotient wins).
/// Sign is canonicalised: largest-|component| entry is positive.
pub fn pca(points: &[Vec<f64>]) -> Option<MoreAnswer> {
    if points.len() < 3 || points.len() > 500 {
        return None;
    }
    let dim = points[0].len();
    if dim < 2
        || dim > 16
        || points
            .iter()
            .any(|p| p.len() != dim || p.iter().any(|v| !v.is_finite()))
    {
        return None;
    }
    let n = points.len() as f64;
    let means: Vec<f64> = (0..dim)
        .map(|d| mean(&points.iter().map(|p| p[d]).collect::<Vec<_>>()))
        .collect();
    let mut cov = vec![vec![0.0; dim]; dim];
    for p in points {
        for i in 0..dim {
            for j in 0..dim {
                cov[i][j] += (p[i] - means[i]) * (p[j] - means[j]) / (n - 1.0);
            }
        }
    }
    let total_var: f64 = (0..dim).map(|i| cov[i][i]).sum();
    if total_var <= 1e-15 {
        return None;
    } // no variance to explain
    let mut starts: Vec<Vec<f64>> = vec![vec![1.0; dim]];
    for i in 0..dim {
        let mut e = vec![0.0; dim];
        e[i] = 1.0;
        starts.push(e);
    }
    let mut best: Option<(f64, Vec<f64>)> = None; // eigenvalue, vector
    for start in starts {
        let mut vec = start;
        for _ in 0..1000 {
            let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm < 1e-15 {
                break;
            }
            vec.iter_mut().for_each(|v| *v /= norm);
            let next: Vec<f64> = cov
                .iter()
                .map(|row| row.iter().zip(&vec).map(|(c, v)| c * v).sum())
                .collect();
            let delta: f64 = next
                .iter()
                .zip(&vec)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            vec = next;
            if delta < 1e-13 {
                break;
            }
        }
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm < 1e-15 {
            continue;
        }
        vec.iter_mut().for_each(|v| *v /= norm);
        let eigen: f64 = cov
            .iter()
            .enumerate()
            .map(|(i, row)| vec[i] * row.iter().zip(&vec).map(|(c, v)| c * v).sum::<f64>())
            .sum();
        if best.as_ref().map_or(true, |(be, _)| eigen > *be + 1e-12) {
            best = Some((eigen, vec));
        }
    }
    let (eigen, mut pc1) = best?;
    let pivot = (0..dim)
        .max_by(|&a, &b| pc1[a].abs().partial_cmp(&pc1[b].abs()).unwrap())
        .unwrap();
    if pc1[pivot] < 0.0 {
        pc1.iter_mut().for_each(|v| *v = -*v);
    }
    let explained = (eigen / total_var).clamp(0.0, 1.0);
    ans(
        format!(
            "PC1 = ({}), variance explained = {:.1}% \
                 (eigenvalue={}, total variance={})",
            pc1.iter()
                .map(|v| format!("{:.4}", v))
                .collect::<Vec<_>>()
                .join(", "),
            explained * 100.0,
            fmt_num(eigen),
            fmt_num(total_var)
        ),
        (0.90 + 0.05 * explained) as f32,
        "pca",
    )
}

// ================= 8. PageRank + shortest path =================
fn parse_graph(payload: &str) -> Option<(Vec<String>, Vec<Vec<usize>>)> {
    let mut nodes: Vec<String> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let id = |name: &str,
              nodes: &mut Vec<String>,
              index: &mut HashMap<String, usize>|
     -> Option<usize> {
        if name.is_empty()
            || name.len() > 64
            || !name
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
        {
            return None;
        }
        if let Some(&i) = index.get(name) {
            return Some(i);
        }
        if nodes.len() >= 500 {
            return None;
        }
        index.insert(name.to_string(), nodes.len());
        nodes.push(name.to_string());
        Some(nodes.len() - 1)
    };
    for tok in payload
        .to_lowercase()
        .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
        .filter(|s| !s.is_empty())
    {
        let (a, b) = tok.split_once("->")?;
        let (a, b) = (
            id(a, &mut nodes, &mut index)?,
            id(b, &mut nodes, &mut index)?,
        );
        edges.push((a, b));
        if edges.len() > 2000 {
            return None;
        }
    }
    if edges.is_empty() {
        return None;
    }
    let mut adj = vec![Vec::new(); nodes.len()];
    for (a, b) in edges {
        if !adj[a].contains(&b) {
            adj[a].push(b);
        }
    }
    Some((nodes, adj))
}
/// PageRank (damping 0.85, dangling nodes redistribute uniformly,
/// power iteration to 1e-12). Payload: "a->b b->c c->a c->b".
pub fn pagerank(payload: &str) -> Option<MoreAnswer> {
    let (nodes, adj) = parse_graph(payload)?;
    let n = nodes.len();
    let d = 0.85;
    let mut rank = vec![1.0 / n as f64; n];
    for _ in 0..200 {
        let dangling: f64 = (0..n).filter(|&i| adj[i].is_empty()).map(|i| rank[i]).sum();
        let mut next = vec![(1.0 - d) / n as f64 + d * dangling / n as f64; n];
        for i in 0..n {
            if adj[i].is_empty() {
                continue;
            }
            let share = d * rank[i] / adj[i].len() as f64;
            for &j in &adj[i] {
                next[j] += share;
            }
        }
        let delta: f64 = next.iter().zip(&rank).map(|(a, b)| (a - b).abs()).sum();
        rank = next;
        if delta < 1e-12 {
            break;
        }
    }
    let mut scored: Vec<(&String, f64)> = nodes.iter().zip(rank).map(|(n, r)| (n, r)).collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(b.0)));
    let list: Vec<String> = scored
        .iter()
        .map(|(n, r)| format!("{}={:.4}", n, r))
        .collect();
    ans(
        format!("pagerank: {} (damping=0.85, {} nodes)", list.join(", "), n),
        0.95,
        "pagerank-graph",
    )
}
/// BFS shortest directed path. Payload is the edge list, as in pagerank.
pub fn shortest_path(payload: &str, from: &str, to: &str) -> Option<MoreAnswer> {
    let (nodes, adj) = parse_graph(payload)?;
    let idx = |name: &str| nodes.iter().position(|n| n == &name.to_lowercase());
    let (src, dst) = (idx(from)?, idx(to)?);
    let mut parent: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut seen = vec![false; nodes.len()];
    let mut queue = VecDeque::from([src]);
    seen[src] = true;
    while let Some(u) = queue.pop_front() {
        if u == dst {
            break;
        }
        for &v in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                parent[v] = Some(u);
                queue.push_back(v);
            }
        }
    }
    if !seen[dst] {
        return ans(
            format!("no path from {} to {}", from, to),
            1.0,
            "pagerank-graph",
        );
    }
    let mut path = vec![dst];
    while *path.last().unwrap() != src {
        path.push(parent[*path.last().unwrap()]?);
    }
    path.reverse();
    let names: Vec<&str> = path.iter().map(|&i| nodes[i].as_str()).collect();
    ans(
        format!(
            "shortest path: {} ({} hop{})",
            names.join(" -> "),
            path.len() - 1,
            if path.len() == 2 { "" } else { "s" }
        ),
        1.0,
        "pagerank-graph",
    )
}

// ================= 9. PPM prediction =================
/// Order-2 prediction by partial matching (PPM-C style): probability
/// mass escapes to the order-1, order-0 and finally uniform models.
/// Predicts the next char after `text`, trained on `text` itself.
pub fn ppm_predict(text: &str) -> Option<MoreAnswer> {
    let chars: Vec<char> = text.trim().chars().collect();
    if chars.len() < 4 || chars.len() > 2000 {
        return None;
    }
    let mut alphabet: Vec<char> = chars
        .iter()
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    alphabet.sort();
    fn prob(chars: &[char], alphabet: &[char], c: char, order: usize) -> f64 {
        if order == 0 {
            let total = chars.len() as f64;
            let types = alphabet.len() as f64;
            let count = chars.iter().filter(|&&x| x == c).count() as f64;
            // escape to uniform over the alphabet
            return count / (total + types) + types / (total + types) / types;
        }
        let ctx = &chars[chars.len() - order..];
        let (mut count, mut total) = (0.0f64, 0.0f64);
        let mut seen: HashSet<char> = HashSet::new();
        for i in order..chars.len() {
            if &chars[i - order..i] == ctx {
                total += 1.0;
                seen.insert(chars[i]);
                if chars[i] == c {
                    count += 1.0;
                }
            }
        }
        if total == 0.0 {
            return prob(chars, alphabet, c, order - 1);
        }
        let types = seen.len() as f64;
        count / (total + types) + types / (total + types) * prob(chars, alphabet, c, order - 1)
    }
    let mut dist: Vec<(char, f64)> = alphabet
        .iter()
        .map(|&c| (c, prob(&chars, &alphabet, c, 2)))
        .collect();
    let sum: f64 = dist.iter().map(|(_, p)| p).sum();
    if sum <= 0.0 {
        return None;
    }
    dist.iter_mut().for_each(|(_, p)| *p /= sum);
    dist.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let show = |c: char| format!("'{}'", c.escape_debug());
    let top: Vec<String> = dist
        .iter()
        .take(5)
        .map(|(c, p)| format!("{}={:.3}", show(*c), p))
        .collect();
    let ctx: String = chars[chars.len() - 2..].iter().collect();
    ans(
        format!(
            "next char: {} p={:.3}; distribution: {} \
                 (order-2 PPM with escape, context {:?})",
            show(dist[0].0),
            dist[0].1,
            top.join(", "),
            ctx
        ),
        (0.85 + 0.10 * dist[0].1) as f32,
        "ppm-prediction",
    )
}

// ================= 10. genetic programming =================
#[derive(Clone, Debug)]
enum Expr {
    X,
    C(i64),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
}
impl Expr {
    fn eval(&self, x: f64) -> f64 {
        let v = match self {
            Expr::X => x,
            Expr::C(c) => *c as f64,
            Expr::Add(a, b) => a.eval(x) + b.eval(x),
            Expr::Sub(a, b) => a.eval(x) - b.eval(x),
            Expr::Mul(a, b) => a.eval(x) * b.eval(x),
        };
        if v.is_finite() && v.abs() < 1e12 {
            v
        } else {
            1e12
        }
    }
    fn size(&self) -> usize {
        match self {
            Expr::X | Expr::C(_) => 1,
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) => 1 + a.size() + b.size(),
        }
    }
    fn get(&self, target: usize, counter: &mut usize) -> Option<Expr> {
        if *counter == target {
            return Some(self.clone());
        }
        *counter += 1;
        match self {
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) => {
                a.get(target, counter).or_else(|| b.get(target, counter))
            }
            _ => None,
        }
    }
    fn replace(&self, target: usize, counter: &mut usize, new: &Expr) -> Expr {
        if *counter == target {
            return new.clone();
        }
        *counter += 1;
        match self {
            Expr::Add(a, b) => Expr::Add(
                Box::new(a.replace(target, counter, new)),
                Box::new(b.replace(target, counter, new)),
            ),
            Expr::Sub(a, b) => Expr::Sub(
                Box::new(a.replace(target, counter, new)),
                Box::new(b.replace(target, counter, new)),
            ),
            Expr::Mul(a, b) => Expr::Mul(
                Box::new(a.replace(target, counter, new)),
                Box::new(b.replace(target, counter, new)),
            ),
            leaf => leaf.clone(),
        }
    }
    fn simplify(&self) -> Expr {
        match self {
            Expr::Add(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::C(x), Expr::C(y)) => Expr::C(x + y),
                (Expr::C(0), e) | (e, Expr::C(0)) => e,
                (a, b) => Expr::Add(Box::new(a), Box::new(b)),
            },
            Expr::Sub(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::C(x), Expr::C(y)) => Expr::C(x - y),
                (e, Expr::C(0)) => e,
                (a, b) => Expr::Sub(Box::new(a), Box::new(b)),
            },
            Expr::Mul(a, b) => match (a.simplify(), b.simplify()) {
                (Expr::C(x), Expr::C(y)) => Expr::C(x * y),
                (Expr::C(0), _) | (_, Expr::C(0)) => Expr::C(0),
                (Expr::C(1), e) | (e, Expr::C(1)) => e,
                (a, b) => Expr::Mul(Box::new(a), Box::new(b)),
            },
            leaf => leaf.clone(),
        }
    }
    fn fmt(&self) -> String {
        match self {
            Expr::X => "x".to_string(),
            Expr::C(c) => c.to_string(),
            Expr::Add(a, b) => format!("{} + {}", a.fmt(), b.fmt()),
            Expr::Sub(a, b) => format!(
                "{} - {}",
                a.fmt(),
                match **b {
                    Expr::Add(..) | Expr::Sub(..) => format!("({})", b.fmt()),
                    _ => b.fmt(),
                }
            ),
            Expr::Mul(a, b) => {
                let wrap = |e: &Expr| match e {
                    Expr::Add(..) | Expr::Sub(..) => format!("({})", e.fmt()),
                    Expr::C(c) if *c < 0 => format!("({})", e.fmt()),
                    _ => e.fmt(),
                };
                // "2*x" reads better than "2 * x" for a coefficient
                if matches!(**a, Expr::C(_)) && matches!(**b, Expr::X) {
                    format!("{}*x", a.fmt())
                } else {
                    format!("{} * {}", wrap(a), wrap(b))
                }
            }
        }
    }
}
fn random_expr(rng: &mut Rng, depth: usize) -> Expr {
    if depth == 0 || rng.f64() < 0.3 {
        if rng.f64() < 0.6 {
            Expr::X
        } else {
            Expr::C(rng.range_i64(-5, 10))
        }
    } else {
        let (a, b) = (
            Box::new(random_expr(rng, depth - 1)),
            Box::new(random_expr(rng, depth - 1)),
        );
        match rng.below(3) {
            0 => Expr::Add(a, b),
            1 => Expr::Sub(a, b),
            _ => Expr::Mul(a, b),
        }
    }
}
/// Evolve an expression over x (+, -, *, integer constants) fitting the
/// (x, y) pairs: population 512 (seeded with simple linear/quadratic
/// building blocks plus random trees), tournament selection, subtree
/// crossover, subtree mutation, elitism. Deterministic seed. Fitness
/// is MSE plus a small size penalty, so exact-and-simple wins. Declines
/// when the best evolved fit explains under half the variance.
pub fn evolve_expression(pairs: &[(f64, f64)]) -> Option<MoreAnswer> {
    if pairs.len() < 3
        || pairs.len() > 50
        || pairs.iter().any(|(x, y)| !x.is_finite() || !y.is_finite())
    {
        return None;
    }
    let distinct_x: HashSet<u64> = pairs.iter().map(|(x, _)| x.to_bits()).collect();
    if distinct_x.len() < 3 {
        return None;
    }
    let mse = |e: &Expr| {
        pairs
            .iter()
            .map(|(x, y)| (e.eval(*x) - y).powi(2))
            .sum::<f64>()
            / pairs.len() as f64
    };
    let fitness = |e: &Expr| mse(e) + 0.001 * e.size() as f64;
    let mut rng = Rng::new(0x47505F45564F4C56); // "GP_EVOLV"
    let mut pop: Vec<Expr> = Vec::new();
    // seeded building blocks: c*x+d and c*x*x+d families
    for c in -5..=5i64 {
        pop.push(Expr::Mul(Box::new(Expr::C(c)), Box::new(Expr::X)));
        for d in -10..=10i64 {
            pop.push(Expr::Add(
                Box::new(Expr::Mul(Box::new(Expr::C(c)), Box::new(Expr::X))),
                Box::new(Expr::C(d)),
            ));
        }
    }
    for c in -3..=3i64 {
        for d in -5..=5i64 {
            pop.push(Expr::Add(
                Box::new(Expr::Mul(
                    Box::new(Expr::C(c)),
                    Box::new(Expr::Mul(Box::new(Expr::X), Box::new(Expr::X))),
                )),
                Box::new(Expr::C(d)),
            ));
        }
    }
    while pop.len() < 512 {
        pop.push(random_expr(&mut rng, 4));
    }
    let mut generations = 0usize;
    for gen in 0..150 {
        generations = gen + 1;
        pop.sort_by(|a, b| fitness(a).partial_cmp(&fitness(b)).unwrap());
        if gen >= 20 && mse(&pop[0]) < 1e-12 {
            break;
        } // exact fit found
        let mut next: Vec<Expr> = pop.iter().take(8).cloned().collect();
        let tournament = |rng: &mut Rng, pop: &[Expr]| -> Expr {
            (0..3)
                .map(|_| &pop[rng.below(pop.len())])
                .min_by(|a, b| fitness(a).partial_cmp(&fitness(b)).unwrap())
                .unwrap()
                .clone()
        };
        while next.len() < 512 {
            let parent = tournament(&mut rng, &pop);
            let mut child = if rng.f64() < 0.7 {
                let mate = tournament(&mut rng, &pop);
                let donor = mate.get(rng.below(mate.size()), &mut 0).unwrap_or(Expr::X);
                parent.replace(rng.below(parent.size()), &mut 0, &donor)
            } else {
                parent
            };
            if rng.f64() < 0.25 {
                let mutant = random_expr(&mut rng, 2);
                child = child.replace(rng.below(child.size()), &mut 0, &mutant);
            }
            if child.size() > 31 {
                child = random_expr(&mut rng, 3);
            }
            next.push(child);
        }
        pop = next;
    }
    pop.sort_by(|a, b| fitness(a).partial_cmp(&fitness(b)).unwrap());
    let best = pop[0].simplify();
    let best_mse = mse(&best);
    let y_mean = mean(&pairs.iter().map(|(_, y)| *y).collect::<Vec<_>>());
    let ss_tot: f64 = pairs.iter().map(|(_, y)| (y - y_mean).powi(2)).sum();
    let r2 = if ss_tot > 1e-15 {
        1.0 - best_mse * pairs.len() as f64 / ss_tot
    } else if best_mse < 1e-12 {
        1.0
    } else {
        0.0
    };
    if r2 < 0.5 {
        return None;
    } // no decent fit evolved: escalate
    let exact = best_mse < 1e-12;
    ans(
        format!(
            "expression: {} (fitness MSE={}, RMSE={:.4}{}; genetic \
                 programming pop=512, generations={})",
            best.fmt(),
            fmt_num(best_mse),
            best_mse.sqrt(),
            if exact { ", exact fit" } else { "" },
            generations
        ),
        if exact {
            1.0
        } else {
            (0.85 + 0.07 * r2.min(1.0)) as f32
        },
        "genetic-programming",
    )
}

// ================= dispatch =================
/// Try the mechanism named by an explicit prefix (see module docs for
/// the exact formats). None = decline/escalate to generated AI.
pub fn answer(q: &str) -> Option<MoreAnswer> {
    let q = q.trim();
    if q.is_empty() || q.len() > MAX_QUERY {
        return None;
    }
    let lower = q.to_lowercase();
    // payload after an ASCII prefix (prefix bytes are ASCII, so slicing
    // the original at the prefix length is exact)
    let after = |pat: &str| -> Option<&str> {
        if lower.starts_with(pat) {
            Some(q[pat.len()..].trim())
        } else {
            None
        }
    };
    if let Some(p) = after("anomalies:")
        .or_else(|| after("anomaly:"))
        .or_else(|| after("outliers:"))
    {
        return anomalies(&parse_num_list(p, 1000)?);
    }
    if let Some(p) = after("forecast:") {
        let pl = p.to_lowercase();
        let (series, horizon) = match pl.rfind(" next ") {
            Some(pos) => (&p[..pos], p[pos + 6..].trim().parse::<usize>().ok()?),
            None => (p, 1),
        };
        return forecast(&parse_num_list(series, 1000)?, horizon);
    }
    if let Some(p) = after("recommend:") {
        return recommend(p);
    }
    if let Some(p) = after("language:")
        .or_else(|| after("language id:"))
        .or_else(|| after("langid:"))
    {
        return identify_language(p);
    }
    // "topics 2: doc | doc | ..." (bare "topics:" defaults to 2)
    if lower.starts_with("topics") {
        let rest = &lower[6..];
        let (k, payload) = if let Some(p) = after("topics:") {
            (2, p)
        } else if rest.starts_with(' ') {
            let colon = rest.find(':')?;
            (
                rest[1..colon].trim().parse::<usize>().ok()?,
                q[6 + colon + 1..].trim(),
            )
        } else {
            return None;
        };
        let docs: Vec<&str> = payload.split('|').map(|d| d.trim()).collect();
        return lda_topics(&docs, k);
    }
    // "kmeans 2: 0,0 0,1 ..." ("k-means" also accepted)
    for kw in ["kmeans", "k-means"] {
        if lower.starts_with(kw) {
            let rest = &lower[kw.len()..];
            if !rest.starts_with(' ') {
                return None;
            }
            let colon = rest.find(':')?;
            let k: usize = rest[1..colon].trim().parse().ok()?;
            return kmeans(&parse_points(q[kw.len() + colon + 1..].trim(), 500)?, k);
        }
    }
    if let Some(p) = after("pca:") {
        return pca(&parse_points(p, 500)?);
    }
    if let Some(p) = after("pagerank:").or_else(|| after("page rank:")) {
        return pagerank(p);
    }
    // "shortest path a to c: a->b b->c"
    if lower.starts_with("shortest path ") {
        let rest = &q[14..];
        let (head, edges) = rest.split_once(':')?;
        let t: Vec<&str> = head.split_whitespace().collect();
        if t.len() != 3 || !t[1].eq_ignore_ascii_case("to") {
            return None;
        }
        return shortest_path(edges.trim(), t[0], t[2]);
    }
    if let Some(p) = after("ppm:") {
        return ppm_predict(p);
    }
    if let Some(p) = after("evolve:")
        .or_else(|| after("genetic programming:"))
        .or_else(|| after("fit expression:"))
    {
        let mut pairs = Vec::new();
        for tok in p
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
        {
            let (x, y) = tok.split_once("->")?;
            let (x, y): (f64, f64) = (x.parse().ok()?, y.parse().ok()?);
            pairs.push((x, y));
            if pairs.len() > 50 {
                return None;
            }
        }
        return evolve_expression(&pairs);
    }
    None
}

// ================= tests =================
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anomaly_detection() {
        let a = answer("anomalies: 1,1,1,50,1,1").unwrap();
        assert_eq!(a.mechanism, "anomaly-detection");
        assert!(a.text.contains("index 3: 50"), "{}", a.text);
        let none = answer("anomalies: 10,11,9,10,11,10").unwrap();
        assert!(none.text.contains("no anomalies"), "{}", none.text);
        // MAD path: one wild value among spread data
        let mad = anomalies(&[2.0, 3.0, 3.0, 4.0, 3.0, 2.0, 4.0, 90.0]).unwrap();
        assert!(mad.text.contains("index 7: 90"), "{}", mad.text);
    }

    #[test]
    fn forecasting() {
        let a = answer("forecast: 1,2,3,4,5 next 2").unwrap();
        assert_eq!(a.mechanism, "forecasting");
        assert!(a.text.contains("forecast next 2: 6, 7"), "{}", a.text);
        assert!(a.confidence >= 0.85 && a.confidence <= 0.95);
        assert!(forecast(&[1.0, 2.0], 1).is_none()); // too short
    }

    #[test]
    fn collaborative_filtering() {
        let a = answer(
            "recommend: ratings alice:book1=5,book2=3 \
                        bob:book1=4,book3=5 carol:book2=4,book3=2 \
                        for alice",
        )
        .unwrap();
        assert_eq!(a.mechanism, "collaborative-filtering");
        assert!(a.text.contains("book3="), "{}", a.text);
        // weighted prediction sits between carol's 2 and bob's 5
        let pred: f64 = a
            .text
            .split("book3=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(pred > 3.0 && pred < 4.5, "{}", pred);
        assert!(recommend("ratings alice:book1=5 for nobody").is_none());
    }

    #[test]
    fn language_id() {
        let a = answer("language: bonjour le monde merci beaucoup").unwrap();
        assert_eq!(a.mechanism, "language-id");
        assert!(a.text.contains("French (fr)"), "{}", a.text);
        let en = answer(
            "language: thank you very much for your help \
                         with the house and the family",
        )
        .unwrap();
        assert!(en.text.contains("English (en)"), "{}", en.text);
        assert!(answer("language: hola").is_none()); // too short
    }

    #[test]
    fn lda_topics() {
        let a = answer(
            "topics 2: cats dogs pets | stocks bonds market | \
                        dogs puppies cats | market trading stocks",
        )
        .unwrap();
        assert_eq!(a.mechanism, "lda-topics");
        assert!(a.text.contains("topic 0:"), "{}", a.text);
        assert!(a.text.contains("topic 1:"), "{}", a.text);
        // the two vocabularies separate: cats and stocks in different topics
        let topic_of = |w: &str| a.text.split(';').position(|part| part.contains(w)).unwrap();
        assert_ne!(topic_of("cats"), topic_of("stocks"), "{}", a.text);
        assert_eq!(topic_of("cats"), topic_of("dogs"), "{}", a.text);
        // deterministic: same input, same answer
        let b = answer(
            "topics 2: cats dogs pets | stocks bonds market | \
                        dogs puppies cats | market trading stocks",
        )
        .unwrap();
        assert_eq!(a.text, b.text);
    }

    #[test]
    fn kmeans_clusters() {
        let a = answer("kmeans 2: 0,0 0,1 10,10 10,11").unwrap();
        assert_eq!(a.mechanism, "kmeans");
        assert!(
            a.text.contains("centroid (0, 0.5), members [0, 1]"),
            "{}",
            a.text
        );
        assert!(
            a.text.contains("centroid (10, 10.5), members [2, 3]"),
            "{}",
            a.text
        );
        assert!(kmeans(&[vec![0.0], vec![1.0]], 3).is_none()); // k > n
    }

    #[test]
    fn pca_component() {
        let a = answer("pca: 1,2 2,4 3,6 4,8").unwrap();
        assert_eq!(a.mechanism, "pca");
        // data lie on y=2x: PC1 ~ (0.447, 0.894), ~100% variance
        assert!(a.text.contains("0.4472"), "{}", a.text);
        assert!(a.text.contains("0.8944"), "{}", a.text);
        assert!(a.text.contains("100.0%"), "{}", a.text);
        assert!(pca(&[vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]]).is_none());
        // zero variance
    }

    #[test]
    fn pagerank_and_shortest_path() {
        let a = answer("pagerank: a->b b->c c->a c->b").unwrap();
        assert_eq!(a.mechanism, "pagerank-graph");
        // b has two in-links (a and c): it must rank first
        assert!(a.text.starts_with("pagerank: b="), "{}", a.text);
        let scores: f64 = a
            .text
            .split(':')
            .nth(1)
            .unwrap()
            .split('(')
            .next()
            .unwrap()
            .split(',')
            .map(|s| s.split('=').nth(1).unwrap().trim().parse::<f64>().unwrap())
            .sum();
        assert!((scores - 1.0).abs() < 0.01, "{}", scores);
        let p = answer("shortest path a to c: a->b b->c").unwrap();
        assert!(p.text.contains("a -> b -> c"), "{}", p.text);
        assert_eq!(p.confidence, 1.0);
        let no = answer("shortest path c to a: a->b b->c").unwrap();
        assert!(no.text.contains("no path"), "{}", no.text);
    }

    #[test]
    fn ppm_prediction() {
        let a = answer("ppm: abababab").unwrap();
        assert_eq!(a.mechanism, "ppm-prediction");
        assert!(a.text.contains("next char: 'a'"), "{}", a.text);
        assert!(ppm_predict("ab").is_none()); // too short
    }

    #[test]
    fn genetic_programming() {
        let a = answer("evolve: 1->3, 2->5, 3->7, 4->9").unwrap();
        assert_eq!(a.mechanism, "genetic-programming");
        assert!(a.text.contains("exact fit"), "{}", a.text);
        assert_eq!(a.confidence, 1.0);
        // the evolved expression really is 2x+1 up to form
        assert!(
            a.text.contains("2*x + 1")
                || a.text.contains("x + x + 1")
                || a.text.contains("2 * x + 1"),
            "{}",
            a.text
        );
        let quad = evolve_expression(&[(0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (3.0, 10.0)]).unwrap();
        assert!(quad.text.contains("exact fit"), "{}", quad.text);
    }

    #[test]
    fn decline_cases() {
        assert!(answer("what is the meaning of life").is_none());
        assert!(answer("").is_none());
        assert!(answer("anomalies: 1,2").is_none()); // too few points
        assert!(answer("forecast: 1,2,3 next 0").is_none());
        assert!(answer("topics 9: a b | c d").is_none()); // k too big
                                                          // oversized input declines instead of grinding
        let big = format!("anomalies: {}", "1,".repeat(6000));
        assert!(answer(&big).is_none());
        let big_series: Vec<f64> = (0..1001).map(|i| i as f64).collect();
        assert!(anomalies(&big_series).is_none());
    }

    #[test]
    fn mechanisms_and_resident() {
        assert_eq!(MECHANISMS.len(), 10);
        assert!(resident_bytes() > 4096);
        assert!(resident_bytes() < 64 * 1024, "{}", resident_bytes());
    }
}
