//! Persistent per-agent / per-project memory for KeimKern (standalone).
//!
//! Two complementary, fixed-size associative stores over the same facts
//! `(key_text, value_text)` — e.g. `("favorite color", "teal")`:
//!
//! 1. **Titans surprise-gated neural memory** (`paradigms_memory::TitansMemory`,
//!    Behrouz et al. 2025): an MLP written online by gradient descent on
//!    `key_embedding -> value_embedding`, with surprise gating (already-known
//!    facts are not rewritten), momentum, and a forgetting gate. Generalizes
//!    to paraphrased keys; lossy for verbatim recall.
//! 2. **HDC/VSA binding** (`paradigms_memory::HyperVec`, Kanerva 2009):
//!    `bound = key_hv XOR value_hv`, all bounds superposed by majority vote
//!    into one fixed-size bundle. Query: `bundle XOR key_hv` ≈ value_hv,
//!    decoded by nearest candidate. Exact symbolic structure at 1 bit/dim;
//!    capacity-limited by bundle interference (measured in the bench).
//!
//! What is stored verbatim: the candidate key/value *strings* (needed to
//! decode a recalled vector back to text, and counted in the byte
//! accounting). What is **not** stored: the pairing. Association lives only
//! in the Titans weights + HDC bundle counts, so recall is genuinely
//! associative and can fail/abstain — it is not a disguised KV table.
//! Symbol hypervectors and text embeddings are regenerable from hashes
//! (seed accounting, same spirit as the procedural core).
//!
//! Persistence: versioned binary format `KEIMMEM1` + CRC-32 checksum,
//! atomic save (tmp file + rename), strict load validation (magic, version,
//! checksum, length consistency, sane dimensions, no trailing bytes).
//! Format v2 persists Titans momentum alongside weights and surprise
//! statistics; v1 remains readable and initializes momentum cold.
//!
//! Standalone (own RNG via paradigms_memory, no crate deps) like the
//! `paradigms_*` spikes; lib.rs/GUI wiring deferred while parallel rounds
//! own those files — `panel_lines` / `summary_json` are the exposure seam.
//! Bench: `examples/speculative_memory_bench.rs`, docs:
//! `docs/speculative-memory.md`.

#[path = "paradigms_memory.rs"]
pub mod paradigms_memory;
use paradigms_memory::{dot, norm, HyperVec, Rng, TitansMemory};

pub const FORMAT_MAGIC: &[u8; 8] = b"KEIMMEM1";
pub const FORMAT_VERSION: u32 = 2;
const LEGACY_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct MemoryConfig {
    /// Titans embedding width (key/value embedding dimension).
    pub d: usize,
    /// Titans hidden width.
    pub h: usize,
    /// HDC hypervector dimension (bits).
    pub hdc_dim: usize,
    /// Max gated write passes per fact (gate stops early once memorized).
    pub write_passes: usize,
    /// Combined-score abstention threshold for `recall`.
    pub abstain_below: f32,
}
impl Default for MemoryConfig {
    fn default() -> Self {
        MemoryConfig {
            d: 24,
            h: 48,
            hdc_dim: 4096,
            write_passes: 60,
            abstain_below: 0.06,
        }
    }
}

/// Deterministic text -> unit embedding (hash projection over words).
/// Regenerable from the text alone; nothing stored per embedding.
pub fn text_embedding(text: &str, d: usize) -> Vec<f32> {
    let mut emb = vec![0f32; d];
    let words: Vec<&str> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let words = if words.is_empty() { vec![text] } else { words };
    for w in &words {
        let mut rng = Rng::new(hash_str(&w.to_lowercase()));
        for e in emb.iter_mut() {
            *e += rng.gauss();
        }
    }
    let n = norm(&emb);
    // Scale to per-dim RMS 0.5: unit-norm embeddings give MSE ~1/d, far
    // below the Titans surprise gate's operating range (first writes
    // would be gated out as "not surprising"). Cosine recall is
    // scale-invariant, so this only sets the loss scale.
    if n > 0.0 {
        let s = 0.5 * (d as f32).sqrt() / n;
        for e in emb.iter_mut() {
            *e *= s;
        }
    }
    emb
}

/// Deterministic symbol hypervector for a string (hash-seeded).
pub fn symbol_hv(text: &str, dim: usize) -> HyperVec {
    HyperVec::random(
        dim,
        &mut Rng::new(hash_str(&text.to_lowercase()) ^ 0x4844_435f_5359_4d42),
    )
}

pub fn hash_str(s: &str) -> u64 {
    // FNV-1a + splitmix finalizer.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut z = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[derive(Clone, Debug)]
pub struct RecallHit {
    pub value: String,
    /// HDC similarity of unbound bundle to candidate value hv, [-1, 1].
    pub hdc_sim: f32,
    /// Cosine of Titans readout to candidate value embedding, [-1, 1].
    pub titans_cos: f32,
    /// Combined score used for ranking.
    pub score: f32,
}

pub struct AgentMemory {
    pub agent_id: String,
    pub project_id: String,
    pub cfg: MemoryConfig,
    pub titans: TitansMemory,
    /// Per-dimension majority counts of bound hypervectors (i16).
    /// Bundle is derived; storing counts keeps the bundle exact under
    /// incremental writes at fixed size (2 bytes/dim).
    pub hdc_counts: Vec<i16>,
    pub keys: Vec<String>,
    pub values: Vec<String>, // unique candidate values (decode codebook)
    pub fact_count: usize,
}

impl AgentMemory {
    pub fn new(agent_id: &str, project_id: &str, cfg: MemoryConfig) -> Self {
        let mut titans = TitansMemory::new_dense_deterministic(cfg.d, cfg.h);
        // Initial loss at embedding RMS 0.5 is ~0.25; the default EMA of
        // 1.0 would gate out the first facts as "not surprising".
        titans.surprise_ema = 0.25;
        titans.gate_floor = 0.002;
        AgentMemory {
            agent_id: agent_id.to_string(),
            project_id: project_id.to_string(),
            hdc_counts: vec![0; cfg.hdc_dim],
            cfg,
            titans,
            keys: Vec::new(),
            values: Vec::new(),
            fact_count: 0,
        }
    }

    /// Current HDC bundle (majority vote; ties -> +1).
    pub fn bundle(&self) -> HyperVec {
        let mut words = vec![0u64; self.cfg.hdc_dim.div_ceil(64)];
        for (i, &c) in self.hdc_counts.iter().enumerate() {
            // Ties broken pseudo-randomly per dimension: an all-+1 tie
            // bias (even fact counts) corrupts every similarity.
            let bit = c > 0 || (c == 0 && hash_str(&i.to_string()) & 1 == 0);
            if bit {
                words[i / 64] |= 1 << (i % 64);
            }
        }
        HyperVec {
            dim: self.cfg.hdc_dim,
            words,
        }
    }

    /// Store one fact. Returns number of Titans writes actually performed
    /// (surprise gate may stop early / skip a redundant fact entirely).
    /// Re-storing the same key with a new value adds a competing binding —
    /// the newer fact wins only insofar as counts/weights shift; there is
    /// no explicit delete (documented limitation).
    pub fn remember(&mut self, key: &str, value: &str) -> usize {
        if !self.keys.iter().any(|k| k == key) {
            self.keys.push(key.to_string());
        }
        if !self.values.iter().any(|v| v == value) {
            self.values.push(value.to_string());
        }
        // HDC binding.
        let bound = symbol_hv(key, self.cfg.hdc_dim).bind(&symbol_hv(value, self.cfg.hdc_dim));
        for i in 0..self.cfg.hdc_dim {
            let bit = (bound.words[i / 64] >> (i % 64)) & 1 == 1;
            self.hdc_counts[i] = self.hdc_counts[i].saturating_add(if bit { 1 } else { -1 });
        }
        // Titans associative write, surprise-gated.
        let k = text_embedding(key, self.cfg.d);
        let v = text_embedding(value, self.cfg.d);
        let before = self.titans.writes;
        for _ in 0..self.cfg.write_passes {
            if !self.titans.present(&k, &v, true) {
                break;
            }
        }
        self.fact_count += 1;
        self.titans.writes - before
    }

    /// Ranked recall for `key` over candidate values. Empty if no values
    /// stored. Use `recall` for the abstaining top-1 form.
    pub fn recall_ranked(&self, key: &str) -> Vec<RecallHit> {
        if self.values.is_empty() {
            return Vec::new();
        }
        let unbound = self.bundle().bind(&symbol_hv(key, self.cfg.hdc_dim));
        let readout = self.titans.read(&text_embedding(key, self.cfg.d));
        let rn = norm(&readout);
        let raw: Vec<(String, f32, f32)> = self
            .values
            .iter()
            .map(|value| {
                let hdc_sim = unbound.similarity(&symbol_hv(value, self.cfg.hdc_dim));
                let vemb = text_embedding(value, self.cfg.d);
                let titans_cos = if rn > 0.0 {
                    dot(&readout, &vemb) / (rn * norm(&vemb))
                } else {
                    0.0
                };
                (value.clone(), hdc_sim, titans_cos)
            })
            .collect();
        // Gated fusion (measured, bench section 3): at 64 facts HDC
        // recall@1 is 64/64 and Titans 6/64; any fixed blend with enough
        // Titans weight to help paraphrases destroys exact-key recall
        // (0.5/0.5 -> 11/64, 0.15 weight -> 47/64), because HDC sims
        // shrink with bundle size (~0.1 at 64 facts) while Titans cosines
        // do not. So: if some candidate has a real HDC signal, rank by
        // HDC (Titans as tiebreak only); otherwise (paraphrased/unknown
        // key — whole-string symbol hv gives ~0 sim) rank by Titans.
        let max_hdc = raw.iter().map(|r| r.1).fold(f32::MIN, f32::max);
        let hdc_mode = max_hdc >= 0.025; // ranking threshold; abstention threshold is stricter (0.05)
        let mut hits: Vec<RecallHit> = raw
            .into_iter()
            .map(|(value, hdc_sim, titans_cos)| RecallHit {
                value,
                hdc_sim,
                titans_cos,
                score: if hdc_mode {
                    hdc_sim + 0.02 * titans_cos
                } else {
                    titans_cos + 0.02 * hdc_sim
                },
            })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        hits
    }

    /// Top-1 recall, abstaining (`None`) when there is no HDC signal
    /// (paraphrased/unknown key: Titans-only ranking is not confident —
    /// an unknown key scored Titans cos 0.60 vs 0.69-0.71 for true
    /// paraphrases, too thin to trust), below the score floor, or when
    /// the runner-up is within 0.02 (ambiguous association).
    /// `recall_ranked` still returns the Titans ranking for paraphrases.
    pub fn recall(&self, key: &str) -> Option<RecallHit> {
        let hits = self.recall_ranked(key);
        let top = hits.first()?;
        if top.hdc_sim < 0.05 {
            return None;
        }
        if top.score < self.cfg.abstain_below {
            return None;
        }
        if let Some(second) = hits.get(1) {
            if top.score - second.score < 0.02 {
                return None;
            }
        }
        Some(top.clone())
    }

    // ------------------------------------------------------------ bytes
    /// Payload breakdown: (Titans weights + momentum, HDC counts, strings,
    /// total file size). `to_bytes().len()` is the exact persisted size.
    pub fn byte_breakdown(&self) -> (usize, usize, usize, usize) {
        let titans = self.titans.payload_bytes() + self.titans.state_bytes();
        let hdc = self.hdc_counts.len() * 2;
        let strings: usize = self
            .keys
            .iter()
            .chain(&self.values)
            .map(|s| s.len() + 4)
            .sum::<usize>()
            + self.agent_id.len()
            + self.project_id.len()
            + 8;
        (titans, hdc, strings, self.to_bytes().len())
    }
    pub fn kilobytes(&self) -> f64 {
        self.to_bytes().len() as f64 / 1024.0
    }

    pub fn panel_lines(&self) -> Vec<String> {
        let (titans, hdc, strings, total) = self.byte_breakdown();
        vec![
            format!("Agent memory: {} / {}", self.agent_id, self.project_id),
            format!("{} facts · {} keys · {} candidate values · Titans writes {}/{} seen",
                self.fact_count, self.keys.len(), self.values.len(),
                self.titans.writes, self.titans.seen),
            format!("{:.1} KiB persisted (Titans {:.1} KiB · HDC counts {:.1} KiB · strings {} B · total {} B)",
                total as f64 / 1024.0, titans as f64 / 1024.0,
                hdc as f64 / 1024.0, strings, total),
        ]
    }
    pub fn summary_json(&self) -> String {
        let (_, _, _, total) = self.byte_breakdown();
        format!(
            "{{\"agent\":{:?},\"project\":{:?},\"facts\":{},\"keys\":{},\"values\":{},\
             \"titans_writes\":{},\"persisted_bytes\":{},\"kilobytes\":{:.2}}}",
            self.agent_id,
            self.project_id,
            self.fact_count,
            self.keys.len(),
            self.values.len(),
            self.titans.writes,
            total,
            total as f64 / 1024.0
        )
    }

    // ------------------------------------------------------- persistence
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(FORMAT_MAGIC);
        buf.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        put_str(&mut buf, &self.agent_id);
        put_str(&mut buf, &self.project_id);
        for v in [
            self.cfg.d,
            self.cfg.h,
            self.cfg.hdc_dim,
            self.cfg.write_passes,
        ] {
            buf.extend_from_slice(&(v as u64).to_le_bytes());
        }
        buf.extend_from_slice(&self.cfg.abstain_below.to_le_bytes());
        for v in [
            self.titans.eta,
            self.titans.theta,
            self.titans.alpha,
            self.titans.gate_frac,
            self.titans.gate_floor,
            self.titans.surprise_ema,
        ] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(self.titans.writes as u64).to_le_bytes());
        buf.extend_from_slice(&(self.titans.seen as u64).to_le_bytes());
        buf.extend_from_slice(&(self.fact_count as u64).to_le_bytes());
        for w in [
            &self.titans.w1,
            &self.titans.b1,
            &self.titans.w2,
            &self.titans.b2,
        ] {
            for x in w {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        // Momentum is part of the online optimizer state, not a disposable
        // cache: preserve it so restart does not silently change the update.
        for velocity in [
            &self.titans.s_w1,
            &self.titans.s_b1,
            &self.titans.s_w2,
            &self.titans.s_b2,
        ] {
            for x in velocity {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        for c in &self.hdc_counts {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        buf.extend_from_slice(&(self.keys.len() as u64).to_le_bytes());
        for k in &self.keys {
            put_str(&mut buf, k);
        }
        buf.extend_from_slice(&(self.values.len() as u64).to_le_bytes());
        for v in &self.values {
            put_str(&mut buf, v);
        }
        let crc = crc32(&buf);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 8 + 4 + 4 {
            return Err("memory file too short".into());
        }
        if &buf[..8] != FORMAT_MAGIC {
            return Err("bad memory magic".into());
        }
        let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        if version != LEGACY_FORMAT_VERSION && version != FORMAT_VERSION {
            return Err(format!("unsupported memory format version {version}"));
        }
        let (body, crc_bytes) = buf.split_at(buf.len() - 4);
        let stored_crc = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crc32(body) != stored_crc {
            return Err("memory checksum mismatch".into());
        }

        let mut r = Reader { buf: body, pos: 12 };
        let agent_id = r.string()?;
        let project_id = r.string()?;
        let d = r.u64()? as usize;
        let h = r.u64()? as usize;
        let hdc_dim = r.u64()? as usize;
        let write_passes = r.u64()? as usize;
        if d == 0
            || d > 4096
            || h == 0
            || h > 8192
            || hdc_dim == 0
            || hdc_dim > 1_000_000
            || write_passes > 100_000
        {
            return Err(format!("insane memory dims d={d} h={h} hdc_dim={hdc_dim}"));
        }
        let abstain_below = r.f32()?;
        let cfg = MemoryConfig {
            d,
            h,
            hdc_dim,
            write_passes,
            abstain_below,
        };
        let eta = r.f32()?;
        let theta = r.f32()?;
        let alpha = r.f32()?;
        let gate_frac = r.f32()?;
        let gate_floor = r.f32()?;
        let surprise_ema = r.f32()?;
        let writes = r.u64()? as usize;
        let seen = r.u64()? as usize;
        let fact_count = r.u64()? as usize;
        let mut mem = AgentMemory::new(&agent_id, &project_id, cfg);
        mem.titans.w1 = r.f32s(h * d)?;
        mem.titans.b1 = r.f32s(h)?;
        mem.titans.w2 = r.f32s(d * h)?;
        mem.titans.b2 = r.f32s(d)?;
        if version >= 2 {
            mem.titans.s_w1 = r.f32s(h * d)?;
            mem.titans.s_b1 = r.f32s(h)?;
            mem.titans.s_w2 = r.f32s(d * h)?;
            mem.titans.s_b2 = r.f32s(d)?;
        }
        mem.titans.eta = eta;
        mem.titans.theta = theta;
        mem.titans.alpha = alpha;
        mem.titans.gate_frac = gate_frac;
        mem.titans.gate_floor = gate_floor;
        mem.titans.surprise_ema = surprise_ema;
        mem.titans.writes = writes;
        mem.titans.seen = seen;
        mem.hdc_counts = r.i16s(hdc_dim)?;
        let n_keys = r.u64()? as usize;
        if n_keys > 1_000_000 {
            return Err("insane key count".into());
        }
        mem.keys = (0..n_keys).map(|_| r.string()).collect::<Result<_, _>>()?;
        let n_values = r.u64()? as usize;
        if n_values > 1_000_000 {
            return Err("insane value count".into());
        }
        mem.values = (0..n_values)
            .map(|_| r.string())
            .collect::<Result<_, _>>()?;
        mem.fact_count = fact_count;
        if r.pos != body.len() {
            return Err(format!(
                "trailing bytes in memory file ({} unread)",
                body.len() - r.pos
            ));
        }
        Ok(mem)
    }

    /// Atomically replace the saved memory file.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let bytes = self.to_bytes();
        crate::atomic_file::write_atomic(path, &bytes)?;
        Ok(bytes.len())
    }
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes(&buf)
    }
}

/// Directory of per-(agent, project) memory files.
pub struct MemoryStore {
    pub dir: std::path::PathBuf,
}
impl MemoryStore {
    pub fn new(dir: impl Into<std::path::PathBuf>) -> Self {
        MemoryStore { dir: dir.into() }
    }
    /// Filesystem-safe, collision-resistant filename (slug + hash suffix;
    /// path traversal in ids cannot escape the store directory).
    pub fn path_for(&self, agent_id: &str, project_id: &str) -> std::path::PathBuf {
        let slug = |s: &str| -> String {
            let mut out: String = s
                .chars()
                .map(|c| {
                    if c.is_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(32)
                .collect();
            if out.is_empty() {
                out.push_str("unnamed");
            }
            out
        };
        let hash = hash_str(agent_id) ^ hash_str(project_id).rotate_left(32);
        self.dir.join(format!(
            "{}--{}--{:016x}.keimmem",
            slug(agent_id),
            slug(project_id),
            hash
        ))
    }
    pub fn save(&self, mem: &AgentMemory) -> std::io::Result<usize> {
        std::fs::create_dir_all(&self.dir)?;
        mem.save(&self.path_for(&mem.agent_id, &mem.project_id))
    }
    /// Load if present; `Ok(None)` if no memory file exists yet.
    pub fn load(&self, agent_id: &str, project_id: &str) -> Result<Option<AgentMemory>, String> {
        let path = self.path_for(agent_id, project_id);
        if !path.exists() {
            return Ok(None);
        }
        Ok(Some(AgentMemory::load(&path)?))
    }
    pub fn load_or_new(
        &self,
        agent_id: &str,
        project_id: &str,
        cfg: MemoryConfig,
    ) -> Result<AgentMemory, String> {
        Ok(self
            .load(agent_id, project_id)?
            .unwrap_or_else(|| AgentMemory::new(agent_id, project_id, cfg)))
    }
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        if self.pos + n > self.buf.len() {
            return Err("truncated memory file".into());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        (0..n).map(|_| self.f32()).collect()
    }
    fn i16s(&mut self, n: usize) -> Result<Vec<i16>, String> {
        (0..n)
            .map(|_| Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap())))
            .collect()
    }
    fn string(&mut self) -> Result<String, String> {
        let len = u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize;
        if len > 1_000_000 {
            return Err("insane string length".into());
        }
        String::from_utf8(self.take(len)?.to_vec())
            .map_err(|_| "invalid utf-8 in memory file".to_string())
    }
}

/// CRC-32 (IEEE 802.3, reflected) — checksum, not a MAC.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_memory() -> AgentMemory {
        let mut mem = AgentMemory::new("orion", "keimkern", MemoryConfig::default());
        for (k, v) in [
            ("favorite color", "teal"),
            ("home city", "tacoma"),
            ("preferred editor", "vscode"),
            ("main model", "rwkv"),
            ("gpu", "rtx3070"),
            ("project name", "synthexis"),
        ] {
            mem.remember(k, v);
        }
        mem
    }

    #[test]
    fn tier1_titans_initialization_is_fixed_dense_not_seeded_per_identity() {
        let a = AgentMemory::new("agent-a", "project-a", MemoryConfig::default());
        let b = AgentMemory::new("agent-b", "project-b", MemoryConfig::default());
        assert_eq!(a.titans.w1, b.titans.w1);
        assert_eq!(a.titans.w2, b.titans.w2);
        assert!(a.titans.w1.iter().any(|x| *x != 0.0));
        assert!(a.titans.w2.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn recall_top1_on_stored_facts() {
        let mem = sample_memory();
        for (k, v) in [
            ("favorite color", "teal"),
            ("home city", "tacoma"),
            ("gpu", "rtx3070"),
            ("project name", "synthexis"),
        ] {
            let ranked = mem.recall_ranked(k);
            assert_eq!(
                ranked[0].value,
                v,
                "key {k:?} ranked {:?}",
                ranked
                    .iter()
                    .map(|h| (h.value.clone(), h.score))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn round_trip_bytes_exact_and_recall_preserved() {
        let mem = sample_memory();
        let bytes = mem.to_bytes();
        let back = AgentMemory::from_bytes(&bytes).expect("round trip");
        assert_eq!(
            back.to_bytes(),
            bytes,
            "re-serialized bytes must be identical"
        );
        assert_eq!(back.agent_id, "orion");
        assert_eq!(back.fact_count, mem.fact_count);
        assert_eq!(back.titans.w1, mem.titans.w1);
        assert_eq!(back.titans.s_w1, mem.titans.s_w1);
        assert_eq!(back.titans.s_b1, mem.titans.s_b1);
        assert_eq!(back.titans.s_w2, mem.titans.s_w2);
        assert_eq!(back.titans.s_b2, mem.titans.s_b2);
        assert_eq!(back.hdc_counts, mem.hdc_counts);
        assert_eq!(back.bundle(), mem.bundle());
        for k in &mem.keys {
            assert_eq!(
                back.recall_ranked(k)[0].value,
                mem.recall_ranked(k)[0].value
            );
        }
        // Byte accounting matches the actual file size.
        let (_, _, _, total) = mem.byte_breakdown();
        assert_eq!(total, bytes.len());
        assert!(
            mem.kilobytes() > 1.0 && mem.kilobytes() < 64.0,
            "{:.1} KiB",
            mem.kilobytes()
        );
    }

    #[test]
    fn legacy_v1_loads_with_cold_momentum_and_v2_preserves_update_trajectory() {
        let mut mem = sample_memory();
        let bytes_v2 = mem.to_bytes();

        // Build a valid v1 fixture from v2 by removing the four momentum
        // arrays and recalculating the checksum. The v1 layout stored the
        // weights immediately followed by the HDC counts.
        let mut legacy = bytes_v2.clone();
        let mut p = 12usize;
        for s in [&mem.agent_id, &mem.project_id] {
            p += 4 + s.len();
        }
        p += 4 * 8 + 4; // dimensions/write count and abstention threshold
        p += 6 * 4 + 3 * 8; // Titans controls and counters
        let weights_bytes = (mem.titans.w1.len()
            + mem.titans.b1.len()
            + mem.titans.w2.len()
            + mem.titans.b2.len())
            * 4;
        let momentum_bytes = (mem.titans.s_w1.len()
            + mem.titans.s_b1.len()
            + mem.titans.s_w2.len()
            + mem.titans.s_b2.len())
            * 4;
        let momentum_start = p + weights_bytes;
        legacy
            .drain(momentum_start..momentum_start + momentum_bytes)
            .for_each(drop);
        legacy[8..12].copy_from_slice(&LEGACY_FORMAT_VERSION.to_le_bytes());
        let crc_at = legacy.len() - 4;
        let crc = crc32(&legacy[..crc_at]);
        legacy[crc_at..].copy_from_slice(&crc.to_le_bytes());

        let old = AgentMemory::from_bytes(&legacy).expect("v1 remains readable");
        assert_eq!(old.titans.w1, mem.titans.w1);
        assert!(old.titans.s_w1.iter().all(|&x| x == 0.0));
        assert!(old.titans.s_b1.iter().all(|&x| x == 0.0));
        assert!(old.titans.s_w2.iter().all(|&x| x == 0.0));
        assert!(old.titans.s_b2.iter().all(|&x| x == 0.0));

        let mut restored = AgentMemory::from_bytes(&bytes_v2).expect("v2 restore");
        let k = text_embedding("trajectory probe", mem.cfg.d);
        let v = text_embedding("persist optimizer velocity", mem.cfg.d);
        mem.titans.present(&k, &v, false);
        restored.titans.present(&k, &v, false);
        assert_eq!(restored.titans.w1, mem.titans.w1);
        assert_eq!(restored.titans.s_w1, mem.titans.s_w1);
        assert_eq!(restored.titans.w2, mem.titans.w2);
        assert_eq!(restored.titans.s_w2, mem.titans.s_w2);
    }

    #[test]
    fn corruption_version_and_truncation_rejected() {
        let mem = sample_memory();
        let bytes = mem.to_bytes();
        // Flip a payload byte -> checksum mismatch.
        let mut bad = bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xff;
        assert!(AgentMemory::from_bytes(&bad)
            .err()
            .unwrap()
            .contains("checksum"));
        // Bad magic.
        let mut bad2 = bytes.clone();
        bad2[0] = b'X';
        assert!(AgentMemory::from_bytes(&bad2)
            .err()
            .unwrap()
            .contains("magic"));
        // Wrong version (fix CRC so version check is what fires... version
        // is checked before CRC, so no fix needed).
        let mut bad3 = bytes.clone();
        bad3[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(AgentMemory::from_bytes(&bad3)
            .err()
            .unwrap()
            .contains("version"));
        // Truncation.
        assert!(AgentMemory::from_bytes(&bytes[..bytes.len() - 10]).is_err());
        assert!(AgentMemory::from_bytes(&[]).is_err());
    }

    #[test]
    fn store_isolation_and_path_safety() {
        let dir = std::env::temp_dir().join(format!("keimmem-test-{}", std::process::id()));
        let store = MemoryStore::new(&dir);
        let mut a = AgentMemory::new("agent-a", "proj", MemoryConfig::default());
        a.remember("favorite color", "teal");
        let mut b = AgentMemory::new("agent-b", "proj", MemoryConfig::default());
        b.remember("favorite color", "crimson");
        store.save(&a).unwrap();
        store.save(&b).unwrap();
        let a2 = store.load("agent-a", "proj").unwrap().unwrap();
        let b2 = store.load("agent-b", "proj").unwrap().unwrap();
        assert_eq!(a2.recall_ranked("favorite color")[0].value, "teal");
        assert_eq!(b2.recall_ranked("favorite color")[0].value, "crimson");
        assert!(store.load("nobody", "proj").unwrap().is_none());
        // Traversal attempts stay inside the store dir.
        let p = store.path_for("../../etc", "../passwd");
        assert_eq!(p.parent().unwrap(), dir.as_path());
        assert!(!p.file_name().unwrap().to_string_lossy().contains('/'));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn surprise_gate_skips_redundant_fact() {
        let mut mem = AgentMemory::new("a", "p", MemoryConfig::default());
        let first = mem.remember("favorite color", "teal");
        assert!(first > 0);
        // Same fact again: Titans gate should write far less (ideally 0).
        let second = mem.remember("favorite color", "teal");
        assert!(second < first, "redundant writes {second} vs first {first}");
    }

    #[test]
    fn unknown_key_abstains_or_scores_low() {
        let mem = sample_memory();
        // A key never stored must not confidently recall: either abstain
        // or top score well below stored-key scores.
        let known = mem.recall_ranked("favorite color")[0].score;
        match mem.recall("quantum chromodynamics lattice spacing") {
            None => {}
            Some(hit) => assert!(hit.score < known, "unknown {} vs known {known}", hit.score),
        }
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }
}
