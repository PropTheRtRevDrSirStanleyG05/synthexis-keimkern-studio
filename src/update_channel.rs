//! Per-model opt-in library update channel.
//!
//! Design rules (fail-closed):
//! - Updates are OFF per model until the user opts that model in
//!   (`OptInRegistry` defaults to false for every model).
//! - A manifest entry is only actionable after `validate()`: known
//!   format tag, 64-hex SHA-256, non-zero size, non-empty license, and
//!   an `https://` URL or `file://` URL (plain `http://` is rejected).
//! - Downloads are resumable: bytes land in `<dest>.part`, resume
//!   appends from the existing `.part` length, and the file is only
//!   renamed into place after size + SHA-256 verification. A checksum
//!   mismatch quarantines the `.part` as `<dest>.bad`; it is never
//!   installed.
//! - Delta updates carry a `delta_from` hash: a delta is only planned
//!   when the installed artifact's SHA-256 equals it exactly, and
//!   application re-verifies base and target hashes.
//!
//! HTTPS uses TLS certificate verification and strict byte-range checks;
//! redirects to non-HTTPS URLs are stopped. The `file://` transport remains
//! available for deterministic local tests. Hashes alone are not a trust root;
//! networked updates require a separately verified signed catalog.
//!
//! The legacy manifest/download helpers remain usable by examples; the
//! app's networked Library updates tab is implemented in `update_ui` and
//! requires a signed catalog from `update_security` before showing assets.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const UPDATE_FORMAT: &str = "keimkern-update-v1";
const DELTA_MAGIC: &[u8; 8] = b"KEIMDLT1";
const DELTA_BLOCK: usize = 4096;

// ------------------------------------------------------------ SHA-256
// Self-contained SHA-256 (FIPS 180-4); no new dependency. Verified
// against published test vectors in the tests below.
const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }
    fn compress(state: &mut [u32; 8], block: &[u8]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
            state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
        );
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            Self::compress(&mut self.state, &data[..64]);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }
    pub fn finalize_hex(mut self) -> String {
        let bit_len = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0]);
        }
        // Append length without it counting toward `total` again:
        // feed the 8 length bytes through the buffer directly.
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);
        self.state.iter().map(|w| format!("{w:08x}")).collect()
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

/// Stream-hash a file (constant memory, safe for multi-GB seeds).
pub fn sha256_file(path: &Path) -> Result<(String, u64), String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read: {e}"))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((h.finalize_hex(), total))
}

pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Verify size (when known) and SHA-256 of a file on disk.
pub fn verify_file(
    path: &Path,
    expected_sha256: &str,
    expected_size: Option<u64>,
) -> Result<(), String> {
    let (sha, size) = sha256_file(path)?;
    if let Some(want) = expected_size {
        if size != want {
            return Err(format!(
                "size mismatch for {}: got {size}, want {want}",
                path.display()
            ));
        }
    }
    if sha != expected_sha256 {
        return Err(format!(
            "sha256 mismatch for {}: got {sha}, want {expected_sha256}",
            path.display()
        ));
    }
    Ok(())
}

// ------------------------------------------------------------ manifest
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DeltaFrom {
    pub version: String,
    /// SHA-256 of the installed artifact this delta applies to.
    pub sha256: String,
    pub delta_url: String,
    pub delta_sha256: String,
    pub delta_size_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct UpdateManifest {
    pub format: String,
    pub model: String,
    pub version: String,
    pub url: String,
    pub sha256: String,
    pub size_bytes: u64,
    /// License of the artifact; travels with it, shown before opt-in.
    pub license: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_from: Option<DeltaFrom>,
    #[serde(default)]
    pub notes: String,
}

fn url_allowed(url: &str) -> Result<(), String> {
    if let Some(rest) = url.strip_prefix("https://") {
        if rest.is_empty() {
            return Err("empty https url".into());
        }
        Ok(())
    } else if url.starts_with("file://") {
        Ok(())
    } else {
        Err(format!("url scheme not allowed (https/file only): {url}"))
    }
}

impl UpdateManifest {
    pub fn parse(json: &str) -> Result<Self, String> {
        let m: UpdateManifest =
            serde_json::from_str(json).map_err(|e| format!("parse update manifest: {e}"))?;
        m.validate()?;
        Ok(m)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.format != UPDATE_FORMAT {
            return Err(format!(
                "unknown format {:?}, want {UPDATE_FORMAT:?}",
                self.format
            ));
        }
        if self.model.trim().is_empty() || self.version.trim().is_empty() {
            return Err("model and version must be non-empty".into());
        }
        if !is_sha256_hex(&self.sha256) {
            return Err("sha256 must be 64 lowercase hex chars".into());
        }
        if self.size_bytes == 0 {
            return Err("size_bytes must be > 0".into());
        }
        if self.license.trim().is_empty() {
            return Err("license must be non-empty (it travels with the artifact)".into());
        }
        url_allowed(&self.url)?;
        if let Some(d) = &self.delta_from {
            if !is_sha256_hex(&d.sha256) || !is_sha256_hex(&d.delta_sha256) {
                return Err("delta hashes must be 64 lowercase hex chars".into());
            }
            if d.sha256 == self.sha256 {
                return Err("delta_from hash equals target hash (no-op delta)".into());
            }
            if d.delta_size_bytes == 0 || d.delta_size_bytes >= self.size_bytes {
                return Err("delta must be smaller than the full artifact".into());
            }
            url_allowed(&d.delta_url)?;
        }
        Ok(())
    }
}

/// Per-model opt-in. Absent = opted OUT. Nothing auto-updates.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OptInRegistry {
    pub opted_in: BTreeMap<String, bool>,
}
impl OptInRegistry {
    pub fn is_opted_in(&self, model: &str) -> bool {
        self.opted_in.get(model).copied().unwrap_or(false)
    }
    pub fn set(&mut self, model: &str, on: bool) {
        self.opted_in.insert(model.to_string(), on);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Installed {
    pub version: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum UpdatePlan {
    NotOptedIn,
    UpToDate,
    Full {
        url: String,
        size_bytes: u64,
        sha256: String,
    },
    Delta {
        delta_url: String,
        delta_size_bytes: u64,
        delta_sha256: String,
        from_version: String,
    },
}

/// Decide what (if anything) to fetch. Pure; performs no IO.
pub fn plan_update(
    manifest: &UpdateManifest,
    installed: Option<&Installed>,
    opt_in: &OptInRegistry,
) -> Result<UpdatePlan, String> {
    manifest.validate()?;
    if !opt_in.is_opted_in(&manifest.model) {
        return Ok(UpdatePlan::NotOptedIn);
    }
    if let Some(inst) = installed {
        if inst.sha256 == manifest.sha256 {
            return Ok(UpdatePlan::UpToDate);
        }
        if let Some(d) = &manifest.delta_from {
            if inst.sha256 == d.sha256 {
                return Ok(UpdatePlan::Delta {
                    delta_url: d.delta_url.clone(),
                    delta_size_bytes: d.delta_size_bytes,
                    delta_sha256: d.delta_sha256.clone(),
                    from_version: d.version.clone(),
                });
            }
        }
    }
    Ok(UpdatePlan::Full {
        url: manifest.url.clone(),
        size_bytes: manifest.size_bytes,
        sha256: manifest.sha256.clone(),
    })
}

// ------------------------------------------------------------ delta patch
// KEIMDLT1: magic, base_len u64 LE, target_len u64 LE, then ops:
//   0 = copy   { off u64, len u64 }            (from base)
//   1 = xor    { off u64, len u64, bytes }     (base[off..] XOR bytes)
//   2 = literal{ len u64, bytes }
// make_delta is a block matcher (4 KiB blocks): identical blocks
// anywhere in base become copies; a changed block at the same offset
// becomes an xor op (sparse when few bytes changed — but stored
// uncompressed, so it saves nothing until an entropy coder is added;
// it is kept because seed blocks that change slightly xor to mostly
// zeros and compress well downstream); anything else is literal.
pub fn make_delta(base: &[u8], target: &[u8]) -> Vec<u8> {
    use std::collections::HashMap;
    let mut index: HashMap<[u8; 32], usize> = HashMap::new();
    // Hash blocks by content via sha256 of the block (fixture scale;
    // a rolling hash is the production upgrade, noted in docs).
    let block_hash = |b: &[u8]| -> [u8; 32] {
        let hex = sha256_hex(b);
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    };
    let mut off = 0;
    while off < base.len() {
        let end = (off + DELTA_BLOCK).min(base.len());
        index.entry(block_hash(&base[off..end])).or_insert(off);
        off = end;
    }
    let mut out = Vec::new();
    out.extend_from_slice(DELTA_MAGIC);
    out.extend_from_slice(&(base.len() as u64).to_le_bytes());
    out.extend_from_slice(&(target.len() as u64).to_le_bytes());
    let mut pos = 0;
    while pos < target.len() {
        let end = (pos + DELTA_BLOCK).min(target.len());
        let chunk = &target[pos..end];
        if let Some(&src) = index.get(&block_hash(chunk)) {
            if base[src..src + chunk.len()] == *chunk {
                out.push(0);
                out.extend_from_slice(&(src as u64).to_le_bytes());
                out.extend_from_slice(&(chunk.len() as u64).to_le_bytes());
                pos = end;
                continue;
            }
        }
        if end <= base.len() && chunk.len() == DELTA_BLOCK {
            // Same-offset xor: only worth it if mostly unchanged.
            let same = chunk
                .iter()
                .zip(&base[pos..end])
                .filter(|(a, b)| a == b)
                .count();
            if same * 2 > chunk.len() {
                out.push(1);
                out.extend_from_slice(&(pos as u64).to_le_bytes());
                out.extend_from_slice(&(chunk.len() as u64).to_le_bytes());
                out.extend(chunk.iter().zip(&base[pos..end]).map(|(a, b)| a ^ b));
                pos = end;
                continue;
            }
        }
        out.push(2);
        out.extend_from_slice(&(chunk.len() as u64).to_le_bytes());
        out.extend_from_slice(chunk);
        pos = end;
    }
    out
}

fn read_u64(d: &[u8], cur: &mut usize) -> Result<u64, String> {
    let end = cur.checked_add(8).ok_or("truncated delta")?;
    if end > d.len() {
        return Err("truncated delta".into());
    }
    let v = u64::from_le_bytes(d[*cur..end].try_into().unwrap());
    *cur = end;
    Ok(v)
}

fn checked_output_len(out: &[u8], additional: usize, target_len: usize) -> Result<(), String> {
    let end = out
        .len()
        .checked_add(additional)
        .ok_or("delta output length overflow")?;
    if end > target_len {
        return Err("delta output exceeds target length".into());
    }
    Ok(())
}

pub fn apply_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>, String> {
    if delta.len() < 24 || &delta[..8] != DELTA_MAGIC {
        return Err("bad delta magic".into());
    }
    let mut cur = 8;
    let base_len = read_u64(delta, &mut cur)?;
    let target_len = usize::try_from(read_u64(delta, &mut cur)?)
        .map_err(|_| "delta target length does not fit this platform")?;
    if base_len != base.len() as u64 {
        return Err(format!(
            "delta base length {base_len} != installed {}",
            base.len()
        ));
    }
    let mut out = Vec::new();
    while cur < delta.len() {
        let tag = delta[cur];
        cur += 1;
        match tag {
            0 => {
                let off = usize::try_from(read_u64(delta, &mut cur)?)
                    .map_err(|_| "copy offset does not fit this platform")?;
                let len = usize::try_from(read_u64(delta, &mut cur)?)
                    .map_err(|_| "copy length does not fit this platform")?;
                let end = off.checked_add(len).ok_or("copy op out of base range")?;
                let slice = base.get(off..end).ok_or("copy op out of base range")?;
                checked_output_len(&out, len, target_len)?;
                out.try_reserve(len)
                    .map_err(|error| format!("could not reserve delta output: {error}"))?;
                out.extend_from_slice(slice);
            }
            1 => {
                let off = usize::try_from(read_u64(delta, &mut cur)?)
                    .map_err(|_| "xor offset does not fit this platform")?;
                let len = usize::try_from(read_u64(delta, &mut cur)?)
                    .map_err(|_| "xor length does not fit this platform")?;
                let payload_end = cur.checked_add(len).ok_or("truncated xor op")?;
                if payload_end > delta.len() {
                    return Err("truncated xor op".into());
                }
                let base_end = off.checked_add(len).ok_or("xor op out of base range")?;
                let slice = base.get(off..base_end).ok_or("xor op out of base range")?;
                checked_output_len(&out, len, target_len)?;
                out.try_reserve(len)
                    .map_err(|error| format!("could not reserve delta output: {error}"))?;
                out.extend(
                    slice
                        .iter()
                        .zip(&delta[cur..payload_end])
                        .map(|(a, b)| a ^ b),
                );
                cur = payload_end;
            }
            2 => {
                let len = usize::try_from(read_u64(delta, &mut cur)?)
                    .map_err(|_| "literal length does not fit this platform")?;
                let payload_end = cur.checked_add(len).ok_or("truncated literal op")?;
                if payload_end > delta.len() {
                    return Err("truncated literal op".into());
                }
                checked_output_len(&out, len, target_len)?;
                out.try_reserve(len)
                    .map_err(|error| format!("could not reserve delta output: {error}"))?;
                out.extend_from_slice(&delta[cur..payload_end]);
                cur = payload_end;
            }
            t => return Err(format!("unknown delta op tag {t}")),
        }
    }
    if out.len() != target_len {
        return Err(format!(
            "delta produced {} bytes, want {target_len}",
            out.len()
        ));
    }
    Ok(out)
}

/// Apply a delta file to the installed artifact, verifying the base
/// hash before and the target hash after. Writes via temp + rename;
/// on any failure the installed file is untouched.
pub fn apply_delta_file(
    installed_path: &Path,
    delta_path: &Path,
    manifest: &UpdateManifest,
) -> Result<(), String> {
    manifest.validate()?;
    let d = manifest
        .delta_from
        .as_ref()
        .ok_or("manifest has no delta_from")?;
    verify_file(installed_path, &d.sha256, None)
        .map_err(|e| format!("installed artifact is not the delta base: {e}"))?;
    verify_file(delta_path, &d.delta_sha256, Some(d.delta_size_bytes))?;
    let base = std::fs::read(installed_path).map_err(|e| e.to_string())?;
    let delta = std::fs::read(delta_path).map_err(|e| e.to_string())?;
    let target = apply_delta(&base, &delta)?;
    if target.len() as u64 != manifest.size_bytes || sha256_hex(&target) != manifest.sha256 {
        return Err("delta result fails target size/sha256 verification; not installed".into());
    }
    let tmp = installed_path.with_extension("keimtmp");
    std::fs::write(&tmp, &target).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, installed_path).map_err(|e| e.to_string())
}

// ------------------------------------------------------------ resumable download
/// Transport abstraction: random-access byte source. `file://` is
/// implemented; HTTPS range requests implement the same trait.
pub trait ByteSource {
    fn len(&self) -> Result<u64, String>;
    /// Read up to buf.len() bytes at offset; returns bytes read (0 = EOF).
    fn read_range(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String>;
}

pub struct FileSource {
    file: std::fs::File,
    len: u64,
}
impl FileSource {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file =
            std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        Ok(FileSource { file, len })
    }
}
impl ByteSource for FileSource {
    fn len(&self) -> Result<u64, String> {
        Ok(self.len)
    }
    fn read_range(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| e.to_string())?;
        self.file.read(buf).map_err(|e| e.to_string())
    }
}

/// HTTPS range source used by signed update catalogs. Each read is an
/// independent request, so a failed transfer can resume from the `.part` file.
pub struct HttpsRangeSource {
    client: reqwest::blocking::Client,
    url: reqwest::Url,
    len: u64,
}

impl HttpsRangeSource {
    pub fn open(url: &str) -> Result<Self, String> {
        let url =
            reqwest::Url::parse(url).map_err(|error| format!("invalid HTTPS URL: {error}"))?;
        if url.scheme() != "https"
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
        {
            return Err("update download URL must be HTTPS without embedded credentials".into());
        }
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(20))
            .timeout(std::time::Duration::from_secs(90))
            .redirect(reqwest::redirect::Policy::custom(|attempt| {
                if attempt.previous().len() >= 5 || attempt.url().scheme() != "https" {
                    attempt.stop()
                } else {
                    attempt.follow()
                }
            }))
            .build()
            .map_err(|error| format!("could not create HTTPS client: {error}"))?;
        let response = client
            .head(url.clone())
            .send()
            .map_err(|error| format!("HTTPS HEAD failed: {error}"))?;
        if response.url().scheme() != "https" {
            return Err("HTTPS request redirected to a non-HTTPS URL".into());
        }
        if !response.status().is_success() {
            return Err(format!("HTTPS HEAD returned {}", response.status()));
        }
        let len = response
            .content_length()
            .ok_or("HTTPS server did not provide a content length")?;
        if len == 0 {
            return Err("HTTPS asset is empty".into());
        }
        Ok(Self { client, url, len })
    }
}

impl ByteSource for HttpsRangeSource {
    fn len(&self) -> Result<u64, String> {
        Ok(self.len)
    }

    fn read_range(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
        if offset >= self.len || buf.is_empty() {
            return Ok(0);
        }
        let end = offset
            .saturating_add(buf.len() as u64)
            .saturating_sub(1)
            .min(self.len - 1);
        let response = self
            .client
            .get(self.url.clone())
            .header(reqwest::header::RANGE, format!("bytes={offset}-{end}"))
            .send()
            .map_err(|error| format!("HTTPS range request failed: {error}"))?;
        if response.url().scheme() != "https" {
            return Err("HTTPS range request redirected to a non-HTTPS URL".into());
        }
        if response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
            return Err(format!(
                "HTTPS server did not honor byte ranges: {}",
                response.status()
            ));
        }
        let content_range = response
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            .ok_or("HTTPS range response is missing Content-Range")?;
        let (actual_start, actual_end, total) = parse_content_range(content_range)?;
        if actual_start != offset || actual_end > end || total != self.len {
            return Err("HTTPS Content-Range does not match the requested artifact range".into());
        }
        let expected = usize::try_from(actual_end - actual_start + 1)
            .map_err(|_| "HTTPS range length does not fit this platform")?;
        let mut body = Vec::with_capacity(expected);
        response
            .take(expected as u64 + 1)
            .read_to_end(&mut body)
            .map_err(|error| format!("could not read HTTPS range body: {error}"))?;
        if body.len() != expected {
            return Err(format!(
                "HTTPS range body length {} does not match Content-Range length {expected}",
                body.len()
            ));
        }
        buf[..expected].copy_from_slice(&body);
        Ok(expected)
    }
}

fn parse_content_range(value: &str) -> Result<(u64, u64, u64), String> {
    let value = value
        .strip_prefix("bytes ")
        .ok_or("invalid HTTPS Content-Range unit")?;
    let (range, total) = value.split_once('/').ok_or("invalid HTTPS Content-Range")?;
    let (start, end) = range.split_once('-').ok_or("invalid HTTPS Content-Range")?;
    let start = start
        .parse()
        .map_err(|_| "invalid HTTPS Content-Range start")?;
    let end = end.parse().map_err(|_| "invalid HTTPS Content-Range end")?;
    let total = total
        .parse()
        .map_err(|_| "invalid HTTPS Content-Range total")?;
    if end < start || total == 0 || end >= total {
        return Err("invalid HTTPS Content-Range bounds".into());
    }
    Ok((start, end, total))
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(high), Some(low)) = (hex_value(bytes[i + 1]), hex_value(bytes[i + 2])) {
                out.push((high << 4) | low);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Open a manifest URL using the HTTPS range transport or local-file fixture.
pub fn open_source(url: &str) -> Result<Box<dyn ByteSource>, String> {
    url_allowed(url)?;
    if let Some(rest) = url.strip_prefix("file://") {
        let path = percent_decode(rest.strip_prefix("localhost").unwrap_or(rest));
        return Ok(Box::new(FileSource::open(Path::new(&path))?));
    }
    if url.starts_with("https://") {
        return Ok(Box::new(HttpsRangeSource::open(url)?));
    }
    Err(format!("no supported transport for {url}"))
}

#[derive(Clone, Debug, PartialEq)]
pub struct DownloadProgress {
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    /// Bytes already present in .part when this call started.
    pub resumed_from: u64,
    pub complete: bool,
}

/// Download (or resume) into `dest`. `max_chunks` bounds this call
/// (interruption simulation / UI pacing); None = to completion.
/// On completion verifies size+sha256, then renames .part -> dest.
/// Mismatch quarantines .part -> .bad and errors; dest untouched.
pub fn download_resumable(
    source: &mut dyn ByteSource,
    dest: &Path,
    expected_size: u64,
    expected_sha256: &str,
    chunk_bytes: usize,
    max_chunks: Option<usize>,
) -> Result<DownloadProgress, String> {
    if !is_sha256_hex(expected_sha256) {
        return Err("expected sha256 malformed".into());
    }
    let src_len = source.len()?;
    if src_len != expected_size {
        return Err(format!(
            "source length {src_len} != manifest size {expected_size}"
        ));
    }
    let part: PathBuf = dest.with_extension("part");
    let resumed_from = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if resumed_from > expected_size {
        return Err(format!(
            ".part is {resumed_from} bytes, larger than manifest size {expected_size}; refusing"
        ));
    }
    let mut downloaded = resumed_from;
    let mut chunks = 0usize;
    {
        let mut out = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part)
            .map_err(|e| format!("open {}: {e}", part.display()))?;
        let mut buf = vec![0u8; chunk_bytes.max(1)];
        while downloaded < expected_size {
            if let Some(m) = max_chunks {
                if chunks >= m {
                    break;
                }
            }
            let want = ((expected_size - downloaded) as usize).min(buf.len());
            let n = source.read_range(downloaded, &mut buf[..want])?;
            if n == 0 {
                return Err(format!("source EOF at {downloaded}/{expected_size}"));
            }
            out.write_all(&buf[..n]).map_err(|e| e.to_string())?;
            downloaded += n as u64;
            chunks += 1;
        }
        out.flush().map_err(|e| e.to_string())?;
    }
    if downloaded < expected_size {
        return Ok(DownloadProgress {
            total_bytes: expected_size,
            downloaded_bytes: downloaded,
            resumed_from,
            complete: false,
        });
    }
    if let Err(e) = verify_file(&part, expected_sha256, Some(expected_size)) {
        let bad = dest.with_extension("bad");
        let _ = std::fs::rename(&part, &bad);
        return Err(format!("{e}; quarantined as {}", bad.display()));
    }
    std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
    Ok(DownloadProgress {
        total_bytes: expected_size,
        downloaded_bytes: downloaded,
        resumed_from,
        complete: true,
    })
}

// ------------------------------------------------------------ GUI panel
#[derive(Default)]
pub struct UpdatePanelState {
    pub manifest_json: String,
    pub installed_version: String,
    pub installed_sha256: String,
    pub opt_in: OptInRegistry,
    pub status: String,
}

/// Standalone egui panel: paste a manifest, toggle per-model opt-in,
/// see the plan. Performs no network IO.
pub fn update_panel(ui: &mut eframe::egui::Ui, state: &mut UpdatePanelState) {
    ui.heading("Library updates (per-model opt-in)");
    ui.small("Nothing downloads unless the model is opted in. Manifests are checksum-verified; deltas only apply to the exact delta-from hash.");
    ui.label("Update manifest JSON:");
    ui.add(
        eframe::egui::TextEdit::multiline(&mut state.manifest_json)
            .desired_rows(6)
            .code_editor(),
    );
    ui.horizontal(|ui| {
        ui.label("Installed version:");
        ui.text_edit_singleline(&mut state.installed_version);
        ui.label("Installed SHA-256:");
        ui.text_edit_singleline(&mut state.installed_sha256);
    });
    if ui.button("Validate + plan").clicked() {
        state.status = match UpdateManifest::parse(&state.manifest_json) {
            Ok(m) => {
                let installed = if is_sha256_hex(state.installed_sha256.trim()) {
                    Some(Installed {
                        version: state.installed_version.clone(),
                        sha256: state.installed_sha256.trim().to_string(),
                        size_bytes: 0,
                    })
                } else {
                    None
                };
                match plan_update(&m, installed.as_ref(), &state.opt_in) {
                    Ok(plan) => format!(
                        "{} {} · license {} · {:.1} MB · plan: {plan:?}",
                        m.model,
                        m.version,
                        m.license,
                        m.size_bytes as f64 / 1e6
                    ),
                    Err(e) => format!("plan error: {e}"),
                }
            }
            Err(e) => format!("invalid manifest: {e}"),
        };
    }
    if let Ok(m) = UpdateManifest::parse(&state.manifest_json) {
        let mut on = state.opt_in.is_opted_in(&m.model);
        if ui
            .checkbox(&mut on, format!("Opt {} in to updates", m.model))
            .changed()
        {
            state.opt_in.set(&m.model, on);
        }
    }
    if !state.status.is_empty() {
        ui.small(&state.status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("keim-update-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn manifest_for(data: &[u8], url: &str) -> UpdateManifest {
        UpdateManifest {
            format: UPDATE_FORMAT.into(),
            model: "Fixture-1B".into(),
            version: "2".into(),
            url: url.into(),
            sha256: sha256_hex(data),
            size_bytes: data.len() as u64,
            license: "Apache-2.0".into(),
            delta_from: None,
            notes: String::new(),
        }
    }

    #[test]
    fn sha256_published_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Streaming in odd-sized pieces == one shot (1M 'a' vector).
        let mut h = Sha256::new();
        let mut left = 1_000_000usize;
        while left > 0 {
            let n = left.min(7777);
            h.update(&vec![b'a'; n]);
            left -= n;
        }
        assert_eq!(
            h.finalize_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn manifest_validation_fails_closed() {
        let data = b"seed-bytes";
        let mut m = manifest_for(data, "https://example.invalid/m.keimseed");
        assert!(m.validate().is_ok());
        m.url = "http://example.invalid/m".into();
        assert!(m.validate().is_err(), "plain http rejected");
        m.url = "http://localhost:8765/fixture".into();
        assert!(m.validate().is_err(), "unsupported loopback HTTP rejected");
        m.url = "https://example.invalid/m".into();
        m.license = " ".into();
        assert!(m.validate().is_err(), "empty license rejected");
        m.license = "MIT".into();
        m.sha256 = "XYZ".into();
        assert!(m.validate().is_err());
        m.sha256 = sha256_hex(data).to_uppercase();
        assert!(m.validate().is_err(), "uppercase hash rejected");
    }

    #[test]
    fn malformed_deltas_return_errors_without_trusting_declared_lengths() {
        let base = b"base";
        let mut delta = DELTA_MAGIC.to_vec();
        delta.extend_from_slice(&(base.len() as u64).to_le_bytes());
        delta.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(apply_delta(base, &delta).is_err());

        let mut delta = DELTA_MAGIC.to_vec();
        delta.extend_from_slice(&(base.len() as u64).to_le_bytes());
        delta.extend_from_slice(&1_u64.to_le_bytes());
        delta.push(0);
        delta.extend_from_slice(&u64::MAX.to_le_bytes());
        delta.extend_from_slice(&1_u64.to_le_bytes());
        assert!(apply_delta(base, &delta).is_err());

        let mut delta = DELTA_MAGIC.to_vec();
        delta.extend_from_slice(&(base.len() as u64).to_le_bytes());
        delta.extend_from_slice(&1_u64.to_le_bytes());
        delta.push(1);
        delta.extend_from_slice(&0_u64.to_le_bytes());
        delta.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(apply_delta(base, &delta).is_err());
    }

    #[test]
    fn percent_decode_handles_non_ascii_after_percent() {
        assert_eq!(percent_decode("%€"), "%€");
    }

    #[test]
    fn opt_in_defaults_off_and_delta_needs_exact_base() {
        let base = vec![7u8; 9000];
        let mut target = base.clone();
        target[5000] ^= 0xff;
        let delta = make_delta(&base, &target);
        let mut m = manifest_for(&target, "file:///tmp/t");
        m.delta_from = Some(DeltaFrom {
            version: "1".into(),
            sha256: sha256_hex(&base),
            delta_url: "file:///tmp/d".into(),
            delta_sha256: sha256_hex(&delta),
            delta_size_bytes: delta.len() as u64,
        });
        let inst = Installed {
            version: "1".into(),
            sha256: sha256_hex(&base),
            size_bytes: 9000,
        };
        let mut reg = OptInRegistry::default();
        assert_eq!(
            plan_update(&m, Some(&inst), &reg).unwrap(),
            UpdatePlan::NotOptedIn
        );
        reg.set("Fixture-1B", true);
        assert!(matches!(
            plan_update(&m, Some(&inst), &reg).unwrap(),
            UpdatePlan::Delta { .. }
        ));
        let wrong = Installed {
            sha256: sha256_hex(b"other"),
            ..inst.clone()
        };
        assert!(matches!(
            plan_update(&m, Some(&wrong), &reg).unwrap(),
            UpdatePlan::Full { .. }
        ));
        let current = Installed {
            sha256: m.sha256.clone(),
            ..inst
        };
        assert_eq!(
            plan_update(&m, Some(&current), &reg).unwrap(),
            UpdatePlan::UpToDate
        );
    }

    #[test]
    fn delta_roundtrip_and_shrinks() {
        let base: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let mut target = base.clone();
        for i in (0..target.len()).step_by(50_000) {
            target[i] ^= 0x5a;
        }
        target.extend_from_slice(b"tail");
        let delta = make_delta(&base, &target);
        assert!(
            delta.len() < target.len() / 4,
            "delta {} vs target {}",
            delta.len(),
            target.len()
        );
        assert_eq!(apply_delta(&base, &delta).unwrap(), target);
        assert!(
            apply_delta(&base[..100], &delta).is_err(),
            "wrong base length rejected"
        );
        let mut corrupt = delta.clone();
        corrupt[30] ^= 0xff;
        assert!(
            apply_delta(&base, &corrupt).is_err()
                || apply_delta(&base, &corrupt).unwrap() != target
        );
    }

    #[test]
    fn delta_file_verifies_base_and_target() {
        let dir = tmpdir("deltafile");
        let base = vec![3u8; 50_000];
        let mut target = base.clone();
        target[12345] = 9;
        let delta = make_delta(&base, &target);
        let inst_path = dir.join("m.keimseed");
        let delta_path = dir.join("m.delta");
        std::fs::write(&inst_path, &base).unwrap();
        std::fs::write(&delta_path, &delta).unwrap();
        let mut m = manifest_for(&target, "file:///tmp/t");
        m.delta_from = Some(DeltaFrom {
            version: "1".into(),
            sha256: sha256_hex(&base),
            delta_url: "file:///tmp/d".into(),
            delta_sha256: sha256_hex(&delta),
            delta_size_bytes: delta.len() as u64,
        });
        apply_delta_file(&inst_path, &delta_path, &m).unwrap();
        assert_eq!(std::fs::read(&inst_path).unwrap(), target);
        // Second application: installed no longer matches delta base.
        assert!(apply_delta_file(&inst_path, &delta_path, &m).is_err());
        assert_eq!(
            std::fs::read(&inst_path).unwrap(),
            target,
            "untouched on failure"
        );
    }

    #[test]
    fn resumable_file_download_interrupt_then_resume() {
        let dir = tmpdir("resume");
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 31 % 256) as u8).collect();
        let src_path = dir.join("src.bin");
        std::fs::write(&src_path, &data).unwrap();
        let dest = dir.join("m.keimseed");
        let url = format!("file://{}", src_path.display());
        let mut src = open_source(&url).unwrap();
        let p1 = download_resumable(
            &mut *src,
            &dest,
            data.len() as u64,
            &sha256_hex(&data),
            8192,
            Some(3),
        )
        .unwrap();
        assert!(!p1.complete && p1.downloaded_bytes == 3 * 8192 && p1.resumed_from == 0);
        assert!(!dest.exists(), "not installed before verification");
        let p2 = download_resumable(
            &mut *src,
            &dest,
            data.len() as u64,
            &sha256_hex(&data),
            8192,
            None,
        )
        .unwrap();
        assert!(p2.complete && p2.resumed_from == 3 * 8192);
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn checksum_mismatch_quarantines_never_installs() {
        let dir = tmpdir("badsha");
        let data = vec![1u8; 10_000];
        let src_path = dir.join("src.bin");
        std::fs::write(&src_path, &data).unwrap();
        let dest = dir.join("m.keimseed");
        let mut src = open_source(&format!("file://{}", src_path.display())).unwrap();
        let err = download_resumable(
            &mut *src,
            &dest,
            data.len() as u64,
            &sha256_hex(b"different"),
            4096,
            None,
        )
        .unwrap_err();
        assert!(err.contains("quarantined"), "{err}");
        assert!(!dest.exists());
        assert!(dest.with_extension("bad").exists());
    }

    #[test]
    fn content_range_validation_is_strict() {
        assert_eq!(
            parse_content_range("bytes 10-19/100").unwrap(),
            (10, 19, 100)
        );
        for bad in [
            "10-19/100",
            "bytes 20-19/100",
            "bytes 1-100/100",
            "bytes 1-2/*",
            "bytes 1-2/0",
        ] {
            assert!(parse_content_range(bad).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn https_url_rejects_embedded_credentials() {
        assert!(HttpsRangeSource::open("https://user:pass@example.com/a").is_err());
        assert!(HttpsRangeSource::open("http://example.com/a").is_err());
    }
}
