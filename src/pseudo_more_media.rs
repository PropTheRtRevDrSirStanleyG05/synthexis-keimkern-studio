//! Pseudo-AI media/data/physics tiers (standalone, no crate deps).
//!
//! Stanley (2026-12-12): add every feasible deterministic mechanism that
//! can answer *before* generated AI, keeping reliance on Orion-Synthexis
//! low. Companion to `pseudo_ai.rs`; same contract — a mechanism answers
//! only when it can do so exactly (confidence 1.0, except template match
//! whose confidence is its correlation score), otherwise it declines
//! (fail-upward) and the cascade escalates. Mechanisms:
//!   classical CV: Sobel edge-magnitude stats, normalized-cross-
//!     correlation template matching over grayscale matrix payloads
//!   audio fingerprint: Goertzel/DFT spectral peaks -> 64-bit hash,
//!     dominant bin, Hamming match score (magnitude spectrum, so a
//!     circular time shift hashes identically)
//!   data cleaning: CSV trim / dedupe / type inference / missing-value
//!     fill (numeric median, otherwise mode), with an action report
//!   chart generation: ASCII bar chart, ASCII line/sparkline, SVG bars
//!   physics simulation: projectile (closed form + numeric-integration
//!     check), pendulum, free fall, circular Earth orbit
//! All inputs are bounded (matrix/sample/row/chart caps below) and every
//! algorithm is deterministic. Resident bytes are reported honestly;
//! there are no tables, only code.

#[derive(Clone, Debug)]
pub struct MoreAnswer {
    pub text: String,
    pub confidence: f32,
    pub mechanism: &'static str,
}

pub const MECHANISMS: &[&str] = &[
    "classical-cv",
    "audio-fingerprint",
    "data-cleaning",
    "chart-gen",
    "physics-sim",
];

/// No resident tables: code-size estimate in the style of pseudo_ai.rs,
/// plus the mechanism name strings.
pub fn resident_bytes() -> usize {
    4096 + MECHANISMS.iter().map(|m| m.len() + 16).sum::<usize>()
}

fn ans(text: String, confidence: f32, mechanism: &'static str) -> Option<MoreAnswer> {
    Some(MoreAnswer {
        text,
        confidence,
        mechanism,
    })
}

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

/// Case-insensitive prefix match; returns the payload from the original.
fn strip_prefix<'a>(q: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    let lower = q.to_lowercase();
    for p in prefixes {
        if lower.starts_with(p) {
            return Some(q[p.len()..].trim());
        }
    }
    None
}

fn parse_nums(s: &str, cap: usize) -> Option<Vec<f64>> {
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
        if out.len() > cap {
            return None;
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// key=value pairs, e.g. "v=20 angle=45". Keys lowercased.
fn parse_kv(s: &str) -> Option<Vec<(String, f64)>> {
    let mut out = Vec::new();
    for tok in s.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.is_empty() {
            continue;
        }
        let (k, v) = tok.split_once('=')?;
        let v: f64 = v.parse().ok()?;
        if !v.is_finite() {
            return None;
        }
        out.push((k.trim().to_lowercase(), v));
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}
fn kv_get(kv: &[(String, f64)], keys: &[&str]) -> Option<f64> {
    kv.iter()
        .find(|(k, _)| keys.contains(&k.as_str()))
        .map(|(_, v)| *v)
}

// ================= 1. classical CV =================
const MAX_MATRIX_DIM: usize = 64;

/// Grayscale matrix payload: rows separated by ';', values by space/comma.
/// e.g. "0 0 0; 0 255 0; 0 0 0". Ragged/oversized/non-numeric declines.
pub fn parse_matrix(s: &str) -> Option<Vec<Vec<f64>>> {
    let mut rows = Vec::new();
    for row in s.split(';') {
        if row.trim().is_empty() {
            continue;
        }
        rows.push(parse_nums(row, MAX_MATRIX_DIM)?);
        if rows.len() > MAX_MATRIX_DIM {
            return None;
        }
    }
    if rows.is_empty() {
        return None;
    }
    let w = rows[0].len();
    if w == 0 || rows.iter().any(|r| r.len() != w) {
        return None;
    }
    Some(rows)
}

/// Sobel gradient magnitude at every pixel (zero on the 1px border,
/// where the 3x3 kernel does not fit).
pub fn sobel_magnitudes(img: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let h = img.len();
    let w = if h == 0 { 0 } else { img[0].len() };
    let mut out = vec![vec![0.0; w]; h];
    if h < 3 || w < 3 {
        return out;
    }
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let gx = (img[y - 1][x + 1] + 2.0 * img[y][x + 1] + img[y + 1][x + 1])
                - (img[y - 1][x - 1] + 2.0 * img[y][x - 1] + img[y + 1][x - 1]);
            let gy = (img[y + 1][x - 1] + 2.0 * img[y + 1][x] + img[y + 1][x + 1])
                - (img[y - 1][x - 1] + 2.0 * img[y - 1][x] + img[y - 1][x + 1]);
            out[y][x] = (gx * gx + gy * gy).sqrt();
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct EdgeStats {
    pub max: f64,
    pub mean: f64,
    pub strong_count: usize,
    pub threshold: f64,
    pub interior: usize,
}

/// Strong edge = interior magnitude above half the maximum magnitude.
pub fn edge_stats(img: &[Vec<f64>]) -> EdgeStats {
    let mags = sobel_magnitudes(img);
    let h = mags.len();
    let w = if h == 0 { 0 } else { mags[0].len() };
    let (mut max, mut sum, mut interior) = (0.0f64, 0.0f64, 0usize);
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            max = max.max(mags[y][x]);
            sum += mags[y][x];
            interior += 1;
        }
    }
    let threshold = max * 0.5;
    let mut strong_count = 0;
    if max > 0.0 {
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                if mags[y][x] > threshold {
                    strong_count += 1;
                }
            }
        }
    }
    EdgeStats {
        max,
        mean: if interior > 0 {
            sum / interior as f64
        } else {
            0.0
        },
        strong_count,
        threshold,
        interior,
    }
}

/// Normalized cross-correlation (zero-mean) template match.
/// Returns (row, col, score in [-1, 1]) of the best location; ties go
/// to the first location in row-major order. A constant template or
/// constant patch scores 1 only on an exact-equal patch, else 0.
pub fn template_match(img: &[Vec<f64>], tpl: &[Vec<f64>]) -> Option<(usize, usize, f64)> {
    let (ih, iw) = (img.len(), img.first().map_or(0, |r| r.len()));
    let (th, tw) = (tpl.len(), tpl.first().map_or(0, |r| r.len()));
    if th == 0 || tw == 0 || th > ih || tw > iw {
        return None;
    }
    if img.iter().any(|r| r.len() != iw) || tpl.iter().any(|r| r.len() != tw) {
        return None;
    }
    let n = (th * tw) as f64;
    let t_mean = tpl.iter().flatten().sum::<f64>() / n;
    let t_dev: Vec<Vec<f64>> = tpl
        .iter()
        .map(|r| r.iter().map(|v| v - t_mean).collect())
        .collect();
    let t_norm = t_dev.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    let mut best: Option<(usize, usize, f64)> = None;
    for y in 0..=ih - th {
        for x in 0..=iw - tw {
            let p_mean = (0..th)
                .map(|dy| img[y + dy][x..x + tw].iter().sum::<f64>())
                .sum::<f64>()
                / n;
            let (mut dot, mut p_sq) = (0.0, 0.0);
            for dy in 0..th {
                for dx in 0..tw {
                    let d = img[y + dy][x + dx] - p_mean;
                    dot += d * t_dev[dy][dx];
                    p_sq += d * d;
                }
            }
            let p_norm = p_sq.sqrt();
            let score = if t_norm == 0.0 || p_norm == 0.0 {
                let exact = (0..th).all(|dy| (0..tw).all(|dx| img[y + dy][x + dx] == tpl[dy][dx]));
                if exact {
                    1.0
                } else {
                    0.0
                }
            } else {
                (dot / (p_norm * t_norm)).clamp(-1.0, 1.0)
            };
            if best.map_or(true, |(_, _, b)| score > b) {
                best = Some((y, x, score));
            }
        }
    }
    best
}

fn cv_answer(q: &str) -> Option<MoreAnswer> {
    if let Some(payload) = strip_prefix(q, &["edges:", "sobel:", "edge detect:"]) {
        let img = parse_matrix(payload)?;
        if img.len() < 3 || img[0].len() < 3 {
            return None;
        }
        let st = edge_stats(&img);
        return ans(
            format!(
                "Sobel edges on {}x{} image: max magnitude {}, mean magnitude {} \
                 over {} interior pixels, {} strong edge(s) above threshold {} \
                 (half of max)",
                img.len(),
                img[0].len(),
                fmt_num(st.max),
                fmt_num(st.mean),
                st.interior,
                st.strong_count,
                fmt_num(st.threshold)
            ),
            1.0,
            "classical-cv",
        );
    }
    if let Some(payload) = strip_prefix(q, &["template match:", "template-match:"]) {
        // "img <matrix> tpl <matrix>"
        let lower = payload.to_lowercase();
        let tpl_at = lower.find(" tpl ")?;
        let img_part = payload[..tpl_at].trim();
        let img_part = strip_prefix(img_part, &["img ", "image "]).unwrap_or(img_part);
        let img = parse_matrix(img_part)?;
        let tpl = parse_matrix(payload[tpl_at + 5..].trim())?;
        let (row, col, score) = template_match(&img, &tpl)?;
        return ans(
            format!(
                "template match: best location row {}, col {} (0-based top-left), \
                 normalized cross-correlation score {}",
                row,
                col,
                fmt_num(score)
            ),
            score.clamp(0.0, 1.0) as f32,
            "classical-cv",
        );
    }
    None
}

// ================= 2. audio fingerprint =================
const MAX_SAMPLES: usize = 4096;
const MAX_BINS: usize = 128;

/// DFT magnitude spectrum (bins 0..=min(N/2, MAX_BINS)) via Goertzel's
/// algorithm per bin: O(N * bins), no FFT tables needed.
pub fn spectral_magnitudes(samples: &[f64]) -> Vec<f64> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }
    let bins = (n / 2).min(MAX_BINS);
    let mean = samples.iter().sum::<f64>() / n as f64;
    let mut out = Vec::with_capacity(bins + 1);
    for k in 0..=bins {
        let w = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for &x in samples {
            let s = (x - mean) + coeff * s1 - s2;
            s2 = s1;
            s1 = s;
        }
        let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        out.push(power.max(0.0).sqrt());
    }
    out
}

/// Strongest non-DC bin, if any bin has energy.
pub fn dominant_bin(samples: &[f64]) -> Option<usize> {
    let mags = spectral_magnitudes(samples);
    mags.iter()
        .enumerate()
        .skip(1)
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .filter(|(_, m)| **m > 0.0)
        .map(|(k, _)| k)
}

/// Top `count` non-DC spectral peaks as (bin, magnitude), strongest first.
pub fn spectral_peaks(samples: &[f64], count: usize) -> Vec<(usize, f64)> {
    let mags = spectral_magnitudes(samples);
    let mut peaks: Vec<(usize, f64)> = mags
        .into_iter()
        .enumerate()
        .skip(1)
        .filter(|(_, m)| *m > 0.0)
        .collect();
    peaks.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    peaks.truncate(count);
    peaks
}

/// 64-bit spectral-peak fingerprint: the non-DC spectrum is split into
/// 16 bands and each band contributes 4 bits — the position of its peak
/// within the band, scaled to 0..15. Magnitude-only, so identical audio
/// and circular time shifts hash exactly alike; a different spectrum
/// moves band peaks and changes the hash.
pub fn fingerprint(samples: &[f64]) -> u64 {
    let mags = spectral_magnitudes(samples);
    if mags.len() < 2 {
        return 0;
    }
    let spectrum = &mags[1..]; // drop DC
                               // Bands below 1% of the strongest bin are silence: their "peak" is
                               // floating-point noise and would break shift invariance, so they
                               // contribute a fixed 0 nibble.
    let global_max = spectrum.iter().cloned().fold(0.0f64, f64::max);
    let mut hash: u64 = 0;
    for band in 0..16 {
        let lo = band * spectrum.len() / 16;
        let hi = ((band + 1) * spectrum.len() / 16)
            .max(lo + 1)
            .min(spectrum.len());
        let (mut peak_at, mut peak) = (lo, f64::MIN);
        for (i, &m) in spectrum.iter().enumerate().take(hi).skip(lo) {
            if m > peak {
                peak = m;
                peak_at = i;
            }
        }
        let width = (hi - lo).max(1);
        let nibble = if peak > 0.01 * global_max {
            ((peak_at - lo) * 16 / width).min(15) as u64
        } else {
            0
        };
        hash |= nibble << (band * 4);
    }
    hash
}

/// Match score in [0, 1]: 1 - (Hamming distance of fingerprints / 64).
pub fn fingerprint_match_score(a: &[f64], b: &[f64]) -> f64 {
    let dist = (fingerprint(a) ^ fingerprint(b)).count_ones() as f64;
    1.0 - dist / 64.0
}

fn fingerprint_answer(q: &str) -> Option<MoreAnswer> {
    if let Some(payload) = strip_prefix(q, &["fingerprint match:", "audio match:"]) {
        let (a, b) = payload.split_once('|')?;
        let a = parse_nums(a, MAX_SAMPLES)?;
        let b = parse_nums(b, MAX_SAMPLES)?;
        if a.len() < 4 || b.len() < 4 {
            return None;
        }
        let score = fingerprint_match_score(&a, &b);
        return ans(
            format!(
                "fingerprint match: score {} (hashes {:016x} vs {:016x})",
                fmt_num(score),
                fingerprint(&a),
                fingerprint(&b)
            ),
            1.0,
            "audio-fingerprint",
        );
    }
    let payload = strip_prefix(q, &["fingerprint:", "audio fingerprint:"])?;
    let samples = parse_nums(payload, MAX_SAMPLES)?;
    if samples.len() < 4 {
        return None;
    }
    let dom = dominant_bin(&samples)?;
    let peaks = spectral_peaks(&samples, 3);
    let peak_str = peaks
        .iter()
        .map(|(k, m)| format!("bin {} ({})", k, fmt_num(*m)))
        .collect::<Vec<_>>()
        .join(", ");
    ans(
        format!(
            "fingerprint: {:016x}, dominant frequency bin {} of {} samples, \
             top spectral peaks: {}",
            fingerprint(&samples),
            dom,
            samples.len(),
            peak_str
        ),
        1.0,
        "audio-fingerprint",
    )
}

// ================= 3. data cleaning =================
const MAX_CSV_ROWS: usize = 1000;
const MAX_CSV_COLS: usize = 32;

#[derive(Clone, Debug)]
pub struct CleanedCsv {
    pub csv: String,
    pub actions: Vec<String>,
    pub column_types: Vec<String>,
}

/// One CSV line -> cells; double-quoted cells may contain commas and
/// escaped quotes (""). Unquoted cells are returned raw (trim is a
/// separate, counted cleaning step).
fn split_csv_line(line: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => cells.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    cells.push(cur);
    cells
}

fn csv_escape(cell: &str) -> String {
    if cell.contains(',') || cell.contains('"') || cell.contains('\n') {
        format!("\"{}\"", cell.replace('"', "\"\""))
    } else {
        cell.to_string()
    }
}

fn infer_type(values: &[&str]) -> &'static str {
    if values.is_empty() {
        return "unknown";
    }
    if values.iter().all(|v| v.parse::<i64>().is_ok()) {
        return "integer";
    }
    if values
        .iter()
        .all(|v| v.parse::<f64>().map_or(false, |x| x.is_finite()))
    {
        return "float";
    }
    if values
        .iter()
        .all(|v| matches!(v.to_lowercase().as_str(), "true" | "false"))
    {
        return "boolean";
    }
    "string"
}

/// Clean CSV text (real newlines; the query form also accepts literal
/// `\n`). Steps: drop blank lines, trim cells, pad/truncate rows to the
/// header width, dedupe identical rows (first kept), infer a type per
/// column, fill missing cells with the numeric median or the mode.
/// Every step that changed something is reported in `actions`.
pub fn clean_csv(input: &str) -> Option<CleanedCsv> {
    let text = input.replace("\\n", "\n");
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = split_csv_line(lines.next()?)
        .iter()
        .map(|c| c.trim().to_string())
        .collect();
    if header.is_empty() || header.len() > MAX_CSV_COLS || header.iter().any(|h| h.is_empty()) {
        return None;
    }
    let cols = header.len();
    let mut actions = Vec::new();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let (mut trimmed, mut resized) = (0usize, 0usize);
    for line in lines {
        if rows.len() >= MAX_CSV_ROWS {
            return None;
        }
        let raw = split_csv_line(line);
        let mut row: Vec<String> = raw
            .iter()
            .map(|c| {
                let t = c.trim();
                if t != c.as_str() {
                    trimmed += 1;
                }
                t.to_string()
            })
            .collect();
        if row.len() != cols {
            resized += 1;
            row.resize(cols, String::new());
        }
        rows.push(row);
    }
    let rows_in = rows.len();
    // Dedupe identical rows, first occurrence kept (order preserved).
    let mut seen = std::collections::HashSet::new();
    rows.retain(|r| seen.insert(r.clone()));
    let dupes = rows_in - rows.len();
    if trimmed > 0 {
        actions.push(format!("trimmed whitespace in {} cell(s)", trimmed));
    }
    if resized > 0 {
        actions.push(format!(
            "padded/truncated {} row(s) to {} columns",
            resized, cols
        ));
    }
    if dupes > 0 {
        actions.push(format!("removed {} duplicate row(s)", dupes));
    }

    let mut column_types = Vec::new();
    for c in 0..cols {
        let present: Vec<&str> = rows
            .iter()
            .map(|r| r[c].as_str())
            .filter(|v| !v.is_empty())
            .collect();
        let ty = infer_type(&present);
        column_types.push(ty.to_string());
        let missing = rows.iter().filter(|r| r[c].is_empty()).count();
        if missing == 0 || present.is_empty() {
            if missing > 0 {
                actions.push(format!(
                    "column '{}': {} missing cell(s) left empty (no values to fill from)",
                    header[c], missing
                ));
            }
            continue;
        }
        let fill = if ty == "integer" || ty == "float" {
            let mut nums: Vec<f64> = present.iter().filter_map(|v| v.parse().ok()).collect();
            nums.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = nums.len() / 2;
            let median = if nums.len() % 2 == 1 {
                nums[mid]
            } else {
                (nums[mid - 1] + nums[mid]) / 2.0
            };
            actions.push(format!(
                "column '{}' ({}): filled {} missing cell(s) with median {}",
                header[c],
                ty,
                missing,
                fmt_num(median)
            ));
            fmt_num(median)
        } else {
            // Mode; ties go to the earliest-occurring value.
            let mut best: (&str, usize) = (present[0], 0);
            for v in &present {
                let count = present.iter().filter(|x| x == &v).count();
                if count > best.1 {
                    best = (v, count);
                }
            }
            actions.push(format!(
                "column '{}' ({}): filled {} missing cell(s) with mode '{}'",
                header[c], ty, missing, best.0
            ));
            best.0.to_string()
        };
        for row in rows.iter_mut() {
            if row[c].is_empty() {
                row[c] = fill.clone();
            }
        }
    }
    if actions.is_empty() {
        actions.push("no changes needed".to_string());
    }
    let mut csv = header
        .iter()
        .map(|h| csv_escape(h))
        .collect::<Vec<_>>()
        .join(",");
    for row in &rows {
        csv.push('\n');
        csv.push_str(
            &row.iter()
                .map(|c| csv_escape(c))
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    Some(CleanedCsv {
        csv,
        actions,
        column_types,
    })
}

fn clean_answer(q: &str) -> Option<MoreAnswer> {
    let payload = strip_prefix(q, &["clean csv:", "clean data:", "clean:"])?;
    let cleaned = clean_csv(payload)?;
    let types = cleaned.column_types.join(", ");
    ans(
        format!(
            "cleaned CSV (column types: {}); actions: {}\n{}",
            types,
            cleaned.actions.join("; "),
            cleaned.csv
        ),
        1.0,
        "data-cleaning",
    )
}

// ================= 4. chart generation =================
const MAX_CHART_ITEMS: usize = 64;
const BAR_WIDTH: usize = 40;

/// ASCII horizontal bar chart, scaled so the largest magnitude spans
/// BAR_WIDTH cells; negative values extend left of a '|' axis.
pub fn ascii_bar_chart(items: &[(String, f64)]) -> String {
    if items.is_empty() {
        return String::new();
    }
    let label_w = items
        .iter()
        .map(|(l, _)| l.chars().count())
        .max()
        .unwrap_or(0);
    let max_pos = items.iter().map(|(_, v)| *v).fold(0.0f64, f64::max);
    let max_neg = items.iter().map(|(_, v)| -*v).fold(0.0f64, f64::max);
    let span = (max_pos + max_neg).max(f64::EPSILON);
    let neg_w = (max_neg / span * BAR_WIDTH as f64).round() as usize;
    items
        .iter()
        .map(|(label, v)| {
            let len = (v.abs() / span * BAR_WIDTH as f64).round() as usize;
            let bar = if *v >= 0.0 {
                format!("{}|{}", " ".repeat(neg_w), "█".repeat(len))
            } else {
                format!("{}{}|", " ".repeat(neg_w - len), "█".repeat(len))
            };
            format!(
                "{:>label_w$} {} {}",
                label,
                bar,
                fmt_num(*v),
                label_w = label_w
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// One-line sparkline with 8 block levels, min..max scaled.
pub fn sparkline(values: &[f64]) -> String {
    const BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if values.is_empty() {
        return String::new();
    }
    let lo = values.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    values
        .iter()
        .map(|v| {
            if hi <= lo {
                BLOCKS[3]
            } else {
                BLOCKS[(((v - lo) / (hi - lo)) * 7.0).round() as usize]
            }
        })
        .collect()
}

/// ASCII line chart: 8-row grid, '*' at each point (points are not
/// interpolated between samples), with a min/max axis note.
pub fn ascii_line_chart(values: &[f64]) -> String {
    if values.is_empty() {
        return String::new();
    }
    let lo = values.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = values.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let rows = 8usize;
    let mut grid = vec![vec![' '; values.len()]; rows];
    for (x, v) in values.iter().enumerate() {
        let frac = if hi <= lo { 0.5 } else { (v - lo) / (hi - lo) };
        let y = ((1.0 - frac) * (rows - 1) as f64).round() as usize;
        grid[y][x] = '*';
    }
    let mut out = grid
        .iter()
        .map(|r| r.iter().collect::<String>().trim_end().to_string())
        .collect::<Vec<_>>()
        .join("\n");
    out.push_str(&format!("\nmin {} max {}", fmt_num(lo), fmt_num(hi)));
    out
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Standalone SVG bar chart (640px wide, one row per item, negatives
/// extend left of the axis). Labels/values are XML-escaped.
pub fn svg_bar(items: &[(String, f64)]) -> String {
    let row_h = 28usize;
    let height = items.len() * row_h + 16;
    let (label_w, plot_w) = (140.0f64, 420.0f64);
    let max_pos = items.iter().map(|(_, v)| *v).fold(0.0f64, f64::max);
    let max_neg = items.iter().map(|(_, v)| -*v).fold(0.0f64, f64::max);
    let span = (max_pos + max_neg).max(f64::EPSILON);
    let axis_x = label_w + max_neg / span * plot_w;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"{}\" \
         viewBox=\"0 0 640 {}\">",
        height, height
    );
    for (i, (label, v)) in items.iter().enumerate() {
        let y = 8 + i * row_h;
        let w = v.abs() / span * plot_w;
        let x = if *v >= 0.0 { axis_x } else { axis_x - w };
        svg.push_str(&format!(
            "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" font-family=\"sans-serif\" \
             font-size=\"13\">{}</text>\
             <rect x=\"{:.1}\" y=\"{}\" width=\"{:.1}\" height=\"18\" fill=\"#4a7ebb\"/>\
             <text x=\"{:.1}\" y=\"{}\" font-family=\"sans-serif\" font-size=\"13\">{}</text>",
            label_w - 8.0,
            y + 14,
            xml_escape(label),
            x,
            y,
            w,
            if *v >= 0.0 {
                axis_x + w + 6.0
            } else {
                axis_x - w - 6.0
            },
            y + 14,
            fmt_num(*v)
        ));
    }
    svg.push_str(&format!(
        "<line x1=\"{:.1}\" y1=\"4\" x2=\"{:.1}\" y2=\"{}\" stroke=\"#888\"/></svg>",
        axis_x,
        axis_x,
        height - 4
    ));
    svg
}

fn parse_bar_items(payload: &str) -> Option<Vec<(String, f64)>> {
    let mut items = Vec::new();
    for part in payload.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let (label, value) = part.split_once('=')?;
        let value: f64 = value.trim().parse().ok()?;
        if !value.is_finite() || label.trim().is_empty() {
            return None;
        }
        items.push((label.trim().to_string(), value));
        if items.len() > MAX_CHART_ITEMS {
            return None;
        }
    }
    if items.is_empty() {
        None
    } else {
        Some(items)
    }
}

fn chart_answer(q: &str) -> Option<MoreAnswer> {
    if let Some(payload) = strip_prefix(q, &["chart svg bar:", "svg bar chart:", "chart svg:"]) {
        let items = parse_bar_items(payload)?;
        return ans(svg_bar(&items), 1.0, "chart-gen");
    }
    if let Some(payload) = strip_prefix(q, &["chart bar:", "bar chart:"]) {
        let items = parse_bar_items(payload)?;
        return ans(ascii_bar_chart(&items), 1.0, "chart-gen");
    }
    if let Some(payload) = strip_prefix(q, &["chart line:", "line chart:"]) {
        let values = parse_nums(payload, MAX_CHART_ITEMS)?;
        if values.len() < 2 {
            return None;
        }
        return ans(
            format!("{}\n{}", sparkline(&values), ascii_line_chart(&values)),
            1.0,
            "chart-gen",
        );
    }
    None
}

// ================= 5. physics simulation =================
pub const G_EARTH: f64 = 9.81; // m/s^2
pub const MU_EARTH_KM: f64 = 398_600.4418; // km^3/s^2
pub const EARTH_RADIUS_KM: f64 = 6371.0;

#[derive(Clone, Debug)]
pub struct Projectile {
    pub range_m: f64,
    pub apex_m: f64,
    pub flight_s: f64,
    /// Range from semi-implicit Euler integration (independent check).
    pub numeric_range_m: f64,
}

/// Closed-form projectile motion (flat ground, no drag) plus a numeric
/// integration cross-check. Angle in degrees above horizontal.
pub fn projectile(v: f64, angle_deg: f64, g: f64) -> Option<Projectile> {
    if v <= 0.0 || g <= 0.0 || !(0.0..=90.0).contains(&angle_deg) {
        return None;
    }
    let th = angle_deg.to_radians();
    let (vx, vy) = (v * th.cos(), v * th.sin());
    let flight_s = 2.0 * vy / g;
    let range_m = vx * flight_s;
    let apex_m = vy * vy / (2.0 * g);
    // Semi-implicit Euler, 10k steps over the flight, linear landing fix.
    let steps = 10_000usize;
    let dt = if flight_s > 0.0 {
        flight_s / steps as f64
    } else {
        0.0
    };
    let (mut x, mut y, mut vy_now) = (0.0, 0.0, vy);
    let mut numeric_range_m = 0.0;
    for _ in 0..steps * 2 {
        if dt == 0.0 {
            break;
        }
        vy_now -= g * dt;
        let (nx, ny) = (x + vx * dt, y + vy_now * dt);
        if ny < 0.0 && y >= 0.0 {
            let frac = if y - ny > 0.0 { y / (y - ny) } else { 0.0 };
            numeric_range_m = x + (nx - x) * frac;
            break;
        }
        x = nx;
        y = ny;
        numeric_range_m = x;
    }
    Some(Projectile {
        range_m,
        apex_m,
        flight_s,
        numeric_range_m,
    })
}

/// Small-angle pendulum period (seconds) for length in metres.
pub fn pendulum_period(length_m: f64, g: f64) -> Option<f64> {
    if length_m <= 0.0 || g <= 0.0 {
        return None;
    }
    Some(2.0 * std::f64::consts::PI * (length_m / g).sqrt())
}

/// Free fall from rest: (time s, impact velocity m/s).
pub fn free_fall(height_m: f64, g: f64) -> Option<(f64, f64)> {
    if height_m < 0.0 || g <= 0.0 {
        return None;
    }
    let t = (2.0 * height_m / g).sqrt();
    Some((t, g * t))
}

/// Circular Earth orbit at radius_km from Earth's centre:
/// (velocity km/s, period s).
pub fn circular_orbit(radius_km: f64) -> Option<(f64, f64)> {
    if radius_km <= 0.0 {
        return None;
    }
    let v = (MU_EARTH_KM / radius_km).sqrt();
    let period = 2.0 * std::f64::consts::PI * (radius_km.powi(3) / MU_EARTH_KM).sqrt();
    Some((v, period))
}

fn physics_answer(q: &str) -> Option<MoreAnswer> {
    if let Some(payload) = strip_prefix(q, &["projectile:"]) {
        let kv = parse_kv(payload)?;
        let v = kv_get(&kv, &["v", "velocity", "speed"])?;
        let angle = kv_get(&kv, &["angle", "theta", "deg"]).unwrap_or(45.0);
        let g = kv_get(&kv, &["g"]).unwrap_or(G_EARTH);
        let p = projectile(v, angle, g)?;
        return ans(
            format!(
                "projectile v={} m/s angle={} deg g={}: range {} m, apex {} m, \
                 flight time {} s (numeric integration range {} m)",
                fmt_num(v),
                fmt_num(angle),
                fmt_num(g),
                fmt_num(p.range_m),
                fmt_num(p.apex_m),
                fmt_num(p.flight_s),
                fmt_num(p.numeric_range_m)
            ),
            1.0,
            "physics-sim",
        );
    }
    if let Some(payload) = strip_prefix(q, &["pendulum:"]) {
        let kv = parse_kv(payload)?;
        let length = kv_get(&kv, &["length", "l"])?;
        let g = kv_get(&kv, &["g"]).unwrap_or(G_EARTH);
        let period = pendulum_period(length, g)?;
        return ans(
            format!(
                "pendulum length={} m g={}: period {} s, frequency {} Hz",
                fmt_num(length),
                fmt_num(g),
                fmt_num(period),
                fmt_num(1.0 / period)
            ),
            1.0,
            "physics-sim",
        );
    }
    if let Some(payload) = strip_prefix(q, &["free fall:", "freefall:"]) {
        let kv = parse_kv(payload)?;
        let height = kv_get(&kv, &["height", "h"])?;
        let g = kv_get(&kv, &["g"]).unwrap_or(G_EARTH);
        let (t, v) = free_fall(height, g)?;
        return ans(
            format!(
                "free fall height={} m g={}: fall time {} s, impact velocity {} m/s",
                fmt_num(height),
                fmt_num(g),
                fmt_num(t),
                fmt_num(v)
            ),
            1.0,
            "physics-sim",
        );
    }
    if let Some(payload) = strip_prefix(q, &["orbit:"]) {
        let kv = parse_kv(payload)?;
        let radius = match kv_get(&kv, &["radius", "r"]) {
            Some(r) => r,
            None => EARTH_RADIUS_KM + kv_get(&kv, &["altitude", "alt"])?,
        };
        let (v, period_s) = circular_orbit(radius)?;
        let note = if radius < EARTH_RADIUS_KM {
            " (note: radius is below Earth's surface)"
        } else {
            ""
        };
        return ans(
            format!(
                "circular orbit radius={} km from Earth's centre{}: velocity {} km/s, \
                 period {} s ({} min)",
                fmt_num(radius),
                note,
                fmt_num(v),
                fmt_num(period_s),
                fmt_num(period_s / 60.0)
            ),
            1.0,
            "physics-sim",
        );
    }
    None
}

// ================= dispatch =================

/// Try every mechanism; payload prefixes are disjoint, so order only
/// matters for readability. None = decline / escalate to generated AI.
pub fn answer(q: &str) -> Option<MoreAnswer> {
    let q = q.trim();
    if q.is_empty() {
        return None;
    }
    cv_answer(q)
        .or_else(|| fingerprint_answer(q))
        .or_else(|| clean_answer(q))
        .or_else(|| chart_answer(q))
        .or_else(|| physics_answer(q))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mechanisms_and_resident() {
        assert_eq!(MECHANISMS.len(), 5);
        assert!(resident_bytes() < 64 * 1024);
        for q in [
            "edges: 0 0 0; 0 255 0; 0 0 0",
            "fingerprint: 0,0.5,1,0.5,0,-0.5,-1,-0.5",
            "clean csv: a,b\\n1,2",
            "chart bar: apples=3, pears=5",
            "pendulum: length=1",
        ] {
            let a = answer(q).unwrap_or_else(|| panic!("declined: {q}"));
            assert!(MECHANISMS.contains(&a.mechanism), "{q} -> {}", a.mechanism);
        }
    }

    #[test]
    fn sobel_edges() {
        let a = answer("edges: 0 0 0; 0 255 0; 0 0 0").unwrap();
        assert_eq!(a.mechanism, "classical-cv");
        assert_eq!(a.confidence, 1.0);
        // Centre pixel of a lone bright dot: gx = gy = 0 by symmetry.
        assert!(a.text.contains("max magnitude 0"), "{}", a.text);
        assert!(a.text.contains("0 strong edge"), "{}", a.text);
        // Vertical step edge: strong gradient at the boundary column.
        let img = parse_matrix("0 0 255 255; 0 0 255 255; 0 0 255 255").unwrap();
        let st = edge_stats(&img);
        assert!(st.max > 1000.0, "{}", st.max); // gx = 4*255 at boundary
        assert!(st.strong_count >= 1);
        let a = answer("edges: 0,0,255; 0,0,255; 0,0,255").unwrap();
        assert!(a.text.contains("strong edge"), "{}", a.text);
        // Ragged / too small declines.
        assert!(answer("edges: 0 0; 0").is_none());
        assert!(answer("edges: 1 2; 3 4").is_none());
    }

    #[test]
    fn template_matching() {
        let a =
            answer("template match: img 0 0 0 0; 0 9 9 0; 0 9 9 0; 0 0 0 0 tpl 9 9; 9 9").unwrap();
        assert!(a.text.contains("row 1, col 1"), "{}", a.text);
        assert!(a.text.contains("score 1"), "{}", a.text);
        assert_eq!(a.confidence, 1.0);
        // NCC is scale/offset invariant: 2*tpl+5 still correlates at 1.
        let img = parse_matrix("1 2 3; 4 5 6; 7 8 9").unwrap();
        let tpl = parse_matrix("2 4; 8 10").unwrap(); // 2*[1 2;4 5]
        let (r, c, s) = template_match(&img, &tpl).unwrap();
        assert_eq!((r, c), (0, 0));
        assert!((s - 1.0).abs() < 1e-9, "{s}");
        // Template larger than image declines.
        assert!(answer("template match: img 1 2; 3 4 tpl 1 2 3; 4 5 6; 7 8 9").is_none());
    }

    #[test]
    fn audio_fingerprint() {
        let sine: Vec<f64> = (0..64)
            .map(|i| (2.0 * std::f64::consts::PI * 4.0 * i as f64 / 64.0).sin())
            .collect();
        assert_eq!(dominant_bin(&sine), Some(4));
        assert_eq!(fingerprint(&sine), fingerprint(&sine.clone()));
        assert_eq!(fingerprint_match_score(&sine, &sine), 1.0);
        // Circular shift: magnitude spectrum (hence hash) unchanged.
        let mut shifted = sine.clone();
        shifted.rotate_left(7);
        assert_eq!(fingerprint(&sine), fingerprint(&shifted));
        assert_eq!(fingerprint_match_score(&sine, &shifted), 1.0);
        // Different frequency differs.
        let other: Vec<f64> = (0..64)
            .map(|i| (2.0 * std::f64::consts::PI * 11.0 * i as f64 / 64.0).sin())
            .collect();
        assert_ne!(fingerprint(&sine), fingerprint(&other));
        assert!(fingerprint_match_score(&sine, &other) < 1.0);
        let a = answer("fingerprint: 0.0,0.5,1.0,0.5,0.0,-0.5,-1.0,-0.5").unwrap();
        assert_eq!(a.mechanism, "audio-fingerprint");
        assert_eq!(a.confidence, 1.0);
        assert!(a.text.contains("dominant frequency bin 1"), "{}", a.text);
        let m = answer("fingerprint match: 0,1,0,-1,0,1,0,-1 | 0,1,0,-1,0,1,0,-1").unwrap();
        assert!(m.text.contains("score 1"), "{}", m.text);
        assert!(answer("fingerprint: 1,2").is_none());
        assert!(answer("fingerprint: a,b,c,d").is_none());
    }

    #[test]
    fn data_cleaning() {
        let a = answer("clean csv: name,age\\n Alice ,30\\nBob,\\n Alice ,30\\nCAROL,25").unwrap();
        assert_eq!(a.mechanism, "data-cleaning");
        assert_eq!(a.confidence, 1.0);
        assert!(a.text.contains("removed 1 duplicate row"), "{}", a.text);
        assert!(a.text.contains("median 27.5"), "{}", a.text); // median of 30,25
        assert!(a.text.contains("string, integer"), "{}", a.text);
        assert!(a.text.contains("Alice,30"), "{}", a.text);
        assert!(a.text.contains("Bob,27.5"), "{}", a.text);
        assert!(a.text.contains("CAROL,25"), "{}", a.text);
        // String mode fill + float/boolean inference, real newlines too.
        let c = clean_csv("city,score,ok\nOslo,1.5,true\n,2.5,false\nOslo,,true").unwrap();
        assert_eq!(c.column_types, vec!["string", "float", "boolean"]);
        assert!(c.csv.contains("Oslo,2.5,false"), "{}", c.csv); // mode Oslo
        assert!(c.csv.contains("Oslo,2,true"), "{}", c.csv); // median of 1.5,2.5
        assert!(answer("clean csv: ").is_none());
        assert!(answer("clean csv: ,age\\nBob,3").is_none());
    }

    #[test]
    fn charts() {
        let a = answer("chart bar: apples=3, pears=5, figs=2").unwrap();
        assert_eq!(a.mechanism, "chart-gen");
        assert_eq!(a.confidence, 1.0);
        assert!(a.text.contains("apples"), "{}", a.text);
        assert!(a.text.contains('█'), "{}", a.text);
        // Longest bar (pears=5) spans the full width.
        let pears = a.text.lines().find(|l| l.contains("pears")).unwrap();
        assert_eq!(pears.matches('█').count(), BAR_WIDTH);
        let line = answer("chart line: 1,3,2,5").unwrap();
        assert!(line.text.starts_with("▁"), "{}", line.text);
        assert!(line.text.contains('█'), "{}", line.text);
        assert!(line.text.contains("min 1 max 5"), "{}", line.text);
        assert_eq!(sparkline(&[1.0, 3.0, 2.0, 5.0]).chars().count(), 4);
        let svg = svg_bar(&[("a<b".to_string(), 3.0), ("pears".to_string(), 5.0)]);
        assert!(svg.starts_with("<svg"), "{svg}");
        assert!(svg.contains("<rect"), "{svg}");
        assert!(svg.contains("a&lt;b"), "{svg}");
        assert!(svg.ends_with("</svg>"), "{svg}");
        let a = answer("chart svg bar: apples=3, pears=5").unwrap();
        assert!(a.text.contains("<svg"), "{}", a.text);
        assert!(answer("chart bar: apples").is_none());
        assert!(answer("chart line: 5").is_none());
    }

    #[test]
    fn physics() {
        let a = answer("projectile: v=20 angle=45").unwrap();
        assert_eq!(a.mechanism, "physics-sim");
        assert_eq!(a.confidence, 1.0);
        assert!(a.text.contains("range 40.77472"), "{}", a.text); // 400/9.81
        let p = projectile(20.0, 45.0, G_EARTH).unwrap();
        assert!((p.range_m - 40.7747).abs() < 1e-3);
        assert!((p.apex_m - 10.1937).abs() < 1e-3);
        assert!((p.flight_s - 2.8832).abs() < 1e-3);
        assert!(
            (p.numeric_range_m - p.range_m).abs() < 0.05,
            "{} vs {}",
            p.numeric_range_m,
            p.range_m
        );
        let a = answer("pendulum: length=1").unwrap();
        assert!(a.text.contains("period 2.006"), "{}", a.text);
        assert!((pendulum_period(1.0, G_EARTH).unwrap() - 2.0061).abs() < 1e-3);
        let a = answer("free fall: height=20").unwrap();
        assert!(a.text.contains("fall time 2.019"), "{}", a.text);
        assert!(a.text.contains("impact velocity 19.809"), "{}", a.text);
        let (t, v) = free_fall(20.0, G_EARTH).unwrap();
        assert!((t - 2.0193).abs() < 1e-3 && (v - 19.809).abs() < 1e-2);
        let a = answer("orbit: radius=6771").unwrap();
        assert!(a.text.contains("velocity 7.67"), "{}", a.text);
        let (v, period) = circular_orbit(6771.0).unwrap();
        assert!((v - 7.672).abs() < 1e-2, "{v}");
        assert!((period / 60.0 - 92.4).abs() < 0.5, "{}", period / 60.0);
        // altitude= form: 400 km up == radius 6771.
        let b = answer("orbit: altitude=400").unwrap();
        assert!(b.text.contains("radius=6771"), "{}", b.text);
        assert!(answer("projectile: v=-20 angle=45").is_none());
        assert!(answer("pendulum: length=0").is_none());
        assert!(answer("orbit: radius=-1").is_none());
    }

    #[test]
    fn declines() {
        assert!(answer("").is_none());
        assert!(answer("what is the meaning of life?").is_none());
        assert!(answer("edges: not a matrix").is_none());
        assert!(answer("chart bar: ").is_none());
        assert!(answer("projectile: angle=45").is_none()); // no velocity
    }
}
