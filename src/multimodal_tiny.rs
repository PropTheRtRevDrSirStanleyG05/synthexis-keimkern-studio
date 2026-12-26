//! Frontier-gap item 6: tiny multimodal encoders (2026-12-25).
//!
//! Extends `pseudo_multimodal` (byte decoding PGM/PPM/BMP natively,
//! PNG/JPEG/BMP via `image_input`; 5x7-template OCR-lite; text table
//! and chart extraction) with document-structure understanding that
//! stays deterministic, model-free and low-RAM:
//!
//!   * **Layout blocks** — heading / body / table / chart regions
//!     segmented from the ink mask (pixels far from the border
//!     background colour) by row projection, classified by grid-line
//!     counts, solid-segment fill ratios and relative glyph height.
//!     Heading/body blocks carry OCR-lite text from `pseudo_multimodal`.
//!   * **Bar-chart pixel extraction** — axis removal, solid column
//!     segments, bar heights mapped to values through a caller-supplied
//!     axis maximum (pixel units when unknown). Structured-text charts
//!     delegate to `pseudo_multimodal::extract_chart_series`.
//!   * **Table extraction** — markdown/CSV/TSV text via
//!     `pseudo_multimodal::parse_table`, plus ruled-grid table images
//!     segmented by grid lines with per-cell OCR-lite. Numeric cells
//!     keep exact rationals; column sums/means are `calc::CalcValue`s
//!     cross-checked by evaluating the column expression through the
//!     calculator engine (`calc::eval_expression`), so extracted
//!     numerics feed calculator grounding with a verification flag
//!     instead of being trusted blindly.
//!   * **Tiny image feature encoder** — box-downsample to a 16x16 RGB
//!     grid (768 features), deterministic ternary projection to a
//!     d-dim unit-norm latent for the reasoning bridge
//!     (`reasoning_core::ReasoningCore`, d=768 full / 64 tiny).
//!     Weights are stored i8 codes generated from a fixed hash — no
//!     seed regeneration of a model, just a fixed projection matrix
//!     materialised once; resident bytes are exact and < 1 MiB at
//!     d=768.
//!
//! Honest limits: this is classical CV, not a vision model. Layout
//! classification is heuristic (ruled tables and solid bar charts are
//! reliable; borderless tables, line/pie charts, photos and
//! handwriting are out of scope and classify as body/unknown or
//! decline). OCR inherits OCR-lite's 5x7-template limits. No audio
//! is produced or consumed here.

use crate::calc::{eval_expression, format_calc_value_full, CalcValue, Rational};
use crate::pseudo_multimodal::{decode_image, extract_chart_series, ocr_lite, parse_table, Image};

// ================= ink mask / crops =================

/// True when width/height are non-zero and `rgb` actually holds
/// width*height pixels (a hand-built short/empty Image must not
/// panic any entry point in this module).
fn image_valid(img: &Image) -> bool {
    img.width > 0
        && img.height > 0
        && img
            .width
            .checked_mul(img.height)
            .map(|n| img.rgb.len() >= n)
            .unwrap_or(false)
}

/// Background colour estimated from border pixels (mean).
/// Empty/short images report white.
fn background(img: &Image) -> [f64; 3] {
    let (w, h) = (img.width, img.height);
    if !image_valid(img) {
        return [255.0, 255.0, 255.0];
    }
    let mut sum = [0f64; 3];
    let mut n = 0usize;
    for x in 0..w {
        for y in [0, h - 1] {
            if let Some(p) = img.rgb.get(y * w + x) {
                for c in 0..3 {
                    sum[c] += p[c] as f64;
                }
                n += 1;
            }
        }
    }
    for y in 0..h {
        for x in [0, w - 1] {
            if let Some(p) = img.rgb.get(y * w + x) {
                for c in 0..3 {
                    sum[c] += p[c] as f64;
                }
                n += 1;
            }
        }
    }
    if n == 0 {
        return [255.0, 255.0, 255.0];
    }
    let n = n as f64;
    [sum[0] / n, sum[1] / n, sum[2] / n]
}

/// Ink = colour distance from the border background above threshold.
/// Works for dark text and saturated chart bars on a light page (and
/// light ink on a dark page, since the background is measured).
pub fn ink_mask(img: &Image) -> Vec<bool> {
    let bg = background(img);
    img.rgb
        .iter()
        .map(|p| {
            let d2: f64 = (0..3).map(|c| (p[c] as f64 - bg[c]).powi(2)).sum();
            d2 > 48.0 * 48.0
        })
        .collect()
}

/// Crop a rectangle, padding with the background colour so OCR-lite
/// segmentation sees a clean margin.
pub fn crop(img: &Image, x: usize, y: usize, w: usize, h: usize, pad: usize) -> Image {
    let bg = background(img);
    let bg_px = [bg[0] as u8, bg[1] as u8, bg[2] as u8];
    // Cap output dimensions: absurd w/h/pad must not overflow or
    // attempt a giant allocation.
    const MAX_CROP_EDGE: usize = 8192;
    let pad = pad.min(MAX_CROP_EDGE);
    let ow = w.saturating_add(2 * pad).min(MAX_CROP_EDGE);
    let oh = h.saturating_add(2 * pad).min(MAX_CROP_EDGE);
    let mut rgb = vec![bg_px; ow.saturating_mul(oh)];
    if image_valid(img) {
        for row in 0..h {
            let Some(sy) = y.checked_add(row) else { break };
            if sy >= img.height || row + pad >= oh {
                break;
            }
            for col in 0..w {
                let Some(sx) = x.checked_add(col) else { break };
                if sx >= img.width || col + pad >= ow {
                    break;
                }
                if let Some(px) = img.rgb.get(sy * img.width + sx) {
                    rgb[(row + pad) * ow + col + pad] = *px;
                }
            }
        }
    }
    Image {
        width: ow,
        height: oh,
        rgb,
    }
}

// ================= document layout =================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Heading,
    Body,
    Table,
    Chart,
}

impl BlockKind {
    pub fn label(self) -> &'static str {
        match self {
            BlockKind::Heading => "heading",
            BlockKind::Body => "body",
            BlockKind::Table => "table",
            BlockKind::Chart => "chart",
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayoutBlock {
    pub kind: BlockKind,
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    /// Ink pixels / block area in [0, 1].
    pub ink_density: f64,
    /// Text lines merged into this block (1 for heading/table/chart).
    pub line_count: usize,
    /// OCR-lite text for heading/body blocks when it succeeds.
    pub text: Option<String>,
    /// Heuristic confidence in the classification, not the content.
    pub confidence: f32,
}

#[derive(Clone, Debug)]
pub struct DocumentLayout {
    pub width: usize,
    pub height: usize,
    pub blocks: Vec<LayoutBlock>,
}

impl DocumentLayout {
    pub fn kinds(&self) -> Vec<BlockKind> {
        self.blocks.iter().map(|b| b.kind).collect()
    }
    /// OCR text of heading/body blocks in reading order.
    pub fn text(&self) -> String {
        self.blocks
            .iter()
            .filter_map(|b| b.text.as_deref())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

struct Band {
    top: usize,
    bottom: usize, // exclusive
    left: usize,
    right: usize, // exclusive
    ink: usize,
    horiz_lines: usize,
    vert_lines: usize,
    /// Column segments (left, right, fill ratio within band height).
    segments: Vec<(usize, usize, f64)>,
}

impl Band {
    fn height(&self) -> usize {
        self.bottom - self.top
    }
    fn width(&self) -> usize {
        self.right - self.left
    }
    fn density(&self) -> f64 {
        self.ink as f64 / (self.width().max(1) * self.height().max(1)) as f64
    }
    fn is_table(&self) -> bool {
        self.horiz_lines >= 2 && self.vert_lines >= 2
    }
    fn solid_segments(&self) -> usize {
        self.segments
            .iter()
            .filter(|(l, r, fill)| r - l >= 6 && *fill >= 0.55)
            .count()
    }
    fn is_chart(&self) -> bool {
        self.height() >= 20 && self.solid_segments() >= 2
    }
}

/// Count clusters of consecutive indices satisfying `pred`.
fn count_clusters(flags: &[bool]) -> usize {
    let mut n = 0;
    let mut inside = false;
    for &f in flags {
        if f && !inside {
            n += 1;
        }
        inside = f;
    }
    n
}

fn analyze_bands(img: &Image, ink: &[bool]) -> Vec<Band> {
    let (w, h) = (img.width, img.height);
    if !image_valid(img)
        || w.checked_mul(h).map(|n| ink.len() < n).unwrap_or(true)
    {
        return Vec::new();
    }
    let row_ink: Vec<usize> = (0..h)
        .map(|y| (0..w).filter(|&x| ink[y * w + x]).count())
        .collect();
    // Row-projection bands; merge across gaps of <= 2 blank rows so
    // dotted glyphs / anti-aliased rules stay one region.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut y = 0;
    while y < h {
        if row_ink[y] == 0 {
            y += 1;
            continue;
        }
        let top = y;
        let mut last_ink = y;
        while y < h && y - last_ink <= 3 {
            if row_ink[y] > 0 {
                last_ink = y;
            }
            y += 1;
        }
        spans.push((top, last_ink + 1));
    }
    let mut bands = Vec::new();
    for (top, bottom) in spans {
        if bottom - top < 3 {
            continue;
        }
        let mut left = w;
        let mut right = 0usize;
        let mut ink_count = 0usize;
        let mut col_ink = vec![0usize; w];
        for yy in top..bottom {
            for xx in 0..w {
                if ink[yy * w + xx] {
                    ink_count += 1;
                    col_ink[xx] += 1;
                    left = left.min(xx);
                    right = right.max(xx + 1);
                }
            }
        }
        if ink_count == 0 || right <= left {
            continue;
        }
        let bw = right - left;
        let bh = bottom - top;
        let horiz: Vec<bool> = (top..bottom)
            .map(|yy| row_ink[yy] as f64 >= 0.65 * bw as f64)
            .collect();
        let vert: Vec<bool> = (left..right)
            .map(|xx| col_ink[xx] as f64 >= 0.65 * bh as f64)
            .collect();
        // Column segments within the band, excluding axis-like rows
        // (a chart axis would otherwise fuse all bars into one
        // segment and hide their solid fill).
        let mut col_seg = vec![0usize; w];
        for (i, yy) in (top..bottom).enumerate() {
            if horiz[i] {
                continue;
            }
            for xx in left..right {
                if ink[yy * w + xx] {
                    col_seg[xx] += 1;
                }
            }
        }
        let mut segments = Vec::new();
        let mut x = left;
        while x < right {
            if col_seg[x] == 0 {
                x += 1;
                continue;
            }
            let l = x;
            let mut seg_ink = 0usize;
            while x < right && col_seg[x] > 0 {
                seg_ink += col_seg[x];
                x += 1;
            }
            let fill = seg_ink as f64 / ((x - l) * bh) as f64;
            segments.push((l, x, fill));
        }
        bands.push(Band {
            top,
            bottom,
            left,
            right,
            ink: ink_count,
            horiz_lines: count_clusters(&horiz),
            vert_lines: count_clusters(&vert),
            segments,
        });
    }
    bands
}

/// Segment a document image into heading/body/table/chart blocks by
/// luminance/colour-projection analysis. Adjacent body lines merge
/// into one block; heading/body blocks get OCR-lite text.
pub fn analyze_document_layout(img: &Image) -> DocumentLayout {
    let ink = ink_mask(img);
    let bands = analyze_bands(img, &ink);
    // Median height of text-like bands (not table/chart) is the body
    // glyph height reference for heading detection.
    let mut text_heights: Vec<usize> = bands
        .iter()
        .filter(|b| !b.is_table() && !b.is_chart())
        .map(|b| b.height())
        .collect();
    text_heights.sort_unstable();
    let median_text = if text_heights.is_empty() {
        0
    } else {
        text_heights[text_heights.len() / 2]
    };

    let mut blocks: Vec<LayoutBlock> = Vec::new();
    for band in &bands {
        let (kind, confidence) = if band.is_table() {
            (BlockKind::Table, 0.95)
        } else if band.is_chart() {
            (BlockKind::Chart, 0.9)
        } else if median_text > 0
            && band.height() as f64 >= 1.45 * median_text as f64
            && band.segments.len() >= 2
            && band.density() < 0.45
        {
            (BlockKind::Heading, 0.85)
        } else {
            (BlockKind::Body, 0.8)
        };
        // Merge consecutive body lines separated by a line-sized gap.
        if kind == BlockKind::Body {
            if let Some(prev) = blocks.last_mut() {
                let gap = band.top.saturating_sub(prev.y + prev.height);
                if prev.kind == BlockKind::Body && gap <= prev.height.max(8) {
                    let new_bottom = band.bottom;
                    let new_right = (prev.x + prev.width).max(band.left + band.width());
                    prev.x = prev.x.min(band.left);
                    prev.width = new_right - prev.x;
                    prev.height = new_bottom - prev.y;
                    prev.line_count += 1;
                    prev.ink_density = (prev.ink_density + band.density()) / 2.0;
                    continue;
                }
            }
        }
        blocks.push(LayoutBlock {
            kind,
            x: band.left,
            y: band.top,
            width: band.width(),
            height: band.height(),
            ink_density: band.density(),
            line_count: 1,
            text: None,
            confidence,
        });
    }
    // OCR heading/body blocks (padded crop for clean segmentation).
    for block in blocks.iter_mut() {
        if matches!(block.kind, BlockKind::Heading | BlockKind::Body) {
            let region = crop(img, block.x, block.y, block.width, block.height, 4);
            block.text = ocr_lite(&region).map(|r| r.text);
        }
    }
    DocumentLayout {
        width: img.width,
        height: img.height,
        blocks,
    }
}

// ================= bar-chart extraction =================

#[derive(Clone, Debug)]
pub struct ChartBar {
    pub label: String,
    pub value: f64,
    pub height_px: usize,
    pub x: usize,
    pub width: usize,
}

#[derive(Clone, Debug)]
pub struct ChartExtraction {
    pub bars: Vec<ChartBar>,
    /// Axis row when a horizontal axis line was detected.
    pub axis_y: Option<usize>,
    pub plot_height_px: usize,
    /// Axis maximum the values are scaled to (pixel height of the
    /// tallest bar when the caller did not supply one).
    pub max_value: f64,
    pub value_per_px: f64,
    /// "bar-chart-pixels" or "chart-text".
    pub source: &'static str,
}

impl ChartExtraction {
    pub fn series(&self) -> Vec<(String, f64)> {
        self.bars
            .iter()
            .map(|b| (b.label.clone(), b.value))
            .collect()
    }
}

/// Extract a vertical bar chart from pixels: remove axis lines, take
/// solid column segments sitting on the baseline, scale heights by
/// `max_value / tallest_bar_px`. Without `max_value`, values are bar
/// heights in pixels (relative magnitudes exact, units unknown).
/// `labels`, when given, name bars left-to-right.
pub fn extract_bar_chart(
    img: &Image,
    max_value: Option<f64>,
    labels: Option<&[&str]>,
) -> Option<ChartExtraction> {
    let (w, h) = (img.width, img.height);
    if w < 16 || h < 16 || !image_valid(img) {
        return None;
    }
    let mut ink = ink_mask(img);
    // Ink bounding box.
    let (mut x0, mut x1, mut y0, mut y1) = (w, 0usize, h, 0usize);
    for yy in 0..h {
        for xx in 0..w {
            if ink[yy * w + xx] {
                x0 = x0.min(xx);
                x1 = x1.max(xx + 1);
                y0 = y0.min(yy);
                y1 = y1.max(yy + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (bw, bh) = (x1 - x0, y1 - y0);
    let row_ink: Vec<usize> = (0..h)
        .map(|yy| (x0..x1).filter(|&xx| ink[yy * w + xx]).count())
        .collect();
    let col_ink: Vec<usize> = (0..w)
        .map(|xx| (y0..y1).filter(|&yy| ink[yy * w + xx]).count())
        .collect();
    // Axis rows/cols: near-full-span thin lines at the plot edges
    // (horizontal axis in the bottom quarter, vertical axis at the
    // left edge). Edge restriction matters: a tall bar's columns
    // also span most of the plot height and must not be mistaken
    // for the y-axis. Remove axis lines so bars separate into
    // column segments; remember the lowest axis row.
    let mut axis_y = None;
    for yy in y0..y1 {
        if yy + bh / 4 >= y1 && row_ink[yy] as f64 >= 0.65 * bw as f64 {
            axis_y = Some(yy);
            for xx in x0..x1 {
                ink[yy * w + xx] = false;
            }
        }
    }
    for xx in x0..x1 {
        if xx <= x0 + (bw / 16).max(4) && col_ink[xx] as f64 >= 0.65 * bh as f64 {
            for yy in y0..y1 {
                ink[yy * w + xx] = false;
            }
        }
    }
    // Column segments of remaining ink.
    let col_has: Vec<bool> = (0..w).map(|xx| (0..h).any(|yy| ink[yy * w + xx])).collect();
    struct Seg {
        left: usize,
        right: usize,
        top: usize,
        bottom: usize, // exclusive
        fill: f64,
    }
    let mut segs: Vec<Seg> = Vec::new();
    let mut x = 0;
    while x < w {
        if !col_has[x] {
            x += 1;
            continue;
        }
        let left = x;
        let (mut top, mut bottom, mut count) = (h, 0usize, 0usize);
        while x < w && col_has[x] {
            for yy in 0..h {
                if ink[yy * w + x] {
                    top = top.min(yy);
                    bottom = bottom.max(yy + 1);
                    count += 1;
                }
            }
            x += 1;
        }
        let area = (x - left) * bottom.saturating_sub(top);
        segs.push(Seg {
            left,
            right: x,
            top,
            bottom,
            fill: if area > 0 {
                count as f64 / area as f64
            } else {
                0.0
            },
        });
    }
    // Bars: wide, tall, solid, sitting on the baseline (axis row or
    // the lowest segment bottom). This rejects axis tick labels and
    // value labels above bars (small, low fill).
    let baseline = axis_y.unwrap_or_else(|| segs.iter().map(|s| s.bottom).max().unwrap_or(0));
    let mut bars: Vec<Seg> = segs
        .into_iter()
        .filter(|s| {
            s.right - s.left >= 4
                && s.bottom - s.top >= 8
                && s.fill >= 0.7
                && s.bottom + 3 >= baseline
                && s.bottom <= baseline + 1
        })
        .collect();
    if bars.len() < 2 {
        return None;
    }
    bars.sort_by_key(|s| s.left);
    let tallest = bars.iter().map(|s| s.bottom - s.top).max().unwrap_or(1);
    let max_value = max_value
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(tallest as f64);
    let value_per_px = max_value / tallest as f64;
    let bars = bars
        .iter()
        .enumerate()
        .map(|(i, s)| ChartBar {
            label: labels
                .and_then(|l| l.get(i))
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("bar{}", i + 1)),
            value: (s.bottom - s.top) as f64 * value_per_px,
            height_px: s.bottom - s.top,
            x: s.left,
            width: s.right - s.left,
        })
        .collect();
    Some(ChartExtraction {
        bars,
        axis_y,
        plot_height_px: tallest,
        max_value,
        value_per_px,
        source: "bar-chart-pixels",
    })
}

/// Structured-text chart (ASCII bars / SVG rects / two-column table)
/// via the existing extractor, wrapped in the same shape.
pub fn chart_series_from_text(text: &str) -> Option<ChartExtraction> {
    let series = extract_chart_series(text)?;
    let max_value = series.iter().map(|(_, v)| *v).fold(0.0f64, f64::max);
    Some(ChartExtraction {
        bars: series
            .into_iter()
            .enumerate()
            .map(|(i, (label, value))| ChartBar {
                label,
                value,
                height_px: 0,
                x: i,
                width: 0,
            })
            .collect(),
        axis_y: None,
        plot_height_px: 0,
        max_value,
        value_per_px: 0.0,
        source: "chart-text",
    })
}

// ================= table extraction + calculator grounding =================

#[derive(Clone, Debug)]
pub struct NumericCell {
    pub row: usize,
    pub col: usize,
    pub header: String,
    pub raw: String,
    pub value: f64,
    /// Exact rational when the cell is a plain decimal.
    pub exact: Option<Rational>,
}

#[derive(Clone, Debug)]
pub struct ColumnSummary {
    pub col: usize,
    pub header: String,
    pub numeric_count: usize,
    pub sum: CalcValue,
    pub mean: Option<CalcValue>,
    pub min: f64,
    pub max: f64,
    /// True when `calc::eval_expression` on the column expression
    /// reproduces `sum` exactly (or within 1e-9 relative).
    pub calc_verified: bool,
    /// The expression fed to the calculator, e.g. "90 + 75".
    pub expression: String,
}

#[derive(Clone, Debug)]
pub struct ExtractedTable {
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub numeric_cells: Vec<NumericCell>,
    pub columns: Vec<ColumnSummary>,
    /// "table-text" or "table-image-grid".
    pub source: &'static str,
}

impl ExtractedTable {
    pub fn column_sum(&self, col: usize) -> Option<CalcValue> {
        self.columns.iter().find(|c| c.col == col).map(|c| c.sum)
    }
    pub fn column_mean(&self, col: usize) -> Option<CalcValue> {
        self.columns
            .iter()
            .find(|c| c.col == col)
            .and_then(|c| c.mean)
    }
    /// Grounding lines for the calculator-verification path: exact
    /// sums with their verification status, never bare numerals.
    pub fn grounding_lines(&self) -> Vec<String> {
        self.columns
            .iter()
            .map(|c| {
                format!(
                    "{} sum = {} ({} numeric cells, calculator {})",
                    c.header,
                    format_calc_value_full(&c.sum),
                    c.numeric_count,
                    if c.calc_verified {
                        "verified"
                    } else {
                        "unverified"
                    }
                )
            })
            .collect()
    }
}

/// Parse a cell as a plain decimal (optional $, commas, %, sign,
/// accounting parentheses) keeping the exact rational.
fn parse_decimal_exact(cell: &str) -> Option<(f64, Rational, String)> {
    let mut s = cell.trim().to_string();
    let mut negative = false;
    if s.starts_with('(') && s.ends_with(')') && s.len() > 2 {
        negative = true;
        s = s[1..s.len() - 1].trim().to_string();
    }
    // A trailing % means the value is a percentage: 50% == 0.5,
    // in the float, the exact rational, and the calc expression.
    let percent = s.trim_end().ends_with('%');
    s = s
        .trim_start_matches('$')
        .trim_end_matches('%')
        .replace(',', "")
        .trim()
        .to_string();
    if let Some(rest) = s.strip_prefix('-') {
        negative = !negative;
        s = rest.trim().to_string();
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest.trim().to_string();
    }
    if s.is_empty() || s.len() > 32 {
        return None;
    }
    let (int_part, frac_part) = match s.split_once('.') {
        Some((a, b)) => (a, b),
        None => (s.as_str(), ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.chars().all(|c| c.is_ascii_digit())
        || !frac_part.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let digits = format!("{int_part}{frac_part}");
    let num: i128 = digits.parse().ok()?;
    let mut den = 10i128.checked_pow(frac_part.len() as u32)?;
    if percent {
        den = den.checked_mul(100)?;
    }
    let rational = Rational::new(if negative { -num } else { num }, den)?;
    let cleaned = if percent {
        // Exact fraction term so calculator verification sums 0.5,
        // not 50, for a 50% cell.
        format!("({}/{})", rational.num, rational.den)
    } else {
        format!("{}{}", if negative { "-" } else { "" }, s)
    };
    Some((rational.to_f64(), rational, cleaned))
}

fn build_extracted_table(
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    source: &'static str,
) -> Option<ExtractedTable> {
    if headers.is_empty() || rows.is_empty() {
        return None;
    }
    let mut numeric_cells = Vec::new();
    // Per-column (value, exact, cleaned-expression-term).
    let mut per_col: Vec<Vec<(f64, Rational, String)>> = vec![Vec::new(); headers.len()];
    for (ri, row) in rows.iter().enumerate() {
        for (ci, cell) in row.iter().enumerate() {
            if ci >= headers.len() {
                break;
            }
            if let Some((value, exact, cleaned)) = parse_decimal_exact(cell) {
                numeric_cells.push(NumericCell {
                    row: ri,
                    col: ci,
                    header: headers[ci].clone(),
                    raw: cell.clone(),
                    value,
                    exact: Some(exact),
                });
                per_col[ci].push((value, exact, cleaned));
            }
        }
    }
    let mut columns = Vec::new();
    for (ci, cells) in per_col.iter().enumerate() {
        if cells.is_empty() {
            continue;
        }
        let mut sum = CalcValue::from_i128(0);
        for (_, exact, _) in cells {
            sum = sum.add(CalcValue::exact(*exact));
        }
        let mean = sum.div(CalcValue::from_i128(cells.len() as i128)).ok();
        let expression = cells
            .iter()
            .map(|(_, _, cleaned)| {
                if cleaned.starts_with('-') {
                    format!("({cleaned})")
                } else {
                    cleaned.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" + ");
        // Calculator cross-check, bounded so huge tables stay cheap.
        let calc_verified = cells.len() <= 1000
            && eval_expression(&expression).map_or(false, |v| match (v.exact, sum.exact) {
                (Some(a), Some(b)) => a == b,
                _ => (v.value - sum.value).abs() <= 1e-9 * sum.value.abs().max(1.0),
            });
        columns.push(ColumnSummary {
            col: ci,
            header: headers[ci].clone(),
            numeric_count: cells.len(),
            sum,
            mean,
            min: cells.iter().map(|c| c.0).fold(f64::INFINITY, f64::min),
            max: cells.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max),
            calc_verified,
            expression,
        });
    }
    Some(ExtractedTable {
        headers,
        rows,
        numeric_cells,
        columns,
        source,
    })
}

/// Table from markdown/CSV/TSV text with exact numeric cells and
/// calculator-verified column aggregates.
pub fn extract_table_text(text: &str) -> Option<ExtractedTable> {
    let table = parse_table(text)?;
    build_extracted_table(table.headers, table.rows, "table-text")
}

/// Table from already-split headers/rows (e.g. OCR cell grid).
pub fn extract_table_rows(headers: Vec<String>, rows: Vec<Vec<String>>) -> Option<ExtractedTable> {
    build_extracted_table(headers, rows, "table-rows")
}

/// Ruled-grid table image: detect horizontal/vertical grid lines,
/// OCR-lite each cell interior, first row is the header.
pub fn extract_table_image(img: &Image) -> Option<ExtractedTable> {
    let (w, h) = (img.width, img.height);
    if !image_valid(img) {
        return None;
    }
    let ink = ink_mask(img);
    let (mut x0, mut x1, mut y0, mut y1) = (w, 0usize, h, 0usize);
    for yy in 0..h {
        for xx in 0..w {
            if ink[yy * w + xx] {
                x0 = x0.min(xx);
                x1 = x1.max(xx + 1);
                y0 = y0.min(yy);
                y1 = y1.max(yy + 1);
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (bw, bh) = (x1 - x0, y1 - y0);
    let row_ink: Vec<usize> = (0..h)
        .map(|yy| (x0..x1).filter(|&xx| ink[yy * w + xx]).count())
        .collect();
    let col_ink: Vec<usize> = (0..w)
        .map(|xx| (y0..y1).filter(|&yy| ink[yy * w + xx]).count())
        .collect();
    // Grid-line clusters -> interior ranges between lines.
    let interiors = |flags: &[bool], start: usize, end: usize| -> Vec<(usize, usize)> {
        let mut ranges = Vec::new();
        let mut i = start;
        while i < end {
            if flags[i] {
                i += 1;
                continue;
            }
            let s = i;
            while i < end && !flags[i] {
                i += 1;
            }
            if i - s >= 4 {
                ranges.push((s, i));
            }
        }
        ranges
    };
    let h_flags: Vec<bool> = (0..h)
        .map(|yy| row_ink[yy] as f64 >= 0.65 * bw as f64)
        .collect();
    let v_flags: Vec<bool> = (0..w)
        .map(|xx| col_ink[xx] as f64 >= 0.65 * bh as f64)
        .collect();
    if count_clusters(&h_flags[y0..y1]) < 2 || count_clusters(&v_flags[x0..x1]) < 2 {
        return None;
    }
    let row_ranges = interiors(&h_flags, y0, y1);
    let col_ranges = interiors(&v_flags, x0, x1);
    if row_ranges.len() < 2 || col_ranges.is_empty() {
        return None;
    }
    let mut grid: Vec<Vec<String>> = Vec::new();
    for &(ry0, ry1) in &row_ranges {
        let mut row = Vec::new();
        for &(cx0, cx1) in &col_ranges {
            let cell = crop(img, cx0, ry0, cx1 - cx0, ry1 - ry0, 6);
            let text = ocr_lite(&cell)
                .map(|r| r.text.replace('\n', " ").trim().to_string())
                .unwrap_or_default();
            row.push(text);
        }
        grid.push(row);
    }
    let headers = grid.remove(0);
    let mut table = build_extracted_table(headers, grid, "table-image-grid")?;
    table.source = "table-image-grid";
    Some(table)
}

// ================= tiny image feature encoder =================

/// Downsample grid edge; features = GRID*GRID*3 = 768.
pub const ENCODER_GRID: usize = 16;
pub const ENCODER_FEATURES: usize = ENCODER_GRID * ENCODER_GRID * 3;
/// Latent dim cap so resident weights stay a few MB at most
/// (1024 * 768 i8 codes = 786,432 bytes).
pub const ENCODER_MAX_DIM: usize = 1024;

/// Box-downsample to the 16x16 RGB grid, normalised to [-1, 1].
pub fn downsample_features(img: &Image) -> Vec<f32> {
    let mut feat = vec![0.0f32; ENCODER_FEATURES];
    if !image_valid(img) {
        return feat;
    }
    for gy in 0..ENCODER_GRID {
        let y_start = gy * img.height / ENCODER_GRID;
        let y_end = ((gy + 1) * img.height / ENCODER_GRID)
            .max(y_start + 1)
            .min(img.height);
        for gx in 0..ENCODER_GRID {
            let x_start = gx * img.width / ENCODER_GRID;
            let x_end = ((gx + 1) * img.width / ENCODER_GRID)
                .max(x_start + 1)
                .min(img.width);
            let mut sum = [0f64; 3];
            let mut n = 0usize;
            for yy in y_start..y_end {
                for xx in x_start..x_end {
                    let Some(p) = img.rgb.get(yy * img.width + xx) else {
                        continue;
                    };
                    for c in 0..3 {
                        sum[c] += p[c] as f64;
                    }
                    n += 1;
                }
            }
            let n = n.max(1) as f64;
            for c in 0..3 {
                feat[(gy * ENCODER_GRID + gx) * 3 + c] = (sum[c] / n / 127.5 - 1.0) as f32;
            }
        }
    }
    feat
}

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic ternary projection encoder: stored i8 codes
/// (-1/0/+1, ~50% zeros like the reasoning core matrices), fixed
/// hash initialisation, tanh + L2-normalised latent.
pub struct TinyImageEncoder {
    dim: usize,
    codes: Vec<i8>, // dim x ENCODER_FEATURES, row-major
    scale: f32,
}

impl TinyImageEncoder {
    pub fn try_new(dim: usize) -> Option<Self> {
        if dim == 0 || dim > ENCODER_MAX_DIM {
            return None;
        }
        let mut codes = Vec::with_capacity(dim * ENCODER_FEATURES);
        for row in 0..dim {
            for col in 0..ENCODER_FEATURES {
                let h = splitmix64(
                    0x4d55_4c54_494d_0001
                        ^ ((row as u64) << 32)
                        ^ (col as u64).wrapping_mul(0x100_0193),
                );
                codes.push(match h % 4 {
                    0 => -1,
                    1 => 1,
                    _ => 0,
                });
            }
        }
        Some(TinyImageEncoder {
            dim,
            codes,
            scale: (1.0 / ENCODER_FEATURES as f32).sqrt(),
        })
    }

    /// Encoder matched to the full reasoning core (d=768).
    pub fn default_768() -> Self {
        TinyImageEncoder::try_new(768).expect("768 within cap")
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Exact resident bytes: struct + stored i8 codes.
    pub fn resident_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.codes.capacity()
    }

    /// Encode to a unit-norm latent of length `dim`.
    pub fn encode(&self, img: &Image) -> Vec<f32> {
        let feat = downsample_features(img);
        let mut out = vec![0.0f32; self.dim];
        for (row, o) in out.iter_mut().enumerate() {
            let codes = &self.codes[row * ENCODER_FEATURES..(row + 1) * ENCODER_FEATURES];
            let mut acc = 0.0f32;
            for (code, f) in codes.iter().zip(&feat) {
                if *code != 0 {
                    acc += *code as f32 * f;
                }
            }
            *o = (acc * self.scale).tanh();
        }
        let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-6 {
            for v in out.iter_mut() {
                *v /= norm;
            }
        } else if !out.is_empty() {
            out[0] = 1.0;
        }
        out
    }
}

/// Resident bytes for a `dim`-latent encoder without constructing it.
pub fn encoder_resident_bytes(dim: usize) -> usize {
    std::mem::size_of::<TinyImageEncoder>() + dim.min(ENCODER_MAX_DIM) * ENCODER_FEATURES
}

/// One-shot encode at an arbitrary latent dim (<= ENCODER_MAX_DIM).
pub fn encode_image(img: &Image, dim: usize) -> Option<Vec<f32>> {
    TinyImageEncoder::try_new(dim).map(|enc| enc.encode(img))
}

/// Latent sized as a reasoning-core anchor (`core.config.dim`:
/// 768 full, 64 tiny). Dims above the encoder cap tile the latent.
pub fn reasoning_anchor(img: &Image, core: &crate::reasoning_core::ReasoningCore) -> Vec<f32> {
    let dim = core.config.dim.max(1);
    let base = encode_image(img, dim.min(ENCODER_MAX_DIM))
        .unwrap_or_else(|| vec![0.0; dim.min(ENCODER_MAX_DIM)]);
    let mut out: Vec<f32> = (0..dim).map(|i| base[i % base.len().max(1)]).collect();
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in out.iter_mut() {
            *v /= norm;
        }
    }
    out
}

// ================= combined document understanding =================

#[derive(Clone, Debug)]
pub struct DocumentUnderstanding {
    pub layout: DocumentLayout,
    /// Tables extracted from table blocks (grid OCR).
    pub tables: Vec<ExtractedTable>,
    /// Charts extracted from chart blocks; values in pixels unless
    /// the caller rescales (axis maximum unknown from the page alone).
    pub charts: Vec<ChartExtraction>,
    /// 768-dim tiny-encoder latent for the reasoning bridge.
    pub latent: Vec<f32>,
    pub encoder_resident_bytes: usize,
}

/// Full tiny-multimodal pass over a document image: layout blocks,
/// per-block table/chart extraction, reasoning-bridge latent.
pub fn understand_document(img: &Image) -> DocumentUnderstanding {
    let layout = analyze_document_layout(img);
    let mut tables = Vec::new();
    let mut charts = Vec::new();
    for block in &layout.blocks {
        match block.kind {
            BlockKind::Table => {
                let region = crop(img, block.x, block.y, block.width, block.height, 2);
                if let Some(t) = extract_table_image(&region) {
                    tables.push(t);
                }
            }
            BlockKind::Chart => {
                let region = crop(img, block.x, block.y, block.width, block.height, 2);
                if let Some(c) = extract_bar_chart(&region, None, None) {
                    charts.push(c);
                }
            }
            _ => {}
        }
    }
    let encoder = TinyImageEncoder::default_768();
    DocumentUnderstanding {
        layout,
        tables,
        charts,
        latent: encoder.encode(img),
        encoder_resident_bytes: encoder.resident_bytes(),
    }
}

/// Same, from encoded bytes (PGM/PPM/BMP/PNG/JPEG via existing
/// decoders).
pub fn understand_document_bytes(bytes: &[u8]) -> Option<DocumentUnderstanding> {
    let img = decode_image(bytes)?;
    Some(understand_document(&img))
}

/// Resident bytes of this module's standing state (default encoder;
/// everything else is per-call scratch).
pub fn resident_bytes() -> usize {
    encoder_resident_bytes(768)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pseudo_multimodal::GLYPHS;

    fn blank(w: usize, h: usize) -> Image {
        Image {
            width: w,
            height: h,
            rgb: vec![[255, 255, 255]; w * h],
        }
    }

    fn rect(img: &mut Image, x: usize, y: usize, w: usize, h: usize, color: [u8; 3]) {
        for yy in y..(y + h).min(img.height) {
            for xx in x..(x + w).min(img.width) {
                img.rgb[yy * img.width + xx] = color;
            }
        }
    }

    /// Render text with the same 5x7 glyphs OCR-lite templates on.
    fn draw_text(img: &mut Image, text: &str, x: usize, y: usize, scale: usize) {
        let mut cx = x;
        for ch in text.chars() {
            if ch != ' ' {
                if let Some((_, rows)) = GLYPHS.iter().find(|(c, _)| *c == ch) {
                    for (ry, row) in rows.iter().enumerate() {
                        for (rx, bit) in row.chars().enumerate() {
                            if bit == '1' {
                                rect(
                                    img,
                                    cx + rx * scale,
                                    y + ry * scale,
                                    scale,
                                    scale,
                                    [0, 0, 0],
                                );
                            }
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    fn to_ppm(img: &Image) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", img.width, img.height).into_bytes();
        for p in &img.rgb {
            out.extend_from_slice(p);
        }
        out
    }

    fn table_image() -> Image {
        // Ruled table: NAME|SCORE / ALICE|90 / BOB|75.
        let mut img = blank(340, 120);
        for y in [10usize, 45, 80, 115] {
            rect(&mut img, 10, y, 320, 2, [0, 0, 0]);
        }
        for x in [10usize, 170, 330] {
            rect(&mut img, x, 10, 2, 107, [0, 0, 0]);
        }
        draw_text(&mut img, "NAME", 30, 20, 2);
        draw_text(&mut img, "SCORE", 200, 20, 2);
        draw_text(&mut img, "ALICE", 30, 55, 2);
        draw_text(&mut img, "90", 200, 55, 2);
        draw_text(&mut img, "BOB", 30, 90, 2);
        draw_text(&mut img, "75", 200, 90, 2);
        img
    }

    fn chart_image() -> Image {
        // Bars 20/50/80/35 on a 100px plot, axis at y=140.
        let mut img = blank(320, 160);
        rect(&mut img, 20, 140, 280, 2, [0, 0, 0]); // x axis
        rect(&mut img, 20, 30, 2, 112, [0, 0, 0]); // y axis
        let values = [20usize, 50, 80, 35];
        for (i, v) in values.iter().enumerate() {
            let x = 50 + i * 65;
            rect(&mut img, x, 140 - v, 36, *v, [40, 80, 220]);
        }
        img
    }

    fn document_image() -> Image {
        let mut img = blank(360, 345);
        draw_text(&mut img, "REPORT", 20, 16, 4);
        draw_text(&mut img, "VALUE 42", 20, 64, 2);
        draw_text(&mut img, "TOTAL 165", 20, 86, 2);
        // Table block y 130..222.
        for y in [130usize, 160, 190, 220] {
            rect(&mut img, 20, y, 320, 2, [0, 0, 0]);
        }
        for x in [20usize, 180, 340] {
            rect(&mut img, x, 130, 2, 92, [0, 0, 0]);
        }
        draw_text(&mut img, "NAME", 40, 138, 2);
        draw_text(&mut img, "SCORE", 210, 138, 2);
        draw_text(&mut img, "ALICE", 40, 168, 2);
        draw_text(&mut img, "90", 210, 168, 2);
        draw_text(&mut img, "BOB", 40, 198, 2);
        draw_text(&mut img, "75", 210, 198, 2);
        // Chart block: axis y=328, bars up to 75px.
        rect(&mut img, 20, 328, 320, 2, [0, 0, 0]);
        for (i, v) in [30usize, 60, 45, 75].iter().enumerate() {
            rect(&mut img, 45 + i * 75, 328 - v, 36, *v, [40, 80, 220]);
        }
        img
    }

    #[test]
    fn ocr_lite_on_generated_ppm_fixture() {
        let mut img = blank(220, 60);
        draw_text(&mut img, "HELLO 42", 10, 15, 3);
        let decoded = decode_image(&to_ppm(&img)).expect("P6 PPM decodes");
        let ocr = ocr_lite(&decoded).expect("OCR-lite reads generated text");
        assert!(ocr.text.contains("HELLO"), "ocr: {}", ocr.text);
        assert!(ocr.text.contains("42"), "ocr: {}", ocr.text);
        assert!(ocr.mean_score > 0.8, "mean score {}", ocr.mean_score);
    }

    #[test]
    fn document_layout_blocks_heading_body_table_chart() {
        let img = document_image();
        let decoded = decode_image(&to_ppm(&img)).expect("P6 PPM decodes");
        let layout = analyze_document_layout(&decoded);
        assert_eq!(
            layout.kinds(),
            vec![
                BlockKind::Heading,
                BlockKind::Body,
                BlockKind::Table,
                BlockKind::Chart
            ],
            "blocks: {:?}",
            layout.blocks
        );
        assert!(
            layout.blocks[0]
                .text
                .as_deref()
                .unwrap_or("")
                .contains("REPORT"),
            "heading text: {:?}",
            layout.blocks[0].text
        );
        let body = layout.blocks[1].text.clone().unwrap_or_default();
        assert!(body.contains("VALUE"), "body text: {body}");
        assert_eq!(layout.blocks[1].line_count, 2);
    }

    #[test]
    fn bar_chart_values_recovered_within_tolerance() {
        let img = chart_image();
        let decoded = decode_image(&to_ppm(&img)).expect("P6 PPM decodes");
        let chart = extract_bar_chart(&decoded, Some(100.0), Some(&["A", "B", "C", "D"]))
            .expect("bar chart extracted");
        assert_eq!(chart.bars.len(), 4);
        // Tallest bar is 80px scaled to axis max 100, so recovered
        // values are value/80*100; check ratios against truth.
        let truth = [20.0, 50.0, 80.0, 35.0];
        for (bar, t) in chart.bars.iter().zip(truth) {
            let expected = t / 80.0 * 100.0;
            assert!(
                (bar.value - expected).abs() <= 1.5,
                "{}: got {} expected {expected}",
                bar.label,
                bar.value
            );
        }
        assert_eq!(chart.bars[2].label, "C");
        assert!(chart.axis_y.is_some());
        // Pixel-unit mode: heights exact.
        let px = extract_bar_chart(&decoded, None, None).expect("pixel chart");
        assert_eq!(px.bars[2].value, 80.0);
        assert_eq!(px.bars[0].value, 20.0);
    }

    #[test]
    fn chart_series_from_structured_text() {
        let chart = chart_series_from_text("apples | ##### 25\npears | ########## 50\n")
            .expect("ascii chart");
        assert_eq!(
            chart.series(),
            vec![("apples".into(), 25.0), ("pears".into(), 50.0)]
        );
        assert_eq!(chart.source, "chart-text");
    }

    #[test]
    fn table_text_numerics_exact_and_calculator_verified() {
        let table = extract_table_text("name,score,price\nAlice,90,\"$1,200.50\"\nBob,75,300.25\n")
            .expect("csv table");
        assert_eq!(table.headers, vec!["name", "score", "price"]);
        let score = table.columns.iter().find(|c| c.header == "score").unwrap();
        assert_eq!(score.sum.exact, Rational::new(165, 1));
        assert_eq!(score.mean.unwrap().exact, Rational::new(165, 2));
        assert!(score.calc_verified, "expression {}", score.expression);
        let price = table.columns.iter().find(|c| c.header == "price").unwrap();
        assert_eq!(price.sum.exact, Rational::new(150075, 100));
        assert!(price.calc_verified);
        assert!(table
            .grounding_lines()
            .iter()
            .any(|l| l.contains("score sum = 165") && l.contains("verified")));
    }

    #[test]
    fn table_image_grid_numerics_exact() {
        let img = table_image();
        let decoded = decode_image(&to_ppm(&img)).expect("P6 PPM decodes");
        let table = extract_table_image(&decoded).expect("grid table extracted");
        assert_eq!(table.source, "table-image-grid");
        assert_eq!(table.headers.len(), 2);
        assert_eq!(table.rows.len(), 2);
        let numeric: Vec<f64> = table.numeric_cells.iter().map(|c| c.value).collect();
        assert!(numeric.contains(&90.0), "cells: {:?}", table.numeric_cells);
        assert!(numeric.contains(&75.0), "cells: {:?}", table.numeric_cells);
        let sum = table.column_sum(1).expect("score column sum");
        assert_eq!(sum.exact, Rational::new(165, 1));
    }

    #[test]
    fn tiny_encoder_latent_norm_determinism_and_resident() {
        let img = document_image();
        let enc = TinyImageEncoder::default_768();
        let a = enc.encode(&img);
        let b = TinyImageEncoder::default_768().encode(&img);
        assert_eq!(a.len(), 768);
        assert_eq!(a, b, "deterministic across constructions");
        let norm = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm {norm}");
        // A different image gives a different latent.
        let other = enc.encode(&chart_image());
        let cos: f32 = a.iter().zip(&other).map(|(x, y)| x * y).sum();
        assert!(cos < 0.999, "cosine {cos}");
        // Exact resident bytes: struct + 768*768 i8 codes, < 1 MiB.
        assert_eq!(
            enc.resident_bytes(),
            std::mem::size_of::<TinyImageEncoder>() + 768 * ENCODER_FEATURES
        );
        assert_eq!(enc.resident_bytes(), encoder_resident_bytes(768));
        assert!(enc.resident_bytes() < 1024 * 1024);
        eprintln!(
            "multimodal_tiny encoder resident_bytes={} (dim 768), module resident_bytes={}",
            enc.resident_bytes(),
            resident_bytes()
        );
        // Tiny-core dim and cap behaviour.
        assert_eq!(encode_image(&img, 64).unwrap().len(), 64);
        assert!(encode_image(&img, ENCODER_MAX_DIM + 1).is_none());
        assert!(encode_image(&img, 0).is_none());
    }

    #[test]
    fn reasoning_anchor_matches_core_dim() {
        let core = crate::reasoning_core::ReasoningCore::new(
            crate::reasoning_core::ReasoningConfig::tiny(),
        );
        let anchor = reasoning_anchor(&chart_image(), &core);
        assert_eq!(anchor.len(), core.config.dim);
        let norm = anchor.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        // Anchor is directly consumable by the core.
        let out = core.reason(
            &anchor,
            crate::reasoning_core::ReasoningPreset::Off,
            None,
            &[],
        );
        assert_eq!(out.latent.len(), core.config.dim);
    }

    #[test]
    fn understand_document_combines_blocks_tables_charts_latent() {
        let doc =
            understand_document_bytes(&to_ppm(&document_image())).expect("document understood");
        assert_eq!(doc.layout.blocks.len(), 4);
        assert_eq!(doc.tables.len(), 1);
        assert_eq!(
            doc.tables[0].column_sum(1).unwrap().exact,
            Rational::new(165, 1)
        );
        assert_eq!(doc.charts.len(), 1);
        assert_eq!(doc.charts[0].bars.len(), 4);
        assert_eq!(doc.latent.len(), 768);
        assert!(doc.encoder_resident_bytes < 1024 * 1024);
    }
    #[test]
    fn empty_and_short_images_do_not_panic() {
        for img in [
            Image { width: 0, height: 0, rgb: vec![] },
            Image { width: 0, height: 5, rgb: vec![] },
            Image { width: 5, height: 0, rgb: vec![] },
            Image { width: 10, height: 10, rgb: vec![[0, 0, 0]; 3] },
            Image { width: usize::MAX, height: 2, rgb: vec![[0, 0, 0]] },
            Image { width: 1, height: 1, rgb: vec![[10, 20, 30]] },
        ] {
            let _ = ink_mask(&img);
            let cropped = crop(&img, 0, 0, 4, 4, 2);
            assert_eq!(cropped.rgb.len(), cropped.width * cropped.height);
            let layout = analyze_document_layout(&img);
            assert!(layout.blocks.is_empty() || img.width == 1);
            assert!(extract_bar_chart(&img, None, None).is_none());
            assert!(extract_table_image(&img).is_none());
            let feat = downsample_features(&img);
            assert_eq!(feat.len(), ENCODER_FEATURES);
            assert!(feat.iter().all(|v| v.is_finite()));
            let understanding = understand_document(&img);
            assert_eq!(understanding.latent.len(), 768);
        }
        // Absurd crop request is capped, not an overflow/giant alloc.
        let img = blank(8, 8);
        let cropped = crop(&img, 0, 0, usize::MAX, usize::MAX, usize::MAX);
        assert!(cropped.width <= 8192 && cropped.height <= 8192);
    }

    #[test]
    fn percent_cells_are_fractions() {
        let table = extract_table_rows(
            vec!["item".into(), "share".into()],
            vec![
                vec!["a".into(), "50%".into()],
                vec!["b".into(), "25%".into()],
                vec!["c".into(), "-10%".into()],
            ],
        )
        .expect("table");
        let values: Vec<f64> = table.numeric_cells.iter().map(|c| c.value).collect();
        assert_eq!(values, vec![0.5, 0.25, -0.1]);
        let exact = table.numeric_cells[0].exact.expect("exact rational");
        assert_eq!((exact.num, exact.den), (1, 2));
        let sum = table.column_sum(1).expect("column sum");
        assert!((sum.value - 0.65).abs() < 1e-12, "sum={}", sum.value);
        let col = table.columns.iter().find(|c| c.col == 1).unwrap();
        assert!(col.calc_verified, "expression={}", col.expression);
    }

}
