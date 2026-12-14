//! Provenance / license dashboard data layer + egui panel.
//!
//! Reads the real seedify-library artifacts when present:
//! - `manifest.jsonl` (one row per seedify attempt; duplicates exist —
//!   failed attempts followed by a success — so the dashboard keeps
//!   the LAST row per model name and counts superseded rows),
//! - `enumeration.json` (candidate universe: verdict/license/heretic),
//! - `prune-recommendation.json` (keep/prune lists + summary).
//! Missing optional files degrade to `None` sections, never errors;
//! a missing manifest is an error (it is the dashboard's subject).
//!
//! License flags are surfaced, not adjudicated: unknown heretic
//! status, "(verify)" licenses, gated terms, and revenue caps are
//! listed per model so a human decides. The dashboard never claims a
//! license is cleared.
//!
//! Standalone module (serde/serde_json/eframe only); lib.rs
//! registration deferred while parallel rounds edit it — see
//! update_channel.rs header. `examples/library_ops_demo.rs` includes
//! this file directly.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProvenanceRow {
    pub name: String,
    pub family: String,
    pub status: String,
    pub source_repo: String,
    pub source_file: String,
    pub license: String,
    /// "yes …" / "unknown" / "" as recorded; never inferred.
    pub heretic: String,
    pub role: String,
    pub params_b: Option<f64>,
    pub bits_per_weight: Option<f64>,
    pub seed_bytes: Option<u64>,
    pub cosine: Option<f64>,
    pub mse: Option<f64>,
    pub seed_file: String,
    /// Enumeration verdict (PASS/CONDITIONAL/…) when joined.
    pub enumeration_verdict: Option<String>,
    /// "keep" / "prune" from the prune recommendation, when joined.
    pub prune: Option<String>,
    pub flags: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DashboardSummary {
    pub manifest_rows: usize,
    pub models: usize,
    pub superseded_rows: usize,
    pub by_status: BTreeMap<String, usize>,
    pub by_license: BTreeMap<String, usize>,
    pub heretic_yes: usize,
    pub heretic_unknown: usize,
    pub total_seed_bytes: u64,
    /// Seed-byte-weighted mean cosine over rows that have both.
    pub weighted_cosine: Option<f64>,
    pub enumeration_total: Option<usize>,
    pub enumeration_by_verdict: BTreeMap<String, usize>,
    pub prune_keep: Option<usize>,
    pub prune_prune: Option<usize>,
    pub flagged_models: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Dashboard {
    pub rows: Vec<ProvenanceRow>,
    pub summary: DashboardSummary,
}

fn s(v: &serde_json::Value, key: &str) -> String {
    v.get(key)
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string()
}
fn f(v: &serde_json::Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}
fn u(v: &serde_json::Value, key: &str) -> Option<u64> {
    v.get(key).and_then(|x| x.as_u64())
}

/// License/provenance flags for one row. Surfacing only.
pub fn flags_for(license: &str, heretic: &str, status: &str) -> Vec<String> {
    let mut flags = Vec::new();
    let lic = license.to_lowercase();
    if license.trim().is_empty() {
        flags.push("missing license".into());
    }
    if lic.contains("verify") {
        flags.push("license marked (verify) — not confirmed".into());
    }
    if lic.contains("gated") {
        flags.push("gated terms".into());
    }
    if lic.contains("$10m") || lic.contains("revenue") {
        flags.push("revenue cap in license — disclose on flagship cards".into());
    }
    if lic.contains("gemma") {
        flags.push("Gemma Terms (not OSI; use restrictions travel)".into());
    }
    let h = heretic.trim().to_lowercase();
    if h == "unknown" || h.is_empty() {
        flags.push("heretic status unknown".into());
    }
    if status.starts_with("failed") {
        flags.push("seedify failed — no artifact".into());
    }
    flags
}

pub fn load_dashboard(
    manifest_path: &Path,
    enumeration_path: Option<&Path>,
    prune_path: Option<&Path>,
) -> Result<Dashboard, String> {
    let text = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    // Last row per name wins (failed attempts precede successes).
    let mut by_name: BTreeMap<String, ProvenanceRow> = BTreeMap::new();
    let mut manifest_rows = 0usize;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("manifest line: {e}"))?;
        manifest_rows += 1;
        let row = ProvenanceRow {
            name: s(&v, "name"),
            family: s(&v, "family"),
            status: s(&v, "status"),
            source_repo: s(&v, "source_repo"),
            source_file: s(&v, "source_file"),
            license: s(&v, "license"),
            heretic: s(&v, "heretic"),
            role: s(&v, "role"),
            params_b: f(&v, "params_b"),
            bits_per_weight: f(&v, "bits_per_weight"),
            seed_bytes: u(&v, "seed_bytes"),
            cosine: f(&v, "cosine"),
            mse: f(&v, "mse"),
            seed_file: s(&v, "seed_file"),
            ..Default::default()
        };
        by_name.insert(row.name.clone(), row);
    }

    let mut summary = DashboardSummary {
        manifest_rows,
        models: by_name.len(),
        superseded_rows: manifest_rows - by_name.len(),
        ..Default::default()
    };

    // Enumeration join (optional): verdict by name; also fills
    // license/heretic only where the manifest left them empty.
    if let Some(path) = enumeration_path {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(serde_json::Value::Array(items)) = serde_json::from_str(&text) {
                summary.enumeration_total = Some(items.len());
                for item in &items {
                    *summary
                        .enumeration_by_verdict
                        .entry(s(item, "verdict"))
                        .or_insert(0) += 1;
                    if let Some(row) = by_name.get_mut(&s(item, "name")) {
                        row.enumeration_verdict = Some(s(item, "verdict"));
                        if row.license.is_empty() {
                            row.license = s(item, "license");
                        }
                        if row.heretic.is_empty() {
                            row.heretic = s(item, "heretic");
                        }
                    }
                }
            }
        }
    }

    // Prune join (optional): keep/prune name lists.
    if let Some(path) = prune_path {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                for (key, label) in [("keep", "keep"), ("prune", "prune")] {
                    if let Some(items) = v.get(key).and_then(|x| x.as_array()) {
                        match label {
                            "keep" => summary.prune_keep = Some(items.len()),
                            _ => summary.prune_prune = Some(items.len()),
                        }
                        for item in items {
                            // Entries are objects with "name" or bare strings.
                            let name = item
                                .as_str()
                                .map(|x| x.to_string())
                                .unwrap_or_else(|| s(item, "name"));
                            if let Some(row) = by_name.get_mut(&name) {
                                row.prune = Some(label.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    let mut rows: Vec<ProvenanceRow> = by_name.into_values().collect();
    rows.sort_by(|a, b| {
        b.seed_bytes
            .unwrap_or(0)
            .cmp(&a.seed_bytes.unwrap_or(0))
            .then_with(|| a.name.cmp(&b.name))
    });
    let (mut cos_num, mut cos_den) = (0f64, 0f64);
    for row in &mut rows {
        row.flags = flags_for(&row.license, &row.heretic, &row.status);
        *summary.by_status.entry(row.status.clone()).or_insert(0) += 1;
        *summary.by_license.entry(row.license.clone()).or_insert(0) += 1;
        let h = row.heretic.trim().to_lowercase();
        if h.starts_with("yes") {
            summary.heretic_yes += 1;
        } else if h == "unknown" || h.is_empty() {
            summary.heretic_unknown += 1;
        }
        if let Some(b) = row.seed_bytes {
            summary.total_seed_bytes += b;
            if let Some(c) = row.cosine {
                cos_num += c * b as f64;
                cos_den += b as f64;
            }
        }
        if !row.flags.is_empty() {
            summary.flagged_models += 1;
        }
    }
    summary.weighted_cosine = if cos_den > 0.0 {
        Some(cos_num / cos_den)
    } else {
        None
    };
    Ok(Dashboard { rows, summary })
}

impl Dashboard {
    pub fn export_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
    pub fn export_markdown(&self) -> String {
        let s = &self.summary;
        let mut out = String::new();
        out.push_str("# KeimKern library provenance / license report\n\n");
        out.push_str(&format!(
            "- Manifest rows: {} ({} models, {} superseded attempts)\n\
             - Total seed bytes: {:.2} GB\n\
             - Heretic: {} yes, {} unknown\n\
             - Flagged models: {}\n",
            s.manifest_rows,
            s.models,
            s.superseded_rows,
            s.total_seed_bytes as f64 / 1e9,
            s.heretic_yes,
            s.heretic_unknown,
            s.flagged_models
        ));
        if let Some(c) = s.weighted_cosine {
            out.push_str(&format!("- Seed-byte-weighted cosine: {c:.4}\n"));
        }
        if let Some(n) = s.enumeration_total {
            out.push_str(&format!(
                "- Enumeration candidates: {n} {:?}\n",
                s.enumeration_by_verdict
            ));
        }
        if let (Some(k), Some(p)) = (s.prune_keep, s.prune_prune) {
            out.push_str(&format!("- Prune recommendation: keep {k}, prune {p}\n"));
        }
        out.push_str("\n| Model | Status | Source | License | Heretic | bpw | Seed MB | Cosine | Prune | Flags |\n");
        out.push_str("|---|---|---|---|---|---|---|---|---|---|\n");
        for r in &self.rows {
            out.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                r.name,
                r.status,
                r.source_repo,
                r.license,
                if r.heretic.is_empty() {
                    "—"
                } else {
                    &r.heretic
                },
                r.bits_per_weight
                    .map(|x| format!("{x:.3}"))
                    .unwrap_or_else(|| "—".into()),
                r.seed_bytes
                    .map(|x| format!("{:.1}", x as f64 / 1e6))
                    .unwrap_or_else(|| "—".into()),
                r.cosine
                    .map(|x| format!("{x:.4}"))
                    .unwrap_or_else(|| "—".into()),
                r.prune.as_deref().unwrap_or("—"),
                r.flags.join("; "),
            ));
        }
        out.push_str(
            "\nFlags surface questions for a human; this report does not clear any license.\n",
        );
        out
    }
}

// ------------------------------------------------------------ GUI panel
pub struct ProvenancePanelState {
    pub library_dir: String,
    pub dashboard: Option<Dashboard>,
    pub status: String,
    pub export_path: String,
}
impl Default for ProvenancePanelState {
    fn default() -> Self {
        ProvenancePanelState {
            library_dir: format!(
                "{}/workspace/seedify-library",
                std::env::var("HOME").unwrap_or_default()
            ),
            dashboard: None,
            status: String::new(),
            export_path: "provenance-report.md".into(),
        }
    }
}

/// Standalone egui panel: load manifest (+ enumeration/prune when
/// present in the same directory), browse rows, export report.
pub fn provenance_panel(ui: &mut eframe::egui::Ui, state: &mut ProvenancePanelState) {
    ui.heading("Library provenance / licenses");
    ui.horizontal(|ui| {
        ui.label("Library dir:");
        ui.text_edit_singleline(&mut state.library_dir);
        if ui.button("Load").clicked() {
            let dir = Path::new(&state.library_dir);
            match load_dashboard(
                &dir.join("manifest.jsonl"),
                Some(&dir.join("enumeration.json")),
                Some(&dir.join("prune-recommendation.json")),
            ) {
                Ok(d) => {
                    state.status = format!(
                        "{} models, {:.2} GB seeds, {} flagged",
                        d.summary.models,
                        d.summary.total_seed_bytes as f64 / 1e9,
                        d.summary.flagged_models
                    );
                    state.dashboard = Some(d);
                }
                Err(e) => state.status = e,
            }
        }
    });
    if !state.status.is_empty() {
        ui.small(&state.status);
    }
    if let Some(d) = &state.dashboard {
        ui.horizontal(|ui| {
            ui.label("Export to:");
            ui.text_edit_singleline(&mut state.export_path);
            if ui.button("Export markdown").clicked() {
                state.status = match std::fs::write(&state.export_path, d.export_markdown()) {
                    Ok(()) => format!("wrote {}", state.export_path),
                    Err(e) => format!("export failed: {e}"),
                };
            }
            if ui.button("Export JSON").clicked() {
                let p = format!("{}.json", state.export_path);
                state.status = match std::fs::write(&p, d.export_json()) {
                    Ok(()) => format!("wrote {p}"),
                    Err(e) => format!("export failed: {e}"),
                };
            }
        });
        eframe::egui::ScrollArea::vertical()
            .max_height(420.0)
            .show(ui, |ui| {
                eframe::egui::Grid::new("provenance_grid")
                    .striped(true)
                    .show(ui, |ui| {
                        for h in [
                            "Model", "Status", "License", "Heretic", "bpw", "Seed MB", "Cosine",
                            "Flags",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for r in &d.rows {
                            ui.label(&r.name);
                            ui.label(&r.status);
                            ui.label(&r.license);
                            ui.label(if r.heretic.is_empty() {
                                "—"
                            } else {
                                &r.heretic
                            });
                            ui.label(
                                r.bits_per_weight
                                    .map(|x| format!("{x:.2}"))
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.label(
                                r.seed_bytes
                                    .map(|x| format!("{:.0}", x as f64 / 1e6))
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.label(
                                r.cosine
                                    .map(|x| format!("{x:.4}"))
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.small(r.flags.join("; "));
                            ui.end_row();
                        }
                    });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_dir() -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let d = std::env::temp_dir().join(format!("keim-prov-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // Duplicate name: failed attempt then success (real manifest shape).
        std::fs::write(
            d.join("manifest.jsonl"),
            concat!(
                "{\"name\":\"Gemma 3 270M\",\"family\":\"Gemma\",\"status\":\"failed\",\"license\":\"Gemma Terms (gated)\",\"heretic\":\"yes\",\"source_repo\":\"x/y\"}\n",
                "{\"name\":\"Gemma 3 270M\",\"family\":\"Gemma\",\"status\":\"seedified\",\"license\":\"Gemma Terms (gated)\",\"heretic\":\"yes\",\"source_repo\":\"x/y\",\"bits_per_weight\":3.003,\"seed_bytes\":100641937,\"cosine\":0.9999}\n",
                "{\"name\":\"LFM2.5-350M\",\"family\":\"LFM\",\"status\":\"seedified\",\"license\":\"LFM Open License v1.0 ($10M cap)\",\"heretic\":\"unknown\",\"source_repo\":\"LiquidAI/z\",\"bits_per_weight\":3.003,\"seed_bytes\":133046734,\"cosine\":0.9286}\n",
                "{\"name\":\"BitNet b1.58 2B4T\",\"family\":\"BitNet\",\"status\":\"native-seeded\",\"license\":\"MIT\",\"source_repo\":\"microsoft/bitnet\",\"seed_bytes\":980398658}\n",
            ),
        )
        .unwrap();
        std::fs::write(
            d.join("enumeration.json"),
            "[{\"name\":\"LFM2.5-350M\",\"verdict\":\"PASS\",\"license\":\"LFM\",\"heretic\":\"unknown\"},{\"name\":\"Other\",\"verdict\":\"FAIL\"}]",
        )
        .unwrap();
        std::fs::write(
            d.join("prune-recommendation.json"),
            "{\"keep\":[{\"name\":\"LFM2.5-350M\"}],\"prune\":[{\"name\":\"Other\"}]}",
        )
        .unwrap();
        d
    }

    #[test]
    fn dedupes_attempts_joins_and_flags() {
        let d = fixture_dir();
        let dash = load_dashboard(
            &d.join("manifest.jsonl"),
            Some(&d.join("enumeration.json")),
            Some(&d.join("prune-recommendation.json")),
        )
        .unwrap();
        assert_eq!(dash.summary.manifest_rows, 4);
        assert_eq!(dash.summary.models, 3);
        assert_eq!(dash.summary.superseded_rows, 1);
        let gemma = dash.rows.iter().find(|r| r.name == "Gemma 3 270M").unwrap();
        assert_eq!(gemma.status, "seedified", "last row wins");
        assert!(gemma.flags.iter().any(|f| f.contains("gated")));
        assert!(gemma.flags.iter().any(|f| f.contains("Gemma Terms")));
        let lfm = dash.rows.iter().find(|r| r.name == "LFM2.5-350M").unwrap();
        assert_eq!(lfm.enumeration_verdict.as_deref(), Some("PASS"));
        assert_eq!(lfm.prune.as_deref(), Some("keep"));
        assert!(lfm.flags.iter().any(|f| f.contains("revenue cap")));
        assert!(lfm
            .flags
            .iter()
            .any(|f| f.contains("heretic status unknown")));
        assert_eq!(dash.summary.heretic_yes, 1);
        assert_eq!(dash.summary.enumeration_total, Some(2));
        assert_eq!(dash.summary.prune_keep, Some(1));
        assert_eq!(
            dash.summary.total_seed_bytes,
            100_641_937 + 133_046_734 + 980_398_658
        );
        // Weighted cosine excludes BitNet (no cosine recorded).
        let c = dash.summary.weighted_cosine.unwrap();
        assert!(c > 0.95 && c < 1.0, "{c}");
    }

    #[test]
    fn optional_files_may_be_absent_manifest_may_not() {
        let d = fixture_dir();
        let dash = load_dashboard(&d.join("manifest.jsonl"), None, None).unwrap();
        assert_eq!(dash.summary.enumeration_total, None);
        assert!(load_dashboard(&d.join("nope.jsonl"), None, None).is_err());
    }

    #[test]
    fn exports_carry_rows_and_disclaimer() {
        let d = fixture_dir();
        let dash = load_dashboard(&d.join("manifest.jsonl"), None, None).unwrap();
        let md = dash.export_markdown();
        assert!(md.contains("LFM2.5-350M") && md.contains("does not clear any license"));
        let v: serde_json::Value = serde_json::from_str(&dash.export_json()).unwrap();
        assert_eq!(v["summary"]["models"], 3);
    }
}
