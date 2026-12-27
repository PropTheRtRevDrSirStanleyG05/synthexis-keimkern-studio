use crate::community_contributions::{BackendCategory, ContributionStore};
use crate::pseudo_ai_generation_learning::GenerationMemory;
use egui_37 as egui;

pub fn render_panel(ui: &mut egui::Ui, store: &mut ContributionStore, status: &mut String) {
    ui.heading("Community contributions");
    ui.label("Default-on means only fixed aggregate diagnostics are collected locally. Verified knowledge is never staged for sharing until you explicitly refresh the review queue, inspect records, and select them.");
    ui.small("Aggregate non-empty/empty/error counts are diagnostics only; they do not add knowledge to Pseudo-AI. Nothing is uploaded or published by this panel.");

    let mut enabled = store.is_enabled();
    if ui
        .checkbox(
            &mut enabled,
            "Enable local contribution staging (default: on)",
        )
        .changed()
    {
        store.set_enabled(enabled);
        *status = if enabled {
            "Local contribution staging is on. Counters remain local; knowledge records still require explicit review and selection.".into()
        } else {
            "Contribution staging is off; staged counters and review-queue records were cleared. The underlying Pseudo-AI memory was not changed.".into()
        };
        if let Err(error) = store.save_default() {
            *status =
                format!("Preference changed for this session but could not be saved: {error}");
        }
    }

    ui.separator();
    ui.heading("Aggregate diagnostics (not knowledge)");
    ui.small("Only fixed backend categories and outcome counts are included. These signals do not teach Pseudo-AI.");
    for backend in BackendCategory::ALL {
        let counts = store.counts_for(backend);
        ui.label(format!(
            "{} — non-empty {}, empty {}, errors {}",
            backend.label(),
            counts.nonempty,
            counts.empty,
            counts.error
        ));
    }

    let has_counts = BackendCategory::ALL
        .iter()
        .any(|backend| store.counts_for(*backend).total() > 0);
    if ui
        .add_enabled(
            enabled && has_counts,
            egui::Button::new("Export aggregate diagnostics locally"),
        )
        .clicked()
    {
        *status = match store.export_default() {
            Ok(path) => format!(
                "Wrote content-free diagnostic counts locally to {}.",
                path.display()
            ),
            Err(error) => format!("Could not export diagnostic counts: {error}"),
        };
    }

    ui.separator();
    ui.heading("Verified knowledge review queue");
    ui.small("Import reads the local verifier-approved Pseudo-AI memory only. New records start unchecked. Review the exact question, answer, source and verifier score, then add provenance, evidence (one source or test per line), and uncertainty/caveats. Select only records you want in a pack. Deleting a queued record does not delete it from the local Pseudo-AI memory.");
    let memory_path = crate::api::default_generation_memory_path();
    ui.small(format!("Local memory source: {}", memory_path.display()));
    if ui
        .add_enabled(
            enabled,
            egui::Button::new("Refresh queue from local verified memory"),
        )
        .clicked()
    {
        *status = match GenerationMemory::load(&memory_path) {
            Ok(memory) => {
                if memory.is_empty() {
                    "No verifier-approved generation records were found in the local memory file."
                        .into()
                } else {
                    let candidates = memory.verified_records();
                    let total = candidates.len();
                    let added = store.import_verified_records(&candidates);
                    let skipped = total.saturating_sub(added);
                    match store.save_default() {
                        Ok(()) => format!("Added {added} new record(s) to the local review queue; {skipped} were duplicates or outside queue limits. All new records are unchecked."),
                        Err(error) => format!("Added {added} record(s) for this session, but could not persist the queue: {error}"),
                    }
                }
            }
            Err(error) => format!("Could not read local verified memory: {error}"),
        };
    }

    let queued = store.knowledge_records().to_vec();
    if queued.is_empty() {
        ui.label("Review queue is empty. Refresh from local verified memory to inspect eligible records.");
    } else {
        ui.label(format!(
            "{} queued · {} selected",
            queued.len(),
            store.selected_knowledge_count()
        ));
        let mut selection_updates = Vec::new();
        let mut metadata_updates = Vec::new();
        let mut deletions = Vec::new();
        for (index, mut record) in queued.into_iter().enumerate() {
            ui.push_id(("knowledge-review", index), |ui| {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut record.selected, "Include in my local export").changed() {
                            selection_updates.push((index, record.selected));
                        }
                        if ui.button("Delete from queue").clicked() {
                            deletions.push(index);
                        }
                    });
                    ui.label(format!(
                        "Source: {} · verifier: {} · score: {:.3}",
                        record.source.as_str(),
                        crate::community_contributions::KNOWLEDGE_VERIFIER_ID,
                        record.verifier_score
                    ));
                    ui.label("Exact question:");
                    let mut question = record.question.clone();
                    ui.add(
                        egui::TextEdit::multiline(&mut question)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .interactive(false),
                    );
                    ui.label("Exact answer:");
                    let mut answer = record.answer.clone();
                    ui.add(
                        egui::TextEdit::multiline(&mut answer)
                            .desired_rows(4)
                            .desired_width(f32::INFINITY)
                            .interactive(false),
                    );
                    ui.label("Provenance (required):");
                    ui.add(
                        egui::TextEdit::multiline(&mut record.provenance)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("How this record was produced/reviewed; do not include private account details"),
                    );
                    ui.label("Evidence (required; one citation, source path, or executable test per line):");
                    ui.add(
                        egui::TextEdit::multiline(&mut record.evidence)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text("https://… or src/module.rs::test_name"),
                    );
                    ui.label("Caveats and uncertainty (required):");
                    ui.add(
                        egui::TextEdit::multiline(&mut record.caveats)
                            .desired_rows(2)
                            .desired_width(f32::INFINITY)
                            .hint_text("What remains uncertain, limited, or context-dependent?"),
                    );
                    if record.provenance != store.knowledge_records()[index].provenance
                        || record.evidence != store.knowledge_records()[index].evidence
                        || record.caveats != store.knowledge_records()[index].caveats
                    {
                        metadata_updates.push((
                            index,
                            record.provenance.clone(),
                            record.evidence.clone(),
                            record.caveats.clone(),
                        ));
                    }
                });
            });
        }

        let mut changed = false;
        for (index, provenance, evidence, caveats) in metadata_updates {
            changed |= store.set_knowledge_metadata(index, provenance, evidence, caveats);
        }
        for (index, selected) in selection_updates {
            changed |= store.set_knowledge_selected(index, selected);
        }
        deletions.sort_unstable();
        deletions.dedup();
        for index in deletions.into_iter().rev() {
            changed |= store.delete_knowledge_record(index);
        }
        if changed {
            *status = match store.save_default() {
                Ok(()) => "Review selections/queue changes saved locally.".into(),
                Err(error) => format!(
                    "Review changes are active for this session but could not be saved: {error}"
                ),
            };
        }
    }

    let selected = store.selected_knowledge_count();
    if ui
        .add_enabled(
            enabled && selected > 0,
            egui::Button::new(format!(
                "Export {selected} selected knowledge record(s) locally"
            )),
        )
        .clicked()
    {
        *status = match store.export_selected_knowledge_default() {
            Ok(path) => format!("Wrote only the {selected} selected record(s) to {}. This file stays local; no PR, upload, or publication was started.", path.display()),
            Err(error) => format!("Could not export selected knowledge records: {error}"),
        };
    }
    ui.small("The exported knowledge pack contains only the records you selected, with exact text, source, and verifier provenance. It excludes the full memory snapshot, unselected queue entries, model names, paths, checkpoints, and account/device identifiers.");
    ui.small("To contribute, inspect the exported JSON and follow docs/community-contribution-prs.md to add it to a user-submitted PR. The app does not submit PRs or send files.");
    ui.label(status.as_str());
}
