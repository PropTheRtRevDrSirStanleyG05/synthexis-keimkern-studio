use crate::sandbox::{CheckKind, CheckPhase, CheckReport};
use crate::training::{self, AutoLearnQualityReport, SeededContextModel};
use std::path::Path;
use std::time::{Duration, Instant};

pub const IDLE_DELAY: Duration = Duration::from_secs(10);
const MAX_EVIDENCE_BYTES: usize = 1024 * 1024;

/// QA categories accepted by the Auto-Learn evidence gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QaEvidenceKind {
    Compiler,
    Linter,
    Test,
    HeadlessBrowser,
}

impl QaEvidenceKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compiler => "compiler/type-check",
            Self::Linter => "linter",
            Self::Test => "test suite",
            Self::HeadlessBrowser => "headless-browser QA",
        }
    }

    fn discriminator(self) -> u64 {
        match self {
            Self::Compiler => 0x434f_4d50_494c_4552,
            Self::Linter => 0x4c49_4e54_4552_0001,
            Self::Test => 0x5445_5354_0000_0001,
            Self::HeadlessBrowser => 0x4252_4f57_5345_5201,
        }
    }
}

/// Proof material from a completed, successful, bounded runner invocation. Its constructor is
/// intentionally crate-private so only an in-process runner adapter can issue it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifiedQaEvidence {
    kind: QaEvidenceKind,
    fingerprint: u64,
}

impl VerifiedQaEvidence {
    pub fn from_isolated_check(report: &CheckReport) -> Option<Self> {
        if !report.success
            || report.phase != CheckPhase::CompilerCheck
            || report.exit_code != Some(0)
            || report.timed_out
            || report.output_truncated
        {
            return None;
        }
        let project_fingerprint = report.project_fingerprint?;
        let kind = match report.kind {
            CheckKind::CargoRust | CheckKind::TypeScript => QaEvidenceKind::Compiler,
            CheckKind::CargoClippy => QaEvidenceKind::Linter,
            CheckKind::CargoTest => QaEvidenceKind::Test,
            CheckKind::HeadlessBrowser => return None,
        };
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&kind.discriminator().to_le_bytes());
        bytes.extend_from_slice(&project_fingerprint.to_le_bytes());
        bytes.extend_from_slice(report.command_summary.as_bytes());
        bytes.extend_from_slice(&report.exit_code.unwrap_or_default().to_le_bytes());
        bytes.extend_from_slice(report.stdout.as_bytes());
        bytes.extend_from_slice(report.stderr.as_bytes());
        Self::from_runner_result(kind, true, true, &bytes)
    }

    /// Browser evidence requires the browser runner's private, fresh namespace attestation.
    pub fn from_browser_report(report: &crate::sandbox::BrowserQaReport) -> Option<Self> {
        let fingerprint_material = report.evidence_material()?;
        Self::from_runner_result(
            QaEvidenceKind::HeadlessBrowser,
            true,
            true,
            &fingerprint_material,
        )
    }

    /// In-process runner adapters provide proof material only after successful, bounded execution.
    pub(crate) fn from_runner_result(
        kind: QaEvidenceKind,
        succeeded: bool,
        isolated_and_bounded: bool,
        fingerprint_material: &[u8],
    ) -> Option<Self> {
        if !succeeded
            || !isolated_and_bounded
            || fingerprint_material.is_empty()
            || fingerprint_material.len() > MAX_EVIDENCE_BYTES
        {
            return None;
        }
        Some(Self {
            kind,
            fingerprint: stable_fingerprint(fingerprint_material),
        })
    }

    pub fn kind(self) -> QaEvidenceKind {
        self.kind
    }

    fn fingerprint(self) -> u64 {
        self.fingerprint
    }
}

#[derive(Debug, Clone)]
pub struct AutoLearnRun {
    pub candidate_model: SeededContextModel,
    pub quality: AutoLearnQualityReport,
}

/// Construct one isolated seed-only candidate from verified positive QA evidence, then compare it
/// with the active model on the separate held-out regression corpus. The candidate is never saved
/// here and cannot mutate the user's project or active model.
pub fn evaluate_candidate(
    regression_corpus: &Path,
    active_model: &SeededContextModel,
    evidence: VerifiedQaEvidence,
) -> Result<AutoLearnRun, String> {
    let candidate_model = candidate_from_evidence(active_model, evidence);
    let quality = training::evaluate_seed_candidate_on_regression_set(
        regression_corpus,
        active_model,
        &candidate_model,
    )?;
    Ok(AutoLearnRun {
        candidate_model,
        quality,
    })
}

fn candidate_from_evidence(
    active_model: &SeededContextModel,
    evidence: VerifiedQaEvidence,
) -> SeededContextModel {
    let mixed = mix64(active_model.seed ^ evidence.fingerprint() ^ evidence.kind().discriminator());
    let bit = (mixed % u64::BITS as u64) as u32;
    SeededContextModel {
        seed: active_model.seed ^ (1_u64 << bit),
        ..active_model.clone()
    }
}

pub fn idle_delay_elapsed(last_interaction: Instant, now: Instant) -> bool {
    now.saturating_duration_since(last_interaction) > IDLE_DELAY
}

fn stable_fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn mix64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::{CheckPhase, CheckReport};
    use std::time::Duration;

    fn positive_cargo_report() -> CheckReport {
        CheckReport {
            kind: CheckKind::CargoTest,
            phase: CheckPhase::CompilerCheck,
            success: true,
            exit_code: Some(0),
            process_status: "exit status: 0".into(),
            timed_out: false,
            stdout: "test result: ok".into(),
            stderr: String::new(),
            output_truncated: false,
            copied_files: 3,
            copied_bytes: 128,
            omitted_symlinks: 0,
            patch_applied_to_copy: true,
            elapsed_ms: 42,
            command_summary: "cargo test --offline (isolated copy)".into(),
            project_fingerprint: Some(0x1234),
        }
    }

    #[test]
    fn idle_gate_requires_strictly_more_than_ten_seconds() {
        let last = Instant::now();
        assert!(!idle_delay_elapsed(last, last + Duration::from_secs(10)));
        assert!(idle_delay_elapsed(
            last,
            last + Duration::from_secs(10) + Duration::from_millis(1)
        ));
    }

    #[test]
    fn only_completed_positive_isolated_reports_become_evidence() {
        let report = positive_cargo_report();
        let evidence = VerifiedQaEvidence::from_isolated_check(&report).unwrap();
        assert_eq!(evidence.kind(), QaEvidenceKind::Test);

        let mut failed = report.clone();
        failed.success = false;
        failed.exit_code = Some(1);
        assert!(VerifiedQaEvidence::from_isolated_check(&failed).is_none());

        let mut timed_out = report.clone();
        timed_out.timed_out = true;
        assert!(VerifiedQaEvidence::from_isolated_check(&timed_out).is_none());

        let mut truncated = report.clone();
        truncated.output_truncated = true;
        assert!(VerifiedQaEvidence::from_isolated_check(&truncated).is_none());

        let mut no_snapshot = report;
        no_snapshot.project_fingerprint = None;
        assert!(VerifiedQaEvidence::from_isolated_check(&no_snapshot).is_none());
    }

    #[test]
    fn future_runner_interface_rejects_failed_or_unbounded_evidence() {
        assert!(VerifiedQaEvidence::from_runner_result(
            QaEvidenceKind::HeadlessBrowser,
            false,
            true,
            b"scenario/project/result"
        )
        .is_none());
        assert!(VerifiedQaEvidence::from_runner_result(
            QaEvidenceKind::HeadlessBrowser,
            true,
            false,
            b"scenario/project/result"
        )
        .is_none());
    }
}
