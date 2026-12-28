use serde::{Deserialize, Serialize};
use std::{
    fs, io,
    path::{Component, Path, PathBuf},
};

const VERSION: u32 = 1;
const MAX_BYTES: u64 = 256 * 1024;
const MAX_ITEMS: usize = 128;
const MAX_HANDOFF_CONSTRAINTS: usize = 256;
const MAX_TEXT: usize = 4096;
const STORE: &str = "memory.json";

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Invalid(&'static str),
    Corrupt(serde_json::Error),
}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Corrupt(e)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum EvidenceState {
    TestedAccepted,
    Stale,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct AcceptedPattern {
    pub id: String,
    pub summary: String,
    pub test_command: String,
    pub test_result: String,
    pub commit: String,
    pub content_fingerprint: String,
    pub state: EvidenceState,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileContract {
    pub path: String,
    pub invariants: Vec<String>,
    pub preconditions: Vec<String>,
    pub postconditions: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckEvidence {
    pub command: String,
    pub result: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HandoffCheckEvidence {
    pub command: String,
    pub result: String,
    pub evidence_id: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TypedHandoff {
    pub task_id: String,
    pub base_commit: String,
    pub goal: String,
    pub constraints: Vec<String>,
    pub changed_files: Vec<String>,
    pub verified_checks: Vec<HandoffCheckEvidence>,
    pub open_blocker: Option<String>,
    pub next_action: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PlanStep {
    pub id: String,
    pub description: String,
    pub depends_on: Vec<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct SliceIdentity {
    pub slice: String,
    pub worktree: String,
    pub branch: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReproductionProvenance {
    pub description: String,
    pub minimized: bool,
    pub source_fingerprint: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequirementEvidence {
    pub requirement: String,
    pub evidence: String,
    pub status: EvidenceConfidence,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum EvidenceConfidence {
    Verified,
    Inferred,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Checkpoint {
    pub id: String,
    pub base_commit: String,
    pub base_fingerprint: String,
    pub task_status: String,
    pub plan: Vec<PlanStep>,
    pub files: Vec<FileContract>,
    pub decisions: Vec<String>,
    pub completed: Vec<String>,
    pub pending: Vec<String>,
    pub checks: Vec<CheckEvidence>,
    pub slices: Vec<SliceIdentity>,
    pub reproduction: Option<ReproductionProvenance>,
    pub chosen_candidate: Option<String>,
    pub runtime_trace_hashes: Vec<String>,
    pub compatibility_canaries: Vec<CheckEvidence>,
    pub requirement_evidence: Vec<RequirementEvidence>,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct StoreData {
    version: u32,
    patterns: Vec<AcceptedPattern>,
    checkpoints: Vec<Checkpoint>,
    #[serde(default)]
    handoffs: Vec<TypedHandoff>,
}
impl Default for StoreData {
    fn default() -> Self {
        Self {
            version: VERSION,
            patterns: vec![],
            checkpoints: vec![],
            handoffs: vec![],
        }
    }
}

/// A store explicitly scoped to one canonical project root. Data remains in `<root>/.localloop/`.
pub struct ProjectMemory {
    root: PathBuf,
    dir: PathBuf,
    file: PathBuf,
}
impl ProjectMemory {
    pub fn open(project_root: impl AsRef<Path>) -> Result<Self, Error> {
        let root = fs::canonicalize(project_root)?;
        if !root.is_dir() {
            return Err(Error::Invalid("project root must be a directory"));
        }
        let dir = root.join(".localloop");
        if dir.exists() && fs::symlink_metadata(&dir)?.file_type().is_symlink() {
            return Err(Error::Invalid("memory directory is symlink"));
        }
        if !dir.exists() {
            fs::create_dir(&dir)?;
        }
        let dir = fs::canonicalize(&dir)?;
        if !dir.starts_with(&root) {
            return Err(Error::Invalid("memory directory escapes root"));
        }
        let file = dir.join(STORE);
        Ok(Self { root, dir, file })
    }
    pub fn project_root(&self) -> &Path {
        &self.root
    }
    fn load(&self) -> Result<StoreData, Error> {
        match fs::symlink_metadata(&self.file) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(StoreData::default()),
            Err(e) => Err(e.into()),
            Ok(m) if m.file_type().is_symlink() || !m.is_file() => {
                Err(Error::Invalid("store must be regular non-symlink file"))
            }
            Ok(m) if m.len() > MAX_BYTES => Err(Error::Invalid("store too large")),
            Ok(_) => {
                let bytes = fs::read(&self.file)?;
                let s: StoreData = serde_json::from_slice(&bytes)?;
                self.validate(&s)?;
                Ok(s)
            }
        }
    }
    fn validate(&self, s: &StoreData) -> Result<(), Error> {
        if s.version != VERSION {
            return Err(Error::Invalid("unsupported schema version"));
        }
        if s.patterns.len() > MAX_ITEMS
            || s.checkpoints.len() > MAX_ITEMS
            || s.handoffs.len() > MAX_ITEMS
        {
            return Err(Error::Invalid("item count exceeds limit"));
        }
        for p in &s.patterns {
            for x in [
                &p.id,
                &p.summary,
                &p.test_command,
                &p.test_result,
                &p.commit,
                &p.content_fingerprint,
            ] {
                text(x)?;
            }
        }
        let mut handoff_ids = std::collections::HashSet::new();
        for handoff in &s.handoffs {
            for x in [
                &handoff.task_id,
                &handoff.base_commit,
                &handoff.goal,
                &handoff.next_action,
            ] {
                text(x)?;
                if x.trim().is_empty() {
                    return Err(Error::Invalid("handoff required text is empty"));
                }
            }
            if !handoff_ids.insert(&handoff.task_id) {
                return Err(Error::Invalid("duplicate handoff task id"));
            }
            if handoff.constraints.len() > MAX_HANDOFF_CONSTRAINTS
                || handoff.changed_files.len() > MAX_ITEMS
                || handoff.verified_checks.len() > MAX_ITEMS
            {
                return Err(Error::Invalid("handoff item count exceeds limit"));
            }
            for constraint in &handoff.constraints {
                text(constraint)?;
                if constraint.trim().is_empty() {
                    return Err(Error::Invalid("handoff constraint is empty"));
                }
            }
            let mut changed_files = std::collections::HashSet::new();
            for path in &handoff.changed_files {
                valid_relative(path)?;
                let mut current = self.root.clone();
                for component in Path::new(path).components() {
                    if let Component::Normal(name) = component {
                        current.push(name);
                        if let Ok(metadata) = fs::symlink_metadata(&current) {
                            if metadata.file_type().is_symlink() {
                                return Err(Error::Invalid("handoff path crosses symlink"));
                            }
                        }
                    }
                }
                if path.contains('\\')
                    || path.contains(':')
                    || path.chars().any(char::is_control)
                    || !changed_files.insert(path)
                {
                    return Err(Error::Invalid(
                        "handoff changed-file path is invalid or duplicated",
                    ));
                }
            }
            for check in &handoff.verified_checks {
                for x in [&check.command, &check.result, &check.evidence_id] {
                    text(x)?;
                    if x.trim().is_empty() {
                        return Err(Error::Invalid("handoff check evidence is incomplete"));
                    }
                }
            }
            if let Some(blocker) = &handoff.open_blocker {
                text(blocker)?;
                if blocker.trim().is_empty() {
                    return Err(Error::Invalid("handoff blocker is empty"));
                }
            }
        }
        for c in &s.checkpoints {
            for x in [&c.id, &c.base_commit, &c.base_fingerprint, &c.task_status] {
                text(x)?;
            }
            for f in &c.files {
                valid_relative(&f.path)?;
                for clause in f
                    .invariants
                    .iter()
                    .chain(&f.preconditions)
                    .chain(&f.postconditions)
                {
                    text(clause)?;
                }
            }
            if c.plan.len() > MAX_ITEMS {
                return Err(Error::Invalid("plan step count exceeds limit"));
            }
            let mut ids = std::collections::HashSet::new();
            for step in &c.plan {
                text(&step.id)?;
                text(&step.description)?;
                if !ids.insert(&step.id) {
                    return Err(Error::Invalid("duplicate plan step id"));
                }
            }
            for step in &c.plan {
                for dep in &step.depends_on {
                    text(dep)?;
                    if !ids.contains(dep) || dep == &step.id {
                        return Err(Error::Invalid("invalid plan dependency"));
                    }
                }
            }
            let mut done = std::collections::HashSet::<String>::new();
            while done.len() < c.plan.len() {
                let before = done.len();
                for step in &c.plan {
                    if step.depends_on.iter().all(|d| done.contains(d)) {
                        done.insert(step.id.clone());
                    }
                }
                if done.len() == before {
                    return Err(Error::Invalid("cyclic plan dependency"));
                }
            }
            for x in c.decisions.iter().chain(&c.completed).chain(&c.pending) {
                text(x)?;
            }
            for x in c.checks.iter().chain(&c.compatibility_canaries) {
                text(&x.command)?;
                text(&x.result)?;
            }
            for slice in &c.slices {
                text(&slice.slice)?;
                text(&slice.worktree)?;
                text(&slice.branch)?;
            }
            if let Some(r) = &c.reproduction {
                text(&r.description)?;
                text(&r.source_fingerprint)?;
            }
            if let Some(candidate) = &c.chosen_candidate {
                text(candidate)?;
            }
            for hash in &c.runtime_trace_hashes {
                text(hash)?;
            }
            for row in &c.requirement_evidence {
                text(&row.requirement)?;
                text(&row.evidence)?;
            }
            if c.plan.iter().map(|s| 1 + s.depends_on.len()).sum::<usize>()
                + c.files.len()
                + c.decisions.len()
                + c.completed.len()
                + c.pending.len()
                + c.checks.len()
                + c.slices.len()
                + c.runtime_trace_hashes.len()
                + c.compatibility_canaries.len()
                + c.requirement_evidence.len()
                > MAX_ITEMS
            {
                return Err(Error::Invalid("checkpoint count exceeds limit"));
            }
        }
        Ok(())
    }
    fn save(&self, s: &StoreData) -> Result<(), Error> {
        self.validate(s)?;
        let bytes = serde_json::to_vec(s)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(Error::Invalid("store too large"));
        }
        // Recheck directory/file components immediately before writing.
        if fs::symlink_metadata(&self.dir)?.file_type().is_symlink() {
            return Err(Error::Invalid("memory directory is symlink"));
        }
        if let Ok(m) = fs::symlink_metadata(&self.file) {
            if m.file_type().is_symlink() || !m.is_file() {
                return Err(Error::Invalid("store must be regular non-symlink file"));
            }
        }
        crate::atomic_file::write_atomic(&self.file, &bytes)?;
        Ok(())
    }
    /// Explicit opt-in operation; no chat-derived data is accepted by this API.
    pub fn accept_pattern(&self, mut pattern: AcceptedPattern) -> Result<(), Error> {
        text(&pattern.summary)?;
        text(&pattern.test_command)?;
        text(&pattern.test_result)?;
        text(&pattern.commit)?;
        text(&pattern.content_fingerprint)?;
        if pattern.test_command.trim().is_empty()
            || pattern.test_result.trim().is_empty()
            || pattern.commit.trim().is_empty()
            || pattern.content_fingerprint.trim().is_empty()
        {
            return Err(Error::Invalid(
                "test command/result and repo evidence are required",
            ));
        }
        pattern.state = EvidenceState::TestedAccepted;
        let mut s = self.load()?;
        if s.patterns.len() >= MAX_ITEMS {
            return Err(Error::Invalid("pattern limit reached"));
        }
        s.patterns.retain(|p| p.id != pattern.id);
        s.patterns.push(pattern);
        self.save(&s)
    }
    pub fn inspect_patterns(
        &self,
        current_commit: &str,
        current_fingerprint: &str,
    ) -> Result<Vec<AcceptedPattern>, Error> {
        let mut ps = self.load()?.patterns;
        for p in &mut ps {
            if p.commit != current_commit || p.content_fingerprint != current_fingerprint {
                p.state = EvidenceState::Stale;
            }
        }
        Ok(ps)
    }
    pub fn delete_pattern(&self, id: &str) -> Result<bool, Error> {
        let mut s = self.load()?;
        let n = s.patterns.len();
        s.patterns.retain(|p| p.id != id);
        self.save(&s)?;
        Ok(n != s.patterns.len())
    }
    pub fn save_checkpoint(&self, c: Checkpoint) -> Result<(), Error> {
        self.validate_checkpoint(&c)?;
        let mut s = self.load()?;
        if !s.checkpoints.iter().any(|x| x.id == c.id) && s.checkpoints.len() >= MAX_ITEMS {
            return Err(Error::Invalid("checkpoint limit reached"));
        }
        s.checkpoints.retain(|x| x.id != c.id);
        s.checkpoints.push(c);
        self.save(&s)
    }
    pub fn save_handoff(&self, handoff: TypedHandoff) -> Result<(), Error> {
        self.validate_handoff(&handoff)?;
        let mut s = self.load()?;
        if !s
            .handoffs
            .iter()
            .any(|saved| saved.task_id == handoff.task_id)
            && s.handoffs.len() >= MAX_ITEMS
        {
            return Err(Error::Invalid("handoff limit reached"));
        }
        s.handoffs.retain(|saved| saved.task_id != handoff.task_id);
        s.handoffs.push(handoff);
        self.save(&s)
    }
    pub fn load_handoffs(&self) -> Result<Vec<TypedHandoff>, Error> {
        Ok(self.load()?.handoffs)
    }
    fn validate_handoff(&self, handoff: &TypedHandoff) -> Result<(), Error> {
        self.validate(&StoreData {
            version: VERSION,
            patterns: vec![],
            checkpoints: vec![],
            handoffs: vec![handoff.clone()],
        })?;
        for path in &handoff.changed_files {
            let relative = Path::new(path);
            let full = self.root.join(relative);
            let mut current = self.root.clone();
            for component in relative.components() {
                if let Component::Normal(name) = component {
                    current.push(name);
                    if let Ok(metadata) = fs::symlink_metadata(&current) {
                        if metadata.file_type().is_symlink() {
                            return Err(Error::Invalid("handoff path crosses symlink"));
                        }
                    }
                }
            }
            if !full.starts_with(&self.root) {
                return Err(Error::Invalid("handoff path escapes root"));
            }
        }
        Ok(())
    }
    fn validate_checkpoint(&self, c: &Checkpoint) -> Result<(), Error> {
        self.validate(&StoreData {
            version: VERSION,
            patterns: vec![],
            checkpoints: vec![c.clone()],
            handoffs: vec![],
        })?;
        for f in &c.files {
            let p = Path::new(&f.path);
            let full = self.root.join(p);
            let mut cur = self.root.clone();
            for component in p.components() {
                if let Component::Normal(n) = component {
                    cur.push(n);
                    if let Ok(m) = fs::symlink_metadata(&cur) {
                        if m.file_type().is_symlink() {
                            return Err(Error::Invalid("checkpoint path crosses symlink"));
                        }
                    }
                }
            }
            if full.starts_with(&self.root) == false {
                return Err(Error::Invalid("path escapes root"));
            }
        }
        Ok(())
    }
    pub fn load_checkpoint(
        &self,
        id: &str,
        expected_base: &str,
        expected_fingerprint: &str,
    ) -> Result<Option<Checkpoint>, Error> {
        let c = self.load()?.checkpoints.into_iter().find(|c| c.id == id);
        if let Some(ref c) = c {
            if c.base_commit != expected_base || c.base_fingerprint != expected_fingerprint {
                return Err(Error::Invalid("checkpoint base mismatch"));
            }
        }
        Ok(c)
    }
    pub fn delete_checkpoint(&self, id: &str) -> Result<bool, Error> {
        let mut s = self.load()?;
        let n = s.checkpoints.len();
        s.checkpoints.retain(|c| c.id != id);
        self.save(&s)?;
        Ok(n != s.checkpoints.len())
    }
    pub fn reset(&self) -> Result<(), Error> {
        if let Ok(m) = fs::symlink_metadata(&self.file) {
            if m.file_type().is_symlink() || !m.is_file() {
                return Err(Error::Invalid("store must be regular non-symlink file"));
            }
            fs::remove_file(&self.file)?;
        }
        Ok(())
    }
    #[cfg(test)]
    fn store_path(&self) -> &Path {
        &self.file
    }
}
fn text(s: &str) -> Result<(), Error> {
    if s.len() > MAX_TEXT || s.contains('\0') {
        Err(Error::Invalid("text field exceeds limit or contains NUL"))
    } else {
        Ok(())
    }
}
fn valid_relative(s: &str) -> Result<(), Error> {
    let p = Path::new(s);
    if p.as_os_str().is_empty()
        || p.is_absolute()
        || p.components().any(|c| !matches!(c, Component::Normal(_)))
    {
        Err(Error::Invalid("path must be safe project-relative path"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    fn root() -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "project-memory-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        p
    }
    fn sample() -> Checkpoint {
        Checkpoint {
            id: "c1".into(),
            base_commit: "abc".into(),
            base_fingerprint: "fp".into(),
            task_status: "in progress".into(),
            plan: vec![
                PlanStep {
                    id: "implement".into(),
                    description: "implement module".into(),
                    depends_on: vec![],
                },
                PlanStep {
                    id: "verify".into(),
                    description: "run checks".into(),
                    depends_on: vec!["implement".into()],
                },
            ],
            files: vec![FileContract {
                path: "src/a.rs".into(),
                invariants: vec!["API stable".into()],
                preconditions: vec!["input validated".into()],
                postconditions: vec!["state persisted".into()],
            }],
            decisions: vec!["keep module local".into()],
            completed: vec!["design".into()],
            pending: vec!["test".into()],
            checks: vec![CheckEvidence {
                command: "cargo test".into(),
                result: "passed".into(),
            }],
            slices: vec![SliceIdentity {
                slice: "memory".into(),
                worktree: "/tmp/wt".into(),
                branch: "work/memory".into(),
            }],
            reproduction: Some(ReproductionProvenance {
                description: "smallest failing input".into(),
                minimized: true,
                source_fingerprint: "case-hash".into(),
            }),
            chosen_candidate: Some("candidate-1".into()),
            runtime_trace_hashes: vec!["trace-hash".into()],
            compatibility_canaries: vec![CheckEvidence {
                command: "compat test".into(),
                result: "passed".into(),
            }],
            requirement_evidence: vec![RequirementEvidence {
                requirement: "R1".into(),
                evidence: "test::r1".into(),
                status: EvidenceConfidence::Verified,
            }],
        }
    }
    #[test]
    fn checkpoint_roundtrip_and_base_guard() {
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        m.save_checkpoint(sample()).unwrap();
        assert_eq!(
            m.load_checkpoint("c1", "abc", "fp").unwrap(),
            Some(sample())
        );
        assert!(m.load_checkpoint("c1", "other", "fp").is_err());
        fs::remove_dir_all(p).unwrap();
    }
    #[test]
    fn explicit_acceptance_and_staleness() {
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        let a = AcceptedPattern {
            id: "p".into(),
            summary: "fix".into(),
            test_command: "cargo test x".into(),
            test_result: "passed".into(),
            commit: "abc".into(),
            content_fingerprint: "fp".into(),
            state: EvidenceState::Stale,
        };
        assert!(m.inspect_patterns("abc", "fp").unwrap().is_empty());
        m.accept_pattern(a).unwrap();
        assert_eq!(
            m.inspect_patterns("abc", "fp").unwrap()[0].state,
            EvidenceState::TestedAccepted
        );
        assert_eq!(
            m.inspect_patterns("new", "fp").unwrap()[0].state,
            EvidenceState::Stale
        );
        fs::remove_dir_all(p).unwrap();
    }
    #[test]
    fn isolated_roots_and_corruption_rejected() {
        let a = root();
        let b = root();
        let ma = ProjectMemory::open(&a).unwrap();
        let mb = ProjectMemory::open(&b).unwrap();
        ma.accept_pattern(AcceptedPattern {
            id: "x".into(),
            summary: "s".into(),
            test_command: "t".into(),
            test_result: "ok".into(),
            commit: "c".into(),
            content_fingerprint: "f".into(),
            state: EvidenceState::Stale,
        })
        .unwrap();
        assert!(mb.inspect_patterns("c", "f").unwrap().is_empty());
        fs::write(ma.store_path(), b"{").unwrap();
        assert!(ma.inspect_patterns("c", "f").is_err());
        fs::remove_dir_all(a).unwrap();
        fs::remove_dir_all(b).unwrap();
    }
    #[test]
    fn traversal_rejected() {
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        let mut c = sample();
        c.files[0].path = "../outside".into();
        assert!(m.save_checkpoint(c).is_err());
        fs::remove_dir_all(p).unwrap();
    }
    #[cfg(unix)]
    #[test]
    fn symlink_store_rejected() {
        use std::os::unix::fs::symlink;
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        let outside = p.join("outside");
        fs::write(&outside, b"{}").unwrap();
        symlink(&outside, m.store_path()).unwrap();
        assert!(m.inspect_patterns("", " ").is_err());
        fs::remove_dir_all(p).unwrap();
    }
    #[test]
    fn schema_version_rejected() {
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        fs::write(
            m.store_path(),
            br#"{"version":2,"patterns":[],"checkpoints":[]}"#,
        )
        .unwrap();
        assert!(m.inspect_patterns("", " ").is_err());
        fs::remove_dir_all(p).unwrap();
    }

    #[test]
    fn typed_handoff_roundtrip_and_v1_backward_compatibility() {
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        fs::write(
            m.store_path(),
            br#"{"version":1,"patterns":[],"checkpoints":[]}"#,
        )
        .unwrap();
        assert!(m.load_handoffs().unwrap().is_empty());

        let handoff = TypedHandoff {
            task_id: "dispatch-1".into(),
            base_commit: "abc".into(),
            goal: "Add a parser check".into(),
            constraints: vec!["Scope: src/parser.rs".into()],
            changed_files: vec!["src/parser.rs".into()],
            verified_checks: vec![HandoffCheckEvidence {
                command: "cargo test parser".into(),
                result: "ACP completed; test result: ok".into(),
                evidence_id: "call-1".into(),
            }],
            open_blocker: None,
            next_action: "Review the diff".into(),
        };
        m.save_handoff(handoff.clone()).unwrap();
        assert_eq!(m.load_handoffs().unwrap(), vec![handoff]);
        fs::remove_dir_all(p).unwrap();
    }

    #[test]
    fn typed_handoff_rejects_unsafe_or_unsupported_claim_paths() {
        let p = root();
        let m = ProjectMemory::open(&p).unwrap();
        let mut handoff = TypedHandoff {
            task_id: "dispatch-2".into(),
            base_commit: "abc".into(),
            goal: "Inspect result".into(),
            constraints: vec![],
            changed_files: vec!["../outside.rs".into()],
            verified_checks: vec![],
            open_blocker: Some("No explicit successful check output was observed".into()),
            next_action: "Run focused checks".into(),
        };
        assert!(m.save_handoff(handoff.clone()).is_err());
        handoff.changed_files = vec!["src\\escape.rs".into()];
        assert!(m.save_handoff(handoff).is_err());
        assert!(m.load_handoffs().unwrap().is_empty());
        fs::remove_dir_all(p).unwrap();
    }
}
