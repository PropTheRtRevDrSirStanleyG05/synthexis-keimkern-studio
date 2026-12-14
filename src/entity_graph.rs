//! Bounded local entity/event assertions for session memory.
//!
//! This is an explicit, symbolic graph store: callers provide triples and
//! provenance; it does not guess entities or extract claims from prose. Claims
//! are append-only (within the cap), and incompatible claims at the same
//! subject/relation/time bucket are reported rather than overwritten.

const MAGIC: &[u8; 8] = b"KEIMGR1\0";
const VERSION: u32 = 1;
pub const MAX_ASSERTIONS: usize = 256;
pub const MAX_GRAPH_BYTES: usize = 1024 * 1024;
const MAX_SUBJECT_BYTES: usize = 512;
const MAX_RELATION_BYTES: usize = 128;
const MAX_OBJECT_BYTES: usize = 512;
const MAX_TIME_BYTES: usize = 64;
const MAX_SOURCE_BYTES: usize = 512;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Polarity {
    Supports,
    Refutes,
}
impl Polarity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supports => "supports",
            Self::Refutes => "refutes",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Assertion {
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub polarity: Polarity,
    /// Caller-provided time bucket (an ISO-8601 instant is recommended).
    /// Contradiction checks are exact-bucket, not interval inference.
    pub valid_at: Option<String>,
    /// Local provenance label, e.g. "user", "document:notes.md", or "tool:...".
    pub source: String,
    /// Unix seconds assigned by the local API when the assertion is recorded.
    pub recorded_at_unix: u64,
}
impl Assertion {
    pub fn validate(&self) -> Result<(), String> {
        validate_assertion(self)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InsertOutcome {
    Inserted {
        index: usize,
        conflicts_with: Vec<usize>,
    },
    Duplicate {
        index: usize,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EntityEventGraph {
    assertions: Vec<Assertion>,
}

impl EntityEventGraph {
    pub fn assertions(&self) -> &[Assertion] {
        &self.assertions
    }

    pub fn len(&self) -> usize {
        self.assertions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assertions.is_empty()
    }

    /// Add a claim without replacing any existing claim. Repeated claims from
    /// the same source and time bucket are idempotent; other evidence remains.
    pub fn insert(&mut self, assertion: Assertion) -> Result<InsertOutcome, String> {
        validate_assertion(&assertion)?;
        if let Some(index) = self.assertions.iter().position(|old| {
            same_claim(old, &assertion) && same_text(&old.source, &assertion.source)
        }) {
            return Ok(InsertOutcome::Duplicate { index });
        }
        if self.assertions.len() >= MAX_ASSERTIONS {
            return Err(format!(
                "graph assertion cap reached ({MAX_ASSERTIONS}); no claim was changed"
            ));
        }
        let conflicts_with = self
            .assertions
            .iter()
            .enumerate()
            .filter_map(|(index, old)| conflicts(old, &assertion).then_some(index))
            .collect::<Vec<_>>();
        let index = self.assertions.len();
        self.assertions.push(assertion);
        Ok(InsertOutcome::Inserted {
            index,
            conflicts_with,
        })
    }

    /// Return matching assertion indices. Filters are case-insensitive exact
    /// matches; no fuzzy or inferred answer is produced.
    pub fn query(
        &self,
        subject: Option<&str>,
        relation: Option<&str>,
        object: Option<&str>,
        valid_at: Option<&str>,
    ) -> Vec<usize> {
        let mut found = self
            .assertions
            .iter()
            .enumerate()
            .filter_map(|(index, item)| {
                matches_filter(subject, &item.subject).then_some(())?;
                matches_filter(relation, &item.relation).then_some(())?;
                matches_filter(object, &item.object).then_some(())?;
                if let Some(time) = valid_at {
                    if item
                        .valid_at
                        .as_deref()
                        .is_none_or(|stored| !same_text(stored, time))
                    {
                        return None;
                    }
                }
                Some(index)
            })
            .collect::<Vec<_>>();
        found.sort_by(|left, right| {
            self.assertions[*right]
                .recorded_at_unix
                .cmp(&self.assertions[*left].recorded_at_unix)
                .then_with(|| left.cmp(right))
        });
        found
    }

    /// Find short, explicit support-only paths between two entities. Paths
    /// are returned as assertion indices, never as inferred claims. Search
    /// is capped at four hops, sixteen paths, and 4,096 edge inspections.
    pub fn paths_between(&self, subject: &str, object: &str, max_hops: usize) -> Vec<Vec<usize>> {
        if subject.trim().is_empty() || object.trim().is_empty() || max_hops == 0 {
            return Vec::new();
        }
        let mut paths = Vec::new();
        let mut path = Vec::new();
        let mut visited = std::collections::BTreeSet::new();
        visited.insert(normalized(subject));
        let mut budget = 4_096;
        self.visit_paths(
            subject,
            object,
            max_hops.min(4),
            &mut visited,
            &mut path,
            &mut paths,
            &mut budget,
        );
        paths
    }

    fn visit_paths(
        &self,
        current: &str,
        target: &str,
        remaining: usize,
        visited: &mut std::collections::BTreeSet<String>,
        path: &mut Vec<usize>,
        output: &mut Vec<Vec<usize>>,
        budget: &mut usize,
    ) {
        if remaining == 0 || output.len() >= 16 || *budget == 0 {
            return;
        }
        for (index, assertion) in self.assertions.iter().enumerate() {
            if *budget == 0 || output.len() >= 16 {
                break;
            }
            *budget -= 1;
            if assertion.polarity != Polarity::Supports || !same_text(&assertion.subject, current) {
                continue;
            }
            let next = normalized(&assertion.object);
            if same_text(&assertion.object, target) {
                let mut found = path.clone();
                found.push(index);
                output.push(found);
            } else if remaining > 1 && visited.insert(next.clone()) {
                path.push(index);
                self.visit_paths(
                    &assertion.object,
                    target,
                    remaining - 1,
                    visited,
                    path,
                    output,
                    budget,
                );
                path.pop();
                visited.remove(&next);
            }
        }
    }

    /// Return all claims at the latest stored `valid_at` not later than
    /// `as_of`. Lexicographic ordering is chronological only for normalized,
    /// comparable ISO-8601 values (for example `YYYY-MM-DD` or UTC `...Z`).
    /// Claims at the same latest time are all retained so conflicts remain
    /// visible to the caller.
    pub fn query_as_of(
        &self,
        subject: Option<&str>,
        relation: Option<&str>,
        as_of: &str,
    ) -> Vec<usize> {
        let latest = self
            .assertions
            .iter()
            .filter(|claim| {
                matches_filter(subject, &claim.subject)
                    && matches_filter(relation, &claim.relation)
                    && claim.valid_at.as_deref().is_some_and(|time| time <= as_of)
            })
            .filter_map(|claim| claim.valid_at.as_deref())
            .max();
        latest.map_or_else(Vec::new, |time| {
            self.query(subject, relation, None, Some(time))
        })
    }

    /// Indices of mutually incompatible claims for a stored assertion.
    pub fn conflicts_with(&self, index: usize) -> Vec<usize> {
        let Some(assertion) = self.assertions.get(index) else {
            return Vec::new();
        };
        self.assertions
            .iter()
            .enumerate()
            .filter_map(|(other_index, other)| {
                (other_index != index && conflicts(assertion, other)).then_some(other_index)
            })
            .collect()
    }

    /// Number of unique contradictory pairs (not the number of contested rows).
    pub fn conflict_pair_count(&self) -> usize {
        let mut pairs = 0;
        for left in 0..self.assertions.len() {
            for right in (left + 1)..self.assertions.len() {
                if conflicts(&self.assertions[left], &self.assertions[right]) {
                    pairs += 1;
                }
            }
        }
        pairs
    }

    /// Stable, checksummed payload embedded in the session's local file.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.assertions.len() as u32).to_le_bytes());
        for assertion in &self.assertions {
            put_str(&mut out, &assertion.subject);
            put_str(&mut out, &assertion.relation);
            put_str(&mut out, &assertion.object);
            out.push(match assertion.polarity {
                Polarity::Supports => 0,
                Polarity::Refutes => 1,
            });
            match &assertion.valid_at {
                Some(value) => {
                    out.push(1);
                    put_str(&mut out, value);
                }
                None => out.push(0),
            }
            put_str(&mut out, &assertion.source);
            out.extend_from_slice(&assertion.recorded_at_unix.to_le_bytes());
        }
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert!(out.len() <= MAX_GRAPH_BYTES);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 4 + 4 + 4 || bytes.len() > MAX_GRAPH_BYTES {
            return Err("graph payload size is invalid".into());
        }
        let (body, crc_bytes) = bytes.split_at(bytes.len() - 4);
        let expected = u32::from_le_bytes(crc_bytes.try_into().unwrap());
        if crc32(body) != expected {
            return Err("graph checksum mismatch".into());
        }
        let mut reader = Reader {
            bytes: body,
            position: 0,
        };
        if reader.take(8)? != MAGIC {
            return Err("bad graph magic".into());
        }
        let version = reader.u32()?;
        if version != VERSION {
            return Err(format!("unsupported graph version {version}"));
        }
        let count = reader.u32()? as usize;
        if count > MAX_ASSERTIONS {
            return Err("graph assertion count exceeds cap".into());
        }
        let mut graph = Self::default();
        for _ in 0..count {
            let subject = reader.string(MAX_SUBJECT_BYTES)?;
            let relation = reader.string(MAX_RELATION_BYTES)?;
            let object = reader.string(MAX_OBJECT_BYTES)?;
            let polarity = match reader.u8()? {
                0 => Polarity::Supports,
                1 => Polarity::Refutes,
                _ => return Err("graph has invalid polarity".into()),
            };
            let valid_at = match reader.u8()? {
                0 => None,
                1 => Some(reader.string(MAX_TIME_BYTES)?),
                _ => return Err("graph has invalid time tag".into()),
            };
            let source = reader.string(MAX_SOURCE_BYTES)?;
            let recorded_at_unix = reader.u64()?;
            match graph.insert(Assertion {
                subject,
                relation,
                object,
                polarity,
                valid_at,
                source,
                recorded_at_unix,
            })? {
                InsertOutcome::Inserted { .. } => {}
                InsertOutcome::Duplicate { .. } => {
                    return Err("graph contains duplicate assertions".into())
                }
            }
        }
        if reader.position != body.len() {
            return Err("graph has trailing bytes".into());
        }
        Ok(graph)
    }
}

fn validate_assertion(assertion: &Assertion) -> Result<(), String> {
    for (name, value, cap) in [
        ("subject", assertion.subject.as_str(), MAX_SUBJECT_BYTES),
        ("relation", assertion.relation.as_str(), MAX_RELATION_BYTES),
        ("object", assertion.object.as_str(), MAX_OBJECT_BYTES),
        ("source", assertion.source.as_str(), MAX_SOURCE_BYTES),
    ] {
        if value.trim().is_empty() {
            return Err(format!("graph {name} must not be empty"));
        }
        if value.len() > cap {
            return Err(format!("graph {name} exceeds {cap} bytes"));
        }
        if value.chars().any(char::is_control) {
            return Err(format!("graph {name} contains a control character"));
        }
    }
    if let Some(time) = &assertion.valid_at {
        if time.trim().is_empty()
            || time.len() > MAX_TIME_BYTES
            || time.chars().any(char::is_control)
        {
            return Err(format!(
                "graph valid_at must be non-empty, printable, and at most {MAX_TIME_BYTES} bytes"
            ));
        }
    }
    Ok(())
}

fn normalized(value: &str) -> String {
    value.trim().to_lowercase()
}

fn same_text(left: &str, right: &str) -> bool {
    normalized(left) == normalized(right)
}

fn matches_filter(filter: Option<&str>, value: &str) -> bool {
    filter.is_none_or(|needle| same_text(needle, value))
}

fn same_claim(left: &Assertion, right: &Assertion) -> bool {
    same_text(&left.subject, &right.subject)
        && same_text(&left.relation, &right.relation)
        && same_text(&left.object, &right.object)
        && left.polarity == right.polarity
        && left.valid_at.as_deref().map(normalized) == right.valid_at.as_deref().map(normalized)
}

fn conflicts(left: &Assertion, right: &Assertion) -> bool {
    same_text(&left.subject, &right.subject)
        && same_text(&left.relation, &right.relation)
        && left.valid_at.as_deref().map(normalized) == right.valid_at.as_deref().map(normalized)
        && (!same_text(&left.object, &right.object) || left.polarity != right.polarity)
}

fn put_str(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl Reader<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8], String> {
        let end = self
            .position
            .checked_add(count)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| "truncated graph payload".to_string())?;
        let value = &self.bytes[self.position..end];
        self.position = end;
        Ok(value)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self, cap: usize) -> Result<String, String> {
        let length = self.u32()? as usize;
        if length > cap {
            return Err("graph string exceeds cap".into());
        }
        String::from_utf8(self.take(length)?.to_vec())
            .map_err(|_| "graph contains invalid UTF-8".to_string())
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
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

    fn claim(object: &str, polarity: Polarity, valid_at: Option<&str>, source: &str) -> Assertion {
        Assertion {
            subject: "KeimKern".into(),
            relation: "status".into(),
            object: object.into(),
            polarity,
            valid_at: valid_at.map(str::to_string),
            source: source.into(),
            recorded_at_unix: 100,
        }
    }

    #[test]
    fn keeps_conflicting_claims_and_reports_time_scoped_conflicts() {
        let mut graph = EntityEventGraph::default();
        assert_eq!(
            graph
                .insert(claim(
                    "active",
                    Polarity::Supports,
                    Some("2026-12-13"),
                    "user"
                ))
                .unwrap(),
            InsertOutcome::Inserted {
                index: 0,
                conflicts_with: vec![]
            }
        );
        assert_eq!(
            graph
                .insert(claim(
                    "paused",
                    Polarity::Supports,
                    Some("2026-12-13"),
                    "document:status.md"
                ))
                .unwrap(),
            InsertOutcome::Inserted {
                index: 1,
                conflicts_with: vec![0]
            }
        );
        assert_eq!(
            graph
                .insert(claim(
                    "active",
                    Polarity::Supports,
                    Some("2026-12-14"),
                    "user"
                ))
                .unwrap(),
            InsertOutcome::Inserted {
                index: 2,
                conflicts_with: vec![]
            }
        );
        assert_eq!(graph.len(), 3);
        assert_eq!(graph.conflicts_with(0), vec![1]);
        assert_eq!(graph.conflict_pair_count(), 1);
        assert_eq!(
            graph.query(Some("keimkern"), Some("STATUS"), None, Some("2026-12-13")),
            vec![0, 1]
        );
    }

    #[test]
    fn traverses_only_explicit_support_edges_within_hop_and_cycle_bounds() {
        let mut graph = EntityEventGraph::default();
        let edge = |subject: &str, object: &str, polarity| Assertion {
            subject: subject.into(),
            relation: "reports_to".into(),
            object: object.into(),
            polarity,
            valid_at: None,
            source: "document:org.md".into(),
            recorded_at_unix: 100,
        };
        graph.insert(edge("A", "B", Polarity::Supports)).unwrap();
        graph.insert(edge("B", "C", Polarity::Supports)).unwrap();
        graph.insert(edge("B", "A", Polarity::Supports)).unwrap();
        graph.insert(edge("A", "D", Polarity::Refutes)).unwrap();
        assert_eq!(graph.paths_between("A", "C", 2), vec![vec![0, 1]]);
        assert!(graph.paths_between("A", "C", 1).is_empty());
        assert!(graph.paths_between("A", "D", 4).is_empty());
        assert!(graph.paths_between("A", "C", usize::MAX).len() <= 16);
    }

    #[test]
    fn as_of_query_returns_latest_time_and_keeps_conflicts() {
        let mut graph = EntityEventGraph::default();
        graph
            .insert(claim(
                "active",
                Polarity::Supports,
                Some("2026-12-13"),
                "doc:a",
            ))
            .unwrap();
        graph
            .insert(claim(
                "paused",
                Polarity::Supports,
                Some("2026-12-14"),
                "doc:b",
            ))
            .unwrap();
        graph
            .insert(claim(
                "active",
                Polarity::Supports,
                Some("2026-12-14"),
                "doc:c",
            ))
            .unwrap();
        assert_eq!(
            graph.query_as_of(Some("KeimKern"), Some("status"), "2026-12-13"),
            vec![0]
        );
        assert_eq!(
            graph.query_as_of(Some("KeimKern"), Some("status"), "2026-12-14"),
            vec![1, 2]
        );
        assert!(graph
            .query_as_of(Some("KeimKern"), Some("status"), "2026-12-12")
            .is_empty());
    }

    #[test]
    fn same_source_claim_is_idempotent_but_new_source_is_preserved() {
        let mut graph = EntityEventGraph::default();
        graph
            .insert(claim("active", Polarity::Supports, None, "user"))
            .unwrap();
        let duplicate = graph
            .insert(claim("ACTIVE", Polarity::Supports, None, "USER"))
            .unwrap();
        assert_eq!(duplicate, InsertOutcome::Duplicate { index: 0 });
        graph
            .insert(claim(
                "active",
                Polarity::Supports,
                None,
                "document:readme.md",
            ))
            .unwrap();
        assert_eq!(graph.len(), 2);
        assert_eq!(graph.conflict_pair_count(), 0);
    }

    #[test]
    fn round_trip_is_stable_and_corruption_is_rejected() {
        let mut graph = EntityEventGraph::default();
        graph
            .insert(claim(
                "active",
                Polarity::Supports,
                Some("2026-12-13T10:00:00Z"),
                "user",
            ))
            .unwrap();
        graph
            .insert(claim(
                "active",
                Polarity::Refutes,
                Some("2026-12-13T10:00:00Z"),
                "tool:check",
            ))
            .unwrap();
        let bytes = graph.to_bytes();
        let decoded = EntityEventGraph::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, graph);
        assert_eq!(decoded.to_bytes(), bytes);
        let mut corrupt = bytes;
        corrupt[20] ^= 0x40;
        assert!(EntityEventGraph::from_bytes(&corrupt)
            .unwrap_err()
            .contains("checksum"));
    }

    #[test]
    fn rejects_bad_fields_and_full_graph_without_mutation() {
        let mut graph = EntityEventGraph::default();
        let mut bad = claim("active", Polarity::Supports, None, "user");
        bad.source.clear();
        assert!(graph.insert(bad).unwrap_err().contains("source"));
        for index in 0..MAX_ASSERTIONS {
            graph
                .insert(Assertion {
                    subject: format!("subject-{index}"),
                    relation: "rel".into(),
                    object: "value".into(),
                    polarity: Polarity::Supports,
                    valid_at: None,
                    source: "test".into(),
                    recorded_at_unix: index as u64,
                })
                .unwrap();
        }
        assert!(graph
            .insert(claim("last", Polarity::Supports, None, "test"))
            .is_err());
        assert_eq!(graph.len(), MAX_ASSERTIONS);
    }
}
