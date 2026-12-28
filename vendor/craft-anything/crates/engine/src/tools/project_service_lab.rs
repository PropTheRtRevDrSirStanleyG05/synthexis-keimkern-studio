//! Opt-in HTTP contract doubles for listed Harness projects. These are static HTTP fixtures,
//! not native database or broker protocol emulators, and do not infer application behavior.

use super::project_workflow_tools::open_listed;
use crate::tool::{Ctx, Effects, Requires, ToolOutput, ToolSpec, Toolset, parse_params, schema_of};
use craft_anything_analysis::standin::{STANDIN_VERSION, Sample, StandIn, StandInRoute, StandInSource};
use craft_anything_evidence::{ErrorCode, ToolError};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const TOOL: &str = "project_service_virtualization_build";
const MAX_SERVICES: usize = 64;
const MAX_ROUTES: usize = 256;
const MAX_BODY: usize = 64 * 1024;
const MAX_TOTAL: usize = 1024 * 1024;
const MAX_NAME: usize = 64;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ServiceKind {
    Database,
    Auth,
    Queue,
    ExternalApi,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Service {
    pub name: String,
    pub kind: ServiceKind,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RouteFixture {
    pub service: String,
    pub method: String,
    pub path: String,
    pub status: u16,
    pub content_type: String,
    pub response: Value,
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Params {
    /// Project folder shown by project_list or opened in the Harness.
    pub project: PathBuf,
    pub services: Vec<Service>,
    pub routes: Vec<RouteFixture>,
}

pub fn specs() -> Vec<ToolSpec> {
    vec![ToolSpec {
        id: TOOL,
        title: "Build HTTP service contract double",
        summary: "Write a deterministic static HTTP contract double for database/auth/queue/external API fixtures as a StandIn file served by web_standin_start. This is not a native database or broker protocol emulator; static responses do not infer application behavior. No network, credentials, tools, or project code are used.",
        beginner: "Creates fixed HTTP responses for declared service routes.",
        toolset: Toolset::Projects,
        effects: Effects::WRITES_FILESYSTEM,
        requires: Requires::Nothing,
        input_schema: schema_of::<Params>,
        run: build,
    }]
}

fn secret_looking(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    ["password", "passwd", "secret", "api_key", "apikey", "access_token", "refresh_token", "private_key", "authorization", "bearer "]
        .iter()
        .any(|needle| lower.contains(needle))
        || (s.len() >= 40 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'))
}

fn validate(p: &Params) -> Result<Vec<u8>, ToolError> {
    if p.services.is_empty() || p.services.len() > MAX_SERVICES || p.routes.is_empty() || p.routes.len() > MAX_ROUTES {
        return Err(ToolError::new(ErrorCode::OverLimit, "Contract must contain 1–64 services and 1–256 HTTP routes."));
    }
    let mut names = BTreeSet::new();
    for service in &p.services {
        if service.name.is_empty()
            || service.name.len() > MAX_NAME
            || !service.name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
            || !names.insert(service.name.clone())
        {
            return Err(ToolError::invalid("Service names must be unique, 1–64 ASCII letters, digits, '_' or '-'."));
        }
    }
    let mut routes_seen = BTreeSet::new();
    let mut total = 0usize;
    let mut routes = Vec::with_capacity(p.routes.len());
    for fixture in &p.routes {
        let method = fixture.method.to_ascii_uppercase();
        if !names.contains(&fixture.service) {
            return Err(ToolError::invalid("Every route must refer to a declared service."));
        }
        if method.is_empty() || method.len() > 16 || !method.bytes().all(|b| b.is_ascii_uppercase() || b == b'-') {
            return Err(ToolError::invalid("HTTP method must contain 1–16 uppercase ASCII letters or hyphens."));
        }
        if fixture.path.len() < 1
            || fixture.path.len() > 512
            || !fixture.path.starts_with('/')
            || fixture.path.contains(['?', '#', '\\'])
            || fixture.path.split('/').any(|part| part == "." || part == "..")
            || !fixture.path.bytes().all(|b| b.is_ascii_graphic())
        {
            return Err(ToolError::invalid(
                "Route paths must be bounded absolute URL paths without query, fragment, backslash, dot segments, or control characters.",
            ));
        }
        if !(100..=599).contains(&fixture.status) {
            return Err(ToolError::invalid("HTTP response status must be between 100 and 599."));
        }
        if fixture.content_type.is_empty()
            || fixture.content_type.len() > 128
            || !fixture.content_type.bytes().all(|b| b.is_ascii_graphic())
            || fixture.content_type.contains(['\r', '\n'])
        {
            return Err(ToolError::invalid("Content-Type must be a bounded printable header value."));
        }
        // The generated stand-in has one loopback host, so service labels cannot distinguish
        // otherwise identical HTTP request routes.
        let key = (method.clone(), fixture.path.clone());
        if !routes_seen.insert(key) {
            return Err(ToolError::invalid("Duplicate HTTP method/path route."));
        }
        let response = serde_json::to_vec(&fixture.response).map_err(|e| ToolError::invalid(e.to_string()))?;
        total = total.saturating_add(response.len());
        if response.len() > MAX_BODY || total > MAX_TOTAL {
            return Err(ToolError::new(ErrorCode::OverLimit, "Response bodies are limited to 64 KiB each and 1 MiB total."));
        }
        let text = String::from_utf8(response.clone()).map_err(|_| ToolError::invalid("JSON response was not UTF-8."))?;
        if secret_looking(&text) {
            return Err(ToolError::invalid("Secret-looking response content is refused; use synthetic non-secret values."));
        }
        routes.push(StandInRoute {
            method: method.clone(),
            template: fixture.path.clone(),
            hosts: vec!["127.0.0.1".into()],
            statuses: vec![fixture.status],
            content_types: vec![fixture.content_type.clone()],
            query_names: Vec::new(),
            requests: 1,
            samples: vec![Sample {
                path: fixture.path.clone(),
                status: fixture.status,
                content_type: Some(fixture.content_type.clone()),
                text: Some(text),
                ..Default::default()
            }],
            samples_left_out: 0,
        });
    }
    routes.sort_by(|a, b| a.template.cmp(&b.template).then(a.method.cmp(&b.method)));
    let standin = StandIn {
        version: STANDIN_VERSION,
        source: StandInSource {
            file_name: Some("synthetic-http-contract".into()),
            sha256: None,
            entries_read: routes.len() as u64,
            entries_declared: routes.len() as u64,
            cut_short: false,
        },
        hosts: vec!["127.0.0.1".into()],
        routes,
        ..Default::default()
    };
    serde_json::to_vec_pretty(&standin).map_err(|e| ToolError::internal(e.to_string()))
}

fn contract_digest(p: &Params) -> Result<String, ToolError> {
    let canonical = serde_json::to_vec(p).map_err(|e| ToolError::invalid(e.to_string()))?;
    Ok(format!("{:x}", Sha256::digest(canonical)))
}

fn ensure_real_dir(path: &Path) -> Result<(), ToolError> {
    match std::fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => Ok(()),
        Ok(_) => Err(ToolError::invalid(format!("{} must be a real directory.", path.display()))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            match std::fs::create_dir(path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => match std::fs::symlink_metadata(path) {
                    Ok(m) if m.file_type().is_dir() && !m.file_type().is_symlink() => Ok(()),
                    Ok(_) => Err(ToolError::invalid(format!("{} was replaced by a non-directory during creation.", path.display()))),
                    Err(e) => Err(ToolError::io(path.display(), e)),
                },
                Err(e) => Err(ToolError::io(path.display(), e)),
            }
        }
        Err(e) => Err(ToolError::io(path.display(), e)),
    }
}

fn write_fixture(root: &Path, path: &Path, bytes: &[u8]) -> Result<bool, ToolError> {
    let root = root.canonicalize().map_err(|e| ToolError::io(root.display(), e))?;
    let base = root.join("inbox/service-virtualization");
    let relative = path.strip_prefix(&base).map_err(|_| ToolError::invalid("Fixture path must be beneath project inbox/service-virtualization."))?;
    if relative.components().count() != 2
        || relative.components().any(|c| !matches!(c, std::path::Component::Normal(_)))
        || path.file_name().is_none_or(|n| n != "standin.json")
        || bytes.len() > MAX_TOTAL
    {
        return Err(ToolError::invalid("Fixture path or size is outside the bounded service-lab format."));
    }
    // Create only the known project-local directories and reject symlink components.
    ensure_real_dir(&root.join("inbox"))?;
    ensure_real_dir(&base)?;
    let parent = path.parent().ok_or_else(|| ToolError::invalid("Invalid fixture path."))?;
    ensure_real_dir(parent)?;
    if !parent.canonicalize().map_err(|e| ToolError::io(parent.display(), e))?.starts_with(&base.canonicalize().map_err(|e| ToolError::io(base.display(), e))?)
    {
        return Err(ToolError::invalid("Fixture storage must remain inside the project."));
    }
    match std::fs::symlink_metadata(path) {
        Ok(_) => return existing_fixture(path, bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(ToolError::io(path.display(), e)),
    }
    // Publish only a complete, synced file. A same-directory hard link is an atomic no-clobber
    // operation, so simultaneous builders cannot expose partial JSON or replace one another.
    let parent = path.parent().ok_or_else(|| ToolError::invalid("Invalid fixture path."))?;
    let (temp, mut file) = loop {
        let seq = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temp = parent.join(format!(".standin.{}.{}.tmp", std::process::id(), seq));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(ToolError::io(temp.display(), e)),
        }
    };
    let write_result = file.write_all(bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(e) = write_result {
        let _ = std::fs::remove_file(&temp);
        return Err(ToolError::io(path.display(), e));
    }
    let publish = std::fs::hard_link(&temp, path);
    let _ = std::fs::remove_file(&temp);
    match publish {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => existing_fixture(path, bytes),
        Err(e) => Err(ToolError::io(path.display(), e)),
    }
}

fn existing_fixture(path: &Path, bytes: &[u8]) -> Result<bool, ToolError> {
    let meta = std::fs::symlink_metadata(path).map_err(|e| ToolError::io(path.display(), e))?;
    if !meta.file_type().is_file() || meta.file_type().is_symlink() {
        return Err(ToolError::invalid("Existing fixture path is not a regular file."));
    }
    if meta.len() > MAX_TOTAL as u64 {
        return Err(ToolError::invalid("Existing fixture exceeds the service-lab size limit."));
    }
    let old = std::fs::read(path).map_err(|e| ToolError::io(path.display(), e))?;
    if old == bytes { Ok(false) } else { Err(ToolError::invalid("A differing fixture already exists at the contract digest path; it was not replaced.")) }
}

fn build(ctx: &mut Ctx<'_>, params: Value) -> Result<ToolOutput, ToolError> {
    let p: Params = parse_params(params)?;
    let ws = open_listed(ctx, &p.project)?;
    let bytes = validate(&p)?;
    let digest = contract_digest(&p)?;
    let dir = ws.root.join("inbox/service-virtualization").join(&digest);
    let path = dir.join("standin.json");
    let created = write_fixture(&ws.root, &path, &bytes)?;
    Ok(ToolOutput::Value(
        json!({"file":path,"contract_sha256":digest,"created":created,"routes":p.routes.len(),"continue_with":"web_standin_start","note":"HTTP contract double only; not a native database/broker protocol emulator. Static responses do not infer application behavior."}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn p() -> Params {
        Params {
            project: PathBuf::from("/tmp/project"),
            services: vec![Service { name: "db".into(), kind: ServiceKind::Database }],
            routes: vec![RouteFixture {
                service: "db".into(),
                method: "get".into(),
                path: "/health".into(),
                status: 200,
                content_type: "application/json".into(),
                response: json!({"ok":true}),
            }],
        }
    }
    #[test]
    fn deterministic_fixture_generation() {
        let a = validate(&p()).unwrap();
        let b = validate(&p()).unwrap();
        assert_eq!(a, b);
        let parsed = crate::tools::standin_tools::parse_standin(&a).unwrap();
        assert_eq!(parsed.routes[0].samples[0].text.as_deref(), Some(r#"{"ok":true}"#));
        assert_eq!(contract_digest(&p()).unwrap(), contract_digest(&p()).unwrap());
    }
    #[test]
    fn unsafe_and_duplicate_contracts_are_refused() {
        let mut x = p();
        x.routes[0].path = "/../secret".into();
        assert!(validate(&x).is_err());
        let mut x = p();
        x.routes.push(x.routes[0].clone());
        assert!(validate(&x).is_err());
        let mut x = p();
        x.routes[0].response = json!({"api_key":"synthetic"});
        assert!(validate(&x).is_err());
        let mut x = p();
        x.services.push(x.services[0].clone());
        assert!(validate(&x).is_err());
    }
    #[test]
    fn create_new_is_idempotent_but_never_overwrites() {
        let t = tempfile::tempdir().unwrap();
        let out = t.path().join("inbox/service-virtualization/example/standin.json");
        assert!(write_fixture(t.path(), &out, b"same").unwrap());
        assert!(!write_fixture(t.path(), &out, b"same").unwrap());
        assert!(write_fixture(t.path(), &out, b"different").is_err());
        assert_eq!(std::fs::read(out).unwrap(), b"same");
    }

    #[test]
    fn published_fixture_is_consumable_by_runtime_parser() {
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("inbox/service-virtualization/example/standin.json");
        let bytes = validate(&p()).unwrap();
        write_fixture(t.path(), &path, &bytes).unwrap();
        let read = std::fs::read(&path).unwrap();
        let parsed = crate::tools::standin_tools::parse_standin(&read).unwrap();
        assert_eq!(parsed.routes.len(), 1);
        assert_eq!(parsed.routes[0].method, "GET");
        assert_eq!(parsed.routes[0].samples[0].status, 200);
    }

    #[test]
    fn concurrent_publication_never_exposes_partial_or_different_content() {
        let t = tempfile::tempdir().unwrap();
        let path = t.path().join("inbox/service-virtualization/example/standin.json");
        let root = t.path().to_owned();
        let expected = validate(&p()).unwrap();
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let root = root.clone();
                let path = path.clone();
                let expected = expected.clone();
                std::thread::spawn(move || write_fixture(&root, &path, &expected).unwrap())
            })
            .collect();
        let created = workers.into_iter().map(|w| w.join().unwrap()).filter(|created| *created).count();
        assert_eq!(created, 1);
        assert_eq!(std::fs::read(&path).unwrap(), expected);
    }

    #[test]
    fn contract_fixture_runs_over_loopback_and_concurrent_start_stop_reaps_it() {
        use crate::{CallOptions, Caller, Engine};
        use std::io::{Read, Write};
        use std::net::TcpStream;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("standin.json");
        std::fs::write(&file, validate(&p()).unwrap()).unwrap();
        let engine = Engine::new(crate::testing::session());
        let started = engine.call("web_standin_start", json!({"path":file}), CallOptions::new(Caller::Mcp)).unwrap().to_json();
        let url = started["result"]["url"].as_str().unwrap();
        assert!(url.starts_with("http://127.0.0.1:"), "{url}");
        let port: u16 = url.rsplit(':').next().unwrap().parse().unwrap();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        write!(stream, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n").unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.1 200") && response.contains(r#"{"ok":true}"#), "{response}");

        let id = started["result"]["id"].as_str().unwrap().to_owned();
        let engine = std::sync::Arc::new(engine);
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let engine = engine.clone();
                let id = id.clone();
                std::thread::spawn(move || engine.call("web_standin_stop", json!({"id":id}), CallOptions::new(Caller::Mcp)))
            })
            .collect();
        let stopped: usize = workers.into_iter().map(|worker| usize::from(worker.join().unwrap().is_ok())).sum();
        assert_eq!(stopped, 1, "exactly one concurrent stop owns and reaps the server");
        assert!(TcpStream::connect(("127.0.0.1", port)).is_err(), "the stopped server no longer accepts connections");
    }
}
