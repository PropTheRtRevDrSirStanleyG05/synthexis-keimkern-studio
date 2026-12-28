//! Explicit, project-scoped lifecycle management for optional local MCP servers.
//! Configuration and bounded diagnostic logs live under `.localloop/mcp/`.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Mutex, OnceLock},
};

const MAX_SERVERS: usize = 32;
const MAX_LOG_BYTES: u64 = 256 * 1024;
const CONFIG: &str = "servers.json";
static CHILDREN: OnceLock<Mutex<std::collections::HashMap<String, Child>>> = OnceLock::new();

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServerConfig {
    pub id: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub enabled: bool,
}
fn children() -> &'static Mutex<std::collections::HashMap<String, Child>> {
    CHILDREN.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}
fn dir(root: &Path) -> PathBuf {
    root.join(".localloop").join("mcp")
}
fn config_path(root: &Path) -> PathBuf {
    dir(root).join(CONFIG)
}
fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
fn load(root: &Path) -> Result<Vec<ServerConfig>, String> {
    let path = config_path(root);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let data = fs::read(&path).map_err(|e| format!("read MCP config: {e}"))?;
    let entries: Vec<ServerConfig> =
        serde_json::from_slice(&data).map_err(|e| format!("invalid MCP config: {e}"))?;
    if entries.len() > MAX_SERVERS
        || entries.iter().any(|s| {
            !valid_id(&s.id)
                || s.command.trim().is_empty()
                || s.command.len() > 4096
                || s.args.len() > 64
                || s.args.iter().any(|a| a.len() > 4096)
        })
    {
        return Err("MCP configuration contains invalid or excessive entries".into());
    }
    let mut ids = std::collections::HashSet::new();
    if entries.iter().any(|s| !ids.insert(s.id.clone())) {
        return Err("MCP configuration contains duplicate ids".into());
    }
    Ok(entries)
}
fn save(root: &Path, entries: &[ServerConfig]) -> Result<(), String> {
    let d = dir(root);
    fs::create_dir_all(&d).map_err(|e| format!("create MCP state directory: {e}"))?;
    let bytes = serde_json::to_vec_pretty(entries).map_err(|e| e.to_string())?;
    let tmp = d.join("servers.json.tmp");
    fs::write(&tmp, bytes).map_err(|e| format!("write MCP config: {e}"))?;
    fs::rename(&tmp, config_path(root)).map_err(|e| format!("publish MCP config: {e}"))?;
    Ok(())
}
pub fn configure(
    root: &Path,
    id: &str,
    command: &str,
    args: Vec<String>,
    enabled: bool,
) -> Result<Value, String> {
    if !valid_id(id)
        || command.trim().is_empty()
        || command.len() > 4096
        || args.len() > 64
        || args.iter().any(|a| a.len() > 4096)
    {
        return Err("invalid MCP server id, command, or arguments".into());
    }
    let mut entries = load(root)?;
    if let Some(e) = entries.iter_mut().find(|e| e.id == id) {
        e.command = command.into();
        e.args = args;
        e.enabled = enabled;
    } else {
        if entries.len() >= MAX_SERVERS {
            return Err("maximum configured MCP servers reached".into());
        }
        entries.push(ServerConfig {
            id: id.into(),
            command: command.into(),
            args,
            enabled,
        });
    }
    save(root, &entries)?;
    Ok(json!({"id":id,"configured":true,"enabled":enabled,"project_scoped":true,"started":false}))
}
pub fn list(root: &Path) -> Result<Value, String> {
    let entries = load(root)?;
    let active = children()
        .lock()
        .map_err(|_| "MCP process registry unavailable")?;
    Ok(
        json!({"servers":entries.iter().map(|s|json!({"id":s.id,"command":s.command,"args":s.args,"enabled":s.enabled,"running":active.contains_key(&format!("{}:{}",root.display(),s.id))})).collect::<Vec<_>>(),"project_scoped":true}),
    )
}
fn get(root: &Path, id: &str) -> Result<ServerConfig, String> {
    if !valid_id(id) {
        return Err("invalid MCP server id".into());
    }
    load(root)?
        .into_iter()
        .find(|s| s.id == id)
        .ok_or_else(|| format!("MCP server {id:?} is not configured"))
}
fn key(root: &Path, id: &str) -> String {
    format!("{}:{}", root.display(), id)
}
pub fn start(root: &Path, id: &str) -> Result<Value, String> {
    let s = get(root, id)?;
    if !s.enabled {
        return Err("MCP server is disabled; enable it with configure before starting".into());
    }
    let k = key(root, id);
    let mut active = children()
        .lock()
        .map_err(|_| "MCP process registry unavailable")?;
    if let Some(child) = active.get_mut(&k) {
        if child.try_wait().map_err(|e| e.to_string())?.is_none() {
            return Ok(json!({"id":id,"state":"running","already_running":true}));
        }
        active.remove(&k);
    }
    let d = dir(root);
    fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    let log = d.join(format!("{id}.log"));
    if log.exists()
        && fs::metadata(&log)
            .map(|m| m.len() > MAX_LOG_BYTES)
            .unwrap_or(false)
    {
        fs::remove_file(&log).map_err(|e| e.to_string())?;
    }
    let out = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log)
        .map_err(|e| e.to_string())?;
    let err = out.try_clone().map_err(|e| e.to_string())?;
    let child = Command::new(&s.command)
        .args(&s.args)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .spawn()
        .map_err(|e| format!("start MCP server {id}: {e}"))?;
    let pid = child.id();
    active.insert(k, child);
    Ok(
        json!({"id":id,"state":"running","pid":pid,"log_file":log,"readiness":"process spawned; health probe unavailable for stdio server"}),
    )
}
pub fn stop(root: &Path, id: &str) -> Result<Value, String> {
    let k = key(root, id);
    let mut active = children()
        .lock()
        .map_err(|_| "MCP process registry unavailable")?;
    if let Some(mut child) = active.remove(&k) {
        child.kill().map_err(|e| format!("stop MCP server: {e}"))?;
        let _ = child.wait();
        Ok(json!({"id":id,"state":"stopped"}))
    } else {
        Ok(json!({"id":id,"state":"stopped","already_stopped":true}))
    }
}
pub fn restart(root: &Path, id: &str) -> Result<Value, String> {
    let _ = stop(root, id)?;
    start(root, id)
}
pub fn logs(root: &Path, id: &str) -> Result<Value, String> {
    let _ = get(root, id)?;
    let path = dir(root).join(format!("{id}.log"));
    if !path.exists() {
        return Ok(json!({"id":id,"logs":"","bytes":0}));
    }
    let data = fs::read(&path).map_err(|e| e.to_string())?;
    let tail = &data[data.len().saturating_sub(MAX_LOG_BYTES as usize)..];
    Ok(
        json!({"id":id,"logs":String::from_utf8_lossy(tail),"bytes":tail.len(),"truncated":data.len()>tail.len()}),
    )
}
pub fn cleanup(root: &Path, id: &str) -> Result<Value, String> {
    let _ = stop(root, id)?;
    let mut entries = load(root)?;
    let old = entries.len();
    entries.retain(|s| s.id != id);
    if old == entries.len() {
        return Err(format!("MCP server {id:?} is not configured"));
    }
    save(root, &entries)?;
    let _ = fs::remove_file(dir(root).join(format!("{id}.log")));
    Ok(json!({"id":id,"removed":true,"state":"stopped"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "mcp-lifecycle-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn persists_project_config_and_validates_ids() {
        let t = Temp::new();
        configure(&t.0, "docs", "/bin/echo", vec!["hello".into()], true).unwrap();
        assert_eq!(load(&t.0).unwrap()[0].args, vec!["hello"]);
        assert!(configure(&t.0, "../bad", "x", vec![], true).is_err());
    }
    #[test]
    fn starts_captures_logs_stops_and_cleans_up() {
        let t = Temp::new();
        configure(
            &t.0,
            "probe",
            "/bin/echo",
            vec!["lifecycle-ok".into()],
            true,
        )
        .unwrap();
        start(&t.0, "probe").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert!(logs(&t.0, "probe").unwrap()["logs"]
            .as_str()
            .unwrap()
            .contains("lifecycle-ok"));
        assert!(stop(&t.0, "probe").is_ok());
        cleanup(&t.0, "probe").unwrap();
        assert!(load(&t.0).unwrap().is_empty());
    }
    #[test]
    fn disabled_servers_do_not_start() {
        let t = Temp::new();
        configure(&t.0, "off", "/bin/echo", vec![], false).unwrap();
        assert!(start(&t.0, "off").is_err());
    }
}
