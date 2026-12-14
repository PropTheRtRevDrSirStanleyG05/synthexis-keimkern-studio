//! Optional Cloudflare Tunnel integration for the isolated Chimera + Pseudo-AI API.
//!
//! This module never starts on application launch. An explicit UI action is
//! required. The tunnel origin is always a separate loopback-only listener on
//! 127.0.0.1:8766 using the restricted, no-auth public API profile.

use crate::api::{self, ApiConfig, ApiServer, BackendMode};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

static TEMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(1);
const TUNNEL_ORIGIN: &str = "http://127.0.0.1:8766";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TunnelMode {
    Quick,
    AccountManaged,
}

pub struct CloudflareTunnel {
    child: Child,
    api: Option<ApiServer>,
    output_threads: Vec<JoinHandle<()>>,
    token_file: Option<PathBuf>,
    status: Arc<Mutex<String>>,
    endpoint: Arc<Mutex<String>>,
    stopped: bool,
}

impl CloudflareTunnel {
    /// Starts a private-origin API first, then an explicitly requested tunnel.
    /// Quick mode needs only `cloudflared`; account-managed mode reads its
    /// Cloudflare API credential from `CLOUDFLARE_API_TOKEN` at runtime.
    pub fn start(
        mode: TunnelMode,
        checkpoint: &str,
        status: Arc<Mutex<String>>,
        endpoint: Arc<Mutex<String>>,
    ) -> Result<Self, String> {
        set_text(&status, "Preparing isolated Chimera + Pseudo-AI API…");
        set_text(&endpoint, "");

        let account = if mode == TunnelMode::AccountManaged {
            Some(AccountManagedTunnel::from_environment()?)
        } else {
            None
        };

        let config = ApiConfig {
            addr: "127.0.0.1:8766".to_string(),
            checkpoint: checkpoint.to_string(),
            token: None,
            session_dir: None,
            library_dir: None,
            backend: BackendMode::ChimeraPseudoOnly,
            public_api: true,
            gguf_model_path: None,
            ..ApiConfig::default()
        };
        let api_server = api::start_server(&config)?;

        let mut token_file = None;
        let command_result = match mode {
            TunnelMode::Quick => {
                let mut command = cloudflared_command();
                command
                    .arg("tunnel")
                    .arg("--no-autoupdate")
                    .arg("--url")
                    .arg(TUNNEL_ORIGIN);
                command.spawn().map(|child| (child, None))
            }
            TunnelMode::AccountManaged => {
                let account = account.expect("validated account-managed configuration");
                let connector_token = match account.connector_token() {
                    Ok(token) => token,
                    Err(error) => {
                        api_server.stop();
                        return Err(error);
                    }
                };
                let token_path = match write_private_token_file(&connector_token) {
                    Ok(path) => path,
                    Err(error) => {
                        api_server.stop();
                        return Err(error);
                    }
                };
                token_file = Some(token_path.clone());
                let mut command = cloudflared_command();
                command
                    .arg("tunnel")
                    .arg("--no-autoupdate")
                    .arg("run")
                    .arg("--token-file")
                    .arg(&token_path);
                match command.spawn() {
                    Ok(child) => Ok((child, Some(account.hostname))),
                    Err(error) => {
                        let _ = std::fs::remove_file(&token_path);
                        api_server.stop();
                        return Err(format!("could not start cloudflared: {error}"));
                    }
                }
            }
        };

        let (mut child, named_hostname) = match command_result {
            Ok(started) => started,
            Err(error) => {
                api_server.stop();
                return Err(format!(
                    "could not start cloudflared (install it and ensure it is on PATH): {error}"
                ));
            }
        };
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        // Capture only the ephemeral Quick Tunnel URL. Raw connector output is
        // intentionally discarded: it may include operational identifiers.
        let mut output_threads = Vec::new();
        if let Some(stdout) = stdout {
            output_threads.push(spawn_output_reader(
                stdout,
                status.clone(),
                endpoint.clone(),
            ));
        }
        if let Some(stderr) = stderr {
            output_threads.push(spawn_output_reader(
                stderr,
                status.clone(),
                endpoint.clone(),
            ));
        }

        if let Some(hostname) = named_hostname {
            set_text(&endpoint, &format!("https://{hostname}"));
            set_text(
                &status,
                &format!("Account-managed tunnel starting at https://{hostname}"),
            );
        } else {
            set_text(
                &status,
                "Quick Tunnel starting; waiting for its temporary URL…",
            );
        }

        Ok(Self {
            child,
            api: Some(api_server),
            output_threads,
            token_file,
            status,
            endpoint,
            stopped: false,
        })
    }

    /// Update the visible status if cloudflared exits independently.
    pub fn refresh(&mut self) {
        if self.stopped {
            return;
        }
        match self.child.try_wait() {
            Ok(Some(exit)) => {
                self.stopped = true;
                self.stop_output_threads();
                self.stop_origin();
                set_text(&self.endpoint, "");
                set_text(
                    &self.status,
                    &format!("Cloudflare Tunnel stopped (process exit: {exit})"),
                );
            }
            Ok(None) => {}
            Err(error) => set_text(
                &self.status,
                &format!("Tunnel status check failed: {error}"),
            ),
        }
    }

    pub fn is_running(&self) -> bool {
        !self.stopped
    }

    pub fn stop(&mut self) {
        if self.stopped {
            self.stop_output_threads();
            self.stop_origin();
            self.remove_token_file();
            return;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.stopped = true;
        self.stop_output_threads();
        self.stop_origin();
        set_text(&self.endpoint, "");
        set_text(
            &self.status,
            "Cloudflare Tunnel stopped. The Quick Tunnel URL has expired; account-managed hostnames remain configured but are offline.",
        );
        self.remove_token_file();
    }

    fn stop_output_threads(&mut self) {
        for handle in self.output_threads.drain(..) {
            let _ = handle.join();
        }
    }

    fn stop_origin(&mut self) {
        if let Some(server) = self.api.take() {
            server.stop();
        }
        self.remove_token_file();
    }

    fn remove_token_file(&mut self) {
        if let Some(path) = self.token_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Drop for CloudflareTunnel {
    fn drop(&mut self) {
        self.stop();
    }
}

struct AccountManagedTunnel {
    api_token: String,
    account_id: String,
    tunnel_id: String,
    hostname: String,
}

impl AccountManagedTunnel {
    fn from_environment() -> Result<Self, String> {
        let api_token = required_env("CLOUDFLARE_API_TOKEN")?;
        let account_id = required_env("CLOUDFLARE_ACCOUNT_ID")?;
        let tunnel_id = required_env("CLOUDFLARE_TUNNEL_ID")?;
        validate_cloudflare_identifier(&account_id, "CLOUDFLARE_ACCOUNT_ID")?;
        validate_cloudflare_identifier(&tunnel_id, "CLOUDFLARE_TUNNEL_ID")?;

        let mut config = Self {
            api_token,
            account_id,
            tunnel_id,
            hostname: String::new(),
        };
        config.hostname = config.configured_hostname()?;
        Ok(config)
    }

    fn tunnel_url(&self, suffix: &str) -> String {
        format!(
            "https://api.cloudflare.com/client/v4/accounts/{}/cfd_tunnel/{}/{}",
            self.account_id, self.tunnel_id, suffix
        )
    }

    fn get_json(&self, url: &str) -> Result<Value, String> {
        let response = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(20))
            .build()
            .map_err(|error| format!("could not initialize Cloudflare API client: {error}"))?
            .get(url)
            .bearer_auth(&self.api_token)
            .send()
            .map_err(|error| format!("Cloudflare API request failed: {error}"))?;
        let status = response.status();
        let bytes = response
            .bytes()
            .map_err(|error| format!("could not read Cloudflare API response: {error}"))?;
        let body: Value = serde_json::from_slice(&bytes)
            .map_err(|error| format!("Cloudflare API returned invalid JSON: {error}"))?;
        if !status.is_success() || body.get("success").and_then(Value::as_bool) != Some(true) {
            let errors = body
                .get("errors")
                .and_then(Value::as_array)
                .map(|errors| {
                    errors
                        .iter()
                        .filter_map(|item| item.get("message").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join("; ")
                })
                .filter(|text| !text.is_empty())
                .unwrap_or_else(|| format!("HTTP {status}"));
            return Err(format!("Cloudflare API rejected the request: {errors}"));
        }
        Ok(body)
    }

    fn configured_hostname(&self) -> Result<String, String> {
        let response = self.get_json(&self.tunnel_url("configurations"))?;
        let ingress = response
            .get("result")
            .and_then(|result| result.get("config"))
            .and_then(|config| config.get("ingress"))
            .and_then(Value::as_array)
            .ok_or("the selected Cloudflare Tunnel has no readable ingress configuration")?;
        let route = ingress.iter().find(|rule| {
            rule.get("service")
                .and_then(Value::as_str)
                .is_some_and(is_expected_origin)
                && rule.get("hostname").and_then(Value::as_str).is_some()
        });
        let hostname = route
            .and_then(|rule| rule.get("hostname"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!(
                    "configure a public hostname on this dedicated tunnel to route to {TUNNEL_ORIGIN}"
                )
            })?
            .to_string();
        validate_hostname(&hostname)?;
        Ok(hostname)
    }

    fn connector_token(&self) -> Result<String, String> {
        let response = self.get_json(&self.tunnel_url("token"))?;
        response
            .get("result")
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .ok_or_else(|| "Cloudflare did not return a tunnel connector token".to_string())
    }
}

fn is_expected_origin(service: &str) -> bool {
    matches!(service, "http://127.0.0.1:8766" | "http://localhost:8766")
}

fn required_env(name: &str) -> Result<String, String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            format!("set {name} in the application environment to use an account-managed tunnel")
        })
}

fn validate_cloudflare_identifier(value: &str, name: &str) -> Result<(), String> {
    if value.is_empty()
        || value.len() > 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(format!("{name} has an invalid format"));
    }
    Ok(())
}

fn validate_hostname(hostname: &str) -> Result<(), String> {
    if hostname.len() > 253
        || !hostname.contains('.')
        || !hostname
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-'))
        || hostname.starts_with('.')
        || hostname.ends_with('.')
        || hostname.contains("..")
    {
        return Err("Cloudflare tunnel hostname is not a valid DNS hostname".into());
    }
    Ok(())
}

fn cloudflared_command() -> Command {
    let executable = std::env::var_os("CLOUDFLARED_PATH").unwrap_or_else(|| "cloudflared".into());
    let mut command = Command::new(executable);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    command
}

fn write_private_token_file(token: &str) -> Result<PathBuf, String> {
    let id = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "synthexis-cloudflare-tunnel-{}-{id}.token",
        std::process::id()
    ));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&path)
        .map_err(|error| format!("could not create private tunnel token file: {error}"))?;
    use std::io::Write;
    if let Err(error) = writeln!(file, "{token}") {
        let _ = std::fs::remove_file(&path);
        return Err(format!(
            "could not write private tunnel token file: {error}"
        ));
    }
    Ok(path)
}

fn spawn_output_reader<R: Read + Send + 'static>(
    reader: R,
    status: Arc<Mutex<String>>,
    endpoint: Arc<Mutex<String>>,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        for line in BufReader::new(reader).lines().map_while(Result::ok) {
            if let Some(url) = quick_tunnel_url(&line) {
                set_text(&endpoint, &url);
                set_text(&status, &format!("Quick Tunnel active at {url}"));
            } else if line.contains("ERR") || line.contains("error") {
                set_text(&status, "cloudflared reported an error; check its local installation and network connection");
            }
        }
    })
}

fn quick_tunnel_url(line: &str) -> Option<String> {
    for token in line.split_whitespace() {
        let Some(start) = token.find("https://") else {
            continue;
        };
        let candidate = token[start..]
            .trim_matches(|character: char| matches!(character, '"' | '\'' | '(' | '[' | '<'))
            .trim_end_matches(|character: char| {
                matches!(character, '"' | '\'' | ')' | ']' | '>' | ',' | '.')
            });
        let host = candidate
            .strip_prefix("https://")?
            .split('/')
            .next()?
            .split(':')
            .next()?;
        if host.ends_with(".trycloudflare.com") {
            return Some(candidate.to_string());
        }
    }
    None
}

fn set_text(target: &Arc<Mutex<String>>, value: &str) {
    if let Ok(mut current) = target.lock() {
        *current = value.to_string();
    }
}

#[cfg(test)]
mod tests {
    use super::{is_expected_origin, quick_tunnel_url, validate_hostname};

    #[test]
    fn quick_tunnel_url_parser_accepts_only_trycloudflare_hostnames() {
        assert_eq!(
            quick_tunnel_url(
                "Your quick Tunnel is ready: https://quiet-marble-otter.trycloudflare.com"
            ),
            Some("https://quiet-marble-otter.trycloudflare.com".into())
        );
        assert_eq!(
            quick_tunnel_url("visit (https://quiet-marble-otter.trycloudflare.com) now"),
            Some("https://quiet-marble-otter.trycloudflare.com".into())
        );
        assert_eq!(quick_tunnel_url("https://example.com"), None);
        assert_eq!(quick_tunnel_url("no endpoint yet"), None);
    }

    #[test]
    fn account_tunnel_origin_and_hostname_are_strictly_scoped() {
        assert!(is_expected_origin("http://127.0.0.1:8766"));
        assert!(is_expected_origin("http://localhost:8766"));
        assert!(!is_expected_origin("http://0.0.0.0:8765"));
        assert!(!is_expected_origin("http://127.0.0.1:8765"));
        assert!(validate_hostname("api.example.com").is_ok());
        assert!(validate_hostname("https://api.example.com").is_err());
        assert!(validate_hostname("api.example.com/path").is_err());
    }
}
