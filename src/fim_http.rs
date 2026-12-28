//! Explicit JSON FIM endpoint adapter. This protocol sends prefix and suffix as distinct fields;
//! it is not an OpenAI chat/completions fallback.
use crate::fim::{FimAdapter, FimCapability, FimRequest};
use serde::{Deserialize, Serialize};
use std::{
    future::Future,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

pub const ADAPTER_ID: &str = "keimkern-json-fim-v1";

#[derive(Clone)]
pub struct JsonFimAdapter {
    capability: FimCapability,
    endpoint: String,
    model: String,
    api_key_env: Option<String>,
    #[cfg(test)]
    api_key_for_tests: Option<String>,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    prefix: &'a str,
    suffix: &'a str,
    language: &'a str,
    max_tokens: usize,
}
#[derive(Deserialize)]
struct WireResponse {
    text: String,
}

impl JsonFimAdapter {
    pub fn new(
        backend: impl Into<String>,
        model: impl Into<String>,
        endpoint: &str,
        api_key_env: Option<&str>,
        generation: u64,
    ) -> Result<Self, String> {
        let url = reqwest::Url::parse(endpoint.trim())
            .map_err(|_| "Invalid FIM endpoint URL.".to_string())?;
        if !matches!(url.scheme(), "https" | "http") || url.host_str().is_none() {
            return Err("FIM endpoint must be an HTTP(S) URL.".into());
        }
        if let Some(name) = api_key_env {
            if name.is_empty()
                || name.len() > 128
                || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return Err("API key environment variable name is invalid.".into());
            }
        }
        let model = model.into();
        if model.trim().is_empty() || model.len() > 256 {
            return Err("FIM model identifier is invalid.".into());
        }
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(45))
            .connect_timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| "Could not initialize FIM HTTP client.".to_string())?;
        Ok(Self {
            capability: FimCapability {
                backend_id: backend.into(),
                model_id: model.clone(),
                adapter_id: ADAPTER_ID.into(),
                generation,
                supports_infill: true,
                max_context_bytes: crate::fim::DEFAULT_MAX_CONTEXT_BYTES,
                max_suggestion_bytes: crate::fim::DEFAULT_MAX_SUGGESTION_BYTES,
            },
            endpoint: url.to_string(),
            model,
            api_key_env: api_key_env.map(str::to_owned),
            #[cfg(test)]
            api_key_for_tests: None,
            client,
        })
    }
    fn post(&self, request: &FimRequest, cancelled: &AtomicBool) -> Result<String, String> {
        request.validate_for(&self.capability)?;
        if cancelled.load(Ordering::Acquire) {
            return Err("FIM request cancelled.".into());
        }
        let body = WireRequest {
            model: &self.model,
            prefix: &request.prefix,
            suffix: &request.suffix,
            language: &request.language,
            max_tokens: 4096,
        };
        let body =
            serde_json::to_vec(&body).map_err(|_| "Could not encode FIM request.".to_string())?;
        let mut call = self
            .client
            .post(&self.endpoint)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body);
        if let Some(name) = &self.api_key_env {
            #[cfg(test)]
            let injected_key = self.api_key_for_tests.clone();
            #[cfg(not(test))]
            let injected_key: Option<String> = None;
            let key = injected_key
                .or_else(|| std::env::var(name).ok())
                .ok_or_else(|| {
                    format!("Required credential environment variable {name} is unavailable.")
                })?;
            if key.is_empty() {
                return Err(format!(
                    "Required credential environment variable {name} is empty."
                ));
            }
            call = call.bearer_auth(key);
        }
        const LIMIT: usize = crate::fim::DEFAULT_MAX_SUGGESTION_BYTES + 4096;
        // Keep the adapter synchronous to callers, but isolate an async runtime on its own
        // worker so this is safe when called from inside another Tokio runtime.
        let outcome = std::thread::scope(|scope| {
            scope
                .spawn(move || {
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_io()
                        .enable_time()
                        .build()
                        .map_err(|_| {
                            "FIM endpoint request failed (details omitted).".to_string()
                        })?;
                    runtime.block_on(async {
                        let mut response = await_cancellable(call.send(), cancelled)
                            .await
                            .map_err(|_| "FIM request cancelled.".to_string())?
                            .map_err(|_| {
                                if cancelled.load(Ordering::Acquire) {
                                    "FIM request cancelled.".to_string()
                                } else {
                                    "FIM endpoint request failed (details omitted).".to_string()
                                }
                            })?;
                        if !response.status().is_success() {
                            return Err(format!(
                                "FIM endpoint returned HTTP {}.",
                                response.status().as_u16()
                            ));
                        }
                        if response.content_length().is_some_and(|n| n > LIMIT as u64) {
                            return Err("FIM endpoint response exceeded the byte limit.".into());
                        }
                        let mut bytes = Vec::with_capacity(4096);
                        loop {
                            let next = await_cancellable(response.chunk(), cancelled)
                                .await
                                .map_err(|_| "FIM request cancelled.".to_string())?
                                .map_err(|_| {
                                    if cancelled.load(Ordering::Acquire) {
                                        "FIM request cancelled.".to_string()
                                    } else {
                                        "Could not read FIM endpoint response.".to_string()
                                    }
                                })?;
                            match next {
                                None => break,
                                Some(chunk) => {
                                    if bytes.len().saturating_add(chunk.len()) > LIMIT {
                                        return Err(
                                            "FIM endpoint response exceeded the byte limit.".into(),
                                        );
                                    }
                                    bytes.extend_from_slice(&chunk);
                                }
                            }
                        }
                        if cancelled.load(Ordering::Acquire) {
                            return Err("FIM request cancelled.".into());
                        }
                        Ok(bytes)
                    })
                })
                .join()
                .unwrap_or_else(|_| Err("FIM endpoint request failed (details omitted).".into()))
        });
        let bytes = outcome?;
        let result: WireResponse = serde_json::from_slice(&bytes).map_err(|_| {
            "FIM endpoint response did not match the configured JSON FIM protocol.".to_string()
        })?;
        if result.text.len() > self.capability.max_suggestion_bytes {
            return Err("FIM suggestion exceeds the negotiated byte limit.".into());
        }
        Ok(result.text)
    }
}

async fn await_cancellable<F: Future>(future: F, cancelled: &AtomicBool) -> Result<F::Output, ()> {
    let mut future = std::pin::pin!(future);
    loop {
        if cancelled.load(Ordering::Acquire) {
            return Err(());
        }
        match tokio::time::timeout(Duration::from_millis(20), &mut future).await {
            Ok(value) => return Ok(value),
            Err(_) => continue,
        }
    }
}

impl FimAdapter for JsonFimAdapter {
    fn capability(&self) -> &FimCapability {
        &self.capability
    }
    fn complete(&self, request: &FimRequest) -> Result<String, String> {
        self.post(request, &AtomicBool::new(false))
    }
    fn complete_cancellable(
        &self,
        request: &FimRequest,
        cancelled: &AtomicBool,
    ) -> Result<String, String> {
        self.post(request, cancelled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::{TcpListener, TcpStream},
        sync::{mpsc, Arc},
        thread,
    };

    struct CapturedRequest {
        headers: String,
        body: Vec<u8>,
    }

    fn read_request(stream: &TcpStream) -> CapturedRequest {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut headers = String::new();
        let mut line = String::new();
        loop {
            line.clear();
            reader.read_line(&mut line).unwrap();
            headers.push_str(&line);
            if line == "\r\n" || line == "\n" {
                break;
            }
        }
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or_default();
        let mut body = vec![0; content_length];
        reader.read_exact(&mut body).unwrap();
        CapturedRequest { headers, body }
    }

    fn server_with_response(
        response: Vec<u8>,
    ) -> (
        String,
        mpsc::Receiver<CapturedRequest>,
        thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/v1/fim", listener.local_addr().unwrap());
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let captured = read_request(&stream);
            tx.send(captured).unwrap();
            stream.write_all(&response).unwrap();
        });
        (endpoint, rx, handle)
    }

    fn response(status: &str, body: &[u8]) -> Vec<u8> {
        let mut bytes = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        bytes.extend_from_slice(body);
        bytes
    }

    fn request() -> FimRequest {
        FimRequest::from_document(1, "doc-1", 7, "before|after", 6..6, "rust", 1).unwrap()
    }

    fn adapter(endpoint: &str, key_env: Option<&str>) -> JsonFimAdapter {
        JsonFimAdapter::new("dedicated-fim", "test-model", endpoint, key_env, 1).unwrap()
    }

    #[test]
    fn refuses_bad_endpoint_and_reports_no_credential_values() {
        assert!(JsonFimAdapter::new("backend", "model", "file:///tmp/x", None, 1).is_err());
        let adapter = JsonFimAdapter::new(
            "backend",
            "model",
            "http://127.0.0.1:1/fim",
            Some("KEIMKERN_FIM_TEST_MISSING"),
            1,
        )
        .unwrap();
        let req = FimRequest::from_document(1, "doc", 1, "ab", 1..1, "rust", 1).unwrap();
        let error = adapter.complete(&req).unwrap_err();
        assert!(error.contains("KEIMKERN_FIM_TEST_MISSING"));
        assert!(!error.contains("Bearer "));
    }

    #[test]
    fn sends_only_the_dedicated_prefix_suffix_json_protocol() {
        let (endpoint, captured, server) =
            server_with_response(response("200 OK", br#"{"text":"fix"}"#));
        let adapter = adapter(&endpoint, None);
        assert_eq!(adapter.complete(&request()).unwrap(), "fix");
        let captured = captured.recv_timeout(Duration::from_secs(2)).unwrap();
        let first_line = captured.headers.lines().next().unwrap();
        assert_eq!(first_line, "POST /v1/fim HTTP/1.1");
        assert!(captured
            .headers
            .to_ascii_lowercase()
            .contains("content-type: application/json"));
        let body: serde_json::Value = serde_json::from_slice(&captured.body).unwrap();
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["prefix"], "before");
        assert_eq!(body["suffix"], "|after");
        assert_eq!(body["language"], "rust");
        assert_eq!(body["max_tokens"], 4096);
        server.join().unwrap();
    }

    #[test]
    fn sends_bearer_auth_but_never_echoes_the_credential_in_errors() {
        let (endpoint, captured, server) = server_with_response(response(
            "403 Forbidden",
            br#"{"error":"private-token-value"}"#,
        ));
        let mut adapter = adapter(&endpoint, Some("KEIMKERN_FIM_TEST_INJECTED"));
        adapter.api_key_for_tests = Some("private-token-value".into());
        let error = adapter.complete(&request()).unwrap_err();
        let captured = captured.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(captured
            .headers
            .to_ascii_lowercase()
            .contains("authorization: bearer private-token-value"));
        assert!(error.contains("403"));
        assert!(!error.contains("private-token-value"));
        server.join().unwrap();
    }

    #[test]
    fn rejects_malformed_and_declared_oversized_responses_without_body_leaks() {
        let (endpoint, captured, server) =
            server_with_response(response("200 OK", br#"{"other":"secret"}"#));
        let error = adapter(&endpoint, None).complete(&request()).unwrap_err();
        assert!(error.contains("configured JSON FIM protocol"));
        assert!(!error.contains("secret"));
        let _ = captured.recv_timeout(Duration::from_secs(2)).unwrap();
        server.join().unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/v1/fim", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_request(&stream);
            let length = crate::fim::DEFAULT_MAX_SUGGESTION_BYTES + 4097;
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            stream.flush().unwrap();
        });
        let error = adapter(&endpoint, None).complete(&request()).unwrap_err();
        assert!(error.contains("exceeded the byte limit"));
        server.join().unwrap();
    }

    #[test]
    fn cancellation_drops_a_stalled_response_body_promptly() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/v1/fim", listener.local_addr().unwrap());
        let (headers_tx, headers_rx) = mpsc::channel();
        let (closed_tx, closed_rx) = mpsc::channel();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_request(&stream);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n")
                .unwrap();
            stream.flush().unwrap();
            headers_tx.send(()).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut byte = [0u8; 1];
            let closed = matches!(stream.read(&mut byte), Ok(0) | Err(_));
            let _ = closed_tx.send(closed);
        });
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        let cancel_thread = thread::spawn(move || {
            headers_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            thread::sleep(Duration::from_millis(100));
            flag.store(true, Ordering::Release);
        });
        let started = std::time::Instant::now();
        let result = adapter(&endpoint, None).complete_cancellable(&request(), &cancelled);
        assert_eq!(result.unwrap_err(), "FIM request cancelled.");
        assert!(started.elapsed() < Duration::from_secs(1));
        cancel_thread.join().unwrap();
        assert!(closed_rx.recv_timeout(Duration::from_secs(1)).unwrap());
        server.join().unwrap();
    }
}
