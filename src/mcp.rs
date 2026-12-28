use crate::{toolchain_broker, workflow_contracts, workflow_docs, workspace};
use serde_json::{json, Map, Value};
use std::error::Error;
use std::io::{self, BufRead, BufWriter, Write};

#[path = "mcp_lifecycle.rs"]
mod lifecycle;

const PROTOCOL_VERSION: &str = "2025-06-18";
const LEGACY_PROTOCOL_VERSION: &str = "2024-11-05";
const MAX_MESSAGE_BYTES: usize = 64 * 1024;
const SERVER_NAME: &str = "keimkern-studio";

pub fn serve() -> Result<(), Box<dyn Error + Send + Sync>> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = stdin.lock();
    let mut writer = BufWriter::new(stdout);
    let mut ready = false;
    let mut protocol_version = PROTOCOL_VERSION;

    loop {
        let frame = read_frame(&mut reader)?;
        let message = match frame {
            Frame::Eof => break,
            Frame::TooLarge => {
                write_message(
                    &mut writer,
                    &rpc_error(
                        Value::Null,
                        -32700,
                        "MCP message exceeds the 65536-byte limit.",
                    ),
                )?;
                continue;
            }
            Frame::Message(bytes) => match serde_json::from_slice::<Value>(&bytes) {
                Ok(message) => message,
                Err(_) => {
                    write_message(&mut writer, &rpc_error(Value::Null, -32700, "Parse error."))?;
                    continue;
                }
            },
        };
        let Some(object) = message.as_object() else {
            write_message(
                &mut writer,
                &rpc_error(Value::Null, -32600, "Invalid request."),
            )?;
            continue;
        };
        let id = match request_id(object) {
            Ok(id) => id,
            Err(RequestIdError::Invalid) => {
                write_message(
                    &mut writer,
                    &rpc_error(Value::Null, -32600, "Invalid request ID."),
                )?;
                continue;
            }
        };
        let error_id = id.clone().unwrap_or(Value::Null);
        if object.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            write_message(
                &mut writer,
                &rpc_error(error_id, -32600, "Invalid JSON-RPC 2.0 request."),
            )?;
            continue;
        }
        let Some(method) = object.get("method").and_then(Value::as_str) else {
            write_message(
                &mut writer,
                &rpc_error(error_id, -32600, "Invalid JSON-RPC 2.0 request."),
            )?;
            continue;
        };
        let Some(id) = id else {
            if method == "notifications/initialized" {
                ready = true;
            }
            continue;
        };
        let params = match object.get("params") {
            None => Map::new(),
            Some(Value::Object(params)) => params.clone(),
            Some(_) => {
                write_message(
                    &mut writer,
                    &rpc_error(id, -32602, "params must be an object."),
                )?;
                continue;
            }
        };
        let response = match method {
            "initialize" => {
                let requested = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                protocol_version = if requested == LEGACY_PROTOCOL_VERSION {
                    LEGACY_PROTOCOL_VERSION
                } else {
                    PROTOCOL_VERSION
                };
                json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": protocol_version,
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": SERVER_NAME, "version": env!("CARGO_PKG_VERSION")},
                "instructions": "Local stdio-only project context and language-aware toolchain broker. Project scans are bounded and confined to the explicitly supplied project folder. Optional external MCP servers may be explicitly configured and started on demand per project; review commands before enabling them. No downloads or installs are performed."
                            }
                        })
            }
            "ping" => json!({"jsonrpc": "2.0", "id": id, "result": {}}),
            "tools/list" if ready => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {"tools": tool_definitions(protocol_version)}
            }),
            "tools/call" if ready => {
                let params_value = Value::Object(params);
                let result = call_tool(&params_value);
                json!({"jsonrpc": "2.0", "id": id, "result": result})
            }
            "tools/list" | "tools/call" => rpc_error(
                id,
                -32002,
                "Complete MCP initialization before calling tools.",
            ),
            _ => rpc_error(id, -32601, "Method not found."),
        };
        write_message(&mut writer, &response)?;
    }
    Ok(())
}

enum Frame {
    Message(Vec<u8>),
    TooLarge,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestIdError {
    Invalid,
}

fn request_id(object: &Map<String, Value>) -> Result<Option<Value>, RequestIdError> {
    match object.get("id") {
        None => Ok(None),
        Some(id) if id.is_string() || id.is_number() => Ok(Some(id.clone())),
        Some(_) => Err(RequestIdError::Invalid),
    }
}

fn read_frame(reader: &mut impl BufRead) -> io::Result<Frame> {
    let mut message = Vec::new();
    let mut oversized = false;
    loop {
        let (consumed, complete) = {
            let available = reader.fill_buf()?;
            if available.is_empty() {
                return Ok(if message.is_empty() && !oversized {
                    Frame::Eof
                } else if oversized {
                    Frame::TooLarge
                } else {
                    Frame::Message(message)
                });
            }
            let newline = available.iter().position(|byte| *byte == b'\n');
            let consumed = newline.map_or(available.len(), |index| index + 1);
            let payload_len = consumed - usize::from(newline.is_some());
            if !oversized {
                if message.len().saturating_add(payload_len) > MAX_MESSAGE_BYTES {
                    oversized = true;
                    message.clear();
                } else {
                    message.extend_from_slice(&available[..payload_len]);
                }
            }
            (consumed, newline.is_some())
        };
        reader.consume(consumed);
        if complete {
            return Ok(if oversized {
                Frame::TooLarge
            } else {
                Frame::Message(message)
            });
        }
    }
}

fn write_message(writer: &mut impl Write, message: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, message)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

fn tool_definitions(protocol_version: &str) -> Vec<Value> {
    let mut tools = vec![
        json!({
            "name": "inspect_project",
            "description": "List text-like project files using a bounded scan. Skips symlinks and common build/dependency folders. Reads no source contents. Paths in the result are relative to the explicitly selected root.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string", "description": "Existing project folder path."}}, "required": ["root"], "additionalProperties": false}
        }),
        json!({
            "name": "search_project",
            "description": "Lexically search bounded UTF-8 text files in an explicitly selected project folder and return at most 20 matching lines. No source files are modified.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string"}, "query": {"type": "string", "maxLength": 512}, "limit": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["root", "query"], "additionalProperties": false}
        }),
        json!({
            "name": "read_project_file",
            "description": "Read one UTF-8 project-relative file (maximum 64 KiB) inside an explicitly selected project folder. Absolute paths, traversal, and all symlinks are rejected. Hidden and credential-like path names are rejected except for the two exact local context files, which must still be regular files. No source files are modified.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string"}, "path": {"type": "string", "maxLength": 4096}}, "required": ["root", "path"], "additionalProperties": false}
        }),
        json!({
            "name": "refresh_project_context",
            "description": "Build a bounded file map and include small excerpts from common project manifests/README files, then write only .localloop/project_state.md inside the selected folder. This is an explicit file-writing operation; source files are not modified.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string"}}, "required": ["root"], "additionalProperties": false}
        }),
        json!({
            "name": "read_project_notes",
            "description": "Read the bounded, user-maintained Markdown context file at .localloop/assistant_notes.md. Returns an empty string when no notes have been saved. Does not read other hidden files.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string"}}, "required": ["root"], "additionalProperties": false}
        }),
        json!({
            "name": "write_project_notes",
            "description": "Explicitly create or replace only .localloop/assistant_notes.md with user-maintained Markdown context (maximum 16384 UTF-8 bytes). Does not modify source files or the generated project_state.md file.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string"}, "notes": {"type": "string", "maxLength": 16384, "description": "Markdown notes, limited to 16384 UTF-8 bytes."}}, "required": ["root", "notes"], "additionalProperties": false}
        }),
        json!({
            "name": "initialize_living_docs",
            "description": "Explicitly create root PROGRESS.md and DECISIONS.md templates only when neither path exists. Refuses overwrite and does not infer or fill current repository facts.",
            "inputSchema": {"type": "object", "properties": {"root": {"type": "string", "maxLength": 4096}}, "required": ["root"], "additionalProperties": false}
        }),
    ];
    tools.extend([
        json!({"name":"detect_project_languages","description":"Detect languages using the bounded, symlink/credential/build-folder-excluding project scan. Local-only and read-only.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096}},"required":["root"],"additionalProperties":false}}),
        json!({"name":"toolchain_status","description":"Report detected languages, safely observed installed allowlisted tool binaries from PATH (presence only, no version commands), parser availability, and approximate format/type-check/test capability. Does not execute tools.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096}},"required":["root"],"additionalProperties":false}}),
        json!({"name":"project_check_plan","description":"Provide a non-executing plan for existing formatter/check/test/lint adapters. Does not accept commands or arguments and never modifies project files.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096}},"required":["root"],"additionalProperties":false}}),
        json!({"name":"toolchain_install_options","description":"Show non-executing, project-specific setup guidance. No downloads or installs; separate user action is required.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096}},"required":["root"],"additionalProperties":false}}),
        json!({"name":"optional_mcp_integrations","description":"List curated optional MCP choices and PATH-presence-only prerequisites. Does not install, launch, index, configure, or query tool versions.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096}},"required":["root"],"additionalProperties":false}}),
        json!({"name":"mcp_servers_list","description":"List project-scoped MCP server configurations and process status.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096}},"required":["root"],"additionalProperties":false}}),
        json!({"name":"mcp_server_configure","description":"Explicitly configure or update one project-scoped optional MCP server. Does not start it. Command execution is permitted only after explicit start.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"id":{"type":"string","maxLength":64},"command":{"type":"string","maxLength":4096},"args":{"type":"array","items":{"type":"string","maxLength":4096},"maxItems":64},"enabled":{"type":"boolean"}},"required":["root","id","command"],"additionalProperties":false}}),
        json!({"name":"mcp_server_start","description":"Start an enabled configured project MCP server on demand; output and errors are captured to a bounded project log.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"id":{"type":"string","maxLength":64}},"required":["root","id"],"additionalProperties":false}}),
        json!({"name":"mcp_server_stop","description":"Stop a configured server started by this host process.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"id":{"type":"string","maxLength":64}},"required":["root","id"],"additionalProperties":false}}),
        json!({"name":"mcp_server_restart","description":"Restart an enabled configured project MCP server.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"id":{"type":"string","maxLength":64}},"required":["root","id"],"additionalProperties":false}}),
        json!({"name":"mcp_server_logs","description":"Read the bounded captured stdout/stderr tail for a configured server.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"id":{"type":"string","maxLength":64}},"required":["root","id"],"additionalProperties":false}}),
        json!({"name":"mcp_server_cleanup","description":"Stop a project server and remove its configuration and log.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"id":{"type":"string","maxLength":64}},"required":["root","id"],"additionalProperties":false}}),
        json!({"name":"validate_workflow_contract","description":"Validate a bounded Interface-First Stubs contract or fresh-subtask handoff packet. Validation does not implement code, run checks, create worktrees, or dispatch a session.","inputSchema":{"type":"object","properties":{"root":{"type":"string","maxLength":4096},"kind":{"type":"string","enum":["interface_contract","subtask_packet"]},"contract":{"type":"object"}},"required":["root","kind","contract"],"additionalProperties":false}}),
    ]);
    if protocol_version == PROTOCOL_VERSION {
        for tool in &mut tools {
            tool["outputSchema"] = json!({"type": "object", "additionalProperties": true});
        }
    }
    tools
}

fn call_tool(params: &Value) -> Value {
    let Some(params) = params.as_object() else {
        return tool_error("tools/call params must be an object.");
    };
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        return tool_error("tools/call requires a string `name`.");
    };
    let arguments = match params.get("arguments") {
        None => Map::new(),
        Some(Value::Object(arguments)) => arguments.clone(),
        Some(_) => return tool_error("Tool arguments must be an object."),
    };
    let root_value = match arguments.get("root").and_then(Value::as_str) {
        Some(root) if root.len() <= 4096 => root,
        _ => {
            return tool_error(
                "Provide an existing project folder path in `root` (maximum 4096 bytes).",
            )
        }
    };
    let root = match workspace::canonical_root(root_value) {
        Ok(root) => root,
        Err(error) => return tool_error(error),
    };

    let result = match name {
        "detect_project_languages"
        | "toolchain_status"
        | "project_check_plan"
        | "toolchain_install_options"
        | "optional_mcp_integrations"
        | "mcp_servers_list"
        | "initialize_living_docs" => {
            if let Some(unknown) = arguments.keys().find(|key| key.as_str() != "root") {
                return tool_error(format!("Unsupported {name} argument `{unknown}`."));
            }
            match name {
                "detect_project_languages" => toolchain_broker::detect(&root),
                "toolchain_status" => toolchain_broker::status(&root),
                "project_check_plan" => toolchain_broker::check_plan(&root),
                "toolchain_install_options" => toolchain_broker::install_options(&root),
                "optional_mcp_integrations" => toolchain_broker::optional_mcp_integrations(&root),
                "mcp_servers_list" => lifecycle::list(&root),
                _ => workflow_docs::initialize(&root),
            }
        }
        "mcp_server_configure" => {
            if let Some(unknown) = arguments
                .keys()
                .find(|key| !["root", "id", "command", "args", "enabled"].contains(&key.as_str()))
            {
                return tool_error(format!("Unsupported MCP configure argument `{unknown}`."));
            }
            let (Some(id), Some(command)) = (
                arguments.get("id").and_then(Value::as_str),
                arguments.get("command").and_then(Value::as_str),
            ) else {
                return tool_error("mcp_server_configure requires string `id` and `command`.");
            };
            let args = match arguments.get("args") {
                None => Vec::new(),
                Some(Value::Array(items)) => {
                    let mut out = Vec::new();
                    for v in items {
                        let Some(s) = v.as_str() else {
                            return tool_error("MCP args must be strings.");
                        };
                        out.push(s.to_owned());
                    }
                    out
                }
                _ => return tool_error("MCP args must be an array of strings."),
            };
            let enabled = match arguments.get("enabled") {
                None => true,
                Some(Value::Bool(b)) => *b,
                _ => return tool_error("MCP enabled must be boolean."),
            };
            lifecycle::configure(&root, id, command, args, enabled)
        }
        "mcp_server_start" | "mcp_server_stop" | "mcp_server_restart" | "mcp_server_logs"
        | "mcp_server_cleanup" => {
            if let Some(unknown) = arguments
                .keys()
                .find(|key| !["root", "id"].contains(&key.as_str()))
            {
                return tool_error(format!("Unsupported MCP lifecycle argument `{unknown}`."));
            }
            let Some(id) = arguments.get("id").and_then(Value::as_str) else {
                return tool_error("MCP lifecycle operation requires string `id`.");
            };
            match name {
                "mcp_server_start" => lifecycle::start(&root, id),
                "mcp_server_stop" => lifecycle::stop(&root, id),
                "mcp_server_restart" => lifecycle::restart(&root, id),
                "mcp_server_logs" => lifecycle::logs(&root, id),
                _ => lifecycle::cleanup(&root, id),
            }
        }
        "validate_workflow_contract" => {
            if let Some(unknown) = arguments
                .keys()
                .find(|key| !["root", "kind", "contract"].contains(&key.as_str()))
            {
                return tool_error(format!(
                    "Unsupported validate_workflow_contract argument `{unknown}`."
                ));
            }
            let Some(kind) = arguments.get("kind").and_then(Value::as_str) else {
                return tool_error("validate_workflow_contract requires `kind`.");
            };
            let Some(contract) = arguments.get("contract") else {
                return tool_error("validate_workflow_contract requires a `contract` object.");
            };
            if !contract.is_object()
                || serde_json::to_vec(contract)
                    .map_or(true, |bytes| bytes.len() > MAX_MESSAGE_BYTES)
            {
                return tool_error(
                    "`contract` must be an object no larger than the MCP message limit.",
                );
            }
            match kind {
                "interface_contract" => workflow_contracts::validate_interface_contract(contract),
                "subtask_packet" => workflow_contracts::validate_subtask_packet(contract),
                _ => return tool_error("`kind` must be `interface_contract` or `subtask_packet`."),
            }
        }
        "inspect_project" => {
            if let Some(unknown) = arguments.keys().find(|key| key.as_str() != "root") {
                return tool_error(format!("Unsupported inspect_project argument `{unknown}`."));
            }
            workspace::scan_project(&root).map(|snapshot| workspace::snapshot_json(&snapshot))
        }
        "search_project" => {
            if let Some(unknown) = arguments
                .keys()
                .find(|key| !["root", "query", "limit"].contains(&key.as_str()))
            {
                return tool_error(format!("Unsupported search_project argument `{unknown}`."));
            }
            let Some(query) = arguments.get("query").and_then(Value::as_str) else {
                return tool_error("search_project requires a string `query`.");
            };
            if query.len() > 512 {
                return tool_error("Search query exceeds the 512-byte limit.");
            }
            let limit = match arguments.get("limit") {
                None => 10,
                Some(value) => match value.as_u64().filter(|limit| (1..=20).contains(limit)) {
                    Some(limit) => limit as usize,
                    None => return tool_error("`limit` must be an integer from 1 to 20."),
                },
            };
            workspace::search_project(&root, query, limit).map(|hits| {
                json!({"query": query, "count": hits.len(), "hits": hits.into_iter().map(|hit| json!({"path": hit.path, "line": hit.line, "score": hit.score, "snippet": hit.snippet})).collect::<Vec<_>>()})
            })
        }
        "read_project_file" => {
            if let Some(unknown) = arguments
                .keys()
                .find(|key| !["root", "path"].contains(&key.as_str()))
            {
                return tool_error(format!(
                    "Unsupported read_project_file argument `{unknown}`."
                ));
            }
            let Some(path) = arguments.get("path").and_then(Value::as_str) else {
                return tool_error("read_project_file requires a string project-relative `path`.");
            };
            if path.len() > 4096 {
                return tool_error("Project file path exceeds the 4096-byte limit.");
            }
            workspace::read_project_file(&root, path).map(
                |contents| json!({"path": path, "contents": contents, "bytes": contents.len()}),
            )
        }
        "refresh_project_context" => {
            if let Some(unknown) = arguments.keys().find(|key| key.as_str() != "root") {
                return tool_error(format!(
                    "Unsupported refresh_project_context argument `{unknown}`."
                ));
            }
            workspace::refresh_project_context(&root).map(|(snapshot, contents)| {
                json!({
                    "context_file": ".localloop/project_state.md",
                    "context_bytes": contents.len(),
                    "project": workspace::snapshot_json(&snapshot),
                    "written": true
                })
            })
        }
        "read_project_notes" => {
            if let Some(unknown) = arguments.keys().find(|key| key.as_str() != "root") {
                return tool_error(format!(
                    "Unsupported read_project_notes argument `{unknown}`."
                ));
            }
            workspace::read_project_notes(&root).map(|notes| {
                json!({
                    "context_file": workspace::PROJECT_NOTES_PATH,
                    "notes": notes,
                    "bytes": notes.len()
                })
            })
        }
        "write_project_notes" => {
            if let Some(unknown) = arguments
                .keys()
                .find(|key| !["root", "notes"].contains(&key.as_str()))
            {
                return tool_error(format!(
                    "Unsupported write_project_notes argument `{unknown}`."
                ));
            }
            let Some(notes) = arguments.get("notes").and_then(Value::as_str) else {
                return tool_error("write_project_notes requires a string `notes` value.");
            };
            if notes.len() > workspace::MAX_PROJECT_NOTES_BYTES {
                return tool_error(format!(
                    "Project notes exceed the {}-byte limit.",
                    workspace::MAX_PROJECT_NOTES_BYTES
                ));
            }
            workspace::write_project_notes(&root, notes).map(|()| {
                json!({
                    "context_file": workspace::PROJECT_NOTES_PATH,
                    "bytes": notes.len(),
                    "written": true
                })
            })
        }
        _ => return tool_error(format!("Unknown tool `{name}`.")),
    };
    match result {
        Ok(value) => tool_success(value),
        Err(error) => tool_error(error),
    }
}

fn tool_success(value: Value) -> Value {
    let text = value.to_string();
    json!({
        "content": [{"type": "text", "text": text}],
        "structuredContent": value,
        "isError": false
    })
}

fn tool_error(message: impl Into<String>) -> Value {
    json!({
        "content": [{"type": "text", "text": message.into()}],
        "isError": true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn frame_reader_detects_oversized_input_without_retaining_the_full_payload() {
        let input = format!("{}\n", "x".repeat(MAX_MESSAGE_BYTES + 10));
        let mut reader = Cursor::new(input.into_bytes());
        assert!(matches!(read_frame(&mut reader).unwrap(), Frame::TooLarge));
    }

    #[test]
    fn tool_schema_exposes_bounded_project_actions() {
        let tools = tool_definitions(PROTOCOL_VERSION);
        assert_eq!(tools.len(), 20);
        assert_eq!(tools[0]["name"], "inspect_project");
        assert!(tools
            .iter()
            .any(|tool| tool["name"] == "detect_project_languages"));
        assert!(tools.iter().any(|tool| tool["name"] == "toolchain_status"));
        assert!(tools
            .iter()
            .any(|tool| tool["name"] == "project_check_plan"));
        assert!(tools
            .iter()
            .any(|tool| tool["name"] == "toolchain_install_options"));
        assert!(tools
            .iter()
            .any(|tool| tool["name"] == "optional_mcp_integrations"));
        assert!(tools
            .iter()
            .any(|tool| tool["name"] == "validate_workflow_contract"));
        assert!(tools
            .iter()
            .any(|tool| tool["name"] == "initialize_living_docs"));
        assert_eq!(tools[1]["name"], "search_project");
        assert_eq!(tools[2]["name"], "read_project_file");
        assert_eq!(tools[3]["name"], "refresh_project_context");
        assert_eq!(tools[4]["name"], "read_project_notes");
        assert_eq!(tools[5]["name"], "write_project_notes");
        assert_eq!(tools[2]["inputSchema"]["additionalProperties"], false);
        assert_eq!(
            tools[5]["inputSchema"]["properties"]["notes"]["maxLength"],
            16384
        );
    }

    #[test]
    fn broker_tools_are_dispatched_and_reject_arbitrary_arguments() {
        let root = std::env::temp_dir().join(format!(
            "keimkern-broker-mcp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("main.rs"), "").unwrap();
        let root = root.to_string_lossy().into_owned();
        let result = call_tool(
            &json!({"name":"detect_project_languages","arguments":{"root":root.clone()}}),
        );
        assert_eq!(result["isError"], false);
        assert_eq!(result["structuredContent"]["languages"][0], "rust");
        let options = call_tool(
            &json!({"name":"toolchain_install_options","arguments":{"root":root.clone()}}),
        );
        assert_eq!(options["structuredContent"]["side_effects"], false);
        let integrations = call_tool(
            &json!({"name":"optional_mcp_integrations","arguments":{"root":root.clone()}}),
        );
        assert_eq!(
            integrations["structuredContent"]["launches_or_installs"],
            false
        );
        assert_eq!(
            integrations["structuredContent"]["integrations"]
                .as_array()
                .unwrap()
                .len(),
            5
        );
        let contract = call_tool(&json!({
            "name":"validate_workflow_contract",
            "arguments":{"root":root.clone(),"kind":"interface_contract","contract":{
                "title":"API slice",
                "requirements":[{"id":"R-1","observable_behavior":"reject malformed input","interface":"parse(Bytes) -> Result<Record, Error>","affected_files":["src/api.rs"],"proofs":["test:rejects-malformed"]}]
            }}
        }));
        assert_eq!(contract["isError"], false);
        assert_eq!(
            contract["structuredContent"]["behavior_implemented_or_tested"],
            false
        );
        let rejected = call_tool(
            &json!({"name":"project_check_plan","arguments":{"root":root,"program":"arbitrary"}}),
        );
        assert_eq!(rejected["isError"], true);
        let _ = std::fs::remove_dir_all(std::path::Path::new(&root));
    }

    #[test]
    fn living_docs_tool_creates_templates_once_and_preserves_existing_content() {
        let root = crate::test_support::unique_temp_path("mcp-living-docs");
        std::fs::create_dir_all(&root).unwrap();
        let root_arg = root.to_string_lossy().into_owned();
        let created = call_tool(
            &json!({"name":"initialize_living_docs","arguments":{"root":root_arg.clone()}}),
        );
        assert_eq!(created["isError"], false);
        assert_eq!(
            std::fs::read_to_string(root.join("PROGRESS.md")).unwrap(),
            workflow_docs::PROGRESS_TEMPLATE
        );
        std::fs::write(root.join("PROGRESS.md"), "owner edit\n").unwrap();
        let second =
            call_tool(&json!({"name":"initialize_living_docs","arguments":{"root":root_arg}}));
        assert_eq!(second["isError"], true);
        assert_eq!(
            std::fs::read_to_string(root.join("PROGRESS.md")).unwrap(),
            "owner edit\n"
        );
        let _ = std::fs::remove_dir_all(root);
    }
    #[test]
    fn malformed_request_ids_are_not_misclassified_as_notifications() {
        let valid = json!({"id": 7, "jsonrpc": "2.0", "method": "ping"});
        let object = valid.as_object().unwrap();
        assert_eq!(request_id(object).unwrap(), Some(json!(7)));

        let notification = json!({"jsonrpc": "2.0", "method": "notifications/initialized"});
        assert_eq!(request_id(notification.as_object().unwrap()).unwrap(), None);

        for invalid in [
            json!({"id": null}),
            json!({"id": {"nested": true}}),
            json!({"id": [1, 2]}),
        ] {
            assert!(request_id(invalid.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn mcp_can_round_trip_bounded_project_notes_without_touching_source_files() {
        let root = std::env::temp_dir().join(format!(
            "keimkern-mcp-notes-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("README.md"), "original source\n").unwrap();
        let root_arg = root.to_string_lossy().into_owned();

        let write = call_tool(&json!({
            "name": "write_project_notes",
            "arguments": {"root": root_arg.clone(), "notes": "Remember: migration is deferred."}
        }));
        assert_eq!(write["isError"], false);
        let read = call_tool(&json!({
            "name": "read_project_notes",
            "arguments": {"root": root_arg.clone()}
        }));
        assert_eq!(
            read["structuredContent"]["notes"],
            "Remember: migration is deferred."
        );

        let oversized = call_tool(&json!({
            "name": "write_project_notes",
            "arguments": {"root": root_arg, "notes": "x".repeat(workspace::MAX_PROJECT_NOTES_BYTES + 1)}
        }));
        assert_eq!(oversized["isError"], true);
        assert_eq!(
            std::fs::read_to_string(root.join("README.md")).unwrap(),
            "original source\n"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn workspace_mcp_reader_does_not_expose_hidden_credentials() {
        let root = std::env::temp_dir().join(format!(
            "keimkern-mcp-hidden-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join(".env"), "API_KEY=private\n").unwrap();
        let result = call_tool(&json!({
            "name": "read_project_file",
            "arguments": {
                "root": root.to_string_lossy().into_owned(),
                "path": ".env"
            }
        }));
        assert_eq!(result["isError"], true);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn invalid_root_is_reported_as_tool_error() {
        let result = call_tool(
            &json!({"name": "inspect_project", "arguments": {"root": "/path/that/should/not/exist/localloop"}}),
        );
        assert_eq!(result["isError"], true);
    }
}
