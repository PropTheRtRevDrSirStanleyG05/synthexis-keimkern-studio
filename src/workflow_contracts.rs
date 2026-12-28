//! Validation helpers for opt-in contract-first work and fresh sub-task handoffs.
//! These checks validate plans only; they do not create sessions, edit source, or run tools.
use serde_json::{json, Value};
use std::collections::BTreeSet;

const MAX_REQUIREMENTS: usize = 64;
const MAX_FILES: usize = 128;
const MAX_ITEMS: usize = 64;
const MAX_FIELD_BYTES: usize = 4096;

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= MAX_FIELD_BYTES)
        .ok_or_else(|| {
            format!("`{key}` must be a non-empty string (maximum {MAX_FIELD_BYTES} bytes).")
        })
}

fn string_list(
    value: &Value,
    key: &str,
    required: bool,
    max: usize,
) -> Result<Vec<String>, String> {
    let Some(value) = value.get(key) else {
        return if required {
            Err(format!("`{key}` is required."))
        } else {
            Ok(Vec::new())
        };
    };
    let values = value
        .as_array()
        .ok_or_else(|| format!("`{key}` must be an array of strings."))?;
    if values.len() > max {
        return Err(format!("`{key}` exceeds the {max}-item limit."));
    }
    let mut out = Vec::with_capacity(values.len());
    for item in values {
        let item = item.as_str().map(str::trim).filter(|s| !s.is_empty() && s.len() <= MAX_FIELD_BYTES)
            .ok_or_else(|| format!("Each `{key}` entry must be a non-empty string of at most {MAX_FIELD_BYTES} bytes."))?;
        out.push(item.to_owned());
    }
    if required && out.is_empty() {
        return Err(format!("`{key}` must contain at least one entry."));
    }
    Ok(out)
}

/// Check a compact interface-first contract and verify each requirement points to proof.
pub fn validate_interface_contract(contract: &Value) -> Result<Value, String> {
    let object = contract
        .as_object()
        .ok_or("Contract must be a JSON object.")?;
    let title = text(contract, "title")?;
    let requirements = contract
        .get("requirements")
        .and_then(Value::as_array)
        .ok_or("`requirements` must be an array.")?;
    if requirements.is_empty() || requirements.len() > MAX_REQUIREMENTS {
        return Err(format!(
            "`requirements` must contain 1 to {MAX_REQUIREMENTS} entries."
        ));
    }
    let mut ids = BTreeSet::new();
    let mut files = BTreeSet::new();
    let mut proof_count = 0usize;
    for (index, requirement) in requirements.iter().enumerate() {
        let id = text(requirement, "id")
            .map_err(|_| format!("Requirement {} needs a non-empty `id`.", index + 1))?;
        if !ids.insert(id.to_owned()) {
            return Err(format!("Duplicate requirement id `{id}`."));
        }
        text(requirement, "observable_behavior")
            .map_err(|_| format!("Requirement `{id}` needs `observable_behavior`."))?;
        text(requirement, "interface").map_err(|_| {
            format!("Requirement `{id}` needs a declared `interface` or schema boundary.")
        })?;
        let affected = string_list(requirement, "affected_files", true, MAX_FILES)
            .map_err(|error| format!("Requirement `{id}`: {error}"))?;
        files.extend(affected);
        let proofs = string_list(requirement, "proofs", true, MAX_ITEMS)
            .map_err(|error| format!("Requirement `{id}`: {error}"))?;
        proof_count += proofs.len();
    }
    if files.len() > MAX_FILES {
        return Err(format!(
            "Contract affects more than {MAX_FILES} distinct files."
        ));
    }
    if object.get("status").and_then(Value::as_str) == Some("complete")
        && object
            .get("unresolved_placeholders")
            .and_then(Value::as_array)
            .is_some_and(|v| !v.is_empty())
    {
        return Err("A contract marked complete cannot retain unresolved placeholders.".into());
    }
    Ok(json!({
        "valid": true,
        "title": title,
        "requirements": requirements.len(),
        "distinct_affected_files": files.len(),
        "planned_proofs": proof_count,
        "completion_claim": object.get("status").and_then(Value::as_str).unwrap_or("unspecified"),
        "behavior_implemented_or_tested": false,
        "note": "Contract validation is not implementation or behavior-test evidence."
    }))
}

/// Validate a bounded fresh-session task packet; this does not dispatch a sub-agent.
pub fn validate_subtask_packet(packet: &Value) -> Result<Value, String> {
    let object = packet
        .as_object()
        .ok_or("Task packet must be a JSON object.")?;
    let objective = text(packet, "objective")?;
    let scope = string_list(packet, "scope", true, MAX_FILES)?;
    let out_of_scope = string_list(packet, "out_of_scope", false, MAX_FILES)?;
    let acceptance = string_list(packet, "acceptance_criteria", true, MAX_ITEMS)?;
    let allowed_tools = string_list(packet, "allowed_tools", true, MAX_ITEMS)?;
    let dependencies = string_list(packet, "dependencies", false, MAX_ITEMS)?;
    let base_commit = text(packet, "base_commit")?;
    let workspace = text(packet, "isolated_workspace")?;
    let owner = text(packet, "integration_owner")?;
    if object
        .get("clean_or_accounted_for_start")
        .and_then(Value::as_bool)
        != Some(true)
    {
        return Err("`clean_or_accounted_for_start` must be true before dispatch.".into());
    }
    if object
        .get("preserve_uncommitted_output")
        .and_then(Value::as_bool)
        != Some(true)
    {
        return Err("`preserve_uncommitted_output` must be true; unclean work is never discarded automatically.".into());
    }
    Ok(json!({
        "valid": true,
        "objective": objective,
        "scope_count": scope.len(),
        "out_of_scope_count": out_of_scope.len(),
        "acceptance_criteria_count": acceptance.len(),
        "allowed_tools": allowed_tools,
        "dependencies": dependencies,
        "base_commit": base_commit,
        "isolated_workspace": workspace,
        "integration_owner": owner,
        "dispatched": false,
        "note": "Validation prepares a handoff only; it does not create sessions or worktrees."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interface_contract_requires_each_requirement_to_have_a_proof_and_bounded_scope() {
        let valid = json!({
            "title": "Example API",
            "requirements": [{
                "id": "REQ-1",
                "observable_behavior": "Accepts valid inputs",
                "interface": "parse(input: Bytes) -> Result<Record, Error>",
                "affected_files": ["src/api.rs"],
                "proofs": ["test:valid-input"]
            }]
        });
        assert_eq!(validate_interface_contract(&valid).unwrap()["valid"], true);
        let no_proof = json!({"title":"Example", "requirements":[{"id":"REQ-1","observable_behavior":"works","interface":"fn f()","affected_files":["src/a.rs"],"proofs":[]}]});
        assert!(validate_interface_contract(&no_proof).is_err());
    }

    #[test]
    fn completed_contract_rejects_unresolved_placeholders_and_duplicate_ids() {
        let mut contract = json!({
            "title": "Example",
            "status": "complete",
            "unresolved_placeholders": ["todo!()"],
            "requirements": [{"id":"R1","observable_behavior":"x","interface":"f()","affected_files":["src/a.rs"],"proofs":["test:x"]}]
        });
        assert!(validate_interface_contract(&contract).is_err());
        contract["unresolved_placeholders"] = json!([]);
        let duplicate = contract["requirements"][0].clone();
        contract["requirements"]
            .as_array_mut()
            .unwrap()
            .push(duplicate);
        assert!(validate_interface_contract(&contract)
            .unwrap_err()
            .contains("Duplicate"));
    }

    #[test]
    fn subtask_packet_requires_isolation_proof_and_preservation_policy() {
        let packet = json!({
            "objective":"Implement parser adapter",
            "scope":["src/parser.rs"],
            "out_of_scope":["Cargo.toml"],
            "acceptance_criteria":["Existing API remains stable"],
            "allowed_tools":["read-only source inspection", "cargo test -p parser"],
            "dependencies":[],
            "base_commit":"0123456789abcdef",
            "isolated_workspace":"../worktrees/parser-adapter",
            "integration_owner":"coordinator",
            "clean_or_accounted_for_start":true,
            "preserve_uncommitted_output":true
        });
        assert_eq!(
            validate_subtask_packet(&packet).unwrap()["dispatched"],
            false
        );
        let mut unsafe_packet = packet;
        unsafe_packet["preserve_uncommitted_output"] = json!(false);
        assert!(validate_subtask_packet(&unsafe_packet)
            .unwrap_err()
            .contains("never discarded"));
    }
}
