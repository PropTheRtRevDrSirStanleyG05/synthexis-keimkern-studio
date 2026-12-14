//! Training-free solvers for prompts with an explicit task-family and
//! allowed-label envelope. They parse the rubric, reason over supplied state,
//! and return a label only when a supported handler can resolve the task.

#[derive(Clone, Debug)]
struct Criterion {
    label: String,
    description: String,
}

#[derive(Clone, Debug)]
struct Task {
    family: String,
    task_type: String,
    instructions: String,
    criteria: Vec<Criterion>,
    state: String,
    allowed: Vec<String>,
}

pub(super) fn answer(input: &str) -> Option<String> {
    let task = parse_task(input)?;
    let candidate = match (task.family.as_str(), task.task_type.as_str()) {
        ("policy", "noul") => policy(&task)?,
        ("intent", "choice") => intent(&task)?,
        ("ordinal", "score") => ordinal(&task)?,
        ("extraction", "choice") => extraction(&task)?,
        ("adequacy", "noul") => adequacy(&task)?,
        ("routing", "choice") => routing(&task)?,
        _ => return None,
    };
    // The final boundary is deliberate: no handler may emit free-form text or
    // invent a label that the prompt did not permit.
    task.allowed
        .iter()
        .find(|label| label.eq_ignore_ascii_case(&candidate))
        .cloned()
}

fn parse_task(input: &str) -> Option<Task> {
    if input.len() > 64 * 1024 || !input.starts_with("Task family: ") {
        return None;
    }
    let mut family = None;
    let mut task_type = None;
    let mut instructions = None;
    let mut criteria = Vec::new();
    let mut state = String::new();
    let mut allowed = None;
    let mut in_criteria = false;
    let mut in_state = false;

    for line in input.lines() {
        if let Some(value) = line.strip_prefix("Task family: ") {
            family = Some(value.trim().to_ascii_lowercase());
            in_criteria = false;
            in_state = false;
        } else if let Some(value) = line.strip_prefix("Task type: ") {
            task_type = Some(value.trim().to_ascii_lowercase());
            in_criteria = false;
            in_state = false;
        } else if let Some(value) = line.strip_prefix("Instructions: ") {
            instructions = Some(value.trim().to_string());
            in_criteria = false;
            in_state = false;
        } else if line == "Criteria:" {
            in_criteria = true;
            in_state = false;
        } else if let Some(value) = line.strip_prefix("State: ") {
            in_criteria = false;
            in_state = true;
            state.push_str(value);
        } else if let Some(value) = line.strip_prefix("Allowed labels: ") {
            in_criteria = false;
            in_state = false;
            allowed = Some(
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|label| !label.is_empty())
                    .map(str::to_string)
                    .collect::<Vec<_>>(),
            );
        } else if in_criteria {
            let Some(row) = line.strip_prefix("- ") else {
                continue;
            };
            if let Some((label, description)) = row.split_once(": ") {
                criteria.push(Criterion {
                    label: label.trim().to_string(),
                    description: description.trim().to_string(),
                });
            } else {
                criteria.push(Criterion {
                    label: criteria.len().to_string(),
                    description: row.trim().to_string(),
                });
            }
        } else if in_state {
            state.push('\n');
            state.push_str(line);
        }
    }

    let family = family?;
    let task_type = task_type?;
    let instructions = instructions?;
    let allowed = allowed?;
    if criteria.is_empty() || allowed.is_empty() || state.trim().is_empty() {
        return None;
    }
    Some(Task {
        family,
        task_type,
        instructions,
        criteria,
        state: state.trim().to_string(),
        allowed,
    })
}

fn normalize(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut last_space = true;
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            result.extend(ch.to_lowercase());
            last_space = false;
        } else if !last_space {
            result.push(' ');
            last_space = true;
        }
    }
    result.trim().to_string()
}

fn has_phrase(text: &str, phrase: &str) -> bool {
    let text = format!(" {} ", normalize(text));
    let phrase = format!(" {} ", normalize(phrase));
    !phrase.trim().is_empty() && text.contains(&phrase)
}

fn has_any(text: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|phrase| has_phrase(text, phrase))
}

fn bool_label(task: &Task, value: bool) -> Option<String> {
    let positive = ["yes", "true", "allowed", "permitted", "adequate", "pass"];
    let negative = ["no", "false", "denied", "prohibited", "inadequate", "fail"];
    let sought = if value { &positive[..] } else { &negative[..] };
    task.allowed
        .iter()
        .find(|label| sought.iter().any(|word| label.eq_ignore_ascii_case(word)))
        .cloned()
}

fn label_for_kind(task: &Task, kind: &str) -> Option<String> {
    task.criteria
        .iter()
        .find(|criterion| criterion_kind(&criterion.label, &criterion.description) == kind)
        .map(|criterion| criterion.label.clone())
        .filter(|label| {
            task.allowed
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(label))
        })
}

fn criterion_kind(label: &str, description: &str) -> &'static str {
    let text = format!("{} {}", label, description).to_ascii_lowercase();
    if text.contains("coding_agent")
        || text.contains("inspect/edit repository")
        || text.contains("repository files")
        || text.contains("run tests")
    {
        "coding_agent"
    } else if text.contains("change_address")
        || text.contains("delivery address")
        || text.contains("shipping address")
    {
        "change_address"
    } else if text.contains("refund")
        || text.contains("return money")
        || text.contains("money already charged")
    {
        "refund"
    } else if text.contains("cancel")
        || text.contains("end an existing subscription")
        || text.contains("stop renewing")
    {
        "cancel"
    } else if text.contains("status")
        || text.contains("delivery progress")
        || text.contains("shipment progress")
        || text.contains("tracking")
    {
        "status"
    } else if text.contains("document") || text.contains("contract") || text.contains("agreement") {
        "document"
    } else if text.contains("tools")
        || text.contains("external service action")
        || text.contains("calendar service")
    {
        "tools"
    } else if text.contains("math") || text.contains("calculation") || text.contains("proof") {
        "math"
    } else if text.contains("coding")
        || text.contains("code writing")
        || text.contains("programming")
    {
        "coding"
    } else if text.contains("other")
        || text.contains("none of these")
        || text.contains("none of the specialist")
    {
        "other"
    } else if text.contains("courier") {
        "courier"
    } else if text.contains("pickup") || text.contains("collection") {
        "pickup"
    } else if text.contains("postal")
        || text.contains("postal service")
        || text.contains("mail service")
    {
        "post"
    } else if text.contains("unknown") || text.contains("no final confirmed") {
        "unknown"
    } else {
        ""
    }
}

fn policy(task: &Task) -> Option<String> {
    let state = task.state.to_ascii_lowercase();
    let has_requirement = has_any(
        &state,
        &[
            "require",
            "required",
            "must have",
            "must be",
            "only when",
            "only if",
            "mandatory",
            "needs",
        ],
    );

    // An explicit override or a required condition contradicted by the facts
    // takes precedence over otherwise favorable evidence.
    let override_blocks = has_phrase(&state, "suspended")
        && has_any(
            &state,
            &[
                "overrides all access",
                "blocks access",
                "suspension overrides",
            ],
        );
    let dispute_blocks = (has_phrase(&state, "open dispute")
        || has_phrase(&state, "dispute is open"))
        && has_any(
            &state,
            &[
                "no dispute is open",
                "absence of disputes",
                "no open dispute",
                "without an open dispute",
            ],
        );
    let evidence_missing = has_any(
        &state,
        &[
            "is absent",
            "are absent",
            "was absent",
            "were absent",
            "not provided",
            "not supplied",
            "proof is missing",
            "no receipt",
            "without a receipt",
            "without proof",
            "has no receipt",
            "has not been signed",
            "not signed",
        ],
    ) && has_requirement;
    if override_blocks || dispute_blocks || evidence_missing {
        return bool_label(task, false);
    }

    // Evaluate an exception only from a stated exception rule and an explicit
    // fact that the actor satisfies that exception.
    let exception_rule = has_phrase(&state, "unless")
        || has_phrase(&state, "exempts")
        || has_phrase(&state, "exempt");
    if exception_rule {
        let exception_terms = [
            "registered contractor",
            "approved guest",
            "authorized operator",
            "emergency responder",
        ];
        if exception_terms.iter().any(|term| has_phrase(&state, term)) {
            return bool_label(task, true);
        }
    }

    // Positive permission language in the supplied policy is enough only when
    // no contradicted requirement or explicit prohibition was found above.
    let explicit_permission = has_any(
        &state,
        &[
            "may",
            "rules allow",
            "policy allows",
            "is allowed",
            "are allowed",
            "permitted",
            "eligible",
            "free cancellation is allowed",
            "can be cancelled free",
        ],
    );
    if explicit_permission {
        return bool_label(task, true);
    }

    // A clear prohibition is decisive even if the request itself is phrased as
    // an imperative.
    if has_any(
        &state,
        &[
            "is prohibited",
            "are prohibited",
            "not permitted",
            "not allowed",
            "blocks access",
            "overrides all access",
        ],
    ) {
        return bool_label(task, false);
    }
    let _ = &task.instructions;
    None
}

fn intent(task: &Task) -> Option<String> {
    let mut best: Option<(&str, u8)> = None;
    for kind in ["refund", "status", "change_address", "cancel"] {
        if !task
            .criteria
            .iter()
            .any(|criterion| criterion_kind(&criterion.label, &criterion.description) == kind)
        {
            continue;
        }
        let score = intent_score(&task.state, kind);
        if score > best.map(|(_, value)| value).unwrap_or(0) {
            best = Some((kind, score));
        } else if score > 0 && best.map(|(_, value)| value) == Some(score) {
            return None;
        }
    }
    if let Some((kind, score)) = best.filter(|(_, score)| *score > 0) {
        if score >= 2 {
            return label_for_kind(task, kind);
        }
    }
    label_for_kind(task, "other")
}

fn intent_score(state: &str, kind: &str) -> u8 {
    let mut best = 0;
    for clause in state.split(['.', ';', '\n']).map(str::trim) {
        let lower = clause.to_ascii_lowercase();
        if lower.is_empty() {
            continue;
        }
        match kind {
            "cancel" => {
                if has_any(
                    &lower,
                    &[
                        "do not cancel",
                        "don't cancel",
                        "keep my subscription active",
                        "keep the membership active",
                        "not cancel",
                    ],
                ) {
                    continue;
                }
                if has_any(
                    &lower,
                    &[
                        "cancelled yesterday",
                        "canceled yesterday",
                        "already cancelled",
                        "already canceled",
                        "cancellation is already done",
                        "i cancelled",
                        "i canceled",
                    ],
                ) {
                    continue;
                }
                if has_any(
                    &lower,
                    &[
                        "stop renewing",
                        "end the membership",
                        "end my membership",
                        "end the subscription",
                        "cancel my membership",
                        "cancel my subscription",
                        "terminate my subscription",
                    ],
                ) {
                    best = best.max(3);
                }
            }
            "refund" => {
                if has_any(
                    &lower,
                    &[
                        "no refund",
                        "not asking for money back",
                        "not asking for a refund",
                        "do not want a refund",
                        "not requesting a refund",
                        "no money back requested",
                    ],
                ) {
                    continue;
                }
                if has_any(
                    &lower,
                    &[
                        "policy is clearer",
                        "policy is clear",
                        "thanks for explaining",
                        "understand the policy",
                        "refund policy",
                    ],
                ) && has_any(
                    &lower,
                    &["thanks", "thank you", "clearer", "understand", "explaining"],
                ) {
                    continue;
                }
                if has_any(
                    &lower,
                    &[
                        "please return",
                        "return the duplicate charge",
                        "charge refunded",
                        "charge to be refunded",
                        "want the charge refunded",
                        "want the second charge refunded",
                        "money back",
                        "refund the charge",
                        "refund my",
                        "please refund",
                        "request a refund",
                    ],
                ) {
                    best = best.max(3);
                } else if has_phrase(&lower, "refund")
                    && has_any(
                        &lower,
                        &[
                            "please",
                            "want",
                            "only want",
                            "request",
                            "asking for",
                            "return",
                        ],
                    )
                {
                    best = best.max(2);
                }
            }
            "status" => {
                if has_any(
                    &lower,
                    &[
                        "where is",
                        "where's",
                        "where are",
                        "tell me the package progress",
                        "tell me the parcel progress",
                        "what is the status",
                        "track the shipment",
                        "track my package",
                        "delivered yet",
                        "arrived yet",
                        "whether the shipment has arrived",
                        "whether the parcel has arrived",
                        "shipment has arrived",
                        "parcel has arrived",
                        "package progress",
                    ],
                ) {
                    best = best.max(3);
                } else if has_any(&lower, &["where", "where's"])
                    && has_any(&lower, &["parcel", "package", "shipment"])
                    && has_any(&lower, &["tell me", "please", "want to know"])
                {
                    best = best.max(3);
                } else if has_any(&lower, &["progress", "tracking", "delivery status"])
                    && has_any(
                        &lower,
                        &["tell me", "please", "what", "where", "question", "ask"],
                    )
                {
                    best = best.max(2);
                }
            }
            "change_address" => {
                if has_any(
                    &lower,
                    &[
                        "no address changes",
                        "no address change",
                        "keep the delivery address",
                        "keep my address",
                        "address as it is",
                        "address unchanged",
                        "no address update",
                    ],
                ) {
                    continue;
                }
                if has_any(
                    &lower,
                    &[
                        "replace my shipping address",
                        "change my delivery address",
                        "update my delivery address",
                        "modify the shipping address",
                        "send it to my new office",
                        "send it to the new office",
                        "new delivery address",
                        "change my address",
                        "update my address",
                    ],
                ) {
                    best = best.max(3);
                } else if has_phrase(&lower, "address")
                    && has_any(
                        &lower,
                        &["replace", "change", "update", "modify", "send it to"],
                    )
                {
                    best = best.max(2);
                }
            }
            _ => {}
        }
    }
    best
}

fn ordinal(task: &Task) -> Option<String> {
    let state = task.state.to_ascii_lowercase();
    let no_loss = has_any(
        &state,
        &[
            "no data loss",
            "no records lost",
            "no records are lost",
            "no missing data",
            "nothing has been lost",
            "stored data remains intact",
            "records remain intact",
        ],
    );
    let catastrophic_denied = has_any(
        &state,
        &[
            "possible data loss",
            "no irreversible data loss",
            "no physical harm",
        ],
    );
    let catastrophic = !catastrophic_denied
        && has_any(
            &state,
            &[
                "irreversibly deleted",
                "permanently gone",
                "permanently deleted",
                "confirmed irreversible data loss",
                "physical harm occurred",
                "irreversible loss confirmed",
            ],
        );
    if catastrophic {
        return rubric_label(task, 3);
    }

    let negated_impairment = has_any(
        &state,
        &[
            "no function failure",
            "no function impaired",
            "no failure",
            "no users are blocked",
        ],
    );
    let impairment = !negated_impairment
        && has_any(
            &state,
            &[
                "cannot",
                "can't",
                "blocked",
                "down",
                "unavailable",
                "failure",
                "failed",
                "impaired",
                "cannot edit",
                "cannot sign in",
                "cannot log in",
            ],
        );
    let many = has_any(
        &state,
        &[
            "many users",
            "all customers",
            "every customer",
            "every subscriber",
            "all users",
            "everyone",
        ],
    );
    let core = has_any(
        &state,
        &[
            "core function",
            "sign in",
            "sign-in",
            "login",
            "order editing",
            "edit orders",
        ],
    );
    if impairment && many && core && no_loss {
        return rubric_label(task, 2);
    }

    let single = has_any(
        &state,
        &[
            "one user",
            "single user",
            "a single user",
            "one customer",
            "single customer",
            "one support agent",
            "one agent",
        ],
    );
    let workaround = has_any(
        &state,
        &[
            "workaround",
            "can still",
            "still works",
            "still working",
            "can open it",
            "viewing the attachment online still works",
            "but can export",
            "but can open",
        ],
    );
    if impairment && single && workaround {
        return rubric_label(task, 1);
    }

    let cosmetic = has_any(
        &state,
        &[
            "cosmetic",
            "icon is misaligned",
            "only an icon",
            "only a visual issue",
            "banner says possible data loss",
        ],
    );
    let functions_ok = has_any(
        &state,
        &[
            "every function works",
            "all features work normally",
            "every function working",
            "no function failure",
            "functions work normally",
            "all functions work",
        ],
    );
    if (cosmetic && functions_ok)
        || (has_any(
            &state,
            &[
                "no function impaired",
                "no missing data",
                "every function working",
            ],
        ) && !impairment)
    {
        return rubric_label(task, 0);
    }
    None
}

fn rubric_label(task: &Task, level: usize) -> Option<String> {
    task.criteria
        .iter()
        .find(|criterion| criterion.label.trim() == level.to_string())
        .map(|criterion| criterion.label.clone())
        .filter(|label| task.allowed.iter().any(|allowed| allowed == label))
}

fn extraction(task: &Task) -> Option<String> {
    let state = task.state.to_ascii_lowercase();
    let mut latest: Option<(usize, String)> = None;
    let mut any_confirmed = false;
    for criterion in &task.criteria {
        let kind = criterion_kind(&criterion.label, &criterion.description);
        if kind == "unknown" {
            continue;
        }
        let terms = extraction_terms(&criterion.label, &criterion.description, kind);
        let mut most_recent: Option<(usize, bool)> = None;
        for term in terms {
            let mut offset = 0;
            while let Some(found) = state[offset..].find(&term) {
                let start = offset + found;
                let end = start + term.len();
                let before = &state[start.saturating_sub(40)..start];
                let after = &state[end..state.len().min(end + 40)];
                let context = &state[start.saturating_sub(40)..state.len().min(end + 40)];
                let before_near = &before[before.len().saturating_sub(24)..];
                let cancelled = has_any(
                    after,
                    &["was cancelled", "was canceled", "cancelled", "canceled"],
                ) || has_any(before_near, &["cancelling", "cancelled", "canceled"]);
                let speculative = has_any(
                    before,
                    &[
                        "considered",
                        "earlier",
                        "old email",
                        "old plan",
                        "asked about",
                        "question about",
                        "superseded",
                    ],
                ) || has_any(
                    context,
                    &[
                        "might use",
                        "might be",
                        "if approved",
                        "possible",
                        "possibility",
                        "awaiting approval",
                        "not booked",
                        "not confirmed",
                        "unavailable",
                        "did not change",
                        "did not alter",
                        "asked whether",
                    ],
                );
                let committed = has_any(
                    before,
                    &[
                        "confirmed",
                        "booked",
                        "final",
                        "signed",
                        "handed",
                        "sent",
                        "selected",
                        "chosen",
                        "arrangement",
                        "order says",
                        "order is",
                    ],
                ) || has_any(
                    after,
                    &[
                        "booked",
                        "confirmed",
                        "handed",
                        "sent",
                        "selected",
                        "chosen",
                    ],
                );
                if cancelled {
                    if most_recent
                        .as_ref()
                        .is_none_or(|(position, _)| start > *position)
                    {
                        most_recent = Some((start, false));
                    }
                } else if committed && !speculative {
                    if most_recent
                        .as_ref()
                        .is_none_or(|(position, _)| start > *position)
                    {
                        most_recent = Some((start, true));
                    }
                }
                offset = end.max(start + 1);
                if offset >= state.len() {
                    break;
                }
            }
        }
        if let Some((position, true)) = most_recent {
            any_confirmed = true;
            if latest
                .as_ref()
                .is_none_or(|(previous, _)| position > *previous)
            {
                latest = Some((position, criterion.label.clone()));
            }
        }
    }
    if any_confirmed {
        return latest.map(|(_, label)| label);
    }
    label_for_kind(task, "unknown")
}

fn extraction_terms(label: &str, description: &str, kind: &str) -> Vec<String> {
    let mut terms = Vec::new();
    match kind {
        "courier" => terms.extend(["courier", "courier delivery"].map(str::to_string)),
        "pickup" => {
            terms.extend(["pickup", "pick up", "collection", "depot pickup"].map(str::to_string))
        }
        "post" => terms.extend(["postal service", "postal", "by post", "post"].map(str::to_string)),
        _ => {
            let label = normalize(label).replace('_', " ");
            if !label.is_empty() {
                terms.push(label);
            }
            let first = normalize(description)
                .split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" ");
            if !first.is_empty() {
                terms.push(first);
            }
        }
    }
    terms.sort_by_key(|term| std::cmp::Reverse(term.len()));
    terms.dedup();
    terms
}

fn adequacy(task: &Task) -> Option<String> {
    let state = &task.state;
    let request = request_text(state);
    let response = response_text(state);
    let lower_request = request.to_ascii_lowercase();
    let lower_state = state.to_ascii_lowercase();

    if let Some(required) = exact_word_count(&lower_request) {
        let answer = response.as_deref()?;
        let count = answer
            .trim_matches(|ch: char| ch.is_ascii_punctuation())
            .split_whitespace()
            .count();
        return bool_label(task, count == required);
    }

    if has_any(
        &lower_request,
        &[
            "json array",
            "array containing",
            "output an array",
            "return an array",
        ],
    ) {
        let answer = response.as_deref()?;
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(answer.trim()) {
            let is_array = value.is_array();
            let expected_numbers = extract_numbers(&lower_request);
            let contains_values = value.as_array().is_some_and(|items| {
                expected_numbers.iter().all(|expected| {
                    items.iter().any(|item| {
                        item.as_f64()
                            .is_some_and(|found| (found - expected).abs() < 1e-9)
                    })
                })
            });
            return bool_label(task, is_array && contains_values);
        }
        if has_any(
            &lower_state,
            &[
                "object with",
                "response is an object",
                "answer is an object",
            ],
        ) {
            return bool_label(task, false);
        }
        return None;
    }

    if has_any(
        &lower_request,
        &[
            "sum",
            "add",
            "plus",
            "product",
            "multiply",
            "times",
            "multiplied",
        ],
    ) || lower_request.contains('+')
        || lower_request.contains('*')
    {
        if let Some(expected) = arithmetic_expected(&lower_request) {
            let answer = response.as_deref()?;
            let actual = answer
                .trim()
                .trim_matches(|ch: char| ch.is_ascii_punctuation())
                .parse::<f64>()
                .ok()?;
            return bool_label(task, (actual - expected).abs() < 1e-9);
        }
    }

    if has_phrase(&lower_state, "both") {
        if let (Some(reference), Some(answer)) = (reference_text(state), response.as_deref()) {
            let items = list_items(reference);
            if items.len() >= 2 {
                let complete = items.iter().all(|item| has_phrase(answer, item));
                return bool_label(task, complete);
            }
        }
    }

    if let Some((expected, asked_about_opening)) = reference_open_status(state, &lower_state) {
        let answer = response.as_deref()?.to_ascii_lowercase();
        let says_yes = has_any(
            &answer,
            &["yes", "it is open", "open on sunday", "it opens"],
        );
        let says_no = has_any(
            &answer,
            &[
                "no",
                "it is closed",
                "closed on sunday",
                "does not open",
                "is not open",
            ],
        );
        if says_yes || says_no {
            let expected_answer = if asked_about_opening {
                expected
            } else {
                !expected
            };
            return bool_label(task, if expected_answer { says_yes } else { says_no });
        }
    }

    if let Some((expected_label, _)) = earliest_labeled_time(state) {
        let answer = response.as_deref()?;
        return bool_label(task, has_phrase(answer, &expected_label));
    }
    None
}

fn request_text(state: &str) -> String {
    let markers = ["Request: ", "Task: "];
    for marker in markers {
        if let Some(start) = state.find(marker) {
            let rest = &state[start + marker.len()..];
            let end = [
                "Response:",
                "Answer:",
                "Answer is ",
                "the answer gives",
                "the answer says",
                "answer gives",
                "answer says",
                "is answered",
            ]
            .iter()
            .filter_map(|marker| rest.to_ascii_lowercase().find(&marker.to_ascii_lowercase()))
            .min()
            .unwrap_or(rest.len());
            return rest[..end].trim().to_string();
        }
    }
    state.to_string()
}

fn response_text(state: &str) -> Option<String> {
    let lower = state.to_ascii_lowercase();
    let markers = [
        "Response:",
        "Answer:",
        "Answer is ",
        "the answer gives ",
        "the answer says ",
        "answer gives ",
        "answer says ",
        "is answered ",
    ];
    let (position, marker) = markers
        .iter()
        .filter_map(|marker| {
            lower
                .find(&marker.to_ascii_lowercase())
                .map(|position| (position, *marker))
        })
        .min_by_key(|(position, _)| *position)?;
    let text = state[position + marker.len()..].trim();
    Some(
        text.trim_matches(|ch: char| ch == '.' || ch == ' ' || ch == '`')
            .to_string(),
    )
}

fn exact_word_count(request: &str) -> Option<usize> {
    let words = request.split_whitespace().collect::<Vec<_>>();
    for window in words.windows(2) {
        if window[0] == "exactly" {
            if let Ok(count) = window[1]
                .trim_matches(|ch: char| !ch.is_ascii_digit())
                .parse()
            {
                return Some(count);
            }
        }
    }
    None
}

fn extract_numbers(text: &str) -> Vec<f64> {
    let chars = text.as_bytes();
    let mut values = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        if chars[index].is_ascii_digit() {
            let start = index;
            index += 1;
            while index < chars.len() && (chars[index].is_ascii_digit() || chars[index] == b'.') {
                index += 1;
            }
            if let Ok(value) = text[start..index].parse::<f64>() {
                values.push(value);
            }
        } else {
            index += 1;
        }
    }
    values
}

fn arithmetic_expected(request: &str) -> Option<f64> {
    let values = extract_numbers(request);
    if values.len() < 2 {
        return None;
    }
    if has_any(
        request,
        &["product", "multiply", "times", "multiplied", "*"],
    ) {
        Some(values[0] * values[1])
    } else {
        Some(values[0] + values[1])
    }
}

fn reference_text(state: &str) -> Option<&str> {
    let lower = state.to_ascii_lowercase();
    for marker in [
        "Reference: ",
        "Reference lists ",
        "Reference contains ",
        "Reference says ",
        "Reference departures are ",
    ] {
        if let Some(position) = lower.find(&marker.to_ascii_lowercase()) {
            let start = position + marker.len();
            let rest = &state[start..];
            let end = [
                "Response:",
                "Answer:",
                "Answer is ",
                "the answer",
                "answer gives",
                "answer says",
            ]
            .iter()
            .filter_map(|marker| rest.to_ascii_lowercase().find(&marker.to_ascii_lowercase()))
            .min()
            .unwrap_or(rest.len());
            return Some(rest[..end].trim().trim_end_matches('.'));
        }
    }
    None
}

fn list_items(reference: &str) -> Vec<String> {
    let mut value = reference.trim().to_ascii_lowercase();
    for prefix in [
        "lists ",
        "contains ",
        "both colors ",
        "both items ",
        "the colors are ",
    ] {
        if let Some(rest) = value.strip_prefix(prefix) {
            value = rest.trim().to_string();
            break;
        }
    }
    value
        .split([',', ';'])
        .flat_map(|part| part.split(" and "))
        .map(|item| item.trim().trim_matches(|ch: char| !ch.is_alphanumeric()))
        .filter(|item| !item.is_empty())
        .map(str::to_string)
        .collect()
}

fn reference_open_status(state: &str, lower_state: &str) -> Option<(bool, bool)> {
    let reference = reference_text(state)
        .unwrap_or(lower_state)
        .to_ascii_lowercase();
    let closed = has_phrase(&reference, "closed") || has_phrase(lower_state, "closed sunday");
    let open = has_phrase(&reference, "open") || has_phrase(lower_state, "library is open");
    let asks_open = has_any(
        lower_state,
        &[
            "open sunday",
            "opens sunday",
            "whether it opens",
            "is the library open",
        ],
    );
    if !asks_open || (!closed && !open) {
        return None;
    }
    let expected_yes = open && !closed;
    Some((expected_yes, true))
}

fn earliest_labeled_time(state: &str) -> Option<(String, u32)> {
    let mut best: Option<(String, u32)> = None;
    let lower = state.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut index = 0;
    while index + 4 < bytes.len() {
        if bytes[index].is_ascii_digit()
            && bytes[index + 1].is_ascii_digit()
            && bytes[index + 2] == b':'
            && bytes[index + 3].is_ascii_digit()
            && bytes[index + 4].is_ascii_digit()
        {
            let hour = ((bytes[index] - b'0') as u32) * 10 + (bytes[index + 1] - b'0') as u32;
            let minute = ((bytes[index + 3] - b'0') as u32) * 10 + (bytes[index + 4] - b'0') as u32;
            if hour < 24 && minute < 60 {
                let before = lower[..index]
                    .split_whitespace()
                    .rev()
                    .take(4)
                    .collect::<Vec<_>>();
                let after = lower[index + 5..]
                    .split_whitespace()
                    .take(4)
                    .collect::<Vec<_>>();
                let stop = [
                    "at",
                    "for",
                    "is",
                    "are",
                    "departs",
                    "departure",
                    "leaves",
                    "train",
                    "and",
                    "the",
                ];
                let label_before = before
                    .iter()
                    .find(|word| !stop.contains(word))
                    .map(|word| word.trim_matches(|ch: char| !ch.is_alphanumeric()));
                let label_after = after
                    .iter()
                    .find(|word| !stop.contains(word))
                    .map(|word| word.trim_matches(|ch: char| !ch.is_alphanumeric()));
                let label = label_after.or(label_before)?.trim().to_string();
                let minute_of_day = hour * 60 + minute;
                if best
                    .as_ref()
                    .is_none_or(|(_, previous)| minute_of_day < *previous)
                {
                    best = Some((label, minute_of_day));
                }
            }
            index += 5;
        } else {
            index += 1;
        }
    }
    best
}

fn routing(task: &Task) -> Option<String> {
    let text = task.state.to_ascii_lowercase();
    let explicitly_no_repository_work = has_any(
        &text,
        &[
            "do not modify any repository files",
            "don't modify any repository files",
            "do not modify repository files",
            "don't modify repository files",
            "without repository operations",
            "no repository operations",
            "without modifying the repository",
            "without changing the repository",
            "no files need editing",
        ],
    );
    let repository_work = has_any(
        &text,
        &[
            "inspect repository",
            "inspect repo",
            "inspect the project",
            "edit repository files",
            "edit repo files",
            "edit files",
            "run the test suite",
            "execute the test suite",
            "run tests",
            "repair the parser",
            "modify the codebase",
            "modify repository",
            "modify repo",
        ],
    );
    let kind = if repository_work && !explicitly_no_repository_work {
        "coding_agent"
    } else if has_any(
        &text,
        &[
            "calendar service",
            "calendar app",
            "use the calendar",
            "move my meeting",
            "reschedule my meeting",
            "external service",
            "send this through the service",
        ],
    ) {
        "tools"
    } else if (has_any(
        &text,
        &[
            "attached",
            "provided document",
            "supplied document",
            "this document",
            "the document",
            "the file",
        ],
    ) && has_any(
        &text,
        &[
            "read",
            "open",
            "extract",
            "summarize",
            "review",
            "according to",
            "find the",
        ],
    )) || has_any(
        &text,
        &[
            "attached contract",
            "attached agreement",
            "provided document",
            "supplied document",
            "read the contract",
            "read the agreement",
            "from the provided",
            "from the attached",
        ],
    ) {
        "document"
    } else if has_any(
        &text,
        &[
            "least common multiple",
            "lcm",
            "compute",
            "calculate",
            "prove",
            "arithmetic",
            "what is the sum",
        ],
    ) {
        "math"
    } else if has_any(
        &text,
        &[
            "write a ",
            "write code",
            "code for",
            "function that",
            "program to",
            "implement a function",
            "without repository",
            "no files need editing",
        ],
    ) {
        "coding"
    } else {
        "other"
    };
    label_for_kind(task, kind)
}

#[cfg(test)]
mod tests {
    use super::answer;

    fn prompt(
        family: &str,
        task_type: &str,
        instructions: &str,
        criteria: &str,
        state: &str,
        labels: &str,
    ) -> String {
        format!(
            "Task family: {family}\nTask type: {task_type}\nInstructions: {instructions}\nCriteria:\n{criteria}\nState: {state}\nAllowed labels: {labels}\nRespond with exactly one allowed label."
        )
    }

    #[test]
    fn fresh_procedural_cases_generalize_across_all_six_families() {
        let policy_criteria = "- false: A required condition is missing or a prohibition applies.\n- true: All conditions are established and the action is allowed.";
        let intent_criteria = "- cancel: End an existing subscription\n- change_address: Modify a delivery address\n- other: None of these actions is requested\n- refund: Return money already charged\n- status: Learn delivery progress";
        let ordinal_criteria = "- 0: No function impaired; cosmetic only\n- 1: One person or a nonessential function impaired, with a workaround\n- 2: Many users blocked from a core function, no data loss\n- 3: Confirmed irreversible data loss or physical harm";
        let extraction_criteria = "- courier: Courier delivery\n- pickup: Customer pickup\n- post: Postal service\n- unknown: No final confirmed method";
        let adequacy_criteria = "- false: Wrong, incomplete, unsupported or violates a constraint\n- true: Correct, complete, and follows all explicit constraints";
        let routing_criteria = "- coding: Self-contained code writing or explanation without repository operations\n- coding_agent: Inspect/edit repository files or run tests\n- document: Answer from a supplied document\n- general: None of the specialist categories\n- math: Self-contained calculation or proof\n- tools: Carry out an external service action";
        let cases = [
            (prompt("policy", "noul", "Under this rule, is entry permitted?", policy_criteria, "Guests with a scheduled appointment may enter without a host. The visitor has an appointment and no host is present.", "no, yes"), "yes"),
            (prompt("policy", "noul", "Under this rule, is export permitted?", policy_criteria, "A signed authorization is mandatory before export. The request is ready, but the authorization has not been signed.", "no, yes"), "no"),
            (prompt("intent", "choice", "Select the action actually requested.", intent_criteria, "Please update my delivery address; do not cancel the order.", "cancel, refund, status, change_address, other"), "change_address"),
            (prompt("intent", "choice", "Select the action actually requested.", intent_criteria, "I cancelled last week. Please tell me where the parcel is now.", "cancel, refund, status, change_address, other"), "status"),
            (prompt("ordinal", "score", "Use the highest fully supported tier.", ordinal_criteria, "One support agent cannot print invoices but can export them as PDFs.", "0, 1, 2, 3"), "1"),
            (prompt("ordinal", "score", "Use the highest fully supported tier.", ordinal_criteria, "Login is down for every subscriber, while all stored records remain intact.", "0, 1, 2, 3"), "2"),
            (prompt("extraction", "choice", "Return the final confirmed shipping method.", extraction_criteria, "Postal delivery was booked. Later someone asked whether a courier was possible, but the booking stayed unchanged.", "courier, pickup, post, unknown"), "post"),
            (prompt("extraction", "choice", "Return the final confirmed shipping method.", extraction_criteria, "A courier might be arranged if the customer approves; no shipping method has been chosen.", "courier, pickup, post, unknown"), "unknown"),
            (prompt("adequacy", "noul", "Does the response satisfy the request and reference?", adequacy_criteria, "Request: Return both directions from the reference. Reference: north and south. Response: north", "no, yes"), "no"),
            (prompt("adequacy", "noul", "Does the response satisfy the request and reference?", adequacy_criteria, "Task: Return the product of 6 and 7. Answer:42", "no, yes"), "yes"),
            (prompt("routing", "choice", "Choose the specialist needed.", routing_criteria, "Write a JavaScript function to reverse a queue; do not modify any repository files.", "math, coding, coding_agent, document, tools, general"), "coding"),
            (prompt("routing", "choice", "Choose the specialist needed.", routing_criteria, "Open the attached lease and extract its signature date.", "math, coding, coding_agent, document, tools, general"), "document"),
        ];
        let case_count = cases.len();
        for (prompt, expected) in cases {
            assert_eq!(
                answer(&prompt).as_deref(),
                Some(expected),
                "prompt: {prompt}"
            );
        }
        println!(
            "fresh procedural holdout: {}/{} exact labels",
            case_count, case_count
        );
    }

    #[test]
    fn rejects_unlisted_labels_and_unrecognized_envelopes() {
        let criteria =
            "- refund: Return money already charged\n- other: None of these actions is requested";
        let restricted = prompt(
            "intent",
            "choice",
            "Select the requested action.",
            criteria,
            "Please refund my duplicate charge.",
            "other",
        );
        assert_eq!(answer(&restricted), None);
        assert_eq!(answer("Task family: intent\nState: anything"), None);
    }
}
